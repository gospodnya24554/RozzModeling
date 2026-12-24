#!/usr/bin/env python3
"""Real CPU mapped denoise: EXR oracle, frozen detail and scoped R50 RED."""
import argparse
import base64
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import zlib

W, H = 49, 37
FOV = 40.0
RECT = (3.27, 3.63, 45.21, 33.78)
XS, YS = 23.37, 18.62
PROD = 0xBC3941C2DE578972
REF_A = 0x0C3D4E97B018C678
REF_B = 0x4E6288F0F6A29143
HIGH = 320
TYPED = "unsupported_texture_backend"
PRIOR = b"fixed known earlier output; do not overwrite"
RGB_RED = (218, 35, 65)
RGB_GREEN = (37, 137, 70)
LUMA = (.2126, .7152, .0722)
MR = ((97, 215, 0, 0), (49, 215, 0, 255),
      (231, 255, 0, 0), (73, 22, 240, 211))
BASE = (RGB_RED + (0,), RGB_GREEN + (255,),
        RGB_GREEN + (54,), RGB_GREEN + (0,))
MASK64 = (1 << 64) - 1
ROOT = Path(__file__).resolve().parents[1]
A, C = 6364136223846793005, 1442695040888963407


def sha(b):
    return hashlib.sha256(b).hexdigest()


def srgb(v):
    x = v / 255
    return x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4


def luma(rgb):
    return sum(c * q for c, q in zip(rgb, LUMA))


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def encode_png(w, h, cells):
    ch = len(cells[0])
    assert ch in (3, 4) and len(cells) == w*h and all(len(x) == ch for x in cells)
    def chunk(tag, b):
        return struct.pack(">I", len(b)) + tag + b + struct.pack(">I", zlib.crc32(tag + b))
    rows = b"".join(b"\0" + b"".join(bytes(p) for p in cells[y*w:(y+1)*w]) for y in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w,h,8,2 if ch == 3 else 6,0,0,0))
            + chunk(b"sRGB", b"\0") + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def b64(b):
    return base64.b64encode(b).decode("ascii")


def ray_point(x, y, z):
    scale = (3-z)*2*math.tan(math.radians(FOV/2))/H
    return [(x-W*.5)*scale, (H*.5-y)*scale, z]


def material(color, roughness=.78, metallic=.76):
    return dict(base_color=color, roughness=roughness, metallic=metallic)


def quad(name, points, mat):
    return {"id": name, "position": [0,0,0],
            "geometry":{"kind":"mesh","positions":points,"indices":[0,1,2,0,2,3]},
            "material":mat}


def atlas(role="dual", rgb=False, repeat=False, inputs=BASE):
    # Red and green texels have exactly equal Rec.709 *linear reflectance*
    # before lighting; radiance chroma is checked independently below.
    r, g, b = tuple(srgb(a)-srgb(c) for a, c in zip(RGB_RED, RGB_GREEN))
    factor = (1., -(LUMA[0]*r+LUMA[2]*b)/(LUMA[1]*g), 1.)
    colors = [q[:3] if rgb else q for q in inputs]
    image = encode_png(2,2,colors)
    l,t,rr,bot = RECT
    screen = ((l,bot),(rr,bot),(rr,t),(l,t))
    panel = quad("swatch", [ray_point(x,y,0.) for x,y in screen], material(factor))
    panel["geometry"]["uv"] = [[.5+(x-XS)/45+(.5 if repeat else 0), .5+(y-YS)/33] for x,y in screen]
    pictures=[]
    if role != "mr":
        panel["base_color_texture"] = {"image":0, "alpha_factor":0 if not rgb else 1}
        pictures.append(image)
    if role in ("dual", "alias", "mr", "unlike"):
        if role == "alias":
            mr = image
            index = 0
        else:
            mr = encode_png(3,2,[MR[0],MR[1],MR[0],MR[2],MR[3],MR[2]]) if role == "unlike" else encode_png(2,2,MR)
            index = len(pictures)
            pictures.append(mr)
        panel["metallic_roughness_texture"]={"image": index}
    scene={"version":1, "camera":{"eye":[0,0,3],"target":[0,0,0],"fov_y_deg":FOV},
           "light":{"direction":[.2,.45,1],"color":[1,1,1],"intensity":0},
           "images":[b64(p) for p in pictures],"objects":[panel]}
    return scene, factor


def rng_initial(seed, i):
    x=(seed+i*0x9E3779B97F4A7C15)&MASK64
    x=((x^(x >> 30))*0xBF58476D1CE4E5B9)&MASK64
    x=((x^(x >> 27))*0x94D049BB133111EB)&MASK64
    return x^(x >> 31)


def rng_word(state):
    bits=(((state >> 18)^state) >> 27)&0xFFFFFFFF
    rot=state >> 59
    return (((bits >> rot)|(bits << (32-rot)))&0xFFFFFFFF) >> 8


def jitter(seed, i, samples):
    x=i%W
    y=i//W
    s=rng_initial(seed,i)
    rx,ry=rng_word(s)/2**24,rng_word((A*s+C)&MASK64)/2**24
    return [(f32(x+(dx-math.floor(dx))),f32(y+(dy-math.floor(dy))))
            for sx,sy in samples
            for dx,dy in [(f32(rx+sx),f32(ry+sy))]]


def shifts(n):
    return [(f32(f32(.7548777)*i),f32(f32(.5698403)*i)) for i in range(n)]


def independent_streams():
    # Because a≡1 mod 4 and c is odd, modulo 2^64 there is one full-period
    # LCG orbit. Invert each per-pixel seed state by lifting its index one
    # bit at a time (f^(2^i) toggles bit i, preserves lower bits).
    assert A%4==1 and C%2
    jump=[]
    a,c=A,C
    for i in range(64):
        assert a&((1 << (i+1))-1)==1 and c&((1 << (i+1))-1)==1 << i
        jump.append((a,c))
        a,c=(a*a)&MASK64,(c*(a+1))&MASK64
    def index(target):
        t,x=0,0
        for i,(a,c) in enumerate(jump):
            if (x^target)&(1<<i):
                x=(a*x+c)&MASK64
                t|=1<<i
        assert x==target
        return t
    starts=sorted((index(rng_initial(s,j)),2+36*n,s,j)
                  for s,n in ((PROD,12),(REF_A,HIGH),(REF_B,HIGH)) for j in range(W*H))
    gap=min((nxt-cur)%2**64-budget for (cur,budget,*_), (nxt,*__) in zip(starts,starts[1:]+starts[:1]))
    assert gap>0
    # Same R2 coefficients, different camera shifts and independent PRNG
    # state blocks. Rule out repeated same-pixel f32 camera positions too.
    low=shifts(12); high=shifts(HIGH)
    distinct=0
    for j in range(W*H):
        a,b,c=(set(jitter(seed,j,ss)) for seed,ss in ((PROD,low),(REF_A,high),(REF_B,high)))
        assert len(a)==12 and len(b)==len(c)==HIGH and not (a&b or a&c or b&c),j
        distinct += len(a)+len(b)+len(c)
    return {"reserved_lcg_segments":len(starts),"minimum_unused_rng_states_between_segments":gap,
            "distinct_same_pixel_camera_locations_checked":distinct,"low_seed":PROD,
            "high_seeds":[REF_A,REF_B],"max_rng_draws_per_pinhole_path":36}


def tri_cell(x,y):
    l,t,r,b=RECT
    if not (l < x < r and t < y < b):
        return None
    d=y-(b+(t-b)*(x-l)/(r-l))
    qx,qy=2*(.5+(x-XS)/45),2*(.5+(y-YS)/33)
    if min(abs(d),abs(qx-round(qx)),abs(qy-round(qy))) < 1e-6:
        return None
    return int(d<0),math.floor(qx), math.floor(qy)


def labels():
    certified={}
    frozen={"open_or_silhouette":[], "triangle_or_color_or_mr_edge":[], "glossy":[], "tiny_primary":[]}
    for y in range(H):
        for x in range(W):
            i=y*W+x
            s=[tri_cell(x+dx,y+dy) for dx,dy in ((0,0),(1,0),(0,1),(1,1),(.5,.5))]
            if None in s:
                frozen["open_or_silhouette"].append(i)
            elif len(set(s))!=1:
                frozen["triangle_or_color_or_mr_edge"].append(i)
            else:
                tri,u,v=s[0]
                alpha=(.78*MR[v*2+u][1]/255)**2
                if alpha < .10:
                    frozen["glossy"].append(i)
                else:
                    certified[i]=(tri,u,v)
    return certified,frozen


def output(exe, cwd, *args, reject=None):
    cmd=[str(exe),*map(str,args)]
    p=subprocess.run(cmd,cwd=cwd,capture_output=True,timeout=45)
    if reject:
        assert p.returncode!=0 and not p.stdout,(cmd,p.returncode,p.stdout,p.stderr)
        result=json.loads(p.stderr)
        assert result["ok"] is False and result["error"]["code"]==reject,(cmd,result)
        return result["error"]
    assert p.returncode==0 and not p.stderr,(cmd,p.returncode,p.stdout,p.stderr)
    result=json.loads(p.stdout)
    assert result["ok"] is True,result
    return result


def write(work, key, source):
    file=work/(key+".json")
    file.write_text(json.dumps(source,separators=(",",":")),encoding="utf8")
    return file


def trace(exe, work, name, src, n=12, seed=PROD, ext="exr", opts=(), w=W,h=H):
    file=work/(name+"."+ext)
    saved=src.read_bytes()
    ans=output(exe,work,"trace","--scene",src,"--width",w,"--height",h,"--samples",n,
               "--seed",seed,*(() if ext=="png" else ("--"+ext,)),*opts,"--out",file)
    assert ans["backend"]=="path_trace_cpu" and ans["format"]==ext and ans["seed"]==seed,ans
    assert ans["traced_samples"]==w*h*n if "--adaptive-error" not in opts else w*h*16<=ans["traced_samples"]<=w*h*n,ans
    assert src.read_bytes()==saved
    return file


def read(ffmpeg,file):
    raw=subprocess.check_output([ffmpeg,"-hide_banner","-loglevel","error","-threads","1","-i",str(file),
                                 "-frames:v","1","-threads","1","-f","rawvideo","-pix_fmt","gbrpf32le","-"],timeout=20)
    assert len(raw)==W*H*12
    f=struct.unpack("<"+"f"*3*W*H,raw)
    plane=W*H
    rgb=list(zip(f[2*plane:],f[:plane],f[plane:2*plane]))
    assert all(math.isfinite(x) and x>=0 for p in rgb for x in p)
    return rgb,sha(raw)


def average(rgb):
    return tuple(sum(p[j] for p in rgb)/len(rgb) for j in range(3))


def delta(a,b):
    return max(abs(x-y) for x,y in zip(a,b))


def rmse(a,b,indices):
    return math.sqrt(sum((a[i][j]-b[i][j])**2 for i in indices for j in range(3))/(3*len(indices)))


def check_seam(high, low, factor):
    c_red,c_green=tuple(tuple(v*srgb(q) for v,q in zip(factor,col)) for col in (RGB_RED,RGB_GREEN))
    pre=[luma(c_red),luma(c_green)]
    assert abs(pre[0]-pre[1])<1e-13 and delta(c_red,c_green)>.5
    ys=range(7,14)
    seam_x=math.floor(XS)
    triplet=[average([high[y*W+x] for y in ys]) for x in (seam_x-1,seam_x,seam_x+1)]
    a,m,b=triplet
    rgb_target=tuple(v*(XS-seam_x)+q*(1-XS+seam_x) for v,q in zip(a,b))
    assert delta(a,b)>.15 and delta(m,rgb_target)<.019
    assert abs(luma(a)-luma(b)) < delta(a,b)*.16
    assert min(delta(low[10*W+seam_x],low[10*W+seam_x-1]),
               delta(low[10*W+seam_x],low[10*W+seam_x+1]))>.035
    # Same lower-row base color on either side, intentionally unlike MR.
    bottom=[average([high[y*W+x] for y in range(25,30)]) for x in (seam_x-1,seam_x+1)]
    # Broad sky is smooth: local MR contrast is small but still resolved.
    # A separate directional response control below carries the glossy signal.
    assert delta(*bottom)>.005,bottom
    return {"texel_reflectance_luma_equal":pre,"adjacent_radiance_rgb_and_mixed":[a,m,b],
            "fractional_pixel_mixture_error":delta(m,rgb_target),
            "example_seam_pixel": [seam_x,10],
            "example_production_hits_left": sum(xx<XS for xx,_ in jitter(PROD,10*W+seam_x,shifts(12))),
            "lower_subtexel_mr_only_contrast":delta(*bottom)}


def reject(exe,work,key,src,options=(),*,n=12,w=12,h=10,code=TYPED,path=None):
    a=work/(key+"-present.exr")
    b=work/(key+"-absent.exr")
    a.write_bytes(PRIOR)
    assert not b.exists()
    saved=src.read_bytes()
    before=set(work.iterdir())
    messages=[]
    for out in (a,b):
        err=output(exe,work,"trace","--scene",src,"--width",w,"--height",h,"--samples",n,
                   "--seed",PROD,"--exr","--denoise",*options,"--out",out,reject=code)
        messages.append(err)
    assert a.read_bytes()==PRIOR and not b.exists() and set(work.iterdir())==before and src.read_bytes()==saved
    assert messages[0]==messages[1],messages
    if path is not None:
        assert messages[0]["path"]==path,messages
    return messages[0]


def foreground(exe,ffmpeg,work,scene,low,certified):
    # Entire front triangle lies strictly inside the pixel. Its position
    # includes a real production jitter point but none of 4 corners/center.
    i=9*W+12
    assert i in certified
    x,y=i%W,i//W
    samples=jitter(PROD,i,shifts(12))
    px,py=next((a,b) for a,b in samples if .16<a-x<.84 and .16<b-y<.84 and math.hypot(x+.5-a,y+.5-b)>.22)
    points=((px-.092,py+.087),(px+.097,py+.087),(px,py-.099))
    def hit(probe):
        def orient(a,b,c):
            return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        signs=[orient(a,b,probe) for a,b in zip(points,points[1:]+points[:1])]
        return max(signs)<0 or min(signs)>0
    assert not any(hit((x+a,y+b)) for a,b in ((0,0),(1,0),(0,1),(1,1),(.5,.5)))
    observed=sum(hit(p) for p in samples)
    assert 0<observed<12
    patch={"id":"tiny-primary","position":[0,0,0],
           "geometry":{"kind":"mesh","positions":[ray_point(a,b,1.25) for a,b in points],"indices":[0,1,2]},
           "material":material([.12,.35,.92],.8,0)}
    s=copy.deepcopy(scene)
    s["objects"].append(patch)
    src=write(work,"tiny-foreground",s)
    frame,digest=read(ffmpeg,trace(exe,work,"tiny-foreground-12spp",src))
    change=delta(frame[i],low[i])
    assert change>.008,(frame[i],low[i],change)
    filtered,_=read(ffmpeg,trace(exe,work,"tiny-foreground-filtered",src,opts=("--denoise",)))
    assert same_pixel_bits(frame[i],filtered[i]) and any(a!=b for a,b in zip(frame,filtered))
    return {"pixel":[x,y],"positions_in_raster":points,"actual_jitter_hits_analytic":observed,
            "corners_or_center_hits":0,"actual_raw_rgb_change":change,"linear_sha256":digest}


def secondary(exe,ffmpeg,work,scene,certified):
    # The camera points down -Z from z=3, authored painted rear quad lies
    # at z=3.50: it can't be a primary pinhole hit. All transport is sky.
    s=copy.deepcopy(scene)
    cover=quad("behind-camera", [(-3.0,-2.1,3.5),(-3.0,2.1,3.5),(.1,2.1,3.5),(.1,-2.1,3.5)],
               material([.85,.85,.85],.8,0))
    cover["geometry"]["uv"]=[[0,1],[0,0],[1,0],[1,1]]
    cover["base_color_texture"]={"image":len(s["images"]), "alpha_factor":0}
    s["objects"].append(cover)
    frames=[]
    variants=[]
    for key,color in (("coral",(232,111,38,0)),("cyan",(28,233,195,0))):
        v=copy.deepcopy(s)
        v["images"].append(b64(encode_png(2,2,[color]*4)))
        src=write(work,"secondary-"+key,v)
        frames.append(read(ffmpeg,trace(exe,work,"secondary-"+key+"-12spp",src)))
        variants.append(src)
    a,ash=frames[0]; b,bsh=frames[1]
    changed=[i for i in certified if delta(a[i],b[i])>2e-5]
    assert len(changed)>.25*len(certified),(len(changed),len(certified))
    for k,raw in enumerate((a,b)):
        filtered,_=read(ffmpeg,trace(exe,work,f"secondary-filtered-{k}",variants[k],opts=("--denoise",)))
        assert all(same_pixel_bits(raw[p],filtered[p]) for p in changed)
        assert sum(x!=y for x,y in zip(raw,filtered))>12
    i=max(changed,key=lambda i:delta(a[i],b[i]))
    return {"direct_primary_possible":False,"certified_first_surface_pixels":len(certified),
            "changed_when_only_secondary_color_changes":len(changed),"max_delta":delta(a[i],b[i]),
            "max_point":[i%W,i//W],"max_point_rgb":[a[i],b[i]] ,"linear_sha256s":[ash,bsh]}


def glossy(exe,ffmpeg,work,scene):
    # Narrow independent control: steer the real finite sun towards a
    # known lower-right mirror ray. Only MR's green byte differs.
    target=(28,25)
    x,y,_=ray_point(target[0]+.5,target[1]+.5,0)
    sharp=copy.deepcopy(scene)
    sharp["light"]={"direction":[x,y,3.],"color":[1,1,1],"intensity":2.}
    broad=copy.deepcopy(sharp)
    r,g,b,a=MR[-1]
    broad["images"][1]=b64(encode_png(2,2,[*MR[:3],(r,215,b,a)]))
    assert .78**2>.10 and (.78*g/255)**2<.10<(.78*215/255)**2
    results=[read(ffmpeg,trace(exe,work,"gloss-"+k,write(work,"gloss-"+k,v),
                         opts=("--sky-strength",0,"--sun-angle",.5)))
             for k,v in (("sharp",sharp),("broad",broad))]
    i=target[1]*W+target[0]
    first,second=(q[0][i] for q in results)
    assert delta(first,second)>.10,(first,second)
    filtered,_=read(ffmpeg,trace(exe,work,"gloss-sharp-filtered",work/"gloss-sharp.json",
                           opts=("--denoise","--sky-strength",0,"--sun-angle",.5)))
    assert same_pixel_bits(first,filtered[i])
    return {"pixel":target,"same_authored_roughness":.78,"mapped_microfacet_alpha":(.78*g/255)**2,
            "wide_lobe_alpha":(.78*215/255)**2,"actual_linear_rgb":[first,second],
            "actual_delta":delta(first,second)}


def old_outputs(exe,work,scene):
    v=copy.deepcopy(scene)
    v.pop("images")
    p=v["objects"][0]
    p.pop("base_color_texture")
    p.pop("metallic_roughness_texture")
    v["objects"].append({"id":"ceramic","position":[-.25,.06,.35],
                         "geometry":{"kind":"sphere","radius":.24,"segments":12},
                         "material":material([.57,.16,.075],.71,0)})
    f=write(work,"untouched-unpainted",v)
    results={}
    for ext in ("exr","hdr","png"):
        a,b=(trace(exe,work,"untouched-unpainted"+s,f,ext=ext,opts=o).read_bytes()
             for s,o in (("-raw",()),("-denoised",("--denoise",))))
        assert a!=b,ext
        results[ext]={"raw_sha256":sha(a),"existing_denoised_sha256":sha(b)}
    return results



def same_pixel_bits(a,b):
    return struct.pack("<3f",*a)==struct.pack("<3f",*b)


def useful(exe,prior,ffmpeg,work,scene,factor):
    src=write(work,"filtered-atlas",scene)
    path=trace(exe,work,"atlas-raw",src)
    p=trace(prior,work,"prior-atlas-raw",src)
    assert path.read_bytes()==p.read_bytes()
    # Running this success expectation against the immutable baseline is RED.
    done=trace(exe,work,"atlas-denoise",src,opts=("--denoise",))
    raw,s0=read(ffmpeg,path)
    den,s1=read(ffmpeg,done)
    a,ha=read(ffmpeg,trace(prior,work,"reference-320-a",src,n=HIGH,seed=REF_A))
    b,hb=read(ffmpeg,trace(prior,work,"reference-320-b",src,n=HIGH,seed=REF_B))
    certified,frozen=labels()
    changed={i for i,(left,right) in enumerate(zip(raw,den)) if not same_pixel_bits(left,right)}
    assert changed<=certified.keys(),len(changed-certified.keys())
    assert len(changed)>=450,(len(changed),len(certified))
    fp=[i for group in frozen.values() for i in group]
    assert all(same_pixel_bits(raw[i],den[i]) for i in fp)
    domain=sorted(certified)
    stats=[{"raw_rmse":rmse(raw,q,domain),"filtered_rmse":rmse(den,q,domain)} for q in (a,b)]
    assert all(p["raw_rmse"]>.006 and p["filtered_rmse"]<.82*p["raw_rmse"] for p in stats),stats
    reference_rmse=rmse(a,b,domain)
    assert reference_rmse<.36*min(m["raw_rmse"] for m in stats)
    seam=check_seam([average([x,y]) for x,y in zip(a,b)],raw,factor)
    for ext in ("hdr","png"):
        p=trace(exe,work,"atlas-raw",src,ext=ext)
        q=trace(exe,work,"atlas-denoise",src,ext=ext,opts=("--denoise",))
        assert p.read_bytes()!=q.read_bytes(),ext
    return src,raw,certified,{"certified":len(certified),"changed":len(changed),
                              "raw_and_filtered_linear_rgb": [s0,s1], "raw_frozen_exact":len(fp),
                              "two_320_spp_references":[ha,hb],"reference_pair_rmse":reference_rmse,
                              "metrics":stats,"seam":seam}


def other_roles(exe,prior,ffmpeg,work,scene,main):
    report={}
    for role in ("base","mr","alias"):
        v,_=atlas(role,role=="mr",role=="alias")
        src=write(work,"role-"+role,v)
        f=trace(exe,work,"role-"+role+"-raw",src)
        base=trace(prior,work,"prior-role-"+role+"-raw",src)
        assert f.read_bytes()==base.read_bytes()
        q=trace(exe,work,"role-"+role+"-filtered",src,opts=("--denoise",))
        raw,raw_sha=read(ffmpeg,f)
        new,new_sha=read(ffmpeg,q)
        changed=sum(not same_pixel_bits(a,b) for a,b in zip(raw,new))
        assert changed>=160,(role,changed)
        if role=="alias":
            # Native image 0 aliases both roles in v. v2's data image uses
            # independently encoded RGB, changing storage/stride not its data.
            v2=copy.deepcopy(v)
            v2["images"].append(b64(encode_png(2,2,[p[:3] for p in BASE])))
            v2["objects"][0]["metallic_roughness_texture"]["image"]=1
            src2=write(work,"role-alias-split",v2)
            mixed=trace(exe,work,"role-alias-split-filtered",src2,opts=("--denoise",))
            assert mixed.read_bytes()==q.read_bytes()
            # At x=23.37 this chart crosses U=1, not merely an interior texel.
            i=10*W+23
            assert same_pixel_bits(raw[i],new[i]) and delta(raw[i-1],raw[i+1])>.02
        report[role]={"changed":changed,"raw_and_filtered":[raw_sha,new_sha]}
    twin,_=atlas(rgb=True)
    src=write(work,"atlas-rgb-alpha-twin",twin)
    q=trace(exe,work,"atlas-rgb-alpha-twin-denoise",src,opts=("--denoise",))
    assert q.read_bytes()==(work/"atlas-denoise.exr").read_bytes()
    v=copy.deepcopy(scene)
    position=[(38.1,16.2),(45.8,16.2),(45.8,7.6),(38.1,7.6)]
    block=quad("plain-card",[ray_point(x,y,.65) for x,y in position],
               material([.04,.54,.22],.8,0))
    v["objects"].append(block)
    f=write(work,"atlas-with-plain-card",v)
    a,_=read(ffmpeg,trace(exe,work,"raw-plain-card",f))
    b,_=read(ffmpeg,trace(exe,work,"denoised-plain-card",f,opts=("--denoise",)))
    card=[y*W+x for x in range(40,45) for y in range(9,15)]
    assert min(delta(main[i],a[i]) for i in card)>.03
    assert all(same_pixel_bits(a[i],b[i]) for i in card)
    assert any(x!=y for x,y in zip(a,b))
    return report


def gates(exe,work,scene,src,require_mask_normal):
    result={}
    # Different widths *and* an equal-area 1x4 grid exercise both axes, without
    # changing what raw trace can render.
    for key,w,h in (("different-grid",3,2),("same-area-not-same-grid",1,4)):
        v=copy.deepcopy(scene)
        v["images"][1]=b64(encode_png(w,h,[MR[i%4] for i in range(w*h)]))
        inp=write(work,key,v)
        trace(exe,work,key+"-raw",inp,w=15,h=13)
        result[key]=reject(exe,work,key,inp,path="--denoise")
    d,_=atlas("base")
    d["images"][0]=b64(encode_png(64,64,[RGB_RED if (y+x)%2 else RGB_GREEN
                                             for y in range(64) for x in range(64)]))
    inp=write(work,"fine-grid",d)
    trace(exe,work,"fine-grid-raw",inp)
    result["no-neighbors"]=reject(exe,work,"deny-fine-grid",inp,w=W,h=H,path="--denoise")
    # There are compatible cells here but zero incident light; merely copying
    # an unchanged image or rounding identical samples doesn't earn success.
    result["no-effective-weights"]=reject(exe,work,"deny-unlit",src,("--sky-strength",0),w=W,h=H,path="--denoise")
    result["area"]=reject(exe,work,"deny-area",src,w=1921,h=1080,path="--denoise")
    for key,opts,n in (("lens",("--lens-radius",.04,"--focus-distance",3.),12),
                       ("adaptive",("--adaptive-error",.075),32)):
        trace(exe,work,key+"-raw",src,n,opts=opts,w=15,h=13)
        result[key]=reject(exe,work,"deny-"+key,src,opts,n=n,path="--denoise")
    normal=copy.deepcopy(scene)
    n=normal["objects"][0]
    n["geometry"]["normals"]=[[0,0,1]]*4
    n["normal_texture"]={"image":len(normal["images"]),"scale":1,
                         "tangents_f32le":b64(struct.pack("<4f",1,0,0,1)*4)}
    normal["images"].append(b64(encode_png(1,1,[(128,128,255)])))
    mask=copy.deepcopy(scene)
    m=copy.deepcopy(mask["objects"][0])
    m["id"]="separate_mask"
    m["position"]=[0.,0.,.2]
    m.pop("metallic_roughness_texture")
    m["base_color_texture"]={"image":0,"alpha_factor":1,"alpha_cutoff":.5}
    mask["objects"].append(m)
    for k,data in (("normal",normal),("mask",mask)):
        v=write(work,k,data)
        out=work/(k+"-actually-valid-raster.png")
        output(exe,work,"render","--backend","cpu","--scene",v,"--width",16,"--height",14,"--out",out)
        assert out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        result[k]=reject(exe,work,"deny-"+k,v,path="geometry")
    if require_mask_normal:
        combined=copy.deepcopy(normal)
        m=combined["objects"][0]
        m.pop("metallic_roughness_texture")
        m["base_color_texture"]={"image":0,"alpha_factor":1,"alpha_cutoff":.5}
        combined["images"][m["normal_texture"]["image"]]=b64(encode_png(1,1,[(182,98,218)]))
        combined["light"]["intensity"]=2.
        plain=copy.deepcopy(combined)
        plain["objects"][0].pop("normal_texture")
        mask_normal_in=write(work,"valid-r53-mask-normal",combined)
        imgs=[]
        for k, inp in (("paired",mask_normal_in),("mask-only",write(work,"mask-control",plain))):
            out=work/(k+"-cpu-raster.png")
            output(exe,work,"render","--backend","cpu","--scene",inp,"--width",W,"--height",H,"--out",out)
            imgs.append(out.read_bytes())
        assert imgs[0]!=imgs[1],"a real R53 MASK+normal surface must affect CPU raster"
        result["mask-plus-normal"]=reject(exe,work,"deny-mask-normal",mask_normal_in,path="geometry")
        dest=work/"prior-raw-mask-normal.exr"
        dest.write_bytes(PRIOR)
        result["mask-plus-normal-raw"]=output(exe,work,"trace","--scene",mask_normal_in,
                "--width",12,"--height",10,"--samples",12,"--exr","--out",dest,reject=TYPED)
        assert dest.read_bytes()==PRIOR and result["mask-plus-normal-raw"]["path"]=="geometry"
    ocean=json.loads((ROOT/"examples/island.scene.json").read_bytes())
    ocean["images"]=scene["images"]
    ocean["objects"].extend(scene["objects"])
    inp=write(work,"painted-water",ocean)
    for k,args in (("water",("--water-optics","ocean")),
                   ("shore",("--water-optics","ocean","--shore-foam","island"))):
        result[k]=reject(exe,work,"deny-"+k,inp,args,code="unsupported_water_optics",path="--water-optics")
    dest=work/"deny-alias.exr"
    dest.symlink_to(src)
    before=src.read_bytes()
    result["output-alias"]=output(exe,work,"trace","--scene",src,"--width",12,"--height",10,
                                  "--samples",12,"--exr","--denoise","--out",dest,reject="output_conflict")
    assert dest.is_symlink() and src.read_bytes()==before
    result["output-alias"]["path"]=dest.name
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe",type=Path)
    p.add_argument("--baseline",type=Path)
    p.add_argument("--baseline-sha256")
    p.add_argument("--proof-dir",type=Path,required=True)
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--expect-red",action="store_true")
    p.add_argument("--require-mask-normal",action="store_true",help="also verify live R53 binary MASK+normal CPU acceptance and trace refusal")
    a=p.parse_args()
    exe,work=(u.resolve() for u in (a.exe,a.proof_dir))
    if hasattr(os,"sched_setaffinity"):
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    work.mkdir(parents=True)
    scene,factor=atlas()
    if a.expect_red:
        src=write(work,"viable-atlas",scene)
        f=trace(exe,work,"prior-but-valid-raw",src)
        witness=reject(exe,work,"deny-viable-atlas",src,w=W,h=H,path="geometry")
        print(json.dumps({"sha256":sha(exe.read_bytes()),"actual_red":witness,"real_raw_exr":sha(f.read_bytes())},indent=2))
        return
    if not a.baseline:
        p.error("--baseline is needed for the unchanged outputs and independent 320-SPP references")
    prior=a.baseline.resolve()
    if a.baseline_sha256:
        assert sha(prior.read_bytes())==a.baseline_sha256
    src,raw,certified,measured=useful(exe,prior,a.ffmpeg,work,scene,factor)
    color=other_roles(exe,prior,a.ffmpeg,work,scene,raw)
    foreground_report=foreground(exe,a.ffmpeg,work,scene,raw,certified)
    indirect=secondary(exe,a.ffmpeg,work,scene,certified)
    highlight=glossy(exe,a.ffmpeg,work,scene)
    denied=gates(exe,work,scene,src,a.require_mask_normal)
    for key,cli in [("prior",prior),("candidate",exe)]:
        (work/key).mkdir()
    old=old_outputs(prior,work/"prior",scene)
    assert old==old_outputs(exe,work/"candidate",scene)
    stream=independent_streams()
    print(json.dumps({"exe_sha256":sha(exe.read_bytes()),"prior_sha256":sha(prior.read_bytes()),
                      "measured":measured,"real_other_roles":color,"tiny_foreground":foreground_report,
                      "secondary":indirect,"effective_gloss":highlight,"typed_refusals":denied,
                      "unpainted_raw_and_denoised_bit_exact":old,"stream_disjointness":stream},indent=2))

if __name__=="__main__":
    main()
