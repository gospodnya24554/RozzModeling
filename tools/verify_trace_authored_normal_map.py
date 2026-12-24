#!/usr/bin/env python3
"""Independent authored-normal CPU trace witness; no production renderer reads.

    python3 tools/verify_trace_authored_normal_map.py R143_ELF NEW_RED --red
    python3 tools/verify_trace_authored_normal_map.py R144_ELF NEW_GREEN --baseline NEW_RED
"""
import argparse
import base64
import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import zlib

W, H, SAMPLES, SEED = 79, 57, 14, 135
FLAG = "--authored-normal-map"
PROFILE = "opaque_authored_normal_map"
CHART_RGB = ((159, 181, 242), (94, 146, 250), (188, 107, 246),
             (128, 69, 244), (76, 182, 232), (171, 149, 234))
RECTS = ((-1.42, 0., -0.95, 0.95, -0.83, 1.64, 1.61, -0.54, 1.),
         (0., 1.42, -0.95, 0.95, -1.68, 0.79, 1.61, -0.54, -1.))
OCC = (0.36, 0.69, -0.28, 0.28, 0.48)
KEYS = [(i, u, v) for i in range(2) for u, v in itertools.product(range(3), range(2))]
BRIGHT = (0.54, 0.30, 1.)
OPPOSITE = (-0.54, -0.30, 1.)
BASE = (0.48, 0.53, 0.60)
TILT = (168, 155, 244)
TOLERANCES = {"chart_baked_max": 0.00002, "direct_formula_max": 0.0038, "direct_formula_mean": 0.0004,
              "wrong_no_map_mean_min": 0.012, "wrong_flip_mean_min": 0.012,
              "wrong_gamma_mean_min": 0.07, "wrong_clamp_mean_min": 0.010,
              "wrong_interpolated_filter_mean_min": 0.009,
              "secondary_baked_max": 0.00002, "secondary_tilt_mean_min": 0.008}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return path


def norm(v):
    scale = math.sqrt(sum(x * x for x in v))
    return tuple(x / scale for x in v)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def mul(x, a):
    return tuple(x * f for f in a)


def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def dot(a, b):
    return sum(a0 * b0 for a0, b0 in zip(a, b))


def png(w, h, rgb, with_srgb=True):
    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data))
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for i in range(y*w, (y+1)*w):
            rows.extend([*rgb[i], [0, 211, 109, 255, 16, 173][i % 6]])
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + (chunk(b"sRGB", b"\0") if with_srgb else b"")
            + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b""))


def b64(b):
    return base64.b64encode(b).decode("ascii")


def surface(base=BASE, roughness=.79, metallic=.0):
    return dict(base_color=base, roughness=roughness, metallic=metallic)


def obj(name, quads, material=None):
    """Populate independently named quads. No product import or render helpers."""
    pos, idx, ns, uvs, ts = [], [], [], [], []
    for rect, z, normal, uv, hand, downward in quads:
        x0, x1, y0, y1 = rect
        a = len(pos)
        pos.extend([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
        idx.extend(a + i for i in ([0, 2, 1, 0, 3, 2] if downward else [0, 1, 2, 0, 2, 3]))
        ns.extend([normal] * 4)
        if uv is not None:
            u0, u1, v0, v1 = uv
            uvs.extend([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
        if hand is not None:
            ts.extend([(1., 0., 0., hand)] * 4)
    geom = dict(kind="mesh", positions=pos, indices=idx, normals=ns)
    if uvs:
        geom["uv"] = uvs
    out = dict(id=name, position=[0., 0., 0.], geometry=geom, material=material or surface())
    if ts:
        out["normal_texture"] = dict(image=0, scale=1.,
                                     tangents_f32le=b64(b"".join(struct.pack("<4f", *t) for t in ts)))
    return out


def native(objects, images=(), direction=BRIGHT, eye=(0., 0., 4.2), target=(0., 0., 0.), fov=44.):
    return {"version":1, "objects":objects, **({"images":[b64(x) for x in images]} if images else {}),
            "camera":{"eye":eye,"target":target,"fov_y_deg":fov},
            "light":{"direction":direction,"color":[1., .85, .72],"intensity":1.8}}


def mapped_normal(rgb, hand, downward=False, method="raw"):
    if method == "gamma":
        rgb = tuple((x/255./12.92 if x/255. <= .04045 else ((x/255.+.055)/1.055)**2.4)*255. for x in rgb)
    x, y, z = (2 * v / 255. - 1. for v in rgb)
    sign = -1. if downward else 1.
    return norm((x, sign * hand * y, sign * z))


def standalone(rect, normal, z=0.):
    return (rect, z, normal, None, None, False)


def mapped_chart(occluder=False, opposite=False, scale=1.):
    quads = [(r[:4], 0., (0., 0., 1.), r[4:8], r[8], False) for r in RECTS]
    first = obj("chart", quads)
    first["normal_texture"]["scale"] = scale
    items=[first]
    if occluder:
        items.append(obj("screen", [standalone(OCC[:4], (0., 0., 1.), OCC[4])], surface((.03,.04,.05))))
    return native(items, [png(3, 2, CHART_RGB)], direction=OPPOSITE if opposite else BRIGHT)


def baked_chart(occluder=False, opposite=False, method="raw"):
    quads = []
    for x0,x1,y0,y1,u0,u1,v0,v1,hand in RECTS:
        def split(a, b, q, r, slots):
            cuts = [a + (b-a)*(i/slots-q)/(r-q)
                    for i in range(math.floor(min(q, r)*slots), math.ceil(max(q, r)*slots))
                    if min(q,r) < i/slots < max(q,r)]
            return [a,*sorted(cuts),b]
        xs, ys = split(x0,x1,u0,u1,3), split(y0,y1,v0,v1,2)
        for a,b in zip(xs,xs[1:]):
            for c,d in zip(ys,ys[1:]):
                u = u0+(u1-u0)*((a+b)*.5-x0)/(x1-x0)
                v = v0+(v1-v0)*((c+d)*.5-y0)/(y1-y0)
                iu,iv = cell(u,v)
                nh = mapped_normal(CHART_RGB[iv*3+iu],-hand if method=="flip" else hand,
                                   method=method)
                quads.append(standalone((a,b,c,d),nh))
    items=[obj("chart",quads)]
    if occluder:
        items.append(obj("screen", [standalone(OCC[:4], (0., 0., 1.), OCC[4])], surface((.03,.04,.05))))
    return native(items,direction=OPPOSITE if opposite else BRIGHT)


def simple(scale=None, direction=BRIGHT, rgba=TILT):
    rect=(-1.42,1.42,-.95,.95)
    main = obj("simple", [standalone(rect, (0.,0.,1.))] if scale is None
                 else [(rect, 0., (0.,0.,1.), (-.37,1.6,.9,-.7), 1., False)])
    if scale is not None:
        main["normal_texture"]["scale"] = scale
    return native([main], [] if scale is None else [png(1,1,[rgba])], direction=direction)


def secondary(applied):
    primary = obj("first", [standalone((.54,1.15,-.25,.25), (0.,0.,1.))],
                  surface((.92,.91,.89), .115, 1.))
    patch = (.94,1.57,-.44,.44)
    if applied=="texture":
        target = obj("bounce", [(patch,1.2,(0.,0.,-1.),(-.5,1.5,.9,-.9),1.,True)], surface())
        images = [png(1,1,[(192,134,242)])]
    else:
        n = mapped_normal((192,134,242), 1., True) if applied=="baked" else (0.,0.,-1.)
        target = obj("bounce", [(patch,1.2,n,None,None,True)], surface())
        images = []
    return native([primary,target], images, (.82,.10,-1.), eye=(0.,0.,3.), target=(.85,0.,0.), fov=6.)


def plain(scene):
    result=copy.deepcopy(scene)
    result.pop("images")
    for item in result["objects"]:
        item.pop("normal_texture",None)
        item["geometry"].pop("uv",None)
    return result


def fixtures():
    positive = {
        "chart": mapped_chart(occluder=True),
        "chart-opposite": mapped_chart(occluder=True, opposite=True),
        "chart-baked": baked_chart(occluder=True),
        "chart-opposite-baked": baked_chart(occluder=True, opposite=True),
        "chart-open-baked": baked_chart(occluder=False),
        "chart-opposite-open-baked": baked_chart(occluder=False, opposite=True),
        # Isolated plane: a strongly sideways-facing shading normal sees this
        # low light, but the geometric hemisphere must reject it everywhere.
        "geometric-backlight": simple(scale=1., direction=(1.,0.,-.12), rgba=(243,128,180)),
        "geometric-backlight-unmapped": simple(direction=(1.,0.,-.12)),
        "chart-flipped": baked_chart(occluder=True, method="flip"),
        "chart-gamma": baked_chart(occluder=True, method="gamma"),
        "simple": simple(scale=.75),
        "zero": simple(scale=0.),
        "unmapped": simple(),
        "secondary": secondary("texture"),
        "secondary-baked": secondary("baked"),
        "secondary-unmapped": secondary(None),
    }
    positive["chart-unmapped"] = plain(positive["chart"])
    inverted = copy.deepcopy(positive["chart"])
    inverted["camera"]["eye"] = (0.,0.,-4.2)
    inverted["light"]["direction"] = (-.54,-.30,-1.)
    positive["backside"] = inverted
    positive["backside-unmapped"] = plain(inverted)
    bad = {}
    def variant(name, modify, code):
        y = copy.deepcopy(positive["chart"])
        modify(y, y["objects"][0])
        bad[name] = (y, code)
    variant("missing-frame", lambda _,y:y["normal_texture"].pop("tangents_f32le"), "invalid_json")
    variant("invalid-sign", lambda _,y:y["normal_texture"].update(tangents_f32le=b64(struct.pack("<32f",*([1.,0.,0.,0.]*8)))), "unsupported_texture")
    variant("mixed-sign", lambda _,y:y["normal_texture"].update(tangents_f32le=b64(struct.pack("<32f",*([1.,0.,0.,-1.] + [1.,0.,0.,1.]*7)))), "unsupported_texture")
    variant("invalid-image", lambda _,y:y["normal_texture"].update(image=4), "invalid_texture")
    variant("invalid-blue", lambda x,_:x.update(images=[b64(png(1,1,[(184,160,127)]))]), "unsupported_texture")
    variant("invalid-scale", lambda _,y:y["normal_texture"].update(scale=2.1), "unsupported_texture")
    variant("invalid-png-bounds", lambda x,_:x.update(images=[b64(png(1025,1,[TILT]*1025))]), "invalid_json")
    variant("opaque-base-color", lambda _,y:y.update(base_color_texture={"image":0,"alpha_factor":1.}), "trace_normal_scope")
    variant("mask", lambda _,y:y.update(base_color_texture={"image":0,"alpha_factor":1.,"alpha_cutoff":.5}), "trace_normal_scope")
    variant("mr", lambda _,y:y.update(metallic_roughness_texture={"image":0}), "trace_normal_scope")
    variant("double-sided", lambda _,y:y.update(double_sided=True), "unsupported_double_sided")
    variant("authored-normal-reversed", lambda _,y:y["geometry"].update(normals=[[0.,0.,-1.]]*8), "trace_normal_frame")
    variant("uv-unbounded", lambda _,y:y["geometry"]["uv"].__setitem__(0, [129.,0.]), "trace_normal_frame")
    variant("procedural", lambda x,_:x["objects"].append({"id":"not-direct","position":[0.,0.,-4.],
                   "material":surface(),"geometry":{"kind":"box","size":[1.,1.,1.]}}), "trace_normal_scope")
    variant("water", lambda x,_:x["objects"].append({"id":"water","position":[0.,0.,-4.],
                   "material":surface(),"geometry":{"kind":"water","size":4.,"resolution":8,"amplitude":0.}}), "trace_normal_scope")
    return positive,bad


def file_exr(path):
    b = path.read_bytes()
    assert struct.unpack_from("<II",b)==(20000630,2)
    def term(i):
        j=b.index(0,i)
        return b[i:j],j+1
    i=8
    attrs = {}
    while b[i]:
        key,i=term(i)
        ty,i=term(i)
        n,=struct.unpack_from("<I",b,i)
        i+=4
        attrs[key]=ty,b[i:i+n]
        i+=n
    x0,y0,x1,y1=struct.unpack("<4i",attrs[b"dataWindow"][1])
    w,h=x1+1,y1+1
    assert (x0,y0)==(0,0) and attrs[b"compression"][1]==bytes([0])
    ch=attrs[b"channels"][1]
    assert len(ch)==55 and ch[0::18]==b"BGR\0"
    out=[]
    for y in range(h):
        j,=struct.unpack_from("<Q",b,i+1+8*y)
        row,size=struct.unpack_from("<II",b,j)
        assert row==y and size==12*w
        rgb=[struct.unpack_from(f"<{w}f",b,j+8+4*w*c) for c in (2,1,0)]
        out.extend(zip(*rgb))
    assert len(out)==w*h and all(math.isfinite(x) and x>=0. for px in out for x in px)
    return w,h,out


def file_hdr(path):
    b=path.read_bytes()
    assert b.startswith(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
    i=b.index(b"-Y ")
    end=b.index(b"\n",i)
    _,hs,_,ws=b[i:end].split()
    w,h=int(ws),int(hs)
    i=end+1
    out=[]
    for _ in range(h):
        assert b[i:i+4]==bytes([2,2,w>>8,w&255])
        i+=4
        channels=[]
        for _ in range(4):
            channel=bytearray()
            while len(channel)<w:
                n=b[i]
                i+=1
                assert n
                if n>128:
                    channel.extend([b[i]]*(n-128))
                    i+=1
                else:
                    channel.extend(b[i:i+n])
                    i+=n
            assert len(channel)==w
            channels.append(channel)
        for r,g,bv,e in zip(*channels):
            k=math.ldexp(1.,e-136) if e else 0.
            out.append((r*k,g*k,bv*k))
    assert i==len(b) and all(math.isfinite(x) and x>=0. for px in out for x in px)
    return w,h,out


def camera_ray(c, x,y):
    p=tuple(c["eye"])
    f=norm(sub(c["target"],p))
    right=norm(cross(f,(0.,1.,0.)))
    down=cross(f,right)
    step=2.*math.tan(math.radians(c["fov_y_deg"])*.5)/H
    d=norm(add(f,add(mul((x-W/2)*step,right),mul((y-H/2)*step,down))))
    return p,d


def at_z(p,d,z):
    return add(p,mul((z-p[2])/d[2],d))


def inside(rect,p, margin):
    return rect[0]+margin<p[0]<rect[1]-margin and rect[2]+margin<p[1]<rect[3]-margin


def cell(u,v):
    return math.floor((u % 1.)*3),math.floor((v % 1.)*2)


def chart_sample(s,x,y):
    eye,d=camera_ray(s["camera"],x,y)
    p=at_z(eye,d,0.)
    li=norm(s["light"]["direction"])
    near=at_z(eye,d,OCC[4])
    if inside(OCC,near,.003):
        return ("screen",),near,d,li
    if inside(OCC,near,-.008):
        return None
    blocked=at_z(p,li,OCC[4])
    shadow=inside(OCC,blocked,.004)
    if not shadow and inside(OCC,blocked,-.008):
        return None
    for i,(x0,x1,y0,y1,u0,u1,v0,v1,hand) in enumerate(RECTS):
        if inside((x0,x1,y0,y1),p,.004):
            u=u0+(u1-u0)*(p[0]-x0)/(x1-x0)
            v=v0+(v1-v0)*(p[1]-y0)/(y1-y0)
            sx,sy=cell(u,v)
            return (i,sx,sy,shadow),p,d,li,(u,v),hand
    return None


def ggx(n,wo,wi,material,light):
    """Direct analytic BRDF, with environment set to zero; not product RNG."""
    nv,nl=dot(n,wo),dot(n,wi)
    if nv<=0 or nl<=0:
        return (0.,0.,0.)
    h=norm(add(wo,wi))
    nh,vh=dot(n,h),dot(wo,h)
    alpha2=max(.055,material["roughness"])**4
    denom=1.+nh*nh*(alpha2-1.)
    distribution=alpha2/(math.pi*denom*denom)
    vis=.5/(nl*math.sqrt(alpha2+(1.-alpha2)*nv*nv)+nv*math.sqrt(alpha2+(1.-alpha2)*nl*nl))
    m=material["metallic"]
    values=[]
    for c,l in zip(material["base_color"],light["color"]):
        f0=.04*(1.-m)+m*c
        fresnel=f0+(1.-f0)*(1.-vh)**5
        values.append(light["intensity"]*l*nl*((1.-fresnel)*c*(1.-m)/math.pi + fresnel*distribution*vis))
    return tuple(values)


def direct_profiles():
    report={}
    for variant in ["chart","chart-opposite"]:
        sf=mapped_chart(occluder=True,opposite=variant.endswith("opposite"))
        rows=[]
        for y in range(H):
            for x in range(W):
                corner=[chart_sample(sf,x+dx,y+dy) for dx,dy in itertools.product((0.,1.),repeat=2)]
                s=chart_sample(sf,x+.5,y+.5)
                if (not s or s[0]==("screen",) or any(t is None or t[0]!=s[0] for t in corner)):
                    continue
                (i,j,k,shadow),p,d,li,(u,v),hand=s
                vraw=CHART_RGB[k*3+j]
                def shade(n):
                    return ggx(n,mul(-1.,d),li,sf["objects"][0]["material"],sf["light"])
                raw=(0.,0.,0.) if shadow else shade(mapped_normal(vraw,hand))
                controls={}
                if not shadow:
                    def clamp(a,n):
                        return min(n-1,max(0,math.floor(a*n)))
                    uc,vc=clamp(u,3),clamp(v,2)
                    controls["clamp"]=shade(mapped_normal(CHART_RGB[vc*3+uc],hand))
                    a,b=(u%1.)*3-.5,(v%1.)*2-.5
                    ia,ib=math.floor(a),math.floor(b)
                    da,db=a-ia,b-ib
                    blend=[0.]*3
                    for dx,dy in itertools.product((0,1),repeat=2):
                        rgb=CHART_RGB[((ib+dy)%2)*3+(ia+dx)%3]
                        f=(da if dx else 1.-da)*(db if dy else 1.-db)
                        blend=[p+f*q for p,q in zip(blend,rgb)]
                    controls["linear"]=shade(mapped_normal(blend,hand))
                rows.append(dict(pixel=y*W+x,panel=i,address=[j,k],shadow=shadow,
                                 negative_repeat=(u<0. or v<0.),position=p,expected=raw,controls=controls))
        counts={(i,j,k):sum(r["panel"]==i and r["address"]==[j,k] and not r["shadow"] for r in rows)
                for i,j,k in KEYS}
        assert min(counts.values())>=8,counts
        report[variant]=(rows,{f"{i}/{j}/{k}":n for (i,j,k),n in counts.items()})
    return report


def command(bin_path, path, target, flag=False, fmt="exr", extra=(), dim=(W,H,SAMPLES)):
    w,h,n=dim
    return [str(bin_path), "trace", "--scene", str(path), "--width", str(w), "--height", str(h),
            "--samples", str(n), "--seed", str(SEED), "--sun-angle", "0.1", "--sky-strength", "0",
            *(["--"+fmt] if fmt!="png" else []), *([FLAG] if flag else []), *extra, "--out", str(target)]


def launch(argv):
    q=subprocess.run(argv,text=True,capture_output=True,timeout=45)
    return q.returncode,json.loads(q.stdout if q.returncode==0 else q.stderr.strip().splitlines()[-1])


def error(argv,target,expected):
    status,result=launch(argv)
    assert status!=0 and result["error"]["code"] in expected,(argv,status,result,expected)
    assert not target.exists(),target
    return result


def trace_job(bin_path,src,out,flag=False,fmt="exr"):
    dest=out/(src.stem+"."+fmt)
    rc,result=launch(command(bin_path,src,dest,flag,fmt))
    assert rc==0 and result["ok"] and result["format"]==fmt and result["traced_samples"]==W*H*SAMPLES,(src,result)
    assert (result.get("trace_profile")==PROFILE)==flag,result
    assert result["backend"]=="path_trace_cpu" and dest.is_file()
    return dest


def report_delta(a,b,region):
    pairs=[abs(x-y) for i in region for x,y in zip(a[i],b[i])]
    return {"max":max(pairs),"mean":sum(pairs)/len(pairs),"rgb_scalars":len(pairs)}


def verify_race(bin_path, source, out, which):
    """Observe actual work via Linux proc CPU ticks before concurrent change."""
    target=out/f"race-{which}.png"
    private=out/f"race-{which}.scene.json"
    private.write_bytes(source.read_bytes())
    args=command(bin_path, private,target,True,"png",dim=(327,235,112))
    child=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    identity=("another writer" if which=="destination" else "replacement scene").encode()
    performed=False
    begin=time.monotonic()
    try:
        while child.poll() is None and time.monotonic()-begin<15:
            fields=Path(f"/proc/{child.pid}/stat").read_text().split(") ",1)[1].split()
            if int(fields[11])+int(fields[12])>=4:
                if which=="destination":
                    target.write_bytes(identity)
                else:
                    replacement=private.with_suffix(".replacement")
                    replacement.write_bytes(identity)
                    os.replace(replacement,private)
                performed=True
                break
            time.sleep(.002)
        stdout,stderr=child.communicate(timeout=50)
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate()
    assert performed and child.returncode != 0,(which,child.returncode,stdout,stderr)
    result=json.loads(stderr.strip().splitlines()[-1])
    if which=="destination":
        assert result["error"]["code"]=="output_changed" and target.read_bytes()==identity,result
    else:
        assert result["error"]["code"]=="source_changed" and not target.exists() and private.read_bytes()==identity,result
    assert not list(out.glob(".rozz-*.tmp"))
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("bin",type=Path)
    ap.add_argument("out",type=Path)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--red",action="store_true")
    mode.add_argument("--baseline",type=Path)
    ap.add_argument("--fixture",type=Path,help="optional exact previously shipped normal-role native chart")
    ap.add_argument("--race",action="store_true",help="Linux actual concurrent source / new-output controls")
    args=ap.parse_args()
    binary, out =args.bin.resolve(),args.out.resolve()
    out.mkdir()
    witness, errors=fixtures()
    for name,obj_ in witness.items():
        write_json(out/(name+".json"),obj_)
    for name,(obj_,_) in errors.items():
        write_json(out/(name+".json"),obj_)
    if args.fixture:
        (out/"issued-chart.json").write_bytes(args.fixture.read_bytes())
    analytic = direct_profiles()
    write_json(out/"analytic.json",{
        "tolerances":TOLERANCES,
        "coordinate_rule":"nearest floor(w*(u mod 1)), top row v=0; raw rgb / 255 linear, unit TBN",
        "analytic_formula":"Lambert + GGX single-scatter NEE, infinitesimal disk/center sample approximation",
        "center_channels":{"raw_plus":mapped_normal(TILT,1.),"raw_minus":mapped_normal(TILT,-1.),
                           "srgb_wrong":mapped_normal(TILT,1.,method="gamma")},
        "chart": {key:dict(address_counts=counts,strict_samples=rows) for key,(rows,counts) in analytic.items()},
        "settings":{"width":W,"height":H,"spp":SAMPLES,"seed":SEED,"sun_deg":.1,"sky":0.}})
    refs={}
    for name in ("unmapped","chart-unmapped","chart-baked","chart-opposite-baked",
                 "chart-flipped","chart-gamma","secondary-baked","secondary-unmapped","backside-unmapped",
                 "chart-open-baked","chart-opposite-open-baked","geometric-backlight-unmapped"):
        formats=("png","hdr","exr") if name=="unmapped" else ("exr",)
        for fmt in formats:
            path=trace_job(binary,out/(name+".json"),out,fmt=fmt)
            refs[path.name]=digest(path)
    noflag={}
    for name in ("chart","simple","zero","secondary","issued-chart"):
        if not (out/(name+".json")).exists():continue
        target=out/(name+"-noflag.exr")
        noflag[name]=error(command(binary,out/(name+".json"),target),target,{"unsupported_texture_backend"})
    receipt={"elf_sha256":digest(binary),"source_fixtures":{p.name:digest(p) for p in sorted(out.glob("*.json"))},
             "legacy_images":refs,"legacy_normal_refusals":noflag}
    if args.red:
        red={}
        for name in ("chart","chart-opposite","simple","zero","secondary","issued-chart"):
            if not (out/(name+".json")).exists():continue
            target=out/(name+".exr")
            red[name]=error(command(binary,out/(name+".json"),target,True),target,{"usage"})
        receipt["missing_optin"]=red
        write_json(out/"receipt.json",receipt)
        print("RED:",len(red),"actual opt-in refusals, ",len(refs),"actual old format images")
        return

    old=json.loads((args.baseline/"receipt.json").read_text())
    assert old["source_fixtures"]==receipt["source_fixtures"]
    assert old["legacy_images"]==refs and old["legacy_normal_refusals"]==noflag
    for name in ("chart","chart-opposite","simple","zero","secondary","backside","geometric-backlight","issued-chart"):
        if not (out/(name+".json")).exists():continue
        for fmt in (("png","hdr","exr") if name in ("simple","zero","chart") else ("exr",)):
            trace_job(binary,out/(name+".json"),out,True,fmt)
    images={p.stem:file_exr(p)[2] for p in out.glob("*.exr")}
    for fmt in ["png","hdr","exr"]:
        assert (out/f"zero.{fmt}").read_bytes()==(out/f"unmapped.{fmt}").read_bytes(),fmt
    assert (out/"backside.exr").read_bytes()==(out/"backside-unmapped.exr").read_bytes()
    # RGBE remains finite/linear and quantizes toward zero within one mantissa step.
    for name in ("chart","simple","zero"):
        _,_,rgb=file_hdr(out/(name+".hdr"))
        for raw,encoded in zip(images[name],rgb):
            m=max(raw)
            step=math.ldexp(1.,math.frexp(m)[1]-8) if m>1e-32 else m
            assert all(-1e-7 <= r-q <= step+1e-7 for r,q in zip(raw,encoded)),(raw,encoded)
    comparisons={}
    for key,(rows,counts) in analytic.items():
        a=images[key]
        b=images[key+"-baked"]
        strict=[r["pixel"] for r in rows]
        lit=[r for r in rows if not r["shadow"]]
        dark=[r for r in rows if r["shadow"]]
        # Direct light is blocked here, not all indirect illumination. The
        # scalar-material screen can reflect light onto the chart. The frozen
        # ordinary tracer sees that same bounce with the baked shading frames.
        # Removing only the screen gives a separate, brightly lit counterfactual.
        open_baked = images[key+"-open-baked"]
        sd = [r["pixel"] for r in dark]
        assert len(sd) >= 6
        dark_baked = report_delta(a,b,sd)
        assert dark_baked["max"] < 5e-7, (key,dark_baked)
        zero_ids = [i for i in sd if max(b[i]) == 0.]
        assert len(zero_ids) >= 6 and all(max(a[i]) < .000005 for i in zero_ids)
        open_min = min(x for i in sd for x in open_baked[i])
        assert open_min > .1
        blocked_fraction = max(a[i][c]/open_baked[i][c] for i in sd for c in range(3))
        assert blocked_fraction < .02, (key,blocked_fraction)
        assert min(sum(a[r["pixel"]]) for r in lit)>.15
        expected={r["pixel"]:r["expected"] for r in rows}
        pd=report_delta(a,expected,strict)
        bd=report_delta(a,b,strict)
        assert pd["max"] < TOLERANCES["direct_formula_max"] and pd["mean"] < TOLERANCES["direct_formula_mean"],(key,pd)
        assert bd["max"] < TOLERANCES["chart_baked_max"],(key,bd)
        r={"strict_pixels":len(strict),"shadow_pixels":len(dark),
           "negative_repeat_pixels":sum(r["negative_repeat"] for r in lit),"addresses":counts,
           "baked_exr":bd,"analytic_ggx":pd,"blocked_baked_exr":dark_baked,
           "blocked_black_reference_pixels":len(zero_ids),
           "blocked_max_scene_linear":max(max(a[i]) for i in sd),
           "open_min_scene_linear":open_min,"blocked_over_open_max":blocked_fraction}
        assert r["negative_repeat_pixels"]>=100
        if key=="chart":
            for ref,th in [("unmapped","no_map"),("flipped","flip"),("gamma","gamma")]:
                delta=report_delta(a,images[key+"-"+ref],[row["pixel"] for row in lit])
                assert delta["mean"] > TOLERANCES["wrong_"+th+"_mean_min"],(ref,delta)
                r["wrong_"+ref]=delta
            for ref,th in [("clamp","clamp"),("linear","interpolated_filter")]:
                wrong={row["pixel"]:row["controls"][ref] for row in lit}
                delta=report_delta(a,wrong,list(wrong))
                assert delta["mean"] > TOLERANCES["wrong_"+th+"_mean_min"],(ref,delta)
                r["wrong_"+ref]=delta
        comparisons[key]=r
    # In contrast to the two-object shadow, this lone plane has no second
    # surface. A ray below its geometric horizon must contribute nothing,
    # even though its perturbed shading normal would be strongly lit.
    below=images["geometric-backlight"]
    assert below == images["geometric-backlight-unmapped"]
    assert all(max(pixel) == 0. for pixel in below)
    sf=witness["geometric-backlight"]
    wrong=[]
    ns=mapped_normal((243,128,180),1.)
    li=norm(sf["light"]["direction"])
    for y in range(H):
        for x in range(W):
            cam = camera_ray(sf["camera"],x+.5,y+.5)
            if inside((-1.42,1.42,-.95,.95),at_z(*cam,0.),.1):
                wrong.append(ggx(ns,mul(-1.,cam[1]),li,sf["objects"][0]["material"],sf["light"])[0])
    assert len(wrong)>1000 and min(wrong)>.1, (len(wrong),min(wrong))
    comparisons["geometric-backlight"]={"black_and_exact":len(below),
            "hypothetical_shading_only_pixels":len(wrong),"wrong_min_red":min(wrong)}
    middle=[]
    sf=witness["secondary"]
    for y in range(10,H-10):
        for x in range(12,W-12):
            cam = camera_ray(sf["camera"],x+.5,y+.5)
            first,second = (at_z(*cam,z) for z in (0.,1.2))
            if inside((.54,1.15,-.25,.25),first,.04) and not inside((.94,1.57,-.44,.44),second,-.1):
                middle.append(y*W+x)
    assert len(middle)>100
    sec_baked=report_delta(images["secondary"],images["secondary-baked"],middle)
    sec_diff=report_delta(images["secondary"],images["secondary-unmapped"],middle)
    assert sec_baked["max"] < TOLERANCES["secondary_baked_max"],sec_baked
    assert sec_diff["mean"] > TOLERANCES["secondary_tilt_mean_min"],sec_diff
    comparisons["secondary"]={"direct_camera_reaches_only_untextured_primary":len(middle),
                             "baked_exr":sec_baked,"untilted_error":sec_diff}
    target=out/"must-not-publish.exr"
    rejects={}
    for name,(_,expected) in errors.items():
        rejects[name]=error(command(binary,out/(name+".json"),target,True),target,{expected})
    rejects["missing-map"]=error(command(binary,out/"unmapped.json",target,True),target,{"trace_normal_scope"})
    for name,extra in {
        "denoise":["--denoise"],"lens":["--lens-radius","0.1"],"focus":["--focus-distance","2"],
        "adaptive":["--adaptive-error",".05"],"motion":["--clip","walk"],"water-optics":["--water-optics","chart"],
        "mixed-linear":["--linear-base-color"],
    }.items():
        rejects[name]=error(command(binary,out/"chart.json",target,True,extra=extra),target,{"trace_normal_settings"})
    rejects["frame-spp"]=error(command(binary,out/"chart.json",target,True,dim=(79,57,129)),target,{"trace_normal_limit"})
    rejects["frame-area"]=error(command(binary,out/"chart.json",target,True,dim=(1921,1080,1)),target,{"trace_normal_limit"})
    rejects["frame-primary"]=error(command(binary,out/"chart.json",target,True,dim=(512,512,65)),target,{"trace_normal_limit"})
    for command_name in ("render","trace-progressive"):
        cmd=[str(binary),command_name,"--scene",str(out/"chart.json"),FLAG,"--out",str(target)]
        rejects[command_name]=error(cmd,target,{"usage","unsupported_progressive"})
    protected=out/"already-exists.exr"
    protected.write_bytes(b"keep existing")
    rc,problem=launch(command(binary,out/"chart.json",protected,True))
    assert rc!=0 and problem["error"]["code"]=="output_conflict" and protected.read_bytes()==b"keep existing"
    rejects["existing-output"]=problem
    if args.race and sys.platform.startswith("linux"):
        for which in ("destination","source"):
            rejects["late-"+which]=verify_race(binary,out/"chart.json",out,which)
    assert not list(out.glob(".rozz-*.tmp"))
    original={p.name:digest(p) for p in out.glob("*.json") if p.name in receipt["source_fixtures"]}
    assert original==receipt["source_fixtures"],(original,receipt["source_fixtures"])
    receipt.update(derived_images={p.name:digest(p) for p in out.iterdir() if p.suffix in (".exr",".hdr",".png") and not p.name.startswith("race-")},
                   comparisons=comparisons,typed_refusals=rejects,baseline_elf_sha256=old["elf_sha256"])
    write_json(out/"receipt.json",receipt)
    print("GREEN:",len(comparisons),"analytic/exact comparison families,",len(rejects),"typed refusal controls")


if __name__=="__main__":
    main()
