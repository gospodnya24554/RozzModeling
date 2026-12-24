#!/usr/bin/env python3
"""Binary MASK final CPU trace checked against independently physically cut R56 EXRs."""
import argparse
import base64
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
import subprocess
import zipfile
import zlib

ARCHIVE = "0b623dcce21ec5f2456fddb29ac27bb69cf0ff2e3f6d604df9dddbd4fb88f9e7"
EXE_SHA = "e9fe298b48d9d67b929dd5264ebb351e824397f25647797565f4f2e076b60e65"
SEED = 1838497120
W, H = 93, 55
SAMPLES = 12
CAMERA = dict(eye=[0,0,6],target=[0,0,0],fov_y_deg=48)
SUN = dict(direction=[2.5,0,1],color=[1,1,1],intensity=3.4)
NO_SUN = dict(SUN,intensity=0)
PATTERN = (255,254,0,128,127,255)
PANEL = (.82,.115,.048)
RECEIVER = (.47,.49,.54)
SENTINEL = b"known previous EXR result, do not modify"
MASK_VISITS = {}
SPAN = (-1.5,-1.,1.5,1.)
DEFAULT_UV=(0.,0.,1.,1.)


def sha(bytes_):
    return hashlib.sha256(bytes_).hexdigest()


def f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def png(w,h,pixels):
    channels=len(pixels[0])
    assert len(pixels)==w*h and channels in (3,4)
    def chunk(tag,d):
        return struct.pack(">I",len(d))+tag+d+struct.pack(">I",zlib.crc32(tag+d))
    rows=b"".join(b"\0"+b"".join(bytes(x) for x in pixels[y*w:(y+1)*w]) for y in range(h))
    ihdr=struct.pack(">IIBBBBB",w,h,8,2 if channels==3 else 6,0,0,0)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",ihdr)+chunk(b"sRGB",b"\0")+chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b"")


def b64(x):
    return base64.b64encode(x).decode("ascii")


def alpha_rule(byte,factor,cutoff):
    return f32(f32(byte/255)*f32(factor))>=f32(cutoff)


def scene(objects,light=SUN,cam=CAMERA,images=()):
    return dict(version=1,camera=cam,light=light,objects=objects,images=list(map(b64,images)))


def rect(name,box,z,color,rough=.76,metal=0.,uv=None,paint=None):
    l,b,r,t=box
    p={"id":name,"position":[0.,0.,0.],
       "geometry":{"kind":"mesh","positions":[[l,b,z],[r,b,z],[r,t,z],[l,t,z]],
                   "indices":[0,1,2,0,2,3],"normals":[[0.,0.,1.]]*4},
       "material":{"base_color":color,"metallic":metal,"roughness":rough}}
    if uv is not None:
        u0,v0,u1,v1=uv
        p["geometry"]["uv"]=[[u0,v1],[u1,v1],[u1,v0],[u0,v0]]
    if paint is not None:
        p["base_color_texture"]=paint
    return p


def rect_points(name,positions,z,color):
    return rect(name,positions,z,color)


def img():
    return png(3,2,[(255,255,255,a) for a in PATTERN])


def bind(factor,cutoff=None):
    p=dict(image=0,alpha_factor=factor)
    if cutoff is not None:
        p["alpha_cutoff"]=cutoff
    return p


def split_axis(a,b,n):
    return sorted({a,b,*(i/n for i in range(math.floor(a*n)+1,math.ceil(b*n)))})


def alpha_at(u,v):
    return PATTERN[math.floor((v%1)*2)*3+math.floor((u%1)*3)]


def point_at(box,uv,u,v):
    l,b,r,t=box
    u0,v0,u1,v1=uv
    return l+(u-u0)/(u1-u0)*(r-l),t-(v-v0)/(v1-v0)*(t-b)


def cuts(name,box,z,color,factor,cutoff,uv=DEFAULT_UV):
    # Independent physical geometry: intersect chart extent with a repeated
    # analytic texel grid; only genuinely covered cells have triangles.
    us=split_axis(uv[0],uv[2],3); vs=split_axis(uv[1],uv[3],2)
    result=[]
    for j,(v0,v1) in enumerate(zip(vs,vs[1:])):
        for i,(u0,u1) in enumerate(zip(us,us[1:])):
            a=alpha_at((u0+u1)/2,(v0+v1)/2)
            if alpha_rule(a,factor,cutoff):
                l,t=point_at(box,uv,u0,v0)
                r,b=point_at(box,uv,u1,v1)
                result.append(rect_points(f"{name}-{i}-{j}",(l,b,r,t),z,color))
    return result


def cli(exe, cwd, *args, deny=False):
    cmd=[str(exe),*map(str,args)]
    p=subprocess.run(cmd,capture_output=True,cwd=cwd,timeout=25)
    if deny:
        assert p.returncode and not p.stdout,(cmd,p.returncode,p.stdout,p.stderr)
        j=json.loads(p.stderr)
        code="unsupported_texture_backend" if deny is True else deny
        assert j["ok"] is False and j["error"]["code"]==code,j
        return j["error"]
    assert p.returncode==0 and not p.stderr,(cmd,p.returncode,p.stdout,p.stderr)
    j=json.loads(p.stdout)
    assert j["ok"],j
    return j


def write(work,name,doc):
    f=work/(name+".json")
    f.write_text(json.dumps(doc,separators=(",",":")),encoding="utf8")
    return f


def draw(exe,work,src,label,*,w=W,h=H,sp=SAMPLES,seed=SEED,sky=1.,ext="exr",denoise=False):
    out=work/(label+"."+ext)
    saved=src.read_bytes()
    j=cli(exe,work,"trace","--scene",src,"--out",out,"--width",w,"--height",h,"--samples",sp,"--seed",seed,
          "--sun-angle",.1,"--sky-strength",sky,*(() if ext=="png" else ("--"+ext,)),
          *(("--denoise",) if denoise else ()))
    assert j["traced_samples"]==w*h*sp and j["format"]==ext and j["backend"]=="path_trace_cpu",j
    if label.startswith("actual-mask-"):
        assert 0 < j["mask_bvh_visits"] <= 64_000_000,j
        MASK_VISITS[label]=j["mask_bvh_visits"]
    else:
        assert "mask_bvh_visits" not in j,j
    assert src.read_bytes()==saved
    return out


def reject(exe,work,src,label):
    present=work/(label+"-present.exr")
    absent=work/(label+"-absent.exr")
    present.write_bytes(SENTINEL)
    snap=set(work.iterdir())
    saved=src.read_bytes()
    message=[]
    for f in (present,absent):
        message.append(cli(exe,work,"trace","--scene",src,"--out",f,"--width",W,"--height",H,
                           "--samples",SAMPLES,"--seed",SEED,"--sun-angle",.1,"--exr",deny=True))
    assert present.read_bytes()==SENTINEL and src.read_bytes()==saved and not absent.exists()
    assert set(work.iterdir())==snap and message[0]==message[1] and message[0]["path"]=="geometry"
    return message[0]


def rgb(ffmpeg,file,w=W,h=H):
    raw=subprocess.check_output([ffmpeg,"-hide_banner","-loglevel","error","-threads","1","-i",str(file),
                                 "-frames:v","1","-threads","1","-f","rawvideo","-pix_fmt","gbrpf32le","-"],timeout=20)
    n=w*h
    assert len(raw)==12*n
    planes=[struct.unpack_from("<"+"f"*n,raw,4*n*k) for k in (2,0,1)]
    out=[tuple(x) for x in zip(*planes)]
    assert all(math.isfinite(q) and q>=0 for x in out for q in x)
    return out,sha(raw)


def pixel(x,y,z,cam=CAMERA,w=W,h=H):
    half=(cam["eye"][2]-z)*math.tan(math.radians(cam["fov_y_deg"]/2))
    i,j=round(w*.5+(x/half*h*.5)-.5),round(h*.5-(y/half*h*.5)-.5)
    assert 0<=i<w and 0<=j<h,(x,y,z,i,j)
    return [i,j]


def value(frame,point,w=W):
    return frame[point[1]*w+point[0]]


def delta(a,b):
    return max(abs(x-y) for x,y in zip(a,b))


def luma(a):
    return sum(x*q for x,q in zip(a,(.2126,.7152,.0722)))


def light_footprint(px,receiver_z,plane_z):
    """Analytic conservative rectangle, not renderer's BVH/sampler."""
    half=(CAMERA["eye"][2]-receiver_z)*math.tan(math.radians(CAMERA["fov_y_deg"]/2))
    x0,x1=((p-W*.5)*half*2/H for p in (px[0],px[0]+1))
    y0,y1=((H*.5-p)*half*2/H for p in (px[1]+1,px[1]))
    dz=plane_z-receiver_z
    # Sun disk of .1 degrees around normalized (2.5,0,1). 0.016 per
    # metre is above the tangent slope variation in both axes here.
    eps=abs(dz)*.016
    return (x0+2.5*dz-eps,y0-eps,x1+2.5*dz+eps,y1+eps)


def inside(inner,outer):
    return inner[0]>outer[0] and inner[1]>outer[1] and inner[2]<outer[2] and inner[3]<outer[3]


def primary(exe,ffmpeg,work,candidate=None):
    receiver_z=-.8
    receiver=rect("stable-receiver-anchor",(-8.,-3.,8.,3.),receiver_z,RECEIVER)
    mask=rect("actual-alpha-plate",SPAN,0,PANEL,uv=DEFAULT_UV,paint=bind(.5,.5))
    front=cuts("physical-alpha",SPAN,0,PANEL,.5,.5)
    assert len(front)==2
    target_x,target_y,target_z=1.625,.5,.65
    blocker_box=(target_x-.31,target_y-.23,target_x+.31,target_y+.23)
    blocker=rect("farther-sun-blocker",blocker_box,target_z,(.27,.39,.72))
    masked_src=write(work,"mask-front-with-far-sun-blocker",scene([receiver,mask,blocker],images=[img()]))
    masked_open=write(work,"mask-front-without-far-sun-blocker",scene([receiver,mask],images=[img()]))
    refs={}
    for name,objects in (
        ("cut-holes+hidden-blocker",[receiver,*front,blocker]),("cut-holes-open",[receiver,*front]),
        ("all-solid",[receiver,rect("all-solid",SPAN,0,PANEL)]),("whole-front-removed",[receiver])):
        panel=write(work,name,scene(objects))
        refs[name]=rgb(ffmpeg,draw(exe,work,panel,name,sky=0))
    kept_front=pixel(-1.,.5,0)
    removed_front=pixel(0.,.5,0)
    hidden_shadow=pixel(-2.,.5,receiver_z)
    visible_shadow=pixel(-3.,.5,receiver_z)
    always_lit=pixel(-2.,-.5,receiver_z)
    # Certified through a transparent texel then a farther accepted blocker.
    assert inside(light_footprint(hidden_shadow,receiver_z,0),(-.5,0,.5,1.))
    assert inside(light_footprint(hidden_shadow,receiver_z,target_z),blocker_box)
    assert inside(light_footprint(visible_shadow,receiver_z,0),(-1.5,0,-.5,1.))
    assert inside(light_footprint(always_lit,receiver_z,0),(-.5,-1,.5,0.))
    far=refs["cut-holes+hidden-blocker"][0]
    cut=refs["cut-holes-open"][0]
    solid=refs["all-solid"][0]
    removed=refs["whole-front-removed"][0]
    for pt,expected in ((kept_front,solid),(removed_front,removed)):
        assert delta(value(cut,pt),value(expected,pt))<.002,(pt,value(cut,pt),value(expected,pt))
    assert delta(value(solid,removed_front),value(removed,removed_front))>.07
    a,b,c,d=(luma(value(frame,pt)) for frame,pt in
             ((far,hidden_shadow),(cut,hidden_shadow),(far,visible_shadow),(far,always_lit)))
    assert b>.09 and d>.09 and a < b*.20 and c < d*.20,(a,b,c,d)
    green=[]
    if candidate is not None:
        for label,src,ref in (("far",masked_src,far),("open",masked_open,cut)):
            out=draw(candidate,work,src,"actual-mask-primary-"+label,sky=0)
            pixels,dig=rgb(ffmpeg,out)
            maxerr=max(delta(value(pixels,q), value(ref,q))
                       for q in (kept_front,removed_front,hidden_shadow,visible_shadow,always_lit))
            reference="cut-holes+hidden-blocker" if label=="far" else "cut-holes-open"
            cut_exr=work/(reference+".exr")
            assert maxerr==0 and dig==refs[reference][1] and out.read_bytes()==cut_exr.read_bytes(),(label,maxerr,dig)
            green.append({"label":label,"actual_linear_sha256":dig,"cut_geometry_probe_max_error":maxerr})
        for ext in ("png","hdr"):
            actual_format=draw(candidate,work,masked_src,"actual-mask-primary-far-"+ext,sky=0,ext=ext)
            physical_format=draw(exe,work,work/"cut-holes+hidden-blocker.json","physical-primary-far-"+ext,sky=0,ext=ext)
            assert actual_format.read_bytes()==physical_format.read_bytes(),ext
        # Same fixture truly imports as a painted MASK in CPU preview too.
        for scene_in,physical in ((masked_src,work/"cut-holes+hidden-blocker.json"),
                                  (masked_open,work/"cut-holes-open.json")):
            frames=[]
            for name,path in (("mask",scene_in),("cut",physical)):
                target=work/(scene_in.stem+"-cpu-"+name+".png")
                cli(candidate,work,"render","--backend","cpu","--scene",path,"--out",target,"--width",W,"--height",H)
                frames.append(subprocess.check_output([ffmpeg,"-v","error","-threads","1","-i",str(target),
                    "-frames:v","1","-threads","1","-f","rawvideo","-pix_fmt","rgb24","-"],timeout=20))
            for x,y in (kept_front,removed_front,hidden_shadow,visible_shadow,always_lit):
                i=(y*W+x)*3
                assert frames[0][i:i+3]==frames[1][i:i+3],(scene_in,x,y)
    return {"actual_mask_matches":green,"r56_refusals":[reject(exe,work,masked_src,"red-primary-far"),
                            reject(exe,work,masked_open,"red-primary-open")],
            "independent_physical_cut_objects":[p["id"] for p in front],
            "rgb_sha256":{name: q[1] for name,q in refs.items()},
            "camera_probes": {"covered": [kept_front,value(cut,kept_front)],
                              "hole": [removed_front,value(cut,removed_front)]},
            "sun_probe_hidden_projected_pixel":hidden_shadow,"same_lighting_sky_zero":True,
            "sun_only_linear_Y_far_blocker_open_sibling_kept": [a,b,d,c]}


def alias(exe,ffmpeg,work,candidate=None):
    bg=rect("unchanged-first-anchor",(-7.,-3.,7.,3.),-.8,RECEIVER)
    uv=(-1.25,-.5,.75,1.5)
    boxes=((-3.4,-.85,-1.6,.85),(-.9,-.85,.9,.85),(1.6,-.85,3.4,.85))
    atop=.5
    exact=f32(f32(128/255)*atop)
    b=(bind(atop,.5),bind(atop,exact),bind(0.))
    panels=[rect(f"shared-{j}",box,0,PANEL,uv=uv,paint=paint) for j,(box,paint) in enumerate(zip(boxes,b))]
    baked=[*cuts("first-255",boxes[0],0,PANEL,.5,.5,uv),
           *cuts("second-128",boxes[1],0,PANEL,.5,exact,uv),
           rect("old-opaque-all",boxes[2],0,PANEL)]
    assert not alpha_rule(127,.5,exact) and alpha_rule(128,.5,exact)
    source=write(work,"shared-alpha-image",scene([bg,*panels],NO_SUN,images=[img()]))
    frame=write(work,"shared-alpha-cut-reference",scene([bg,*baked],NO_SUN))
    oi=write(work,"shared-alpha-only-old-opaque",scene([bg,panels[-1]],NO_SUN,images=[img()]))
    all_open=write(work,"shared-all-open",scene([bg],NO_SUN))
    all_solid=write(work,"shared-all-solid",scene([bg,*[rect(f"solid-{j}",box,0,PANEL) for j,box in enumerate(boxes)]],NO_SUN))
    actual,dc=rgb(ffmpeg,draw(exe,work,frame,"shared-physical",sky=1))
    opaque,do=rgb(ffmpeg,draw(exe,work,oi,"shared-old-opaque",sky=1))
    open_ref,_=rgb(ffmpeg,draw(exe,work,all_open,"shared-open",sky=1))
    solid_ref,_=rgb(ffmpeg,draw(exe,work,all_solid,"shared-solid",sky=1))
    # Wrap from negative U into first column, V into second row, exactly alpha 128.
    u,v=-.818,.753
    assert alpha_at(u,v)==128
    coords=[pixel(*point_at(box,uv,u,v),0) for box in boxes]
    a=[value(actual,p) for p in coords]
    expected=[value(open_ref,coords[0]),value(solid_ref,coords[1]),value(opaque,coords[2])]
    # The retained neighboring cells *really occlude indirect skydome
    # transport* at the opening. A globally open plate is not a numeric
    # oracle for that patch. Certify the real camera footprint and distinguish
    # blue receiver visibility from the incorrect solid red plate. The two
    # kept cases have independent real solid and legacy-OPAQUE numeric controls.
    half=CAMERA["eye"][2]*math.tan(math.radians(CAMERA["fov_y_deg"]/2))
    for (l,b,r,t), (px,py) in zip(boxes,coords):
        u0,v0,u1,v1=uv
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            x=(px+dx-W*.5)*half*2/H
            y=(H*.5-py-dy)*half*2/H
            assert l<x<r and b<y<t and alpha_at(u0+(x-l)/(r-l)*(u1-u0),v0+(t-y)/(t-b)*(v1-v0))==128
    assert a[0][2]>1.5*a[0][0] and value(solid_ref,coords[0])[0]>3*value(solid_ref,coords[0])[2]
    assert all(delta(x,y)<.003 for x,y in zip(a[1:],expected[1:])),(a,expected)
    assert delta(a[0],value(solid_ref,coords[0]))>.06 and delta(a[1],value(open_ref,coords[1]))>.06
    green=None
    if candidate is not None:
        shared=draw(candidate,work,source,"actual-mask-shared",sky=1)
        raw,digest=rgb(ffmpeg,shared)
        expected_error=max(delta(value(raw,p),value(actual,p)) for p in coords)
        assert expected_error==0 and digest==dc and shared.read_bytes()==(work/"shared-physical.exr").read_bytes(),(expected_error,coords)
        green={"actual_linear_sha256":digest,"cut_geometry_probe_max_error":expected_error}
    return {"actual_mask_matches":green,"r56_refusal":reject(exe,work,source,"red-shared"),
            "alpha128_in_negative_repeat": [u,v],"factor":[.5,.5,0.],
            "cutoff":[.5,exact,None],"binds_same_image_index":[p["base_color_texture"]["image"] for p in panels],
            "physical_rgb_probes":a,"diagnostic_whole_open_kept_old_opaque":expected,"rgb_sha256":[dc,do]}


def ties(exe,ffmpeg,work,candidate=None):
    bg=rect("stable-anchor",(-4.,-3.,4.,3.),-.8,RECEIVER)
    fixed=(.51,.30,.51,.30) # alpha254, below factor .5/cutoff .5
    solid=(.12,.25,.12,.25) # alpha255, exactly equal to cutoff
    hidden=[rect(f"transparent-tie-{i}",SPAN,.1,(.08,.52,.88),uv=fixed,paint=bind(.5,.5)) for i in range(9)]
    keep=rect("kept-exactly-at-same-t",SPAN,.1,PANEL,uv=solid,paint=bind(.5,.5))
    behind=rect("far-distinct-panel",(-2.,-1.4,2.,1.4),-.3,(.06,.69,.085))
    reference=write(work,"tie-physical-cut",scene([bg,behind,rect("actual-kept",SPAN,.1,PANEL)],NO_SUN))
    second=write(work,"tie-genuine-deeper-only",scene([bg,behind],NO_SUN))
    a,ah=rgb(ffmpeg,draw(exe,work,reference,"tie-physical-cut"))
    b,bh=rgb(ffmpeg,draw(exe,work,second,"tie-genuine-deeper-only"))
    point=pixel(-.27,.26,.1)
    assert delta(value(a,point),value(b,point))>.10,(value(a,point),value(b,point))
    refused=[]
    for name,order in (("holes-first",[*hidden,keep]),("kept-first",[keep,*reversed(hidden)])):
        f=write(work,"nearest-tie-"+name,scene([bg,behind,*order],NO_SUN,images=[img()]))
        refused.append(reject(exe,work,f,"red-tie-"+name))
        if candidate is not None:
            exact=draw(candidate,work,f,"actual-mask-tie-"+name)
            cut=work/"tie-physical-cut.exr"
            assert exact.read_bytes()==cut.read_bytes(),(name,sha(exact.read_bytes()),sha(cut.read_bytes()))
    assert len(hidden)*2>=18 and all(p["geometry"]["positions"]==keep["geometry"]["positions"] for p in hidden)
    return {"actual_tie_transparent_triangles":len(hidden)*2,"accepted_tie_quads":1,
            "semantic_tie_not_z_fight":True,"fixture_world_point":point,
            "physical_selected_and_farther_only": [value(a,point),value(b,point)],
            "rgb_sha256":[ah,bh],"r56_refusals":refused}


def secondary(exe,ffmpeg,work,candidate=None):
    cam=dict(eye=[0.,0.,3.],target=[0.,0.,0.],fov_y_deg=40)
    w,h=51,39
    mirror=rect("first-anchor-mirror",(-2.,-1.55,2.,1.55),0.,(.88,.87,.85),rough=.105,metal=1.)
    target=rect("far-painted-reference",(-1.4,-1.1,1.4,1.1),4.61,(.83,.095,.028),rough=.82)
    chosen_transparent_uv=(.91,.23,.91,.23)
    chosen_kept_uv=(.11,.23,.11,.23)
    assert alpha_at(*chosen_transparent_uv[:2])==0 and alpha_at(*chosen_kept_uv[:2])==255
    hidden=[rect(f"above-camera-alpha-layer-{j}",(-2.1,-1.85,2.1,1.85),3.14+j*.15,
                 (.035,.58,.76),uv=chosen_transparent_uv,paint=bind(.5,.5)) for j in range(9)]
    turned_on=copy.deepcopy(hidden[-1])
    turned_on["id"]="far-layer-became-visible"
    turned_on["geometry"]["uv"]=[[.11,.23]]*4
    turned_on["material"]["base_color"]=(.04,.69,.13)
    green=rect("physical-kept-sheet",(-2.1,-1.85,2.1,1.85),3.14+8*.15,(.04,.69,.13))
    incorrect=copy.deepcopy(hidden[0])
    incorrect["id"]="wrongly-solid-first-sheet"
    incorrect["base_color_texture"]={"image":0,"alpha_factor":0}
    # Sun off, behind-camera sheets; change cannot be a primary hit or NEE.
    assert all(p["geometry"]["positions"][0][2]>cam["eye"][2] for p in [*hidden,turned_on,target])
    a=write(work,"nine-transparent-rear-layers",scene([mirror,target,*hidden],NO_SUN,cam,[img()]))
    b=write(work,"eight-transparent-then-far-kept",scene([mirror,target,*hidden[:-1],turned_on],NO_SUN,cam,[img()]))
    cases={}
    for name,objects,tables in (
        ("deep-cut-reveal-target",[mirror,target],()),
        ("deep-cut-reveal-sky",[mirror],()),
        ("deep-far-layer-physically-kept",[mirror,target,green],()),
        ("deep-wrong-opaque-first",[mirror,target,incorrect],[img()]),
    ):
        p=write(work,name,scene(objects,NO_SUN,cam,tables))
        cases[name]=rgb(ffmpeg,draw(exe,work,p,name,w=w,h=h),w,h)
    pt=[w//2,h//2]
    values=[value(case[0],pt,w) for case in cases.values()]
    r,g,blue=values[0]
    assert r>2*g and r>2*blue and max(values[0])>.07,values
    assert min(delta(values[0],p) for p in values[1:])>.035,values
    assert values[2][1]>2*values[2][0] and delta(values[2],values[3])>.05,values
    if candidate is not None:
        for label,src,ref in (("reflect-target",a,"deep-cut-reveal-target"),
                              ("reflect-far-kept",b,"deep-far-layer-physically-kept")):
            actual=draw(candidate,work,src,"actual-mask-"+label,w=w,h=h)
            expected=work/(ref+".exr")
            assert actual.read_bytes()==expected.read_bytes(),(label,sha(actual.read_bytes()),sha(expected.read_bytes()))
    return {"actual_mask_exact_including_secondary_rng":candidate is not None,
            "r56_refusals":[reject(exe,work,a,"red-deep-target"),reject(exe,work,b,"red-deep-kept")],
            "mask_layers":len(hidden),"actual_layer_alpha":0,"unrelated_opaque_texels_in_png":True,
            "cutoff_and_factor":[.5,.5],"sample_probe":pt,"same_light_sun_disabled":True,
            "four_independent_raw_exr_controls RGB":[(k,values[j]) for j,k in enumerate(cases)],
            "rgb_sha256":{k:q[1] for k,q in cases.items()}}


def positive_entry_red(prior,work):
    source=write(work,"earliest-valid-mask",
        scene([rect("stable-receiver",(-4.,-3.,4.,3.),-.8,RECEIVER),
               rect("binary-mask",SPAN,0,PANEL,uv=DEFAULT_UV,paint=bind(.5,.5))],NO_SUN,images=[img()]))
    return draw(prior,work,source,"actual-mask-earliest-positive")


def gates(exe,prior,ffmpeg,work):
    base=scene([rect("masked",SPAN,0,PANEL,uv=DEFAULT_UV,paint=bind(.5,.5)),
               rect("opaque-authored",(-6.,-3.,6.,3.),-.8,RECEIVER)],NO_SUN,images=[img()])
    src=write(work,"valid-mask-for-limit-checks",base)
    bad=[]
    for label,args,code,path in (
        ("denoise",("--denoise",),"unsupported_texture_backend","geometry"),
        ("lens",("--lens-radius",.03),"unsupported_texture_backend","geometry"),
        ("adaptive",("--adaptive-error",.06,"--samples",16),"unsupported_texture_backend","geometry"),
        ("clip",("--clip","walk"),"unsupported_texture_backend","geometry"),
        ("water",("--water-optics","ocean"),"unsupported_texture_backend","geometry"),
        ("shore",("--water-optics","ocean","--shore-foam","island"),"unsupported_texture_backend","geometry"),
        ("area",("--width",1921,"--height",1080),"trace_mask_frame_limit","frame"),
        ("spp",("--samples",65),"trace_mask_frame_limit","frame"),
        ("primary",("--width",1920,"--height",1080,"--samples",9),"trace_mask_frame_limit","frame"),
    ):
        bad.append((label,src,args,code,path))
    mr=copy.deepcopy(base)
    m=mr["objects"][1]
    m["geometry"]["uv"]=[[0,1],[1,1],[1,0],[0,0]]
    m["metallic_roughness_texture"]={"image":0}
    bad.append(("another-opaque-mr",write(work,"mixed-other-mr",mr),(),"unsupported_texture_backend","geometry"))
    procedural=copy.deepcopy(base)
    procedural["objects"][1]["geometry"]={"kind":"sphere","radius":.6,"segments":16}
    bad.append(("procedural",write(work,"mixed-procedural",procedural),(),"unsupported_texture_backend","geometry"))
    lots=copy.deepcopy(base)
    for i in range(127):
        t=copy.deepcopy(lots["objects"][1]);t["id"]=f"extra-{i}"
        lots["objects"].append(t)
    assert len(lots["objects"])==129
    bad.append(("geometry-count",write(work,"too-many-meshes",lots),(),"trace_mask_geometry_limit","geometry"))
    normal=copy.deepcopy(base)
    normal["light"]["intensity"]=2.
    normal["objects"][0]["normal_texture"]={"image":1,"scale":1.,
        "tangents_f32le":b64(struct.pack("<4f",1,0,0,1)*4)}
    normal["images"].append(b64(png(1,1,[(182,98,218)])))
    mask_and_normal=write(work,"old-r53-mask-plus-normal",normal)
    clip=copy.deepcopy(normal);clip["objects"][0].pop("normal_texture")
    old_mask=write(work,"old-mask-only-normal-control",clip)
    raster=[]
    for i,source in enumerate((old_mask,mask_and_normal)):
        out=work/f"normal-raster-control-{i}.png"
        cli(exe,work,"render","--backend","cpu","--scene",source,"--out",out,"--width",W,"--height",H)
        raster.append(out.read_bytes())
    assert raster[0]!=raster[1],"old CPU MASK+normal must retain its visible shading"
    bad.append(("mask-normal-trace",mask_and_normal,(),"unsupported_texture_backend","geometry"))
    result={}
    for label,source,args,code,path in bad:
        existing=work/(label+"-refuse-present.exr")
        absent=work/(label+"-refuse-absent.exr")
        existing.write_bytes(SENTINEL)
        before=set(work.iterdir()); inp=source.read_bytes()
        missing=[]
        for out in (existing,absent):
            # Flags are passed exactly once; only specify small defaults when
            # not testing the dimension and sample count boundaries.
            resolution=() if "--width" in args else ("--width",13,"--height",11)
            ns=() if "--samples" in args else ("--samples",4)
            j=cli(exe,work,"trace","--scene",source,"--out",out,"--exr",*resolution,*ns,*args,deny=code)
            assert j["path"]==path,j
            missing.append(j)
        assert existing.read_bytes()==SENTINEL and not absent.exists() and set(work.iterdir())==before
        assert source.read_bytes()==inp and missing[0]==missing[1]
        result[label]=missing[0]
    progress_png=work/"mask-progressive-must-not-exist.png"
    folder=work/"mask-progressive-must-not-mkdir"
    j=cli(exe,work,"trace-progressive","--scene",src,"--out",progress_png,"--preview-dir",folder,
          "--width",13,"--height",11,deny="unsupported_progressive")
    assert not progress_png.exists() and not folder.exists()
    result["progressive"]=j
    # MASK keeps-all isn't an escape hatch for the cap/profile. It still
    # shades exactly like the old opaque binding, even with alphaFactor=0.
    kept=copy.deepcopy(base); old=copy.deepcopy(base)
    kept["objects"][0]["base_color_texture"]=bind(0.,0.)
    old["objects"][0]["base_color_texture"]=bind(0.)
    allowed=write(work,"mask-all-kept-zero-cutoff",kept)
    opaque=write(work,"old-opaque-zero-factor-twin",old)
    new=draw(exe,work,allowed,"actual-mask-keeps-all")
    old=draw(prior,work,opaque,"opaque-twin-previous")
    assert new.read_bytes()==old.read_bytes()
    result["keeps_all_raw_matches_old_opaque"]=sha(new.read_bytes())
    return result


def saved_pose_precedence(exe, work):
    # Exact legal authored pose from the R60 native round-trip tests. Both
    # ordinary and MASK final trace refuse to silently lose it before BVH.
    project=Path(__file__).resolve().parents[1]
    doc=json.loads((project/"examples/human.scene.json").read_bytes())
    actor=doc["objects"][0]
    actor["geometry"]["joint_pose"]={"joint":"lowerarm01.R","axis":[0,0,1],
        "angle_deg":15,"base_clip":"wave","base_seconds":0.48749998211860657}
    mixed=copy.deepcopy(doc)
    mixed["images"]=[b64(img())]
    mixed["objects"].append(rect("mask-near-saved-pose",SPAN,.1,PANEL,uv=DEFAULT_UV,paint=bind(.5,.5)))
    result={}
    for label,fixture in (("raw",doc),("mask",mixed)):
        f=write(work,"saved-pose-"+label,fixture)
        assert cli(exe,work,"inspect","--scene",f)["geometry_scope"]=="bind_only"
        past=work/("saved-pose-"+label+"-past.exr")
        absent=work/("saved-pose-"+label+"-absent.exr")
        past.write_bytes(SENTINEL)
        before=set(work.iterdir())
        for out in (past,absent):
            j=cli(exe,work,"trace","--scene",f,"--width",13,"--height",11,"--samples",4,
                  "--exr","--out",out,deny="saved_joint_pose_required")
            assert j["path"]==actor["id"],j
            result[label]=j
        assert past.read_bytes()==SENTINEL and not absent.exists() and set(work.iterdir())==before
    f=work/"saved-pose-mask.json"
    target=work/"saved-pose-progressive-absent.png"
    preview=work/"saved-pose-progressive-no-dir"
    j=cli(exe,work,"trace-progressive","--scene",f,"--width",13,"--height",11,"--out",target,
          "--preview-dir",preview,deny="saved_joint_pose_required")
    assert j["path"]==actor["id"] and not target.exists() and not preview.exists(),j
    result["progressive"]=j
    return result


def old_exact(exe,work,previous):
    ans={}
    f=previous/"candidate/untouched-unpainted.json"
    g=previous/"filtered-atlas.json"
    for folder, p, pref in [(previous/"candidate",f,"untouched-unpainted"),(previous,g,"atlas")]:
        for mode in ("raw","denoised"):
            old_mode="denoise" if pref=="atlas" and mode=="denoised" else mode
            for ext in ("png","hdr","exr"):
                old=folder/(f"{pref}-{old_mode}."+ext)
                new=draw(exe,work,p,"opaque-still-exact-"+pref+"-"+mode,w=49,h=37,
                         seed=13562944058012698994,ext=ext,denoise=mode=="denoised")
                assert new.read_bytes()==old.read_bytes(),(old,new)
                ans[f"{pref}-{mode}.{ext}"]=sha(new.read_bytes())
    return ans


def exact_archive(path,tree):
    digest=sha(path.read_bytes()); assert digest==ARCHIVE
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names=set()
        for m in z.infolist():
            q=Path(m.filename)
            assert q.parts[0]=="RozzModeling-recovery-56" and not q.is_absolute() and ".." not in q.parts
            assert not m.is_dir() and not stat.S_ISLNK(m.external_attr>>16)
            rel=Path(*q.parts[1:])
            assert rel not in names and (tree/rel).read_bytes()==z.read(m),rel
            names.add(rel)
    return {"verified_r56_archive_members":len(names),"archive_sha256":digest}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine",type=Path)
    p.add_argument("--baseline",type=Path)
    p.add_argument("--old-proof",type=Path,required=True)
    p.add_argument("--proof-dir",type=Path,required=True)
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--stage",type=Path)
    p.add_argument("--archive",type=Path)
    p.add_argument("--expect-red",action="store_true")
    p.add_argument("--require-saved-pose",action="store_true",help="require retained R60 saved-pose guards for normal/MASK/progressive trace")
    a=p.parse_args()
    engine,work,previous=(x.resolve() for x in (a.engine,a.proof_dir,a.old_proof))
    if hasattr(os,"sched_setaffinity"):
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    work.mkdir(parents=True)
    archive=None
    if a.archive or a.stage:
        assert a.archive and a.stage
        archive=exact_archive(a.archive.resolve(),a.stage.resolve())
    if a.expect_red:
        assert sha(engine.read_bytes())==EXE_SHA
        prior,candidate=engine,None
    else:
        if not a.baseline:
            p.error("--baseline exact R56 CLI is needed for physically cut references")
        prior=a.baseline.resolve()
        assert sha(prior.read_bytes())==EXE_SHA
        candidate=engine
        # The real positive assertion must fail on the exact R56 executable.
        positive_entry_red(engine,work)
    pr=primary(prior,a.ffmpeg,work,candidate)
    pa=alias(prior,a.ffmpeg,work,candidate)
    ti=ties(prior,a.ffmpeg,work,candidate)
    se=secondary(prior,a.ffmpeg,work,candidate)
    old=old_exact(engine,work,previous)
    scope=gates(engine,prior,a.ffmpeg,work) if candidate else None
    saved=saved_pose_precedence(engine,work) if a.require_saved_pose else None
    print(json.dumps({"r56_archive":archive,"r56_cli_sha256":EXE_SHA,"scoped_atomic_refusal":scope,"saved_pose_refusal":saved,
                      "candidate_sha256":sha(candidate.read_bytes()) if candidate else None,
                      "primary_and_hidden_sun_NEE":pr,"aliases":pa,"nearest_ties":ti,
                      "secondary_layers":se,"old_opaque_exact":old,"measured_mask_bvh_visits":MASK_VISITS},indent=2))


if __name__=="__main__":
    main()
