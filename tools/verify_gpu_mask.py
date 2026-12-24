#!/usr/bin/env python3
"""Real native GPU binary-alpha witness, with a separate geometry oracle."""
import argparse
import base64
import copy
import json
import math
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("binary", type=Path)
p.add_argument("--expect-refusal", action="store_true")
p.add_argument("--proof-dir", type=Path)
args = p.parse_args()
BIN = args.binary.resolve()
RES = 161
TILES = [(-.5, .5), (.5, .5), (-.5, -.5), (.5, -.5)]
BASE = [.8, .13, .04]
CAM = {"eye":[0, 0, 6], "target":[0, 0, 0], "fov_y_deg":48}
SUN = {"direction":[2.5, 0, 1], "color":[1, 1, 1], "intensity":4}

def chunk(key, blob):
    return struct.pack(">I", len(blob)) + key + blob + struct.pack(">I", zlib.crc32(key + blob))

def png(w, h, rgba):
    channels = len(rgba[0])
    lines = b"".join(b"\0" + b"".join(bytes(c) for c in rgba[x:x+w]) for x in range(0, len(rgba), w))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6 if channels==4 else 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(lines)) + chunk(b"IEND", b""))

def whites(alpha):
    return [[255, 255, 255, a] for a in alpha]

MAP = png(2, 2, whites([255, 254, 0, 128]))
RGB = png(2, 2, [[255]*3 for _ in range(4)])
NORMAL = png(1, 1, [[128, 128, 255]])

def raw(b):
    return base64.b64encode(b).decode()

def command(*opt, deny=False):
    child = subprocess.run([BIN, *map(str, opt)], capture_output=True)
    assert bool(child.returncode)==deny, (opt, child.returncode, child.stdout, child.stderr)
    return json.loads(child.stderr if deny else child.stdout)

def face(name, points, color, uv=None, img=None, factor=1, cutoff=None):
    g = {"kind":"mesh", "positions":points, "normals":[[0,0,1]]*len(points),
         "indices":[0,1,2,0,2,3] if len(points)==4 else [0,1,2]}
    if uv is not None: g["uv"] = uv
    obj = {"id":name, "position":[0,0,0], "geometry":g,
           "material":{"base_color":color, "metallic":0, "roughness":.8}}
    if img is not None:
        obj["base_color_texture"] = {"image":img, "alpha_factor":factor}
        if cutoff is not None: obj["base_color_texture"]["alpha_cutoff"] = cutoff
    return obj

def quad(name,l,b,r,t,z,color,**kwargs):
    return face(name, [[l,b,z],[r,b,z],[r,t,z],[l,t,z]], color, **kwargs)

QUAD_UV = [[0,1],[1,1],[1,0],[0,0]]

def plate(name="mask", img=0, factor=.5, cutoff=.5):
    return quad(name,-1,-1,1,1,0,BASE, uv=QUAD_UV, img=img, factor=factor, cutoff=cutoff)

def receiver():
    return quad("receiver",-4,-2.5,4,2.5,-.8,[.23,.24,.26])

def world(objects, images=(), camera=CAM, light=SUN):
    root = {"version":1,"objects":objects,"camera":camera,"light":light}
    if images: root["images"] = [raw(b) for b in images]
    return root

def render(path,name,project,angle=0,deny=False):
    p=path/(name+".json"); out=path/(name+".png")
    p.write_text(json.dumps(project))
    if deny: out.write_bytes(b"keep prior GPU frame")
    r=command("render","--scene",p,"--backend","gpu","--shadow-angle",angle,
              "--width",RES,"--height",RES,"--out",out,deny=deny)
    if deny:
        assert out.read_bytes()==b"keep prior GPU frame"
        error=r["error"]
        assert error["code"]=="unsupported_texture_backend",(name,error)
        return error["message"]
    assert (r["backend"],r["adapter_is_software"],r["shadow_filter"]) == (
        "wgpu",True,"fixed_pcf" if angle==0 or project["light"]["intensity"]==0 else "contact_hardening"),r
    assert "llvmpipe" in r["adapter"].lower(),r
    d=subprocess.check_output(["ffmpeg","-v","error","-threads","1","-i",str(out),
                               "-f","rawvideo","-pix_fmt","rgba","-threads","1","pipe:1"])
    assert len(d)==RES*RES*4
    return d

def at(buf,x,y):
    i=4*(RES*y+x)
    return tuple(buf[i:i+4])

def probes(rgb):
    out=[]
    for shadow in (False,True):
        for x,y in TILES:
            z=0
            if shadow:
                x-=2
                z=-.8
            half=(6-z)*math.tan(math.radians(24))
            out.append(at(rgb,round(RES/2*(1+x/half)-.5),round(RES/2*(1-y/half)-.5)))
    return out

def error(a,b):
    assert a[3]==b[3]==255,(a,b)
    return max(abs(x-y) for x,y in zip(a[:3],b[:3]))

def reference(bits):
    return world([receiver()]+[
        quad("truegeometry"+str(i), x-.5,y-.5,x+.5,y+.5,0,BASE)
        for i,((x,y),b) in enumerate(zip(TILES,bits)) if b
    ])

def normal_guard(path):
    n=quad("normal",-1,-1,1,1,0,BASE,uv=QUAD_UV)
    n["geometry"]["uv"] = [[129,1],[1,1],[1,0],[0,0]]
    n["normal_texture"]={"image":1,"scale":1.0,
                         "tangents_f32le":raw(struct.pack("<ffff",1,0,0,1)*4)}
    mix=copy.deepcopy(n);mix["base_color_texture"]={"image":0,"alpha_factor":1}
    for name,objects in [("normal-only",[n]),("base-plus-normal",[mix]),("masked-plus-normal",[plate(),n])]:
        msg=render(path,name,world(objects,[MAP,NORMAL]),deny=True)
        assert "normal" in msg.lower(),(name,msg)

def main(d):
    if args.expect_refusal:
        msg=render(d,"red-valid-mask",world([receiver(),plate()],[MAP]),deny=True)
        assert "mask" in msg.lower(),msg
        normal_guard(d)
        print("R26 RED: valid GPU MASK is unsupported; all rejected inputs kept the existing PNG")
        return
    cases=[
        ("equal",.5,.5,[True,False,False,False],MAP),
        ("default",1.,.5,[True,True,False,True],MAP),
        ("zero",1.,0.,[True]*4,MAP),
        ("over",1.,1.25,[False]*4,MAP),
        ("rgb",.5,.5,[True]*4,RGB),
    ]
    for angle in (0,4):
        open_=probes(render(d,"open-"+str(angle),reference([0]*4),angle))
        solid=probes(render(d,"solid-"+str(angle),reference([1]*4),angle))
        sep=[error(a,b) for a,b in zip(open_,solid)]
        assert min(sep)>20,(angle,sep,open_,solid)
        for name,factor,cutoff,bits,img in cases:
            act=probes(render(d,name+"-"+str(angle),world([plate(factor=factor,cutoff=cutoff),receiver()],[img]),angle))
            ref=probes(render(d,name+"-ref-"+str(angle),reference(bits),angle))
            assert max(error(a,b) for a,b in zip(act,ref))<=3,(name,angle,act,ref)
            assert all(error(a,s if b else o)<=3 for a,s,o,b in zip(act,solid,open_,bits*2))
            print(name,"camera and real receiver match geometry at",angle,"max",max(error(a,b) for a,b in zip(act,ref)))
    # One PNG is used by two materials with adjacent but distinct first
    # surviving alpha byte. A texture-only draw key would falsely merge them.
    constant_uv=[[.75,.25]]*4 # alpha 254
    left=quad("left",-1.8,-.6,-.4,.6,0,BASE,uv=constant_uv,img=0,factor=.5,cutoff=.5)
    right=quad("right",.4,-.6,1.8,.6,0,BASE,uv=constant_uv,img=0,factor=.5,cutoff=.49)
    solid_right=copy.deepcopy(right); solid_right.pop("base_color_texture")
    no_light={**SUN,"intensity":0}
    both=render(d,"shared-thresholds",world([left,right],[MAP],light=no_light))
    control=render(d,"one-visible",world([solid_right],light=no_light))
    assert both==control,"shared image lost its per-draw cutoff"
    # The nearer triangle crosses the near plane. Screen-affine weights at
    # the center would sample alpha=255; correct perspective UV samples zero.
    cam={"eye":[0,0,0],"target":[0,0,-1],"fov_y_deg":90}
    z=[.011,.052,.052]
    points=[[x*d,y*d,-d] for (x,y),d in zip([(-.8,-.8),(.8,-.8),(0,.8)],z)]
    front=face("near",points,BASE,uv=[[-1.91,2.1],[-1.1,2.1],[-1.1,2.1]],img=0,cutoff=.5)
    back=face("later",[[-8,-8,-16],[8,-8,-16],[0,8,-16]],[.1,.8,.15])
    clear=png(2,1,whites([0,255]))
    solid=png(2,1,whites([255,0]))
    wanted=at(render(d,"back",world([back],camera=cam,light=no_light)),RES//2,RES//2)
    for i,order in enumerate(([front,back],[back,front])):
        actual=at(render(d,"clipped-depth-"+str(i),world(order,[clear],cam,no_light)),RES//2,RES//2)
        assert actual==wanted,(order,actual,wanted)
    f=at(render(d,"clipped-solid",world([front,back],[solid],cam,no_light)),RES//2,RES//2)
    assert f[0]>f[1] and f!=wanted,(f,wanted)
    print("near clipping with MASK exposes later background in both submission orders")
    normal_guard(d)
    invalid=plate();invalid["geometry"]["uv"][0]=[256,0]
    assert "uv0" in render(d,"gpu-uv-range",world([invalid],[MAP]),deny=True).lower()
    print("out-of-range normal-only, base+normal, MASK+normal and MASK UV preserve existing GPU PNG")

if args.proof_dir:
    d = args.proof_dir.resolve()
    d.mkdir(parents=True, exist_ok=True)
    main(d)
else:
    with tempfile.TemporaryDirectory(prefix="rozz-gpu-mask-") as x:
        main(Path(x))
