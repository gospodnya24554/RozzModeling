#!/usr/bin/env python3
"""Exercise real OPAQUE PNG fragments in native wgpu software; no GPU speed claims."""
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

P=argparse.ArgumentParser(description=__doc__)
P.add_argument("binary",type=Path)
P.add_argument("--expect-refusal",action="store_true")
P.add_argument("--proof-dir",type=Path)
args=P.parse_args()
BIN=args.binary.resolve()
N=97
FACTOR=[.8,.75,.6]
CAMERA={"eye":[0,0,4.8],"target":[0,0,0],"fov_y_deg":45}
DIRECT={"direction":[0,0,1],"color":[1,1,1],"intensity":2}
NO_SUN={**DIRECT,"intensity":0}
DIFFUSE=[[20,200,70],[232,40,28],[128,128,128],[30,44,233],[224,199,41],[191,44,225]]
SECOND=[[71,132,202],[197,202,93],[145,70,150],[230,80,17],[67,200,152],[190,170,240]]

def chunk(kind,body):
    return struct.pack(">I",len(body))+kind+body+struct.pack(">I",zlib.crc32(kind+body))

def png(w,h,pixels):
    channels=len(pixels[0]); assert channels in (3,4) and len(pixels)==w*h
    rows=b"".join(b"\0"+b"".join(bytes(c) for c in pixels[i:i+w]) for i in range(0,len(pixels),w))
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,6 if channels==4 else 2,0,0,0))+chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b"")

PNG0=png(3,2,[rgb+[a] for rgb,a in zip(DIFFUSE,[0,255,12,95,2,206])])
PNG1=png(2,3,SECOND)

def color(rgb):
    def lin(i):
        u=i/255
        return u/12.92 if u<=.04045 else ((u+.055)/1.055)**2.4
    return [lin(x)*m for x,m in zip(rgb,FACTOR)]

def object_(label,positions,col,uv=None,image=None):
    geo={"kind":"mesh","positions":positions,"normals":[[0,0,1]]*len(positions),
         "indices":[0,1,2,0,2,3] if len(positions)==4 else [0,1,2]}
    if uv is not None:geo["uv"]=uv
    o={"id":label,"position":[0,0,0],"geometry":geo,
       "material":{"base_color":col,"metallic":0,"roughness":.7}}
    if image is not None:
        o["base_color_texture"]={"image":image,"alpha_factor":0.0}
    return o

def rect(label,bounds,col,uv=None,image=None,z=0):
    l,b,r,t=bounds
    return object_(label,[[l,b,z],[r,b,z],[r,t,z],[l,t,z]],col,uv,image)

def scene(objects,images=(),camera=CAMERA,light=DIRECT):
    s={"version":1,"objects":objects,"camera":camera,"light":light}
    if images:s["images"]=[base64.b64encode(b).decode() for b in images]
    return s

def invoke(*args,deny=False):
    p=subprocess.run([BIN,*map(str,args)],capture_output=True)
    assert bool(p.returncode)==deny,(args,p.returncode,p.stdout,p.stderr)
    return json.loads(p.stderr if deny else p.stdout)

def ffmpeg(path):
    return subprocess.run(["ffmpeg","-v","error","-threads","1","-i",str(path),
                           "-f","rawvideo","-pix_fmt","rgba","-threads","1","pipe:1"],capture_output=True,check=True).stdout

def render(d,name,s,angle=0,deny=False):
    project=d/(name+".json");out=d/(name+".png")
    project.write_text(json.dumps(s))
    if deny:out.write_bytes(b"existing frame")
    r=invoke("render","--backend","gpu","--shadow-angle",angle,"--scene",project,
             "--width",N,"--height",N,"--out",out,deny=deny)
    if deny:
        assert out.read_bytes()==b"existing frame"
        return r["error"]["code"],out
    assert r["backend"]=="wgpu" and r["adapter_is_software"] and "llvmpipe" in r["adapter"].lower(),r
    data=ffmpeg(out)
    assert len(data)==4*N*N
    return (r,data)

def pixel(data,x,y):
    i=4*(y*N+x);return tuple(data[i:i+4])

def projected(x,y,z):
    half=(CAMERA["eye"][2]-z)*math.tan(math.radians(CAMERA["fov_y_deg"]/2))
    return round(N*(1+x/half)/2-.5),round(N*(1-y/half)/2-.5)

def assert_color(actual,want,label):
    assert actual[3]==want[3]==255 and max(abs(a-b) for a,b in zip(actual[:3],want[:3]))<=2,(label,actual,want)

def run(d):
    # Six adjacent patches sample an NPOT RGBA map, a different NPOT RGB map,
    # and a plain material. Image 0 reappears after other bindings; alpha0 is
    # intentionally still opaque. Negative and positive repeat offsets differ.
    jobs=[
      ("red",(0,0),[-1.65,2.20],0,DIFFUSE[1]),
      ("rgb",(1,0),[3.3,-2.10],1,SECOND[4]),
      ("plain",(2,0),None,None,[80,110,128]),
      ("zero_alpha",(0,1),[2.10,-3.80],0,DIFFUSE[0]),
      ("middle_gray",(1,1),[2.90,3.20],0,DIFFUSE[2]),
      ("rgb_again",(2,1),[-2.20,1.40],1,SECOND[3]),
    ]
    objects=[];refs=[];spots=[]
    for name,(x,y),uv,img,rgb in jobs:
        x=(x-1)*1.18; y=(.5-y)*1.25
        b=[x-.54,y-.54,x+.54,y+.54]
        objects.append(rect(name,b,FACTOR if img is not None else color(rgb),[uv]*4 if uv else None,img))
        refs.append(rect(name,b,color(rgb)))
        spots.append(projected(x,y,0))
    data=scene(objects,(PNG0,PNG1))
    if args.expect_refusal:
        err,_=render(d,"red-opaque",data,deny=True)
        assert err=="unsupported_texture_backend",err
        print("RED: requested native GPU OPAQUE still refuses without changing prior PNG")
        return
    for angle in (0,1.5):
        rep,act=render(d,"mixed-"+str(angle),data,angle)
        _,ref=render(d,"linear-"+str(angle),scene(refs),angle)
        for spec,(x,y) in zip(jobs,spots):
            assert_color(pixel(act,x,y),pixel(ref,x,y),spec[0])
        assert rep["shadow_filter"]==("fixed_pcf" if angle==0 else "contact_hardening")
        print("mixed NPOT RGB/RGBA, repeat, zero-alpha and linear factors:",rep["adapter"],
              rep["samples_per_pixel"],rep["shadow_filter"])
    # OPAQUE alpha-zero must cast a real shadow in both paths. The caster
    # sits in front of the receiver; oblique light puts its shadow offscreen
    # from the caster itself, so camera coverage cannot fake this check.
    shear={**DIRECT,"direction":[2.5,0,1],"intensity":4}
    receiver=rect("ground",[-4,-2.5,4,2.5],[.23,.24,.26],z=-.8)
    plain=rect("solid",[-.8,-.8,.8,.8],FACTOR)
    caster=rect("textured",[-.8,-.8,.8,.8],FACTOR,[[0.25,0.25]]*4,0)
    clear=png(1,1,[[255,255,255,0]])
    for angle in (0,1.5):
        _,a=render(d,"shadow-map-"+str(angle),scene([receiver,caster],[clear],light=shear),angle)
        _,ref=render(d,"solid-shadow-"+str(angle),scene([receiver,plain],light=shear),angle)
        _,openlight=render(d,"shadow-open-"+str(angle),scene([receiver],light=shear),angle)
        x,y=projected(-2.0,0,-.8)
        shade=pixel(a,x,y);known=pixel(ref,x,y);unblocked=pixel(openlight,x,y)
        assert_color(shade,known,"opaque alpha-zero receiver shadow")
        assert max(abs(a-b) for a,b in zip(known[:3],unblocked[:3]))>20,(angle,shade,unblocked)
        print("real receiver shadow through opaque alpha-zero PNG:",angle,"known",known,"unblocked",unblocked)
    # A near-clipped tilted triangle. At the exact center ray, screen weights
    # are (.25,.25,.5). UV0/z interpolation must pick red; affine UV picks blue.
    camera={"eye":[0,0,0],"target":[0,0,-1],"fov_y_deg":90}
    z=[.011,.052,.052]
    positions=[[x*d,y*d,-d] for (x,y),d in zip([(-.8,-.8),(.8,-.8),(0,.8)],z)]
    img=png(2,1,[[241,15,8,0],[10,20,240,255]])
    mapped=object_("slanted",positions,FACTOR,[[-1.91,2.1],[-1.1,2.1],[-1.1,2.1]],0)
    ref=object_("slanted",positions,color([241,15,8]))
    _,a=render(d,"clipped",scene([mapped],[img],camera,NO_SUN))
    _,b=render(d,"clipped-reference",scene([ref],camera=camera,light=NO_SUN))
    assert_color(pixel(a,N//2,N//2),pixel(b,N//2,N//2),"perspective near clipping")
    assert pixel(a,N//2,N//2)[0]>pixel(a,N//2,N//2)[2]+20
    print("perspective-correct near clip: opaque red through alpha=0 at the center")
    # GLB writer must still contain original bytes, not a transformed GPU copy.
    project=d/"mixed-0.json";out=d/"mixed.glb"
    invoke("export","--scene",project,"--out",out)
    draw=invoke("bench","--backend","gpu","--frames","1",
                "--warmup","0","--width",N,"--height",N,"--scene",project)
    assert draw["backend"]=="wgpu" and draw["adapter_is_software"]
    assert draw["samples_per_pixel"]==1 and draw["shadow_filter"]=="fixed_pcf"
    print("one synchronized textured native draw completed at 1×, without readback or throughput claims")
    glb=out.read_bytes();jlen,=struct.unpack_from("<I",glb,12)
    j=json.loads(glb[20:20+jlen]);body=glb[28+jlen:]
    saved=[]
    for im in j["images"]:
        vi=j["bufferViews"][im["bufferView"]];o=vi["byteOffset"]
        saved.append(body[o:o+vi["byteLength"]])
    assert saved==[PNG0,PNG1]
    for label, edit in [
      ("unsupported-mask-uv",lambda j:(j["objects"][0]["base_color_texture"].update(alpha_cutoff=.5),
         j["objects"][0]["geometry"]["uv"].__setitem__(0,[4096,0]))),
      ("unsupported-range",lambda j:j["objects"][0]["geometry"]["uv"].__setitem__(0,[4096,0])),
    ]:
        invalid=copy.deepcopy(data);edit(invalid)
        e,_=render(d,label,invalid,deny=True)
        assert e=="unsupported_texture_backend",(label,e)
    print("original PNG bytes retained; unsupported GPU UV for OPAQUE and MASK left existing PNG unchanged")

if args.proof_dir:
    d=args.proof_dir.resolve(); d.mkdir(parents=True,exist_ok=True); run(d)
else:
    with tempfile.TemporaryDirectory() as t: run(Path(t))
