#!/usr/bin/env python3
"""Bind/stock mannequin, three visible face areas, two opposing sun directions."""
from array import array
from dataclasses import dataclass
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

if not __debug__:
    raise RuntimeError("fixture verification requires Python assertions; omit -O")

ROOT=Path(__file__).resolve().parents[1]
STOCK=ROOT/"examples/human.scene.json"
BODY=ROOT/"assets/human-body.rzm"
STOCK_SHA="6e67528c75e5068dc22178bf47ff22ade82a3b115ca9ef884ed88a9b9fb7cc8d"
BODY_SHA="d1bb1eb0971f2a7ae9ead1ed38f87ba916d2eea65d116e1ae7c8ed84ac5aab59"
W=H=320
SEED,SPP=641,12
SUN_RADIUS=.35
CAMERA={"eye":[0.,1.63,.67],"target":[0.,1.63,-.03],"fov_y_deg":28.}
LIGHTS={"left":[-.9,.30,.55],"right":[.9,.30,.55]}
CENTRES={"left_cheek":[110,198],"right_cheek":[210,198],"scalp":[160,56],"sky":[160,20]}
RADIUS=2
LUMA=(.2126,.7152,.0722)
ENVS={**os.environ,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}


def v(a):
    return (a[0],a[1],a[2])


def plus(a,b):
    return (a[0]+b[0],a[1]+b[1],a[2]+b[2])


def sub(a,b):
    return (a[0]-b[0],a[1]-b[1],a[2]-b[2])


def mul(a,k):
    return (a[0]*k,a[1]*k,a[2]*k)


def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def unit(a):
    z=math.hypot(*a)
    assert z>0 and math.isfinite(z)
    return mul(a,1./z)


def emit(path,value):
    path.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n")


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as file:
        for data in iter(lambda:file.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()


def command(args,limit):
    p=subprocess.run([str(x) for x in args],env=ENVS,capture_output=True,timeout=limit)
    if p.returncode:
        raise RuntimeError((p.returncode,p.stdout[-1200:].decode(errors="replace"),
                            p.stderr[-1800:].decode(errors="replace")))
    return p.stdout


def camera_basis(camera):
    f=unit(sub(camera["target"],camera["eye"]))
    r=unit(cross(f,(0.,1.,0.)))
    d=cross(f,r)
    step=2*math.tan(math.radians(camera["fov_y_deg"])*.5)/H
    return f,r,d,step


def ray(x,y):
    f,r,d,s=camera_basis(CAMERA)
    return unit(plus(f,plus(mul(r,(x-W*.5)*s),mul(d,(y-H*.5)*s))))


def project(point):
    f,r,d,s=camera_basis(CAMERA)
    p=sub(point,CAMERA["eye"]); z=dot(f,p)
    assert z>0
    return [W*.5+dot(r,p)/(s*z),H*.5+dot(d,p)/(s*z)]


def decode_glb(raw,stock):
    magic,version,size,jlen,jtag=struct.unpack_from("<5I",raw,0)
    assert (magic,version,size,jtag)==(0x46546c67,2,len(raw),0x4e4f534a)
    doc=json.loads(raw[20:20+jlen])
    n,kind=struct.unpack_from("<2I",raw,20+jlen)
    offset=28+jlen
    assert kind==0x004e4942 and offset+n==len(raw)
    assert not {"cameras","images","textures","skins","animations","extensions","extensionsUsed","extensionsRequired"} & doc.keys()
    assert doc["nodes"]==[{"mesh":0},{"mesh":1}]

    def attribute(which,layout):
        a=doc["accessors"][which]
        v=doc["bufferViews"][a["bufferView"]]
        assert v["buffer"]==0 and not a.get("normalized",False)
        key=(a["type"],a["componentType"])
        assert key in layout,key
        fmt=struct.Struct(layout[key])
        stride=v.get("byteStride",fmt.size)
        first=v.get("byteOffset",0)+a.get("byteOffset",0)
        last=first+(a["count"]-1)*stride+fmt.size
        assert first>=v.get("byteOffset",0) and last<=v.get("byteOffset",0)+v["byteLength"]<=n
        return tuple(fmt.unpack_from(raw,offset+first+i*stride) for i in range(a["count"]))

    out=[]
    for m,obj,number in zip(doc["meshes"],stock["objects"],[(13_380,26_756),(24,12)],strict=True):
        p,=m["primitives"]
        assert p["mode"]==4 and set(p["attributes"])=={"POSITION","NORMAL"}
        mat=doc["materials"][p["material"]]
        assert set(mat)=={"pbrMetallicRoughness"}
        surface=mat["pbrMetallicRoughness"]
        expected=obj["material"]
        assert set(surface)=={"baseColorFactor","roughnessFactor","metallicFactor"}
        assert all(abs(x-y)<1e-6 for x,y in zip(surface["baseColorFactor"],[*expected["base_color"],1.],strict=True))
        assert abs(surface["roughnessFactor"]-expected["roughness"])<1e-6
        assert abs(surface["metallicFactor"]-expected["metallic"])<1e-6
        verts=attribute(p["attributes"]["POSITION"],{("VEC3",5126):"<3f"})
        norms=attribute(p["attributes"]["NORMAL"],{("VEC3",5126):"<3f"})
        indices=tuple(t[0] for t in attribute(p["indices"],{("SCALAR",5123):"<H",("SCALAR",5125):"<I"}))
        assert len(verts)==len(norms)==number[0] and len(indices)==3*number[1]
        assert all(all(math.isfinite(e) for e in x) for x in verts)
        assert all(abs(math.hypot(*n)-1)<2e-6 for n in norms)
        assert set(indices)==set(range(number[0]))
        out.append((verts,norms,tuple(zip(indices[::3],indices[1::3],indices[2::3],strict=True))))
    return out


@dataclass(frozen=True)
class Triangle:
    mesh:int
    face:int
    a:tuple
    ab:tuple
    ac:tuple
    n:tuple
    normals:tuple
    low:tuple
    high:tuple


def triangles(meshes):
    for mesh,(coords,normals,faces) in enumerate(meshes):
        for i,indices in enumerate(faces):
            a,b,c=(coords[n] for n in indices)
            ab,ac=sub(b,a),sub(c,a)
            yield Triangle(mesh,i,a,ab,ac,unit(cross(ab,ac)),tuple(normals[n] for n in indices),
                           (min(a[0],b[0],c[0]),min(a[1],b[1],c[1]),min(a[2],b[2],c[2])),
                           (max(a[0],b[0],c[0]),max(a[1],b[1],c[1]),max(a[2],b[2],c[2])))


class Tree:
    """Independent scalar BVH over actual GLB triangles, not engine picking."""
    def __init__(self,g):
        self.low=tuple(min(t.low[k] for t in g) for k in range(3))
        self.high=tuple(max(t.high[k] for t in g) for k in range(3))
        if len(g)<=18:
            self.tris=g;self.children=()
        else:
            k=max(range(3),key=lambda k:self.high[k]-self.low[k])
            g.sort(key=lambda r:r.low[k]+r.high[k]);n=len(g)//2
            self.tris=();self.children=(Tree(g[:n]),Tree(g[n:]))

    def entry(self,o,d,limit):
        a,b=1e-7,limit
        for k in range(3):
            if abs(d[k])<1e-13:
                if not self.low[k]-1e-8<=o[k]<=self.high[k]+1e-8:
                    return None
            else:
                x=(self.low[k]-o[k])/d[k];y=(self.high[k]-o[k])/d[k]
                a=max(a,min(x,y));b=min(b,max(x,y))
                if a>b+1e-8:
                    return None
        return a

    def nearest(self,o,d,limit=math.inf,assume_entry=False):
        if not assume_entry and self.entry(o,d,limit) is None:
            return None
        nearest=None
        for child in self.children:
            near=child.nearest(o,d,limit)
            if near is not None:
                nearest=near;limit=near[0]
        for triangle in self.tris:
            t=triangle
            h=cross(d,t.ac);det=dot(t.ab,h)
            if abs(det)<1e-13:
                continue
            q=sub(o,t.a);b=dot(q,h)/det;r=cross(q,t.ab);c=dot(d,r)/det
            distance=dot(t.ac,r)/det
            if min(b,c,1-b-c)>=-1e-9 and 1e-7<distance<limit:
                nearest=(distance,t,b,c);limit=distance
        return nearest


def disk(toward):
    a=math.radians(SUN_RADIUS)
    x=unit(cross(toward,(0,1,0)));y=cross(toward,x)
    return [toward]+[plus(mul(toward,math.cos(a)),
                          mul(plus(mul(x,math.cos(phi)),mul(y,math.sin(phi))),math.sin(a)))
                       for phi in (i*math.tau/8 for i in range(8))]


def centres(name):
    x,y=CENTRES[name]
    return [(i,j) for j in range(y-RADIUS,y+RADIUS+1) for i in range(x-RADIUS,x+RADIUS+1)]


def geometry_control(meshes):
    tree=Tree(list(triangles(meshes)))
    eye=v(CAMERA["eye"])
    results={}
    coords,_,faces=meshes[0]
    for label,ix,expected in (("nose",346,(158.66,182.74)),("cheek",23291,(209.74,198.42))):
        positions=[coords[i] for i in faces[ix]]
        mean=mul(plus(plus(positions[0],positions[1]),positions[2]),1./3.)
        uv=project(mean)
        assert math.dist(uv,expected)<.25,(label,uv)
        hit=tree.nearest(eye,unit(sub(mean,eye)))
        assert hit is not None and hit[1].mesh==0 and hit[1].face==ix,(label,hit)
        results[label]={"face":ix,"projected_px":uv}
    tallest=max(coords,key=lambda a:a[1])
    tip=project(tallest)
    assert abs(tip[0]-160)<.1 and 42<tip[1]<44 and 1.759<tallest[1]<1.761
    results["scalp_apex"]={"world_m":tallest,"projected_px":tip}

    light_rays={side:disk(unit(direction)) for side,direction in LIGHTS.items()}
    # No in-frame primary can see either direct disk. The camera cone has
    # negative Z, the complete finite solar disks are at positive Z.
    assert max(ray(x,y)[2] for x,y in ((0,0),(W,0),(0,H),(W,H)))<-.9
    assert all(d[2]>.4 for side in light_rays.values() for d in side)
    for label in CENTRES:
        near={"left":[],"right":[]}
        checked=0
        for x,y in centres(label):
            for dx,dy in ((0,0),(1,0),(0,1),(1,1),(.5,.5)):
                d=ray(x+dx,y+dy)
                h=tree.nearest(eye,d)
                checked+=1
                if label=="sky":
                    assert h is None,(x,y,dx,dy,h)
                    continue
                assert h is not None and h[1].mesh==0,(label,x,y)
                dist,t,u,v2=h
                a,b,c=t.normals
                n=unit(plus(mul(a,1-u-v2),plus(mul(b,u),mul(c,v2))))
                assert -dot(d,n)>.12 and -dot(d,t.n)>0.,(label,x,y)
                point=plus(eye,mul(d,dist))
                if label=="scalp":
                    assert point[1]>1.73,(x,y,point)
                else:
                    assert 1.586<point[1]<1.596 and .045<abs(point[0])<.055,(label,x,y,point)
                    assert point[0]<0 if label=="left_cheek" else point[0]>0
                origin=plus(point,mul(t.n,4e-6))
                for side,ls in light_rays.items():
                    ds=[dot(n,l) for l in ls]
                    near[side].extend(ds)
                    if label==side+"_cheek":
                        assert min(ds)>.78,(label,(x,y),ds)
                        assert all(tree.nearest(origin,l) is None for l in ls),(label,x,y,"blocked")
                    elif label=="scalp":
                        assert min(ds)>.20,(label,(x,y),ds)
                        assert tree.nearest(origin,ls[0]) is None,(label,x,y,"blocked")
                    else:
                        assert max(ds)<-.10,(label,(x,y),ds)
        results[label]={"checked_primary_rays":checked,
                        "visible_body":label!="sky",
                        "normal_dot_sun_samples":{k:[min(v),max(v)] for k,v in near.items() if v}}
    return results


def package(engine,work):
    assert sha(STOCK)==STOCK_SHA and sha(BODY)==BODY_SHA
    stock=json.loads(STOCK.read_bytes())
    a,b=stock["objects"]
    assert a["id"]=="adult_manikin" and b["id"]=="studio_ground"
    assert a["geometry"]=={"kind":"human","height":1.76,"build":.12,"shoulder_width":.16,"age":38.}
    assert a["material"]=={"base_color":[.48,.29,.18],"roughness":.72,"metallic":0.}
    public=work/"unchanged-stock.glb"
    command([engine,"export","--scene",STOCK,"--out",public],6)
    assert public.stat().st_size<700_000
    raw=public.read_bytes()
    meshes=decode_glb(raw,stock)
    geometry=geometry_control(meshes)
    cases={}
    for n,direction in LIGHTS.items():
        path=work/(n+".scene.json")
        emit(path,{**stock,"camera":CAMERA,"light":{**stock["light"],"direction":direction}})
        out=work/(n+".glb")
        command([engine,"export","--scene",path,"--out",out],6)
        assert out.read_bytes()==raw
        cases[n]={"native":path.name,"native_sha256":sha(path),"shape_and_material_sha256":sha(out)}
    m={"schema":"rozz-matte-stock-face-form-v1","scope":"face-form-control-not-photoreal",
       "stock_scene_sha256":STOCK_SHA,"body_sha256":BODY_SHA,"camera":CAMERA,
       "stock_face_material":a["material"],"cases":cases,"geometry":geometry,
       "film":{"width":W,"height":H,"spp":SPP,"seed":SEED,"linear_rgb_exr":True,
               "sky_strength":0.,"sun_radius_deg":SUN_RADIUS,"radius_px":RADIUS,"centres":CENTRES,
               "world_not_a_portable_skin_or_hair_model":True}}
    dest=work/"matte-face.render-inputs.v1.json"
    emit(dest,m)
    return dest,m


def decode(ffmpeg,path):
    raw=command([ffmpeg,"-v","error","-threads","1","-i",path,"-pix_fmt","gbrpf32le",
                 "-f","rawvideo","-threads:v","1","pipe:1"],6)
    assert len(raw)==W*H*12
    data=array("f")
    data.frombytes(raw)
    if sys.byteorder!="little":
        data.byteswap()
    assert all(math.isfinite(x) and x>=0. for x in data)
    return data


def classify(planes,side):
    n=W*H
    def rgb(x,y):
        i=y*W+x
        return planes[i+2*n],planes[i],planes[i+n]
    spans={}
    for label in CENTRES:
        l=[dot(LUMA,rgb(x,y)) for x,y in centres(label)]
        spans[label]=[min(l),max(l)]
    sky=max(abs(c) for x,y in centres("sky") for c in rgb(x,y))
    assert sky==0. and spans["scalp"][0]>1e-5,(sky,spans)
    lit=spans[side+"_cheek"][0]
    other="right" if side=="left" else "left"
    dark=spans[other+"_cheek"][1]
    assert lit>1e-5 and dark/lit<.50,(side,spans)
    return {"linear_Y_spans":spans,"max_dark_to_min_lit":dark/lit,"sky_max_abs_rgb":sky}


def full(engine,ffmpeg,work,only_package):
    if not only_package and (not hasattr(os,"sched_getaffinity") or len(os.sched_getaffinity(0))!=1):
        raise RuntimeError("run with single-CPU Linux affinity, e.g. taskset -c CPU")
    manifest,m=package(engine,work)
    if only_package:
        print(sha(manifest),manifest)
        return
    observed={}
    for side,f in m["cases"].items():
        out=work/(side+".exr")
        raw=command([engine,"trace","--scene",work/f["native"],"--out",out,"--width",W,"--height",H,
                     "--samples",SPP,"--seed",SEED,"--sun-angle",SUN_RADIUS,"--sky-strength","0","--exr"],20)
        report=json.loads(raw)
        assert "water_optics" not in report and report["backend"]=="path_trace_cpu"
        assert report["samples"]==SPP and report["traced_samples"]==W*H*SPP and report["denoise"] is False
        assert (report["width"],report["height"],report["format"],report["seed"])==(W,H,"exr",SEED)
        planes=decode(ffmpeg,out)
        v=classify(planes,side)
        try:
            classify(planes,"right" if side=="left" else "left")
        except AssertionError:
            v["wrong_side_label_rejected"]=True
        else:
            raise AssertionError("renderer and negative side label both passed")
        v["exr_sha256"]=sha(out)
        observed[side]=v
    receipt={"manifest_sha256":sha(manifest),"engine_sha256":sha(engine),"results":observed,
             "no_skin_hair_or_photoreal_claim":True}
    emit(work/"matte-face-proof.json",receipt)
    print(json.dumps(receipt,sort_keys=True,indent=2))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("engine",type=lambda p:Path(p).resolve())
    arg.add_argument("--out",type=lambda p:Path(p).resolve(),required=True)
    arg.add_argument("--ffmpeg",default="ffmpeg")
    arg.add_argument("--package-only",action="store_true")
    opts=arg.parse_args()
    opts.out.mkdir()
    ENVS["TMPDIR"]=str(opts.out)
    full(opts.engine,opts.ffmpeg,opts.out,opts.package_only)
