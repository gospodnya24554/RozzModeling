#!/usr/bin/env python3
"""Independent geometry, CPU path transport, and EXR witness for one room."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np  # proof only; no runtime dependency

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "daylight-bindery.scene.json"
POSE_B = dict(eye=[2.42,1.75,-3.2], target=[-.95,.65,-.13], fov_y_deg=65.)
W,H=640,400
SEED=641
ROIS={
    "hero": dict(near=(364,273),far=(462,277),sill=(282,243),header=(559,330),jamb=(284,306)),
    "reverse": dict(near=(326,266),far=(321,324),sill=(402,233),header=(163,361),jamb=(263,241)),
}
SUN_ANGLE=.35
SHUTTER=dict(id="proof-opaque-shutter",position=[-3.25,1.65,-.50],
             geometry=dict(kind="box",size=[.10,1.72,2.02]),
             material=dict(base_color=[.36,.32,.27],roughness=.93,metallic=0.))
PRESENTATION=("--samples","48","--denoise","--sky-strength","1.15","--exposure","1.05")
LUMA=np.array([.2126,.7152,.0722])


def call(args):
    proc=subprocess.run([str(x) for x in args],capture_output=True,timeout=180)
    if proc.returncode:
        raise RuntimeError(f"{args[0]} exited {proc.returncode}: {proc.stderr[-3500:].decode(errors='replace')}")
    return proc.stdout


def digest(data):
    return hashlib.sha256(data).hexdigest()


def emit(dest,s):
    dest.write_text(json.dumps(s,separators=(",",":"))+"\n")


def read_glb(raw,scene):
    magic,version,length,jlen,jtag=struct.unpack_from("<IIIII",raw)
    assert (magic,version,length,jtag)==(0x46546c67,2,len(raw),0x4e4f534a)
    doc=json.loads(raw[20:20+jlen])
    n,bt=struct.unpack_from("<II",raw,20+jlen)
    assert bt==0x004e4942 and 28+jlen+n==len(raw)
    assert not any(k in doc for k in ("images","textures","extensions","animations","skins","cameras"))
    assert doc["nodes"]==[{"mesh":i} for i in range(len(scene["objects"]))]
    def read(k):
        a=doc["accessors"][k];v=doc["bufferViews"][a["bufferView"]]
        dtype={5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]]
        cols={"SCALAR":1,"VEC3":3}[a["type"]];s=np.dtype(dtype).itemsize
        pos=28+jlen+v.get("byteOffset",0)+a.get("byteOffset",0)
        return np.ndarray((a["count"],cols),dtype,raw,pos,(v.get("byteStride",cols*s),s))
    meshes={}
    for obj,m in zip(scene["objects"],doc["meshes"],strict=True):
        p,=m["primitives"]
        v=read(p["attributes"]["POSITION"]).astype(float)
        ix=read(p["indices"]).reshape(-1,3)
        geom=obj["geometry"]
        material=doc["materials"][p["material"]]["pbrMetallicRoughness"]
        assert np.allclose(material["baseColorFactor"],[*obj["material"]["base_color"],1.],atol=1e-6)
        assert np.isfinite(v).all() and len(ix)>0 and ix.max()<len(v)
        if geom["kind"]=="box":
            a=np.array(obj["position"])
            b=np.array(geom["size"])*.5
            assert np.allclose(np.min(v,axis=0),a-b,atol=1e-6)
            assert np.allclose(np.max(v,axis=0),a+b,atol=1e-6)
            assert len(ix)==12
        if obj["id"]=="open-window-wall":
            expected=np.array(geom["positions"],dtype="<f4")+np.array(obj["position"],dtype="<f4")
            assert np.array_equal(v,expected)
            assert np.array_equal(ix,np.array(geom["indices"]).reshape(-1,3))
            unique,index=np.unique(v,axis=0,return_inverse=True)
            welded=index[ix]
            edges=Counter((int(a),int(b)) for tri in welded for a,b in zip(tri,np.roll(tri,-1)))
            assert all(n==edges[b,a]==1 for (a,b),n in edges.items())
            assert len(unique)==16 and len(edges)//2==48 and len(welded)==32
            assert len(unique)-len(edges)//2+len(welded)==0  # one tunnel through the slab
        meshes[obj["id"]]=(v,ix)
    return meshes


def unit(v):
    return v/np.linalg.norm(v)


class Oracle:
    def __init__(self, data):
        self.names=list(data)
        tri=np.concatenate([v[i] for v,i in data.values()])
        self.a=tri[:,0];self.u=tri[:,1]-self.a;self.v=tri[:,2]-self.a
        self.labels=np.concatenate([np.full(len(i),k,dtype=int) for k,(_,i) in enumerate(data.values())])

    def nearest(self,o,d):
        p=np.cross(d,self.v)
        det=(self.u*p).sum(axis=1)
        keep=abs(det)>1e-13
        inv=1./det[keep]
        away=o-self.a[keep]
        q=np.cross(away,self.u[keep])
        a=(away*p[keep]).sum(axis=1)*inv
        b=(q*d).sum(axis=1)*inv
        t=(self.v[keep]*q).sum(axis=1)*inv
        ok=np.flatnonzero((a>=-1e-9)&(b>=-1e-9)&(a+b<=1.+1e-9)&(t>1e-7))
        if not len(ok):
            return None,None
        i=ok[np.argmin(t[ok])]
        return self.names[self.labels[keep][i]], o+t[i]*d


def camera_rays(camera,width,height):
    eye=np.array(camera["eye"])
    f=unit(np.array(camera["target"])-eye)
    r=unit(np.cross(f,[0,1,0]))
    d=np.cross(f,r)
    step=2*math.tan(math.radians(camera["fov_y_deg"])/2)/height
    return eye,lambda x,y: unit(f+r*((x-.5*width)*step)+d*((y-.5*height)*step))


def disk(scene):
    main=unit(np.array(scene["light"]["direction"]))
    x=unit(np.cross(main,[0,1,0]));y=np.cross(x,main)
    a=math.radians(SUN_ANGLE)
    return [main]+[main*math.cos(a)+(x*math.cos(phi)+y*math.sin(phi))*math.sin(a)
              for phi in (i*math.tau/16 for i in range(16))]


def verify_rays(scene,key,model,shuttered):
    eye,ray=camera_rays(scene["camera"],W,H)
    modes={}
    edges={"sill":lambda p:p[1]<.85,
           "header":lambda p:p[1]>2.45,
           "jamb":lambda p:p[2]>.45}
    beam=disk(scene)
    open_oracle,shut_oracle=Oracle(model),Oracle(shuttered)
    assert -3.<eye[0]<3. and 0.<eye[1]<3.2 and -3.45<eye[2]<3.45
    for tag,(i,j) in ROIS[key].items():
        allowed=0;total=0;closed=0
        for iy in range(j-2,j+3):
            for ix in range(i-2,i+3):
                for sx,sy in [(0,0),(1,0),(.5,.5),(0,1),(1,1)]:
                    name,p=open_oracle.nearest(eye,ray(ix+sx,iy+sy))
                    assert name=="uniform-floor" and abs(p[1])<2e-6,(key,tag,name)
                    assert shut_oracle.nearest(eye,ray(ix+sx,iy+sy))[0]=="uniform-floor"
                    origin=p+np.array([0.,1e-5,0.])
                    for d in beam:
                        hit,a=open_oracle.nearest(origin,d)
                        shut,_=shut_oracle.nearest(origin,d)
                        total+=1
                        if tag in edges:
                            assert hit=="open-window-wall" and edges[tag](a),(key,tag,hit,a)
                            assert shut=="open-window-wall"
                        else:
                            assert hit is None and shut=="proof-opaque-shutter",(key,tag,hit,shut)
                        allowed+=hit is None
                        closed+=shut is None
        modes[tag]=dict(center=[i,j],open_solar_rays=allowed,closed_solar_rays=closed,total=total)
    return modes


def linear(ffmpeg,path,width,height):
    data=call((ffmpeg,"-v","error","-threads","1","-i",path,"-pix_fmt","gbrpf32le",
               "-f","rawvideo","-threads:v","1","pipe:1"))
    gbr=np.frombuffer(data,dtype="<f4").reshape(3,height,width)
    rgb=gbr[[2,0,1]].transpose(1,2,0)
    assert np.isfinite(rgb).all() and float(rgb.min())>=0.
    return rgb


def raster_rgb(ffmpeg,path):
    data=call((ffmpeg,"-v","error","-threads","1","-i",path,"-pix_fmt","rgb24",
               "-f","rawvideo","-threads:v","1","pipe:1"))
    assert len(data)==W*H*3
    return data


BLENDER=r"""
import bmesh, bpy, json, math, sys
from collections import Counter
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
images={(i.name,i.source) for i in bpy.data.images}
bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
assert {(i.name,i.source) for i in bpy.data.images}==images
meshes=[o for o in bpy.context.scene.objects if o.type=="MESH"]
verts=tris=0
window_euler=[]
window_volume=[]
minimum_distinct=math.inf
for o in meshes:
    v=[o.matrix_world @ p.co for p in o.data.vertices]
    verts += len(v)
    tris += len(o.data.polygons)
    assert all(len(p.vertices)==3 for p in o.data.polygons)
    # Exact coordinate grouping is the primary proof. For a float32
    # broadphase near |x|=3, 1e-7 can round out of its search interval.
    positions,remap,indices=[],{},[]
    for vertex in o.data.vertices:
        p=tuple(vertex.co)
        if p not in remap:
            remap[p]=len(positions)
            positions.append(p)
        indices.append(remap[p])
    weld=[tuple(indices[i] for i in p.vertices) for p in o.data.polygons]
    assert all(len(set(face))==3 for face in weld)
    half=Counter((face[i],face[(i+1)%3]) for face in weld for i in range(3))
    assert all(n==half[b,a]==1 for (a,b),n in half.items())
    volume=sum(sum(positions[x][k]*(positions[y][(k+1)%3]*positions[z][(k+2)%3]
                     -positions[y][(k+2)%3]*positions[z][(k+1)%3]) for k in range(3))
               for x,y,z in weld)/6
    assert volume>0
    separation=min(math.dist(a,b) for i,a in enumerate(positions) for b in positions[:i])
    minimum_distinct=min(minimum_distinct,separation)
    assert separation>.008  # distinct geometry is orders of magnitude further apart
    mesh=bmesh.new()
    mesh.from_mesh(o.data)
    bmesh.ops.remove_doubles(mesh,verts=list(mesh.verts),dist=1e-6)
    assert len(mesh.verts)==len(positions) and len(mesh.edges)==len(half)//2
    assert all(e.is_manifold for e in mesh.edges) and abs(mesh.calc_volume(signed=True)-volume)<1e-5
    if min(p.x for p in v)<-3.2 and -3.005<max(p.x for p in v)<-2.995:
        window_euler.append(len(mesh.verts)-len(mesh.edges)+len(mesh.faces))
        window_volume.append(volume)
        assert (len(mesh.verts),len(mesh.edges),len(mesh.faces))==(16,48,32)
        analytic=((3.23-(-.04))*(3.69-(-3.69))-(2.45-.85)*(.45-(-1.45)))*.24
        assert abs(volume-analytic)<1e-4
    mesh.free()
assert window_euler==[0] and len(window_volume)==1
print("DAYLIGHT_BLENDER "+json.dumps(dict(meshes=len(meshes),vertices=verts,triangles=tris,
    closed_exact_meshes=len(meshes),minimum_distinct_vertex_m=minimum_distinct,
    window_euler=window_euler[0],window_signed_volume_m3=window_volume[0])))
"""


def measure(exe,ffmpeg,blender,work):
    source=SOURCE.read_bytes()
    assert len(source)<=65_536
    assert all(source==call((sys.executable,"-B",ROOT/"tools/generate_daylight_bindery.py")) for _ in range(2))
    s=json.loads(source)
    assert set(s)=={"version","camera","light","objects"} and len(s["objects"])<=24
    assert all(set(o)=={"id","position","geometry","material"} for o in s["objects"])
    report=json.loads(call((exe,"quality","--scene",SOURCE)))
    counts={k:report["geometry"][k] for k in ("meshes","vertices","triangles")}
    assert report["assessment"]["status"]=="clean"
    assert 0<counts["vertices"]<=2000 and 0<counts["triangles"]<=3600
    assert report["assessment"]["summary"]["closed_welded_meshes"]==counts["meshes"]
    shutter=dict(s,objects=[*s["objects"],SHUTTER])
    emit(work/"shutter-model.json",shutter)
    call((exe,"export","--scene",work/"shutter-model.json","--out",work/"shutter.glb"))
    shut=read_glb((work/"shutter.glb").read_bytes(),shutter)
    result=dict(scene_sha256=digest(source),scene_bytes=len(source),counts=counts)
    render_results={}
    assets=[]
    for key,camera in (("hero",s["camera"]),("reverse",POSE_B)):
        room=dict(s,camera=camera)
        closed=dict(shutter,camera=camera)
        p=work/(key+".scene.json")
        c=work/(key+"-closed.scene.json")
        emit(p,room);emit(c,closed)
        glb=work/(key+".glb")
        call((exe,"export","--scene",p,"--out",glb))
        raw=glb.read_bytes()
        assets.append(raw)
        model=read_glb(raw,room)
        for name,(xyz,ix) in model.items():
            assert np.array_equal(xyz,shut[name][0]) and np.array_equal(ix,shut[name][1])
        geometric=verify_rays(room,key,model,shut)
        def trace(path,out,width,height,*opt):
            return json.loads(call((exe,"trace","--scene",path,"--width",width,"--height",height,
                                    "--seed",SEED,"--sun-angle",SUN_ANGLE,"--out",out,*opt)))
        bright=work/(key+"-sun-only.exr")
        blocked=work/(key+"-closed.exr")
        opts=("--samples","16","--sky-strength","0","--exr")
        trace(p,bright,W//2,H//2,*opts)
        trace(c,blocked,W//2,H//2,*opts)
        a=linear(ffmpeg,bright,W//2,H//2)
        black=linear(ffmpeg,blocked,W//2,H//2)
        assert float(black.max()) < 1e-7,(key,"shutter leaks",float(black.max()))
        means={}
        for tag,(x,y) in ROIS[key].items():
            X,Y=x//2,y//2
            luminance=a[Y-1:Y+2,X-1:X+2]@LUMA
            means[tag]=float(luminance.mean())
            # Actual EXR probes also fall on the same native floor material.
            eye,ray=camera_rays(camera,W//2,H//2)
            hit=Oracle(model)
            for i in range(X-1,X+2):
                for j in range(Y-1,Y+2):
                    for h,k in ((0,0),(0,1),(1,1),(1,0),(.5,.5)):
                        assert hit.nearest(eye,ray(i+h,j+k))[0]=="uniform-floor",(key,tag)
        assert min(means["near"],means["far"])-max(means[n] for n in ("sill","header","jamb"))>.09,(key,means)
        hero=work/(key+".png")
        second=work/(key+"-repeat.png")
        trace(p,hero,W,H,*PRESENTATION)
        trace(p,second,W,H,*PRESENTATION)
        rg=raster_rgb(ffmpeg,hero)
        assert hero.read_bytes()==second.read_bytes() and rg==raster_rgb(ffmpeg,second)
        render_results[key]=dict(camera=camera,glb=digest(raw),png=digest(hero.read_bytes()),
                                 rgb=digest(rg),geometry_rays=geometric,sun_only_mean_y=means,
                                 same_sun_shutter_max_rgb=float(black.max()))
    assert assets[0]==assets[1]
    assert render_results["hero"]["png"]!=render_results["reverse"]["png"]
    result["views"]=render_results
    script=work/"blender_check.py"
    script.write_text(BLENDER)
    output=call((blender,"-b","--factory-startup","--disable-autoexec","-t","1","--python-exit-code","2",
                 "--python",script,"--",work/"hero.glb")).decode(errors="replace")
    (work/"blender.log").write_text(output)
    b,=[l.removeprefix("DAYLIGHT_BLENDER ") for l in output.splitlines() if l.startswith("DAYLIGHT_BLENDER ")]
    actual=json.loads(b)
    assert all(actual[k]==v for k,v in counts.items())
    result["independent_blender"]=actual
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe",type=lambda x:Path(x).resolve())
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--blender",default="blender")
    p.add_argument("--proof-dir",type=lambda x:Path(x).resolve())
    a=p.parse_args()
    if a.proof_dir:
        a.proof_dir.mkdir(parents=True,exist_ok=True)
        measure(a.exe,a.ffmpeg,a.blender,a.proof_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-bindery-") as path:
            measure(a.exe,a.ffmpeg,a.blender,Path(path))


if __name__=="__main__":
    main()
