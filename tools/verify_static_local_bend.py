"""Verify explicit terminal static local bend via the real CLI and raw GLB."""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
ORIGIN=(2.18,-.46,.71)
RADIUS=.25
ANGLE=-27.


def run(exe,*args,ok=True):
    p=subprocess.run([str(exe),*map(str,args)],capture_output=True,timeout=20)
    assert (p.returncode==0)==ok,(args,p.returncode,p.stdout,p.stderr)
    return json.loads(p.stdout if ok else p.stderr)


def write(path,data):
    path.write_text(json.dumps(data),encoding="utf-8")
    return path


def f32(v):
    return struct.unpack("<f",struct.pack("<f",v))[0]


def unit(v):
    n=math.hypot(*v)
    return tuple(x/n for x in v)


def cross(a,b):
    x,y,z=a
    u,v,w=b
    return y*w-z*v,z*u-x*w,x*v-y*u


def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def mul(a,s):
    return tuple(x*s for x in a)


def glb(path):
    r=path.read_bytes()
    magic,v,n,js,tag=struct.unpack_from("<4sIII4s",r)
    assert (magic,v,n,tag)==(b"glTF",2,len(r),b"JSON")
    g=json.loads(r[20:20+js]);base=28+js
    assert not set(("skins","animations","extras")).intersection(g)
    def read(i):
        acc=g["accessors"][i];view=g["bufferViews"][acc["bufferView"]]
        f=struct.Struct("<"+{5123:"H",5125:"I",5126:"f"}[acc["componentType"]]*
                         {"SCALAR":1,"VEC2":2,"VEC3":3}[acc["type"]])
        at=base+view.get("byteOffset",0)+acc.get("byteOffset",0)
        stride=view.get("byteStride",f.size)
        return [r[at+j*stride:at+j*stride+f.size] for j in range(acc["count"])]
    return [tuple(read(prim["attributes"][k]) for k in ("POSITION","NORMAL","TEXCOORD_0"))+(read(prim["indices"]),)
            for m in g["meshes"] for prim in m["primitives"]]


def fixture(prefix,origin=ORIGIN):
    scene=json.loads((ROOT/"examples/human.scene.json").read_text())
    p=[[.21+.072*x,.17+.073*y,.12+.009*x-.007*y] for y in range(6) for x in range(8)]
    n=[unit((-.12,.1,1.)) for _ in p]
    uv=[[-.25+.21*x,.15+.235*y] for y in range(6) for x in range(8)]
    tri=[]
    for y in range(5):
        for x in range(7):
            i=y*8+x
            tri += [i,i+1,i+8,i+1,i+9,i+8]
    mesh={"kind":"mesh","positions":p,"normals":n,"uv":uv,"indices":tri}
    object_={"id":"plate","position":origin,"geometry":{"kind":"modified","source":mesh,"modifiers":[prefix]},
             "material":{"base_color":[.31,.49,.62],"roughness":.7,"metallic":0}}
    other={**object_,"id":"sibling","position":(-.9,.15,.4),"geometry":mesh}
    scene["objects"]=[object_,other]
    return scene


def ctrl(anchor,radius=RADIUS,angle=ANGLE):
    return {"id":"hinge","space":"object_local_m","anchor_m":anchor,
            "axis":[0,1,0],"radius_m":radius,"angle_deg":angle,"falloff":"quartic_sphere"}


def batch(*cmd):
    return {"version":1,"commands":list(cmd)}


def set_cmd(controller):
    return {"op":"set_point_bend","id":"plate","controller":controller}


def apply(exe,model,out,data,ok=True):
    commands=write(out.parent/"batch.json",data)
    return run(exe,"apply","--scene",model,"--commands",commands,"--out",out,ok=ok)


def point(p,center):
    v=sub(p,center)
    r2=sum(x*x for x in v)
    if r2>=RADIUS**2:
        return p
    f=(1-r2/RADIUS**2)**2
    sn,cs=math.sin(math.radians(ANGLE)*f),math.cos(math.radians(ANGLE)*f)
    x,y,z=v
    return add(center,(cs*x+sn*z,y,-sn*x+cs*z))


def normal(p,n,center):
    t=unit(cross(n,(1.,0.,0.)))
    b=cross(n,t)
    def d(a):
        return sub(point(add(p,mul(a,1e-7)),center),point(sub(p,mul(a,1e-7)),center))
    return unit(cross(d(t),d(b)))


def affine(prefix,p,n):
    if prefix["kind"]=="scale":
        factors=prefix["factors"]
        return tuple(x*s for x,s in zip(p,factors)),unit(tuple(x/s for x,s in zip(n,factors)))
    def apply(v):
        x,y,z=v
        ax,ay,az=map(math.radians,prefix["degrees"])
        cx,cy,cz=map(math.cos,(ax,ay,az))
        sx,sy,sz=map(math.sin,(ax,ay,az))
        y,z=cx*y-sx*z,sx*y+cx*z
        x,z=cy*x+sy*z,-sy*x+cy*z
        return cz*x-sz*y,sz*x+cz*y,z
    return apply(p),apply(n)


def edge_anchor(positions):
    # Require exactly RADIUS in both real arithmetic on exported float32s
    # and in the implementation. Keep every other vertex unambiguously away
    # from the edge so one-bit rounding cannot hide a support-regression.
    for idx,e in enumerate(positions):
        center=(f32(e[0]-.25),e[1],e[2])
        if e[0]-center[0]!=RADIUS:
            continue
        distances=[math.dist(p,center) for p in positions]
        if sum(d<RADIUS-1e-6 for d in distances)>=4 and sum(d>RADIUS+1e-6 for d in distances)>=5 and all(
            abs(d-RADIUS)>1e-6 or i==idx for i,d in enumerate(distances)
        ):
            return center,idx
    raise AssertionError("could not build exact isolated edge")


def legacy_mode(exe,model,out):
    run(exe,"export","--scene",model,"--out",out)


def named(exe,model,out,ok=True):
    return run(exe,"export","--scene",model,"--actor","plate","--bake-point-bend","hinge","--out",out,ok=ok)


def expected_scope(exe,path,kind,mode):
    d=path.parent
    local=fixture(kind,(0,0,0))
    local_path=write(d/"local.json",local)
    legacy_mode(exe,local_path,d/"local.glb")
    [bare,_]=glb(d/"local.glb")
    positions=[struct.unpack("<3f",v) for v in bare[0]]
    normals=[struct.unpack("<3f",v) for v in bare[1]]
    source=local["objects"][0]["geometry"]["source"]
    expected=[affine(kind,p,n) for p,n in zip(source["positions"],source["normals"])]
    assert len(positions)==len(normals)==len(expected)
    assert max(math.dist(p,ep) for p,(ep,en) in zip(positions,expected))<3e-7
    assert max(math.dist(n,en) for n,(ep,en) in zip(normals,expected))<6e-7
    center,edge=edge_anchor(positions)
    assert math.dist(positions[edge],center)==RADIUS
    c=ctrl(center)
    scene=fixture(kind)
    path=write(path,scene)
    frozen=d/"bent.json"
    if mode=="descriptor":
        scene["objects"][0]["geometry"]["modifiers"].append({"kind":"local_bend","controller":c})
        write(frozen,scene)
        res=run(exe,"inspect","--scene",frozen)
        assert res["scene"]["objects"][0]["geometry"]["modifiers"][1]["kind"]=="local_bend"
        return
    if mode=="bake":
        scene["objects"][0]["geometry"]["modifiers"].append({"kind":"local_bend","controller":c})
        write(frozen,scene)
        named(exe,frozen,d/"baked.glb")
        return
    apply(exe,path,frozen,batch(set_cmd(c)))
    if mode=="set":
        return
    snap=frozen.read_bytes()
    geometry=json.loads(snap)["objects"][0]["geometry"]
    assert [m["kind"] for m in geometry["modifiers"]]==[kind["kind"],"local_bend"]
    assert geometry["modifiers"][0]==kind
    # Verify full typed source bytes after a clear, omitted controller only.
    base_file=d/"before.glb"
    legacy_mode(exe,path,base_file)
    cleared=d/"cleared.json"
    apply(exe,frozen,cleared,batch({"op":"clear_point_bend","id":"plate","controller_id":"hinge"}))
    legacy_mode(exe,cleared,d/"cleared.glb")
    assert (d/"cleared.glb").read_bytes()==base_file.read_bytes()
    a=run(exe,"inspect","--scene",path)["scene"]
    b=run(exe,"inspect","--scene",cleared)["scene"]
    assert a==b
    res=named(exe,frozen,d/"baked.glb")
    assert res["point_bend_bake"]=={"actor":"plate","controller_id":"hinge","mode":"static_modifier",
                                  "editable_controller":False,"rig":False,"animation":False}
    [prior,sibling]=glb(base_file)
    [baked,other]=glb(d/"baked.glb")
    assert prior[2:]==baked[2:] and sibling==other
    assert prior[1]==bare[1] and prior[2:]==bare[2:]
    assert max(math.dist(struct.unpack("<3f",v),add(p,ORIGIN)) for v,p in zip(prior[0],positions))<3e-7
    assert prior[0][edge]==baked[0][edge] and prior[1][edge]==baked[1][edge]
    changed=outside=0
    p_err=n_err=0.
    for i,(p,n) in enumerate(zip(positions,normals)):
        pp=struct.unpack("<3f",baked[0][i]);nn=struct.unpack("<3f",baked[1][i])
        if math.dist(p,center)>=RADIUS:
            assert prior[0][i]==baked[0][i] and prior[1][i]==baked[1][i],i
            outside+=1
        else:
            changed+=prior[0][i]!=baked[0][i]
        p_err=max(p_err,math.dist(pp,add(point(p,center),ORIGIN)))
        n_err=max(n_err,math.dist(nn,normal(p,n,center)))
    assert changed>=4 and outside>=5 and p_err<6e-7 and n_err<2e-6,(changed,outside,p_err,n_err)
    existing=d/"protected.glb"
    existing.write_bytes(b"prior")
    for dest in [existing,d/"missing.glb"]:
        e=run(exe,"export","--scene",frozen,"--out",dest,ok=False)
        assert e["error"]["code"]=="point_bend_export"
    assert existing.read_bytes()==b"prior" and not (d/"missing.glb").exists()
    assert frozen.read_bytes()==snap and path.is_file()
    print(f"{kind['kind']}: post-stage P/N residuals {p_err:.4g} m/{n_err:.4g}; {changed} moved, {outside} outside incl exact edge {edge}, UV/indices/sibling byte-exact; clear GLB identical.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe",type=Path)
    p.add_argument("--mode",choices=["all","set","descriptor","bake"],default="all")
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for kind in [{"kind":"rotate","degrees":[19.,41.,-13.]},{"kind":"scale","factors":[1.6,.65,1.35]}]:
            d=Path(tmp)/kind["kind"];d.mkdir()
            expected_scope(args.exe.resolve(),d/"fixture.json",kind,args.mode)


if __name__=="__main__":
    main()
