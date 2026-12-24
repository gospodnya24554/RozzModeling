#!/usr/bin/env python3
"""Replay native authoring sample, then independently evaluate its exported glTF hierarchy."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess

from reference_scene_png import decoded_reference_rgb


def load_glb(path):
    b = path.read_bytes()
    magic, version, size, n, typ = struct.unpack_from("<4sIIII", b)
    assert (magic, version, size, typ) == (b"glTF", 2, len(b), 0x4e4f534a)
    doc = json.loads(b[20:20+n])
    nbin, typ = struct.unpack_from("<II", b, 20+n)
    data = b[28+n:]
    assert typ == 0x004e4942 and nbin == len(data)

    def rows(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        n = {"SCALAR":1, "VEC3":3, "VEC4":4, "MAT4":16}[a["type"]]
        fmt = struct.Struct("<"+str(n)+{5121:"B",5123:"H",5125:"I",5126:"f"}[a["componentType"]])
        stride = v.get("byteStride", fmt.size)
        off = a.get("byteOffset", 0)
        assert off + (a["count"]-1)*stride+fmt.size <= v["byteLength"]
        return [fmt.unpack_from(data, v.get("byteOffset",0)+off+j*stride) for j in range(a["count"])]
    return doc, rows


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))


def mul(a,s):
    return tuple(x*s for x in a)


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def qmul(a,b):
    return (*add(add(mul(a[:3],b[3]),mul(b[:3],a[3])),cross(a,b)),a[3]*b[3]-sum(x*y for x,y in zip(a[:3],b[:3])))


def rotate(q,v):
    c = cross(q,v)
    return add(v,mul(add(mul(c,q[3]),cross(q,c)),2))


def sample_target(keys,tick):
    at = next((i for i,k in enumerate(keys) if k["tick"]>tick),len(keys))
    a,b = keys[(at-1)%len(keys)],keys[at%len(keys)]
    if a==b:
        return a["target"]
    blend=((tick-a["tick"])%1000)/((b["tick"]-a["tick"])%1000)
    return add(a["target"],mul(sub(b["target"],a["target"]),blend))


def inspect(path, recipe):
    d,rows = load_glb(path)
    skin,anim=d["skins"][0],d["animations"][0]
    nodes=d["nodes"]
    names={nodes[j]["name"]:j for j in skin["joints"]}
    m=recipe["objects"][0]["geometry"]["motion"]
    assert len(names)==163+5*len(m["followers"])
    bind={i:(tuple(n.get("translation",[0,0,0])),tuple(n.get("rotation",[0,0,0,1]))) for i,n in enumerate(nodes)}
    parents={c:i for i,n in enumerate(nodes) for c in n.get("children",[])}
    samplers=anim["samplers"]
    times=[x[0] for x in rows(samplers[0]["input"])]
    assert all(a<b for a,b in zip(times,times[1:]))
    for track in m.get("tracks",[]):
        for k in track["keys"]:
            assert min(abs(t/times[-1]*1000-k["tick"]) for t in times)<0.00015
    channels=[]
    for c in anim["channels"]:
        s=samplers[c["sampler"]]
        assert s["input"]==samplers[0]["input"] and s.get("interpolation","LINEAR")=="LINEAR"
        channels.append((c["target"]["node"],c["target"]["path"],rows(s["output"])))
    prim=d["meshes"][0]["primitives"][0]
    a=prim["attributes"]
    pos,ji,wts,colors=[rows(a[key]) for key in ["POSITION","JOINTS_0","WEIGHTS_0","COLOR_0"]]
    assert len(pos)==len(ji)==len(wts)==len(colors)
    assert all(abs(sum(w)-1)<1e-5 for w in wts)
    assert max(max(j) for j in ji)<len(names)
    assert max(x[0] for x in rows(prim["indices"]))<len(pos)
    def fk(loc):
        memo={}
        def one(j):
            if j not in memo:
                p,q=loc[j]
                if j in parents:
                    pp,qq=one(parents[j]);p,q=add(pp,rotate(qq,p)),qmul(qq,q)
                memo[j]=p,q
            return memo[j]
        return {name:one(j)[0] for name,j in names.items()}
    rest=fk(bind)
    chains={"arm_l":["upperarm01.L","lowerarm01.L","wrist.L"],"arm_r":["upperarm01.R","lowerarm01.R","wrist.R"],
            "leg_l":["upperleg01.L","lowerleg01.L","foot.L"],"leg_r":["upperleg01.R","lowerleg01.R","foot.R"]}
    residual=0.0; stretch=0.0
    for ix,t in enumerate(times):
        local=dict(bind)
        for j,k,data in channels:
            p,q=local[j]
            local[j]=(data[ix],q) if k=="translation" else (p,data[ix])
        world=fk(local)
        for tr in m.get("tracks",[]):
            top,mid,end=chains[tr["limb"]]
            seg=[math.dist(rest[top],rest[mid]),math.dist(rest[mid],rest[end])]
            for b,c,length in [(top,mid,seg[0]),(mid,end,seg[1])]:
                stretch=max(stretch,abs(math.dist(world[b],world[c])-length))
            target=sample_target(tr["keys"],t/times[-1]*1000)
            # Supplied witness targets are strictly inside the reachable annulus.
            offset=mul(target,sum(seg))
            assert abs(seg[0]-seg[1])+0.0001<math.dist(offset,[0]*3)<sum(seg)-0.0001
            residual=max(residual,math.dist(world[end],add(world[top],offset)))
    assert residual<0.000025 and stretch<0.000010,(residual,stretch)
    for k in m["followers"]:
        bones=[names[f"{k}.{i:02}"] for i in range(1,6)]
        assert all(parents[b]==a for a,b in zip(bones,bones[1:]))
        assert all(any(j==b and path=="rotation" and any(v[:3]!=(0,0,0) for v in rows_) for j,path,rows_ in channels) for b in bones)
        ids=[skin["joints"].index(b) for b in bones]
        assert all(any(j[0]==idx and w==(1.,0.,0.,0.) for j,w in zip(ji,wts)) for idx in ids)
    print(f"GLB: {len(pos)} vertices, {len(names)} joints, {len(times)} strictly increasing samples, independent FK max endpoint {residual:.8f} m, max segment length drift {stretch:.8f} m",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,required=True)
    parser.add_argument("--baseline",type=Path,help="accepted R147 native executable")
    parser.add_argument("--work",type=Path,required=True,help="new output directory")
    parser.add_argument("--scene",type=Path,default=Path(__file__).resolve().parents[1]/"examples/authored-motion.scene.json")
    args=parser.parse_args()
    exe=args.engine.resolve(); work=args.work.resolve(); work.mkdir()
    recipe=json.loads(args.scene.read_text())
    id_=recipe["objects"][0]["id"]
    def run(e,*argv):
        r=subprocess.run([e,*map(str,argv)],env={**os.environ,"ROZZ_THREADS":"1"},capture_output=True,check=False)
        if r.returncode:raise ValueError((argv,r.stdout[-1500:],r.stderr[-1500:]))
    def save(name,cfg):
        p=work/(name+".json");p.write_text(json.dumps(cfg));return p
    human=recipe["objects"][0]["geometry"]
    clip=human["motion"]["clip"]
    def export(name,source,clip,e=exe):
        path=work/(name+".glb")
        run(e,"export-animation","--scene",source,"--actor",id_,"--clip",clip,"--fps","7","--out",path)
        return path
    edited=save("motion",recipe)
    inspect(export("authored",edited,clip),recipe)
    # The existing one-off FK command is not another authoring layer. Check both
    # a plain and a facially morphed layered actor, absent output and existing bytes.
    face=json.loads(json.dumps(recipe))
    face["objects"][0]["geometry"]["facial_form"]={"jaw_width":0.12,"cheek_depth":0.06,"smile":0.25}
    both=save("motion-with-face",face)
    for n,source in enumerate([edited,both]):
        for op,ext in [("render","png"),("export-animation","glb")]:
            p=work/f"refused-{n}-{op}.{ext}"
            argv=[exe,op,"--scene",source,"--actor",id_,"--clip",clip,"--pose-joint","lowerarm01.R","--pose-axis","0,0,1","--pose-angle-deg","0","--out",p]
            seen=set(work.iterdir())
            for existed in [False,True]:
                if existed: p.write_bytes(b"untouched valid user bytes")
                r=subprocess.run(argv,capture_output=True,check=False)
                assert r.returncode!=0
                error=json.loads(r.stderr+r.stdout)["error"]["code"]
                assert error==("motion_scope" if op=="render" else "usage"),error
                if existed: assert p.read_bytes()==b"untouched valid user bytes" and set(work.iterdir())==seen|{p}
                else: assert not p.exists() and set(work.iterdir())==seen
    print("Manual FK refusal for layered and face+layer actors: no new or partial PNG or GLB; existing destinations untouched.",flush=True)
    plain=json.loads(json.dumps(recipe))
    del plain["objects"][0]["geometry"]["motion"]
    src=save("plain",plain)
    if args.baseline:
        for c in ["idle","walk","run","wave","jaw"]:
            old,new=export(c+"-old",src,c,args.baseline.resolve()),export(c+"-new",src,c)
            assert old.read_bytes()==new.read_bytes()
        print("Five stock animation GLBs byte-identical to R147.",flush=True)
    def pic(config,name):
        out=work/(name+".png")
        run(exe,"render","--scene",config,"--actor",id_,"--clip",clip,"--time","0.37","--width","168","--height","144","--out",out)
        return decoded_reference_rgb(out.read_bytes(),168,144)[1]
    ikonly=json.loads(json.dumps(recipe));del ikonly["objects"][0]["geometry"]["motion"]["followers"]
    frames=[pic(f,n) for f,n in [(src,"vanilla"),(save("keyed",ikonly),"ik"),(edited,"strands")]]
    # Rear-view witness makes hair, cloth and tail all visible.
    diffs=[sum(a[i:i+3]!=b[i:i+3] for i in range(0,len(a),3)) for a,b in zip(frames,frames[1:])]
    assert min(diffs)>5,diffs
    print("CPU preview RGB changes, unedited -> authored IK -> follower geometry:",diffs)
    print("Executable SHA256:",hashlib.sha256(exe.read_bytes()).hexdigest())

if __name__=="__main__":
    main()
