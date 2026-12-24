"""Verify the real ordinary and weighted Wave GLBs at every emitted key and one playback midpoint."""
import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from verify_nose_patch import cli, glb
from verify_stock_weighted_leaf import ACTOR, NEW, ORIGIN, add, cmds

R83 = "24c665cec5f95c08f3149fef62bfe3a2831ad193e5d24f19aa865bf60c87520f"


def norm(v):
    return tuple(x/math.hypot(*v) for x in v)


def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b))


def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def rigid(q,t):
    x,y,z,w=norm(q)
    return (1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),t[0],
            2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),t[1],
            2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y),t[2],0.,0.,0.,1.)


def mult(a,b):
    return tuple(math.fsum(a[4*r+k]*b[4*k+c] for k in range(4)) for r in range(4) for c in range(4))


def tx(m,v,direction=False):
    h=(*v,float(not direction))
    return tuple(dot(m[4*r:4*r+4],h) for r in range(3))


class Shot:
    def __init__(self,file):
        self.doc,self.access=glb(file)
        self.skin=self.doc["skins"][0]
        self.nodes=self.doc["nodes"]
        self.joints=self.skin["joints"]
        self.root=self.skin["skeleton"]
        self.clip=self.doc["animations"][0]
        self.prim=self.doc["meshes"][0]["primitives"][0]
        self.tracks={}
        self.time=None
        for ch in self.clip["channels"]:
            link=ch["target"]
            sampler=self.clip["samplers"][ch["sampler"]]
            assert sampler["interpolation"]=="LINEAR"
            times=bytes(self.access(sampler["input"]))
            assert self.time is None or times==self.time
            self.time=times
            w={"translation":3,"rotation":4}[link["path"]]
            key=(link["node"],link["path"])
            assert key not in self.tracks
            self.tracks[key]=list(struct.iter_unpack("<"+"f"*w,self.access(sampler["output"])))
            assert len(self.tracks[key])==79
        self.times=[x[0] for x in struct.iter_unpack("<f",self.time)]
        assert len(self.times)==79 and self.times[0]==0. and self.times[-1]==2.5999999046325684
        blocks=struct.iter_unpack("<16f",self.access(self.skin["inverseBindMatrices"]))
        self.inverse=[tuple(m[4*c+r] for r in range(4) for c in range(4)) for m in blocks]
        assert len(self.inverse)==len(self.joints)
        self.ids,self.weights=(list(struct.iter_unpack(fmt,self.attr(name))) for fmt,name in
                               (("<4H","JOINTS_0"),("<4f","WEIGHTS_0")))

    def attr(self,semantic):
        return self.access(self.prim["attributes"][semantic])

    def global_at(self,i,j):
        overrides={}
        for (node,kind),keys in self.tracks.items():
            a,b=keys[i],keys[j]
            if i==j:
                result=a
            elif kind=="rotation":
                # The exact midpoint of shortest-path SLERP.
                result=norm(tuple(x+(-y if dot(a,b)<0 else y) for x,y in zip(norm(a),norm(b))))
            else:
                result=tuple((x+y)/2 for x,y in zip(a,b))
            overrides[node,kind]=result
        world={}
        todo=[(self.root,rigid((0,0,0,1),(0,0,0)))]
        while todo:
            node,up=todo.pop()
            assert node not in world
            item=self.nodes[node]
            loc=rigid(overrides.get((node,"rotation"),item["rotation"]),
                      overrides.get((node,"translation"),item["translation"]))
            world[node]=mult(up,loc)
            todo.extend((child,world[node]) for child in item.get("children",()))
        return world

    def evaluate(self,index,matrices,v,direction=False):
        row=zip(self.ids[index],self.weights[index])
        terms=[(tx(matrices[j],v,direction),w) for j,w in row if w>0.]
        mass=math.fsum(w for _,w in terms)
        val=tuple(math.fsum(p[k]*w for p,w in terms)/mass for k in range(3))
        return norm(val) if direction else val


def validate(stock_path, mixed_paths, anchor):
    stock=Shot(stock_path)
    cases=[Shot(p) for p in mixed_paths]
    assert stock.clip["name"]=="Wave" and len(stock.joints)==163 and len(stock.tracks)==8
    parent=stock.joints[79]
    leaf=cases[0].joints[163]
    assert stock.nodes[parent]["name"]=="lowerarm02.R"
    for sign,shot in zip((0,10,-10),cases):
        assert shot.clip["name"]=="WaveWithCustomLeaf"
        assert shot.time==stock.time and shot.joints==stock.joints+[leaf]
        assert shot.nodes[shot.root]["translation"]==stock.nodes[stock.root]["translation"]==ORIGIN
        assert shot.nodes[parent]["children"]==stock.nodes[parent]["children"]+[leaf]
        assert all(shot.nodes[j]==stock.nodes[j] for j in stock.joints if j!=parent)
        assert shot.nodes[leaf]["name"]==NEW and shot.nodes[leaf]["rotation"]==[0.,0.,0.,1.]
        assert shot.inverse[:163]==stock.inverse
        assert math.dist(anchor,[-shot.inverse[163][i] for i in (3,7,11)])<3e-7
        assert all(shot.tracks[k]==v for k,v in stock.tracks.items())
        if sign:
            assert set(shot.tracks)==set(stock.tracks)|{(leaf,"rotation")}
            expected=(math.sin(math.radians(sign/2)),0.,0.,math.cos(math.radians(sign/2)))
            assert all(math.dist(q,expected)<3e-7 for q in shot.tracks[leaf,"rotation"])
        else:
            assert shot.tracks==stock.tracks
        assert all(shot.attr(tag)==stock.attr(tag) for tag in ("POSITION","NORMAL"))
        assert shot.access(shot.prim["indices"])==stock.access(stock.prim["indices"])
    for s in cases[1:]:
        assert s.inverse==cases[0].inverse
        for tag in ("JOINTS_0","WEIGHTS_0"):
            assert s.attr(tag)==cases[0].attr(tag)
    zero=cases[0]
    active=set()
    for i,(ids0,w0,ids1,w1) in enumerate(zip(stock.ids,stock.weights,zero.ids,zero.weights,strict=True)):
        if 163 not in ids1:
            assert ids0==ids1 and w0==w1
            continue
        active.add(i)
        before={j:w for j,w in zip(ids0,w0) if w>0.}
        after={j:w for j,w in zip(ids1,w1) if w>0.}
        take=after.pop(163)
        after[79]=after.get(79,0.)+take
        assert before==after and math.fsum(w0)==math.fsum(w1)
    assert len(active)==24 and len(stock.ids)-len(active)==13356
    positions=list(struct.iter_unpack("<3f",stock.attr("POSITION")))
    normals=list(struct.iter_unpack("<3f",stock.attr("NORMAL")))
    tris=[t for t in struct.iter_unpack("<3H",stock.access(stock.prim["indices"]))
          if any(k in active for k in t)]
    hood=set(k for t in tris for k in t)
    assert len(tris)==69 and len(hood)==47

    def check(i,j,bounds):
        worlds=[shot.global_at(i,j) for shot in (stock,*cases)]
        for x in worlds[1:]:
            assert all(x[b]==worlds[0][b] for b in stock.joints)
        skin=[list(mult(world[b],ib) for b,ib in zip(shot.joints,shot.inverse,strict=True))
              for shot,world in zip((stock,*cases),worlds,strict=True)]
        b,a,p,n=skin
        assert max(abs(x-y) for x,y in zip(a[163],b[79]))<3e-7
        base={k:stock.evaluate(k,b,positions[k]) for k in hood}
        neutral=max(math.dist(base[k],zero.evaluate(k,a,positions[k])) for k in active)
        delta_n=max(math.dist(stock.evaluate(k,b,normals[k],True),
                             zero.evaluate(k,a,normals[k],True)) for k in active)
        wrong=a[:]
        wrong[163]=mult(mult(worlds[1][parent],rigid(zero.nodes[leaf]["rotation"],zero.nodes[leaf]["translation"])),
                       stock.inverse[79])
        error=max(math.dist(base[k],zero.evaluate(k,wrong,positions[k])) for k in active)
        peak=[]
        minarea=mincos=1.
        for shot,parts in zip(cases[1:],(p,n),strict=True):
            changed={k:shot.evaluate(k,parts,positions[k]) for k in hood}
            peak.append(max(math.dist(changed[k],base[k]) for k in active))
            for f in tris:
                a0,a1,a2=(base[k] for k in f)
                b0,b1,b2=(changed[k] for k in f)
                v=cross(sub(a1,a0),sub(a2,a0)); u=cross(sub(b1,b0),sub(b2,b0))
                minarea=min(minarea,math.hypot(*u)/math.hypot(*v))
                mincos=min(mincos,dot(norm(v),norm(u)))
            assert math.dist(tx(a[163],anchor),tx(parts[163],anchor))<3e-7
        bounds[:]=[max(bounds[0],neutral),max(bounds[1],delta_n),min(bounds[2],*peak),
                   max(bounds[3],error),min(bounds[4],minarea),min(bounds[5],mincos)]
        assert neutral<3e-7 and delta_n<3e-7 and min(peak)>.0006 and max(peak)<.0007
        assert error>.01 and minarea>.01 and mincos>0.

    accum=[0.,0.,float("inf"),0.,1.,1.]
    for k in range(79):
        check(k,k,accum)
    for shot in (stock,*cases):
        assert shot.global_at(0,0)==shot.global_at(78,78)
    print(f"Actual emitted keys 0..78: neutral P {accum[0]:.3g}m / N {accum[1]:.3g}; "
          f"signed peak ≥{accum[2]*1e3:.5g}mm, wrong inverse {accum[3]*1e3:.4g}mm; "
          f"all 13356 outside rows invariant, min area ratio {accum[4]:.6g}, min face cosine {accum[5]:.6g}")
    mid=[0.,0.,float("inf"),0.,1.,1.]
    check(19,20,mid)
    print(f"One playback midpoint {(stock.times[19]+stock.times[20])/2:.9f}s: "
          f"neutral P {mid[0]:.3g}m; no native off-key parity or continuous collision claim")


def check(binary, baseline, folder):
    with baseline.open("rb") as stream:
        assert file_digest(stream,"sha256").hexdigest()==R83
    capture=cli(baseline,"pick-rig-surface","--preset","human","--actor",ACTOR,
                "--origin","-.432,1.148,.25","--direction","0,0,-1")["surface"]["hit"]
    assert capture["triangle_index"]==7217
    op=folder/"command.json"
    plain=folder/"stock.scene.json"
    placement={"op":"modify_object","id":ACTOR,"position":ORIGIN}
    op.write_text(json.dumps(cmds(placement)))
    cli(baseline,"apply","--preset","human","--commands",op,"--out",plain)
    stock=folder/"issued-r83-wave.glb"
    gone=folder/"candidate-ordinary-wave.glb"
    for exe,out in ((baseline,stock),(binary,gone)):
        cli(exe,"export-animation","--scene",plain,"--actor",ACTOR,"--clip","wave","--out",out)
    assert stock.read_bytes()==gone.read_bytes()
    exported=[]
    for sign in (0,10,-10):
        scene=folder/f"{sign:+}.scene.json"
        op.write_text(json.dumps(cmds(placement,add(capture,angle=sign))))
        cli(baseline,"apply","--preset","human","--commands",op,"--out",scene)
        before=scene.read_bytes()
        out=folder/f"{sign:+}.wave.glb"
        report=cli(binary,"export-animation","--scene",scene,"--actor",ACTOR,"--custom-wave-export",NEW,
                   "--out",out)
        assert report["scope"]=="stock_wave_constant_weighted_leaf" and report["fps"]==30
        assert report["keys"]==79 and report["joints"]==164 and scene.read_bytes()==before
        exported.append(out)
        held0,held1=[folder/f"{sign:+}.{name}.held.glb" for name in ("old","candidate")]
        for exe,dest in ((baseline,held0),(binary,held1)):
            cli(exe,"export-animation","--scene",scene,"--actor",ACTOR,"--custom-joint-pose",NEW,"--out",dest)
        assert held0.read_bytes()==held1.read_bytes()
    validate(stock,exported,capture["anchor_m"])
    print("Issued R83 ordinary Wave and all three existing held exports remain byte-identical.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--against-r83",type=Path,required=True)
    args=parser.parse_args()
    with TemporaryDirectory(prefix="rozz-full-wave-leaf-") as tmp:
        check(args.candidate.resolve(strict=True),args.against_r83.resolve(strict=True),Path(tmp))
