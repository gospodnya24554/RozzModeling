"""Reproduce the native profile checks, without a model provider or external assets.
python tools/verify_r148_authored_cast.py /path/to/rozzmodeling [--baseline /path/to/R147]
Only the standard library is needed. Temporary meshes/captures are not shipped.
"""
import argparse
import collections
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from reference_scene_png import decoded_reference_rgb

ROOT = Path(__file__).resolve().parents[1]
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(exe,*args):
    r=subprocess.run([exe,*map(str,args)],capture_output=True,env={**os.environ,"ROZZ_THREADS":"1"})
    if r.returncode: raise AssertionError((args,r.stderr.decode(),r.stdout.decode()))
    return json.loads(r.stdout)
def load(ex):
    return json.loads((ROOT/"examples"/ex).read_text())
def scene(d,name,v):
    f=d/(name+".json");f.write_text(json.dumps(v));return f
class Glb:
    def __init__(self,f):
        raw=f.read_bytes(); magic,version,length,n,kind=struct.unpack_from("<4sIII4s",raw)
        assert magic==b"glTF" and version==2 and length==len(raw) and kind==b"JSON"
        self.doc=json.loads(raw[20:20+n]);self.blob=raw[28+n:]
        assert len(self.blob)==self.doc["buffers"][0]["byteLength"]
    def rows(self,a):
        acc=self.doc["accessors"][a];v=self.doc["bufferViews"][acc["bufferView"]]
        st=struct.Struct("<"+{5121:"B",5123:"H",5125:"I",5126:"f"}[acc["componentType"]]*{"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4,"MAT4":16}[acc["type"]])
        stride=v.get("byteStride",st.size);a=v.get("byteOffset",0)+acc.get("byteOffset",0)
        assert a+(acc["count"]-1)*stride+st.size<=v.get("byteOffset",0)+v["byteLength"]
        return [st.unpack_from(self.blob,a+i*stride) for i in range(acc["count"])]
    def prim(self):return self.doc["meshes"][0]["primitives"][0]
    def positions(self):return self.rows(self.prim()["attributes"]["POSITION"])
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def scale(a,f):return tuple(x*f for x in a)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def unit(a):return scale(a,1/math.sqrt(dot(a,a)))
def qmul(a,b):
    v=add(add(scale(a[:3],b[3]),scale(b[:3],a[3])),cross(a[:3],b[:3]))
    return (*v,a[3]*b[3]-dot(a[:3],b[:3]))
def rotate(q,v):return add(v,scale(cross(q[:3],add(cross(q[:3],v),scale(v,q[3]))),2))
def capture(e,f,d,name,route="render",wh=(220,180)):
    p=d/(name+".png");args=[route,"--scene",f,"--width",wh[0],"--height",wh[1],"--out",p]
    if route=="trace": args+=["--samples",4,"--seed",17]
    run(e,*args);return decoded_reference_rgb(p.read_bytes(),*wh)[1]
def pix(a,b):
    assert len(a)==len(b)
    return sum(a[i:i+3]!=b[i:i+3] for i in range(0,len(a),3))
def export(e,f,d,name,actor=None,clip="walk",fps=24):
    p=d/(name+".glb")
    if actor is None:run(e,"export","--scene",f,"--out",p)
    else:run(e,"export-animation","--scene",f,"--actor",actor,"--clip",clip,"--fps",fps,"--out",p)
    return p
def verify_walk(g,info):
    d=g.doc;prim=g.prim();nodes=d["nodes"];jn=d["skins"][0]["joints"];ns=[nodes[i] for i in jn]
    parents={child:idx for idx,n in enumerate(nodes) for child in n.get("children",[])}
    assert len(jn)==info["joint_count"]
    pos=g.positions();weights=g.rows(prim["attributes"]["WEIGHTS_0"]);ids=g.rows(prim["attributes"]["JOINTS_0"])
    mass=collections.Counter()
    for js,ws in zip(ids,weights):
        assert min(ws)>=0 and abs(sum(ws)-1)<2e-6
        for j,w in zip(js,ws):mass[j]+=w
    assert min(mass[j] for j in range(len(jn)))>0.49
    for i,b in enumerate(info["joints"]):
        assert ns[i]["name"]==b["name"] and parents.get(jn[i])==(None if b["parent_index"] is None else jn[b["parent_index"]])
    anim=d["animations"][0];tracks={}
    for c in anim["channels"]:
        s=anim["samplers"][c["sampler"]];target=c["target"]
        times=g.rows(s["input"]); tracks[target["node"],target["path"]]=g.rows(s["output"])
    duration=times[-1][0];contacts=info["gait"]["contacts"];last={};max_error=0;worst=0;max_lifts=[0.]*len(contacts);steps=0
    for k,(time,) in enumerate(times):
        world={}
        for i,j in enumerate(jn):
            n=nodes[j];p=tracks[j,"translation"][k] if (j,"translation") in tracks else n["translation"]
            q=tracks[j,"rotation"][k] if (j,"rotation") in tracks else n["rotation"]
            if parents.get(j) is not None:
                par=world[parents[j]];p=add(par[0],rotate(par[1],p));q=qmul(par[1],q)
            world[j]=(p,q)
        root=world[jn[0]][0]
        if k==0:start=root
        worst=max(worst,math.dist(root,add(start,(0,0,info["clips"][0]["root_distance_m"]*time/duration))))
        for idx,c in enumerate(contacts):
            j=jn[c["paw"]];p,q=world[j];bind=info["joints"][c["paw"]]["bind_head_object_m"]
            phase=(time/duration+c["phase"])%1;prev=last.get(idx)
            if prev is not None and prev[0]<0.66 and phase<0.66 and phase>prev[0]:
                max_error=max(max_error,math.dist(prev[1],p));steps+=1
                assert abs(p[1]-bind[1])<3e-5 and abs(q[3])>0.99999
            max_lifts[idx]=max(max_lifts[idx],p[1]-bind[1]);last[idx]=(phase,p)
    assert steps>=8 and max_error<3e-5 and worst<2e-6 and min(max_lifts)>0.01
    print("tree/joints/skin_vertices/root_m/stance_pairs/max_paw_drift_m/peak_lifts_m",len(jn),len(pos),round(info["clips"][0]["root_distance_m"],5),steps,max_error,max_lifts)
def main():
    parser=argparse.ArgumentParser();parser.add_argument("executable",type=Path);parser.add_argument("--baseline",type=Path)
    args=parser.parse_args();e=args.executable.resolve();print("native SHA256",sha(e),flush=True)
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);base=load("r148-portrait.scene.json");actor=base["objects"][0]["id"]
        # Single ordinary material retains the exact row order for checking morph addition.
        for key in ["eye_size","hair_volume"]:base["objects"][0]["geometry"]["facial_form"].pop(key)
        f=scene(d,"portrait",base);anim=Glb(export(e,f,d,"human-walk",actor));stat=Glb(export(e,f,d,"human-bind"))
        mesh=anim.doc["meshes"][0];p=anim.prim();target=stat.positions();rest=anim.positions()
        assert mesh["extras"]["targetNames"]==["Smile","BrowRaise","Frown","Squint"] and len(anim.doc["skins"][0]["joints"])==163
        ws=mesh["weights"]; ds=[anim.rows(t["POSITION"]) for t in p["targets"]]
        assert all(abs(a-b)<1e-6 for a,b in zip(ws,[.92,.15,0.,.30]))
        assert all(sum(math.sqrt(dot(a,a))>1e-5 for a in v)>20 for v in ds)
        err=max(math.dist(q,tuple(r[k]+sum(w*t[i][k] for w,t in zip(ws,ds)) for k in range(3))) for i,(r,q) in enumerate(zip(rest,target)))
        assert err<1.5e-6,err
        no=copy.deepcopy(base);no["objects"][0]["geometry"]["facial_form"].pop("skin_detail")
        fn=scene(d,"no-pore",no);plain=Glb(export(e,fn,d,"no-pore-bind"));v0=plain.positions()
        assert v0==target[:len(v0)] and (len(target)-len(v0))%7==0
        count=(len(target)-len(v0))//7
        assert count>100 and len(stat.rows(stat.prim()["indices"]))-len(plain.rows(plain.prim()["indices"]))==42*count
        depth=[];area=[];centers=[];influences=[anim.rows(p["attributes"][k]) for k in ["JOINTS_0","WEIGHTS_0"]]
        # Infer each pore's original parent triangle from its three outer edges;
        # verify rows against independent barycentric reconstruction on the neutral bind.
        index=[r[0] for r in anim.rows(p["indices"])];parent={}
        for a,b,c in zip(index[::3],index[1::3],index[2::3]):
            old=[j for j in (a,b,c) if j<len(v0)];new=[j for j in (a,b,c) if j>=len(v0)]
            if len(old)==2 and len(new)==1:parent.setdefault((new[0]-len(v0))//7,set()).update(old)
        max_weight_error=0.
        for i in range(len(v0),len(target),7):
            r=target[i:i+7];normal=unit(cross(sub(r[1],r[0]),sub(r[3],r[0])));h=dot(sub(r[0],r[6]),normal)
            source=sorted(parent[(i-len(v0))//7]);assert len(source)==3
            a,b,c=[rest[j] for j in source];ab,ac=sub(b,a),sub(c,a);den=dot(ab,ab)*dot(ac,ac)-dot(ab,ac)**2
            # Rim points are on the triangle plane. The center is intentionally recessed.
            for j in range(i,i+6):
                d0=sub(rest[j],a);u=(dot(d0,ab)*dot(ac,ac)-dot(d0,ac)*dot(ab,ac))/den
                v=(dot(d0,ac)*dot(ab,ab)-dot(d0,ab)*dot(ab,ac))/den
                expected=collections.defaultdict(float)
                for weight,k in zip([1-u-v,u,v],source):
                    for joint,w in zip(influences[0][k],influences[1][k]):expected[joint]+=weight*w
                actual=dict((joint,w) for joint,w in zip(influences[0][j],influences[1][j]) if w)
                assert {k for k,w in expected.items() if w>1e-6}<=set(actual)
                max_weight_error=max(max_weight_error,max(abs(w-actual.get(k,0)) for k,w in expected.items()))
            assert 0.000002<h<0.0006,h
            depth.append(h);area.append(max(math.dist(r[k],r[(k+3)%6]) for k in range(3)));centers.append((r[6],normal))
        assert max_weight_error<0.00015,max_weight_error
        print("max skin-weight reconstruction residual",max_weight_error)
        print("human/baseline_verts/pits/final_verts/morph_pos_error_m/depth_um_span/diameter_mm_span",
              len(v0),count,len(target),err,[round(v*1e6,3) for v in [min(depth),max(depth)]],[round(v*1000,3) for v in [min(area),max(area)]],flush=True)
        choices=[(x,n) for x,n in centers if 1.53<x[1]<1.70 and 0.009<x[0]<0.11 and n[2]>.5]
        assert choices
        center,n=max(choices,key=lambda xn:xn[1][2])
        for doc in [base,no]:
            doc["camera"]={"eye":add(center,scale(n,.065)),"target":center,"fov_y_deg":17}
        ff,fn=[scene(d,name,j) for name,j in [("pores-zoom",base),("smooth-zoom",no)]]
        for route in ["render","trace"]:
            a=capture(e,ff,d,route+"-detail",route);b=capture(e,fn,d,route+"-smooth",route);change=pix(a,b)
            assert change>30,(route,change);print("closeup",route,"changed_RGB_pixels",change,flush=True)
        ft=ROOT/"examples/r148-tree-walker.scene.json";info=run(e,"inspect-rig","--scene",ft,"--actor","Tern")["rig"]
        verify_walk(Glb(export(e,ft,d,"three-feet","Tern",fps=30)),info)
        gi=Glb(export(e,ft,d,"tree-idle","Tern",clip="idle",fps=12));assert gi.doc["animations"][0]["name"]=="Idle"
        alt=load("r148-tree-walker.scene.json");j=alt["objects"][0]["geometry"]["skeleton"]["joints"];j[17]["parent"]=1;j[17]["point"]=[-.20,.48,.06]
        fa=scene(d,"different-tree",alt);new=Glb(export(e,fa,d,"changed-parent","Tern",fps=30));infoa=run(e,"inspect-rig","--scene",fa,"--actor","Tern")["rig"];verify_walk(new,infoa)
        a=capture(e,ft,d,"initial-tree");b=capture(e,fa,d,"changed-tree");c=pix(a,b);assert c>25
        print("reparented joint, native render changed",c,flush=True)
        # Nine independently crossed forms with identical overall stature,
        # material, seed and camera. Body/head changes are not counted from color.
        silhouettes={};lower={};full=[]
        for body in ["rangy","compact","powerful"]:
            for face in ["oval","angular","round"]:
                src=load("human.scene.json");src["objects"]=src["objects"][:1];geo=src["objects"][0]["geometry"]
                geo["facial_form"]={"jaw_width":0,"cheek_depth":0,"identity":{"body":body,"face":face,"seed":722}}
                path=scene(d,body+"-"+face,src);surf=Glb(export(e,path,d,body+"-"+face)).positions()
                full.append(hashlib.sha256(b"".join(struct.pack("<3f",*r) for r in surf)).digest())
                if body not in lower:lower[body]=[r for r in surf if r[1]<1.36]
                else: assert lower[body]==[r for r in surf if r[1]<1.36],(body,face)
                silhouettes[body,face]=[(round(min(r[0] for r in surf if lo<r[1]<hi),5),round(max(r[2] for r in surf if lo<r[1]<hi),5)) for lo,hi in [(0.80,0.96),(1.17,1.31),(1.54,1.67)]]
        assert len(set(full))==9 and len(set(tuple(rows[:2]) for rows in silhouettes.values()))==3
        assert len(set(rows[2] for rows in silhouettes.values()))>=3
        print("3x3 body/head pairs: 9 distinct full meshes; all three bodies exactly independent of face below 1.36 m")
        if args.baseline:
            orig=args.baseline.resolve();print("R147 SHA256",sha(orig))
            h=load("human.scene.json");h["objects"]=h["objects"][:1];seed=load("r147-articulated-cast.scene.json");legacy_creature=next(o for o in seed["objects"] if o["geometry"]["kind"]=="creature")
            for name,v,who in [("stock",h,h["objects"][0]["id"]),("r147-head",{**seed,"objects":[seed["objects"][0]]},seed["objects"][0]["id"]),("r147-creature",{**seed,"objects":[legacy_creature]},legacy_creature["id"])]:
                path=scene(d,name,v)
                for mode in ["static","walk"]:
                    a,b=[export(exe,path,d,name+mode+str(i),None if mode=="static" else who,fps=8) for i,exe in enumerate([e,orig])]
                    assert a.read_bytes()==b.read_bytes(),(name,mode);print("exact legacy",name,mode,sha(a))
                assert capture(e,path,d,name+"-new")==capture(orig,path,d,name+"-old")
            print("three unchanged CPU captures",flush=True)
if __name__=="__main__":main()
