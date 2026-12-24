"""Replay a real named Jaw bind bake, including weighted cheek overlap."""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
from verify_jaw_clip import attrs, read

ROOT = Path(__file__).resolve().parents[1]
CENTER = (.0501966327, 1.59123516, .0224447157)
RADIUS = .022
ANGLE = -35.
TRANSLATION = (.43, .72, -.17)


def run(binary, *args, ok=True):
    p = subprocess.run([str(binary), *map(str, args)], capture_output=True, timeout=30)
    assert (p.returncode == 0) == ok, (args, p.returncode, p.stdout, p.stderr)
    return json.loads(p.stdout if ok else p.stderr)


def scope(path):
    g, blob = read(path)
    def acc(index):
        return attrs(g, blob, index)
    skin = g["skins"][0]
    mesh = g["meshes"][0]["primitives"][0]
    assert len(g["meshes"]) == len(g["skins"]) == len(g["animations"]) == 1
    joints = skin["joints"]
    by_name = {g["nodes"][joint]["name"]: (i, joint) for i, joint in enumerate(joints)}
    assert len(joints) == 163
    assert "targets" not in mesh
    assert all(k not in g for k in ["extras", "extensions", "extensionsUsed"])
    jaw_index, jaw_node = by_name["jaw"]
    lower = [jaw_node]
    for node in lower:
        lower.extend(g["nodes"][node].get("children", []))
    lower = {i for i, j in enumerate(joints) if j in lower}
    eyes = {by_name[name][0] for name in ("eye.L", "eye.R")}
    assert len(lower) == 19
    animation = g["animations"][0]
    assert animation["name"] == "Jaw"
    assert animation["channels"] == [{"sampler":0,"target":{"node":jaw_node,"path":"rotation"}}]
    [sampler] = animation["samplers"]
    assert sampler["interpolation"] == "LINEAR"
    times = [t[0] for t in acc(sampler["input"])]
    quats = acc(sampler["output"])
    assert len(times) == len(quats) == 5
    assert quats[0] == quats[-1] == (0.,0.,0.,1.)
    for i,(time,quaternion) in enumerate(zip(times,quats)):
        half = .25*math.radians(7.)*(1.-math.cos(math.pi*i/2))
        assert abs(time-i*.4) < 1e-7
        assert math.dist(quaternion,(math.sin(half),0.,0.,math.cos(half))) < 1e-7
    attrs_p = mesh["attributes"]
    p,n,j,w=(acc(attrs_p[key]) for key in ("POSITION","NORMAL","JOINTS_0","WEIGHTS_0"))
    assert len(p)==len(n)==len(j)==len(w)==13380
    assert len(acc(mesh["indices"])) == 26756*3
    pivot=tuple(-v for v in acc(skin["inverseBindMatrices"])[jaw_index][12:15])
    region=[sum(weight for joint,weight in zip(ji,wi) if joint in lower) for ji,wi in zip(j,w)]
    ocular=[i for i,(ji,wi) in enumerate(zip(j,w)) if any(joint in eyes and weight>0. for joint,weight in zip(ji,wi))]
    assert sum(w>0. for w in region) == 831 and len(ocular)==80
    placement = g["nodes"][skin["skeleton"]]["translation"]
    assert math.dist(placement,TRANSLATION)<1e-7
    return g,blob,p,n,region,ocular,pivot,times,quats


def f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def bend(p,n,center,radius,angle):
    x,y,z=(a-b for a,b in zip(p,center))
    q2=x*x+y*y+z*z
    if q2 >= radius*radius:
        return p,n
    t=1.-q2/(radius*radius)
    a=angle*t*t
    s,c=math.sin(a),math.cos(a)
    d=-4.*angle*t/(radius*radius)
    dot=-n[1]*z+n[2]*y
    nx,ny,nz=(v-d*delta*dot for v,delta in zip(n,(x,y,z)))
    normal=(nx,c*ny-s*nz,s*ny+c*nz)
    return (p[0],center[1]+c*y-s*z,center[2]+s*y+c*z), tuple(v/math.hypot(*normal) for v in normal)


def at(p,n,w,pivot,q):
    x,y,z = (a-b for a,b in zip(p,pivot))
    nx,ny,nz = n
    u,d = q[0],q[3]
    s,c = 2*u*d, 1-2*u*u
    out=(p[0],p[1]+w*((c-1)*y-s*z),p[2]+w*(s*y+(c-1)*z))
    normal=(nx,ny+w*((c-1)*ny-s*nz),nz+w*(s*ny+(c-1)*nz))
    return out, tuple(v/math.hypot(*normal) for v in normal)


def compare(base,baked,cpu_log):
    old,a,p,n,weights,eyes,pivot,times,q = scope(base)
    new,b,p2,n2,_,_,_,_,_ = scope(baked)
    for k in ("nodes","scenes","skins","meshes","animations","bufferViews","materials"):
        assert old[k]==new[k],k
    view=new["bufferViews"][new["accessors"][new["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["bufferView"]]
    start=view["byteOffset"]
    end=start+view["byteLength"]
    assert a[:start]==b[:start] and a[end:]==b[end:], "index, inverse bind, time or rotation bytes changed"
    for i in range(13380):
        k=start+i*view["byteStride"]+24
        assert a[k:k+24]==b[k:k+24],"weights or joint indices changed"
    center=tuple(map(f32,CENTER))
    radius=f32(RADIUS)
    angle=math.radians(ANGLE)
    ids={i for i,x in enumerate(p) if math.dist(x,center)<radius}
    working=sorted(i for i in ids if weights[i]>0.)
    assert len(ids)==29 and working==[11767,11893,11894,11895,11906,11907,11937],working
    assert len(eyes)==80 and not ids.intersection(eyes)
    assert {i for i in range(13380) if p2[i]!=p[i]}==ids
    assert {i for i in range(13380) if n2[i]!=n[i]}==ids
    for i in range(13380):
        k=start+i*view["byteStride"]
        assert (a[k:k+12]!=b[k:k+12])==(i in ids)
        assert (a[k+12:k+24]!=b[k+12:k+24])==(i in ids)
    order_delta=0.
    bind_error=[0.,0.]
    for i in range(13380):
        ref_p,ref_n=bend(p[i],n[i],center,radius,angle)
        bind_error[0]=max(bind_error[0],math.dist(ref_p,p2[i]))
        bind_error[1]=max(bind_error[1],math.dist(ref_n,n2[i]))
        if i in working:
            right_pos,_=at(p2[i],n2[i],weights[i],pivot,q[2])
            jaw_pos,jaw_n=at(p[i],n[i],weights[i],pivot,q[2])
            wrong_pos,_=bend(jaw_pos,jaw_n,center,radius,angle)
            order_delta=max(order_delta,math.dist(right_pos,wrong_pos))
    assert bind_error[0]<5e-7 and bind_error[1]<2e-6,bind_error
    assert order_delta>5e-6,order_delta
    print(f"29 support, {len(working)} overlapping Jaw weights, 80 eyes and 13351 outside exact; wrong pose-then-bend diverges by {order_delta:.4g} m.")
    print(f"Independent analytic bind error {bind_error[0]:.4g} m / {bind_error[1]:.4g} normal; all five authored key times and raw channels/weights/indices/IBMs identical.")
    if cpu_log:
        cpu=[line.split()[1:] for line in cpu_log.read_text().splitlines() if line.startswith("jaw-bake-ref ")]
        assert len(cpu)==50,len(cpu)
        world=tuple(map(f32,TRANSLATION))
        error=[0.,0.]
        frames=set()
        for frame,time,i,*expected in cpu:
            frame,i=int(frame),int(i)
            frames.add(frame)
            assert abs(float(time)-times[frame])<1e-9
            out,norm=at(p2[i],n2[i],weights[i],pivot,q[frame])
            out=tuple(x+y for x,y in zip(out,world))
            expected=tuple(map(float,expected))
            error[0]=max(error[0],math.dist(out,expected[:3]))
            error[1]=max(error[1],math.dist(norm,expected[3:]))
        assert frames==set(range(5)) and error[0]<2e-6 and error[1]<2e-6,error
        print(f"Independent f64 vs CPU: 50 P/N pairs at five real keys, max {error[0]:.4g} m / {error[1]:.4g} normal")


def check(new,old,work,cpu):
    raw=json.loads((ROOT/"examples/human.scene.json").read_text())
    raw["objects"][0]["position"]=TRANSLATION
    other=json.loads(json.dumps(raw["objects"][0]))
    other["id"],other["position"]="second_human",[-2.0,.19,.13]
    raw["objects"].append(other)
    base=work/"base.json"
    base.write_text(json.dumps(raw),encoding="utf-8")
    snap=base.read_bytes()
    control={"id":"cheek","space":"object_local_m","anchor_m":CENTER,
             "axis":[1,0,0],"radius_m":RADIUS,"angle_deg":ANGLE,"falloff":"quartic_sphere"}
    other_control={**control,"id":"other"}
    edit={"version":1,"commands":[{"op":"set_point_bend","id":who,"controller":settings}
                                    for who,settings in (("adult_manikin",control),("second_human",other_control))]}
    command=work/"edit.json"
    command.write_text(json.dumps(edit),encoding="utf-8")
    authored=work/"two-authored.json"
    run(new,"apply","--scene",base,"--commands",command,"--out",authored)
    before=authored.read_bytes()
    plain=work/"plain.glb"
    baked=work/"named-jaw.glb"
    wave=work/"named-wave.glb"
    common=("--actor","adult_manikin","--fps","2")
    run(new,"export-animation","--scene",base,*common,"--clip","jaw","--out",plain)
    receipt=run(new,"export-animation","--scene",authored,*common,"--clip","jaw",
                "--bake-point-bend","cheek","--out",baked)
    assert (receipt["clip"],receipt["keys"],receipt["joints"])==("Jaw",5,163)
    assert receipt["point_bend_bake"]=={"actor":"adult_manikin","controller_id":"cheek",
        "mode":"animated_jaw_bind","editable_controller":False,"rig":True,"animation":True}
    compare(plain,baked,cpu)
    run(new,"export-animation","--scene",authored,*common,"--clip","wave",
        "--bake-point-bend","cheek","--out",wave)
    if old:
        before_plain=work/"old-plain.glb"
        before_wave=work/"old-wave.glb"
        run(old,"export-animation","--scene",base,*common,"--clip","jaw","--out",before_plain)
        run(old,"export-animation","--scene",authored,*common,"--clip","wave",
            "--bake-point-bend","cheek","--out",before_wave)
        assert plain.read_bytes()==before_plain.read_bytes()
        assert wave.read_bytes()==before_wave.read_bytes()
        print("Plain Jaw and named translated Wave archive bit-identical to the issued baseline.")
    existing=work/"existing.glb"
    for request,error in [
        (("--clip","jaw","--actor","second_human","--bake-point-bend","cheek"),"unknown_point_bend"),
        (("--clip","jaw","--actor","studio_ground","--bake-point-bend","cheek"),"not_human"),
        (("--clip","jaw","--actor","adult_manikin","--bake-point-bend","Cheek"),"unknown_point_bend"),
        (("--clip","jaw","--actor","adult_manikin"),"point_bend_export"),
        (("--clip","run","--actor","adult_manikin","--bake-point-bend","cheek"),"usage"),
    ]:
        existing.write_bytes(b"do not overwrite")
        absent=work/"absent.glb"
        for output in (existing,absent):
            got=run(new,"export-animation","--scene",authored,*request,"--out",output,ok=False)
            assert got["error"]["code"]==error,got
        assert existing.read_bytes()==b"do not overwrite" and not absent.exists()
    assert base.read_bytes()==snap and authored.read_bytes()==before
    print("Wrong owner/name, unsupported Run and unflagged authored Jaw fail atomically; source untouched.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary",type=Path)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--work-dir",type=Path)
    parser.add_argument("--cpu-log",type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.work_dir) as out:
        check(args.binary.resolve(),args.baseline.resolve() if args.baseline else None,Path(out),args.cpu_log)


if __name__=="__main__":
    main()
