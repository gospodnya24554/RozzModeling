"""Independent GLB/u16 skin checker for the single stock-nose child."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from verify_jaw_clip import attrs, read

ROOT = Path(__file__).resolve().parents[1]
ACTOR = "adult_manikin"
JOINT = "nose_tip_demo"
ORIGIN = np.array([1.25, .375, -.625])
PARENT, NEW = 103, 163


def cli(exe, *args, code=None):
    p = subprocess.run([exe, *map(str,args)],capture_output=True,timeout=25)
    if code is not None:
        assert p.returncode == 1 and not p.stdout, (args,p)
        error = json.loads(p.stderr)["error"]
        assert error["code"] == code, (args,error)
        return error
    assert p.returncode == 0 and not p.stderr,(args,p)
    return json.loads(p.stdout)


def load(path):
    doc, blob = read(path)
    def acc(index, dtype=np.float32):
        return np.array(attrs(doc,blob,index),dtype=dtype)
    def semantic(name):
        prim = doc["meshes"][0]["primitives"][0]
        if name == "indices":
            return acc(prim[name],np.uint32)
        if name == "inverseBindMatrices":
            return acc(doc["skins"][0][name])
        return acc(prim["attributes"][name],np.uint16 if name=="JOINTS_0" else np.float32)
    return doc,acc,semantic


def magnitude(p):
    return float(np.max(np.linalg.norm(p,axis=-1)))


def validate_glb(stock, path, degrees, anchor, cpu=None):
    old,_,before = load(stock)
    got,acc,after = load(path)
    skin,older=got["skins"][0],old["skins"][0]
    assert len(skin["joints"])==164 and skin["joints"][:163]==older["joints"]
    nodes=got["nodes"]
    new=skin["joints"][NEW]
    par=skin["joints"][PARENT]
    assert nodes[new]["name"]==JOINT and nodes[par]["name"]=="head"
    assert nodes[par]["children"]==old["nodes"][par]["children"]+[new]
    for j in older["joints"]:
        copy=nodes[j].copy()
        if j==par:
            copy["children"]=copy["children"][:-1]
        assert copy==old["nodes"][j],j
    place=nodes[skin["skeleton"]]
    assert np.array_equal(place["translation"],ORIGIN) and place["children"]==old["nodes"][older["skeleton"]]["children"]
    for semantic in ("POSITION","NORMAL","indices"):
        assert before(semantic).tobytes()==after(semantic).tobytes(),semantic
    assert before("inverseBindMatrices").tobytes()==after("inverseBindMatrices")[:NEW].tobytes()
    assert np.linalg.norm(after("inverseBindMatrices")[NEW,12:15]+anchor)<2e-7
    assert nodes[new]["rotation"]==[0.,0.,0.,1.]
    head=-before("inverseBindMatrices")[PARENT,12:15].astype("d")
    assert np.linalg.norm(head+nodes[new]["translation"]-anchor)<3e-7
    p=after("POSITION").astype("d")
    n=after("NORMAL").astype("d")
    assert p.shape==n.shape==(13380,3)
    w0,w=before("WEIGHTS_0"),after("WEIGHTS_0")
    j0,j=before("JOINTS_0"),after("JOINTS_0")
    old_units=np.rint(w0.astype("d")*65535).astype(np.int64)
    units=np.rint(w.astype("d")*65535).astype(np.int64)
    assert (units.sum(axis=1)==65535).all()
    parent_weight=np.sum(old_units*(j0==PARENT),axis=1)
    r2=.018**2
    seed = before("indices").reshape(-1,3)[346]
    centre = p[seed].mean(axis=0)
    assert np.linalg.norm(centre-anchor)<2e-7
    transfer=np.rint(parent_weight*np.maximum(0,1.-np.sum((p-centre)**2,axis=1)/r2)**2).astype("i8")
    support=transfer>0
    assert support.sum()==74 and transfer.max()==49177
    assert np.all(np.any((j==NEW)&(units>0),axis=1)==support)
    assert np.array_equal(np.sum(units*(j==NEW),axis=1),transfer)
    assert np.array_equal(np.sum(units*(j==PARENT),axis=1),parent_weight-transfer)
    assert w[~support].tobytes()==w0[~support].tobytes()
    assert j[~support].tobytes()==j0[~support].tobytes()
    other=(j0!=PARENT)&(old_units>0)
    assert w[other].tobytes()==w0[other].tobytes()
    assert j[other].tobytes()==j0[other].tobytes()
    action,=got["animations"]
    assert action["name"]=="CustomNosePose"
    assert action["channels"]==[{"sampler":0,"target":{"node":new,"path":"rotation"}}]
    sampler,=action["samplers"]
    assert sampler["interpolation"]=="LINEAR"
    assert acc(sampler["input"]).ravel().tolist()==[0.,1.]
    q=acc(sampler["output"]).astype("d")
    a=np.deg2rad(degrees)
    want=np.array([np.sin(a/2),0.,0.,np.cos(a/2)])
    assert np.array_equal(q[0],q[1]) and np.linalg.norm(q[0]-want)<1e-7
    axis_x,_,_,qw=q[0]/np.linalg.norm(q[0])
    sine,cosine=2*axis_x*qw,1-2*axis_x**2
    R=np.array(((1,0,0),(0,cosine,-sine),(0,sine,cosine)))
    effect=np.sum(w*(j==NEW),axis=1)[:,None]
    origin=ORIGIN
    pivot = -after("inverseBindMatrices")[NEW,12:15].astype("d")
    moved=p+origin+((p-pivot)@R.T-(p-pivot))*effect
    transformed_n=n+(n@R.T-n)*effect
    transformed_n/=np.linalg.norm(transformed_n,axis=1)[:,None]
    assert np.array_equal(moved[~support],(p+origin)[~support])
    assert .0007<magnitude(moved-(p+origin))<.0008
    if cpu is not None:
        position=magnitude(moved-cpu[:,:3])
        # The CPU keeps previously generated *world-coordinate* stock
        # normals on untouched vertices; GLB bind normals are object-local.
        normal=magnitude(transformed_n[support]-cpu[support,3:])
        assert position < 2e-6 and normal < 1e-3,(position,normal)
        print(f"{degrees:+d}° actual CPU vs 164th-node GLB: 13380 positions {position:.4g} m; 74 affected normals {normal:.4g}")
    np.save(path.with_suffix(".npy"),moved,allow_pickle=False)
    print(f"{degrees:+d}°: 74 strictly head-only transfers, 49177/65535 peak, all unrelated weights and all bind geometry exact")


def verify(exe,old,d,cpu):
    raw=json.loads((ROOT/"examples"/"human.scene.json").read_text())
    raw["objects"][0]["position"]=ORIGIN.tolist()
    scene=d/"stock.scene.json"
    scene.write_text(json.dumps(raw))
    def op(name, op):
        p=d/name
        p.write_text(json.dumps({"version":1,"commands":[{"op":name.split(".")[0],"id":ACTOR,**op}]}))
        return p
    data={"id":JOINT,"profile":"stock_nose_v1","parent":"head","axis":"x",
          "triangle_index":346,"barycentric":[1/3]*3,"radius_m":.018,"angle_deg":10}
    add=op("add_custom_joint.json",{"joint":data})
    active=d/"active.scene.json"
    cli(exe,"apply","--scene",scene,"--commands",add,"--out",active)
    info=cli(exe,"inspect-rig","--scene",active,"--actor",ACTOR)["rig"]
    assert info["joint_count"]==164 and not info["point_bend"]["adds_joint"]
    anchor=np.array(info["custom_joint"]["anchor_m"])
    assert np.linalg.norm(anchor-np.array([-.001286831568,1.608136654,.05307489634]))<2e-7
    for i,degrees in enumerate((10,-10)):
        src=active
        if degrees==-10:
            src=d/"negative.scene.json"
            cli(exe,"apply","--scene",active,"--commands",op("set_custom_joint_angle.json",{"joint_id":JOINT,"angle_deg":-10}),"--out",src)
        fn=d/f"custom{degrees:+d}.glb"
        cli(exe,"export-animation","--scene",src,"--actor",ACTOR,"--custom-joint-pose",JOINT,"--out",fn)
        stock=d/"baseline.glb"
        cli(old,"export-animation","--scene",scene,"--actor",ACTOR,"--clip","jaw","--fps","12","--out",stock)
        validate_glb(stock,fn,degrees,anchor,None if cpu is None else cpu[i])
    cleared=d/"cleared.scene.json"
    clear=op("clear_custom_joint.json",{"joint_id":JOINT})
    cli(exe,"apply","--scene",active,"--commands",clear,"--out",cleared)
    assert cli(exe,"inspect-rig","--scene",cleared,"--actor",ACTOR)["rig"]["joint_count"]==163
    for clip in ("idle","walk","run","wave","jaw"):
        args=["export-animation","--actor",ACTOR,"--clip",clip,"--fps","12","--out"]
        a,b=d/"existing.glb",d/"after-clear.glb"
        cli(old,"export-animation","--scene",scene,*args[1:],a)
        cli(exe,"export-animation","--scene",cleared,*args[1:],b)
        assert a.read_bytes()==b.read_bytes(),clip
    named = d/"named-bend.scene.json"
    cli(old,"apply","--scene",scene,"--commands",ROOT/"examples"/"human-nose.commands.json","--out",named)
    stock_saved = d/"ordinary-saved.scene.json"
    saved_batch = d/"ordinary-saved.commands.json"
    saved_batch.write_text(json.dumps({"version":1,"commands":[{"op":"set_joint_pose","id":ACTOR,
        "pose":{"joint":"lowerarm01.R","axis":[0,0,1],"angle_deg":15,"base_clip":"wave",
                "base_seconds":0.48749998}}]}))
    cli(old,"apply","--scene",scene,"--commands",saved_batch,"--out",stock_saved)
    static = json.loads(scene.read_text())
    static["objects"] = [{
        **static["objects"][1],"id":"panel","position":[2.1,.42,-.35],
        "geometry":{"kind":"modified","source":{"kind":"mesh",
                     "positions":[[0,0,0],[.10,0,.04],[0,.12,.03],[.12,.12,.05],[.72,0,.05],[.72,.12,.15]],
                     "indices":[0,1,2,1,3,2,1,4,3,4,5,3]},
                    "modifiers":[{"kind":"rotate","degrees":[10,17,21]},
                                 {"kind":"local_bend","controller":{
                                     "id":"bend","space":"object_local_m","anchor_m":[0,0,0],"axis":[0,1,0],
                                     "radius_m":.29,"angle_deg":-31,"falloff":"quartic_sphere"}}]}
    }]
    panel = d/"panel.scene.json"
    panel.write_text(json.dumps(static))
    old_file,new_file=d/"retained-old.glb",d/"retained-new.glb"
    for args in [
        ["export-animation","--scene",named,"--actor",ACTOR,"--clip","wave","--bake-point-bend","nose"],
        ["export-animation","--scene",named,"--actor",ACTOR,"--clip","jaw","--bake-point-bend","nose"],
        ["export-animation","--scene",stock_saved,"--actor",ACTOR,"--saved-joint-pose"],
        ["export","--scene",panel,"--actor","panel","--bake-point-bend","bend"],
    ]:
        a=cli(old,*args,"--out",old_file)
        b=cli(exe,*args,"--out",new_file)
        assert old_file.read_bytes()==new_file.read_bytes(),args
        assert a.get("point_bend_bake")==b.get("point_bend_bake"),args
    print("Legacy named jaw/wave and static-panel bakes plus EditorialPose remain byte-identical.")
    keep=d/"hold.glb"; sentinel=b"preserve previous bytes"
    keep.write_bytes(sentinel)
    cli(exe,"export-animation","--scene",active,"--clip","wave","--out",keep,code="custom_joint_pose_required")
    cli(exe,"export","--scene",active,"--out",keep,code="custom_joint_pose_required")
    cli(exe,"export-animation","--scene",active,"--actor",ACTOR,"--custom-joint-pose","other",
        "--out",keep,code="unknown_custom_joint")
    assert keep.read_bytes()==sentinel
    for r in (.022,.028):
        bad=op("add_custom_joint.json",{"joint":{**data,"radius_m":r}})
        e=cli(exe,"apply","--scene",scene,"--commands",bad,"--out",d/"untouched.json",
              code="custom_joint_weight_budget")
        assert "fifth positive" in e["message"] and not (d/"untouched.json").exists()
    print("Clearing recovers all five ordinary GLBs against the exact incumbent; incompatible modes and fifth-weight cases are atomic.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--old",type=Path,required=True)
    p.add_argument("--cpu",type=Path,help="optional candidate CPU position/normal raw test capture")
    p.add_argument("--work",type=Path,help="retain GLBs/expectations in this new directory")
    args=p.parse_args()
    a,b=args.binary.resolve(strict=True),args.old.resolve(strict=True)
    cpu=None if args.cpu is None else np.fromfile(args.cpu,dtype="<f4").reshape(2,13380,6)
    if args.work:
        args.work.mkdir(mode=0o700)
        verify(a,b,args.work.resolve(),cpu)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-stock-nose-") as d:
            verify(a,b,Path(d),cpu)


if __name__=="__main__":
    main()
