#!/usr/bin/env python3
"""Independent real-Bo late posed-triangle collapse, not malformed GLB input."""
import argparse
import copy
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from verify_external_actor_pose import BASE_ELF, BO_GLB, call, good, sha
from verify_external_actor_pose_oracle import authored_rotation_and_skin
from verify_external_rig_direct import Oracle, topology


def build(source, target):
    model = Oracle(source)
    parts = model.parts
    skin5 = authored_rotation_and_skin(model, 5.)
    slot_r, slot_fixed = model.slots[78], model.slots[0]
    inverse_fixed = np.linalg.inv(skin5[slot_fixed])
    doc = copy.deepcopy(model.d)
    raw = bytearray(model.bin)

    def array(accessor, typ, lanes):
        acc = doc["accessors"][accessor]
        v = doc["bufferViews"][acc["bufferView"]]
        return np.frombuffer(raw, typ, count=acc["count"]*lanes,
                             offset=v.get("byteOffset",0)+acc.get("byteOffset",0)).reshape(-1,lanes)

    # Reuse an existing triangle of a large observed mesh. Select two
    # distinct valid bind points whose differently weighted skin matrices
    # land on one identical f32 point *only* after the local +5 degree edit.
    which = 0
    n = model.root_order[which]
    attr = doc["meshes"][doc["nodes"][n]["mesh"]]["primitives"][0]["attributes"]
    pos = array(attr["POSITION"], "<f4", 3)
    joints = array(attr["JOINTS_0"], "<u2", 4)
    weights = array(attr["WEIGHTS_0"], "<f4", 4)
    name, p, norm, _, _, faces, _ = parts[which]
    assert len(faces)>100
    a,b,c = map(int, faces[93])
    rng = np.random.default_rng(129)
    for i in range(10_000):
        p0 = (p[a] + rng.uniform(-0.02,0.02,3)).astype("<f4")
        q = (skin5[slot_r,:3,:3] @ p0 + skin5[slot_r,:3,3]).astype("<f4")
        p1 = (inverse_fixed[:3,:3] @ q + inverse_fixed[:3,3]).astype("<f4")
        q2 = (skin5[slot_fixed,:3,:3] @ p1 + skin5[slot_fixed,:3,3]).astype("<f4")
        if np.array_equal(q.view("<u4"), q2.view("<u4")) and not np.array_equal(p0,p1):
            break
    else:
        raise AssertionError("independent fixture search could not construct collapse")
    pos[a],pos[b] = p0,p1
    joints[a]=[slot_r,0,0,0]
    joints[b]=[slot_fixed,0,0,0]
    weights[[a,b]]=[[1.,0.,0.,0.],[1.,0.,0.,0.]]
    doc["accessors"][attr["POSITION"]]["min"]=pos.min(0).tolist()
    doc["accessors"][attr["POSITION"]]["max"]=pos.max(0).tolist()
    for key,arr in [("JOINTS_0",joints),("WEIGHTS_0",weights)]:
        acc=doc["accessors"][attr[key]]
        if "min" in acc: acc["min"]=arr.min(0).tolist()
        if "max" in acc: acc["max"]=arr.max(0).tolist()
    js=json.dumps(doc,separators=(",",":")).encode()
    js+=b" "*(-len(js)%4)
    target.write_bytes(struct.pack("<4sIII4s",b"glTF",2,28+len(js)+len(raw),len(js),b"JSON")+
                       js+struct.pack("<I4s",len(raw),b"BIN\0")+raw)
    bad = Oracle(target)
    poses = {
        "Walk0": bad.matrices("Walk",[float(bad.clips["Walk"][0][0])])[0],
        "Run0": bad.matrices("Run",[float(bad.clips["Run"][0][0])])[0],
        "Walk12-neutral": authored_rotation_and_skin(bad,0.),
        "Walk12-plus5": authored_rotation_and_skin(bad,5.),
    }
    cuts={}
    for label, palette in poses.items():
        failures={}
        for mesh, ps, _, fs, _ in bad.pose(palette):
            tiny,_,_,_=topology(ps,fs)
            if tiny.size: failures[mesh]=tiny.tolist()
        cuts[label]=failures
    assert not cuts["Walk0"] and not cuts["Run0"] and not cuts["Walk12-neutral"], cuts
    assert 93 in cuts["Walk12-plus5"][name], cuts
    return {"glb_sha256":sha(target), "modified_mesh":name, "triangle":93, "vertex_rows":[a,b,c],
            "bind_rows":[p0.tolist(),p1.tolist()], "collapsed_f32_world_point":q.tolist(),
            "degenerate_by_pose":cuts}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen",type=Path)
    parser.add_argument("bo",type=Path)
    parser.add_argument("new_output_directory",type=Path)
    args=parser.parse_args()
    exe,source=(p.resolve(strict=True) for p in (args.frozen,args.bo))
    assert sha(exe)==BASE_ELF and sha(source)==BO_GLB
    room=args.new_output_directory.resolve()
    room.mkdir()
    target=room/"late-collapse.glb"
    report=build(source,target)
    p=room/"neutral.rzactor"
    good(call(exe,"place-external-actor","--asset",target,"--translate","0,0,0","--out",p))
    for clip in ("Walk","Run"):
        dest=room/(clip+".png")
        got=good(call(exe,"play-external-rig","--actor-project",p,"--clip",clip,
            "--fps","24","--width","128","--height","112","--out",dest))
        report[f"frozen_valid_{clip}"]={"frames":got["frames"],"sha256":sha(dest)}
    path=room/"late-oracle.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(f"{path}: {sha(path)}")


if __name__=="__main__":
    main()
