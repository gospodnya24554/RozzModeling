#!/usr/bin/env python3
"""Independent R2 arm FK/skin and issued static-CPU witness, with no edited product."""
import argparse
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from verify_external_actor_arm_red import ELF, BO_GLB, DIMS, sha
from verify_external_actor_pose_oracle import slots_under, capture_geometry
from verify_external_rig_direct import Oracle, authored_scene, write_native

UPPER, LOWER, OPPOSITE = 76, 78, 50
CASES = (("Run",8,0x3e4ccccd),("Walk",24,0x3f1a40ed))
ANGLES = (("neutral",0.,0.),("parent",5.,0.),("child",0.,-7.),("both",5.,-7.))
BUDGET = {
    # Absolute component error in meters / the unit-normal coordinate frame;
    # declared from the exact/one-ULP R129 oracle before any R130 production.
    "position_abs_limit": 2e-7,
    "normal_abs_limit": 2e-7,
    "zero_and_unaffected_require_bit_equality": True,
}


def matrix_z(degrees):
    r=np.deg2rad(degrees)
    c,s=np.cos(r),np.sin(r)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]],dtype="<f8")


def palette(model,clip,key,upper,lower,wrong=None):
    times,tracks=model.clips[clip]
    time=times[key]
    p=model.restp.copy()
    r=Rotation.from_quat(model.restq).as_matrix()
    for slot,role,track in tracks:
        if role=="rotation":
            r[slot]=track([time]).as_matrix()[0]
        else:
            assert role=="translation"
            p[slot]=track[key]
    baseline_local=r.copy()
    for node,deg in [(UPPER,upper),(LOWER,lower)]:
        slot=model.slots[node]
        if deg:
            z=matrix_z(deg)
            r[slot]=z@r[slot] if wrong=="pre" else r[slot]@z

    def global_world(rots):
        result={}
        def locate(node):
            if node not in result:
                slot=model.slots[node]
                local=np.eye(4,dtype="<f8")
                local[:3,:3]=rots[slot]
                local[:3,3]=p[slot]
                parent=model.parents.get(node)
                if parent is None:
                    result[node]=local
                elif node==LOWER and wrong=="uncoupled" and rots is r:
                    result[node]=neutral[parent]@local
                else:
                    result[node]=locate(parent)@local
            return result[node]
        for j in model.joints:
            locate(j)
        return result

    neutral=global_world(baseline_local)
    world=global_world(r)
    return np.stack([world[j] for j in model.joints])@model.inverse


def draw(exe,folder,model,matrices,control):
    scene=authored_scene(model,matrices,control["camera"],control["light"])
    native=folder/"scene.json"
    write_native(scene,native)
    png=folder/"draw.png"
    r=subprocess.run([exe,"render","--scene",native,"--backend","cpu",*DIMS,"--out",png],
                     capture_output=True,timeout=30)
    assert r.returncode==0,r.stderr.decode()
    with Image.open(png) as im:
        assert im.size==(320,240)
        rgb=np.asarray(im.convert("RGB"))
    (folder/"rgb8").write_bytes(rgb.tobytes())
    return rgb


def benchmark(exe,bo,red,room):
    assert sha(exe)==ELF and sha(bo)==BO_GLB
    original=json.loads(red.read_text())
    assert original["issued_elf_sha256"]==ELF
    model=Oracle(bo)
    assert len(model.parts)==40 and len(model.joints)==163
    assert (model.nodes[UPPER]["name"],model.nodes[LOWER]["name"],model.nodes[OPPOSITE]["name"])==(
        "upperarm01.R","lowerarm01.R","upperarm01.L")
    assert model.parents[LOWER]==77 and model.parents[77]==UPPER
    target_sets=[slots_under(model,n) for n in (UPPER,LOWER,OPPOSITE)]
    assert target_sets[1] < target_sets[0] and target_sets[0].isdisjoint(target_sets[2])
    def mask(slots):
        return np.concatenate([np.any((w>0)&np.isin(j,tuple(slots)),axis=1) for _,_,_,j,w,_,_ in model.parts])
    live_counts = [int(mask({model.slots[k]}).sum()) for k in (UPPER,LOWER)]
    assert min(live_counts)>0
    arm,forearm,left_effect=[mask(s) for s in target_sets]
    assert not (forearm&~arm).any()
    shared_support=arm&left_effect
    left=left_effect & ~arm
    assert np.count_nonzero(left)>0
    room.mkdir()
    flags={"upper_descendants.u8":arm,"lower_descendants.u8":forearm,"opposite_arm.u8":left}
    for path,bits in flags.items():
        bits.astype("u1").tofile(room/path)
    report={
        "base_elf_sha256":ELF,"bo_glb_sha256":BO_GLB,"red_receipt_sha256":sha(red),
        "dimensions":[320,240],"numeric_budget":BUDGET,
        "directly_weighted_rows":dict(zip(("upper","lower"),live_counts)),
        "affected_row_counts":{"parent":int(arm.sum()),"child":int(forearm.sum()),
                               "opposite_exclusive":int(left.sum()),"shared_across_arms":int(shared_support.sum())},
        "affected_slots":{"parent":sorted(target_sets[0]),"child":sorted(target_sets[1]),"opposite":sorted(target_sets[2])},
        "mask_sha256":{k:sha(room/k) for k in flags},
        "controls":{},
    }
    for clip,key,tword in CASES:
        camera=original["ordinary_apng"][clip]
        times,tracks=model.clips[clip]
        time=float(times[key])
        assert struct.unpack("<I",struct.pack("<f",time))[0]==tword
        for n in [UPPER,LOWER]:
            assert sum(role=="rotation" and slot==model.slots[n] for slot,role,_ in tracks)==1
        check=palette(model,clip,key,0.,0.)
        assert np.max(np.abs(check-model.matrices(clip,[time])[0]))<5e-14
        trial=room/f"{clip}_{key}"
        trial.mkdir()
        control={"time":time,"time_word":hex(tword),"camera":camera["camera"],"light":camera["light"],"variants":{}}
        ref_shape=ref_rgb=actual_pair=None
        for tag,u,v in ANGLES:
            sub=trial/tag
            sub.mkdir()
            g=palette(model,clip,key,u,v)
            p,n=capture_geometry(sub,model,g)
            rgb=draw(exe,sub,model,g,camera)
            entry={"angles":{"upper":u,"lower":v},"sha256":{k.name:sha(k) for k in sorted(sub.iterdir())}}
            if tag=="neutral":
                ref_shape,ref_rgb=(p,n),rgb
            else:
                changed_mask=arm if u else forearm
                slots=target_sets[0 if u else 1]
                untouched=[i for i in range(len(model.joints)) if i not in slots]
                assert np.array_equal(g[untouched].view("<u8"),check[untouched].view("<u8"))
                for label,a,b in zip(("position","normal"),(p,n),ref_shape):
                    assert np.array_equal(a[~changed_mask].view("<u4"),b[~changed_mask].view("<u4"))
                    assert np.array_equal(a[left].view("<u4"),b[left].view("<u4"))
                    delta=np.linalg.norm(a.astype(np.float64)-b,axis=1)
                    entry[f"{label}_changed"]=int(np.count_nonzero(delta>0.))
                    entry[f"{label}_max_l2"]=float(delta.max())
                    assert entry[f"{label}_changed"]>int(changed_mask.sum()/2)
                entry["rgb_pixels_changed"]=int(np.count_nonzero(np.any(rgb!=ref_rgb,axis=2)))
                assert entry["rgb_pixels_changed"]>20, (clip,key,tag,entry)
                if tag=="both":
                    actual_pair=p
            control["variants"][tag]=entry
        assert actual_pair is not None
        for wrong in ("pre","uncoupled"):
            n=palette(model,clip,key,5.,-7.,wrong)
            p=np.concatenate([a for _,a,_,_,_ in model.pose(n)])
            m=float(np.max(np.linalg.norm(actual_pair.astype(np.float64)-p,axis=1)))
            assert m>0.001,(clip,key,wrong,m)
            control[f"wrong_{wrong}_max_position_l2_m"]=m
        report["controls"][f"{clip}_{key}"]=control
    out=room/"oracle.json"
    out.write_text(json.dumps(report,indent=2)+"\n")
    print(f"{sha(out)} {out}")


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("issued",type=Path)
    q.add_argument("bo",type=Path)
    q.add_argument("red",type=Path)
    q.add_argument("new_output_dir",type=Path)
    a=q.parse_args()
    benchmark(a.issued.resolve(strict=True),a.bo.resolve(strict=True),a.red.resolve(strict=True),a.new_output_dir.resolve())
