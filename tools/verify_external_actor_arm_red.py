#!/usr/bin/env python3
"""Frozen issued R129 command baseline for the exact proposed R130 actor scope."""
import argparse
import json
from pathlib import Path
import struct
import shutil

from verify_external_actor_pose import BO_GLB, call, good, sha

ELF = "0e62eeea077efaaf54999720a3b637e082686abc9ae026790145c4d4042275da"
LEGACY_TIME = 0x3E9A40ED
DIMS = ("--width", "320", "--height", "240")
ROUTE = "pose-external-actor"
VIEW = "render-external-actor-pose"
ACTOR = "--actor-project"
GLB_MAGIC = b"RZACTR1\0"
POSE_MAGIC = b"RZACTR2\0"


def fail(result, code, path):
    rc,r=result
    assert rc==1 and not r["ok"] and r["error"]["code"]==code and r["error"]["path"]==path, result
    return {"exit":rc,"receipt":r}


def frozen(exe, bo, room):
    assert sha(exe)==ELF and sha(bo)==BO_GLB
    raw=bo.read_bytes()
    room.mkdir()
    original_dir=room/"original"
    original_dir.mkdir()
    transient=original_dir/"Bo.glb"
    shutil.copyfile(bo,transient)
    neutral=original_dir/"neutral.rzactor"
    good(call(exe,"place-external-actor","--asset",transient,"--translate","0,0,0","--out",neutral))
    moved=room/"moved"
    moved.mkdir()
    p=neutral.rename(moved / "neutral.rzactor")
    transient.unlink()
    original_dir.rmdir()
    assert p.read_bytes()==struct.pack("<8sI3f",GLB_MAGIC,len(raw),0.,0.,0.)+raw

    label=ROUTE
    target=moved/"saved-v3.rzactor"
    detail=("--clip","Run","--key","8","--joint-z","upperarm01.R=5",
            "--joint-z","lowerarm01.R=-7")
    r={"issued_elf_sha256":ELF,"source_glb_sha256":BO_GLB,
       "neutral_sha256":sha(p),"original_removed_before_tests":not original_dir.exists(),
       "requested_v3":{"clip":"Run","key":8,"time_word":"0x3e4ccccd","joint_z":{"upperarm01.R":5,"lowerarm01.R":-7}}}
    r["actual_two_edit_refusal"]=fail(call(exe,label,ACTOR,p,*detail,"--out",target),"actor_pose_scope","--clip")
    assert not target.exists()
    r["actual_two_edit_form_on_legacy_key_refusal"]=fail(
        call(exe,label,ACTOR,p,"--clip","Walk","--key","12",*detail[4:],"--out",target),"usage",label)
    assert not target.exists()
    r["actual_existing_edit_run_refusal"]=fail(
        call(exe,label,ACTOR,p,"--clip","Run","--key","8","--joint","lowerarm01.R",
             "--local-z-deg","-7","--out",target),"actor_pose_scope","--clip")
    assert not target.exists()
    shot=moved/"refused.png"
    r["actual_run_preview_refusal"]=fail(call(exe,VIEW,ACTOR,p,"--clip","Run","--key","8",*DIMS,"--out",shot),
                                          "actor_pose_scope","--clip")
    r["actual_walk24_preview_refusal"]=fail(call(exe,VIEW,ACTOR,p,"--clip","Walk","--key","24",*DIMS,"--out",shot),
                                             "actor_pose_scope","--key")
    assert not shot.exists()
    sentinel=moved/"known-copy.rzactor"
    sentinel.write_bytes(b"R130 immutable existing destination")
    r["existing_sentinel_refusal"]=fail(call(exe,label,ACTOR,p,*detail,"--out",sentinel),"actor_pose_scope","--clip")
    assert sentinel.read_bytes()==b"R130 immutable existing destination"

    v2=moved/"legacy-lowerarm.rzactor"
    edit=good(call(exe,label,ACTOR,p,"--clip","Walk","--key","12","--joint","lowerarm01.R",
                  "--local-z-deg","5","--out",v2))
    assert edit["pose_saved"] and edit["key"]==12
    assert v2.read_bytes()==struct.pack("<8sI3f3If",POSE_MAGIC,len(raw),0.,0.,0.,12,78,LEGACY_TIME,5.)+raw
    r["legacy_walk12_existing_edit"]={"project_sha256":sha(v2),"pose_receipt":edit}
    v2_png=moved/"legacy-lowerarm.png"
    view=good(call(exe,VIEW,ACTOR,v2,"--clip","Walk","--key","12",*DIMS,"--out",v2_png))
    r["legacy_walk12_existing_edit"].update({"preview_sha256":sha(v2_png),"view_receipt":view})
    glass=moved/"restored.glb"
    good(call(exe,"extract-external-actor",ACTOR,v2,"--out",glass))
    assert glass.read_bytes()==raw
    glass.unlink()
    r["legacy_extracted_glb_bytes"]=len(raw)
    r["ordinary_apng"]={}
    for clip in ("Walk","Run"):
        p1=moved/(clip+"-v1.png")
        p2=moved/(clip+"-v2.png")
        a=good(call(exe,"play-external-rig",ACTOR,p,"--clip",clip,"--fps","24",*DIMS,"--out",p1))
        b=good(call(exe,"play-external-rig",ACTOR,v2,"--clip",clip,"--fps","24",*DIMS,"--out",p2))
        assert p1.read_bytes()==p2.read_bytes()
        ks=("camera","light","times_seconds","intervals","frames","vertices","triangles")
        assert all(a[k]==b[k] for k in ks)
        r["ordinary_apng"][clip]={"png_sha256":sha(p1),**{k:a[k] for k in ks}}
    assert sha(bo)==BO_GLB
    manifest=room/"red-cli.json"
    manifest.write_text(json.dumps(r,indent=2)+"\n")
    print(f"{sha(manifest)} {manifest}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("issued",type=Path)
    p.add_argument("bo",type=Path)
    p.add_argument("new_evidence_dir",type=Path)
    a=p.parse_args()
    frozen(a.issued.resolve(strict=True),a.bo.resolve(strict=True),a.new_evidence_dir.resolve())
