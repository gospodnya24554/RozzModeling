#!/usr/bin/env python3
"""Real CPU single-edit acceptance controls and deterministic local evidence faults."""
import argparse
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import verify_subject_tint as tool

if not __debug__:
    raise RuntimeError("run without Python optimization")

TARGET="tint-subject"
RGB=[.8,.095,.15]
RGB_FLAGS="0.8,0.095,0.15"
ORIGINAL=[.02,.72,.06]
CAMERA={"eye":[0.0,0.0,0.0],"target":[0.0,0.0,-1.0],"fov_y_deg":75.0}
LIGHT={"direction":[1.5,0.0,1.0],"color":[1.0,1.0,1.0],"intensity":3.0}


def triangle(name, pts, rgb):
    return {"id":name,"position":[0.,0.,0.],
            "geometry":{"kind":"mesh","positions":pts,"normals":[[0.,0.,1.]]*3,"indices":[0,1,2]},
            "material":{"base_color":rgb,"roughness":.76,"metallic":0.0}}


def scene(shape="visible"):
    material=[.81,.84,.88]
    subject=triangle(TARGET,[[-1.60,-.55,-2.4],[-.65,-.50,-2.4],[-1.10,.60,-2.4]],ORIGINAL)
    if shape=="hidden":
        subject=triangle(TARGET,[[-.7,-.65,-4.],[.7,-.65,-4.],[0.,.75,-4.]],ORIGINAL)
        context=triangle("cover",[[-1.10,-1.,-2.],[1.10,-1.,-2.],[0.,1.15,-2.]],material)
    elif shape=="offscreen":
        subject=triangle(TARGET,[[2.52,-.48,-2.],[3.48,-.48,-2.],[3.,.48,-2.]],ORIGINAL)
        context=triangle("receiver",[[-3.2,-3.2,-4.],[3.2,-3.2,-4.],[0.,3.2,-4.]],material)
    elif shape=="overlap":
        context=triangle("behind",[[ -1.88,-1.1,-4.],[-.55,-1.1,-4.],[-.55,1.1,-4.]],material)
    else:
        context=triangle("other",[[.50,-.65,-2.4],[1.55,-.65,-2.4],[1.05,.60,-2.4]],material)
    return {"version":1,"camera":deepcopy(CAMERA),"light":deepcopy(LIGHT),"objects":[subject,context]}


def write(path, doc):
    raw=json.dumps(doc,ensure_ascii=False,indent=2).replace("\n","\r\n")+"\r\n"
    path.write_bytes(raw.encode())
    return path


def invoke(engine, before, after, *, name=TARGET, rgb=RGB_FLAGS, extra=()):
    return subprocess.run([sys.executable,"-E","-B",Path(tool.__file__).resolve(),
                           "--engine",engine,"--before",before,"--candidate",after,
                           "--object",name,"--rgb",rgb,*extra],capture_output=True,timeout=45,check=False)


def checked(result):
    assert result.returncode==0 and not result.stderr,(result.args,result.stdout,result.stderr)
    doc=json.loads(result.stdout)
    assert doc["ok"] and doc["status"]=="verified_edit" and doc["publication"] is None
    assert doc["non_target_bytes_identical"] and doc["same_authored_camera_light"]
    assert doc["generated_geometry_unchanged"] and doc["authored_edit_verified"]
    assert doc["field"]=="material.base_color" and doc["object"]==TARGET
    assert doc["unmeasured"]["occlusion"] is None and doc["unmeasured"]["aesthetic_quality"] is None
    return doc


def refused(result, status, code):
    assert result.returncode=={"wrong_edit":2,"inconclusive":3}[status] and not result.stdout,(result.args,result.stdout,result.stderr)
    doc=json.loads(result.stderr)
    assert not doc["ok"] and doc["status"]==status and doc["code"]==code and doc["publication"] is None,doc
    return doc


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair(room,label,shape="visible",modify=None):
    before=scene(shape)
    after=deepcopy(before)
    after["objects"][0]["material"]["base_color"]=RGB.copy()
    if modify is not None:
        modify(before,after)
    return (write(room/(label+" до.scene.json"),before),write(room/(label+" после.scene.json"),after))


def exact_words():
    expected={
        "0":0x00000000,"-0.0":0x00000000,"1e-5000":0x00000000,"1e-45":0x00000001,
        "0.4999999999999999999":0x3f000000,
        "0.500000029802322387695312500000":0x3f000000,  # midpoint above .5, even lower word
        "0.500000029802322387695312500001":0x3f000001,
        "0.500000089406967163085937500000":0x3f000002,  # midpoint above odd neighbor
        "1":0x3f800000,
    }
    for raw, want in expected.items():
        assert tool.float32_expected(Decimal(raw))==want,(raw,hex(want))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    args=parser.parse_args()
    exe=args.engine.resolve(strict=True)
    room=args.work.resolve()
    room.mkdir()
    exact_words()
    before,after=pair(room,"visible")
    old_bytes,new_bytes=before.read_bytes(),after.read_bytes()
    present=set(room.iterdir())
    answer=checked(invoke(exe,before,after))
    assert set(room.iterdir())==present and (before.read_bytes(),after.read_bytes())==(old_bytes,new_bytes)
    e=answer["evidence"]
    assert (e["actual_full_rgb_changed_pixels"],e["jointly_certified_target_rgb_changed_pixels"],
            e["unattributed_full_rgb_changed_pixels"])==(567,567,0),e
    assert len(e["changed_witnesses"])==8 and all(w["before_rgb8"]!=w["after_rgb8"] for w in e["changed_witnesses"])
    assert answer["before_f32_word_hex"]==["3ca3d70a","3f3851ec","3d75c28f"],answer
    assert answer["candidate_f32_word_hex"]==["3f4ccccd","3dc28f5c","3e19999a"],answer
    # Equivalent authored decimal spelling is allowed, but not a distinct
    # authored input merely mapping onto the same f32 value.
    assert checked(invoke(exe,before,after,rgb="8e-1,0.09500,0.150"))["evidence"]==e
    exact_midpoint="0.5000000298023223876953125"
    midway=room/"exact binary32 midpoint.scene.json"
    assert new_bytes.count(b"0.8,")==1
    midway.write_bytes(new_bytes.replace(b"0.8,",exact_midpoint.encode()+b",",1))
    middle=checked(invoke(exe,before,midway,rgb=exact_midpoint+",0.095,0.15"))
    assert middle["candidate_f32_word_hex"][0]=="3f000000"
    cases={"mismatching_exact_decimal_even_when_same_f32":
              refused(invoke(exe,before,after,rgb="0.8000000001,0.095,0.15"),"wrong_edit","requested_rgb_mismatch")["code"]}
    for label, fn in (
        ("wrong_field",lambda a,b:b["objects"][0]["material"].update(metallic=.84)),
        ("wrong_object",lambda a,b:b["objects"][1]["material"].update(base_color=[.3,.6,.2])),
        ("changed_geometry",lambda a,b:b["objects"][0].update(position=[.14,0.,0.])),
        ("changed_camera",lambda a,b:b["camera"].update(fov_y_deg=74.)),
    ):
        a,b=pair(room,label,modify=fn)
        cases[label]=refused(invoke(exe,a,b),"wrong_edit","non_target_bytes_changed")["code"]
    format_rng=room/"same parsed data other text.scene.json"
    format_rng.write_bytes(new_bytes.replace(b'  "light":',b'   "light":',1))
    cases["other_byte_format"]=refused(invoke(exe,before,format_rng),"wrong_edit","non_target_bytes_changed")["code"]

    tiny_a,tiny_b=pair(room,"same native f32",modify=lambda a,b:b["objects"][0]["material"].update(
        base_color=[.0200000001,.72,.06]))
    cases["native_noop"]=refused(invoke(exe,tiny_a,tiny_b,rgb="0.0200000001,0.72,0.06"),
                                "wrong_edit","native_color_noop")["code"]
    small_a,small_b=pair(room,"native different display quantized",modify=lambda a,b:b["objects"][0]["material"].update(
        base_color=[.020000002,.72,.06]))
    small=refused(invoke(exe,small_a,small_b,rgb="0.020000002,0.72,0.06"),"inconclusive","insufficient_target_rgb_change")
    assert small["authored_edit_verified"] and small["before_f32_word_hex"]!=small["candidate_f32_word_hex"]
    assert small["evidence"]["jointly_certified_target_rgb_changed_pixels"]==0

    for shape,label in (("hidden","hidden"),("offscreen","offscreen_shadows_do_not_count")):
        a,b=pair(room,label,shape=shape)
        note=refused(invoke(exe,a,b),"inconclusive","target_not_certified_both")
        assert note["authored_edit_verified"] and note["evidence"]["jointly_certified_target_rgb_changed_pixels"]==0
        impact=note["evidence"]["controls"]["before"]["full_without_impact_pixels"]
        assert impact==(180 if shape=="offscreen" else 0),note
        cases[label]=note["code"]

    a,b=pair(room,"changed RGB overlaps uncertain context",shape="overlap")
    overlap=refused(invoke(exe,a,b),"inconclusive","unattributed_rgb_changes")
    assert overlap["evidence"]["jointly_certified_target_rgb_changed_pixels"]>=16
    assert overlap["evidence"]["unattributed_full_rgb_changed_pixels"]>0
    cases["ambiguous_extra_rgb"]=overlap["code"]

    bad=room/"duplicate camera.scene.json"
    bad.write_bytes(new_bytes.replace(b'  "camera": {',b'  "camera": {},\r\n  "camera": {',1))
    cases["duplicate_camera"]=refused(invoke(exe,before,bad),"wrong_edit","invalid_scene")["code"]
    never=room/"not an output.scene.json"
    unavailable=invoke(exe,before,after,extra=("--out",never))
    assert unavailable.returncode==2 and not unavailable.stdout and not never.exists()

    real_joint=tool.joint_difference
    for changed,original in ((before,old_bytes),(after,new_bytes)):
        def late(*args):
            changed.write_bytes(original+b" ")
            return real_joint(*args)
        with patch.object(tool,"joint_difference",side_effect=late):
            try:
                tool.diagnose(exe,before,after,TARGET,RGB_FLAGS)
                raise AssertionError("late changed input yielded an acceptance")
            except tool.FeedbackError as exc:
                assert exc.code=="source_changed",exc
        assert changed.read_bytes()==original+b" " and not never.exists()
        changed.write_bytes(original)
    assert (before.read_bytes(),after.read_bytes())==(old_bytes,new_bytes)
    print(json.dumps({"scope":"actual_offline_CPU_single_exact_tint_acceptance","engine_sha256":digest(exe),
                      "before_sha256":digest(before),"candidate_sha256":digest(after),"jointly_certified_edited_pixels":567,
                      "same_full_P_N_I_sha256":answer["identical_full_and_control_geometry_ply_sha256"]["full"],
                      "native_f32_ties_to_even_checked_with_actual_engine":True,"early_refusals_and_uncertain":cases,
                      "native_changed_but_RGB_quantized_no_acceptance":True,"both_late_input_changes_refused":True,
                      "no_output_path_or_scene_mutation":True},sort_keys=True))


if __name__=="__main__":
    main()
