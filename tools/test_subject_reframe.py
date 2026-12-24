#!/usr/bin/env python3
"""Actual frozen/candidate multi-object camera repro and bounded refusal tests."""
from copy import deepcopy
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from camera_feedback import camera
import subject_feedback
import subject_reframe as tool

if not __debug__:
    raise RuntimeError("run without Python optimization")

TARGET="side-subject"
KEEPER="keeper"
CAMERA={"eye":[0.0,0.0,0.0],"target":[0.0,0.0,-1.0],"fov_y_deg":75.0}
BAD={"eye":[3.15,0.,.05],"target":[3.15,0.,-.95]}
LIGHT={"direction":[1.5,.4,1.0],"color":[1.0,.95,.9],"intensity":3.0}


def triangle(name, positions, color):
    return {"id":name,"position":[0.,0.,0.],
            "geometry":{"kind":"mesh","positions":positions,"normals":[[0.,0.,1.]]*3,"indices":[0,1,2]},
            "material":{"base_color":color,"roughness":.76,"metallic":0.0}}


def fixture():
    return {"version":1,"camera":deepcopy(CAMERA),"light":deepcopy(LIGHT),"objects":[
        triangle(TARGET,[[2.62,-.68,-2.],[3.80,-.62,-2.],[3.13,.66,-2.]],[.04,.75,.1]),
        triangle(KEEPER,[[-1.52,-.63,-2.8],[-.46,-.57,-2.8],[-1.0,.65,-2.8]],[.16,.22,.85]),
    ]}


def write(path, obj):
    text=json.dumps(obj,ensure_ascii=False,indent=2).replace('"fov_y_deg": 75.0','"fov_y_deg": 7.500e1')
    path.write_bytes((text.replace("\n","\r\n")+"\r\n").encode())
    return path


def invoke(engine, scene, out=None, *, target=TARGET, keeper=KEEPER):
    args=[sys.executable,"-E","-B",Path(tool.__file__).resolve(),
          "--engine",engine,"--scene",scene,"--object",target,"--control",keeper]
    if out is not None:
        args.extend(("--out",out))
    return subprocess.run(args,capture_output=True,timeout=60,check=False)


def checked(result):
    assert result.returncode==0 and not result.stderr,(result.args,result.stdout,result.stderr)
    doc=json.loads(result.stdout)
    assert doc["ok"] and doc["schema"]=="rozz-subject-reframe-v1"
    assert doc["status"]=="verified_camera_candidate" and doc["object"]==TARGET and doc["control"]==KEEPER
    assert doc["child_calls"]<=33 and len(doc["attempts"])<=2
    assert doc["original"]["target"]["status"]=="outside_frame"
    assert doc["original"]["keeper"]["certified_visible_lower_bound_pixels"]==516
    assert doc["required_certified_pixels"]=={"target":96,"keeper":258},doc
    assert doc["candidate"]["only_eye_and_target_value_bytes_changed"] and doc["candidate"]["camera"]["fov_y_deg"]==75.
    assert doc["unmeasured"]["quality_score"] is None and doc["unmeasured"]["occlusion"] is None
    return doc


def refused(result, code, rc=3):
    assert result.returncode==rc and not result.stdout,(result.args,result.stdout,result.stderr)
    doc=json.loads(result.stderr)
    assert not doc["ok"] and doc["code"]==code and doc["publication"] is None,doc
    return doc


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_other_bytes(before, after):
    # Independent byte check on the canonical test fixture, not the
    # product's JSON span parser. FOV intentionally uses exponent notation.
    for marker in (b'"eye": [',b'"target": ['):
        a,b=before.index(marker)+len(marker),after.index(marker)+len(marker)
        before=before[:a]+b"#"+before[before.index(b"]",a):]
        after=after[:b]+b"#"+after[after.index(b"]",b):]
    assert before==after and b'"fov_y_deg": 7.500e1' in after


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True,help="new private test directory")
    args=parser.parse_args()
    engine=args.engine.resolve(strict=True)
    room=args.work.resolve()
    room.mkdir()
    original=fixture()
    source=write(room/"Исходник с пробелами.scene.json",original)
    raw=source.read_bytes()
    base_sha=sha(source)
    never=room/"must not appear.scene.json"
    initial=checked(invoke(engine,source))
    assert initial["publication"] is None and set(room.iterdir())=={source}
    assert initial["source_sha256"]==base_sha and initial["engine_sha256"]==sha(engine)
    kept,target=(initial["candidate"]["visibility"][k]["certified_visible_lower_bound_pixels"] for k in ("keeper","target"))
    assert (target,kept)==(508,272),(target,kept)
    assert initial["identical_full_and_control_geometry_ply_sha256"]["full"]=="9d6bcc4663e2a22406ce2a974317767e6af8e9e771d5f3bfbaca7b01ab6edfb3"
    for margin in initial["candidate"]["projected_inset_px"].values():
        assert min(margin.values())>=8

    final=room/"Проверенный ракурс.scene.json"
    published=checked(invoke(engine,source,final))
    assert published["publication"]==str(final)
    assert {**published,"publication":None}==initial
    assert sha(final)==initial["candidate"]["scene_sha256"] and source.read_bytes()==raw
    exact_other_bytes(raw,final.read_bytes())
    for name,key in ((TARGET,"target"),(KEEPER,"keeper")):
        old=subject_feedback.diagnose(engine,final,name)
        evidence=initial["candidate"]["visibility"][key]
        assert old["status"]=="visible_lower_bound"
        assert old["evidence"]["certified_visible_lower_bound_pixels"]==evidence["certified_visible_lower_bound_pixels"]
        assert {k:v["pixel_sha256"] for k,v in old["frames"].items()}==evidence["rgb_sha256"]
    refused(invoke(engine,final,never),"target_not_proven_off_frame")
    assert not never.exists()

    tilted=deepcopy(original)
    tilted["camera"]["target"]=[.025,.06,-1.]
    tilted_path=write(room/"nonaxis original.scene.json",tilted)
    tilted_answer=tool.diagnose(engine,tilted_path,TARGET,KEEPER)
    assert tilted_answer["original"]["target"]["status"]=="outside_frame"
    tilted_frame=camera(tilted_answer["candidate"]["camera"])
    original_frame=camera(tilted["camera"])
    assert math.dist(tilted_frame[2],original_frame[2])<=2e-6
    assert tilted_answer["candidate"]["visibility"]["keeper"]["certified_visible_lower_bound_pixels"] >= tilted_answer["required_certified_pixels"]["keeper"]

    bad=write(room/"tempting target-only scene.scene.json",{**original,"camera":{**CAMERA,**BAD}})
    assert subject_feedback.diagnose(engine,bad,TARGET)["evidence"]["certified_visible_lower_bound_pixels"]==1129
    assert subject_feedback.diagnose(engine,bad,KEEPER)["status"]=="outside_frame"
    suggest=tool.suggest
    with patch.object(tool,"suggest",side_effect=lambda recipe,*a: BAD if recipe==tool.RECIPES[0] else suggest(tool.RECIPES[0],*a)):
        second=tool.diagnose(engine,source,TARGET,KEEPER)
    assert [a["status"] for a in second["attempts"]]==["rejected","verified"]
    assert second["attempts"][0]["code"]=="candidate_inset" and "keeper" in second["attempts"][0]["reason"]
    assert second["candidate"]["scene_sha256"]==initial["candidate"]["scene_sha256"]

    too_far=deepcopy(original)
    too_far["objects"][0]["position"][0]=30.
    far=refused(invoke(engine,write(room/"tiny pair.scene.json",too_far),never),"no_verified_candidate")
    assert len(far["attempts"])==2 and all(r["code"]=="candidate_visibility" for r in far["attempts"]),far
    assert all(r["keeper_certified_pixels"]<258 for r in far["attempts"]) and not never.exists()
    lost=deepcopy(original)
    lost["objects"][1]["position"][0]=-14.
    refused(invoke(engine,write(room/"keeper already absent.scene.json",lost),never),"keeper_not_certified")
    refused(invoke(engine,source,never,keeper="missing"),"keeper_id")
    refused(invoke(engine,source,never,keeper=TARGET),"keeper_id")

    occupied=room/"current output.scene.json"
    occupied.write_bytes(b"unrelated user scene")
    refused(invoke(engine,source,occupied),"output_conflict",rc=2)
    symlink=room/"linked output.scene.json"
    symlink.symlink_to(occupied)
    refused(invoke(engine,source,symlink),"output_conflict",rc=2)
    alias=room/"source hardlink.scene.json"
    alias.hardlink_to(source)
    refused(invoke(engine,source,alias),"output_conflict",rc=2)
    assert occupied.read_bytes()==b"unrelated user scene" and symlink.is_symlink() and alias.read_bytes()==raw

    real_publish=tool.publish
    occupied_late=room/"late competing next.scene.json"
    def competing(payload,target,verify):
        def late():
            verify()
            target[0].write_bytes(b"concurrent user bytes")
        return real_publish(payload,target,late)
    with patch.object(tool,"publish",side_effect=competing):
        try:
            tool.diagnose(engine,source,TARGET,KEEPER,occupied_late)
            raise AssertionError("late competing destination replaced")
        except tool.FeedbackError as exc:
            assert exc.code=="output_conflict",exc
    assert occupied_late.read_bytes()==b"concurrent user bytes"

    copied=room/"race input.scene.json"
    copied.write_bytes(raw)
    def raced(payload,target,verify):
        def late():
            copied.write_bytes(raw+b" ")
            verify()
        return real_publish(payload,target,late)
    with patch.object(tool,"publish",side_effect=raced):
        try:
            tool.diagnose(engine,copied,TARGET,KEEPER,never)
            raise AssertionError("stale input produced a file")
        except tool.FeedbackError as exc:
            assert exc.code=="source_changed",exc
    with patch.object(tool,"MAX_CHILDREN",0):
        try:
            tool.diagnose(engine,source,TARGET,KEEPER,never)
            raise AssertionError("child budget exhaustion produced a file")
        except tool.FeedbackError as exc:
            assert exc.code=="probe_budget",exc
    assert source.read_bytes()==raw and copied.read_bytes()==raw+b" " and not never.exists()
    assert not list(room.glob(".rozz-camera-feedback-*")) and not list(room.glob(".rozz-subject-*"))
    print(json.dumps({"scope":"actual_offline_cpu_camera_reframe","engine_sha256":sha(engine),
                      "source_sha256":base_sha,"published_sha256":sha(final),
                      "before_target":0,"before_keeper":516,"after_target":target,"after_keeper":kept,
                      "keeper_minimum":258,"full_geometry_sha256":initial["identical_full_and_control_geometry_ply_sha256"]["full"],
                      "non_camera_and_literal_fov_bytes_exact":True,"nonaxis_f32_orientation_verified":True,
                      "saved_reopen_matches_both_R118_CPU_controls":True,
                      "unsafe_keeper_loss_refused_then_one_bounded_retry":True,
                      "two_real_tiny_candidates_refused":[r["keeper_certified_pixels"] for r in far["attempts"]],
                      "missing_or_same_keeper_refused":True,"late_source_and_destination_guards":True,
                      "occupied_symlink_and_hardlink_preserved":True,"budget_guard_refused":True,
                      "no_window_or_gpu_claim":True},sort_keys=True))


if __name__=="__main__":
    main()
