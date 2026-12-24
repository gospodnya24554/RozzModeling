#!/usr/bin/env python3
"""Real engine camera/CPU repro and deterministic local publication fault checks."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import camera_feedback as tool

if not __debug__:
    raise RuntimeError("run without Python optimization")


def fixture():
    return {
        "version":1,"camera":{"eye":[0.0,0.0,4.0],"target":[0.0,0.0,0.0],"fov_y_deg":40.0},
        "light":{"direction":[0.28,0.66,0.64],"color":[1.0,0.94,0.83],"intensity":3.0},
        "objects":[{"id":"intended-green-box","position":[1.9,0.0,0.0],
                    "material":{"base_color":[0.035,0.74,0.1],"roughness":0.74,"metallic":0.0},
                    "geometry":{"kind":"box","size":[1.4,1.3,1.0]}}],
    }


def fp(data):
    return hashlib.sha256(data).hexdigest()


def write(path, doc):
    data = json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False).replace("\n","\r\n")
    path.write_bytes((data+"\r\n").encode())
    return path


def invoke(engine, scene, obj, out=None):
    cmd = [sys.executable,"-E","-B",Path(tool.__file__).resolve(),
           "--engine",engine,"--scene",scene,"--object",obj]
    if out is not None:
        cmd.extend(("--out",out))
    return subprocess.run(cmd,capture_output=True,timeout=45,check=False)


def checked(result, status):
    assert result.returncode==0 and not result.stderr,(result.args,result.stdout,result.stderr)
    record=json.loads(result.stdout)
    assert record["ok"] and record["status"]==status,record
    return record


def refused(result, code, rc=3):
    assert result.returncode==rc and not result.stdout,(result.args,result.stdout,result.stderr)
    record=json.loads(result.stderr)
    assert not record["ok"] and record["code"]==code and record["publication"] is None,record
    return record["code"]


def direct_render(exe, source, out):
    r=subprocess.run([exe,"render","--scene",source,"--backend","cpu","--width","160","--height","120","--out",out],
                     check=True,capture_output=True,timeout=15)
    assert not r.stderr and json.loads(r.stdout)["backend"]=="software"
    return tool.decoded_reference_rgb(out.read_bytes(),160,120)[0]["pixel_sha256"]


def confirm_native_bytes(before, after):
    # This fixture has a unique camera prefix followed by an untouched
    # marker. Check raw bytes independently of the product span helper.
    left=before.index(b'"camera": ')
    right=before.index(b'  "light": ')
    a=after.index(b'"camera": ')
    b=after.index(b'  "light": ')
    assert before[:left]==after[:a] and before[right:]==after[b:]
    assert b'"fov_y_deg": 40.0' in before[left:right] and b'"fov_y_deg": 40.0' in after[a:b]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True,help="new private test directory")
    args=parser.parse_args()
    engine=args.engine.resolve(strict=True)
    work=args.work.resolve()
    work.mkdir()
    original=fixture()
    name=original["objects"][0]["id"]
    source=write(work/"клип с пробелами.scene.json",original)
    raw=source.read_bytes()
    no_path=work/"Должен остаться пустым.scene.json"
    initial=checked(invoke(engine,source,name),"candidate_validated")
    assert set(work.iterdir())=={source} and initial["publication"] is None and source.read_bytes()==raw
    before=initial["before"]
    after=initial["candidate"]
    assert before["confirmed_crop_edges"]==["right"] and before["subject_border_pixels"]["right"]>=50,before
    assert (before["detected_subject_pixels"],after["detected_subject_pixels"])==(2138,10388),(before,after)
    assert min(after["inset_pixels"].values())>=8 and not any(after["subject_border_pixels"].values()),after

    final=work/"Проверенный кадр.scene.json"
    published=checked(invoke(engine,source,name,final),"candidate_validated")
    after_raw=final.read_bytes()
    saved=dict(published)
    saved["publication"]=None
    assert saved==initial and fp(after_raw)==after["scene_sha256"] and source.read_bytes()==raw
    confirm_native_bytes(raw,after_raw)
    out_png=work/"reopened candidate.png"
    assert direct_render(engine,final,out_png)==after["subject_rgb_sha256"]
    already=checked(invoke(engine,final,name,no_path),"already_framed")
    assert already["candidate"] is None and already["publication"] is None and not no_path.exists()

    geometry=deepcopy(original)
    geometry["camera"]["eye"]=[.17,.23,4.]
    geometry["objects"][0]["geometry"]={"kind":"mesh","positions":[[-.85,-.7,0.],[.82,-.66,0.],[-.68,.78,0.]],
                                         "indices":[0,1,2],"normals":[[0.,0.,1.]]*3}
    triangle=write(work/"single triangle.scene.json",geometry)
    tri=checked(invoke(engine,triangle,name),"candidate_validated")
    assert tri["before"]["confirmed_crop_edges"]==["right"] and tri["candidate"]["detected_subject_pixels"]>1000
    assert tool.math.dist(tool.camera(geometry["camera"])[2],tool.camera(tri["candidate"]["camera"])[2]) <= 2e-6

    variants={}
    def variant(name, modify, code):
        data=deepcopy(original)
        modify(data)
        path=write(work/(name+".scene.json"),data)
        old=path.read_bytes()
        expected=refused(invoke(engine,path,original["objects"][0]["id"],no_path),code)
        assert not no_path.exists() and path.read_bytes()==old
        variants[name]=expected

    variant("empty_nonuniform_sky",lambda s:s.update(objects=[]),"subject_scope")
    variant("wholly_offscreen",lambda s:s["objects"][0].update(position=[8.,0.,0.]),"subject_not_observed")
    variant("ambiguous_little_border",lambda s:s["objects"][0].update(position=[1.,0.,0.]),"borderline_framing")
    variant("near_plane",lambda s:s["camera"].update(eye=[0.,0.,.52]),"near_plane_uncertain")
    variant("two_potential_occluders",lambda s:s["objects"].append({**deepcopy(s["objects"][0]),"id":"other"}),"subject_scope")
    variant("other_procedural_geometry",lambda s:s["objects"][0].update(geometry={"kind":"sphere","radius":1., "segments":32}),
            "unsupported_geometry")
    variant("too_large_world",lambda s:s["objects"][0].update(position=[129.,0.,0.]),"coordinate_scope")
    duplicate=work/"ambiguous duplicate camera.scene.json"
    duplicate.write_bytes(raw.replace(b'  "camera": {',b'  "camera": {},\r\n  "camera": {',1))
    variants["duplicate_camera"]=refused(invoke(engine,duplicate,name,no_path),"invalid_scene")
    enormous=work/"oversized source.scene.json"
    enormous.write_bytes(b" "* (tool.SCENE_LIMIT+1))
    variants["scene_byte_cap"]=refused(invoke(engine,enormous,name,no_path),"scene_input")

    occupied=work/"occupied.scene.json"
    occupied.write_bytes(b"unrelated user file")
    variants["existing_out"]=refused(invoke(engine,source,name,occupied),"output_conflict",rc=2)
    assert occupied.read_bytes()==b"unrelated user file"
    link=work/"link.scene.json"
    link.symlink_to(occupied)
    variants["linked_out"]=refused(invoke(engine,source,name,link),"output_conflict",rc=2)
    assert link.is_symlink() and occupied.read_bytes()==b"unrelated user file"
    variants["chosen_source_out"]=refused(invoke(engine,source,name,source),"output_conflict",rc=2)

    link_parent=work/"symlink directory"
    link_parent.symlink_to(work,target_is_directory=True)
    variants["linked_out_parent"]=refused(invoke(engine,source,name,link_parent/"new.scene.json"),"output_path",rc=2)
    assert not (work/"new.scene.json").exists()

    # Real complete processing, with deterministic callbacks at late stages.
    real_publish=tool.publish
    def race_dest(payload,target,verify):
        def late():
            verify()
            target[0].write_bytes(b"competing user bytes")
        return real_publish(payload,target,late)
    competed=work/"late name.scene.json"
    with patch.object(tool,"publish",side_effect=race_dest):
        try:
            tool.diagnose(engine,source,name,competed)
            raise AssertionError("late competing output replaced")
        except tool.FeedbackError as exc:
            assert exc.code=="output_conflict",exc
    assert competed.read_bytes()==b"competing user bytes"

    mutating=write(work/"source mutation.scene.json",original)
    def race_source(payload,target,verify):
        def late():
            mutating.write_bytes(raw+b" ")
            verify()
        return real_publish(payload,target,late)
    with patch.object(tool,"publish",side_effect=race_source):
        try:
            tool.diagnose(engine,mutating,name,no_path)
            raise AssertionError("stale source published")
        except tool.FeedbackError as exc:
            assert exc.code=="source_changed",exc
    assert mutating.read_bytes()==raw+b" " and not no_path.exists()
    assert not list(work.glob(".rozz-camera-feedback-*")) and source.read_bytes()==raw

    # A perfectly legal, direction-preserving suggestion must still be
    # rejected if the real raster shows only a tiny subject.
    tiny={"eye":[1.9,0.,120.],"target":[1.9,0.,0.]}
    with patch.object(tool,"propose",return_value=tiny):
        try:
            tool.diagnose(engine,source,name,no_path)
            raise AssertionError("unusable tiny-frame candidate published")
        except tool.FeedbackError as exc:
            assert exc.code=="candidate_visibility",exc
    assert not no_path.exists()
    summary={"scope":"actual_offline_cpu_single_subject", "source_sha256":fp(raw),
             "engine_sha256":initial["engine_sha256"],"candidate_sha256":after["scene_sha256"],
             "same_generated_ply_sha256":after["original_and_candidate_ply_sha256"],
             "old_crop_pixels":before["detected_subject_pixels"],"validated_pixels":after["detected_subject_pixels"],
             "candidate_interior_bbox":after["subject_bbox_xyxy_exclusive"],"reopened_exact_cpu_RGB":True,
             "single_triangle_cropped_and_corrected":True,"nonaxis_view_direction_preserved":True,
             "rejects":variants,"late_destination_preserved":True,"late_source_change_refused":True,
             "actual_small_candidate_refused":True,"original_non_camera_bytes_preserved":True}
    (work/"camera-feedback-test.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(json.dumps(summary,sort_keys=True))


if __name__=="__main__":
    main()
