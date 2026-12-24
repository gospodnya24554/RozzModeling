#!/usr/bin/env python3
"""Actual frozen or candidate CPU fixtures plus explicit conservative fault controls."""
import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import subject_feedback as tool

if not __debug__:
    raise RuntimeError("run without Python optimization")

TARGET = "выбранная-грань"
CAMERA = {"eye":[0.0,0.0,0.0],"target":[0.0,0.0,-1.0],"fov_y_deg":75.0}
LIGHT = {"direction":[1.5,0.0,1.0],"color":[1.0,1.0,1.0],"intensity":3.0}


def triangle(name, positions, color):
    return {"id":name,"position":[0.,0.,0.],
            "geometry":{"kind":"mesh","positions":positions,"normals":[[0.,0.,1.]]*3,"indices":[0,1,2]},
            "material":{"base_color":color,"roughness":0.76,"metallic":0.0}}


def cases():
    green, metal = [0.02,0.72,0.06], [0.81,0.84,0.88]
    visible = [
        triangle(TARGET,[[-1.60,-.55,-2.4],[-.65,-.50,-2.4],[-1.10,.60,-2.4]],green),
        triangle("unrelated-right",[[.50,-.65,-2.4],[1.55,-.65,-2.4],[1.05,.60,-2.4]],metal),
    ]
    hidden = [
        triangle(TARGET,[[-.7,-.65,-4.],[.7,-.65,-4.],[0.,.75,-4.]],green),
        triangle("near-cover",[[-1.10,-1.,-2.],[1.10,-1.,-2.],[0.,1.15,-2.]],metal),
    ]
    shadow = [
        triangle(TARGET,[[2.52,-.48,-2.],[3.48,-.48,-2.],[3.,.48,-2.]],[.85,.04,.03]),
        triangle("shadow-receiver",[[-3.2,-3.2,-4.],[3.2,-3.2,-4.],[0.,3.2,-4.]],metal),
    ]
    return {"visible":visible,"hidden":hidden,"offscreen_shadow":shadow}


def write(path, objects, *, camera=CAMERA, light=LIGHT):
    raw = json.dumps({"version":1,"camera":camera,"light":light,"objects":objects},
                     ensure_ascii=False,indent=2).replace("\n","\r\n").encode() + b"\r\n"
    path.write_bytes(raw)
    return path


def invoke(engine, scene, name=TARGET, *extra):
    return subprocess.run([sys.executable,"-E","-B",Path(tool.__file__).resolve(),
                           "--engine",engine,"--scene",scene,"--object",name,*extra],
                          capture_output=True,timeout=45,check=False)


def checked(result, status):
    assert result.returncode==0 and not result.stderr,(result.args,result.stdout,result.stderr)
    data = json.loads(result.stdout)
    assert data["ok"] and data["status"]==status,data
    assert data["camera"]==CAMERA and data["light"]==LIGHT and data["object"]==TARGET
    assert data["dimensions"]==[160,120] and data["publication"] is None
    assert data["unmeasured"]["occlusion"] is None and data["unmeasured"]["depth"] is None
    assert data["partition"]["exact_P_N_rows_and_rebased_triangles"]
    assert data["schema"]=="rozz-subject-feedback-v1"
    return data


def refused(result, code):
    assert result.returncode==3 and not result.stdout,(result.args,result.stdout,result.stderr)
    doc=json.loads(result.stderr)
    assert doc["status"]=="inconclusive" and not doc["ok"] and doc["code"]==code,doc
    assert doc["publication"] is None
    return doc["code"]


def capture_guard_checks(engine, path):
    raw=path.read_bytes()
    actual_export=tool.export

    def mispartition(exe, work, scene, counts):
        real=actual_export(exe,work,scene,counts)
        if scene.name=="without_target.scene.json":
            return replace(real,p_n_rows=bytes([real.p_n_rows[0]^1])+real.p_n_rows[1:])
        return real

    with patch.object(tool,"export",side_effect=mispartition):
        try:
            tool.diagnose(engine,path,TARGET)
            raise AssertionError("altered exact geometry passed the partition guard")
        except tool.FeedbackError as exc:
            assert exc.code=="partition_unproven",exc

    actual_analyze=tool.analyze

    def no_positive_with_context_overlap(frames, bounds, blocked):
        # Fault injection retains actual RGBs, but makes every location
        # uncertifiable. No frame/timing is manufactured as evidence.
        baseline=actual_analyze(frames,bounds,blocked)
        assert baseline[0]=="visible_lower_bound"
        return actual_analyze(frames,bounds,bytes([1])*(tool.WIDTH*tool.HEIGHT))

    with patch.object(tool,"analyze",side_effect=no_positive_with_context_overlap):
        guard=tool.diagnose(engine,path,TARGET)
    assert guard["status"]=="unresolved"
    assert guard["evidence"]["matching_control_candidates_before_geometry_guard"]==567
    assert guard["evidence"]["certified_visible_lower_bound_pixels"]==0

    def source_changed(*args):
        path.write_bytes(raw+b" ")
        return actual_analyze(*args)

    with patch.object(tool,"analyze",side_effect=source_changed):
        try:
            tool.diagnose(engine,path,TARGET)
            raise AssertionError("stale source produced a success receipt")
        except tool.FeedbackError as exc:
            assert exc.code=="source_changed",exc
    assert path.read_bytes()==raw+b" "
    path.write_bytes(raw)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    args=parser.parse_args()
    engine=args.engine.resolve(strict=True)
    room=args.work.resolve()
    room.mkdir()
    specimens=cases()
    paths={k:write(room/(k+" вход.scene.json"),v) for k,v in specimens.items()}
    digests={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()}
    inventory=set(room.iterdir())
    expectation={"visible":("visible_lower_bound",567,567,567),
                 "hidden":("unresolved",392,0,0),
                 "offscreen_shadow":("outside_frame",0,180,0)}
    summary={}
    for k,path in paths.items():
        status, isolated, impact, visible=expectation[k]
        reply=checked(invoke(engine,path),status)
        e=reply["evidence"]
        assert (e["isolated_target_rgb_changed_pixels"],e["full_without_rgb_changed_pixels"],
                e["certified_visible_lower_bound_pixels"])==(isolated,impact,visible),e
        assert reply["source_sha256"]==digests[k] and set(room.iterdir())==inventory
        assert all(hashlib.sha256(p.read_bytes()).hexdigest()==digests[label] for label,p in paths.items())
        if k=="offscreen_shadow":
            assert e["common_off_frame_sides"]==["right"] and e["full_without_delta_outside_isolated_pixels"]==180
            assert not e["witness_pixel_xy"]
            assert reply["frames"]["isolated_target"]["pixel_sha256"]==reply["frames"]["empty"]["pixel_sha256"]
        if k=="hidden":
            assert reply["reason"]=="isolated_but_no_exclusive_witness"
            assert reply["frames"]["full"]["pixel_sha256"]==reply["frames"]["without_target"]["pixel_sha256"]
        if k=="visible":
            assert e["witness_pixel_xy"] and e["full_without_delta_inside_isolated_pixels"]==567
        summary[k]={"status":status,"isolated_rgb_pixels":isolated,"impact_rgb_pixels":impact,
                    "certified_visible_lower_bound":visible,"partition":reply["partition"]}

    # The target in the middle verifies both prefix/suffix reindexing. A
    # context triangle to its left must not hide another disjoint island.
    left=triangle("left-context",[[-2.35,-.65,-2.4],[-1.95,-.65,-2.4],[-2.15,.40,-2.4]],[.5,.4,.7])
    visible=specimens["visible"]
    middle=write(room/"middle.scene.json",[left,*visible])
    reordered=checked(invoke(engine,middle),"visible_lower_bound")
    assert reordered["evidence"]["certified_visible_lower_bound_pixels"]==567
    # Mixed box and triangle also retain the exact normal/position layouts.
    box=deepcopy(visible[0])
    box["position"]=[-1.10,0.,-2.4]
    box["geometry"]={"kind":"box","size":[.80,.75,.35]}
    mixed=write(room/"mixed.scene.json",[visible[1],box])
    boxes=checked(invoke(engine,mixed),"visible_lower_bound")
    assert boxes["frames"]["full"]["scene_counts"]=={"meshes":2,"vertices":27,"triangles":13}

    near=deepcopy(visible)
    for vertex in near[1]["geometry"]["positions"]:
        vertex[2]=-.07
    uncertain=checked(invoke(engine,write(room/"near.scene.json",near)),"unresolved")
    assert uncertain["reason"]=="near_or_behind_projection" and not uncertain["evidence"]["witness_pixel_xy"]

    fails={"missing_named_subject":refused(invoke(engine,paths["visible"],"absent"),"unknown_subject")}
    duplicate=write(room/"same-id.scene.json",[visible[0],visible[0]])
    fails["duplicate_object_id"]=refused(invoke(engine,duplicate),"ambiguous_subject")
    unknown=deepcopy(visible)
    unknown[1]["material"]["emission"]=[0.,0.,0.]
    fails["unsupported_material_role"]=refused(invoke(engine,write(room/"material.scene.json",unknown)),"object_profile")
    unsupported=deepcopy(visible)
    unsupported[1]["geometry"]={"kind":"sphere","radius":1,"segments":12}
    fails["unsupported_procedural_surface"]=refused(invoke(engine,write(room/"outside-profile.scene.json",unsupported)),
                                                    "unsupported_geometry")
    fails["single_object"]=refused(invoke(engine,write(room/"single.scene.json",[visible[0]])),"object_budget")
    light={**LIGHT,"optics":True}
    fails["light_outside_profile"]=refused(invoke(engine,write(room/"optics.scene.json",visible,light=light)),
                                         "unsupported_view")
    bad=room/"duplicate camera.scene.json"
    bad.write_bytes(paths["visible"].read_bytes().replace(b'  "camera": {',b'  "camera": {},\r\n  "camera": {',1))
    fails["duplicate_camera"]=refused(invoke(engine,bad),"invalid_scene")
    no_out=room/"must not write.scene.json"
    forbidden=invoke(engine,paths["visible"],TARGET,"--out",no_out)
    assert forbidden.returncode==2 and not forbidden.stdout and not no_out.exists()

    capture_guard_checks(engine,paths["visible"])
    result={"scope":"actual_offline_cpu_named_subject_and_guard_faults",
            "engine_sha256":hashlib.sha256(engine.read_bytes()).hexdigest(),"cases":summary,
            "middle_target_reindex_verified":True,"mixed_box_triangle_verified":True,
            "near_context_unresolved":True,"geometry_partition_tamper_refused":True,
            "matching_rgb_is_not_ownership":True,"late_source_change_refused":True,
            "no_scene_publication_option":True,"refusals":fails}
    print(json.dumps(result,sort_keys=True,ensure_ascii=True))


if __name__=="__main__":
    main()
