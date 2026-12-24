#!/usr/bin/env python3
"""Real CPU/MCP closed-shell winding roundtrip and deterministic guard faults."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import winding_feedback as tool

if not __debug__:
    raise RuntimeError("run without Python optimization")

P=[[-.75,-.5,.5],[.8125,-.4375,.5],[.125,.875,.5],[.0625,.125,-.9375]]
OUTWARD=[(0,1,2),(0,3,1),(1,3,2),(2,3,0)]
BAD=[(0,2,1),*OUTWARD[1:]]
OWNER="closed-tetrahedron"
CAM={"eye":[0.,0.,5.],"target":[0.,0.,0.],"fov_y_deg":40.}


def make(faces=BAD, points=P, uv=True):
    middle=[sum(p[i] for p in points)/len(points) for i in range(3)]
    radial=[[x-y for x,y in zip(p,middle,strict=True)] for p in points]
    normals=[[x/math.hypot(*v) for x in v] for v in radial]
    g={"kind":"mesh","positions":deepcopy(points),"normals":normals,
       "indices":[i for src in faces for i in src]}
    if uv:
        g["uv"]=[[0.,0.],[1.,0.],[.625,1.],[.375,.5]]
    return {"version":1,"camera":deepcopy(CAM),"light":{"direction":[.25,.4,1.],"color":[1.,.94,.88],"intensity":2.7},
            "objects":[{"id":OWNER,"position":[.125,-.0625,.125],
                        "material":{"base_color":[.19,.47,.71],"roughness":.74,"metallic":.125},"geometry":g}]}


def write(path,doc):
    raw=(json.dumps(doc,ensure_ascii=False,indent=2).replace("\n","\r\n")+"\r\n").encode()
    path.write_bytes(raw)
    return path


def invoke(engine, scene, out=None):
    cmd=[sys.executable,"-E","-B",Path(tool.__file__).resolve(),"--engine",engine,"--scene",scene,"--object",OWNER]
    if out is not None:
        cmd.extend(("--out",out))
    return subprocess.run(cmd,capture_output=True,timeout=45,check=False)


def checked(result):
    assert not result.returncode and not result.stderr,(result.args,result.stdout,result.stderr)
    d=json.loads(result.stdout)
    assert d["ok"] and d["status"]=="verified_winding_candidate" and d["schema"]=="rozz-winding-feedback-v1"
    assert d["repaired_face_zero_based"]==0 and d["before_indices"]==[0,2,1] and d["candidate_indices"]==[0,1,2]
    assert d["only_two_index_lexemes_swapped"] and d["topology"]["before"]["inconsistent_winding_edges"]==3
    assert d["topology"]["candidate"]["inconsistent_winding_edges"]==0
    assert d["unmeasured"]["visual_improvement"] is None
    v=d["fixed_view"]
    assert v["decoded_rgb_sha256"]=="0b753f6409070c9a36c6743feb305cec15b0877cf053e452392716cf3dec75e9"
    assert v["rgb_changed_pixels"]==0 and v["full_raw_depth_sha256"] is None
    assert len(v["committed_depth_tested_triangle_samples"])==3
    for hit in v["committed_depth_tested_triangle_samples"]:
        assert hit["before"]["view_z_m"]==hit["candidate"]["view_z_m"]==4.375
        assert hit["before"]["triangle"]==hit["candidate"]["triangle"]==0
    return d


def refused(result, code, rc=3):
    assert result.returncode==rc and not result.stdout,(result.args,result.stdout,result.stderr)
    d=json.loads(result.stderr)
    assert not d["ok"] and d["publication"] is None and d["code"]==code,d
    return code


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def changes():
    twice=[(0,2,1),(0,1,3),*OUTWARD[2:]]
    hidden=[OUTWARD[0],(0,1,3),*OUTWARD[2:]]
    bp=[[1.,0.,0.],[-.5,.8,0.],[-.5,-.8,0.],[0.,0.,1.],[0.,0.,-1.]]
    bp_faces=[(0,1,3),(1,2,3),(2,0,3),(1,0,4),(2,1,4),(0,2,4)]
    cp=[[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5],
        [-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]]
    cf=[(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
        (1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    bad_normal=make()
    g=bad_normal["objects"][0]["geometry"]
    g["normals"]=[[-x for x in n] for n in g["normals"]]
    sided=make()
    sided["objects"][0]["double_sided"]=True
    duplicate=make()
    g=duplicate["objects"][0]["geometry"]
    for key in ("positions","normals","uv"):
        g[key].append(g[key][0])
    g["indices"][3]=4     # regular authored seam: both coincident rows are used
    return [
        ("already correct",make(OUTWARD),"already_consistent"),
        ("two inversions",make(twice),"multiple_or_ambiguous_faces"),
        ("real hidden face",make(hidden),"repaired_face_not_visible"),
        ("open bipolar mesh",make(bp_faces[:-1],bp,False),"not_closed_two_manifold"),
        ("third incident triangle",make(bp_faces+[(0,1,2)],bp,False),"not_closed_two_manifold"),
        ("coplanar box facets",make(cf,cp,False),"not_strict_convex_shell"),
        ("authored normal conflict",bad_normal,"authored_normal_disagrees"),
        ("unrelated coincident vertex",duplicate,"coincident_vertices"),
        ("two-sided scalar",sided,"object_scope"),
    ]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    args=parser.parse_args()
    exe=args.engine.resolve(strict=True)
    room=args.work.resolve()
    room.mkdir()
    original=write(room/"Закрытая сетка с пробелами.scene.json",make())
    raw=original.read_bytes()
    source=sha(original)
    not_written=room/"must remain absent.scene.json"
    initial=checked(invoke(exe,original))
    assert initial["publication"] is None and initial["source_sha256"]==source and set(room.iterdir())=={original}
    final=room/"Проверенная ориентация.scene.json"
    written=checked(invoke(exe,original,final))
    assert written["publication"]==str(final) and {**written,"publication":None}==initial
    assert final.read_bytes()==write(room/"independent manual outward.scene.json",make(OUTWARD)).read_bytes()
    assert original.read_bytes()==raw and sha(final)==initial["candidate_sha256"]
    reopened=tool.render(str(exe),room,final,tool.project(final.read_bytes(),OWNER).counts)
    assert reopened[0]["pixel_sha256"]==initial["fixed_view"]["decoded_rgb_sha256"]
    refused(invoke(exe,final,not_written),"already_consistent")

    fails={}
    for label,doc,error in changes():
        here=write(room/(label+".scene.json"),doc)
        snapshot=here.read_bytes()
        fails[label]=refused(invoke(exe,here,not_written),error)
        assert here.read_bytes()==snapshot and not not_written.exists()

    occupied=room/"somebody already wrote.scene.json"
    occupied.write_bytes(b"untouched current scene")
    link=room/"link.scene.json"
    link.symlink_to(occupied)
    alias=room/"alias original.scene.json"
    alias.hardlink_to(original)
    for label,path in (("existing",occupied),("symlink",link),("hardlink",alias),("same input",original)):
        fails[label]=refused(invoke(exe,original,path),"output_conflict",2)
    assert occupied.read_bytes()==b"untouched current scene" and link.is_symlink() and alias.read_bytes()==raw

    real_probe=tool.sampled_depth
    def changed_depth(exe,work,src,*others):
        data,digest=real_probe(exe,work,src,*others)
        if src.name=="candidate.scene.json":
            data[0]["view_z_m"]+=.01
        return data,digest
    with patch.object(tool,"sampled_depth",side_effect=changed_depth):
        try:
            tool.diagnose(exe,original,OWNER,not_written)
            raise AssertionError("different committed sample accepted")
        except tool.FeedbackError as exc:
            assert exc.code=="depth_not_preserved",exc
    assert not not_written.exists()

    real_publish=tool.publish
    outro=room/"late competing name.scene.json"
    def competing(payload,target,verify):
        def late():
            verify()
            target[0].write_bytes(b"competing committed bytes")
        return real_publish(payload,target,late)
    with patch.object(tool,"publish",side_effect=competing):
        try:
            tool.diagnose(exe,original,OWNER,outro)
            raise AssertionError("late competing filename overwritten")
        except tool.FeedbackError as exc:
            assert exc.code=="output_conflict",exc
    assert outro.read_bytes()==b"competing committed bytes"
    copy=room/"raced source.scene.json"
    copy.write_bytes(raw)
    def raced(payload,target,verify):
        def late():
            copy.write_bytes(raw+b" ")
            verify()
        return real_publish(payload,target,late)
    with patch.object(tool,"publish",side_effect=raced):
        try:
            tool.diagnose(exe,copy,OWNER,not_written)
            raise AssertionError("stale input produced a candidate")
        except tool.FeedbackError as exc:
            assert exc.code=="source_changed",exc
    assert copy.read_bytes()==raw+b" " and original.read_bytes()==raw and not not_written.exists()
    print(json.dumps({"scope":"actual_offline_cpu_exact_winding_and_committed_samples","engine_sha256":sha(exe),
                      "source_sha256":source,"published_scene_sha256":sha(final),
                      "same_P_N_UV_payload_sha256":initial["geometry"]["equal_vertex_payload_sha256"],
                      "same_actual_RGB_sha256":initial["fixed_view"]["decoded_rgb_sha256"],
                      "verified_view_depth_samples_m":[v["before"]["view_z_m"] for v in initial["fixed_view"]["committed_depth_tested_triangle_samples"]],
                      "only_two_index_lexemes_match_manual_positive":True,"reopened_exact_CPU_RGB":True,"refusals":fails,
                      "edited_sample_fault_refused":True,"late_competing_output_and_source_change_refused":True,
                      "full_depth_and_physical_hardware_unmeasured":True},sort_keys=True))


if __name__=="__main__":
    main()
