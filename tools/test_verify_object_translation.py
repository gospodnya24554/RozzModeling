#!/usr/bin/env python3
"""Real native apply, actual GLB and depth-backed translation acceptance replay."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from unittest.mock import patch

from test_verify_subject_pixel_owner import COVER, TARGET, scene, write

if not __debug__:
    raise RuntimeError("run without Python optimization")

SCRIPT=Path(__file__).with_name("verify_object_translation.py").resolve()
BEFORE=(-.07,-.09375,.0625)
APPROVED=(.258125,-.1484375,.3125)
BLOCKED=(1.0315625,-.076171875,.3125)
ALT_DEPTH=(-.02364067,-.076165438,.3125)
OLD_PIXEL=(65,65)
APPROVED_WORDS=["3e8428f6","be180000","3ea00000"]


def sha(raw):
    return sha256(raw).hexdigest()


def text(to):
    return to if type(to) is str else ",".join(map(str,to))


def native_apply(exe,room,base,label,edits):
    cmd=write(room/(label+".commands.json"),{"version":1,"commands":edits})
    dst=room/(label+".scene.json")
    p=subprocess.run([exe,"apply","--scene",base,"--commands",cmd,"--out",dst],
                     capture_output=True,timeout=20,check=False)
    assert p.returncode==0 and not p.stderr,(p.args,p.stdout,p.stderr)
    d=json.loads(p.stdout)
    assert d["command"]=="apply" and d["ok"]
    return dst


def change(name,pos):
    return {"op":"modify_object","id":name,"position":list(pos)}


def invoke(exe,before,candidate,to=APPROVED,pixel=OLD_PIXEL,*,name=TARGET,extra=()):
    return subprocess.run([sys.executable,"-E","-B",SCRIPT,"--engine",exe,"--before",before,
                           "--candidate",candidate,"--object",name,f"--to={text(to)}",f"--before-pixel={text(pixel)}",*extra],
                          capture_output=True,timeout=60,check=False)


def logged(answer):
    assert answer.returncode==0 and not answer.stderr,(answer.args,answer.stdout,answer.stderr)
    result=json.loads(answer.stdout)
    assert result["ok"] and result["status"]=="verified_translation" and result["publication"] is None
    assert result["authored_translation_verified"] and result["generated_placement_verified"] and result["visual_translation_verified"]
    assert result["native_other_fields_exact"]
    assert result["glb"]["geometry_and_material_exact"] and result["glb"]["other_owner_geometry_unchanged"]
    assert result["visual"]["before"]["owner_id"]==result["visual"]["candidate"]["owner_id"]==TARGET
    assert result["visual"]["before"]["triangle_index"]==result["visual"]["candidate"]["triangle_index"]==0
    assert result["visual"]["before"]["vertex_indices"]==result["visual"]["candidate"]["vertex_indices"]==[0,1,2]
    return result


def refused(answer,status,code):
    assert answer.returncode=={"inconclusive":3,"wrong_edit":2}[status] and not answer.stdout,(answer.args,answer.stdout,answer.stderr)
    r=json.loads(answer.stderr)
    assert not r["ok"] and r["status"]==status and r["code"]==code and r["publication"] is None,r
    assert r["visual_translation_verified"] is False
    return r


def world_words(path,asset):
    x=asset.read_bytes()
    n=struct.unpack_from("<I",x,12)[0]
    d=json.loads(x[20:20+n]); body=x[28+n:]
    view=d["bufferViews"][2]
    rows=body[view["byteOffset"]:view["byteOffset"]+view["byteLength"]]
    points=[struct.unpack_from("<3f",rows,i) for i in range(0,len(rows),24)]
    src=json.loads(path.read_bytes())["objects"][1]
    f=lambda n:struct.unpack("<f",struct.pack("<f",n))[0]
    wanted=[tuple(f(f(a)+f(b)) for a,b in zip(src["position"],p,strict=True)) for p in src["geometry"]["positions"]]
    assert points==wanted
    return points


def export(exe,src,dst):
    p=subprocess.run([exe,"export","--scene",src,"--out",dst],capture_output=True,timeout=20,check=False)
    assert p.returncode==0 and not p.stderr,(p.args,p.stdout,p.stderr)
    return dst


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine",type=Path,required=True)
    ap.add_argument("--work",type=Path,required=True)
    args=ap.parse_args()
    exe=args.engine.resolve(strict=True)
    room=args.work.resolve()
    room.mkdir()
    doc=scene()
    target=doc["objects"][1]
    target["position"]=list(BEFORE)
    target["geometry"]["positions"]=[[x-o for x,o in zip(row,BEFORE,strict=True)] for row in target["geometry"]["positions"]]
    # Native load normalizes optional empty arrays and the real compact writer rounds float tokens.
    doc["images"]=[]
    target["geometry"]["uv"]=[]
    before=write(room/"исходный проект.scene.json",doc)
    legal=native_apply(exe,room,before,"легитимное смещение",[change(TARGET,APPROVED)])
    sample_inputs={before:before.read_bytes(),legal:legal.read_bytes()}
    files=set(room.iterdir())
    result=logged(invoke(exe,before,legal))                       # Frozen red lacks the integrated acceptance command.
    assert set(room.iterdir())==files and all(p.read_bytes()==v for p,v in sample_inputs.items())
    values=result["placement"]
    assert values["before_position_f32_hex"]==["bd8f5c29","bdc00000","3d800000"],values
    assert values["candidate_position_f32_hex"]==values["approved_position_f32_hex"]==APPROVED_WORDS
    vis=result["visual"]
    assert vis["before"]["pixel_xy"]==[65,65] and vis["candidate"]["pixel_xy"]==[73,67]
    assert vis["before"]["view_z_m"]==3 and vis["candidate"]["view_z_m"]==2.75
    assert vis["before"]["rgb8"]==vis["candidate"]["rgb8"]==[46,210,83]
    assert vis["before"]["frame_rgb_sha256"]!=vis["candidate"]["frame_rgb_sha256"]
    assert result["glb"]["candidate_target_world_p_sha256"]=="f19d396d01c94705f21f4f93eae781c45199599233783fd7f6409df87a4ab460"
    old_points=world_words(before,export(exe,before,room/"actual before.glb"))
    new_points=world_words(legal,export(exe,legal,room/"actual after.glb"))
    f=lambda n:struct.unpack("<f",struct.pack("<f",n))[0]
    delta=[f(f(b)-f(a)) for a,b in zip(BEFORE,APPROVED,strict=True)]
    naive=[tuple(f(x+d) for x,d in zip(row,delta,strict=True)) for row in old_points]
    different=sum(a!=b for rowa,rowb in zip(naive,new_points,strict=True) for a,b in zip(rowa,rowb,strict=True))
    assert different==1
    depth=native_apply(exe,room,before,"same-pixel depth translation",[change(TARGET,ALT_DEPTH)])
    dz=logged(invoke(exe,before,depth,ALT_DEPTH))["visual"]
    assert dz["before"]["pixel_xy"]==dz["candidate"]["pixel_xy"]==[65,65] and dz["candidate"]["view_z_m"]==2.75
    assert dz["sample_depth_intervals_disjoint"] is True
    formal={}
    wrong=native_apply(exe,room,before,"other owner moved",[change(COVER,APPROVED)])
    formal["wrong_actual_owner"]=refused(invoke(exe,before,wrong),"wrong_edit","non_target_fields_changed")["code"]
    both=native_apply(exe,room,before,"target plus other owner",[change(TARGET,APPROVED),change(COVER,APPROVED)])
    formal["approved_and_unapproved_moves"]=refused(invoke(exe,before,both),"wrong_edit","non_target_fields_changed")["code"]
    formal["candidate_position_differs_from_approval"]=refused(invoke(exe,before,legal,(.26,-.1484375,.3125)),
                                                                  "wrong_edit","requested_position_mismatch")["code"]
    formal["native_noop"]=refused(invoke(exe,before,before,BEFORE),"wrong_edit","native_position_noop")["code"]
    zeros=deepcopy(doc)
    zeros["objects"][1]["position"][0]=0.0
    zero_before=write(room/"signed zero start.scene.json",zeros)
    sign_only=(-0.0,*BEFORE[1:])
    sign_after=native_apply(exe,room,zero_before,"signed zero only",[change(TARGET,sign_only)])
    formal["signed_zero_not_a_translation"]=refused(invoke(exe,zero_before,sign_after,sign_only),
                                                     "wrong_edit","native_position_noop")["code"]
    formal["bad_approval"]=refused(invoke(exe,before,legal,"0.25,NaN,0"),"wrong_edit","invalid_approved_position")["code"]
    formal["pixel_out_of_rect"]=refused(invoke(exe,before,legal,pixel=(160,65)),"inconclusive","invalid_pixel")["code"]
    candidate_doc=json.loads(legal.read_bytes())
    for tag,fn in (("target_vertex",lambda d:d["objects"][1]["geometry"]["positions"][0].__setitem__(0,-1.7)),
                   ("target_normal_signed_zero",lambda d:d["objects"][1]["geometry"]["normals"][0].__setitem__(0,-0.0)),
                   ("target_topology",lambda d:d["objects"][1]["geometry"].update(indices=[0,2,1])),
                   ("target_material",lambda d:d["objects"][1]["material"].update(metallic=.6875)),
                   ("other_owner_material",lambda d:d["objects"][0]["material"].update(roughness=.625)),
                   ("fixed_camera",lambda d:d["camera"].update(fov_y_deg=74.)),
                   ("fixed_light",lambda d:d["light"].update(intensity=3.25))):
        fake=deepcopy(candidate_doc)
        fn(fake)
        src=write(room/(tag+".scene.json"),fake)
        formal[tag]=refused(invoke(exe,before,src),"wrong_edit","non_target_fields_changed")["code"]
    under=native_apply(exe,room,before,"legitimate but covered",[change(TARGET,BLOCKED)])
    blocked=refused(invoke(exe,before,under,BLOCKED),"inconclusive","candidate_target_not_visible")
    assert blocked["authored_translation_verified"] and blocked["generated_placement_verified"]
    assert blocked["visual"]["candidate"]["owner_id"]==COVER
    assert blocked["visual"]["candidate"]["named_subject_behind_owner"]["object"]==TARGET
    formal["real_candidate_occluder"]=blocked["code"]
    miss=refused(invoke(exe,before,legal,pixel=(5,8)),"inconclusive","before_target_not_visible")
    assert miss["authored_translation_verified"] and miss["generated_placement_verified"] and miss["visual"]["before"]["owner_id"] is None
    formal["baseline_pixel_is_sky"]=miss["code"]
    away=(4.65,-.1484375,.3125)
    out=native_apply(exe,room,before,"position beyond view",[change(TARGET,away)])
    far=refused(invoke(exe,before,out,away),"inconclusive","candidate_sample_outside_view")
    assert far["authored_translation_verified"] and far["generated_placement_verified"] and far["visual"]["candidate"] is None
    formal["candidate_projection_outside"]=far["code"]
    tiny=(BEFORE[0]+.003,*BEFORE[1:])
    small=native_apply(exe,room,before,"subpixel move",[change(TARGET,tiny)])
    small_proof=refused(invoke(exe,before,small,tiny),"inconclusive","sample_shift_unresolved")
    assert small_proof["authored_translation_verified"] and small_proof["generated_placement_verified"]
    formal["subpixel_only"]=small_proof["code"]

    borderline=(.240139,-.1484375,.3125)
    edge=native_apply(exe,room,before,"candidate pixel rounding edge",[change(TARGET,borderline)])
    fragile=refused(invoke(exe,before,edge,borderline),"inconclusive","candidate_pixel_boundary")
    assert fragile["authored_translation_verified"] and fragile["generated_placement_verified"]
    assert fragile["visual"]["candidate"] is None
    formal["ambiguous_destination_center"]=fragile["code"]

    forbidden=room/"must not publish.scene.json"
    p=invoke(exe,before,legal,extra=("--out",forbidden))
    assert p.returncode==2 and not p.stdout and not forbidden.exists()
    duplicate=room/"duplicate authored position.scene.json"
    raw=sample_inputs[legal]
    assert b'"position":' in raw
    duplicate.write_bytes(raw.replace(b'"position":',b'"position":[0,0,0],"position":',1))
    formal["duplicate_json_fields"]=refused(invoke(exe,before,duplicate),"wrong_edit","candidate_outside_profile")["code"]

    import verify_object_translation as tool
    real_reply=tool.engine_reply
    def corrupt_actual_glb(exe,work,command,*args):
        r=real_reply(exe,work,command,*args)
        if command=="export" and Path(args[-1]).suffix==".glb" and Path(args[-1]).stem.startswith("after"):
            p=Path(args[-1])
            x=bytearray(p.read_bytes())
            n=struct.unpack_from("<I",x,12)[0]
            d=json.loads(x[20:20+n]); at=d["bufferViews"][2]["byteOffset"]
            x[28+n+at]^=1
            p.write_bytes(x)
        return r
    with patch.object(tool,"engine_reply",side_effect=corrupt_actual_glb):
        try:
            tool.diagnose(exe,before,legal,TARGET,text(APPROVED),OLD_PIXEL)
            raise AssertionError("corrupted actual GLB gave a translation acceptance")
        except tool.EditError as exc:
            assert exc.code=="glb_geometry_mismatch" and exc.facts["authored_translation_verified"]
            assert not exc.facts["generated_placement_verified"]
    formal["actual_glb_changed_one_bit"]="glb_geometry_mismatch"
    real_capture=tool.capture_child
    def corrupt_inspect(argv,**kwargs):
        r=real_capture(argv,**kwargs)
        if argv[1]=="inspect" and Path(argv[-1]).name.startswith("after"):
            data=json.loads(r.stdout)
            data["scene"]["objects"][1]["position"][0]=.26
            return r._replace(stdout=json.dumps(data).encode())
        return r
    with patch.object(tool,"capture_child",side_effect=corrupt_inspect):
        try:
            tool.diagnose(exe,before,legal,TARGET,text(APPROVED),OLD_PIXEL)
            raise AssertionError("divergent actual native inspection gave a translation acceptance")
        except tool.EditError as exc:
            assert exc.code=="native_inspect_mismatch" and not exc.facts["authored_translation_verified"]
            assert not exc.facts["generated_placement_verified"] and not exc.facts["visual_translation_verified"]
    formal["actual_inspect_rounded_to_wrong_word"]="native_inspect_mismatch"
    real_frame=tool.committed_frame
    def stale(ask,sid,project,ordinary):
        first=real_frame(ask,sid,project,ordinary)
        new,img=ask("scene_preview",tool.preview_args(sid))
        assert img==first.png and new["preview_receipt"]!=first.token
        return first
    with patch.object(tool,"committed_frame",side_effect=stale):
        try:
            tool.diagnose(exe,before,legal,TARGET,text(APPROVED),OLD_PIXEL)
            raise AssertionError("stale actual owner receipt accepted")
        except tool.EditError as exc:
            assert exc.code=="stale_preview" and exc.facts["generated_placement_verified"]
            assert not exc.facts["visual_translation_verified"]
    formal["actual_stale_lease"]="stale_preview"
    real_seen=tool.observe
    for label,path in (("original",before),("candidate",legal)):
        raw=sample_inputs[path]
        def change_on_observation(*args):
            seen=real_seen(*args)
            path.write_bytes(raw+b" ")
            return seen
        with patch.object(tool,"observe",side_effect=change_on_observation):
            try:
                tool.diagnose(exe,before,legal,TARGET,text(APPROVED),OLD_PIXEL)
                raise AssertionError("changed input yielded a translation acceptance")
            except tool.FeedbackError as exc:
                assert exc.code=="source_changed",exc
        assert path.read_bytes()==raw+b" " and not forbidden.exists()
        path.write_bytes(raw)
        formal["late_"+label]="source_changed"
    assert all(p.read_bytes()==v for p,v in sample_inputs.items())

    print(json.dumps({"ok":True,"engine_sha256":result["engine_sha256"],"source_sha256":result["before_sha256"],
                      "candidate_sha256":result["candidate_sha256"],"approved_position_f32_hex":APPROVED_WORDS,
                      "glb_candidate_target_world_p_sha256":result["glb"]["candidate_target_world_p_sha256"],
                      "actual_corresponding_pixels":[vis["before"]["pixel_xy"],vis["candidate"]["pixel_xy"]],
                      "actual_same_rgb":vis["before"]["rgb8"],"actual_depths_m":[vis["before"]["view_z_m"],vis["candidate"]["view_z_m"]],
                      "pure_depth_shift_same_pixel":dz["candidate"]["pixel_xy"],"wrong_naive_world_plus_delta_components":different,
                      "real_hidden_after_owner":blocked["visual"]["candidate"]["owner_id"],"controls":formal},sort_keys=True))


if __name__=="__main__":
    main()
