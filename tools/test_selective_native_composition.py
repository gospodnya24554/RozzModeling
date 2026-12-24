#!/usr/bin/env python3
"""Real selection closure, full-donor parity, CPU/GLB and pinned publication faults."""
import argparse
from copy import deepcopy
from dataclasses import replace as with_fields
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from camera_feedback import member_spans,replace
from subject_feedback import spans_in_array
from test_compose_native_context import (
    LEFT, RIGHT, SHARED, BASE_NORMAL, ADD_BASE, ADD_NORMAL, b64, fixture, png, write,
    checked, refused, rgb, sha, strict_spans,
)
from verify_subject_base_color_png import ROLES

if not __debug__:
    raise RuntimeError("run without Python optimization")

SCRIPT=Path(__file__).with_name("compose_native_context.py").resolve()
EXTRA="unwanted-retained-context"
OTHER_MAP=png([128,121,255,158,132,232,90,158,240,178,140,231],3)


def command(exe,base,sources,out,script=SCRIPT):
    argv=[]
    for path,ids in sources:
        argv.extend(["--add",path] if ids is None else ["--add-selected",path,ids])
    return subprocess.run([sys.executable,"-E","-B",script,"--engine",exe,"--base",base,*argv,"--out",out],
                          capture_output=True,timeout=60,check=False)


def sparse(src,name=EXTRA):
    donor=deepcopy(src)
    wanted=donor["objects"][0]
    extra=deepcopy(wanted)
    extra["id"]=name
    extra["position"]=[.1,1.05,.125]
    extra["base_color_texture"]["image"]=0
    extra["metallic_roughness_texture"]["image"]=2
    extra["normal_texture"]["image"]=4
    wanted["base_color_texture"]["image"]=3
    wanted["metallic_roughness_texture"]["image"]=1
    wanted["normal_texture"]["image"]=5
    donor["objects"].append(extra)
    donor["images"]=[b64(im) for im in (OTHER_MAP,SHARED,BASE_NORMAL,ADD_BASE,OTHER_MAP,ADD_NORMAL)]
    return donor


def source_binary_receipt(p):
    return json.loads(p.stdout)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine",type=Path,required=True)
    ap.add_argument("--work",type=Path,required=True)
    ap.add_argument("--frozen-tool",type=Path,help="exact old R125 composition script, with its normal module directory")
    args=ap.parse_args()
    exe=args.engine.resolve(strict=True)
    room=args.work.resolve()
    room.mkdir()
    left,right=fixture()
    original=write(room/"база сцены.scene.json",left)
    collision=write(room/"донор с повторным ID.scene.json",sparse(right,LEFT))
    out=room/"только выбранная вывеска.scene.json"
    kept={p:p.read_bytes() for p in (original,collision)}
    before=set(room.iterdir())
    first=checked(command(exe,original,[(collision,RIGHT)],out),out)  # Actual old executable+script has no selection route.
    assert set(room.iterdir())==before|{out} and all(p.read_bytes()==v for p,v in kept.items())
    sources=first["sources"]
    assert sources[0]["image_index_map"]==[0,1] and "selection" not in sources[0]
    assert sources[1]["object_ids"]==[RIGHT] and not sources[1]["camera_light_adopted"]
    assert sources[1]["image_index_map"]==[None,2,None,3,None,4]
    assert sources[1]["selection"]=={"mode":"explicit_named","requested_object_ids":[RIGHT],"omitted_object_ids":[LEFT],
                                      "retained_source_image_slots":[1,3,5],"omitted_source_image_slots":[0,2,4]}
    mapped=first["objects"][1]["roles"]
    assert [(mapped[k]["source_image"],mapped[k]["output_image"]) for k in ROLES]==[(3,3),(1,2),(5,4)]
    assert first["proof"]["decoded_cpu_rgb_sha256"]=="48bc8f6aeab26b4fad537c4589cc652bbd7ceaa06ac8f7e1423febe9e736a31a"
    assert first["proof"]["actual_glb_geometry_sha256"]=="39cb4f0b5075114f385e823e79368d6414060c9764f5ce821443cb02cb67d061"
    assert first["proof"]["base_vs_composed_rgb_difference_pixels"]==1710 and first["unmeasured"]["raw_depth"] is None
    real=json.loads(out.read_bytes())
    expected=deepcopy(left)
    item=deepcopy(right["objects"][0])
    for k,i in zip(ROLES,(3,2,4),strict=True): item[k]["image"]=i
    expected["objects"].append(item)
    expected["images"].extend(right["images"])
    assert real==expected and real["images"][0]==real["images"][2] and len(real["images"])==5
    sections=strict_spans(out)
    bsrc=strict_spans(original)
    dsrc=strict_spans(collision)
    assert sections["camera"]==bsrc["camera"] and sections["light"]==bsrc["light"]
    assert spans_in_array(sections["images"])==spans_in_array(bsrc["images"])+[spans_in_array(dsrc["images"])[i] for i in (1,3,5)]
    left_entry,selected_entry=spans_in_array(sections["objects"])
    assert left_entry==spans_in_array(bsrc["objects"])[0]
    src_entry=spans_in_array(dsrc["objects"])[0]
    offsets=member_spans(src_entry)
    pairs=[]
    for k,new in zip(ROLES,(3,2,4),strict=True):
        a,b=offsets[k]
        lo,hi=member_spans(src_entry[a:b])["image"]
        pairs.append(((a+lo,a+hi),str(new)))
    assert selected_entry==replace(src_entry,pairs)
    reference=write(room/"manual expected native root.scene.json",expected)
    moved=room/"relocated Cyrillic копия"
    moved.mkdir()
    reopened=out.rename(moved/"open only this.scene.json")
    removed=collision.rename(room/"former original donor elsewhere.scene.json")
    actual=rgb(exe,reopened,room/"actual relocated.png")
    assert actual==rgb(exe,reference,room/"independent expected.png")
    removed.rename(collision)

    cap_base=deepcopy(left)
    cap_base["images"] += [b64(OTHER_MAP)]*6
    cap_donor=sparse(right)
    cap_donor["images"] += [b64(OTHER_MAP)]*3
    cbase=write(room/"8 slots.scene.json",cap_base)
    cdonor=write(room/"9 slots.scene.json",cap_donor)
    cout=room/"fits at 11 slots.scene.json"
    cap_result=checked(command(exe,cbase,[(cdonor,RIGHT)],cout),cout)
    assert cap_result["sources"][1]["image_index_map"]==[None,8,None,9,None,10,None,None,None]
    assert len(json.loads(cout.read_bytes())["images"])==11

    useful=write(room/"whole donor, valid but unwanted.scene.json",sparse(right))
    reversed_out=room/"caller explicit reverse order.scene.json"
    reverse=checked(command(exe,original,[(useful,EXTRA+","+RIGHT)],reversed_out),reversed_out)
    assert reverse["sources"][1]["object_ids"]==[EXTRA,RIGHT]
    assert [o["id"] for o in json.loads(reversed_out.read_bytes())["objects"]]==[LEFT,EXTRA,RIGHT]
    # Distinct reachable source slots with identical bytes remain separate even here.
    expanded=json.loads(reversed_out.read_bytes())
    assert expanded["images"][2]==expanded["images"][6] and reverse["sources"][1]["image_index_map"]==[2,3,4,5,6,7]
    assert reverse["objects"][1]["roles"]["base_color_texture"]["output_image"]==2
    assert reverse["objects"][1]["roles"]["normal_texture"]["output_image"]==6

    crowded=deepcopy(left)
    crowded["objects"]=[{**deepcopy(left["objects"][0]),"id":f"base-owner-{i}","position":[-.825+i*.05,0,.125]} for i in range(7)]
    crowded_base=write(room/"seven authored objects.scene.json",crowded)
    objects_fit=room/"selected eighth object.scene.json"
    crowded_receipt=checked(command(exe,crowded_base,[(useful,RIGHT)],objects_fit),objects_fit)
    assert len(crowded_receipt["objects"])==8 and crowded_receipt["objects"][-1]["id"]==RIGHT

    whole_data=deepcopy(right)
    whole_data["objects"][0]["id"]="third-whole"
    third=write(room/"mixed whole source.scene.json",whole_data)
    mixed=[]
    for i,seq in enumerate(([(useful,RIGHT),(third,None)],[(third,None),(useful,RIGHT)])):
        destination=room/f"mixed order {i}.scene.json"
        outcome=checked(command(exe,original,seq,destination),destination)
        picked=[o["id"] for o in outcome["objects"]]
        assert picked==([LEFT,RIGHT,"third-whole"] if i==0 else [LEFT,"third-whole",RIGHT])
        expected_map=[None,2,None,3,None,4] if i==0 else [None,5,None,6,None,7]
        assert outcome["sources"][i+1]["image_index_map"]==expected_map
        assert "selection" not in outcome["sources"][2-i]
        mixed.append(picked)

    legacy=room/"same exact whole donor invocation.scene.json"
    old_proc=None
    if args.frozen_tool:
        old_proc=command(exe,original,[(useful,None)],legacy,args.frozen_tool.resolve(strict=True))
        old=checked(old_proc,legacy)
        prior=legacy.read_bytes()
        legacy.rename(moved/"prior old full artifact.scene.json")
    new_proc=command(exe,original,[(useful,None)],legacy)
    full=checked(new_proc,legacy)
    assert [o["id"] for o in full["objects"]]==[LEFT,RIGHT,EXTRA]
    assert all("selection" not in p for p in full["sources"])
    if old_proc is not None:
        assert new_proc.stdout==old_proc.stdout and legacy.read_bytes()==prior
        whole_two=room/"same exact whole two-donor invocation.scene.json"
        sequence=[(useful,None),(third,None)]
        earlier=command(exe,original,sequence,whole_two,args.frozen_tool.resolve(strict=True))
        checked(earlier,whole_two)
        earlier_raw=whole_two.read_bytes()
        whole_two.rename(moved/"prior old two donors.scene.json")
        later=command(exe,original,sequence,whole_two)
        checked(later,whole_two)
        assert earlier.stdout==later.stdout and earlier_raw==whole_two.read_bytes()
    full_rgb=rgb(exe,legacy,room/"actual whole donor.png")
    extra=sum(full_rgb[i:i+3]!=actual[i:i+3] for i in range(0,len(actual),3))
    assert extra==1564

    minimal=deepcopy(left)
    minimal.pop("images")
    for k in ROLES: minimal["objects"][0].pop(k)
    no_image_base=write(room/"geometry only admitted base.scene.json",minimal)
    bare_src=sparse(right)
    for k in ROLES: bare_src["objects"][0].pop(k)
    bare=write(room/"untextured picked mesh.scene.json",bare_src)
    bo=room/"zero reachable slots.scene.json"
    no_images=checked(command(exe,no_image_base,[(bare,RIGHT)],bo),bo)
    assert no_images["sources"][1]["selection"]["retained_source_image_slots"]==[]
    assert no_images["sources"][1]["image_index_map"]==[None]*6 and "images" not in json.loads(bo.read_bytes())

    cannot=room/"must not publish.scene.json"
    failures={}
    for label,ids in (("empty",""),("trailing_comma",RIGHT+","),("empty_leading_atom",","+RIGHT),
                      ("repeated_comma",RIGHT+",,"+EXTRA),("spaces_surround_ids",RIGHT+", "+EXTRA),
                      ("punctuation_not_separator",RIGHT+";"+EXTRA),("unsafe_slash","../bad"),("dot_dot",".."),
                      ("leading_dash_in_list",RIGHT+",-not-an-option"),("fullwidth_comma",RIGHT+"，"+EXTRA),
                      ("duplicate_id",RIGHT+","+RIGHT)):
        failures[label]=refused(command(exe,original,[(useful,ids)],cannot),"invalid_selection_ids")
    failures["unknown_name"]=refused(command(exe,original,[(useful,"not-present")],cannot),"unknown_selected_object")
    failures["case_sensitive_name"]=refused(command(exe,original,[(useful,RIGHT.upper())],cannot),"unknown_selected_object")
    failures["explicit_collision_remains"]=refused(command(exe,original,[(collision,LEFT)],cannot),"object_id_collision")
    failures["same_donor_twice"]=refused(command(exe,original,[(useful,RIGHT),(useful,EXTRA)],cannot),"input_alias")
    failures["three_donors"]=refused(command(exe,original,[(useful,RIGHT),(third,None),(bare,RIGHT)],cannot),"source_count")
    failures["selection_exceeds_output_object_cap"]=refused(command(exe,crowded_base,[(useful,RIGHT+","+EXTRA)],cannot),"object_budget")
    for label,fn,code in (
        ("unselected_role_invalid",lambda d:d["objects"][1]["normal_texture"].update(image=99),"opaque_profile"),
        ("unselected_unsupported_geometry",lambda d:d["objects"][1].update(geometry={"kind":"box","size":[1,1,1]}),"geometry_profile"),
        ("unselected_duplicate_donor_id",lambda d:d["objects"][1].update(id=RIGHT),"object_id_collision"),
        ("unselected_png_corrupt_crc",lambda d:d["images"].__setitem__(4,b64(OTHER_MAP[:-1]+bytes([OTHER_MAP[-1]^1]))),"engine_refused"),
    ):
        altered=sparse(right)
        fn(altered)
        bad=write(room/(label+".scene.json"),altered)
        failures[label]=refused(command(exe,original,[(bad,RIGHT)],cannot),code)
    cannot.write_bytes(b"not yours to overwrite")
    failures["already_occupied"]=refused(command(exe,original,[(useful,RIGHT)],cannot),"output_conflict")
    assert cannot.read_bytes()==b"not yours to overwrite"
    cannot.unlink()

    import compose_native_context as tool
    real_pub=tool.publish
    exact=useful.read_bytes()
    def race(payload,target,verify):
        useful.write_bytes(exact+b" ")
        return real_pub(payload,target,verify)
    with patch.object(tool,"publish",side_effect=race):
        try:
            tool.compose(exe,original,[tool.SelectedDonor(useful,RIGHT)],cannot)
            raise AssertionError("selected source changed before publication")
        except tool.FeedbackError as exc:
            assert exc.code=="source_changed",exc
    assert useful.read_bytes()==exact+b" " and not cannot.exists()
    useful.write_bytes(exact)
    failures["late_selected_donor"]="source_changed"
    def race_name(payload,target,verify):
        def compete():
            verify()
            cannot.write_bytes(b"occupied after checks")
        return real_pub(payload,target,compete)
    with patch.object(tool,"publish",side_effect=race_name):
        try:
            tool.compose(exe,original,[tool.SelectedDonor(useful,RIGHT)],cannot)
            raise AssertionError("selected route clobbered output")
        except tool.FeedbackError as exc:
            assert exc.code=="output_conflict",exc
    assert cannot.read_bytes()==b"occupied after checks"
    failures["late_output"]="output_conflict"
    cannot.unlink()
    real_plan=tool.plan_for
    def over_retain(src,ids=None):
        plan=real_plan(src,ids)
        return with_fields(plan,image_slots=(0,*plan.image_slots)) if ids is not None else plan
    with patch.object(tool,"plan_for",side_effect=over_retain):
        try:
            tool.compose(exe,original,[tool.SelectedDonor(useful,RIGHT)],cannot)
            raise AssertionError("extra donor image outside dependency closure was published")
        except tool.FeedbackError as exc:
            assert exc.code=="selected_closure_mismatch",exc
    failures["over_retained_dependency_fault"]="selected_closure_mismatch"
    real_export=tool.export
    def wrong_world_row(*bits):
        got,h=real_export(*bits)
        if Path(bits[2]).name.startswith("source-1"):
            mesh,*rest=got
            mesh=with_fields(mesh,rows=bytes([mesh.rows[0]^1])+mesh.rows[1:])
            return (mesh,*rest),h
        return got,h
    with patch.object(tool,"export",side_effect=wrong_world_row):
        try:
            tool.compose(exe,original,[tool.SelectedDonor(useful,RIGHT)],cannot)
            raise AssertionError("wrong actual selected GLB geometry was published")
        except tool.FeedbackError as exc:
            assert exc.code=="glb_partition_mismatch",exc
    failures["selected_glb_world_row_fault"]="glb_partition_mismatch"
    assert not cannot.exists() and all(p.read_bytes()==v for p,v in kept.items())
    print(json.dumps({"ok":True,"engine_sha256":first["engine_sha256"],"sparse_source_image_map":sources[1]["image_index_map"],
                      "aggregate_selected_image_map":cap_result["sources"][1]["image_index_map"],"mixed_donor_orders":mixed,
                      "whole_unwanted_actor_extra_rgb_pixels":extra,"actual_selected_context_rgb_sha256":sha(actual),
                      "exact_selected_glb_geometry_sha256":first["proof"]["actual_glb_geometry_sha256"],
                      "issued_whole_artifact_and_receipt_byte_identical":old_proc is not None,
                      "refused_without_replacing_inputs_or_output":failures,"raw_depth":None},ensure_ascii=False,sort_keys=True))


if __name__=="__main__":
    main()
