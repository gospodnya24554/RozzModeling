#!/usr/bin/env python3
"""Real GLB/CPU replay, stable slot mapping and local publication faults."""
import argparse
import base64
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from unittest.mock import patch
import zlib

from camera_feedback import member_spans,replace as edit_spans
from reference_scene_png import decoded_reference_rgb
from subject_feedback import spans_in_array
from verify_subject_base_color_png import ROLES

if not __debug__:
    raise RuntimeError("run without Python optimization")

SCRIPT=Path(__file__).with_name("compose_native_context.py").resolve()
LEFT="основание-панель"
RIGHT="добавление-вывеска"


def sha(x): return sha256(x).hexdigest()
def b64(x): return base64.b64encode(x).decode("ascii")


def chunk(tag,data):
    return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data))


def png(rgb,channels):
    scan=b"".join(b"\0"+bytes(rgb[i:i+2*channels]) for i in (0,2*channels))
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",2,2,8,2 if channels==3 else 6,0,0,0))+
            chunk(b"IDAT",zlib.compress(scan))+chunk(b"IEND",b""))


SHARED=png([180,43,145, 56,134,211, 186,180,160, 38,89,145],3)
BASE_NORMAL=png([128,128,255,158,100,232,90,158,240,178,140,231],3)
ADD_BASE=png([42,39,240,0, 199,42,103,232, 38,201,97,128, 72,215,190,255],4)
ADD_NORMAL=png([128,128,255, 132,114,242, 144,122,218, 112,128,248],3)


def panel(id,pos,uv,base_slot,mr_slot,norm_slot,scale):
    return {"id":id,"position":pos,"geometry":{"kind":"mesh","positions":[[-.65,-.55,0],[.65,-.55,0],[.65,.55,0],[-.65,.55,0]],
            "normals":[[0.,0.,1.]]*4,"uv":uv,"indices":[2,0,1,3,0,2]},
            "material":{"base_color":[.875,.75,.625],"roughness":.75,"metallic":.125},
            "base_color_texture":{"image":base_slot,"alpha_factor":.625},
            "metallic_roughness_texture":{"image":mr_slot},
            "normal_texture":{"image":norm_slot,"scale":scale,"tangents_f32le":b64(struct.pack("<16f",*([1.,-0.,0.,1.]*4)))}}


def fixture():
    left={"version":1,"camera":{"eye":[0.,0.,5.],"target":[0.,0.,0.],"fov_y_deg":40.},
          "light":{"direction":[.35,.15,1.],"color":[1.,1.,1.],"intensity":3.},"objects":[
              panel(LEFT,[-.825,-0.0,.125],[[-0.0,1.25],[1.25,1.25],[1.25,-.25],[-0.0,-.25]],0,0,1,.625)],
          "images":[b64(SHARED),b64(BASE_NORMAL)]}
    right={"version":1,"camera":{"eye":[2.,1.,4.],"target":[.825,0.,.25],"fov_y_deg":55.},
           "light":{"direction":[-.35,.25,1.],"color":[.75,.9,1.],"intensity":1.875},"objects":[
              panel(RIGHT,[.825,.0,.25],[[-.25,1.5],[1.,1.5],[1.,-.0],[-.25,-.0]],1,0,2,.75)],
           "images":[b64(SHARED),b64(ADD_BASE),b64(ADD_NORMAL)]}
    return left,right


def write(path,doc):
    path.write_bytes((json.dumps(doc,ensure_ascii=False,indent=2).replace("\n","\r\n")+"\r\n").encode())
    return path


def compose(exe,base,sources,out,extra=()):
    args=[]
    for path in sources:
        args.extend(["--add",path])
    return subprocess.run([sys.executable,"-E","-B",SCRIPT,"--engine",exe,"--base",base,*args,"--out",out,*extra],
                          capture_output=True,timeout=60,check=False)


def checked(p,out):
    assert p.returncode==0 and not p.stderr,(p.args,p.stdout,p.stderr)
    d=json.loads(p.stdout)
    assert d["ok"] and d["status"]=="published" and d["publication"]=={"path":str(out),"bytes":out.stat().st_size,"sha256":sha(out.read_bytes())}
    assert d["proof"]["exact_glb_mesh_partition"] and d["proof"]["decoded_cpu_rgb_sha256"]
    assert d["proof"]["base_camera_light_bytes_exact"] and d["proof"]["native_object_and_image_spans_exact_except_donor_role_indices"]
    assert all(v is None for v in d["unmeasured"].values())
    return d


def refused(p,code):
    assert p.returncode in (2,3) and not p.stdout,(p.args,p.stdout,p.stderr)
    doc=json.loads(p.stderr)
    assert not doc["ok"] and doc["status"]=="not_published" and doc["publication"] is None and doc["code"]==code,doc
    return doc["code"]


def rgb(exe,src,dst):
    p=subprocess.run([exe,"render","--scene",src,"--backend","cpu","--width","160","--height","120","--out",dst],
                     capture_output=True,timeout=20,check=False)
    assert p.returncode==0 and not p.stderr,(p.args,p.stdout,p.stderr)
    r=json.loads(p.stdout)
    assert r["ok"] and r["backend"]=="software"
    return decoded_reference_rgb(dst.read_bytes(),160,120)[1]


def strict_spans(path):
    text=path.read_bytes().decode("utf-8-sig")
    ranges=member_spans(text)
    return {k:text[slice(*r)] for k,r in ranges.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine",type=Path,required=True)
    ap.add_argument("--work",type=Path,required=True)
    args=ap.parse_args()
    exe=args.engine.resolve(strict=True)
    room=args.work.resolve()
    room.mkdir()
    left,right=fixture()
    before=write(room/"база сцены.scene.json",left)
    donor=write(room/"добавить сцену.scene.json",right)
    sources={p:p.read_bytes() for p in (before,donor)}
    out=room/"новая сцена вместе.scene.json"
    initial_files=set(room.iterdir())
    result=checked(compose(exe,before,[donor],out),out)    # Exact baseline has no native composition path.
    assert set(room.iterdir())==initial_files|{out} and all(p.read_bytes()==v for p,v in sources.items())
    assert [r["image_index_map"] for r in result["sources"]]==[[0,1],[2,3,4]]
    assert [r["camera_light_adopted"] for r in result["sources"]]==[True,False]
    assert result["objects"][1]["roles"]["base_color_texture"]=={"source_image":1,"output_image":3,"png_sha256":sha(ADD_BASE)}
    assert result["objects"][1]["roles"]["metallic_roughness_texture"]=={"source_image":0,"output_image":2,"png_sha256":sha(SHARED)}
    assert result["objects"][1]["roles"]["normal_texture"]["output_image"]==4
    assert result["proof"]["actual_glb_geometry_sha256"]=="39cb4f0b5075114f385e823e79368d6414060c9764f5ce821443cb02cb67d061"

    saved=json.loads(out.read_bytes())
    manual=deepcopy(left)
    manual["images"]+=right["images"]
    add=deepcopy(right["objects"][0])
    add["base_color_texture"]["image"]=3
    add["metallic_roughness_texture"]["image"]=2
    add["normal_texture"]["image"]=4
    manual["objects"].append(add)
    assert saved==manual and saved["images"][0]==saved["images"][2] and len(saved["images"])==5
    old=strict_spans(before)
    new=strict_spans(out)
    original=strict_spans(donor)
    assert old["camera"]==new["camera"] and old["light"]==new["light"]
    assert spans_in_array(new["objects"])[0]==spans_in_array(old["objects"])[0]
    assert spans_in_array(new["images"])==spans_in_array(old["images"])+spans_in_array(original["images"])
    proposed=spans_in_array(original["objects"])[0]
    heads=member_spans(proposed)
    substitutions=[]
    for key,index in (("base_color_texture",3),("metallic_roughness_texture",2),("normal_texture",4)):
        a,b=heads[key]
        lo,hi=member_spans(proposed[a:b])["image"]
        substitutions.append(((a+lo,a+hi),str(index)))
    assert spans_in_array(new["objects"])[1]==edit_spans(proposed,substitutions)
    expected=write(room/"independent hand compose.scene.json",manual)
    first=rgb(exe,expected,room/"independent.png")
    # Reopen the guarded publication on a separate path without depending on donor files.
    moved=room/"перенос проекта"
    moved.mkdir()
    reopened=out.rename(moved/"открыть.scene.json")
    p=donor.rename(room/"now detached donor.scene.json")
    second=rgb(exe,reopened,room/"standalone reopened.png")
    assert first==second and sha(second)==result["proof"]["decoded_cpu_rgb_sha256"]=="48bc8f6aeab26b4fad537c4589cc652bbd7ceaa06ac8f7e1423febe9e736a31a"
    p.rename(donor)

    third_data=deepcopy(right)
    third_data["objects"][0]["id"]="third-real-donor"
    third_data["objects"][0]["position"]=[0.,1.25,.25]
    third_data["images"].append(b64(png([5,12,187]*4,3)))  # Keep a distinct unused slot; no pruning.
    third=write(room/"third source.scene.json",third_data)
    out3=room/"three sources.scene.json"
    three=checked(compose(exe,before,[donor,third],out3),out3)
    assert [x["image_index_map"] for x in three["sources"]]==[[0,1],[2,3,4],[5,6,7,8]]
    assert json.loads(out3.read_bytes())["images"][-1]==third_data["images"][-1]
    assert [o["id"] for o in json.loads(out3.read_bytes())["objects"]]==[LEFT,RIGHT,"third-real-donor"]
    bare=deepcopy(left)
    bare.pop("images")
    for role in ROLES: bare["objects"][0].pop(role)
    from_bare=write(room/"plain UV0 base without image table.scene.json",bare)
    bare_out=room/"first image table inserted.scene.json"
    other=checked(compose(exe,from_bare,[donor],bare_out),bare_out)
    assert [s["image_index_map"] for s in other["sources"]]==[[],[0,1,2]]
    assert spans_in_array(strict_spans(bare_out)["objects"])[1]==spans_in_array(strict_spans(donor)["objects"])[0]

    no=room/"never publish.scene.json"
    failures={}
    duplicate=deepcopy(right)
    duplicate["objects"][0]["id"]=LEFT
    fail=write(room/"same ID.scene.json",duplicate)
    failures["id_collision"]=refused(compose(exe,before,[fail],no),"object_id_collision")
    failures["same_actual_input"]=refused(compose(exe,before,[before],no),"input_alias")
    hard=room/"another hardlink for base.scene.json"
    os.link(before,hard)
    failures["hard_alias"]=refused(compose(exe,before,[hard],no),"input_alias")
    sy=room/"linked donor.scene.json"
    sy.symlink_to(donor)
    failures["source_symlink"]=refused(compose(exe,before,[sy],no),"scene_input")
    pipe=room/"not a normal input.scene.json"
    os.mkfifo(pipe)
    failures["source_fifo"]=refused(compose(exe,before,[pipe],no),"scene_input")
    failures["extra_donors"]=refused(compose(exe,before,[donor,third,fail],no),"source_count")
    occupied=room/"preexisting.scene.json"
    occupied.write_bytes(b"never replace this")
    failures["preexisting_output"]=refused(compose(exe,before,[donor],occupied),"output_conflict")
    assert occupied.read_bytes()==b"never replace this"
    failures["alias_same_output_path"]=refused(compose(exe,before,[donor],before),"output_conflict")
    out_link=room/"dangling output.scene.json"
    out_link.symlink_to(room/"not created")
    failures["dangling_output_symlink"]=refused(compose(exe,before,[donor],out_link),"output_conflict")
    parent_link=room/"linked parent"
    parent_link.symlink_to(moved,target_is_directory=True)
    failures["output_parent_symlink"]=refused(compose(exe,before,[donor],parent_link/"blocked.scene.json"),"output_path")
    for label, fn, code in (
        ("MASK",lambda d:d["objects"][0]["base_color_texture"].update(alpha_cutoff=.5),"opaque_profile"),
        ("wrapper",lambda d:d["objects"][0].update(geometry={"kind":"modified","source":d["objects"][0]["geometry"],"modifiers":[]}),"geometry_profile"),
        ("external_image",lambda d:d["images"].__setitem__(0,"textures/my-image.png"),"embedded_profile"),
        ("unsupported_scene_field",lambda d:d.update(stock_athletic_top={}),"unsupported_scene"),
        ("bad_role_slot",lambda d:d["objects"][0]["normal_texture"].update(image=99),"opaque_profile"),
        ("bad_orphan_crc",lambda d:d["images"].append(b64(ADD_NORMAL[:-1]+bytes([ADD_NORMAL[-1]^1]))),"engine_refused"),
    ):
        bad=deepcopy(right)
        fn(bad)
        given=write(room/(label+".scene.json"),bad)
        failures[label]=refused(compose(exe,before,[given],no),code)
    ambiguous=room/"duplicate authored keys.scene.json"
    ambiguous.write_bytes(sources[donor].replace(b'"version": 1,',b'"version": 1, "version": 1,',1))
    failures["duplicate_json_fields"]=refused(compose(exe,before,[ambiguous],no),"invalid_json")
    many_left,many_right=fixture()
    many_left["images"]+= [b64(SHARED)]*6
    many_right["images"]+= [b64(SHARED)]*6
    big_a=write(room/"8 native slots.scene.json",many_left)
    big_b=write(room/"9 native slots.scene.json",many_right)
    failures["aggregate_slot_cap"]=refused(compose(exe,big_a,[big_b],no),"texture_budget")
    many_left,many_right=fixture()
    for doc in (many_left,many_right):
        row=base64.b64decode(doc["images"][0]); padded=row[:-12]+chunk(b"vpAg",b"A"*(400*1024))+row[-12:]
        doc["images"][0]=b64(padded)
    big_a=write(room/"400KiB native A.scene.json",many_left)
    big_b=write(room/"400KiB native B.scene.json",many_right)
    failures["aggregate_png_bytes_cap"]=refused(compose(exe,big_a,[big_b],no),"texture_budget")
    many_left,many_right=fixture()
    dense=(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",512,512,8,2,0,0,0))
           +chunk(b"IDAT",zlib.compress((b"\0"+bytes([120,130,230])*512)*512))+chunk(b"IEND",b""))
    for doc in (many_left,many_right): doc["images"]=[b64(dense)]*3
    big_a=write(room/"786k texels A.scene.json",many_left)
    big_b=write(room/"786k texels B.scene.json",many_right)
    failures["aggregate_texel_cap"]=refused(compose(exe,big_a,[big_b],no),"texture_budget")
    many_left,many_right=fixture()
    many_left["objects"]=[{**deepcopy(left["objects"][0]),"id":f"base-{n}"} for n in range(5)]
    many_right["objects"]=[{**deepcopy(right["objects"][0]),"id":f"donor-{n}"} for n in range(4)]
    big_a=write(room/"5 objects A.scene.json",many_left)
    big_b=write(room/"4 objects B.scene.json",many_right)
    failures["aggregate_object_cap"]=refused(compose(exe,big_a,[big_b],no),"object_budget")
    near_text_cap=room/"base saved text near 2 MiB.scene.json"
    near_text_cap.write_bytes(sources[before]+b" "*((2*1024*1024)-32-len(sources[before])))
    failures["combined_native_text_cap"]=refused(compose(exe,near_text_cap,[donor],no),"native_size_budget")
    assert not no.exists() and all(path.read_bytes()==data for path,data in sources.items())

    import compose_native_context as tool
    real_pub=tool.publish
    for label,path in (("base",before),("donor",donor)):
        original=sources[path]
        def later(payload,dest,verify):
            path.write_bytes(original+b" ")
            return real_pub(payload,dest,verify)
        with patch.object(tool,"publish",side_effect=later):
            try:
                tool.compose(exe,before,[donor],no)
                raise AssertionError("a changed source got published")
            except tool.FeedbackError as exc:
                assert exc.code=="source_changed",exc
        assert not no.exists() and path.read_bytes()==original+b" "
        path.write_bytes(original)
        failures["late_"+label]="source_changed"

    donor_replacement=room/"same donor bytes different inode.scene.json"
    donor_replacement.write_bytes(sources[donor])
    def swap_donor(payload,dest,verify):
        donor_replacement.replace(donor)
        return real_pub(payload,dest,verify)
    with patch.object(tool,"publish",side_effect=swap_donor):
        try:
            tool.compose(exe,before,[donor],no)
            raise AssertionError("a replacement input inode got published")
        except tool.FeedbackError as exc:
            assert exc.code=="source_changed",exc
    assert not no.exists() and donor.read_bytes()==sources[donor]
    failures["late_donor_same_bytes_inode_replacement"]="source_changed"

    def no_clobber(payload,dest,verify):
        def with_race():
            verify()
            no.write_bytes(b"another owner got here first")
        return real_pub(payload,dest,with_race)
    with patch.object(tool,"publish",side_effect=no_clobber):
        try:
            tool.compose(exe,before,[donor],no)
            raise AssertionError("older guard clobbered the late file")
        except tool.FeedbackError as exc:
            assert exc.code=="output_conflict",exc
    assert no.read_bytes()==b"another owner got here first"
    no.unlink()
    failures["late_output"]="output_conflict"

    exe_copy=room/"copy of real old engine"
    replacement=room/"same bytes different engine inode"
    shutil.copy2(exe,exe_copy)
    shutil.copy2(exe,replacement)
    def swap_executable(payload,dest,verify):
        replacement.replace(exe_copy)
        return real_pub(payload,dest,verify)
    with patch.object(tool,"publish",side_effect=swap_executable):
        try:
            tool.compose(exe_copy,before,[donor],no)
            raise AssertionError("new executable identity got accepted")
        except tool.FeedbackError as exc:
            assert exc.code=="engine_changed",exc
    assert not no.exists() and sha(exe_copy.read_bytes())==result["engine_sha256"]
    failures["late_engine_alias"]="engine_changed"

    real_export=tool.export
    live_exe=room/"real engine before path substitution"
    inert=room/"not an executable"
    shutil.copy2(exe,live_exe)
    inert.write_bytes(b"not an executable")
    old_inode=live_exe.stat().st_ino
    witnessed=[]
    def substitute_during_capture(pinned_exe,*bits):
        assert pinned_exe.startswith(f"/proc/{os.getpid()}/fd/") and Path(pinned_exe).stat().st_ino==old_inode
        if not witnessed:
            inert.replace(live_exe)
            assert live_exe.stat().st_ino!=old_inode
        actual=real_export(pinned_exe,*bits)
        witnessed.append(actual[1])
        return actual
    with patch.object(tool,"export",side_effect=substitute_during_capture):
        try:
            tool.compose(live_exe,before,[donor],no)
            raise AssertionError("a replaced engine selector got published")
        except tool.FeedbackError as exc:
            assert exc.code=="engine_changed",exc
    assert len(witnessed)==3 and not no.exists()
    failures["mid_capture_actual_descriptor_not_substitute"]="engine_changed"

    def altered_glb(*args):
        meshes,digest=real_export(*args)
        if Path(args[2]).name.startswith("composed"):
            first,*others=meshes
            first=replace(first,rows=bytes([first.rows[0]^1])+first.rows[1:])
            return (first,*others),digest
        return meshes,digest
    with patch.object(tool,"export",side_effect=altered_glb):
        try:
            tool.compose(exe,before,[donor],no)
            raise AssertionError("an inexact world partition got published")
        except tool.FeedbackError as exc:
            assert exc.code=="glb_partition_mismatch",exc
    assert not no.exists() and all(path.read_bytes()==data for path,data in sources.items())
    failures["actual_glb_partition_fault"]="glb_partition_mismatch"
    print(json.dumps({"ok":True,"engine_sha256":result["engine_sha256"],"two_sources_slot_maps":[[0,1],[2,3,4]],
                      "three_sources_slot_maps":[[0,1],[2,3,4],[5,6,7,8]],
                      "exact_world_p_n_uv_tangent_index_sha256":result["proof"]["actual_glb_geometry_sha256"],
                      "actual_standalone_cpu_rgb_sha256":sha(second),"raw_depth":result["unmeasured"]["raw_depth"],"refusals":failures},
                     ensure_ascii=False,sort_keys=True))


if __name__=="__main__":
    main()
