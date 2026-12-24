#!/usr/bin/env python3
"""Exercise the PNG edit receipt with real author, CPU render and static GLB commands."""
import argparse
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from unittest.mock import patch
import zlib

from reference_scene_png import decoded_reference_rgb

if not __debug__:
    raise RuntimeError("run without Python optimization")

SCRIPT = Path(__file__).with_name("verify_subject_base_color_png.py").resolve()
TARGET = "painted-panel"
CAMERA = {"eye":[0.0,0.0,0.0],"target":[0.0,0.0,-1.0],"fov_y_deg":75.0}
LIGHT = {"direction":[1.5,0.0,1.0],"color":[1.0,1.0,1.0],"intensity":3.0}
OLD_DATA = [40,190,130, 180,90,160, 40,130,180, 220,200,170]
NEW_DATA = [250,30,12,0, 20,45,205,230, 22,185,71,123, 130,10,168,255]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


def png(colors, channels, *, level=6):
    def chunk(tag, data):
        return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data))
    rows = b"".join(b"\0"+bytes(colors[n:n+2*channels]) for n in (0,2*channels))
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",2,2,8,2 if channels==3 else 6,0,0,0))
            +chunk(b"IDAT",zlib.compress(rows,level))+chunk(b"IEND",b""))


OLD = png(OLD_DATA,3)
NORMAL = png([128,128,255,158,100,232,90,158,240,178,140,231],3)
NEW = png(NEW_DATA,4)


def triangle(name, pts):
    return {"id":name,"position":[-0.0,0,0],
            "geometry":{"kind":"mesh","positions":pts,"normals":[[0,0,1]]*3,"indices":[0,1,2],
                        "uv":[[-0.0,0.875],[1.375,0.875],[0.5,-0.125]]},
            "material":{"base_color":[.875,.75,.625],"roughness":.75,"metallic":.125},
            "base_color_texture":{"image":0,"alpha_factor":.625}}


def scene(variant="visible"):
    target = triangle(TARGET,[[-1.60,-.55,-2.4],[-.65,-.50,-2.4],[-1.10,.60,-2.4]])
    if variant == "hidden":
        target = triangle(TARGET,[[-.7,-.65,-4.],[.7,-.65,-4.],[0.,.75,-4.]])
        other = triangle("cover",[[-1.10,-1.,-2.],[1.10,-1.,-2.],[0.,1.15,-2.]])
    elif variant == "offscreen":
        target = triangle(TARGET,[[2.52,-.48,-2.],[3.48,-.48,-2.],[3.,.48,-2.]])
        other = triangle("receiver",[[-3.2,-3.2,-4.],[3.2,-3.2,-4.],[0.,3.2,-4.]])
    elif variant == "overlap":
        other = triangle("behind",[[-1.88,-1.1,-4.],[-.55,-1.1,-4.],[-.55,1.1,-4.]])
    else:
        other = triangle("retained-panel",[[.50,-.65,-2.4],[1.55,-.65,-2.4],[1.05,.60,-2.4]])
    target["metallic_roughness_texture"] = {"image":0}
    target["normal_texture"] = {"image":1,"scale":.625,"tangents_f32le":b64(struct.pack("<12f",*([1.,-0.,0.,1.]*3)))}
    other["metallic_roughness_texture"] = {"image":1}
    return {"version":1,"camera":deepcopy(CAMERA),"light":deepcopy(LIGHT),
            "objects":[target,other],"images":[b64(OLD),b64(NORMAL)]}


def write(path, doc):
    path.write_bytes((json.dumps(doc,ensure_ascii=False,indent=2).replace("\n","\r\n")+"\r\n").encode())
    return path


def actual(exe, *args):
    result = subprocess.run([exe,*args],capture_output=True,timeout=20,check=False)
    assert result.returncode==0 and not result.stderr,(result.args,result.stdout,result.stderr)
    receipt=json.loads(result.stdout)
    assert receipt["ok"] is True
    return receipt


def pair(exe, room, label, *, shape="visible", tweak=None, approval=NEW):
    folder = room / label
    folder.mkdir()
    doc = scene(shape)
    if tweak:
        tweak(doc)
    before = write(folder/"до.scene.json", doc)
    art = folder/"approval.png"
    art.write_bytes(approval)
    after = folder/"после.scene.json"
    stamp = actual(exe,"texture-base-color","--scene",before,"--object",TARGET,"--png",art,"--out",after)
    return before, after, art, stamp


def invoke(exe, before, after, approval, *, name=TARGET, extra=()):
    return subprocess.run([sys.executable,"-E","-B",SCRIPT,"--engine",exe,"--before",before,
                           "--candidate",after,"--object",name,"--png",approval,*extra],
                          capture_output=True,timeout=45,check=False)


def checked(result, operation=None):
    assert result.returncode==0 and not result.stderr,(result.args,result.stdout,result.stderr)
    doc=json.loads(result.stdout)
    assert doc["ok"] is True and doc["status"]=="verified_edit" and doc["publication"] is None
    assert doc["authored_edit_verified"] and doc["unchanged_native_fields_exact"]
    assert doc["actual_glb"]["geometry_and_control_partition_exact"]
    assert doc["actual_glb"]["per_mesh_material_and_embedded_roles_match_native"]
    if operation is not None:
        assert doc["transition"]["disposition"]==operation
    return doc


def refused(result, status, code):
    assert result.returncode=={"wrong_edit":2,"inconclusive":3}[status] and not result.stdout,(result.args,result.stdout,result.stderr)
    doc=json.loads(result.stderr)
    assert not doc["ok"] and doc["status"]==status and doc["code"]==code and doc["publication"] is None,doc
    return doc


def image(exe, src, out):
    actual(exe,"render","--scene",src,"--backend","cpu","--width","160","--height","120","--out",out)
    return decoded_reference_rgb(out.read_bytes(),160,120)[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    opts=parser.parse_args()
    exe=opts.engine.resolve(strict=True)
    room=opts.work.resolve()
    room.mkdir()
    before, initial_after, initial_approval, written = pair(exe,room,"shared")
    assert written["disposition"]=="appended" and written["image"]==2 and written["embedded_bytes"]==len(NEW)
    moved=room/"копия с пробелами"
    moved.mkdir()
    after=initial_after.rename(moved/"новый проект.scene.json")
    approval=initial_approval.rename(moved/"одобренный образец.png")
    assert not initial_after.exists() and not initial_approval.exists()
    saved={p:p.read_bytes() for p in (before,after,approval)}
    names=set(room.rglob("*"))
    result=checked(invoke(exe,before,after,approval),"appended")  # First frozen red is the missing receipt route.
    assert set(room.rglob("*"))==names and all(p.read_bytes()==raw for p,raw in saved.items())
    t=result["transition"]
    assert (t["before_image"],t["candidate_image"],t["approved_png_sha256"])==(0,2,sha(NEW))
    assert t["old_slot_other_users"]==[{"object":TARGET,"role":"metallic_roughness_texture"},
                                        {"object":"retained-panel","role":"base_color_texture"}]
    assert result["actual_glb"]["geometry_sha256"] and result["unmeasured"]["depth"] is None
    e=result["evidence"]
    assert (e["actual_full_rgb_changed_pixels"],e["jointly_certified_target_rgb_changed_pixels"],
            e["unattributed_full_rgb_changed_pixels"])==(567,567,0),e
    assert len(e["changed_witnesses"])==8 and all(w["before_rgb8"]!=w["after_rgb8"] for w in e["changed_witnesses"])
    original_candidate=json.loads(saved[after])
    target, keeper=original_candidate["objects"]
    assert target["base_color_texture"]=={"image":2,"alpha_factor":.625}
    assert target["metallic_roughness_texture"]["image"]==keeper["base_color_texture"]["image"]==0
    assert target["normal_texture"]["image"]==keeper["metallic_roughness_texture"]["image"]==1
    assert [base64.b64decode(im) for im in original_candidate["images"]]==[OLD,NORMAL,NEW]

    positives={"appended":e["jointly_certified_target_rgb_changed_pixels"]}
    variants={
        "reused":lambda data:data["images"].extend([b64(NEW),b64(NEW)]),
        "replaced":lambda data:(data["objects"][0]["metallic_roughness_texture"].update(image=1),
                                 data["objects"][1]["base_color_texture"].update(image=1)),
        "single_scene":lambda data:data["objects"].pop(),
    }
    cases={}
    for variant,fn in variants.items():
        a,b,p,made=pair(exe,room,variant,tweak=fn)
        how="appended" if variant=="single_scene" else variant
        assert made["disposition"]==how
        proof=checked(invoke(exe,a,b,p),how)
        positives[variant]=proof["evidence"]["jointly_certified_target_rgb_changed_pixels"]
        if variant=="reused":
            dup=json.loads(b.read_bytes())
            dup["objects"][0]["base_color_texture"]["image"]=3
            c=write(room/"same bytes in wrong duplicate slot.scene.json",dup)
            cases["wrong_duplicate_slot"]=refused(invoke(exe,a,c,p),"wrong_edit","selected_slot_mismatch")["code"]

    def translated_quad(data):
        selected=data["objects"][0]
        selected["position"]=[.125,-.125,-.25]
        selected["geometry"].update(positions=[[-1.60,-.55,-2.4],[-.65,-.55,-2.4],[-.65,.60,-2.4],[-1.6,.6,-2.4]],
                                    normals=[[0.,0.,1.]]*4,uv=[[-0.0,1.],[1.,1.],[1.,0.],[-0.0,0.]],indices=[0,1,2,0,2,3])
        selected["normal_texture"]["tangents_f32le"]=b64(struct.pack("<16f",*([1.,-0.,0.,1.]*4)))
        retained=data["objects"][1]
        del retained["base_color_texture"],retained["metallic_roughness_texture"]

    rgb_approval=png([200,15,12,23,56,171,66,201,100,124,13,212],3)
    a,b,p,made=pair(exe,room,"translated quad with untextured UV0 context",tweak=translated_quad,approval=rgb_approval)
    quad=checked(invoke(exe,a,b,p),"appended")
    assert made["width"]==2 and quad["transition"]["approved_png_channels"]==3
    assert quad["transition"]["old_slot_other_users"]==[{"object":TARGET,"role":"metallic_roughness_texture"}]
    positives["translated_quad_rgb_with_untextured_context"]=quad["evidence"]["jointly_certified_target_rgb_changed_pixels"]

    normalized=write(room/"other layout.scene.json",original_candidate)
    assert normalized.read_bytes()!=saved[after]
    assert checked(invoke(exe,before,normalized,approval),"appended")["evidence"]==e
    authored_precise=room/"author used more decimals.scene.json"
    long=saved[before].replace(b'"fov_y_deg": 75.0',b'"fov_y_deg": 75.0000000001234',1)
    long=long.replace(b'"roughness": 0.75',b'"roughness": 0.7500000000123',1)
    long=long.replace(b'            -1.6,',b'            -1.6000000000123,',1)
    assert long!=saved[before]
    authored_precise.write_bytes(long)
    compact=room/"real authored precision normalization.scene.json"
    actual(exe,"texture-base-color","--scene",authored_precise,"--object",TARGET,"--png",approval,"--out",compact)
    precise=checked(invoke(exe,authored_precise,compact,approval),"appended")
    assert precise["evidence"]==e and precise["native_numeric_reencoding_inspected"] is True
    positives["real_native_numeric_reencoding"]=e["jointly_certified_target_rgb_changed_pixels"]
    rgba_variant=png(NEW_DATA,4,level=0)
    assert rgba_variant!=NEW
    wrong_encoding=deepcopy(original_candidate)
    wrong_encoding["images"][2]=b64(rgba_variant)
    p=write(room/"identical pixels unapproved encoding.scene.json",wrong_encoding)
    assert image(exe,after,room/"approved.png")==image(exe,p,room/"unapproved variant.png")
    cases["same_rgb_wrong_exact_png"]=refused(invoke(exe,before,p,approval),"wrong_edit","target_png_mismatch")["code"]
    for label, fn in (
        ("color_factor",lambda d:d["objects"][0]["material"].update(base_color=[.3,.7,.1])),
        ("opaque_alpha_factor",lambda d:d["objects"][0]["base_color_texture"].update(alpha_factor=.25)),
        ("other_owner",lambda d:d["objects"][1]["base_color_texture"].update(image=2)),
        ("normal_scale",lambda d:d["objects"][0]["normal_texture"].update(scale=.125)),
        ("mr_slot",lambda d:d["objects"][0]["metallic_roughness_texture"].update(image=1)),
        ("authored_tangent",lambda d:d["objects"][0]["normal_texture"].update(
            tangents_f32le=b64(struct.pack("<12f",*([1.,0.,0.,1.]*3))))),
        ("changed_uv",lambda d:d["objects"][0]["geometry"]["uv"][1].__setitem__(0,1.5)),
        ("removed_uv_signed_zero",lambda d:d["objects"][0]["geometry"]["uv"][0].__setitem__(0,0.0)),
        ("changed_geometry",lambda d:d["objects"][0]["geometry"]["positions"][0].__setitem__(0,-1.75)),
        ("changed_light",lambda d:d["light"].update(intensity=3.25)),
        ("changed_camera",lambda d:d["camera"].update(fov_y_deg=74.)),
    ):
        bad=deepcopy(original_candidate)
        fn(bad)
        src=write(room/(label+".scene.json"),bad)
        if label=="normal_scale":
            assert image(exe,src,room/"normal scale wrong.png")!=image(exe,after,room/"positive again.png")
        cases[label]=refused(invoke(exe,before,src,approval),"wrong_edit","non_target_fields_changed")["code"]
    other_payload=deepcopy(original_candidate)
    other_payload["images"][1]=b64(png([128,128,255]*4,3))
    src=write(room/"overwrote normal payload.scene.json",other_payload)
    cases["overwrote_other_slot"]=refused(invoke(exe,before,src,approval),"wrong_edit","image_table_changed")["code"]
    case=deepcopy(original_candidate)
    case["objects"][0]["base_color_texture"]["alpha_cutoff"]=.5
    src=write(room/"not opaque.scene.json",case)
    cases["candidate_mask"]=refused(invoke(exe,before,src,approval),"wrong_edit","candidate_outside_profile")["code"]
    src=room/"duplicate scene key.scene.json"
    src.write_bytes(saved[after].replace(b'"version":1,',b'"version":1,"version":1,',1))
    assert src.read_bytes()!=saved[after]
    cases["duplicate_key"]=refused(invoke(exe,before,src,approval),"wrong_edit","candidate_outside_profile")["code"]
    a,b,p,made=pair(exe,room,"same selected PNG",approval=OLD)
    assert made["disposition"]=="unchanged"
    cases["byte_noop"]=refused(invoke(exe,a,b,p),"wrong_edit","png_bytes_noop")["code"]
    alpha_only=png([v for n,v in enumerate(OLD_DATA) for v in ([v,0] if n%3==2 else [v])],4)
    a,b,p,made=pair(exe,room,"opaque alpha only",approval=alpha_only)
    alpha=refused(invoke(exe,a,b,p),"inconclusive","insufficient_target_rgb_change")
    assert alpha["authored_edit_verified"] and alpha["evidence"]["actual_full_rgb_changed_pixels"]==0
    cases["opaque_alpha_only"]=alpha["code"]
    for shape in ("hidden","offscreen","overlap"):
        a,b,p,_=pair(exe,room,shape,shape=shape)
        code="unattributed_rgb_changes" if shape=="overlap" else "target_not_certified_both"
        on=refused(invoke(exe,a,b,p),"inconclusive",code)
        assert on["authored_edit_verified"]
        if shape=="offscreen":
            assert on["evidence"]["controls"]["before"]["full_without_impact_pixels"]>0
            assert on["evidence"]["jointly_certified_target_rgb_changed_pixels"]==0
        if shape=="overlap":
            assert on["evidence"]["jointly_certified_target_rgb_changed_pixels"]>=16
        cases[shape]=on["code"]

    invalid=bytearray(NEW)
    invalid[-1]^=1                                # Valid shape; CRC fails actual engine.
    p=room/"malformed approved.png"
    p.write_bytes(invalid)
    bad=deepcopy(original_candidate)
    bad["images"][2]=b64(invalid)
    c=write(room/"malformed approved embed.scene.json",bad)
    cases["malformed_approved_png"]=refused(invoke(exe,before,c,p),"inconclusive","engine_refused")["code"]
    alias=room/"not an ordinary input.png"
    alias.symlink_to(approval)
    cases["approval_symlink"]=refused(invoke(exe,before,after,alias),"inconclusive","approved_input")["code"]
    out=room/"never publish.scene.json"
    bad=invoke(exe,before,after,approval,extra=("--out",out))
    assert bad.returncode==2 and not bad.stdout and not out.exists()

    import verify_subject_base_color_png as tool
    real_joint=tool.joint_difference
    for label,path in (("before",before),("candidate",after),("approval",approval)):
        raw=saved[path]
        def late(*args):
            path.write_bytes(raw+b" ")
            return real_joint(*args)
        with patch.object(tool,"joint_difference",side_effect=late):
            try:
                tool.diagnose(exe,before,after,TARGET,approval)
                raise AssertionError("late changed input yielded an acceptance")
            except tool.FeedbackError as exc:
                assert exc.code=="source_changed",exc
        assert path.read_bytes()==raw+b" " and not out.exists()
        path.write_bytes(raw)
        cases[f"late_{label}"]="source_changed"

    real_reply=tool.engine_reply
    witnessed=[False]
    def corrupt_export(exe,work,command,*args):
        r=real_reply(exe,work,command,*args)
        if command=="export" and not witnessed[0]:
            witnessed[0]=True
            p=Path(args[-1])
            x=bytearray(p.read_bytes())
            n=struct.unpack_from("<I",x,12)[0]
            # Canonical first interleaved record's U sign bit; counts and file byte length remain exact.
            x[28+n+27]^=128
            p.write_bytes(x)
        return r
    with patch.object(tool,"engine_reply",side_effect=corrupt_export):
        try:
            tool.diagnose(exe,before,after,TARGET,approval)
            raise AssertionError("a damaged actual GLB UV row yielded acceptance")
        except tool.FeedbackError as err:
            assert err.code in ("glb_native_geometry_mismatch","glb_control_partition"),err
    assert witnessed[0]
    cases["glb_late_uv_fault"]="rejected"

    witnessed=[False]
    def corrupt_role(exe,work,command,*args):
        r=real_reply(exe,work,command,*args)
        if command=="export" and not witnessed[0]:
            witnessed[0]=True
            p=Path(args[-1])
            x=p.read_bytes()
            old=b'"metallicRoughnessTexture":{"index":0,"texCoord":0}'
            new=b'"metallicRoughnessTexture":{"index":1,"texCoord":0}'
            assert old in x and len(old)==len(new)
            p.write_bytes(x.replace(old,new,1))
        return r
    with patch.object(tool,"engine_reply",side_effect=corrupt_role):
        try:
            tool.diagnose(exe,before,after,TARGET,approval)
            raise AssertionError("swapping actual GLB MR ownership passed PNG replacement QA")
        except tool.FeedbackError as err:
            assert err.code=="glb_witness",err
    assert witnessed[0]
    cases["glb_wrong_mr_role_fault"]="rejected"

    # Candidate renders as a standalone project even without any loose PNG.
    moved_approval=approval.rename(room/"detached approval archival.png")
    reopened=image(exe,after,room/"no loose PNG beside project.png")
    assert sha(reopened)==e["controls"]["after"]["rgb_sha256"]["full"]
    assert before.read_bytes()==saved[before] and after.read_bytes()==saved[after]
    assert moved_approval.read_bytes()==saved[approval] and not approval.exists()
    print(json.dumps({"ok":True,"positives":positives,"controls":cases,"edited_target_pixels":e["jointly_certified_target_rgb_changed_pixels"],
                      "glb_geometry_sha256":result["actual_glb"]["geometry_sha256"],"candidate_standalone_rgb_sha256":sha(reopened),
                      "approved_png_sha256":sha(NEW),"engine_sha256":result["engine_sha256"]},sort_keys=True))


if __name__=="__main__":
    main()
