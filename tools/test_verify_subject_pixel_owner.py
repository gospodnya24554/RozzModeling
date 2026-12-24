#!/usr/bin/env python3
"""Real committed CPU owner, independent overlap controls and receipt fault tests."""
import argparse
import base64
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

if not __debug__:
    raise RuntimeError("run without Python optimization")

SCRIPT=Path(__file__).with_name("verify_subject_pixel_owner.py").resolve()
TARGET="выбранная-грань"
BACK="far-blue"
COVER="near-cover"
PIXELS=((65,65),(95,65),(5,8))
F=60/math.tan(math.radians(37.5))
CAMERA={"eye":[0.,0.,0.],"target":[0.,0.,-1.],"fov_y_deg":75.0}
LIGHT={"direction":[1.5,0,1.],"color":[1.,1.,1.],"intensity":3.}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def panel(name,depth,screen,rgb):
    world=[[(x-80)*depth/F,(60-y)*depth/F,-depth] for x,y in screen]
    return {"id":name,"position":[0,0,0],"geometry":{"kind":"mesh","positions":world,"normals":[[0,0,1]]*3,"indices":[0,1,2]},
            "material":{"base_color":rgb,"roughness":.75,"metallic":0}}


def scene():
    return {"version":1,"camera":deepcopy(CAMERA),"light":deepcopy(LIGHT),"objects":[
        panel(BACK,4.5,[(30,89),(129,89),(82,24)],[.05,.08,.82]),
        panel(TARGET,3.0,[(40,84),(118,84),(82,29)],[.02,.72,.06]),
        panel(COVER,2.0,[(82,81),(113,81),(100,48)],[.88,.03,.015]),
    ]}


def write(path,doc):
    path.write_bytes((json.dumps(doc,ensure_ascii=False,indent=2).replace("\n","\r\n")+"\r\n").encode())
    return path


def call(exe,path,pixels=PIXELS,*,name=TARGET,extra=()):
    args=[]
    for px in pixels:
        args.extend(["--pixel",px if isinstance(px,str) else f"{px[0]},{px[1]}"])
    return subprocess.run([sys.executable,"-E","-B",SCRIPT,"--engine",exe,"--scene",path,"--object",name,*args,*extra],
                          capture_output=True,timeout=45,check=False)


def checked(proc):
    assert proc.returncode==0 and not proc.stderr,(proc.args,proc.stdout,proc.stderr)
    result=json.loads(proc.stdout)
    assert result["ok"] and result["status"]=="verified_samples" and result["publication"] is None
    assert result["dimensions"]==[160,120] and result["committed_frame"]["revision"]==0
    assert result["committed_frame"]["decoded_rgb_sha256"]==result["committed_frame"]["ordinary_decoded_rgb_sha256"]
    assert result["committed_frame"]["lease_closed"] and "preview_receipt" not in result["committed_frame"]
    assert result["geometry"]["full_per_owner_partition_exact"] and len(result["geometry"]["owner_ply_sha256"])>=2
    assert all(v is None for v in result["unmeasured"].values())
    return result


def rejected(proc,reason):
    assert proc.returncode==3 and not proc.stdout,(proc.args,proc.stdout,proc.stderr)
    result=json.loads(proc.stderr)
    assert not result["ok"] and result["status"]=="inconclusive" and result["code"]==reason,result
    assert result["publication"] is None and "samples" not in result
    return result["code"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    args=parser.parse_args()
    exe=args.engine.resolve(strict=True)
    place=args.work.resolve()
    place.mkdir()
    src=write(place/"точные пиксели.scene.json",scene())
    original=src.read_bytes()
    inventory=set(place.iterdir())
    result=checked(call(exe,src))                              # Frozen red lacks the integrated receipt.
    assert result["source_sha256"]==sha(original) and set(place.iterdir())==inventory and src.read_bytes()==original
    assert result["committed_frame"]["decoded_rgb_sha256"]=="30d9236921ce85b5fc0e36bff0707b3d9de08865bdfaf9b2e568b438f767e2e3"
    found=result["samples"]
    assert tuple(tuple(s["pixel_xy"]) for s in found)==PIXELS
    assert [(s["status"],s["owner_id"],s["view_z_m"],s["rgb8"]) for s in found]==[
        ("named_owner",TARGET,3.,[46,210,83]),("other_owner",COVER,2.,[217,63,57]),("no_opaque_surface",None,None,[174,206,226])]
    for sample,z in zip(found[:2],(3.,2.),strict=True):
        x,y=sample["pixel_xy"]
        expected=[(x+.5-80)*z/F,(60-y-.5)*z/F,-z]
        assert math.dist(sample["world_point_m"],expected)<8e-6 and sample["triangle_index"]==0
        assert sample["vertex_indices"]==[0,1,2] and min(sample["perspective_barycentric"])>.05
    assert found[0]["named_subject_behind_owner"] is None and found[0]["stable_ray_intersection_count"]==2
    behind=found[1]["named_subject_behind_owner"]
    assert behind["object"]==TARGET and abs(behind["independent_view_z_m"]-3.)<1e-6
    assert behind["independent_view_z_interval_m"][0]>found[1]["independent_view_z_interval_m"][1]
    assert found[2]["world_point_m"] is None and found[2]["named_subject_behind_owner"] is None
    alternate=checked(call(exe,src,((121,83),)))["samples"][0]
    assert alternate["owner_id"]==BACK and alternate["status"]=="other_owner" and alternate["named_subject_behind_owner"] is None
    renamed_subject=checked(call(exe,src,PIXELS[:2],name=COVER))["samples"]
    assert [(s["status"],s["owner_id"]) for s in renamed_subject]==[("other_owner",TARGET),("named_owner",COVER)]
    assert checked(call(exe,src,(PIXELS[2],)))["samples"][0]["status"]=="no_opaque_surface"

    identical=scene()
    identical["light"]["intensity"]=0.0
    identical["objects"][2]["material"]=deepcopy(identical["objects"][1]["material"])
    identical["objects"][2]["material"]["base_color"]=[.021,.72,.062]  # Match this sampled RGB despite different depth.
    one=write(place/"same color but foreground cover.scene.json",identical)
    identical["objects"].pop()
    two=write(place/"same color but target foreground.scene.json",identical)
    samples=[checked(call(exe,p,(PIXELS[1],)))["samples"][0] for p in (one,two)]
    assert [s["owner_id"] for s in samples]==[COVER,TARGET] and samples[0]["rgb8"]==samples[1]["rgb8"],samples

    shifted=scene()
    shifted["objects"][2]={"id":COVER,"position":[.25,-.1,-2.],"geometry":{"kind":"box","size":[.5,.4,.2]},
                          "material":shifted["objects"][2]["material"]}
    box=write(place/"box occluder.scene.json",shifted)
    box_result=checked(call(exe,box,((94,64),)))["samples"][0]
    assert box_result["owner_id"]==COVER and abs(box_result["view_z_m"]-1.9)<1e-6 and box_result["named_subject_behind_owner"]

    # A translated/oblique real camera plus a depth-varying authored triangle.
    # The independent perspective expectation is deliberately not affine screen weights.
    oblique=scene()
    optical_depths=(2.5,3.8,3.2)
    front_xy=((40,84),(118,84),(82,29))
    oblique["objects"][1]["geometry"]["positions"]=[[(x-80)*z/F,(60-y)*z/F,-z]
                                                          for (x,y),z in zip(front_xy,optical_depths,strict=True)]
    def cross(a,b):
        x,y,z=a; r,s,t=b
        return (y*t-z*s,z*r-x*t,x*s-y*r)
    def unit(v):
        n=math.hypot(*v)
        return tuple(v/n for v in v)
    eye=(.3,-.25,1.1)
    forward=unit((-.3,-.1,-.9))
    right=unit(cross(forward,(0.,1.,0.)))
    up=cross(right,forward)
    oblique["camera"]["eye"]=list(eye)
    oblique["camera"]["target"]=[a+b for a,b in zip(eye,forward,strict=True)]
    for obj in oblique["objects"]:
        geom=obj["geometry"]
        geom["positions"]=[[a+x*b+y*c-z*d for a,b,c,d in zip(eye,right,up,forward,strict=True)]
                           for x,y,z in geom["positions"]]
        geom["normals"]=[[-v for v in forward]]*3
    tilted=write(place/"perspective slant in oblique authored view.scene.json",oblique)
    actual=checked(call(exe,tilted,(PIXELS[0],)))["samples"][0]
    sx,sy=(v+.5 for v in PIXELS[0])
    edges=[(a[0]-sx)*(b[1]-sy)-(a[1]-sy)*(b[0]-sx) for a,b in
           ((front_xy[1],front_xy[2]),(front_xy[2],front_xy[0]),(front_xy[0],front_xy[1]))]
    t=[e/z for e,z in zip(edges,optical_depths,strict=True)]
    expected=[w/sum(t) for w in t]
    assert actual["owner_id"]==TARGET and abs(actual["view_z_m"]-sum(edges)/sum(t))<1e-5
    assert max(abs(a-b) for a,b in zip(actual["perspective_barycentric"],expected,strict=True))<2e-6
    assert max(abs(w-e/sum(edges)) for w,e in zip(expected,edges,strict=True))>.05

    errors={}
    tied=scene()
    tied["objects"][0]["geometry"]=deepcopy(tied["objects"][1]["geometry"])
    tie=write(place/"exact depth tie.scene.json",tied)
    errors["depth_tie"]=rejected(call(exe,tie,(PIXELS[0],)),"ambiguous_depth_order")
    edges=scene()
    edges["objects"][2]=panel(COVER,2.,[(82,80.5),(113,80.5),(100,48)],[.88,.03,.015])
    edge=write(place/"sample at silhouette.scene.json",edges)
    errors["edge_sample"]=rejected(call(exe,edge,((95,80),)),"ambiguous_sample_edge")
    near=scene()
    near["objects"][2]["geometry"]["positions"][0][2]=-.03
    shallow=write(place/"near plane uncertainty.scene.json",near)
    errors["near_camera"]=rejected(call(exe,shallow,(PIXELS[0],)),"camera_projection_scope")
    errors["wrong_named_subject"]=rejected(call(exe,src,name="not-in-scene"),"unknown_subject")
    errors["duplicates"]=rejected(call(exe,src,(PIXELS[0],PIXELS[0])),"sample_budget")
    errors["extra_pixels"]=rejected(call(exe,src,(*PIXELS,(30,10))),"sample_budget")
    errors["out_of_frame"]=rejected(call(exe,src,((160,30),)),"invalid_pixel")
    errors["fractional_pixel"]=rejected(call(exe,src,("1.5,3",)),"invalid_pixel")
    out=place/"must not publish.scene.json"
    bad=call(exe,src,extra=("--out",out))
    assert bad.returncode==2 and not bad.stdout and not out.exists()
    link=place/"aliased.scene.json"
    link.symlink_to(src)
    errors["symlink"]=rejected(call(exe,link),"scene_input")
    ambiguous=place/"duplicate keys.scene.json"
    ambiguous.write_bytes(original.replace(b'"version": 1,',b'"version": 1, "version": 1,',1))
    assert ambiguous.read_bytes()!=original
    errors["duplicate_json"]=rejected(call(exe,ambiguous),"invalid_scene")

    import verify_subject_pixel_owner as tool
    for label,cutoff in (("opaque_embedded",None),("MASK",.5)):
        blocked=scene()
        blocked["images"]=[base64.b64encode(bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c63f8a0318d0100056901afa18c14e70000000049454e44ae426082"
        )).decode()]
        obj=blocked["objects"][2]
        obj["geometry"]["uv"]=[[0.,0.],[1.,0.],[0.,1.]]
        obj["base_color_texture"]={"image":0,"alpha_factor":1.}
        if cutoff is not None:
            obj["base_color_texture"]["alpha_cutoff"]=cutoff
        not_admitted=write(place/(label+".scene.json"),blocked)
        errors[label]=rejected(call(exe,not_admitted,(PIXELS[1],)),"unsupported_scene")
        with tool.local_rpc(str(exe),place,not_admitted) as ask:
            new,_=ask("scene_open",{})
            sid=new["scene_id"]
            # Even exact native textures are outside the committed owner's real scope.
            try:
                ask("scene_preview",tool.preview_args(sid))
                raise AssertionError("native pick unexpectedly accepted texture")
            except tool.FeedbackError as err:
                assert err.code=="pick_scope",err
            ask("scene_close",{"scene_id":sid})

    real_frame=tool.committed_frame
    def stale(ask,sid,project,ordinary):
        old=real_frame(ask,sid,project,ordinary)
        new,img=ask("scene_preview",tool.preview_args(sid))
        assert new["revision"]==0 and new["preview_receipt"]!=old.token and img==old.png
        return old
    def bad_png(ask,sid,project,ordinary):
        def flip(name,arguments):
            r,png=ask(name,arguments)
            assert name=="scene_preview" and png
            return r,png[:-1]+bytes([png[-1]^1])
        return real_frame(flip,sid,project,ordinary)
    real_render=tool.render
    def other_ordinary(exe,work,path,counts):
        d=json.loads(path.read_bytes())
        d["camera"]["fov_y_deg"]=80.
        changed=write(work/"other-authored-view.scene.json",d)
        return real_render(exe,work,changed,counts)
    real_read=tool.read_hit
    def bad_revision(ask,frame,px):
        def wrong(name,arguments):
            return ask(name,{**arguments,"expected_revision":1})
        return real_read(wrong,frame,px)
    def wrong_pixel(ask,frame,px):
        p=real_read(ask,frame,px)
        p["pixel"]=[px[0]+1,px[1]]
        return p
    def fabricated_miss(ask,frame,px):
        p=real_read(ask,frame,px)
        assert p["hit"] is not None
        p["hit"]=None
        return p
    real_export=tool.export
    def broken_partition(exe,work,path,counts):
        p=real_export(exe,work,path,counts)
        return replace(p,p_n_rows=bytes([p.p_n_rows[0]^1])+p.p_n_rows[1:]) if path.name.startswith("owner-1") else p
    real_corrob=tool.corroborate_sample
    def changed_source(*bits):
        v=real_corrob(*bits)
        src.write_bytes(original+b" ")
        return v
    for attribute,fault,code in (("committed_frame",stale,"stale_preview"),("read_hit",bad_revision,"revision_conflict"),
                                 ("committed_frame",bad_png,"committed_png_invalid"),("render",other_ordinary,"committed_rgb_mismatch"),
                                 ("read_hit",wrong_pixel,"sample_receipt_mismatch"),
                                 ("read_hit",fabricated_miss,"depth_disagreement"),("export",broken_partition,"partition_unproven"),
                                 ("corroborate_sample",changed_source,"source_changed")):
        with patch.object(tool,attribute,side_effect=fault):
            try:
                tool.diagnose(exe,src,TARGET,(PIXELS[0],))
                raise AssertionError("actual evidence fault unexpectedly accepted: "+code)
            except tool.FeedbackError as err:
                assert err.code==code,err
        errors[code]=code
    assert src.read_bytes()==original+b" " and not out.exists()
    src.write_bytes(original)
    with tool.local_rpc(str(exe),place,src) as ask:
        try:
            ask("scene_apply",{})
            raise AssertionError("local evidence transport sent a write request")
        except tool.FeedbackError as exc:
            assert exc.code=="mcp_read_only",exc
        opened,_=ask("scene_open",{})
        assert opened["revision"]==0
        ask("scene_close",{"scene_id":opened["scene_id"]})
    errors["read_only_transport"]="mcp_read_only"

    print(json.dumps({"ok":True,"engine_sha256":result["engine_sha256"],"source_sha256":result["source_sha256"],
                      "committed_and_ordinary_rgb_sha256":result["committed_frame"]["decoded_rgb_sha256"],
                      "exact_full_ply_sha256":result["geometry"]["full_ply_sha256"],
                      "named_occlusion_at_only_sample_px":found[1]["pixel_xy"],
                      "sample_owners":[s["owner_id"] for s in found],"sample_depth_from_hit_m":[s["view_z_m"] for s in found],
                      "same_rgb_different_actual_owners":{"rgb8":samples[0]["rgb8"],"owners":[s["owner_id"] for s in samples]},
                      "box_front_depth_from_hit_m":box_result["view_z_m"],"oblique_perspective_hit_depth_m":actual["view_z_m"],
                      "refusals":errors},ensure_ascii=False,sort_keys=True))


if __name__=="__main__":
    main()
