#!/usr/bin/env python3
"""Read-only acceptance of one exact native translation and one corresponding visible sample."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
import sys
import tempfile
import time

from camera_feedback import CHILD_TIMEOUT, HEIGHT, WIDTH, FeedbackError, dot, engine_reply, read_local, require, sha, sub
from capture_cli_process import CaptureError, EXE_LIMIT, OUTPUT_LIMIT, capture_child, fingerprint, require_unchanged
from subject_feedback import Scene, VTX, counts_for, engine_metadata, render
from verify_subject_base_color_png import GLB_CORE, f32, glb_document, same, strict_json, vector, words
from verify_subject_pixel_owner import (
    DEPTH_GAP, SCENE_BYTES, committed_frame, corroborate_sample, geometry, initial_state, local_rpc,
    pixels_input, preview_args, read_hit,
)
from verify_subject_tint import Once


SCHEMA="rozz-object-translation-acceptance-v1"
GLB_LIMIT=64*1024
SECONDS=45
PIXEL_FRACTION_GUARD=.025
MATCH_RADIUS=.80
MIN_SCREEN_SHIFT=1.0
VERIFICATION={"authored_translation_verified":False,"generated_placement_verified":False,"visual_translation_verified":False}


class EditError(FeedbackError):
    def __init__(self,status,code,message,**facts):
        super().__init__(code,message)
        self.status,self.facts=status,facts


def approved(raw):
    try:
        require(type(raw) is str and 0<len(raw)<=180 and raw.isascii(),"invalid_approved_position","invalid position token")
        parsed=strict_json(b'{"xyz":['+raw.encode("ascii")+b']}',"approved position")
        require(parsed.keys()=={"xyz"} and vector(parsed["xyz"],3,-128,128),"invalid_approved_position","invalid position token")
        return parsed["xyz"]
    except (ValueError,RecursionError,ArithmeticError) as exc:
        raise EditError("wrong_edit","invalid_approved_position","expected three finite bounded JSON decimals as absolute X,Y,Z metres") from exc


def canonical(doc):
    """Only normalize optional empty fields of the admitted scalar profile."""
    result=dict(doc)
    if result.get("images")==[]:
        result.pop("images")
    result["objects"]=[]
    for incoming in doc["objects"]:
        obj=dict(incoming)
        mesh=dict(obj["geometry"])
        if mesh.get("uv")==[]:
            mesh.pop("uv")
        obj["geometry"]=mesh
        result["objects"].append(obj)
    return result


def native(raw, name, candidate=False):
    try:
        scope=Scene(raw,name)
        doc=canonical(strict_json(raw,"native scene"))
        objects=doc["objects"]
        require(all(vector(o["position"],3,-128,128) for o in objects),"object_position_scope",
                "object positions must be finite metres within the small bounded scene profile")
        target=objects[scope.target]
        require(target["geometry"]["kind"]=="mesh" and all(vector(p,3,-128,128) for p in target["geometry"]["positions"])
                and all(vector(n,3,-1,1) for n in target["geometry"]["normals"]),"target_profile",
                "the named movable object must be one direct authored triangle with unit normals admitted by the engine")
        return scope,doc
    except (ValueError,RecursionError,ArithmeticError) as exc:
        if candidate:
            raise EditError("wrong_edit","candidate_outside_profile","candidate is not the same bounded native static profile") from exc
        if isinstance(exc,FeedbackError):
            raise
        raise FeedbackError("invalid_scene","ambiguous or invalid input scene") from exc


def word_hex(data):
    return [f"{v[0]:08x}" for v in struct.iter_unpack("<I",data)]


def edit_claim(before,candidate,row,to):
    left,right=before["objects"][row],candidate["objects"][row]
    masked=dict(candidate)
    masked["objects"]=list(candidate["objects"])
    masked["objects"][row]={**right,"position":left["position"]}
    if not same(before,masked,native_f32=True):
        raise EditError("wrong_edit","non_target_fields_changed","outside the chosen position, native geometry, material, camera, light or owners changed")
    pos_a,pos_b,want=(words(p) for p in (left["position"],right["position"],to))
    if pos_b!=want:
        raise EditError("wrong_edit","requested_position_mismatch","the candidate does not store the exact approved absolute float32 position")
    if list(map(f32,left["position"]))==list(map(f32,right["position"])):
        raise EditError("wrong_edit","native_position_noop","native placement did not change; an alternate zero sign alone is not a translation")
    return {"expected_to_decimal_m":[str(x) for x in to],"before_position_f32_hex":word_hex(pos_a),
            "candidate_position_f32_hex":word_hex(pos_b),"approved_position_f32_hex":word_hex(want),
            "before_position_m":list(map(f32,left["position"])),"candidate_position_m":list(map(f32,right["position"]))}


def within_time(end):
    require(time.monotonic()<=end,"evidence_budget","local translation observations exceeded the bounded evidence deadline")


def inspect_positions(exe, work, src, doc, counts, end):
    within_time(end)
    try:
        result=capture_child([exe,"inspect","--scene",str(src)],cwd=work,timeout=CHILD_TIMEOUT,limit=OUTPUT_LIMIT)
        require(result.returncode==0 and not result.stderr,"native_inspect","the actual engine did not accept the saved native scene")
        packet=strict_json(result.stdout,"native inspector")
    except CaptureError as exc:
        raise FeedbackError("native_inspect","native inspection did not complete inside its local work budget") from exc
    within_time(end)
    g=packet.get("geometry")
    require(packet.get("ok") is True and packet.get("command")=="inspect" and type(g) is dict
            and all(type(g.get(k)) is int and g[k]==v for k,v in zip(("meshes","vertices","triangles"),counts,strict=True))
            and type(packet.get("scene")) is dict and type(packet["scene"].get("objects")) is list
            and all(type(obj) is dict and type(obj.get("geometry")) is dict for obj in packet["scene"]["objects"])
            and same(canonical(packet["scene"]),doc,native_f32=True),"native_inspect_mismatch",
            "actual native scene semantics differ from the independently rounded authorized fields")


@dataclass(frozen=True)
class Mesh:
    rows: bytes
    indices: bytes
    material: bytes

    def points(self):
        return [v[:3] for v in VTX.iter_unpack(self.rows)]

    def positions(self):
        return b"".join(self.rows[i:i+12] for i in range(0,len(self.rows),VTX.size))

    def normals(self):
        return b"".join(self.rows[i+12:i+VTX.size] for i in range(0,len(self.rows),VTX.size))


def glb_assert(test,message,code="glb_profile"):
    require(test,code,message)


def actual_glb(exe,work,path,scope,doc,owners,end):
    dst=path.with_suffix(".glb")
    counts=counts_for(scope,tuple(range(len(owners))))
    within_time(end)
    receipt=engine_reply(exe,work,"export","--scene",path,"--out",dst)
    within_time(end)
    raw,_=read_local(dst,GLB_LIMIT,"glb_input")
    engine_metadata(receipt,counts,dst,len(raw))
    d,body=glb_document(raw)
    n=len(owners)
    glb_assert(d.keys()==GLB_CORE and same(d["asset"],{"version":"2.0","generator":"RozzModeling"})
               and type(d["scene"]) is int and d["scene"]==0
               and same(d["scenes"],[{"nodes":list(range(n))}])
               and same(d["nodes"],[{"mesh":i} for i in range(n)])
               and same(d["buffers"],[{"byteLength":len(body)}]),"expected a self-contained ordered static GLB without transforms or other features")
    glb_assert(all(type(d[key]) is list and len(d[key])==amount for key,amount in
                   (("bufferViews",2*n),("meshes",n),("materials",n),("accessors",3*n))),"unexpected GLB table sizes")
    found={}
    offset=0
    for i,(obj,(nv,nt)) in enumerate(zip(doc["objects"],scope.counts,strict=True)):
        view_at=2*i
        a=3*i
        glb_assert(same(d["meshes"][i],{"primitives":[{"attributes":{"POSITION":a,"NORMAL":a+1},
                                                     "indices":a+2,"material":i,"mode":4}]}),"expected exact indexed P/N mesh layout")
        first=d["accessors"][a]
        glb_assert(type(first) is dict and all(vector(first.get(k),3,-128,128) for k in ("min","max")),"expected finite direct world position bounds")
        glb_assert(same(d["accessors"][a:a+3],[
            {"bufferView":view_at,"componentType":5126,"count":nv,"type":"VEC3","min":first["min"],"max":first["max"]},
            {"bufferView":view_at,"componentType":5126,"count":nv,"type":"VEC3","byteOffset":12},
            {"bufferView":view_at+1,"componentType":5123,"count":3*nt,"type":"SCALAR"},
        ]),"unexpected direct static position/normal/index accessors")
        mid=offset+VTX.size*nv
        last=mid+6*nt
        aligned=(last+3)&~3
        glb_assert(aligned<=len(body) and body[last:aligned]==b"\0"*(aligned-last) and same(d["bufferViews"][view_at:view_at+2],[
            {"buffer":0,"target":34962,"byteOffset":offset,"byteLength":mid-offset,"byteStride":VTX.size},
            {"buffer":0,"target":34963,"byteOffset":mid,"byteLength":last-mid},
        ]),"unexpected GLB binary spans or padding")
        rows,inds=body[offset:mid],body[mid:last]
        offset=aligned
        saved=owners[obj["id"]]
        glb_assert(rows==saved.p_n_rows and inds==b"".join(struct.pack("<3H",*face) for face in saved.faces),
                   "actual GLB P/N or index rows disagree with the actual per-owner PLY partition","glb_geometry_mismatch")
        mat=d["materials"][i]
        glb_assert(type(mat) is dict and mat.keys()=={"pbrMetallicRoughness"} and type(mat["pbrMetallicRoughness"]) is dict,
                   "expected an opaque scalar-only GLB material")
        p=mat["pbrMetallicRoughness"]
        glb_assert(p.keys()=={"baseColorFactor","roughnessFactor","metallicFactor"}
                   and vector(p["baseColorFactor"],4,0,1) and vector([p["roughnessFactor"],p["metallicFactor"]],2,0,1),
                   "expected finite scalar GLB factors")
        m=obj["material"]
        wire=words([*p["baseColorFactor"],p["roughnessFactor"],p["metallicFactor"]])
        glb_assert(wire==words([*m["base_color"],1,m["roughness"],m["metallic"]]),
                   "actual exported GLB material factors disagree with native factors","glb_material_mismatch")
        model=Mesh(rows,inds,wire)
        glb_assert(all(f32(lo)==min(axis) and f32(hi)==max(axis) for lo,hi,axis in
                       zip(first["min"],first["max"],zip(*model.points(),strict=True),strict=True)),
                   "actual GLB position payload does not match the recorded bounds","glb_geometry_mismatch")
        found[obj["id"]]=model
    glb_assert(offset==len(body),"unaccounted data in GLB binary payload")
    return found,sha(raw)


def target_expected(obj):
    g=obj["geometry"]
    origin=tuple(map(f32,obj["position"]))
    return (b"".join(struct.pack("<3f",*(a+f32(b) for a,b in zip(origin,row,strict=True))) for row in g["positions"]),
            b"".join(words(row) for row in g["normals"]),struct.pack("<3H",*g["indices"]))


def compare_world(a,b,orig,changed,row):
    left,right=orig["objects"][row],changed["objects"][row]
    name=left["id"]
    require(a.keys()==b.keys() and all(mesh==b[owner] for owner,mesh in a.items() if owner!=name),
            "other_owner_glb_changed","actual world geometry or scalar materials changed for another owner")
    one,two=a[name],b[name]
    require(all((mesh.positions(),mesh.normals(),mesh.indices)==target_expected(obj) for mesh,obj in ((one,left),(two,right)))
            and (one.normals(),one.indices,one.material)==(two.normals(),two.indices,two.material),
            "glb_geometry_mismatch","actual target GLB does not match the existing native f32 placement+local position and unchanged normal/index/material rows")
    return {"geometry_and_material_exact":True,"other_owner_geometry_unchanged":True,
            "source_target_world_p_sha256":sha(one.positions()),"candidate_target_world_p_sha256":sha(two.positions()),
            "target_world_rows_changed":one.positions()!=two.positions()}


def observe(exe,work,path,scope,owners,name,px,end):
    within_time(end)
    ordinary=render(exe,work,path,counts_for(scope,tuple(range(len(owners)))))
    within_time(end)
    with local_rpc(exe,work,path) as ask:
        opened,image=ask("scene_open",{})
        sid=opened.get("scene_id")
        require(image is None and type(sid) is str and re.fullmatch(r"scene_[0-9a-f]{32}",sid)
                and initial_state(opened,sid),"committed_frame_mismatch","expected an untouched native project instance")
        frame=committed_frame(ask,sid,scope,ordinary)
        result=corroborate_sample(read_hit(ask,frame,px),frame,owners,scope.view,name,px)
        closed,image=ask("scene_close",{"scene_id":sid})
        require(image is None and closed.keys()=={"closed","scene_id"} and closed["closed"] is True
                and closed["scene_id"]==sid,"mcp_wire","could not close the private committed lease")
    within_time(end)
    return {**result,"frame_rgb_sha256":frame.rgb_sha,"committed_png_sha256":frame.png_sha,
            "closed_lease_sha256":sha(frame.token.encode("ascii"))}


def same_point(mesh, receipt):
    points=mesh.points()
    vertex=receipt["vertex_indices"]
    return tuple(math.fsum(receipt["perspective_barycentric"][i]*points[v][ax] for i,v in enumerate(vertex)) for ax in range(3))


def project(p, view):
    eye,_,forward,right,up,lens=view
    vec=sub(p,eye)
    z=dot(vec,forward)
    require(.25<=z<=256,"candidate_projection_unresolved","the corresponding triangle point is too near or beyond the supported view")
    return (WIDTH/2+lens*dot(vec,right)/z,HEIGHT/2-lens*dot(vec,up)/z)


def target_sample(point):
    x,y=point
    require(0<=x<WIDTH and 0<=y<HEIGHT,"candidate_sample_outside_view","the corresponding authored point moved outside the fixed view")
    require(min(abs(x-round(x)),abs(y-round(y)))>=PIXEL_FRACTION_GUARD,"candidate_pixel_boundary",
            "the corresponding point lands too close to a candidate pixel boundary")
    return math.floor(x),math.floor(y)


def sample_pair(exe,work,paths,scopes,owners,meshes,name,old_px,state,end):
    before_px=observe(exe,work,paths[0],scopes[0],owners[0],name,old_px,end)
    state["before"]=before_px
    require(before_px["status"]=="named_owner","before_target_not_visible","the chosen source pixel does not show the named object")
    require(before_px["triangle_index"]==0,"sample_receipt_mismatch","expected the only independently verified authored target triangle")
    ideal=project(same_point(meshes[1][name],before_px),scopes[1].view)
    state["projected_corresponding_candidate_xy"]=list(ideal)
    nxt=target_sample(ideal)
    after_px=observe(exe,work,paths[1],scopes[1],owners[1],name,nxt,end)
    state["candidate"]=after_px
    require(after_px["status"]=="named_owner","candidate_target_not_visible","the translated point is not depth-verified on the named object in the candidate view")
    require((before_px["triangle_index"],before_px["vertex_indices"])==(after_px["triangle_index"],after_px["vertex_indices"]),
            "different_candidate_triangle","the actual candidate hit is not on the same submitted face")
    reverse=project(same_point(meshes[0][name],after_px),scopes[0].view)
    center=tuple(v+.5 for v in old_px)
    back=math.dist(reverse,center)
    measure=math.dist(ideal,center)
    require(back<=MATCH_RADIUS,"sample_correspondence_unresolved","the actual candidate hit does not project back close enough to the original center")
    a,b=(w["independent_view_z_interval_m"] for w in (before_px,after_px))
    disjoint=a[1]+DEPTH_GAP<b[0] or b[1]+DEPTH_GAP<a[0]
    state.update({"same_authored_triangle":True,"reverse_reprojection_center_error_px":back,
                  "nominal_screen_displacement_px":measure,"sample_depth_intervals_disjoint":disjoint})
    require(measure>=MIN_SCREEN_SHIFT or disjoint,"sample_shift_unresolved",
            "the authored move is exact, but the verified sample has neither a resolvable screen shift nor a separated depth range")


def diagnose(engine,before,candidate,name,expected_to,before_pixel):
    dest=approved(expected_to)
    old_px=pixels_input((before_pixel,))[0]
    exe=fingerprint(engine,expected=None,limit=EXE_LIMIT)
    inputs=tuple(p.expanduser().absolute() for p in (before,candidate))
    reads=tuple(read_local(p,SCENE_BYTES,code) for p,code in zip(inputs,("before_input","candidate_input"),strict=True))
    a,adoc=native(reads[0][0],name)
    b,bdoc=native(reads[1][0],name,candidate=True)
    claim=edit_claim(adoc,bdoc,a.target,dest)
    facts={**VERIFICATION,"object":name,"engine_sha256":exe["sha256"],"before_sha256":sha(reads[0][0]),
           "candidate_sha256":sha(reads[1][0]),"dimensions":[WIDTH,HEIGHT],"approved_position":claim["expected_to_decimal_m"]}
    deadline=time.monotonic()+SECONDS
    error=None
    try:
        with tempfile.TemporaryDirectory(prefix="rozz-verified-object-translation-") as temp:
            work=Path(temp).resolve()
            dirs=tuple((work/name) for name in ("original","candidate"))
            paths=(dirs[0]/"before.scene.json",dirs[1]/"after.scene.json")
            data=((a,adoc),(b,bdoc))
            for private,path,read,(scope,doc) in zip(dirs,paths,reads,data,strict=True):
                private.mkdir()
                path.write_bytes(read[0])
                inspect_positions(exe["path"],private,path,doc,counts_for(scope,tuple(range(len(scope.entries)))),deadline)
            facts.update({"authored_translation_verified":True,"native_other_fields_exact":True,"placement":claim})
            meshes,owners,glb_hashes,ply_hashes=[],[],[],[]
            for i,(scope,doc) in enumerate(data):
                ids=tuple(o["id"] for o in doc["objects"])
                full,parts=geometry(exe["path"],dirs[i],paths[i],scope,ids,deadline)
                model,glb_sha=actual_glb(exe["path"],dirs[i],paths[i],scope,doc,parts,deadline)
                meshes.append(model); owners.append(parts); glb_hashes.append(glb_sha); ply_hashes.append(full.sha256)
            proof=compare_world(*meshes,adoc,bdoc,a.target)
            facts.update({"generated_placement_verified":True,"glb":{
                **proof,"before_sha256":glb_hashes[0],"candidate_sha256":glb_hashes[1],
                "before_exact_partition_ply_sha256":ply_hashes[0],"candidate_exact_partition_ply_sha256":ply_hashes[1],
            },"visual":{"before":None,"candidate":None}})
            sample_pair(exe["path"],work,paths,(a,b),owners,meshes,name,old_px,facts["visual"],deadline)
    except FeedbackError as exc:
        error=exc
    except (ValueError,OSError,RecursionError,ArithmeticError,struct.error) as exc:
        error=FeedbackError("local_evidence_unavailable",str(exc))
    for path,seen in zip(inputs,reads,strict=True):
        require(read_local(path,SCENE_BYTES,"source_changed")==seen,"source_changed","an input scene changed during the local translation check")
    require_unchanged(exe,limit=EXE_LIMIT)
    within_time(deadline)
    if error is not None:
        raise EditError("inconclusive",error.code,str(error),**facts) from error
    facts["visual_translation_verified"]=True
    return {"ok":True,"schema":SCHEMA,"scope":"single_named_native_static_translation_and_corresponding_cpu_pixel_samples",
            "status":"verified_translation","field":"position","publication":None,
            "unmeasured":{"depth_map":None,"full_ownership_mask":None,"full_subject_visibility":None,"aesthetic_quality":None,
                          "textured_scene_ownership":None,"editable_rig":None,"live_window":None,"physical_gpu":None,"native_windows":None,"ue5":None},
            **facts}


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for flag in ("--engine","--before","--candidate"):
        parser.add_argument(flag,type=Path,required=True,action=Once)
    parser.add_argument("--object",required=True,action=Once)
    parser.add_argument("--to",required=True,action=Once,metavar="X,Y,Z",help="approved absolute native position in metres")
    parser.add_argument("--before-pixel",required=True,action=Once,metavar="X,Y")
    args=parser.parse_args()
    try:
        result=diagnose(args.engine,args.before,args.candidate,args.object,args.to,args.before_pixel)
    except (ValueError,OSError,RecursionError,ArithmeticError,struct.error) as exc:
        status=exc.status if isinstance(exc,EditError) else "inconclusive"
        facts=exc.facts if isinstance(exc,EditError) else {}
        code=exc.code if isinstance(exc,FeedbackError) else "local_evidence_unavailable"
        print(json.dumps({"ok":False,"status":status,"schema":SCHEMA,"code":code,"message":str(exc),"publication":None,
                          **VERIFICATION,**facts},ensure_ascii=True,allow_nan=False),file=sys.stderr)
        return 2 if status=="wrong_edit" else 3
    print(json.dumps(result,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":")))
    return 0


if __name__=="__main__":
    sys.exit(main())
