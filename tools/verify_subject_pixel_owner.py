#!/usr/bin/env python3
"""Verify explicit pixels against a real, committed opaque CPU preview."""
import argparse
import base64
import binascii
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import selectors
import subprocess
import sys
import tempfile
import time

from camera_feedback import HEIGHT, WIDTH, FeedbackError, camera, dot, read_local, require, sha, sub
from capture_cli_process import CaptureError, EXE_LIMIT, fingerprint, require_unchanged
from reference_scene_png import PngError, decoded_reference_rgb
from subject_feedback import COORD_PAD, Scene, VTX, counts_for, export, projected_intervals, render
from verify_reference_suite import json_object
from verify_subject_tint import Once


SCHEMA="rozz-subject-pixel-owner-v1"
LOCATE="scene_locate_static_bend_anchor"
PREVIEW="scene_preview"
ALLOWED_TOOLS={"scene_open",PREVIEW,LOCATE,"scene_close"}
META={"io.modelcontextprotocol/protocolVersion":"2026-07-28",
      "io.modelcontextprotocol/clientCapabilities":{}}
TOOL_ERRORS={"stale_preview","revision_conflict","pick_scope","pick_budget","unstable_point",
             "image_budget","invalid_arguments","render","rate_limited"}
SCENE_BYTES=128*1024
PNG_BYTES=96*1024
LINE_BYTES=160*1024
MAX_CALLS=6
MAX_SAMPLES=3
PIPE_SECONDS=15
TOTAL_SECONDS=30
PIXEL_MARGIN=.125
DEPTH_GAP=.0001


def exact_json(a,b):
    try:
        return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)
    except (ValueError,RecursionError):
        return False


def wire_json(raw,label):
    try:
        return json_object(raw.encode("utf-8") if type(raw) is str else raw,label)
    except (ValueError,RecursionError) as exc:
        raise FeedbackError("mcp_wire","invalid or ambiguous local committed-preview JSON") from exc


@contextmanager
def local_rpc(exe, work, source):
    """One local stdio process, one outstanding request; never dispatch write tools."""
    require(sys.platform.startswith("linux"),"mcp_platform","the committed owner witness currently requires local Linux")
    proc=subprocess.Popen([exe,"mcp","--scene",str(source)],cwd=work,bufsize=0,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    end=time.monotonic()+PIPE_SECONDS
    buffered=bytearray()
    serial=0
    mux=selectors.DefaultSelector()
    try:
        os.set_blocking(proc.stdin.fileno(),False)
        mux.register(proc.stdout,selectors.EVENT_READ,"stdout")
        mux.register(proc.stderr,selectors.EVENT_READ,"stderr")

        def remain():
            value=end-time.monotonic()
            require(value>0,"mcp_timeout","local committed-preview process exceeded its evidence deadline")
            return value

        def read_line():
            while True:
                where=buffered.find(b"\n")
                if where>=0:
                    require(where<=LINE_BYTES,"mcp_wire","committed-preview line exceeds the bounded wire profile")
                    result=bytes(buffered[:where])
                    del buffered[:where+1]
                    return result
                require(len(buffered)<=LINE_BYTES,"mcp_wire","committed-preview line exceeds the bounded wire profile")
                readings=mux.select(remain())
                require(bool(readings),"mcp_timeout","no bounded local committed-preview response")
                for key,_ in readings:
                    data=os.read(key.fileobj.fileno(),4096)
                    if key.data=="stderr":
                        require(not data,"mcp_wire","unexpected stderr from the local committed-preview process")
                        mux.unregister(key.fileobj)
                    else:
                        require(bool(data),"mcp_wire","local engine closed before the committed-preview response")
                        buffered.extend(data)

        def ask(name,arguments):
            nonlocal serial
            require(name in ALLOWED_TOOLS,"mcp_read_only","only local open, preview, locate and close calls are allowed")
            serial+=1
            require(serial<=MAX_CALLS,"mcp_budget","too many committed-preview calls")
            wire={"jsonrpc":"2.0","id":serial,"method":"tools/call",
                  "params":{"name":name,"arguments":arguments,"_meta":META}}
            request=json.dumps(wire,allow_nan=False,separators=(",",":")).encode()+b"\n"
            remain()
            try:
                written=os.write(proc.stdin.fileno(),request) if len(request)<=1024 else 0
            except OSError as exc:
                raise FeedbackError("mcp_wire","could not submit the bounded local committed-preview request") from exc
            require(written==len(request),"mcp_wire","could not submit the bounded local committed-preview request")
            reply=wire_json(read_line(),"local MCP")
            require(reply.keys()=={"jsonrpc","id","result"} and reply["jsonrpc"]=="2.0"
                    and type(reply["id"]) is int and reply["id"]==serial and type(reply["result"]) is dict,
                    "mcp_wire","unexpected JSON-RPC response envelope")
            res=reply["result"]
            parts=res.get("content")
            server=res.get("_meta",{}).get("io.modelcontextprotocol/serverInfo") if type(res.get("_meta")) is dict else None
            require(res.keys()=={"content","structuredContent","isError","resultType","_meta"}
                    and res["resultType"]=="complete" and type(server) is dict and server.get("name")=="rozzmodeling"
                    and type(server.get("version")) is str and 0<len(server["version"])<=64
                    and type(res["isError"]) is bool
                    and type(parts) is list and 1<=len(parts)<=2 and all(type(p) is dict for p in parts)
                    and parts[0].keys()=={"type","text"} and parts[0]["type"]=="text" and type(parts[0]["text"]) is str,
                    "mcp_wire","unexpected committed-preview reply content")
            meta=wire_json(parts[0]["text"],name)
            require(type(res["structuredContent"]) is dict and exact_json(meta,res["structuredContent"]),
                    "mcp_wire","structured and text committed-preview evidence differ")
            if res["isError"]:
                problem=meta.get("error")
                require(len(parts)==1 and type(problem) is dict and type(problem.get("code")) is str
                        and re.fullmatch(r"[a-z0-9_]{1,48}",problem["code"]),
                        "mcp_wire","unexpected native pick refusal")
                why=problem["code"]
                raise FeedbackError(why if why in TOOL_ERRORS else "mcp_refused",f"{name} refused the actual request ({why})")
            require("error" not in meta,"mcp_wire","successful native response contained an error")
            image=None
            if len(parts)==2:
                p=parts[1]
                require(p.keys()=={"type","mimeType","data"} and p["type"]=="image" and p["mimeType"]=="image/png"
                        and type(p["data"]) is str and 0<len(p["data"])<=((PNG_BYTES+2)//3)*4,
                        "mcp_wire","expected only a bounded committed PNG")
                try:
                    image=base64.b64decode(p["data"],validate=True)
                except (binascii.Error,ValueError) as exc:
                    raise FeedbackError("mcp_wire","invalid committed PNG encoding") from exc
                require(0<len(image)<=PNG_BYTES and base64.b64encode(image).decode("ascii")==p["data"],
                        "mcp_wire","invalid committed PNG size or encoding")
            return meta,image

        yield ask
        proc.stdin.close()
        require(proc.wait(timeout=remain())==0 and not buffered,"mcp_wire","unexpected trailing local committed-preview output")
        for pipe in (proc.stdout,proc.stderr):
            os.set_blocking(pipe.fileno(),False)
            try:
                tail=os.read(pipe.fileno(),1)
            except BlockingIOError as exc:
                raise FeedbackError("mcp_wire","unclosed local committed-preview output pipe") from exc
            require(not tail,"mcp_wire","unexpected trailing local committed-preview output")
    except subprocess.TimeoutExpired as exc:
        raise FeedbackError("mcp_timeout","local evidence process missed its close deadline") from exc
    finally:
        mux.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)
        for pipe in (proc.stdin,proc.stdout,proc.stderr):
            pipe.close()


def preview_args(sid):
    return {"scene_id":sid,"width":WIDTH,"height":HEIGHT,"yaw_deg":0,"pick_receipt":True}


def initial_state(message,sid):
    return message.get("scene_id")==sid and all(type(message.get(k)) is int and message[k]==0
                                                for k in ("revision","undo_depth","redo_depth"))


@dataclass(frozen=True)
class Frame:
    sid: str
    token: str
    camera: dict
    png: bytes
    rgb: bytes
    png_sha: str
    rgb_sha: str


def committed_frame(ask,sid,project,ordinary):
    meta,png=ask(PREVIEW,preview_args(sid))
    token=meta.get("preview_receipt")
    cam=meta.get("camera")
    require(initial_state(meta,sid) and type(png) is bytes and type(meta.get("png_bytes")) is int
            and meta["png_bytes"]==len(png) and type(token) is str and re.fullmatch(r"preview_[0-9a-f]{32}",token)
            and type(meta.get("width")) is int and type(meta.get("height")) is int
            and (meta["width"],meta["height"])==(WIDTH,HEIGHT) and type(meta.get("yaw_deg")) in (int,float)
            and meta["yaw_deg"]==0 and type(cam) is dict and cam.keys()=={"eye","target","fov_y_deg"}
            and camera(cam)==project.view,"committed_frame_mismatch",
            "receipt does not bind the authored camera and committed revision to this actual fixed PNG")
    try:
        summary,rgb,intent=decoded_reference_rgb(png,WIDTH,HEIGHT)
    except PngError as exc:
        raise FeedbackError("committed_png_invalid","invalid actual committed CPU PNG") from exc
    require(summary["channels"]==ordinary[0]["channels"]==3 and rgb==ordinary[1] and intent==ordinary[2],
            "committed_rgb_mismatch","the committed CPU PNG differs from the ordinary decoded fixed CPU frame")
    return Frame(sid,token,cam,png,rgb,summary["png_sha256"],summary["pixel_sha256"])


def read_hit(ask,frame,px):
    reply,image=ask(LOCATE,{"scene_id":frame.sid,"expected_revision":0,"preview_receipt":frame.token,"pixel":list(px)})
    require(image is None,"sample_receipt_mismatch","the actual pixel locator must return only the named depth witness")
    return reply


def geometry(exe, work, path, project, ids, deadline):
    def capture(path,counts):
        require(time.monotonic()<=deadline,"evidence_budget","generated source geometry exceeded the local evidence deadline")
        found=export(exe,work,path,counts)
        require(time.monotonic()<=deadline,"evidence_budget","generated source geometry exceeded the local evidence deadline")
        return found

    full=capture(path,counts_for(project,tuple(range(len(ids)))))
    owners={}
    nv0,nt0=0,0
    for i,(owner,(nv,nt)) in enumerate(zip(ids,project.counts,strict=True)):
        isolated=work/f"owner-{i}.scene.json"
        isolated.write_bytes(project.bytes_for((i,)))
        observed=capture(isolated,(1,nv,nt))
        nvb,ntb=nv0+nv,nt0+nt
        faces=full.faces[nt0:ntb]
        require(all(nv0<=v<nvb for face in faces for v in face)
                and observed.p_n_rows==full.p_n_rows[nv0*VTX.size:nvb*VTX.size]
                and observed.faces==tuple(tuple(v-nv0 for v in face) for face in faces),"partition_unproven",
                "generated triangles or P/N rows cannot be assigned exactly to this native owner")
        owners[owner]=observed
        nv0,nt0=nvb,ntb
    require(nv0*VTX.size==len(full.p_n_rows) and nt0==len(full.faces),"partition_unproven",
            "full generated mesh partition is incomplete")
    return full,owners


def mul_interval(a,b):
    relevant=[x*y for x in a for y in b]
    return min(relevant),max(relevant)


def sub_interval(a,b):
    return a[0]-b[1],a[1]-b[0]


def edge_bounds(a,b,p):
    """Oriented edge at the sample under conservative viewport uncertainty."""
    ax,ay=(sub_interval((a[i],a[i+2]),p[i]) for i in (0,1))
    bx,by=(sub_interval((b[i],b[i+2]),p[i]) for i in (0,1))
    return sub_interval(mul_interval(ax,by),mul_interval(ay,bx))


def edge(a,b,p):
    return (a[0]-p[0])*(b[1]-p[1])-(a[1]-p[1])*(b[0]-p[0])


@dataclass(frozen=True)
class RayHit:
    owner: str
    triangle: int
    indices: tuple
    world: tuple
    weights: tuple
    z: float
    interval: tuple
    points: tuple


def independent_hits(owners,view,px):
    eye,_,forward,right,up,focal=view
    p=(px[0]+.5,px[1]+.5)
    margin=tuple((x-PIXEL_MARGIN,x+PIXEL_MARGIN) for x in p)
    hits=[]
    for owner,mesh in owners.items():
        points=mesh.points()
        safe=projected_intervals(points,view)
        require(safe is not None,"camera_projection_scope","geometry too near or behind the camera for independent pixel corroboration")
        screen,depth=[],[]
        for world,rect in zip(points,safe,strict=True):
            delta=sub(world,eye)
            z=dot(delta,forward)
            lo_x,lo_y,hi_x,hi_y=rect
            require(.25<=z<=256 and -WIDTH<lo_x<=hi_x<2*WIDTH and -HEIGHT<lo_y<=hi_y<2*HEIGHT,
                    "camera_projection_scope","projected geometry exceeds the bounded ordinary pinhole view")
            depth.append(z)
            screen.append((WIDTH/2+focal*dot(delta,right)/z,HEIGHT/2-focal*dot(delta,up)/z))
        for j,inds in enumerate(mesh.faces):
            a,b,c=(safe[i] for i in inds)
            edges=[edge_bounds(u,v,margin) for u,v in ((b,c),(c,a),(a,b))]
            positive=[low>0 for low,_ in edges]
            negative=[high<0 for _,high in edges]
            if any(positive) and any(negative):
                continue                              # stable miss regardless of orientation
            require(all(positive) or all(negative),"ambiguous_sample_edge",
                    "a sampled pixel is too close to a triangle edge or silhouette to independently certify")
            if all(negative):
                edges=[(-hi,-lo) for lo,hi in edges]
            a,b,c=(screen[i] for i in inds)
            signed=[edge(u,v,p) for u,v in ((b,c),(c,a),(a,b))]
            z=tuple(depth[i] for i in inds)
            t=[w/d for w,d in zip(signed,z,strict=True)]
            den=math.fsum(t)
            require(den!=0 and all(x/den>0 for x in t),"ambiguous_sample_edge","unstable perspective weights at sample")
            nominal=math.fsum(signed)/den
            w=tuple(x/den for x in t)
            vertices=tuple(points[i] for i in inds)
            world=tuple(math.fsum(q*p for q,p in zip(w,axis,strict=True)) for axis in zip(*vertices,strict=True))
            lo=math.fsum(q[0] for q in edges)/math.fsum(q[1]/(d-COORD_PAD) for q,d in zip(edges,z,strict=True))
            hi=math.fsum(q[1] for q in edges)/math.fsum(q[0]/(d+COORD_PAD) for q,d in zip(edges,z,strict=True))
            interval=(max(lo,min(z)-COORD_PAD),min(hi,max(z)+COORD_PAD))
            require(interval[0]<=nominal<=interval[1],"depth_disagreement","projected ray depth is outside its conservative range")
            hits.append(RayHit(owner,j,inds,world,w,nominal,interval,vertices))
    return sorted(hits,key=lambda hit:hit.z)


def corroborate_sample(reply,frame,owners,view,requested,px):
    require(initial_state(reply,frame.sid) and exact_json(reply.get("camera"),frame.camera) and "hit" in reply
            and type(reply.get("width")) is int and type(reply.get("height")) is int
            and (reply["width"],reply["height"])==(WIDTH,HEIGHT) and type(reply.get("pixel")) is list
            and all(type(v) is int for v in reply["pixel"]) and reply["pixel"]==list(px),"sample_receipt_mismatch",
            "actual native pixel evidence does not belong to this committed view and pixel")
    h=reply["hit"]
    at=3*(px[1]*WIDTH+px[0])
    info={"pixel_xy":list(px),"rgb8":list(frame.rgb[at:at+3]),"named_subject_behind_owner":None}
    # The committed locator already matched the replayed winner to the stored
    # raster depth, or observed no opaque depth. The comparison below cannot
    # produce an owner by itself or override a native refusal/miss.
    candidates=independent_hits(owners,view,px)
    if h is None:
        require(not candidates,"depth_disagreement","native depth miss contradicts the corroborating geometric ray")
        return {**info,"status":"no_opaque_surface","owner_id":None,"view_z_m":None,"world_point_m":None,
                "triangle_index":None,"vertex_indices":None,"perspective_barycentric":None,
                "independent_view_z_interval_m":None,"stable_ray_intersection_count":0}
    require(type(h) is dict and type(h.get("object_id")) is str and h["object_id"] in owners
            and type(h.get("triangle_index")) is int and type(h.get("vertex_indices")) is list
            and all(type(v) is int for v in h["vertex_indices"]),"sample_receipt_mismatch","invalid committed owner or triangle metadata")
    require(bool(candidates),"depth_disagreement","native depth hit has no corroborating generated triangle")
    chosen,*behind=candidates
    require(all(chosen.interval[1]+DEPTH_GAP < b.interval[0] for b in behind),"ambiguous_depth_order",
            "candidate ray depths tie or cannot be conservatively separated at this pixel")
    require((h["object_id"],h["triangle_index"],h["vertex_indices"])==(chosen.owner,chosen.triangle,list(chosen.indices)),
            "depth_disagreement","depth-validated native owner does not match the independent closest generated triangle")
    point,weights=h.get("point_world_m"),h.get("barycentric")
    require(all(type(row) is list and len(row)==3 and all(type(n) in (float,int) and math.isfinite(n) for n in row)
                for row in (point,weights)) and 0<min(weights)<=max(weights)<1 and abs(math.fsum(weights)-1)<1e-6,
            "sample_receipt_mismatch","invalid native interior hit coordinates or weights")
    rebuild=tuple(math.fsum(w*v for w,v in zip(weights,axis,strict=True)) for axis in zip(*chosen.points,strict=True))
    native_z=dot(sub(point,view[0]),view[2])
    tol=max(2e-5,chosen.z*2e-5)
    require(math.dist(point,rebuild)<=tol and math.dist(point,chosen.world)<=tol
            and max(abs(a-b) for a,b in zip(weights,chosen.weights,strict=True))<=4e-4
            and chosen.interval[0]<=native_z<=chosen.interval[1],
            "depth_disagreement","depth-tested position or weights disagree with the independent exact-row ray")
    if chosen.owner!=requested:
        obstruction=next((x for x in behind if x.owner==requested),None)
        if obstruction:
            info["named_subject_behind_owner"]={"object":requested,"triangle_index":obstruction.triangle,
                                                 "independent_view_z_m":obstruction.z,
                                                 "independent_view_z_interval_m":list(obstruction.interval)}
    return {**info,"status":"named_owner" if chosen.owner==requested else "other_owner","owner_id":chosen.owner,
            "world_point_m":point,"view_z_m":native_z,"triangle_index":chosen.triangle,"vertex_indices":list(chosen.indices),
            "perspective_barycentric":weights,"independent_view_z_interval_m":list(chosen.interval),
            "stable_ray_intersection_count":len(candidates)}


def pixels_input(values):
    require(type(values) in (tuple,list) and 1<=len(values)<=MAX_SAMPLES,"sample_budget",
            "choose one to three distinct original pixel coordinates")
    result=[]
    for value in values:
        if type(value) is str and re.fullmatch(r"[0-9]{1,3},[0-9]{1,3}",value):
            value=tuple(map(int,value.split(",")))
        require(type(value) in (tuple,list) and len(value)==2 and all(type(v) is int for v in value)
                and 0<=value[0]<WIDTH and 0<=value[1]<HEIGHT,"invalid_pixel","expected an in-frame integer pixel as X,Y")
        result.append(tuple(value))
    require(len(set(result))==len(result),"sample_budget",
            "choose one to three distinct original pixel coordinates")
    return tuple(result)


def diagnose(engine, source, requested, pixels):
    pixels=pixels_input(pixels)
    exe=fingerprint(engine,expected=None,limit=EXE_LIMIT)
    source=source.expanduser().absolute()
    raw,stamp=read_local(source,SCENE_BYTES,"scene_input")
    try:
        project=Scene(raw,requested)
    except (UnicodeError,CaptureError,RecursionError,OverflowError,json.JSONDecodeError) as exc:
        raise FeedbackError("invalid_scene","ambiguous or invalid input scene") from exc
    ids=tuple(json.loads(entry)["id"] for entry in project.entries)
    end=time.monotonic()+TOTAL_SECONDS
    with tempfile.TemporaryDirectory(prefix="rozz-committed-pixel-owner-") as temp:
        work=Path(temp).resolve()
        path=work/"fixed.scene.json"
        path.write_bytes(raw)
        full,owners=geometry(exe["path"],work,path,project,ids,end)
        try:
            ordinary=render(exe["path"],work,path,counts_for(project,tuple(range(len(ids)))))
        except PngError as exc:
            raise FeedbackError("ordinary_png_invalid","invalid actual ordinary CPU PNG") from exc
        require(time.monotonic()<=end,"evidence_budget","ordinary CPU evidence exceeded the local evidence deadline")
        with local_rpc(exe["path"],work,path) as ask:
            opened,image=ask("scene_open",{})
            sid=opened.get("scene_id")
            require(image is None and type(sid) is str and re.fullmatch(r"scene_[0-9a-f]{32}",sid)
                    and initial_state(opened,sid),"committed_frame_mismatch","expected an untouched native project instance")
            frame=committed_frame(ask,sid,project,ordinary)
            samples=[corroborate_sample(read_hit(ask,frame,px),frame,owners,project.view,requested,px) for px in pixels]
            closed,image=ask("scene_close",{"scene_id":sid})
            require(image is None and closed.keys()=={"closed","scene_id"} and closed["closed"] is True
                    and closed["scene_id"]==sid,"mcp_wire","could not close the private committed lease")
    require(time.monotonic()<=end,"evidence_budget","the sampled evidence exceeded its local deadline")
    require(read_local(source,SCENE_BYTES,"source_changed") == (raw,stamp),"source_changed","source changed during local observation")
    require_unchanged(exe,limit=EXE_LIMIT)
    return {"ok":True,"schema":SCHEMA,"scope":"opaque_untextured_local_committed_cpu_pixel_samples",
            "status":"verified_samples","object":requested,"source_sha256":sha(raw),"engine_sha256":exe["sha256"],
            "dimensions":[WIDTH,HEIGHT],"geometry":{"full_per_owner_partition_exact":True,"full_ply_sha256":full.sha256,
                         "owner_ply_sha256":{k:v.sha256 for k,v in owners.items()}},
            "committed_frame":{"revision":0,"yaw_deg":0,"camera":frame.camera,"png_sha256":frame.png_sha,
                               "decoded_rgb_sha256":frame.rgb_sha,"ordinary_decoded_rgb_sha256":ordinary[0]["pixel_sha256"],
                               "preview_lease_sha256":sha(frame.token.encode("ascii")),"lease_closed":True},
            "depth_evidence":"native stored raster depth check, then exact-row pixel-center ray corroboration; view Z from native hit point",
            "samples":samples,"unmeasured":{"full_depth":None,"ownership_mask":None,"total_subject_visibility":None,
                                             "global_occlusion":None,"editable_rigs":None,"textured_scene_ownership":None,
                                             "aesthetic_quality":None,"native_windows":None,"physical_gpu":None,"ue5":None},
            "publication":None}


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for flag in ("--engine","--scene"):
        parser.add_argument(flag,type=Path,required=True,action=Once)
    parser.add_argument("--object",required=True,action=Once)
    parser.add_argument("--pixel",required=True,action="append",metavar="X,Y")
    args=parser.parse_args()
    try:
        result=diagnose(args.engine,args.scene,args.object,args.pixel)
    except (ValueError,OSError,RecursionError,ArithmeticError) as exc:
        code=exc.code if isinstance(exc,FeedbackError) else "local_evidence_unavailable"
        print(json.dumps({"ok":False,"status":"inconclusive","schema":SCHEMA,"code":code,"message":str(exc),"publication":None},
                         ensure_ascii=True,allow_nan=False),file=sys.stderr)
        return 3
    print(json.dumps(result,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":")))
    return 0


if __name__=="__main__":
    sys.exit(main())
