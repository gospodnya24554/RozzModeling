#!/usr/bin/env python3
"""Verify one outward triangle-order repair on a tiny closed convex native mesh."""
import argparse
import base64
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import selectors
import struct
import subprocess
import sys
import tempfile
import time

from camera_feedback import (
    HEIGHT, WIDTH, MAX_WORLD_COORD, PLY_HEADER, FeedbackError, camera, cross, dot, engine_reply,
    member_spans, prepared_destination, publish, read_local, replace, require, sha, skip_ws, sub,
)
from capture_cli_process import CaptureError, EXE_LIMIT, SCENE_LIMIT, fingerprint, require_unchanged
from reference_scene_png import decoded_reference_rgb
from subject_feedback import engine_metadata, projected_intervals, render
from verify_reference_suite import json_object


SCHEMA = "rozz-winding-feedback-v1"
MAX_VERTICES = 64
MAX_TRIANGLES = 124
MAX_PLY = 8*1024
MCP_LINE_CAP = 768*1024
MCP_TIME = 15.
FACE = struct.Struct("<B3I")
META = {"io.modelcontextprotocol/protocolVersion":"2026-07-28",
        "io.modelcontextprotocol/clientCapabilities":{}}


class Native:
    def __init__(self, raw, owner):
        self.raw=raw
        doc=json_object(raw,"scene")
        require(type(doc.get("version")) is int and doc["version"]==1
                and doc.keys() <= {"version","camera","light","objects","images"} and doc.get("images",[])==[],
                "unsupported_scene","expected an ordinary untextured native Scene V1")
        items,cam,l=doc.get("objects"),doc.get("camera"),doc.get("light")
        require(type(cam) is dict and cam.keys()=={"eye","target","fov_y_deg"}
                and type(l) is dict and l.keys()=={"direction","color","intensity"},
                "unsupported_view","expected ordinary pinhole camera and scalar directional light")
        require(type(items) is list and len(items)==1 and type(items[0]) is dict,
                "object_scope","expected only one direct opaque mesh")
        obj=items[0]
        require(obj.keys()=={"id","position","geometry","material"} and obj.get("id")==owner
                and type(obj["material"]) is dict and obj["material"].keys()=={"base_color","roughness","metallic"},
                "object_scope","expected only the named untextured scalar object without sidedness or other controls")
        g=obj["geometry"]
        require(type(g) is dict and g.get("kind")=="mesh"
                and g.keys() <= {"kind","positions","normals","uv","indices"},
                "geometry_scope","expected one ordinary direct indexed mesh, not a modifier, rig or compact variant")
        pos,norm,idx,uv=(g.get(k) for k in ("positions","normals","indices","uv"))
        require(type(pos) is list and 4<=len(pos)<=MAX_VERTICES and type(norm) is list and len(norm)==len(pos)
                and all(type(v) is list and len(v)==3 for v in (*pos,*norm))
                and type(idx) is list and 12<=len(idx)<=MAX_TRIANGLES*3 and len(idx)%3==0
                and all(type(i) is int and 0<=i<len(pos) for i in idx)
                and (uv is None and "uv" not in g or type(uv) is list and len(uv) in (0,len(pos))
                     and all(type(v) is list and len(v)==2 for v in uv)),
                "mesh_budget","expected bounded finite native P/N/optional UV and indexed triangles")
        self.have_uv=bool(uv)
        self.counts=(1,len(pos),len(idx)//3)
        self.faces=tuple(zip(idx[::3],idx[1::3],idx[2::3],strict=True))
        self.view=camera(cam)
        self.owner=owner
        self.text=raw.decode("utf-8-sig")
        self.bom=raw[:3] if raw.startswith(b"\xef\xbb\xbf") else b""
        a,b=member_spans(self.text)["objects"]
        area=self.text[a:b]
        offset=skip_ws(area,1)
        decoder=json.JSONDecoder()
        _,end=decoder.raw_decode(area,offset)
        obj_text=area[offset:end]
        g0,g1=member_spans(obj_text)["geometry"]
        k0,k1=member_spans(obj_text[g0:g1])["indices"]
        start=a+offset+g0+k0
        text=self.text[start:a+offset+g0+k1]
        at=skip_ws(text,1)
        self.index_spans=[]
        for i,expected in enumerate(idx):
            actual,end=decoder.raw_decode(text,at)
            require(type(actual) is int and actual==expected,"invalid_scene","inconsistent index token map")
            self.index_spans.append((start+at,start+end))
            pos=skip_ws(text,end)
            ending="]" if i+1==len(idx) else ","
            require(text[pos:pos+1]==ending,"invalid_scene","ambiguous triangle index boundary")
            at=skip_ws(text,pos+1)

    def swapped(self, face):
        a,b=self.index_spans[3*face+1:3*face+3]
        require(self.text[slice(*a)]!=self.text[slice(*b)],"degenerate_face","a triangle must have distinct indices")
        return self.bom+replace(self.text,[(a,self.text[slice(*b)]),(b,self.text[slice(*a)])]).encode("utf-8")

    def tokens_erased(self, face):
        spans=self.index_spans[3*face+1:3*face+3]
        return self.bom+replace(self.text,[(span,"null") for span in spans]).encode("utf-8")


@dataclass(frozen=True)
class Ply:
    rows: bytes
    positions: tuple
    normals: tuple
    faces: tuple
    sha256: str


def exported(exe, work, src, project):
    out=src.with_suffix(".ply")
    rep=engine_reply(exe,work,"export","--scene",src,"--out",out)
    raw,_=read_local(out,MAX_PLY,"geometry_payload")
    engine_metadata(rep,project.counts,out,len(raw))
    header,sep,body=raw.partition(b"end_header\n")
    m=PLY_HEADER.fullmatch(header)
    require(sep and m and m[2] and bool(m[3])==project.have_uv
            and (int(m[1]),int(m[4]))==project.counts[1:],"geometry_payload","unexpected binary P/N/UV PLY layout")
    wire=struct.Struct("<6f"+("2f" if project.have_uv else ""))
    end=wire.size*project.counts[1]
    require(len(body)==end+FACE.size*project.counts[2],"geometry_payload","wrong PLY extent")
    vals=tuple(wire.iter_unpack(body[:end]))
    require(all(all(math.isfinite(x) for x in v) and max(map(abs,v[:3]))<=MAX_WORLD_COORD for v in vals),
            "coordinate_scope","exact world positions outside finite scoped range")
    actual=tuple(v[1:] for v in FACE.iter_unpack(body[end:]) if v[0]==3)
    require(actual==project.faces,"geometry_payload","generated topology differs from authored direct indices")
    return Ply(body[:end],tuple(v[:3] for v in vals),tuple(v[3:6] for v in vals),actual,sha(raw))


def integer_rows(rows):
    ratios=[[x.as_integer_ratio() for x in p] for p in rows]
    scale=max(d for row in ratios for _,d in row)
    # All f32 positions/normals are now exact dyadics, so all denominators
    # are powers of two. At most 64 rows: no tolerances or expansion in input size.
    return [tuple(n*(scale//d) for n,d in row) for row in ratios]


def all_linked(adj):
    if not adj:
        return False
    seen=set()
    todo=[next(iter(adj))]
    while todo:
        key=todo.pop()
        if key in seen:
            continue
        seen.add(key)
        todo.extend(adj[key]-seen)
    return len(seen)==len(adj)


def orientation(ply):
    n=len(ply.positions)
    require(len(set(ply.positions))==n,"coincident_vertices","coincident/seam vertices are outside the strict-shell profile")
    unique=set()
    edges=defaultdict(list)
    fans=[defaultdict(set) for _ in range(n)]
    adjacent={i:set() for i in range(len(ply.faces))}
    for i,face in enumerate(ply.faces):
        ordered=tuple(sorted(face))
        require(len(set(face))==3 and ordered not in unique,"invalid_topology","degenerate indices or duplicate face")
        unique.add(ordered)
        for a,b,c in zip(face,face[1:]+face[:1],face[2:]+face[:2],strict=True):
            edges[tuple(sorted((a,b)))].append((i,a<b))
            fans[a][b].add(c)
            fans[a][c].add(b)
    require(all(len(s)==2 for s in edges.values()),"not_closed_two_manifold","every undirected edge needs exactly two incident faces")
    require(all(fan and all(len(v)==2 for v in fan.values()) and all_linked(fan) for fan in fans),
            "split_or_open_vertex_fan","each used vertex needs one connected closed fan")
    for ((a,_),(b,_)) in edges.values():
        adjacent[a].add(b)
        adjacent[b].add(a)
    require(all_linked(adjacent) and n-len(edges)+len(ply.faces)==2,"not_one_closed_shell",
            "expected one connected closed spherical topology")

    p=integer_rows(ply.positions)
    normals=integer_rows(ply.normals)
    inward=[]
    for i,face in enumerate(ply.faces):
        a,b,c=(p[x] for x in face)
        normal=cross(sub(b,a),sub(c,a))
        # Integer dot products only: fsum/float would destroy exact dyadic signs.
        signed=[sum(x*y for x,y in zip(normal,sub(q,a),strict=True)) for j,q in enumerate(p) if j not in face]
        good=bool(signed) and all(x<0 for x in signed)
        bad=bool(signed) and all(x>0 for x in signed)
        require(good or bad,"not_strict_convex_shell",
                "a triangle is degenerate, coplanar with a fourth vertex, or is not a strict supporting plane")
        if bad:
            inward.append(i)
        sign=1 if good else -1
        require(all(sign*sum(x*y for x,y in zip(normal,normals[j],strict=True))>0 for j in face),
                "authored_normal_disagrees","authored normals do not corroborate the exterior of every support face")
    disagreements=sum(a[1]==b[1] for a,b in edges.values())
    return inward,{"vertices":n,"triangles":len(ply.faces),"undirected_edges":len(edges),
                   "inconsistent_winding_edges":disagreements,"face_components":1,"exact_strict_support_planes":True}


def quality(exe, work, src, geo, bad):
    d=engine_reply(exe,work,"quality","--scene",src).get("assessment")
    require(type(d) is dict and d.get("mesh_count")==1 and d.get("vertices")==geo["vertices"]
            and d.get("triangles")==geo["triangles"] and type(d.get("meshes")) is list and len(d["meshes"])==1
            and d.get("status")==("review" if bad else "clean"),
            "engine_quality","native assessment did not match the independent exact winding scope")
    m=d["meshes"][0]
    t=m.get("indexed_topology")
    want={"unique_edges":geo["undirected_edges"],"boundary_edges":0,"nonmanifold_edges":0,
          "inconsistent_winding_edges":3 if bad else 0,"face_components":1,"split_vertex_fans":0,
          "duplicate_faces":0,"closed_consistently_wound":not bad}
    f=m.get("faces")
    require(t==want and m.get("welded_topology")==want and type(f) is dict
            and f.get("fully_reversed_normals")==int(bad) and f.get("valid")==geo["triangles"]
            and all(f.get(k)==0 for k in ("degenerate","slivers","non_finite","outside_vertex_array","trailing_indices")),
            "engine_quality","native assessment has a distinct defect or disputed winding")
    return {"status":d["status"],"indexed_topology":want,"fully_reversed_normals":f["fully_reversed_normals"]}


def sample_pixels(ply, face, view):
    safe=projected_intervals(ply.positions,view)
    require(safe is not None and all(x>3 and y>3 and a<WIDTH-3 and b<HEIGHT-3 for x,y,a,b in safe),
            "depth_view_scope","all submitted positions must be safely inside the original camera view")
    e,_,f,r,u,lens=view
    xy=[]
    for k in ply.faces[face]:
        p=sub(ply.positions[k],e)
        z=dot(p,f)
        xy.append((WIDTH/2+lens*dot(p,r)/z,HEIGHT/2-lens*dot(p,u)/z))
    a,b,c=xy
    determinant=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    require(math.isfinite(determinant) and abs(determinant)>16,"depth_view_scope","repaired face too small for an interior sample")
    choices=[]
    for w in ((1/3,1/3,1/3),(.5,.25,.25),(.25,.5,.25),(.25,.25,.5)):
        q=tuple(math.floor(sum(t*p[i] for t,p in zip(w,xy,strict=True))) for i in (0,1))
        x,y=q[0]+.5-a[0],q[1]+.5-a[1]
        u=(x*(c[1]-a[1])-y*(c[0]-a[0]))/determinant
        v=((b[0]-a[0])*y-(b[1]-a[1])*x)/determinant
        if min(u,v,1-u-v)>.12 and q not in choices:
            choices.append(q)
    require(bool(choices),"depth_view_scope","no stable interior probe at the fixed dimensions")
    return choices[:3]


@contextmanager
def local_rpc(exe, work, source):
    """Bounded Linux stdio, no network/auto-edit tools and no untrusted shell."""
    require(sys.platform.startswith("linux"),"depth_probe_unavailable","committed depth probe currently requires local Linux")
    proc=subprocess.Popen([exe,"mcp","--scene",str(source)],cwd=work,stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0)
    wait_for=time.monotonic()+MCP_TIME
    pending=bytearray()
    selector=selectors.DefaultSelector()
    seq=0
    try:
        selector.register(proc.stdout,selectors.EVENT_READ,"stdout")
        selector.register(proc.stderr,selectors.EVENT_READ,"stderr")

        def read_line():
            while True:
                k=pending.find(b"\n")
                if k>=0:
                    require(k<=MCP_LINE_CAP,"depth_probe_wire","bounded MCP response exceeds the line limit")
                    raw=bytes(pending[:k])
                    del pending[:k+1]
                    return raw
                require(len(pending)<=MCP_LINE_CAP,"depth_probe_wire","bounded MCP response exceeds the line limit")
                remain=wait_for-time.monotonic()
                require(remain>0,"depth_probe_timeout","committed depth probe deadline expired")
                events=selector.select(remain)
                require(events,"depth_probe_timeout","committed depth probe response timed out")
                for key,_ in events:
                    part=os.read(key.fileobj.fileno(),4096)
                    if key.data=="stderr":
                        require(not part,"depth_probe_wire","local evidence process returned unexpected stderr")
                        selector.unregister(key.fileobj)
                    else:
                        require(bool(part),"depth_probe_wire","local evidence process closed before receipt")
                        pending.extend(part)

        def ask(name, args):
            nonlocal seq
            seq+=1
            require(seq<=6,"depth_probe_budget","too many committed preview requests")
            packet={"jsonrpc":"2.0","id":seq,"method":"tools/call",
                    "params":{"name":name,"arguments":args,"_meta":META}}
            raw=json.dumps(packet,allow_nan=False).encode()+b"\n"
            require(len(raw)<1024 and os.write(proc.stdin.fileno(),raw)==len(raw),
                    "depth_probe_wire","could not submit the bounded local probe")
            reply=json_object(read_line(),"local MCP")
            require(reply.get("jsonrpc")=="2.0" and type(reply.get("id")) is int and reply["id"]==seq
                    and "error" not in reply and type(reply.get("result")) is dict,
                    "depth_probe_wire","invalid local committed-preview envelope")
            res=reply["result"]
            parts=res.get("content")
            require(res.get("isError") is False and type(parts) is list and 1<=len(parts)<=2
                    and all(type(x) is dict for x in parts) and parts[0].get("type")=="text"
                    and type(parts[0].get("text")) is str,
                    "depth_probe_unavailable","engine could not provide a committed actual-frame depth sample")
            meta=json_object(parts[0]["text"].encode(),name)
            require(meta==res.get("structuredContent"),"depth_probe_wire","local preview metadata mismatch")
            image=None
            if len(parts)==2:
                p=parts[1]
                require(p.get("type")=="image" and p.get("mimeType")=="image/png" and type(p.get("data")) is str
                        and len(p["data"])<=MCP_LINE_CAP,"depth_probe_wire","expected only one bounded PNG")
                image=base64.b64decode(p["data"],validate=True)
            return meta,image

        yield ask
        proc.stdin.close()
        remain=wait_for-time.monotonic()
        require(remain>0,"depth_probe_timeout","local evidence process missed its close deadline")
        require(proc.wait(timeout=remain)==0 and not pending,"depth_probe_wire",
                "unexpected trailing local evidence output")
        for pipe in (proc.stdout,proc.stderr):
            os.set_blocking(pipe.fileno(),False)
            try:
                tail=os.read(pipe.fileno(),1)
            except BlockingIOError as exc:
                raise FeedbackError("depth_probe_wire","unclosed local evidence pipe") from exc
            require(not tail,"depth_probe_wire","unexpected trailing local evidence output")
    except subprocess.TimeoutExpired as exc:
        raise FeedbackError("depth_probe_timeout","local evidence process did not close in time") from exc
    finally:
        selector.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)
        for pipe in (proc.stdin,proc.stdout,proc.stderr):
            pipe.close()


def sampled_depth(exe, work, src, project, ply, face, pixels, raster):
    with local_rpc(exe,work,src) as ask:
        opened,image=ask("scene_open",{})
        sid=opened.get("scene_id")
        require(image is None and opened.get("revision")==0 and type(sid) is str
                and re.fullmatch(r"scene_[0-9a-f]{32}",sid),"depth_probe_wire","expected one untouched committed scene")
        frame,png=ask("scene_preview",{"scene_id":sid,"width":WIDTH,"height":HEIGHT,"yaw_deg":0,"pick_receipt":True})
        token=frame.get("preview_receipt")
        require(frame.get("revision")==0 and frame.get("scene_id")==sid
                and (frame.get("width"),frame.get("height"))==(WIDTH,HEIGHT) and frame.get("yaw_deg")==0
                and type(frame.get("camera")) is dict and camera(frame["camera"])==project.view
                and type(token) is str and re.fullmatch(r"preview_[0-9a-f]{32}",token)
                and type(png) is bytes and frame.get("png_bytes")==len(png),
                "depth_probe_wire","committed frame or camera identity was not established")
        meta,rgb,profile=decoded_reference_rgb(png,WIDTH,HEIGHT)
        require(rgb==raster[1] and profile==raster[2],"depth_probe_wire","committed CPU RGB does not match the ordinary fixed frame")
        samples=[]
        for px in pixels:
            receipt,image=ask("scene_locate_static_bend_anchor",
                              {"scene_id":sid,"expected_revision":0,"pixel":list(px),"preview_receipt":token})
            h=receipt.get("hit")
            require(image is None and receipt.get("revision")==0 and receipt.get("scene_id")==sid
                    and receipt.get("pixel")==list(px) and receipt.get("camera")==frame["camera"]
                    and (receipt.get("width"),receipt.get("height"))==(WIDTH,HEIGHT),
                    "depth_probe_wire","depth witness does not bind to the exact frame and pixel")
            require(type(h) is dict and h.get("object_id")==project.owner and h.get("triangle_index")==face
                    and h.get("vertex_indices")==list(ply.faces[face]),"repaired_face_not_visible",
                    "actual committed raster depth did not select the repaired triangle at the proposed interior sample")
            point,w=h.get("point_world_m"),h.get("barycentric")
            require(all(type(row) is list and len(row)==3 and all(type(v) in (int,float) and math.isfinite(v) for v in row)
                        for row in (point,w)) and min(w)>.08 and abs(sum(w)-1)<1e-6,
                    "depth_probe_wire","invalid or ambiguous native interior ray receipt")
            rebuilt=[math.fsum(t*ply.positions[k][j] for k,t in zip(ply.faces[face],w,strict=True)) for j in range(3)]
            require(math.dist(point,rebuilt)<2e-6,"depth_probe_wire","witness point disagrees with exact submitted triangle")
            eye,_,forward,*_=project.view
            samples.append({"pixel_xy":list(px),"triangle":face,"submitted_vertex_indices":h["vertex_indices"],
                            "world_point_m":point,"view_z_m":dot(sub(point,eye),forward)})
        shut,image=ask("scene_close",{"scene_id":sid})
        require(image is None and shut.get("closed") is True,"depth_probe_wire","committed probe session did not close")
    return samples,meta["pixel_sha256"]


def project(raw,owner):
    try:
        return Native(raw,owner)
    except (UnicodeError,CaptureError,RecursionError,OverflowError,json.JSONDecodeError) as exc:
        raise FeedbackError("invalid_scene","ambiguous or invalid input scene") from exc


def diagnose(engine, source, owner, out=None):
    destination=prepared_destination(out)
    exe=fingerprint(engine,expected=None,limit=EXE_LIMIT)
    source=source.expanduser().absolute()
    raw,anchor=read_local(source,SCENE_LIMIT,"scene_input")
    base=project(raw,owner)

    def verify():
        data,identity=read_local(source,SCENE_LIMIT,"source_changed")
        require(data==raw and identity==anchor,"source_changed","source changed before candidate publication",invalid=True)

    with tempfile.TemporaryDirectory(prefix="rozz-winding-feedback-") as directory:
        room=Path(directory).resolve()
        src=room/"original.scene.json"
        src.write_bytes(raw)
        old=exported(exe["path"],room,src,base)
        inward,before=orientation(old)
        require(inward,"already_consistent","all admitted faces are already outward; no candidate is needed")
        require(len(inward)==1 and before["inconsistent_winding_edges"]==3,"multiple_or_ambiguous_faces",
                "the scoped repair permits exactly one isolated reversed face")
        face=inward[0]
        evidence_a=quality(exe["path"],room,src,before,True)
        changed=base.swapped(face)
        require(len(changed)==len(raw) and len(changed)<=SCENE_LIMIT,"scene_budget","candidate does not fit native budget")
        other=project(changed,owner)
        new_indices=list(base.faces)
        a,b,c=new_indices[face]
        new_indices[face]=(a,c,b)
        require(base.tokens_erased(face)==other.tokens_erased(face) and tuple(new_indices)==other.faces,
                "edit_scope","only the exact two index tokens may be exchanged")
        dst=room/"candidate.scene.json"
        dst.write_bytes(changed)
        fresh=exported(exe["path"],room,dst,other)
        require(fresh.rows==old.rows and fresh.faces==tuple(new_indices),"geometry_changed","actual P/N/UV bytes or unedited faces changed")
        still,evidence_b=orientation(fresh)
        require(not still and evidence_b["inconsistent_winding_edges"]==0,"topology_unproven","candidate is not consistently outward")
        assessed=quality(exe["path"],room,dst,evidence_b,False)
        ra=render(exe["path"],room,src,base.counts)
        rb=render(exe["path"],room,dst,other.counts)
        require(ra[1]==rb[1] and ra[2]==rb[2],"rgb_not_preserved","the ordinary fixed-view scalar CPU image changed")
        pixels=sample_pixels(old,face,base.view)
        l,lsha=sampled_depth(exe["path"],room,src,base,old,face,pixels,ra)
        r,rsha=sampled_depth(exe["path"],room,dst,other,fresh,face,pixels,rb)
        pairs=list(zip(l,r,strict=True))
        require(all(pt["view_z_m"]>.1 and qt["view_z_m"]>.1
                    and abs(pt["view_z_m"]-qt["view_z_m"])<=2e-5
                    and math.dist(pt["world_point_m"],qt["world_point_m"])<=2e-5 for pt,qt in pairs),
                "depth_not_preserved","committed actual visible ray witnesses changed")
        require(lsha==rsha==ra[0]["pixel_sha256"],"depth_probe_wire","committed and ordinary actual RGB witnesses differ")
    require_unchanged(exe,limit=EXE_LIMIT)
    if destination is None:
        verify()
    else:
        publish(changed,destination,verify)
    return {
        "ok":True,"schema":SCHEMA,"scope":"single_outward_face_strict_convex_cpu","status":"verified_winding_candidate",
        "object":owner,"engine_sha256":exe["sha256"],"source_sha256":sha(raw),"candidate_sha256":sha(changed),
        "repaired_face_zero_based":face,"before_indices":list(old.faces[face]),"candidate_indices":list(fresh.faces[face]),
        "only_two_index_lexemes_swapped":True,
        "topology":{"before":before,"candidate":evidence_b,"native_before":evidence_a,"native_candidate":assessed},
        "geometry":{"before_ply_sha256":old.sha256,"candidate_ply_sha256":fresh.sha256,"equal_vertex_payload_sha256":sha(old.rows)},
        "fixed_view":{"width":WIDTH,"height":HEIGHT,"decoded_rgb_sha256":lsha,"rgb_changed_pixels":0,
                      "committed_depth_tested_triangle_samples":[{"before":a,"candidate":b} for a,b in pairs],
                      "full_raw_depth_sha256":None},
        "publication":str(destination[0]) if destination is not None else None,
        "unmeasured":{"occlusion_outside_sample":None,"visual_improvement":None,"physical_gpu":None,
                      "native_windows":None,"ue5":None},
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--engine",type=Path,required=True)
    parser.add_argument("--scene",type=Path,required=True)
    parser.add_argument("--object",required=True)
    parser.add_argument("--out",type=Path,help="optional new .scene.json only")
    args=parser.parse_args()
    try:
        result=diagnose(args.engine,args.scene,args.object,args.out)
    except (ValueError,OSError,RecursionError,OverflowError) as exc:
        valid=isinstance(exc,FeedbackError)
        status="invalid" if valid and exc.invalid else "inconclusive"
        print(json.dumps({"ok":False,"schema":SCHEMA,"status":status,
                          "code":exc.code if valid else "local_evidence_unavailable","message":str(exc),
                          "publication":None},ensure_ascii=True),file=sys.stderr)
        return 2 if status=="invalid" else 3
    print(json.dumps(result,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":")))
    return 0


if __name__=="__main__":
    sys.exit(main())
