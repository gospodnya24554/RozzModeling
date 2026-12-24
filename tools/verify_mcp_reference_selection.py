#!/usr/bin/env python3
"""Local objective two-draft check on Studio, never an editor or aesthetic ranker.

Run: python3 -B tools/verify_mcp_reference_selection.py ENGINE [--ffmpeg ffmpeg]
Only the checked-in Studio is read. An explicit target is made before seeing
candidates, and opened in a separate read-only process. Synthetic copies and
independent GLB geometry witnesses live only in auto-cleaned temporary storage.
Nothing is applied, saved, sent, or accepted based on a single view.
"""
import argparse
import base64
from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import tempfile
import time

if not __debug__:
    raise RuntimeError("fixture verification requires Python assertions; omit -O")

STUDIO=Path(__file__).resolve().parents[1]/"examples/studio.scene.json"
STUDIO_SHA="8eb213c9d9c0503fd6b926c598d43480e6eb294c35d22e34c2747c07a18d4cd8"
ACTOR="satin-gold"
W,H=192,108
VIEWS=(0,-18)
TARGET={"base_color":[.015,.84,.52],"roughness":.42,"metallic":0.}
CHOICES={
    "near":{"base_color":[.025,.81,.50],"roughness":.42,"metallic":0.},
    "alternate":{"base_color":[.11,.66,.43],"roughness":.42,"metallic":0.},
}
META={"io.modelcontextprotocol/protocolVersion":"2026-07-28",
      "io.modelcontextprotocol/clientCapabilities":{}}
COST={"scene_open":1,"scene_inspect":1,"scene_validate":3,
      "scene_preview":6,"scene_preview_draft":18,"scene_close":1}
CREDIT_LIMIT=96
LINE_LIMIT=384*1024
PNG_LIMIT=96*1024


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def stable(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


class ReadOnly:
    def __init__(self,proc):
        self.proc=proc
        self.credits=0
        self.calls=0
        self.buffer=bytearray()
        self.deadline=time.monotonic()+20.

    def line(self):
        while b"\n" not in self.buffer:
            left=self.deadline-time.monotonic()
            if left<=0 or not select.select([self.proc.stdout],[],[],left)[0]:
                raise RuntimeError("local MCP lifetime exceeded")
            chunk=os.read(self.proc.stdout.fileno(),65536)
            if not chunk:
                raise RuntimeError("local MCP closed before its response")
            self.buffer.extend(chunk)
            if len(self.buffer)>LINE_LIMIT:
                raise RuntimeError("bounded MCP reply exceeded the line limit")
        first,_,rest=self.buffer.partition(b"\n")
        self.buffer=rest
        return json.loads(first)

    def call(self,tool,args,expected=None):
        # Budget is priced even for an error and never uses wall-time refill.
        assert tool in COST and self.credits+COST[tool]<=CREDIT_LIMIT,tool
        assert "quality" not in args,"this fixture uses only the fixed-cost validate"
        self.credits+=COST[tool]
        self.calls+=1
        req=stable({"jsonrpc":"2.0","id":self.calls,"method":"tools/call",
                    "params":{"name":tool,"arguments":args,"_meta":META}})+b"\n"
        assert len(req)<4096 and self.proc.stdin.write(req)==len(req)
        self.proc.stdin.flush()
        response=self.line()
        assert response["id"]==self.calls and "error" not in response,response
        r=response["result"]
        blocks=r["content"]
        assert 1<=len(blocks)<=3 and blocks[0]["type"]=="text"
        body=json.loads(blocks[0]["text"])
        assert r["structuredContent"]==body and r["isError"] is (expected is not None)
        if expected is not None:
            assert (body["error"]["code"],body["error"]["path"])==expected,body
            assert len(blocks)==1, "refusal returned a preview"
            return body,[]
        frames=[]
        for b in blocks[1:]:
            assert b["type"]=="image" and b["mimeType"]=="image/png"
            image=base64.b64decode(b["data"],validate=True)
            assert 24<=len(image)<=PNG_LIMIT
            assert image[:8]==b"\x89PNG\r\n\x1a\n" and struct.unpack_from(">II",image,16)==(W,H)
            frames.append(image)
        return body,frames


@contextmanager
def connection(engine,scene,scratch):
    with tempfile.TemporaryFile(dir=scratch) as errors:
        p=subprocess.Popen([str(engine),"mcp","--scene",str(scene)],
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=errors,bufsize=0)
        client=ReadOnly(p)
        try:
            yield client
            assert not client.buffer
            p.stdin.close()
            assert p.wait(timeout=4)==0
            errors.seek(0)
            assert not errors.read(1024)
            assert not p.stdout.read(1)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=4)
            p.stdout.close()
            if not p.stdin.closed:
                p.stdin.close()


def one(client,tool,args):
    body,frames=client.call(tool,args)
    assert not frames,tool
    return body


def verify_status(meta,handle,rev):
    assert (meta["scene_id"],meta["revision"],meta["undo_depth"],meta["redo_depth"])==(handle,rev,0,0)


def read_pair(client,handle,rev):
    out=[]
    for yaw in VIEWS:
        meta,imgs=client.call("scene_preview",{"scene_id":handle,"yaw_deg":yaw,"width":W,"height":H})
        verify_status(meta,handle,rev)
        assert (meta["yaw_deg"],meta["width"],meta["height"])==(yaw,W,H)
        image,=imgs
        assert len(image)==meta["png_bytes"]
        out.append((meta["camera"],image))
    return tuple(out)


def batch(material):
    return {"version":1,"commands":[{"op":"modify_object","id":ACTOR,"material":material}]}


def payload(handle,rev,edit):
    return {"scene_id":handle,"expected_revision":rev,"batch":edit,
            "width":W,"height":H,"yaw_degrees":list(VIEWS)}


def draft(client,handle,rev,edit):
    meta,imgs=client.call("scene_preview_draft",payload(handle,rev,edit))
    verify_status(meta,handle,rev)
    assert meta["proposed"] is True and meta["changed"] is True
    assert (meta["width"],meta["height"])==(W,H)
    assert len(meta["views"])==len(imgs)==2
    out=[]
    for i,(yaw,x,image) in enumerate(zip(VIEWS,meta["views"],imgs,strict=True),1):
        assert (x["yaw_deg"],x["content_index"],x["png_bytes"])==(yaw,i,len(image))
        out.append((x["camera"],image))
    return tuple(out),meta["geometry"]


def snapshot(client,handle,rev):
    q=one(client,"scene_inspect",{"scene_id":handle,"full":True})
    verify_status(q,handle,rev)
    assert q["complete_project"] is True
    return q


def validated(client,handle,rev,edit=None):
    args={"scene_id":handle}
    if edit is not None:
        args["batch"]=edit
    q=one(client,"scene_validate",args)
    verify_status(q,handle,rev)
    assert q["valid"] is True and q["proposed"] is (edit is not None)
    return q["geometry"]


def run(args,data=None):
    p=subprocess.run([str(x) for x in args],input=data,capture_output=True,timeout=8)
    assert p.returncode==0,(p.returncode,p.stderr[-500:].decode(errors="replace"))
    return p.stdout


def rgb(png,ffmpeg):
    pixels=run([ffmpeg,"-hide_banner","-v","error","-threads","1","-f","image2pipe",
                "-vcodec","png","-i","pipe:0","-frames:v","1","-f","rawvideo",
                "-pix_fmt","rgb24","-threads","1","pipe:1"],png)
    assert len(pixels)==W*H*3
    return pixels


def finish_view_arrays(pairs,ffmpeg):
    cameras=tuple(x[0] for x in pairs["baseline"])
    pixels={}
    for name,pair in pairs.items():
        if tuple(x[0] for x in pair)!=cameras:
            raise ValueError("mismatched_actual_cameras")
        pixels[name]=tuple(rgb(x[1],ffmpeg) for x in pair)
    return pixels


def decide(base,target,candidates):
    """Exact RGB8 L1 plus zero unexpected changed pixels, per fixed view."""
    assert len(base)==len(target)==len(VIEWS)==2 and len(candidates)==2
    totals=[]
    supports=[]
    for before,want in zip(base,target,strict=True):
        assert len(before)==len(want)==W*H*3
        totals.append(sum(abs(a-b) for a,b in zip(before,want,strict=True)))
        supports.append(bytes(before[k:k+3]!=want[k:k+3] for k in range(0,len(before),3)))
    scores={}
    for name,pair in candidates.items():
        l1=[];off=[]
        assert len(pair)==2
        for before,want,got,mask in zip(base,target,pair,supports,strict=True):
            assert len(got)==len(want)==len(before)
            l1.append(sum(abs(a-b) for a,b in zip(got,want,strict=True)))
            off.append(sum(not mask[k//3] and before[k:k+3]!=got[k:k+3] for k in range(0,len(got),3)))
        better=tuple(y for y,s,e in zip(VIEWS,l1,totals,strict=True) if s<e)
        worse=tuple(y for y,s,e in zip(VIEWS,l1,totals,strict=True) if s>e)
        if worse and better:
            state="other_view_worse"
        elif any(off):
            state="off_target_change"
        elif len(better)!=2:
            state="no_improvement"
        else:
            state="eligible"
        scores[name]={"state":state,"l1_rgb8":l1,"off_target_pixels":off,
                      "better_yaws":list(better),"worse_yaws":list(worse)}
    pool=[(name,s["l1_rgb8"]) for name,s in scores.items() if s["state"]=="eligible"]
    winner=None
    if not pool:
        statuses={s["state"] for s in scores.values()}
        status=next(x for x in ("other_view_worse","off_target_change","no_improvement") if x in statuses)
    elif len(pool)==1:
        status,winner="winner",pool[0][0]
    else:
        (a,x),(b,y)=pool
        if x==y:
            status="tie"
        elif all(p<q for p,q in zip(x,y,strict=True)):
            status,winner="winner",a
        elif all(q<p for p,q in zip(x,y,strict=True)):
            status,winner="winner",b
        else:
            status="no_strict_domination"
    return {"outcome":status,"winner":winner,"baseline_l1_rgb8":totals,
            "target_changed_pixels":[sum(x) for x in supports],"candidates":scores}


def derive(original,material):
    scenario=copy.deepcopy(original)
    actor,=[q for q in scenario["objects"] if q["id"]==ACTOR]
    actor["material"]=material.copy()
    # An independent source projection checks every non-target field, rather
    # than inferring geometry equality from unchanged vertex counts.
    baseline=copy.deepcopy(original)
    base_actor,=[q for q in baseline["objects"] if q["id"]==ACTOR]
    base_actor.pop("material")
    projection=copy.deepcopy(scenario)
    proj_actor,=[q for q in projection["objects"] if q["id"]==ACTOR]
    proj_actor.pop("material")
    assert stable(projection)==stable(baseline)
    return scenario


def decode_glb(raw):
    assert 0<len(raw)<768*1024
    m,v,n,jl,jt=struct.unpack_from("<5I",raw)
    assert (m,v,n,jt)==(0x46546c67,2,len(raw),0x4e4f534a)
    doc=json.loads(raw[20:20+jl])
    bl,bt=struct.unpack_from("<2I",raw,20+jl)
    assert bt==0x004e4942 and 28+jl+bl==len(raw)
    assert not {"images","textures","extensions","cameras","animations","skins"} & doc.keys()
    assert doc["nodes"]==[{"mesh":i} for i in range(len(doc["meshes"]))]
    mat=doc.pop("materials")
    vc=tc=0
    for i,mesh in enumerate(doc["meshes"]):
        p,=mesh["primitives"]
        assert p["mode"]==4 and p["material"]==i and set(p["attributes"])=={"POSITION","NORMAL"}
        a=doc["accessors"]
        pos,norm,idx=(a[p["attributes"]["POSITION"]],a[p["attributes"]["NORMAL"]],a[p["indices"]])
        assert pos["count"]==norm["count"] and idx["count"]%3==0
        vc+=pos["count"]
        tc+=idx["count"]//3
    assert (len(mat),vc,tc)==(16,12118,23756)
    # The BIN chunk here has only authored position/normal/index data and
    # canonical geometry padding. Keep it exact, not merely its lengths.
    return stable(doc),raw[28+jl:],mat


def geometry_controls(engine,original,scenes,scratch):
    def exported(label):
        out=scratch/f"{label}.glb"
        run([engine,"export","--scene",scenes[label],"--out",out])
        return decode_glb(out.read_bytes())
    a,b,m=exported("baseline")
    node,=[i for i,q in enumerate(original["objects"]) if q["id"]==ACTOR]
    for n,material in {"target":TARGET,**CHOICES}.items():
        x,y,ms=exported(n)
        assert (x,y)==(a,b), (n,"geometry_bytes_changed")
        assert all(old==new for i,(old,new) in enumerate(zip(m,ms,strict=True)) if i!=node)
        q=ms[node]["pbrMetallicRoughness"]
        assert ms[node]!=m[node] and set(q)=={"baseColorFactor","roughnessFactor","metallicFactor"}
        assert all(abs(s-t)<1e-6 for s,t in zip(q["baseColorFactor"],[*material["base_color"],1.],strict=True))
        assert abs(q["roughnessFactor"]-material["roughness"])<1e-6
        assert abs(q["metallicFactor"]-material["metallic"])<1e-6

    # Genuine geometry RED without another preview: an independently exported
    # equal-count synthetic translation must fail the exact geometry guard.
    changed=copy.deepcopy(original)
    changed["objects"][node]["position"][0]+=.05
    negative=scratch/"geometry-negative.scene.json"
    negative.write_bytes(stable(changed))
    out=scratch/"geometry-negative.glb"
    run([engine,"export","--scene",negative,"--out",out])
    x,y,_=decode_glb(out.read_bytes())
    assert (x,y)!=(a,b) and len(y)==len(b), "same-count translation escaped geometry guard"
    return {"position_normal_index_binary_sha256":sha(b),"vertices":12118,"triangles":23756,
            "unchanged_in_all_material_variants":True,"same_count_translation_rejected":True}


def exercise(engine,ffmpeg):
    input_bytes=STUDIO.read_bytes()
    assert sha(input_bytes)==STUDIO_SHA and TARGET not in CHOICES.values()
    source=json.loads(input_bytes)
    with tempfile.TemporaryDirectory(prefix="rozz-reference-selection-") as d:
        work=Path(d)
        scenes={"baseline":STUDIO}
        for name,mat in {"target":TARGET,**CHOICES}.items():
            dest=work/f"{name}.scene.json"
            dest.write_bytes(stable(derive(source,mat)))
            scenes[name]=dest
        fixed_inputs={n:sha(p.read_bytes()) for n,p in scenes.items()}
        geometry=geometry_controls(engine,source,scenes,work)

        # The reference uses ordinary previews in its own process from an
        # explicit, already fixed synthetic input. There is no apply call.
        with connection(engine,scenes["target"],work) as reference:
            h=one(reference,"scene_open",{})["scene_id"]
            saved=snapshot(reference,h,0)
            target_shape=validated(reference,h,0)
            target_pair=read_pair(reference,h,0)
            assert snapshot(reference,h,0)==saved
            one(reference,"scene_close",{"scene_id":h})
            target_budget={"calls":reference.calls,"no_refill_credits":reference.credits}

        with connection(engine,STUDIO,work) as active:
            h=one(active,"scene_open",{})["scene_id"]
            original=snapshot(active,h,0)
            base_shape=validated(active,h,0)
            assert target_shape==base_shape
            before=read_pair(active,h,0)
            frames={"baseline":before,"target":target_pair}
            for name,mat in CHOICES.items():
                edit=batch(mat)
                assert validated(active,h,0,edit)==base_shape
                pair,shape=draft(active,h,0,edit)
                assert shape==base_shape
                frames[name]=pair
            stale,imgs=active.call("scene_preview_draft",payload(h,1,batch(CHOICES["near"])),
                                   ("revision_conflict","expected_revision"))
            assert not imgs
            assert snapshot(active,h,0)==original
            assert read_pair(active,h,0)==before
            one(active,"scene_close",{"scene_id":h})
            base_budget={"calls":active.calls,"no_refill_credits":active.credits}

        assert target_budget=={"calls":7,"no_refill_credits":19},target_budget
        assert base_budget=={"calls":14,"no_refill_credits":91},base_budget
        pixels=finish_view_arrays(frames,ffmpeg)
        base,reference_pair=pixels["baseline"],pixels["target"]
        actual={k:pixels[k] for k in CHOICES}
        assert all(actual["near"][i]!=actual["alternate"][i] and actual["near"][i]!=reference_pair[i]
                   and actual["alternate"][i]!=reference_pair[i] for i in range(2))
        choice=decide(base,reference_pair,actual)
        assert choice["outcome"]=="winner" and choice["winner"]=="near",choice
        assert all(s["state"]=="eligible" and min(s["l1_rgb8"])>0 for s in choice["candidates"].values()),choice
        a,b=(choice["candidates"][n]["l1_rgb8"] for n in ("near","alternate"))
        assert all(x<y for x,y in zip(a,b,strict=True))

        # Decision-only negative controls reuse already captured real RGB.
        # They do not publish images, create another draft or mutate project.
        negative={}
        negative["tie"]=decide(base,reference_pair,{"near":actual["near"],"equal_pixels":actual["near"]})
        negative["no_improvement"]=decide(base,reference_pair,{"same":base,"also_same":base})
        negative["other_view_worse"]=decide(base,(reference_pair[0],base[1]),actual)
        for code,value in negative.items():
            assert value["outcome"]==code and value["winner"] is None,value
        assert all(x["worse_yaws"]==[-18] for x in negative["other_view_worse"]["candidates"].values())
        negative["stale_revision"]=stale["error"]["code"]
        assert negative["stale_revision"]=="revision_conflict"
        assert fixed_inputs=={n:sha(p.read_bytes()) for n,p in scenes.items()}

    assert STUDIO.read_bytes()==input_bytes
    return {"scope":"standalone_studio_material_reference_not_aesthetic_ranking",
            "fixed_input_hashes":fixed_inputs,"views":list(VIEWS),"width":W,"height":H,
            "actual_cameras":[x[0] for x in frames["baseline"]],"draft_revision":0,
            "png_sha256":{k:[sha(x[1]) for x in q] for k,q in frames.items()},
            "geometry":geometry,"decision":choice,
            "negative_outcomes":{k:v if isinstance(v,str) else v["outcome"] for k,v in negative.items()},
            "main_budget":base_budget,"reference_budget":target_budget,
            "input_scene_revision_history_and_frames_unchanged":True,
            "no_apply_no_save_no_aesthetic_claim":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine",type=lambda p:Path(p).resolve())
    parser.add_argument("--ffmpeg",default="ffmpeg")
    args=parser.parse_args()
    print(json.dumps(exercise(args.engine,args.ffmpeg),indent=2,sort_keys=True))
