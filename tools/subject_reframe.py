#!/usr/bin/env python3
"""Verify one camera-only correction for an explicitly off-frame subject and visible keeper."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time

from camera_feedback import (
    EDGES, HEIGHT, WIDTH, FeedbackError, finite_f32, member_spans, mul, prepared_destination,
    publish, read_local, replace, require, sha, sub, dot,
)
from capture_cli_process import CaptureError, EXE_LIMIT, SCENE_LIMIT, fingerprint, require_unchanged
from subject_feedback import (
    Scene, analyze, counts_for, expanded_context_mask, export, projected_intervals, render, verify_partition,
)


SCHEMA = "rozz-subject-reframe-v1"
RECIPES = ("balanced_pair", "keeper_biased_pair")
MIN_PIXELS = 96
MIN_INSET = 8.0
DIRECTION_LIMIT = 2e-6
MAX_CHILDREN = 33                  # 3 views x (5 exports + 6 renders), often fewer by exact selection reuse
PROBE_DEADLINE = 30.0              # in addition to each existing R118 15 s child guard
RETRY_CODES = {"coordinate_scope","unsupported_camera","camera_precision","candidate_inset",
               "candidate_visibility","duplicate_proposal","scene_budget"}


class Refusal(FeedbackError):
    def __init__(self, code, message, **diagnostic):
        super().__init__(code,message)
        self.diagnostic = diagnostic


class Budget:
    def __init__(self):
        self.used = 0
        self.until = time.monotonic() + PROBE_DEADLINE

    def call(self, operation, *args):
        require(self.used < MAX_CHILDREN and time.monotonic() < self.until,
                "probe_budget","fixed child-count or wall guard exhausted")
        self.used += 1
        result = operation(*args)
        require(time.monotonic() < self.until,"probe_budget","fixed wall guard exhausted")
        return result


def roles_for(project, keeper):
    require(type(keeper) is str and keeper != "" and keeper != project.requested,
            "keeper_id","specify an existing object ID distinct from the subject")
    require(keeper in project.ids,"keeper_id","the specified keeper object is absent")
    all_ids=tuple(range(len(project.entries)))
    singletons=(project.target,project.ids.index(keeper))
    controls=[(all_ids,tuple(i for i in all_ids if i!=k),(k,),()) for k in singletons]
    return singletons,controls


class Project(Scene):
    def __init__(self, raw, target):
        super().__init__(raw,target)
        self.requested = target
        # Scene already validated these byte-preserved entries and unique IDs.
        self.ids = tuple(json.loads(entry)["id"] for entry in self.entries)
        # Retain exact original camera token spans. The two vector values
        # are the only textual ranges the correction may ever change.
        start,end=member_spans(self.text)["camera"]
        local=member_spans(self.text[start:end])
        self.vector_spans={k:(start+local[k][0],start+local[k][1]) for k in ("eye","target")}

    def vector_erased(self):
        return self.bom + replace(self.text,[(span,"null") for span in self.vector_spans.values()]).encode("utf-8")

    def edited(self, suggestion):
        patched=replace(self.text,[(span,json.dumps(suggestion[k],allow_nan=False,separators=(",",":")))
                                   for k,span in self.vector_spans.items()])
        return self.bom + patched.encode("utf-8")


def full_packet(exe, work, project, ids, controls, budget, expected_geometry=None):
    """Both selectors share identical full/empty runs, and any identical object subsets."""
    all_sets=tuple(dict.fromkeys(sel for role in controls for sel in role))
    inputs={}
    for i, subscene in enumerate(all_sets):
        path=work/f"view-{i}.scene.json"
        path.write_bytes(project.bytes_for(subscene))
        inputs[subscene]=path,counts_for(project,subscene)
    geo={sel:budget.call(export,exe,work,*inputs[sel]) for sel in all_sets if sel}
    for k,(full,rest,isolated,_) in zip(ids,controls,strict=True):
        verify_partition(geo[full],geo[rest],geo[isolated],project.counts,k)
    if expected_geometry is not None:
        require(geo==expected_geometry,"geometry_changed",
                "actual candidate full or partition PLY differs from the original exact generated geometry")
    shots={sel:budget.call(render,exe,work,*inputs[sel]) for sel in all_sets}
    require(len({frame[2] for frame in shots.values()})==1,"frame_encoding","CPU control color encoding changed")
    observations=[]
    for full,rest,isolated,empty in controls:
        fb=projected_intervals(geo[isolated].points(),project.view)
        context=expanded_context_mask(projected_intervals(geo[rest].points(),project.view),geo[rest].faces)
        frozen=dict(zip(("full","without_target","isolated_target","empty"),
                        (shots[full],shots[rest],shots[isolated],shots[empty]),strict=True))
        status,reason,_,receipt=analyze(frozen,fb,context)
        observations.append({"status":status,"reason":reason,
                             "rgb_sha256":{k:v[0]["pixel_sha256"] for k,v in frozen.items()},**receipt})
    return geo,observations


def pair_centers(points):
    lo=tuple(min(p[i] for p in points) for i in range(3))
    hi=tuple(max(p[i] for p in points) for i in range(3))
    return tuple((a+b)/2 for a,b in zip(lo,hi,strict=True)),math.dist(lo,hi)


def suggest(recipe, project, target_points, keeper_points):
    points=target_points+keeper_points
    center,diagonal=pair_centers(points)
    if recipe=="keeper_biased_pair":
        anchor,_=pair_centers(keeper_points)
        center=tuple(.75*a+.25*b for a,b in zip(center,anchor,strict=True))
    _,_,forward,right,up,focal=project.view
    x_room,y_room=WIDTH/2-MIN_INSET-2,HEIGHT/2-MIN_INSET-2
    distance=max(
        max(focal*abs(dot(rel,right))/x_room,focal*abs(dot(rel,up))/y_room,.15)-dot(rel,forward)
        for rel in (sub(p,center) for p in points)
    )+max(.02,.015*diagonal)
    require(distance > .02,"camera_precision","cannot fit both objects at a representable look distance")
    return {"eye":[finite_f32(x) for x in sub(center,mul(forward,distance))],
            "target":[finite_f32(x) for x in center]}


def inset(project, points, role):
    p=projected_intervals(points,project.view)
    require(p is not None,"candidate_inset",f"{role} support crosses the guarded near plane")
    sides=(min(v[0] for v in p),WIDTH-max(v[2] for v in p),min(v[1] for v in p),HEIGHT-max(v[3] for v in p))
    require(min(sides)>=MIN_INSET,"candidate_inset",f"{role} full projected support is not safely inside the proposed frame")
    return dict(zip(EDGES,sides,strict=True))


def geometry_report(geo, controls):
    all_ids=controls[0][0]
    return {"full":geo[all_ids].sha256,
            "without_target":geo[controls[0][1]].sha256,"target_only":geo[controls[0][2]].sha256,
            "without_keeper":geo[controls[1][1]].sha256,"keeper_only":geo[controls[1][2]].sha256}


def new_project(raw, subject):
    try:
        return Project(raw,subject)
    except (UnicodeError, RecursionError, OverflowError, CaptureError, json.JSONDecodeError) as exc:
        raise FeedbackError("invalid_scene","ambiguous or invalid input scene") from exc


def diagnose(engine, source, subject, keeper, out=None):
    destination=prepared_destination(out)
    exe=fingerprint(engine,expected=None,limit=EXE_LIMIT)
    source=source.expanduser().absolute()
    raw,original_stamp=read_local(source,SCENE_LIMIT,"scene_input")
    base=new_project(raw,subject)
    ids,controls=roles_for(base,keeper)
    budget=Budget()

    def verify():
        observed,stamp=read_local(source,SCENE_LIMIT,"source_changed")
        require(stamp==original_stamp and observed==raw,"source_changed","original scene changed; not writing the candidate",
                invalid=True)

    attempts=[]
    chosen=None
    with tempfile.TemporaryDirectory(prefix="rozz-subject-reframe-") as directory:
        work=Path(directory).resolve()
        first=work/"original"
        first.mkdir()
        geo,before=full_packet(exe["path"],first,base,ids,controls,budget)
        baseline=dict(zip(("target","keeper"),before,strict=True))
        if before[0]["status"]!="outside_frame":
            raise Refusal("target_not_proven_off_frame","the named target is not certified outside the current view",
                          original=baseline)
        kept=before[1]["certified_visible_lower_bound_pixels"]
        if before[1]["status"]!="visible_lower_bound" or kept<MIN_PIXELS:
            raise Refusal("keeper_not_certified","the named keeper lacks a usable original visibility lower bound",
                          original=baseline)
        required_keeper=max(MIN_PIXELS,(kept+1)//2)
        pts=[geo[controls[i][2]].points() for i in range(2)]
        proposed=set()
        for recipe in RECIPES:
            attempt={"recipe":recipe,"status":"rejected"}
            try:
                payload=base.edited(suggest(recipe,base,*pts))
                require(payload not in proposed,"duplicate_proposal","camera recipe rounded to an already checked proposal")
                proposed.add(payload)
                require(len(payload)<=SCENE_LIMIT,"scene_budget","camera edit cannot fit the existing saved scene byte cap")
                candidate=new_project(payload,subject)
                require(base.vector_erased()==candidate.vector_erased()
                        and base.view[5]==candidate.view[5]
                        and math.dist(base.view[2],candidate.view[2])<=DIRECTION_LIMIT,
                        "camera_precision","eye/target edit cannot preserve the original camera direction and FOV")
                margins=[inset(candidate,p,role) for p,role in zip(pts,("target","keeper"),strict=True)]
                slot=work/recipe
                slot.mkdir()
                _,views=full_packet(exe["path"],slot,candidate,ids,controls,budget,expected_geometry=geo)
                observed=dict(zip(("target","keeper"),views,strict=True))
                target_lb,keeper_lb=[v["certified_visible_lower_bound_pixels"] for v in views]
                attempt.update({"target_certified_pixels":target_lb,"keeper_certified_pixels":keeper_lb})
                require(all(v["status"]=="visible_lower_bound" for v in views)
                        and target_lb>=MIN_PIXELS and keeper_lb>=required_keeper,
                        "candidate_visibility","actual exclusive CPU lower bounds cannot confirm both named subjects")
                chosen=payload,{"recipe":recipe,"camera":candidate.camera,"scene_sha256":sha(payload),
                                "min_each_side_projected_inset_px":MIN_INSET,
                                "projected_inset_px":dict(zip(("target","keeper"),margins,strict=True)),
                                "visibility":observed,"only_eye_and_target_value_bytes_changed":True}
                attempt["status"]="verified"
                attempts.append(attempt)
                break
            except FeedbackError as exc:
                if exc.code not in RETRY_CODES:
                    raise
                attempts.append({**attempt,"code":exc.code,"reason":str(exc)})
        if chosen is None:
            raise Refusal("no_verified_candidate","neither bounded camera proposal retained both certified subjects",
                          original=baseline,attempts=attempts)
    # Complete all probes and clean their files before optional final publication.
    require_unchanged(exe,limit=EXE_LIMIT)
    payload,result=chosen
    if destination is None:
        verify()
    else:
        publish(payload,destination,verify)
    return {
        "ok":True,"schema":SCHEMA,"scope":"bounded_off_frame_camera_only_cpu",
        "status":"verified_camera_candidate","object":subject,"control":keeper,
        "engine_sha256":exe["sha256"],"source_sha256":sha(raw),"dimensions":[WIDTH,HEIGHT],
        "original":baseline,"required_certified_pixels":{"target":MIN_PIXELS,"keeper":required_keeper},
        "attempts":attempts,"child_calls":budget.used,
        "identical_full_and_control_geometry_ply_sha256":geometry_report(geo,controls),
        "candidate":result,"publication":str(destination[0]) if destination is not None else None,
        "unmeasured":{"total_visibility":None,"occlusion":None,"depth":None,"quality_score":None,
                      "physical_gpu":None,"native_windows":None,"ue5":None},
    }


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace,self.dest,None) is not None:
            parser.error(f"{option_string} can be provided only once")
        setattr(namespace,self.dest,values)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--engine",type=Path,required=True,action=Once)
    parser.add_argument("--scene",type=Path,required=True,action=Once)
    parser.add_argument("--object",required=True,action=Once,help="off-frame subject's exact ID")
    parser.add_argument("--control",required=True,action=Once,help="distinct keeper object's exact ID")
    parser.add_argument("--out",type=Path,action=Once,help="explicit new .scene.json only; default is dry run")
    args=parser.parse_args()
    try:
        answer=diagnose(args.engine,args.scene,args.object,args.control,args.out)
    except (ValueError,OSError,RecursionError,OverflowError) as exc:
        typed=isinstance(exc,FeedbackError)
        status="invalid" if typed and exc.invalid else "inconclusive"
        details=exc.diagnostic if isinstance(exc,Refusal) else {}
        print(json.dumps({"ok":False,"schema":SCHEMA,"status":status,"code":exc.code if typed else "local_evidence_unavailable",
                          "message":str(exc),"publication":None,**details},
                         ensure_ascii=True,allow_nan=False),file=sys.stderr)
        return 2 if status=="invalid" else 3
    print(json.dumps(answer,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(",",":")))
    return 0


if __name__=="__main__":
    sys.exit(main())
