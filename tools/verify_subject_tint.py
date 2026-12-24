#!/usr/bin/env python3
"""Read-only acceptance of one exact base-color factor edit with actual CPU evidence."""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
import struct
import sys
import tempfile

from camera_feedback import (
    HEIGHT, WIDTH, FeedbackError, engine_reply, member_spans, read_local, replace, require, sha, skip_ws,
)
from capture_cli_process import CaptureError, EXE_LIMIT, SCENE_LIMIT, fingerprint, require_unchanged
from subject_feedback import (
    Scene, analyze, counts_for, expanded_context_mask, export, projected_intervals, render, verify_partition,
)


SCHEMA = "rozz-subject-tint-acceptance-v1"
MIN_CHANGED = 16
COLOR_TOKEN_LIMIT = 128
KEYS = ("full", "without_target", "isolated_target", "empty")


class TintError(FeedbackError):
    def __init__(self, status, code, message, **facts):
        super().__init__(code,message)
        self.status = status
        self.facts = facts


def check(condition, status, code, message, **facts):
    if not condition:
        raise TintError(status,code,message,**facts)


def numeric(text, label):
    def reject_constant(_):
        raise ValueError("nonfinite factor")
    try:
        if len(text)>COLOR_TOKEN_LIMIT or not text.isascii():
            raise ValueError("RGB token outside bound")
        row=json.loads(text,parse_float=Decimal,parse_int=Decimal,parse_constant=reject_constant)
        if (type(row) is not list or len(row)!=3
                or any(type(v) is not Decimal or not v.is_finite() or not 0<=v<=1 for v in row)):
            raise ValueError("expected three finite factors in [0,1]")
        return tuple(row)
    except (ValueError, RecursionError, ArithmeticError) as exc:
        raise TintError("wrong_edit","invalid_rgb",f"{label}: expected three bounded JSON decimal factors in [0,1]") from exc


def float32_expected(v):
    """Round an exact nonnegative Decimal to an IEEE binary32 word; ties to even."""
    if v < Decimal("1e-50"):
        return 0                      # below half the smallest subnormal
    a,b=v.as_integer_ratio()
    e=a.bit_length()-b.bit_length()
    below_power = a < (b << e) if e >= 0 else (a << -e) < b
    if below_power:
        e -= 1
    shift=149 if e< -126 else (23-e)
    q,r=divmod(a<<shift,b)
    if 2*r>b or (2*r==b and q&1):
        q+=1
    return q if e< -126 else ((e+127)<<23) + q - (1<<23)


class Authored(Scene):
    def __init__(self, raw, target):
        super().__init__(raw,target)
        a,b=self.array
        area=self.text[a:b]
        next_value=skip_ws(area,1)
        for i,entry in enumerate(self.entries):
            require(area.startswith(entry,next_value),"invalid_scene","bounded native array offsets do not match")
            if i==self.target:
                break
            after=skip_ws(area,next_value+len(entry))
            require(area[after:after+1]==",","invalid_scene","unexpected native object array boundary")
            next_value=skip_ws(area,after+1)
        obj=a+next_value
        lo,hi=member_spans(entry)["material"]
        c,d=member_spans(entry[lo:hi])["base_color"]
        span=(obj+lo+c,obj+lo+d)
        self.author_rgb=numeric(self.text[slice(*span)],"authored native base_color")
        self.masked=self.bom+replace(self.text,[(span,"null")]).encode("utf-8")


class Controls:
    """The same exact local bytes share a child result, not a purported equivalent scene."""
    def __init__(self, exe, directory):
        self.exe,self.directory=exe,directory
        self.paths,self.geometry,self.frames={},{},{}

    def path(self, raw):
        if raw not in self.paths:
            name=self.directory/f"control-{len(self.paths)}.scene.json"
            name.write_bytes(raw)
            self.paths[raw]=name
        return self.paths[raw]

    def native_f32(self, project, name):
        reply=engine_reply(self.exe,self.directory,"inspect","--scene",self.path(project.raw))
        scene=reply.get("scene")
        require(type(scene) is dict and type(scene.get("objects")) is list
                and len(scene["objects"])==len(project.entries),"inspect_receipt","invalid authored native inspect receipt")
        obj=scene["objects"][project.target]
        require(type(obj) is dict and obj.get("id")==name and type(obj.get("material")) is dict,
                "inspect_receipt","inspect receipt did not name the intended material owner")
        v=obj["material"].get("base_color")
        require(type(v) is list and len(v)==3 and all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=1 for x in v),
                "inspect_receipt","inspect did not return three finite native f32 factors")
        # Engine inspect serializes native f32 values, not the original JSON
        # decimals. Its round-trippable float words are checked independently.
        w=tuple(struct.unpack("<I",struct.pack("<f",x))[0] for x in v)
        normalized=tuple(x & 0x7fffffff for x in w)
        require(normalized==tuple(map(float32_expected,project.author_rgb)),
                "native_precision","engine did not report the expected authored f32 color")
        return w, normalized

    def ply(self, raw, counts):
        p=self.path(raw)
        if p not in self.geometry:
            self.geometry[p]=export(self.exe,self.directory,p,counts)
        return self.geometry[p]

    def png(self, raw, counts):
        p=self.path(raw)
        if p not in self.frames:
            self.frames[p]=render(self.exe,self.directory,p,counts)
        return self.frames[p]


def sides(project):
    all_rows=tuple(range(len(project.entries)))
    sets=(all_rows,tuple(x for x in all_rows if x!=project.target),(project.target,),())
    return [(project.bytes_for(sel),counts_for(project,sel)) for sel in sets]


def inspect_wire(words):
    return [f"{n:08x}" for n in words]


def joint_difference(before, after, target_bounds, mask):
    """Actual frame differences jointly certified at the same target-owned samples."""
    evidence={}
    for label,frames in (("before",before),("after",after)):
        status,reason,_,facts=analyze(frames,target_bounds,mask)
        evidence[label]={"visibility_status":status,"reason":reason,
                         "certified_visible_lower_bound_pixels":facts["certified_visible_lower_bound_pixels"],
                         "full_without_impact_pixels":facts["full_without_rgb_changed_pixels"],
                         "isolated_subject_pixels":facts["isolated_target_rgb_changed_pixels"],
                         "rgb_sha256":{k:v[0]["pixel_sha256"] for k,v in frames.items()}}

    old,ret,ia,sky=(before[k][1] for k in KEYS)
    new,new_ret,ib,new_sky=(after[k][1] for k in KEYS)
    require(ret==new_ret and sky==new_sky,"control_disagreement","unchanged background/retained view did not reproduce")
    changed=joint=max_delta=0
    witnesses=[]
    for n in range(WIDTH*HEIGHT):
        p=slice(n*3,n*3+3)
        f,g=old[p],new[p]
        if f==g:
            continue
        changed+=1
        if (target_bounds is not None and mask is not None and mask[n]==0
                and ret[p]==sky[p] and f==ia[p] and g==ib[p] and f!=sky[p] and g!=sky[p]):
            joint+=1
            max_delta=max(max_delta,max(abs(x-y) for x,y in zip(f,g,strict=True)))
            if len(witnesses)<8:
                witnesses.append({"pixel_xy":[n%WIDTH,n//WIDTH],"before_rgb8":list(f),"after_rgb8":list(g)})
    return {"controls":evidence,"actual_full_rgb_changed_pixels":changed,
            "jointly_certified_target_rgb_changed_pixels":joint,
            "unattributed_full_rgb_changed_pixels":changed-joint,
            "joint_max_8bit_channel_delta":max_delta,"changed_witnesses":witnesses,
            "minimum_jointly_certified_pixels":MIN_CHANGED}


def authored(raw, name, candidate=False):
    try:
        return Authored(raw,name)
    except FeedbackError as exc:
        if candidate:
            raise TintError("wrong_edit","candidate_outside_profile",
                            "candidate no longer admits the same named native material scope") from exc
        raise
    except (UnicodeError,CaptureError,RecursionError,OverflowError,json.JSONDecodeError) as exc:
        raise TintError("wrong_edit" if candidate else "inconclusive",
                        "invalid_scene","ambiguous or invalid input scene") from exc


def diagnose(engine, before, candidate, name, rgb):
    requested=numeric("["+rgb+"]","requested RGB")
    exe=fingerprint(engine,expected=None,limit=EXE_LIMIT)
    left,right=before.expanduser().absolute(),candidate.expanduser().absolute()
    one,ls=read_local(left,SCENE_LIMIT,"before_input")
    two,rs=read_local(right,SCENE_LIMIT,"candidate_input")
    hashes={"before_sha256":sha(one),"candidate_sha256":sha(two)}
    a,b=authored(one,name),authored(two,name,candidate=True)
    check(a.masked==b.masked,"wrong_edit","non_target_bytes_changed",
          "bytes outside the requested object's base_color value changed (format changes are not ignored)",**hashes)
    check(b.author_rgb==requested,"wrong_edit","requested_rgb_mismatch",
          "candidate does not contain the exact requested authored RGB numbers",**hashes)
    check(a.author_rgb!=b.author_rgb,"wrong_edit","authored_color_noop","authored target color did not change",**hashes)

    def verify_inputs():
        for path,raw,seen in ((left,one,ls),(right,two,rs)):
            data,stamp_seen=read_local(path,SCENE_LIMIT,"source_changed")
            require(data==raw and stamp_seen==seen,"source_changed","an input changed during observation")
        require_unchanged(exe,limit=EXE_LIMIT)

    before_controls,after_controls=sides(a),sides(b)
    require(before_controls[1]==after_controls[1] and before_controls[3]==after_controls[3],
            "control_disagreement","retained and empty controls must be the same exact native bytes")
    with tempfile.TemporaryDirectory(prefix="rozz-subject-tint-") as directory:
        pool=Controls(exe["path"],Path(directory).resolve())
        old_words,old_native=pool.native_f32(a,name)
        new_words,new_native=pool.native_f32(b,name)
        words={"before_f32_word_hex":inspect_wire(old_words),"candidate_f32_word_hex":inspect_wire(new_words)}
        check(old_native!=new_native,"wrong_edit","native_color_noop",
              "authored decimals do not change the native f32 color",**hashes,**words)

        ga,gb=[tuple(pool.ply(*values) for values in choices[:3]) for choices in (before_controls,after_controls)]
        verify_partition(*ga,a.counts,a.target)
        verify_partition(*gb,b.counts,b.target)
        require(ga==gb,"generated_geometry_changed","full or control generated P/N/index bytes changed")
        fa,fb=[dict(zip(KEYS,(pool.png(*values) for values in choices),strict=True))
               for choices in (before_controls,after_controls)]
        require(len({frame[2] for group in (fa,fb) for frame in group.values()})==1,
                "frame_encoding","actual paired CPU frames do not share the same color encoding")
        bounds=projected_intervals(ga[2].points(),a.view)
        mask=expanded_context_mask(projected_intervals(ga[1].points(),a.view),ga[1].faces)
        evidence=joint_difference(fa,fb,bounds,mask)

    verify_inputs()
    extra={"authored_edit_verified":True,"generated_geometry_unchanged":True,
           "identical_full_and_control_geometry_ply_sha256":dict(zip(KEYS[:3],(v.sha256 for v in ga),strict=True)),
           "evidence":evidence,**words,**hashes}
    check(all(evidence["controls"][k]["visibility_status"]=="visible_lower_bound" for k in ("before","after")),
          "inconclusive","target_not_certified_both",
          "the exact edit was recognized; the subject did not supply certified visibility in both frames",**extra)
    check(evidence["jointly_certified_target_rgb_changed_pixels"]>=MIN_CHANGED,
          "inconclusive","insufficient_target_rgb_change",
          "the exact edit was recognized; too few jointly certified target pixels change in the actual frames",**extra)
    check(evidence["unattributed_full_rgb_changed_pixels"]==0,
          "inconclusive","unattributed_rgb_changes",
          "some changed full-frame pixels lack joint target certification; they could overlap other geometry",**extra)
    return {
        "ok":True,"schema":SCHEMA,"scope":"single_opaque_base_color_factor_edit_fixed_cpu_view",
        "status":"verified_edit","object":name,"field":"material.base_color","engine_sha256":exe["sha256"],
        "expected_authored_rgb_decimal":[str(x) for x in requested],"dimensions":[WIDTH,HEIGHT],
        "non_target_bytes_identical":True,"same_authored_camera_light":True,"publication":None,
        "unmeasured":{"occlusion":None,"total_visibility":None,"depth":None,"aesthetic_quality":None,
                      "physical_gpu":None,"native_windows":None,"ue5":None},**extra,
    }


class Once(argparse.Action):
    def __call__(self,parser,namespace,values,option_string=None):
        if getattr(namespace,self.dest,None) is not None:
            parser.error(f"{option_string} can be provided only once")
        setattr(namespace,self.dest,values)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--engine",type=Path,required=True,action=Once)
    parser.add_argument("--before",type=Path,required=True,action=Once)
    parser.add_argument("--candidate",type=Path,required=True,action=Once)
    parser.add_argument("--object",required=True,action=Once)
    parser.add_argument("--rgb",required=True,action=Once,help="exact JSON decimal factors as R,G,B")
    args=parser.parse_args()
    try:
        result=diagnose(args.engine,args.before,args.candidate,args.object,args.rgb)
    except (ValueError,OSError,RecursionError,OverflowError) as exc:
        typed=isinstance(exc,TintError)
        status=exc.status if typed else "inconclusive"
        details=exc.facts if typed else {}
        code=exc.code if isinstance(exc,FeedbackError) else "local_evidence_unavailable"
        print(json.dumps({"ok":False,"schema":SCHEMA,"status":status,"code":code,"message":str(exc),
                          "publication":None,**details},ensure_ascii=True,allow_nan=False),file=sys.stderr)
        return 2 if status=="wrong_edit" else 3
    print(json.dumps(result,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":")))
    return 0


if __name__=="__main__":
    sys.exit(main())
