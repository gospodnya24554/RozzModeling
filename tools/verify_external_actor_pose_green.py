#!/usr/bin/env python3
"""Exercise the actual R129 CLI, independently decode wire format and pixels."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct

import numpy as np
from PIL import Image

from verify_external_actor_pose import BASE_ELF, BO_GLB, HEIGHT, JOINT, TIME, WIDTH, call, good, sha

EDIT = "pose-external-actor"
VIEW = "render-external-actor-pose"
ACTOR = "--actor-project"
KEY = ("--clip", "Walk", "--key", "12")
ANGLE = ("--joint", JOINT, "--local-z-deg")
DIMS = ("--width", WIDTH, "--height", HEIGHT)
V1 = struct.Struct("<8sI3f")
V2 = struct.Struct("<8sI3f3If")
KEY_WORD = 0x3E9A40ED
AT = (0.375, 0., -0.125)


def color(path):
    with Image.open(path) as rgba:
        assert rgba.size == (WIDTH, HEIGHT)
        return np.asarray(rgba.convert("RGB"))


def exact_header(path, blob, angle=0., xyz=(0.,0.,0.)):
    if angle:
        expected = V2.pack(b"RZACTR2\0",len(blob),*xyz,12,78,KEY_WORD,angle)
    else:
        expected = V1.pack(b"RZACTR1\0",len(blob),*xyz)
    assert path.read_bytes() == expected + blob, path


def verify(exe, bo, evidence, out, travel=None):
    assert sha(bo) == BO_GLB
    issued = json.loads((evidence / "frozen-cli" / "red-cli.json").read_text())
    assert issued["frozen_exe_sha256"] == BASE_ELF
    oracle = evidence / "independent"
    orc = json.loads((oracle / "oracle.json").read_text())
    controls = issued["original_clip_controls"]
    frozen_png = evidence / "frozen-key" / "key12.png"
    out.mkdir()
    temp = out / "input-before-move"
    temp.mkdir()
    project_dir = out / "projects"
    project_dir.mkdir()
    raw = temp / "original.glb"
    asset = bo.read_bytes()
    raw.write_bytes(asset)
    base = temp / "neutral.rzactor"
    good(call(exe,"place-external-actor","--asset",raw,"--translate","0,0,0","--out",base))
    exact_header(base,asset)
    target0 = base.rename(project_dir / "neutral.rzactor")
    raw.unlink()
    temp.rmdir()

    forms = {"neutral": (target0, 0.)}
    for ang in ("+5","-5","+10","-10","0","-0"):
        target = project_dir / ("angle" + ang + ".rzactor")
        got = good(call(exe,EDIT,ACTOR,target0,*KEY,*ANGLE,ang,"--out",target))
        f = float(ang)
        assert (got["pose_saved"], got["pose_baked"], got["local_z_deg"]) == (bool(f),False,f),got
        assert got["time_seconds"] == TIME
        exact_header(target,asset,f)
        forms[ang] = (target,f)
    clear = project_dir / "clear.rzactor"
    result = good(call(exe,EDIT,ACTOR,forms["+5"][0],"--clear","--out",clear))
    assert not result["pose_saved"]
    assert clear.read_bytes() == target0.read_bytes()
    forms["clear"]=(clear,0.)
    abs_five = project_dir / "replaced.rzactor"
    good(call(exe,EDIT,ACTOR,forms["-10"][0],*KEY,*ANGLE,"+5","--out",abs_five))
    assert abs_five.read_bytes() == forms["+5"][0].read_bytes()
    offset = project_dir / "placed.rzactor"
    good(call(exe,"place-external-actor",ACTOR,forms["+5"][0],"--translate",
              ",".join(map(str,AT)),"--out",offset))
    exact_header(offset,asset,5.,AT)
    forms["placed"]=(offset,5.)

    result = {"candidate_sha256": sha(exe),"asset_sha256": BO_GLB, "time": TIME,
              "moved_and_source_removed": not temp.exists(),"frames":{},"refusals":{}}
    plain = color(frozen_png)
    for label, (source,f) in forms.items():
        dest = out / f"picture-{label}.png"
        receipt = good(call(exe,VIEW,ACTOR,source,*KEY,*DIMS,"--out",dest))
        assert not receipt["pose_baked"] and receipt["joint"] == JOINT and receipt["local_z_deg"] == f
        assert receipt["camera"] == controls["Walk"]["camera"] and receipt["light"] == controls["Walk"]["light"]
        assert receipt["translation"] == (list(AT) if label=="placed" else [0.,0.,0.])
        row = {"png_sha256":sha(dest),"project_sha256":sha(source)}
        data = color(dest)
        if f == 0.:
            assert dest.read_bytes() == frozen_png.read_bytes()
            row["neutral_png_bytes_exact"] = True
        else:
            d = int(np.count_nonzero(np.any(data!=plain,axis=2)))
            assert d>20
            row["changed_pixels_from_frozen_neutral"] = d
        if label in ("+5","-5","+10","-10"):
            expect = orc["sweeps"][label]
            reference = oracle / ("angle_"+label) / "render.png"
            assert sha(reference) == expect["files"]["render.png"]
            delta = np.abs(data.astype("i2") - color(reference).astype("i2"))
            row["independent_changed_pixels"] = int(np.count_nonzero(delta.any(axis=2)))
            row["independent_max_channel_delta"] = int(delta.max())
            assert row["independent_changed_pixels"] <= 3 and row["independent_max_channel_delta"]<=2, row
        result["frames"][label] = row

    exported = out / "extracted.glb"
    good(call(exe,"extract-external-actor",ACTOR,forms["+5"][0],"--out",exported))
    assert exported.read_bytes() == asset
    exported.unlink()
    result["original_glb_extract_bytes_exact"] = True

    result["authored_apngs"] = {}
    for clip in ("Walk","Run"):
        dest = out / (clip + "-unedited-clip.png")
        got = good(call(exe,"play-external-rig",ACTOR,forms["+5"][0],"--clip",clip,
                        "--fps","24",*DIMS,"--out",dest))
        assert sha(dest) == controls[clip]["sha256"], clip
        for k in ("camera","light","times_seconds","intervals","frames","vertices","triangles"):
            assert got[k] == controls[clip][k], (k, clip)
        result["authored_apngs"][clip]= {"sha256": sha(dest), "frames":got["frames"]}

    def reject(label, code, action, *args, existing=False):
        suffix = ".png" if action==VIEW else ".rzactor"
        dest = out / (label+suffix)
        if existing:
            dest.write_bytes(b"existing outcome")
        rc, fault = call(exe,action,*args,"--out",dest)
        assert rc and not fault["ok"] and fault["error"]["code"]==code,(label,fault)
        if existing:
            assert dest.read_bytes() == b"existing outcome"
        else:
            assert not dest.exists(), label
        result["refusals"][label]=fault["error"]

    reject("wrong-clip","actor_pose_scope",EDIT,ACTOR,target0,"--clip","Run","--key","12",*ANGLE,"5")
    reject("wrong-key","actor_pose_scope",VIEW,ACTOR,target0,"--clip","Walk","--key","13",*DIMS)
    reject("fractional-key","actor_pose_scope",EDIT,ACTOR,target0,"--clip","Walk","--key","12.0",*ANGLE,"5")
    reject("wrong-joint","actor_pose_scope",EDIT,ACTOR,target0,*KEY,"--joint","lowerarm01.L","--local-z-deg","5")
    for name,value in [("nan","NaN"),("inf","inf"),("beyond-10","10.0000001"),
                       ("below-negative-10","-10.000001"),("underflow","1e-100")]:
        reject(name,"actor_pose_angle",EDIT,ACTOR,target0,*KEY,*ANGLE,value)
    reject("max-area","actor_pose_budget",VIEW,ACTOR,target0,*KEY,"--width",640,"--height",640)
    reject("sentinel","output_conflict",EDIT,ACTOR,target0,*KEY,*ANGLE,"5",existing=True)
    s = out / "linked.rzactor"
    s.symlink_to(target0)
    reject("source-link","input_file_type",VIEW,ACTOR,s,*KEY,*DIMS)
    corrupt = forms["+5"][0].read_bytes()
    for name, patch in [
        ("v2-short",corrupt[:-1]),("v2-tail",corrupt+b"x"),
        ("v2-bad-key",corrupt[:24]+struct.pack("<I",13)+corrupt[28:]),
        ("v2-bad-joint",corrupt[:28]+struct.pack("<I",52)+corrupt[32:]),
        ("v2-bad-time",corrupt[:32]+struct.pack("<I",KEY_WORD+1)+corrupt[36:]),
        ("v2-zero",corrupt[:36]+struct.pack("<f",0.)+corrupt[40:]),
        ("v2-nan",corrupt[:36]+struct.pack("<f",float("nan"))+corrupt[40:])
    ]:
        p = out / (name+"-input.rzactor")
        p.write_bytes(patch)
        reject(name,"invalid_actor_project",VIEW,ACTOR,p,*KEY,*DIMS)
    over = out / "legacy-over-budget.rzactor"
    over.write_bytes(b"RZACTR1\0" + bytes(2*1024*1024+25-8))
    reject("legacy-cap-stable","input_too_large",VIEW,ACTOR,over,*KEY,*DIMS)
    # These are accepted source GLBs on the original actor route. They
    # fail the *new* exact target/author-key binding, not GLB syntax.
    jlen = struct.unpack_from("<I",asset,12)[0]
    meta = json.loads(asset[20:20+jlen])
    anim = next(a for a in meta["animations"] if a["name"]=="Walk")
    time = meta["accessors"][anim["samplers"][0]["input"]]
    grid = meta["bufferViews"][time["bufferView"]]
    time_offset = 28+jlen+grid.get("byteOffset",0)+time.get("byteOffset",0)+12*4
    assert struct.unpack_from("<I",asset,time_offset)[0]==KEY_WORD
    shapes=[
        ("wrong-source-name",asset.replace(b'"lowerarm01.R"',b'"lowerarm01.X"',1)),
        ("duplicate-target-name",asset.replace(b'"lowerarm01.L"',b'"lowerarm01.R"',1)),
        ("wrong-authored-key-time",asset[:time_offset]+struct.pack("<I",KEY_WORD+1)+asset[time_offset+4:]),
    ]
    for label, blob in shapes:
        assert blob != asset and len(blob)==len(asset)
        encoded=out / (label+".glb")
        encoded.write_bytes(blob)
        ordinary=out / (label+"-legacy.rzactor")
        good(call(exe,"place-external-actor","--asset",encoded,"--translate","0,0,0","--out",ordinary))
        reject(label,"actor_pose_scope",EDIT,ACTOR,ordinary,*KEY,*ANGLE,"5")

    late=evidence / "late-fixture" / "neutral.rzactor"
    assert late.is_file()
    reject("late-degenerate","invalid_mesh",EDIT,ACTOR,late,*KEY,*ANGLE,"5")
    late_with_angle=out / "late-malformed-pose.rzactor"
    l=late.read_bytes()[V1.size:]
    late_with_angle.write_bytes(V2.pack(b"RZACTR2\0",len(l),0.,0.,0.,12,78,KEY_WORD,5.)+l)
    reject("late-degenerate-reopen","invalid_mesh",VIEW,ACTOR,late_with_angle,*KEY,*DIMS)

    if travel:
        p=out / "travel-actor.rzactor"
        good(call(exe,"place-external-actor","--asset",travel,"--translate","0,0,0","--out",p))
        reject("travel-outside-profile","actor_pose_scope",EDIT,ACTOR,p,*KEY,*ANGLE,"5")
    assert target0.read_bytes()[:8] == b"RZACTR1\0" and sha(bo)==BO_GLB
    report=out / "green-cli.json"
    report.write_text(json.dumps(result,indent=2)+"\n")
    print(f"{report}: {sha(report)}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("bo",type=Path)
    p.add_argument("evidence",type=Path)
    p.add_argument("new_output_directory",type=Path)
    p.add_argument("--travel",type=Path)
    args=p.parse_args()
    verify(args.candidate.resolve(strict=True),args.bo.resolve(strict=True),args.evidence.resolve(strict=True),
           args.new_output_directory.resolve(),args.travel.resolve(strict=True) if args.travel else None)
