#!/usr/bin/env python3
"""Actual native indoor route plus frozen outdoor equivalence. Does not draw a reference."""
import argparse
import bisect
import hashlib
import json
from pathlib import Path
import struct
import subprocess

from PIL import Image
from verify_person_place_cli import TRAVEL, np32, walk_keys

COMMAND = "render-person-place"
R131_ELF = "07b8160dbac7b43db1a93cb6844f2abea213d67be4fcc673fe0c6d68deb9af13"
FPS, FRAMES = 24, 29
WIDTH, HEIGHT = 640, 360
USAGE = "expected --asset BO_TRAVEL.glb --scene SHOT.json --height-atlas MAP.rzhf --out NEW.png"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(path):
    # Reading may change atime; content, membership and identity may not change.
    before = path.stat()
    digest = sha(path)
    after = path.stat()
    attrs = lambda s: [s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    assert attrs(before) == attrs(after)
    return {"sha256":digest,"stat_without_atime":attrs(after)}


def call(engine, flags, record=None):
    p = subprocess.run([engine, COMMAND, *flags], capture_output=True, timeout=180)
    assert (not p.stderr) if p.returncode == 0 else (not p.stdout), p
    if p.returncode == 0 and record is not None:
        record.write_bytes(p.stdout)
    return p.returncode, json.loads(p.stdout if p.returncode == 0 else p.stderr)


def inside(asset, shot, out):
    return ["--asset", asset, "--interior-shot", shot, "--out", out]


def outdoor(asset, shot, atlas, out):
    return ["--asset", asset, "--scene", shot, "--height-atlas", atlas, "--out", out]


def checks_same_receipt_fields(a, b):
    return {k:v for k,v in a.items() if k != "out"} == {k:v for k,v in b.items() if k != "out"}


def absent_on_r131(engine, asset, shot, room):
    """Freeze the actual intended entry refusal; do not call a fake handler."""
    assert sha(engine) == R131_ELF and sha(asset) == TRAVEL
    room.mkdir()
    witness = []
    for name in ("absent", "occupied"):
        out = room / f"{name}.png"
        if name == "occupied":
            out.write_bytes(b"old R131 output")
        rc, data = call(engine, inside(asset, shot, out))
        assert rc == 1 and not data["ok"]
        assert data["error"] == {"code":"usage","path":COMMAND,"message":USAGE}, data
        assert (not out.exists()) if name == "absent" else out.read_bytes() == b"old R131 output"
        witness.append({"case":name,"error":data["error"]})
    path = room / "exact-entry-r131-red.json"
    path.write_text(json.dumps({"frozen_elf":sha(engine),"bo":sha(asset),"shot":sha(shot),
        "scope":"old production CLI lacks the no-atlas indoor mode; not a composed oracle",
        "red":witness},indent=2)+"\n")
    print(sha(path),path)


def expected_floor_bounds(native):
    [floor] = [o for o in native["objects"] if o["id"] == "uniform-floor"]
    f32 = lambda v: struct.unpack("<f",struct.pack("<f",v))[0]
    position = [f32(v) for v in floor["position"]]
    radius = [f32(f32(v)*.5) for v in floor["geometry"]["size"]]
    # The independent oracle also inspects actual triangles. This numeric
    # positive uses only the native Box inputs and f32 arithmetic, never receipt
    # values or a renderer/trigonometric library.
    return [[f32(position[i]-radius[i]) for i in (0,2)],
        [f32(position[i]+radius[i]) for i in (0,2)]]


def check_times(witness, keys):
    times = [float(i)/FPS for i in range(FRAMES)]
    def interval(t):
        k = bisect.bisect_left(keys,t)
        return [k,k] if keys[k]==t else [k-1,k]
    assert witness["times_seconds"] == times
    assert witness["intervals"] == [interval(t) for t in times]
    assert times[-1] < keys[-1] == witness["authored_end_seconds"]


def run(a):
    assert sha(a.asset) == TRAVEL
    a.new_room.mkdir()
    source = json.loads(a.shot.read_bytes())
    original = [snapshot(a.asset),snapshot(a.shot)]
    if a.issued_room is not None:
        assert sha(a.issued_room) == "6f421cd5e09cf17fe7ccf2cb27466c66ef70181ecd8e7168318e7f41bdcb89c6"
        base = json.loads(a.issued_room.read_bytes())
        assert source["scene"]["objects"] == [o for o in base["objects"] if o["id"]!="clay-vessel"]
        original.append(snapshot(a.issued_room))

    out = a.new_room / "combined.png"
    rc, data = call(a.engine, inside(a.asset,a.shot,out), a.new_room/"primary-cli-receipt.json")
    assert rc == 0 and data["ok"], ("new indoor route must publish",data)
    assert (data["command"],data["scope"],data["backend"],data["animation"]) == (COMMAND,"r2_bo_travel_indoor_box_v2","software","Walk")
    assert (data["width"],data["height"],data["fps"],data["frames"],data["plays"]) == (WIDTH,HEIGHT,FPS,FRAMES,1)
    assert data["renderers"] == 1 and data["render_world_draws"] == FRAMES
    assert data["atlas_opened"] is False
    assert [data[k] for k in ("atlas_startup_header_bytes","atlas_positioned_reads","atlas_logical_bytes")] == [0,0,0]
    assert data.get("packets",[]) == []
    ids = [o["id"] for o in source["scene"]["objects"]]
    assert data["room_object_ids"] == ids and data["meshes"] == {"room":len(ids),"actor":40}
    assert data["floor_id"] == source["floor_id"] == "uniform-floor"
    assert np32([data["floor_y"]]) == np32([source["floor_y"]])
    assert [np32(row) for row in data["floor_bounds_xz"]] == [np32(row) for row in expected_floor_bounds(source["scene"])]
    assert np32(data["actor_translation"]) == np32(source["actor_translation"])
    want = source["scene"]["camera"]; got = data["camera"]
    assert np32(got["eye"]+got["target"]+[got["fov_y_deg"]]) == np32(want["eye"]+want["target"]+[want["fov_y_deg"]])
    check_times(data,walk_keys(a.asset))
    gaps = data["support_clearance_m"]
    assert len(gaps) == FRAMES and all(0<=g<=.002 for g in gaps)
    assert data["output_bytes"] == out.stat().st_size
    with Image.open(out) as img:
        assert img.n_frames == FRAMES and img.size == (WIDTH,HEIGHT)
        assert img.info["loop"] == 1
        decoded = []
        for i in range(FRAMES):
            img.seek(i)
            decoded.append(hashlib.sha256(img.convert("RGB").tobytes()).hexdigest())
        assert len(set(decoded)) == FRAMES

    def change(label, edit):
        d = json.loads(a.shot.read_bytes())
        edit(d)
        p = a.new_room / f"{label}-input.json"
        p.write_text(json.dumps(d,separators=(",",":"))+"\n")
        return p

    guards = {}
    def refuse(label, expected, shot=None, existing=False, asset=None, extra=(), late=False):
        target = a.new_room / f"{label}.png"
        if existing:
            target.write_bytes(b"old destination")
        rc, detail = call(a.engine, inside(asset or a.asset,shot or a.shot,target)+list(extra))
        assert rc and not detail["ok"] and detail["error"]["code"]==expected, (label,detail)
        if late:
            assert int(detail["error"]["message"].split()[1].rstrip(":")) > 0, (label,detail)
        if existing:
            assert target.read_bytes() == b"old destination"
        else:
            assert not target.exists(),label
        guards[label] = detail["error"]

    refuse("occupied-output","output_conflict",existing=True)
    refuse("unknown-shot-key","person_place_interior_descriptor",
        change("unknown-shot-key",lambda d:d.__setitem__("height_atlas","scene.rzhf")))
    refuse("old-shot-version","person_place_interior_descriptor",
        change("old-shot-version",lambda d:d.__setitem__("version",1)))
    refuse("wrong-floor-id","person_place_room_floor",
        change("wrong-floor-id",lambda d:d.__setitem__("floor_id","stool-seat")))
    refuse("floor-top-disagrees","person_place_room_floor",
        change("floor-top-disagrees",lambda d:d.__setitem__("floor_y",d["floor_y"]+.01)))
    refuse("floor-not-box","person_place_room_floor",change("floor-not-box",
        lambda d:next(o for o in d["scene"]["objects"] if o["id"]=="uniform-floor").__setitem__(
            "geometry",next(o["geometry"] for o in d["scene"]["objects"] if o["id"]=="open-window-wall"))))
    refuse("double-sided-room","person_place_room_scope",change("double-sided-room",
        lambda d:next(o for o in d["scene"]["objects"] if o["id"]=="stool-seat").__setitem__("double_sided",True)))
    refuse("room-corridor-leaves-floor","person_place_corridor",change("room-corridor-leaves-floor",
        lambda d:d["corridor_xz"][1].__setitem__(0,4.0)))
    refuse("late-footprint","person_place_footprint",change("late-footprint",
        lambda d:d["corridor_xz"][1].__setitem__(1,a.late_cut_z)),late=True)

    # Move the input's one absolute Y by a fraction of a millimeter: first
    # native key still passes, a known later key must fail, and the renderer's
    # already-staged prior frames must not publish as an incomplete APNG.
    assert gaps.index(min(gaps)) > 0 and gaps[0] > min(gaps)+1e-5
    delta = (gaps[0]+min(gaps))/2
    refuse("late-support","person_place_support",change("late-support",
        lambda d:d["actor_translation"].__setitem__(1,d["actor_translation"][1]-delta)),late=True)
    alias = a.new_room / "alias-shot.json"
    alias.symlink_to(a.shot)
    refuse("shot-symlink","input_file_type",alias)
    oversized = a.new_room / "oversized-input.json"
    oversized.write_bytes(a.shot.read_bytes() + b" "*65536)
    refuse("oversized-shot","input_too_large",oversized)
    if a.in_place:
        refuse("wrong-in-place-actor","person_place_actor_scope",asset=a.in_place)
    if a.outdoor_atlas:
        refuse("mixed-modes","usage",extra=("--height-atlas",a.outdoor_atlas))
        old = a.new_room / "outdoor.png"
        before = [snapshot(p) for p in (a.outdoor_shot,a.outdoor_atlas,a.outdoor_apng,a.outdoor_receipt)]
        rc,replay = call(a.engine,outdoor(a.asset,a.outdoor_shot,a.outdoor_atlas,old), a.new_room/"outdoor-receipt.json")
        baseline = json.loads(a.outdoor_receipt.read_bytes())
        assert rc==0 and sha(old)==sha(a.outdoor_apng) and checks_same_receipt_fields(replay,baseline)
        assert before == [snapshot(p) for p in (a.outdoor_shot,a.outdoor_atlas,a.outdoor_apng,a.outdoor_receipt)]
        outdoors = {"apng_sha256":sha(old),"entire_receipt_equal_except_output_path":True,
            "actual_receipt_sha256":sha(a.new_room/"outdoor-receipt.json")}
    else:
        outdoors = None
    assert original == [snapshot(a.asset),snapshot(a.shot)] + ([snapshot(a.issued_room)] if a.issued_room else [])
    checks = {"engine_sha256":sha(a.engine),"input_sha256":{"asset":sha(a.asset),"scene":sha(a.shot)},
        "unchanged_input_stat":[{"role":key,**value} for key,value in zip(("asset","scene","issued_room"),original)],
        "receipt":data,"apng_sha256":sha(out),"native_rgb_sha256_in_order":decoded,
        "refusals":guards,"outdoor_exact":outdoors}
    path=a.new_room/"actual-indoor-cli-check.json"
    path.write_text(json.dumps(checks,indent=2)+"\n")
    print(sha(path),path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("engine","asset","shot","new_room"):
        p.add_argument(name,type=Path)
    p.add_argument("--expect-r131-red",action="store_true")
    p.add_argument("--late-cut-z",type=float,default=-1.8)
    for name in ("in-place","issued-room","outdoor-shot","outdoor-atlas","outdoor-apng","outdoor-receipt"):
        p.add_argument("--"+name,type=Path)
    a=p.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,Path):
            setattr(a,k,v.resolve(strict=k!="new_room"))
    all_outdoor = (a.outdoor_shot,a.outdoor_atlas,a.outdoor_apng,a.outdoor_receipt)
    assert all(all_outdoor) or not any(all_outdoor)
    if a.expect_r131_red:
        absent_on_r131(a.engine,a.asset,a.shot,a.new_room)
    else:
        run(a)
