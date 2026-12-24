#!/usr/bin/env python3
"""Linux stdio witness: compare the actual authored pose to the preceding CPU CLI."""

import argparse
import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile


if not __debug__:
    raise RuntimeError("pose witness requires Python assertions; omit -O")

ACTOR, JOINT = "adult_manikin", "nose_tip_demo"
WIDTH, HEIGHT = 176, 120
CAMERA = {
    "eye": [1.3587131684320048, 2.0051365346908567, -0.3269251036643982],
    "target": [1.2487131684320047, 1.983136534690857, -0.5719251036643982],
    "fov_y_deg": 18,
}
MODERN = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
          "io.modelcontextprotocol/clientCapabilities": {}}


def scene(angle=10, profile="stock_nose_v1", triangle=346):
    geometry = dict(kind="human", height=1.76, build=.12, shoulder_width=.16, age=38)
    if angle is not None:
        geometry["custom_joint"] = dict(
            id=JOINT, profile=profile, parent="head", axis="x", angle_deg=angle,
            triangle_index=triangle, radius_m=.018, barycentric=[1/3, 1/3, 1/3])
    return {"version": 1, "camera": CAMERA,
            "light": dict(direction=[-.7, .85, .45], color=[1., .91, .82], intensity=2.75),
            "objects": [dict(id=ACTOR, position=[1.25, .375, -.625], geometry=geometry,
                             material=dict(base_color=[.48, .29, .18], roughness=.72, metallic=0)),
                        dict(id="studio_ground", position=[0, -.1, 0],
                             geometry=dict(kind="box", size=[24, .2, 24]),
                             material=dict(base_color=[.12, .18, .23], roughness=.72, metallic=0))]}


@contextmanager
def engine(binary, source, *, legacy=False):
    fd = os.memfd_create("rozz-custom-pose-mcp")
    blob = json.dumps(source, allow_nan=False).encode()
    assert os.write(fd, blob) == len(blob)
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        with subprocess.Popen([str(binary), "mcp", "--scene", f"/proc/self/fd/{fd}"],
                              pass_fds=(fd,), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, encoding="utf-8") as proc:
            index = 0

            def rpc(method, params, notification=False):
                nonlocal index
                index += 1
                if not legacy:
                    params = {**params, "_meta": MODERN}
                msg = dict(jsonrpc="2.0", method=method, params=params)
                if not notification:
                    msg["id"] = index
                proc.stdin.write(json.dumps(msg, allow_nan=False) + "\n")
                proc.stdin.flush()
                if notification:
                    return None
                assert select.select([proc.stdout], [], [], 15)[0], f"no reply to {method}"
                reply = json.loads(proc.stdout.readline())
                assert reply["id"] == index and "error" not in reply, reply
                return reply["result"]

            def tool(name, args=None, error=None):
                result = rpc("tools/call", {"name":name, "arguments":args or {}})
                content = result["content"]
                assert content[0]["type"] == "text" and result["isError"] == (error is not None), result
                report = json.loads(content[0]["text"])
                if legacy:
                    assert "structuredContent" not in result
                else:
                    assert result["structuredContent"] == report
                if error is not None:
                    assert (report["error"]["code"], report["error"]["path"]) == error, report
                    assert len(content) == 1, report
                image = None
                if len(content) > 1:
                    assert len(content) == 2 and content[1]["type"] == "image"
                    assert content[1]["mimeType"] == "image/png"
                    image = base64.b64decode(content[1]["data"], validate=True)
                    assert image[:8] == b"\x89PNG\r\n\x1a\n"
                return report, image

            try:
                if legacy:
                    init = rpc("initialize", {"protocolVersion":"2025-03-26", "capabilities":{},
                          "clientInfo":{"name":"custom-pose-proof", "version":"1"}})
                    assert init["protocolVersion"] == "2025-03-26"
                    rpc("notifications/initialized", {}, notification=True)
                yield rpc, tool
                proc.stdin.close()
                assert proc.wait(timeout=15) == 0 and not proc.stderr.read()
                assert os.pread(fd, len(blob) + 1, 0) == blob
            finally:
                if proc.poll() is None:
                    proc.kill()
    finally:
        os.close(fd)


def view(sid, revision=None, yaw=0):
    args = dict(scene_id=sid, width=WIDTH, height=HEIGHT, yaw_deg=yaw)
    if revision is not None:
        args.update(actor=ACTOR, custom_joint_pose={"joint_id": JOINT, "expected_revision": revision})
    return args


def schema(rpc):
    preview = next(t for t in rpc("tools/list", {})["tools"] if t["name"] == "scene_preview")
    return preview["inputSchema"]["properties"]


def red_only(binary):
    with engine(binary, scene(), legacy=True) as (rpc, tool):
        assert "custom_joint_pose" not in schema(rpc)
        opened, _ = tool("scene_open")
        sid = opened["scene_id"]
        before = tool("scene_inspect", {"scene_id": sid, "full": True})
        rig, _ = tool("scene_inspect_rig", {"scene_id": sid, "actor": ACTOR})
        assert rig["rig"]["joint_count"] == 164 and rig["rig"]["custom_joint"]["weighted_vertices"] == 74
        for args, error in (
            (view(sid), ("custom_joint_pose_required", ACTOR)),
            ({**view(sid), "pick_receipt": True}, ("custom_joint_pose_required", ACTOR)),
            ({**view(sid), "actor": ACTOR, "saved_joint_pose": True}, ("unknown_joint_pose", ACTOR)),
            (view(sid, 0), ("invalid_arguments", "arguments")),
        ):
            tool("scene_preview", args, error=error)
        assert tool("scene_inspect", {"scene_id": sid, "full": True}) == before
        assert opened["revision"] == opened["undo_depth"] == opened["redo_depth"] == 0
    return {"red": "existing CLI/MCP exposes the joint but rejects its requested named preview",
            "inspected_joint_index": 163, "weighted_vertices": 74, "images": 0,
            "unchanged_scene_revision_history": True}


def ffmpeg_rgb(ffmpeg, png):
    args = [ffmpeg, "-v", "error", "-threads", "1", "-f", "image2pipe", "-vcodec", "png",
            "-i", "pipe:0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-threads", "1", "pipe:1"]
    data = subprocess.run(args, input=png, capture_output=True, check=True, timeout=15).stdout
    assert len(data) == WIDTH * HEIGHT * 3
    return data


def cli_pixels(binary, source, actual_view, directory, ffmpeg, *, named=True):
    scene_path, png_path = directory / "fixture.json", directory / "control.png"
    scene_path.write_text(json.dumps({**source, "camera":actual_view}, allow_nan=False))
    args = [str(binary), "render", "--scene", str(scene_path), "--out", str(png_path),
            "--width", str(WIDTH), "--height", str(HEIGHT)]
    if named:
        args += ["--actor", ACTOR, "--custom-joint-pose", JOINT]
    p = subprocess.run(args, capture_output=True, check=True, timeout=20)
    assert not p.stderr, p.stderr
    meta = json.loads(p.stdout)
    assert meta["backend"] == "software"
    return ffmpeg_rgb(ffmpeg, png_path.read_bytes()), meta.get("custom_joint")


def ordinary(binary):
    with engine(binary, scene(None), legacy=True) as (_, tool):
        opened, _ = tool("scene_open")
        args = view(opened["scene_id"])
        report, png = tool("scene_preview", args)
        assert (report, png) == tool("scene_preview", {**args, "pick_receipt":False})
        assert png and not any(k in report for k in ("custom_joint", "joint_pose", "preview_receipt"))
        return {k:v for k,v in report.items() if k != "scene_id"}, png


def positive(binary, baseline, ffmpeg, *, patch_baseline=None):
    assert ordinary(binary) == ordinary(baseline), "ordinary MCP payload changed"
    results = {}
    with tempfile.TemporaryDirectory(prefix="rozz-posed-preview-proof-") as scratch:
        directory = Path(scratch)
        with engine(binary, scene(), legacy=True) as (rpc, tool):
            declared = schema(rpc)["custom_joint_pose"]
            assert declared["additionalProperties"] is False
            assert set(declared["required"]) == {"joint_id", "expected_revision"}
            opened, _ = tool("scene_open")
            sid = opened["scene_id"]

            def inspect():
                data, _ = tool("scene_inspect", {"scene_id": sid, "full": True})
                return data

            for revision, angle in enumerate((10, -10, 0)):
                if revision:
                    edit, _ = tool("scene_apply", dict(
                        scene_id=sid, expected_revision=revision-1, batch={"version":1, "commands":[
                            dict(op="set_custom_joint_angle", id=ACTOR, joint_id=JOINT, angle_deg=angle)]}))
                    assert edit["revision"] == revision and edit["geometry_scope"] == "bind_only"
                before = inspect()
                report, png = tool("scene_preview", view(sid, revision, yaw=0))
                assert png and report["png_bytes"] == len(png) <= 96 * 1024
                assert report["actor"] == ACTOR and report["custom_joint"]["joint"]["angle_deg"] == angle
                assert report["custom_joint"]["joint"]["id"] == JOINT
                assert report["custom_joint"]["joint_index"] == 163
                assert report["custom_joint"]["weighted_vertices"] == 74
                assert not any(k in report for k in ("preview_receipt", "joint_pose"))
                assert all(report[k] == before[k] for k in ("scene_id", "revision", "undo_depth", "redo_depth"))
                wanted_rgb, info = cli_pixels(baseline, scene(angle), report["camera"], directory, ffmpeg)
                rgb = ffmpeg_rgb(ffmpeg, png)
                assert rgb == wanted_rgb and report["custom_joint"] == info
                results[angle] = rgb
                if angle == 0:
                    bind, _ = cli_pixels(baseline, scene(None), report["camera"], directory, ffmpeg, named=False)
                    assert rgb == bind, "a zero authored angle changed the visible rest pose"
                assert inspect() == before
            tool("scene_preview", view(sid, 1), error=("revision_conflict", "custom_joint_pose.expected_revision"))
        # Projected affected triangles around the known nose pivot occupy this fixed close-up.
        different = sum(
            results[10][3*i:3*i+3] != results[-10][3*i:3*i+3]
            for i in (y*WIDTH+x for y in range(36,86) for x in range(70,115))
        )
        assert different >= 4, f"±10 degrees did not visibly move the projected nose: {different} pixels"
        triangles = []
        if patch_baseline:
            for n in (346, 347, 9051):
                src = scene(10, profile="stock_nose_patch_v1", triangle=n)
                with engine(binary, src) as (_, tool):
                    status, _ = tool("scene_open")
                    report, png = tool("scene_preview", view(status["scene_id"], 0, yaw=16))
                    ref, control = cli_pixels(patch_baseline, src, report["camera"], directory, ffmpeg)
                    assert png and ffmpeg_rgb(ffmpeg, png) == ref and report["custom_joint"] == control
                    assert control["joint"]["triangle_index"] == n
                    triangles.append(n)
    return {"independent_ffmpeg_rgb_equals_previous_cli": True,
            "ordinary_mcp_payload_and_png_exact": True, "signed_nose_roi_changed_pixels": different,
            "named_pose_decoded_rgb_sha256": {str(k):hashlib.sha256(v).hexdigest() for k,v in results.items()},
            "additional_patch_triangles_verified": triangles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--red-only", action="store_true", help="probe the earlier engine, no image call can succeed")
    modes.add_argument("--baseline", type=Path, help="prior exact CLI capable of stock_nose_v1")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--patch-baseline", type=Path, help="optional prior CLI with the three-triangle profile")
    args = parser.parse_args()
    engine_path = args.binary.resolve(strict=True)
    if args.red_only:
        if args.patch_baseline:
            parser.error("--patch-baseline requires --baseline")
        data = red_only(engine_path)
    else:
        data = positive(engine_path, args.baseline.resolve(strict=True), args.ffmpeg,
                        patch_baseline=args.patch_baseline.resolve(strict=True) if args.patch_baseline else None)
    print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
