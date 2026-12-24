#!/usr/bin/env python3
"""Real Linux stdio/FFmpeg witness; uses only an anonymous read-only source scene."""

import argparse
import base64
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess


SIZE = (96, 72)
PIXEL = [55, 40]
LOCATE = "scene_locate_static_bend_anchor"
MODERN = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
          "io.modelcontextprotocol/clientCapabilities": {}}


def scene_bytes():
    def mat(rgb):
        return {"base_color": rgb, "roughness": 0.8, "metallic": 0}
    def panel(name, z, rgb):
        return {"id": name, "position": [.35, -.06, z], "material": mat(rgb),
                "geometry": {"kind": "modified", "source": {"kind": "mesh",
                    "positions": [[-1.1, -.9, 0], [1.4, -.8, 0], [-.85, 1.2, 0]],
                    "normals": [[0, 0, 1]] * 3, "indices": [0, 1, 2]},
                    "modifiers": [{"kind": "scale", "factors": [1.4, .7, 1]}]}}
    return json.dumps({"version": 1,
        "camera": {"eye": [0, 0, 5], "target": [0, 0, 0], "fov_y_deg": 40},
        "light": {"direction": [.25, .6, .71], "color": [1, 1, 1], "intensity": 3},
        "objects": [panel("far-blue-panel", -.15, [.025, .04, .95]),
                    panel("edit-target-42", 1., [.02, .78, .03]),
                    {"id": "cover-orange", "position": [.188825, -.11544, 2.4],
                     "geometry": {"kind": "box", "size": [.48, .42, .18]},
                     "material": mat([.88, .030, .015])}]}).encode()


@contextmanager
def open_pipe(binary, *, legacy=False, source=None):
    blob = scene_bytes() if source is None else source
    fd = os.memfd_create("rozz-opaque-committed-picker")
    os.write(fd, blob)
    os.lseek(fd, 0, os.SEEK_SET)
    proc = subprocess.Popen([str(binary), "mcp", "--scene", f"/proc/self/fd/{fd}"],
                            pass_fds=(fd,), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8")
    i = 0
    def rpc(method, p, notification=False):
        nonlocal i
        i += 1
        message = {"jsonrpc": "2.0", "method": method, "params": p if legacy else {**p, "_meta": MODERN}}
        if not notification:
            message["id"] = i
        proc.stdin.write(json.dumps(message, allow_nan=False) + "\n")
        proc.stdin.flush()
        if notification:
            return None
        r = json.loads(proc.stdout.readline())
        assert r["id"] == i
        return r
    def tool(name, args, error=None):
        r = rpc("tools/call", {"name": name, "arguments": args})
        assert "error" not in r, r
        r = r["result"]
        frames = r["content"]
        data = json.loads(frames[0]["text"])
        assert r["isError"] == (error is not None), data
        assert ("structuredContent" not in r if legacy else r["structuredContent"] == data)
        if error:
            assert data["error"]["code"] == error and len(frames) == 1, data
        return data, [base64.b64decode(f["data"], validate=True) for f in frames[1:] if f["type"] == "image"]
    try:
        if legacy:
            ack = rpc("initialize", {"protocolVersion":"2025-03-26", "capabilities":{},
                "clientInfo":{"name":"visible-native-proof", "version":"1"}})
            assert ack["result"]["protocolVersion"] == "2025-03-26"
            rpc("notifications/initialized", {}, notification=True)
        yield rpc, tool
        proc.stdin.close()
        assert proc.wait(timeout=12) == 0 and not proc.stderr.read()
        assert os.pread(fd,len(blob),0) == blob
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=8)
        os.close(fd)


def rgb_at(png, ffmpeg):
    cmd = [ffmpeg, "-v", "error", "-threads", "1", "-f", "image2pipe", "-vcodec", "png",
           "-i", "pipe:0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-threads", "1", "pipe:1"]
    rgb = subprocess.run(cmd, input=png, capture_output=True, check=True, timeout=15).stdout
    assert len(rgb) == SIZE[0] * SIZE[1] * 3
    at = (PIXEL[1]*SIZE[0]+PIXEL[0])*3
    return list(rgb[at:at+3])


def snapshot(binary, *, baseline, ffmpeg):
    result = []
    # The old text-only metadata fallback is exercised, too.
    with open_pipe(binary, legacy=not baseline) as (rpc, tool):
        sid = tool("scene_open", {})[0]["scene_id"]
        dims = {"scene_id":sid,"width":SIZE[0],"height":SIZE[1],"yaw_deg":0}
        pick = lambda frame, rev: {"scene_id":sid,"expected_revision":rev,
            "pixel":PIXEL,"preview_receipt":frame["preview_receipt"]}
        for rev, owner, expected_rgb in [(0,"cover-orange",[224,68,60]), (1,"edit-target-42",[56,221,74])]:
            d,png = tool("scene_preview", dims)
            assert d["revision"] == rev and len(png) == 1 and "preview_receipt" not in d
            assert rgb_at(png[0], ffmpeg) == expected_rgb
            if baseline:
                old = rpc("tools/call", {"name":"scene_preview","arguments":{**dims,"pick_receipt":True}})
                assert old["result"]["structuredContent"]["error"]["code"] == "invalid_arguments"
                no = rpc("tools/call", {"name":LOCATE,"arguments":{}})
                assert no["error"]["code"] == -32602
            else:
                lease,captured = tool("scene_preview", {**dims,"pick_receipt":True})
                assert captured == png
                assert {k:v for k,v in lease.items() if k!="preview_receipt"} == d
                got,_ = tool(LOCATE,pick(lease,rev))
                h = got["hit"]
                assert h["object_id"] == owner
                if rev == 0:
                    assert h["anchor"] is None
                else:
                    f = SIZE[1]*.5 / math.tan(math.radians(20))
                    world = [(PIXEL[0]+.5-SIZE[0]*.5)*4/f,(SIZE[1]*.5-PIXEL[1]-.5)*4/f,1.]
                    anchor = [world[0]-.35,world[1]+.06,0.]
                    assert all(abs(a-b)<3e-6 for a,b in zip(h["point_world_m"],world))
                    assert all(abs(a-b)<3e-6 for a,b in zip(h["anchor"]["anchor_m"],anchor))
                    assert h["anchor"]["state"] == "post_prefix_pre_local_bend"
                if rev == 1:
                    assert tool("scene_preview", {**dims,"pick_receipt":False}) == (d,png)
            result.append(({k:v for k,v in d.items() if k!="scene_id"}, png[0]))
            if rev == 0:
                tool("scene_apply", {"scene_id":sid,"expected_revision":0,
                    "batch":{"version":1,"commands":[{"op":"delete_object","id":owner}]}})
                if not baseline:
                    tool(LOCATE,pick(lease,1),"stale_preview")
        tool("scene_close", {"scene_id":sid})
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", type=Path)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()
    passed = snapshot(args.engine.resolve(), baseline=False, ffmpeg=args.ffmpeg)
    if args.baseline:
        assert snapshot(args.baseline.resolve(), baseline=True, ffmpeg=args.ffmpeg) == passed
    print(json.dumps({"committed_visible_owner_and_anchor":True,
                      "legacy_text_output_checked":True,
                      "unchanged_ordinary_vs_baseline":args.baseline is not None,
                      "ordinary_png_sha256":[hashlib.sha256(p).hexdigest() for _,p in passed]}, indent=2))
