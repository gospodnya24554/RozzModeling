#!/usr/bin/env python3
"""Exercise a local real MCP process and independently decode its bounded PNGs."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
from contextlib import contextmanager


MODERN = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
}
WIDTH, HEIGHT = 192, 108
YAWS = (0, -18)
STATUS = ("revision", "undo_depth", "redo_depth")


class Client:
    def __init__(self, proc, legacy):
        self.proc = proc
        self.legacy = legacy
        self.seq = 0

    def request(self, method, params, notification=False):
        self.seq += 1
        if not self.legacy:
            params = {**params, "_meta": MODERN}
        req = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            req["id"] = self.seq
        self.proc.stdin.write(json.dumps(req, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        if notification:
            return None
        got = json.loads(self.proc.stdout.readline())
        assert got["id"] == self.seq, got
        return got

    def call(self, tool, args, error=None):
        response = self.request("tools/call", {"name": tool, "arguments": args})
        assert "error" not in response, f"{tool}: {response.get('error')}"
        result = response["result"]
        assert result["isError"] == (error is not None), (tool, result["content"][0])
        frames = result["content"]
        assert frames[0]["type"] == "text", frames[0]
        data = json.loads(frames[0]["text"])
        if self.legacy:
            assert "structuredContent" not in result
        else:
            assert result["structuredContent"] == data
        if error is not None:
            assert (data["error"]["code"], data["error"]["path"]) == error, data
            assert len(frames) == 1, "a rejected request published a partial preview"
        images = []
        for frame in frames[1:]:
            assert frame["type"] == "image" and frame["mimeType"] == "image/png"
            png = base64.b64decode(frame["data"], validate=True)
            assert png[:8] == b"\x89PNG\r\n\x1a\n"
            assert struct.unpack(">II", png[16:24]) == (WIDTH, HEIGHT)
            images.append(png)
        return data, images

    def data(self, tool, args):
        return self.call(tool, args)[0]


@contextmanager
def connection(executable, studio, legacy=False):
    proc = subprocess.Popen(
        [str(executable), "mcp", "--scene", str(studio)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        c = Client(proc, legacy)
        if legacy:
            ans = c.request(
                "initialize",
                {"protocolVersion": "2025-03-26", "capabilities": {},
                 "clientInfo": {"name": "verify-preview-draft", "version": "1"}},
            )
            assert ans["result"]["protocolVersion"] == "2025-03-26"
            c.request("notifications/initialized", {}, notification=True)
        yield c
        proc.stdin.close()
        rc = proc.wait(timeout=15)
        assert rc == 0 and not proc.stderr.read(), rc
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=15)


def pack(*commands):
    return {"version": 1, "commands": list(commands)}


def old_preview(client, handle, angle):
    return client.call(
        "scene_preview",
        {"scene_id": handle, "width": WIDTH, "height": HEIGHT, "yaw_deg": angle},
    )


def draft_payload(handle, revision, batch, angles=YAWS):
    return {"scene_id": handle, "expected_revision": revision, "batch": batch,
            "width": WIDTH, "height": HEIGHT, "yaw_degrees": angles}


def snap(client, handle):
    return client.data("scene_inspect", {"scene_id": handle, "full": True})


def sha(image):
    return hashlib.sha256(image).hexdigest()


def rgb_from_png(frame, ffmpeg):
    args = [ffmpeg, "-hide_banner", "-v", "error", "-threads", "1",
            "-f", "image2pipe", "-vcodec", "png", "-i", "pipe:0",
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-threads", "1", "pipe:1"]
    raw = subprocess.run(args, input=frame, capture_output=True, check=True).stdout
    assert len(raw) == WIDTH * HEIGHT * 3
    return raw


def validate_pair(data, pngs, expected_revision, yaws):
    assert data["revision"] == expected_revision and data["proposed"] is True
    assert len(pngs) == len(data["views"]) == 2
    assert data["width"] == WIDTH and data["height"] == HEIGHT
    assert "score" not in data and "assessment" not in data
    for i, angle in enumerate(yaws):
        assert data["views"][i]["content_index"] == i + 1
        assert data["views"][i]["yaw_deg"] == angle
        assert data["views"][i]["png_bytes"] == len(pngs[i])
        assert 0 < len(pngs[i]) <= 96 * 1024


def observe(executable, studio, ffmpeg):
    source = studio.read_bytes()
    with connection(executable, studio) as c:
        catalog = c.request("tools/list", {})["result"]["tools"]
        got = next((entry for entry in catalog if entry["name"] == "scene_preview_draft"), None)
        if got is None:
            no = c.request("tools/call", {"name": "scene_preview_draft", "arguments": {}})
            raise AssertionError("RED on issued baseline: " + json.dumps(no.get("error")))
        assert got["annotations"]["readOnlyHint"] is True
        assert got["annotations"]["openWorldHint"] is False
        assert got["annotations"]["destructiveHint"] is False
        assert set(got["inputSchema"]["required"]) == {"scene_id", "batch", "expected_revision", "yaw_degrees"}
        assert got["inputSchema"]["properties"]["yaw_degrees"]["maxItems"] == 2
        primary = c.data("scene_open", {})["scene_id"]
        control = c.data("scene_open", {})["scene_id"]
        c.data("scene_apply", {"scene_id": primary, "expected_revision": 0, "batch": pack(
            {"op": "modify_object", "id": "chalk", "position": [.55, .287, 1.37]},
        )})
        undo = c.data("scene_undo", {"scene_id": primary, "expected_revision": 1})
        assert tuple(undo[k] for k in STATUS) == (2, 0, 1)
        original = snap(c, primary)
        baseline = {yaw: old_preview(c, primary, yaw) for yaw in YAWS}
        material = {"op": "modify_object", "id": "satin-gold",
                    "material": {"base_color": [.015, .84, .52], "roughness": .42, "metallic": 0}}
        batch = pack(material)
        draft, pngs = c.call("scene_preview_draft", draft_payload(primary, 2, batch))
        validate_pair(draft, pngs, 2, YAWS)
        assert draft["changed"] is True
        assert tuple(draft[k] for k in STATUS) == (2, 0, 1)
        actual = c.data("scene_apply", {"scene_id": control, "expected_revision": 0, "batch": batch})
        assert actual["revision"] == 1 and actual["changed"] is True
        assert actual["geometry"] == draft["geometry"]
        deltas = []
        for i, angle in enumerate(YAWS):
            data, actual_pngs = old_preview(c, control, angle)
            assert draft["views"][i]["camera"] == data["camera"] == baseline[angle][0]["camera"]
            eye = original["scene"]["camera"]["eye"]
            look = original["scene"]["camera"]["target"]
            x, _, z = (a - b for a, b in zip(eye, look))
            theta = math.radians(angle)
            expected = [look[0]+math.cos(theta)*x+math.sin(theta)*z, eye[1],
                        look[2]-math.sin(theta)*x+math.cos(theta)*z]
            assert all(math.isclose(a, b, abs_tol=1.5e-5) for a, b in zip(expected, data["camera"]["eye"]))
            assert actual_pngs == [pngs[i]]
            a, b = rgb_from_png(baseline[angle][1][0], ffmpeg), rgb_from_png(pngs[i], ffmpeg)
            d = sum(a[j:j+3] != b[j:j+3] for j in range(0, len(a), 3))
            assert d > 500
            deltas.append({"yaw_deg": angle, "changed_pixels": d, "draft_png_sha256": sha(pngs[i])})
        bad = pack(material, {"op": "modify_object", "id": "visual-proof-missing", "position": [0, 1, 0]})
        c.call("scene_preview_draft", draft_payload(primary, 2, bad), ("unknown_id", "commands[1].id"))
        assert snap(c, primary) == original
        for angle in YAWS:
            assert old_preview(c, primary, angle) == baseline[angle]
        re = c.data("scene_redo", {"scene_id": primary, "expected_revision": 2})
        assert tuple(re[k] for k in STATUS) == (3, 1, 0)
    move = pack({"op": "modify_object", "id": "satin-gold", "position": [-.72, 1.273, .56]})
    # Keep each pipe within its fixed burst allowance even on an optimized build.
    with connection(executable, studio, legacy=True) as c:
        handle = c.data("scene_open", {})["scene_id"]
        before = snap(c, handle)
        c.call("scene_preview_draft", draft_payload(handle, 1, move), ("revision_conflict", "expected_revision"))
        c.call("scene_preview_draft", draft_payload(handle, 0, move, (180, -180)), ("invalid_arguments", "yaw_degrees"))
        assert snap(c, handle) == before
    with connection(executable, studio, legacy=True) as c:
        handle = c.data("scene_open", {})["scene_id"]
        control = c.data("scene_open", {})["scene_id"]
        before = snap(c, handle)
        no_op = pack({"op": "modify_object", "id": "satin-gold",
                      "position": [-.91, 1.273, -.08]})
        draft, images = c.call("scene_preview_draft", draft_payload(handle, 0, no_op, tuple(reversed(YAWS))))
        validate_pair(draft, images, 0, tuple(reversed(YAWS)))
        assert draft["changed"] is False
        for i, yaw in enumerate(reversed(YAWS)):
            assert old_preview(c, handle, yaw)[1] == [images[i]]
        c.data("scene_apply", {"scene_id": control, "expected_revision": 0, "batch": move})
        moved, moved_imgs = c.call("scene_preview_draft", draft_payload(handle, 0, move, tuple(reversed(YAWS))))
        validate_pair(moved, moved_imgs, 0, tuple(reversed(YAWS)))
        assert moved["changed"] is True
        position_oracle = []
        for i, yaw in enumerate(reversed(YAWS)):
            assert old_preview(c, control, yaw)[1] == [moved_imgs[i]]
            assert moved_imgs[i] != images[i]
            position_oracle.append({"yaw_deg": yaw, "draft_png_sha256": sha(moved_imgs[i])})
        assert snap(c, handle) == before
    assert studio.read_bytes() == source
    return {"studio_sha256": sha(source), "revision_history_unchanged": True,
            "input_file_unchanged": True, "published_external_artifacts": False,
            "manual_visual_decision_only": True, "frames": deltas,
            "position_exact_legacy_control": position_oracle}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", type=Path)
    ap.add_argument("--studio", type=Path, default=Path(__file__).resolve().parents[1] / "examples/studio.scene.json")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()
    print(json.dumps(observe(args.engine.resolve(), args.studio.resolve(), args.ffmpeg), indent=2))
