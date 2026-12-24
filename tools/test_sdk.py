"""Unit tests for sdk.rozzmodeling, sdk.mcp_client, and sdk.openai_adapter."""
from __future__ import annotations

import base64
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools._sdk_test_process import activate as activate_fixture  # noqa: E402
from sdk import (  # noqa: E402
    BudgetExceededError,
    Engine,
    EngineError,
    McpClient,
    McpError,
    OpenAICompatibleAdapter,
    ProviderBudget,
    ProviderError,
)

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc``\x00\x00"
    b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)

FAKE_CLI_SCRIPT = """#!{python}
import json, sys
from pathlib import Path

args = sys.argv[1:]
if args == ["--version"]:
    print("rozzmodeling 1.1.0-fake")
    raise SystemExit(0)

if args and args[0] == "fail-test":
    print(json.dumps({{"error": {{"code": "bad_input", "field": "x", "message": "boom"}}}}), file=sys.stderr)
    raise SystemExit(2)

# If --out is present, write a minimal output artifact
if "--out" in args:
    out_path = Path(args[args.index("--out") + 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".png":
        out_path.write_bytes({tiny_png!r})
    elif out_path.suffix == ".json":
        out_path.write_text(json.dumps({{"version": 1, "camera": {{"eye": [0, 1, 5], "target": [0, 0, 0], "fov_y_deg": 45}}, "light": {{"direction": [1, 2, 1], "color": [1, 1, 1], "intensity": 1}}, "objects": []}}), encoding="utf-8")
    else:
        out_path.write_bytes(b"FAKE")

print(json.dumps({{"ok": True, "argv": args}}))
"""

FAKE_MCP_SCRIPT = """#!{python}
import base64, json, sys

TINY_PNG_B64 = base64.b64encode({tiny_png!r}).decode("ascii")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {{}}
    if req_id is None:
        continue
    if method == "initialize":
        result = {{
            "protocolVersion": params.get("protocolVersion", "2025-11-25"),
            "capabilities": {{"tools": {{}}}},
            "serverInfo": {{"name": "rozzmodeling-fake", "version": "1.1.0"}},
        }}
    elif method == "ping":
        result = {{}}
    elif method == "tools/list":
        result = {{"tools": [{{"name": "scene_open"}}, {{"name": "scene_preview"}}]}}
    elif method == "tools/call":
        tname = params.get("name")
        targs = params.get("arguments") or {{}}
        if tname == "scene_close" and targs.get("scene_id") == "bad_id":
            result = {{
                "isError": True,
                "structuredContent": {{"error": {{"code": "not_found", "message": "unknown scene"}}}},
                "content": [{{"type": "text", "text": json.dumps({{"error": {{"message": "unknown scene"}}}})}}],
            }}
        elif tname in ("scene_preview", "scene_preview_draft"):
            imgs = [{{"type": "image", "mimeType": "image/png", "data": TINY_PNG_B64}}]
            if tname == "scene_preview_draft":
                imgs.append({{"type": "image", "mimeType": "image/png", "data": TINY_PNG_B64}})
            result = {{
                "structuredContent": {{"tool": tname, "args": targs, "receipt": "rcpt_1"}},
                "content": [{{"type": "text", "text": json.dumps({{"tool": tname}})}}] + imgs,
            }}
        else:
            result = {{
                "structuredContent": {{"tool": tname, "args": targs, "scene_id": "scene_" + "a" * 32, "revision": 1}},
                "content": [{{"type": "text", "text": json.dumps({{"tool": tname}})}}],
            }}
    else:
        sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32601, "message": "method not found"}}}}) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": result}}) + "\\n")
    sys.stdout.flush()
"""


def _write_exec(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class EngineSdkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.cli = _write_exec(
            self.root / "fake_rozz.py",
            FAKE_CLI_SCRIPT.format(python=sys.executable, tiny_png=TINY_PNG),
        )
        activate_fixture(self, self.cli)
        self.scene = self.root / "scene.json"
        self.scene.write_text(
            json.dumps(
                {
                    "version": 1,
                    "camera": {"eye": [0.0, 2.0, 5.0], "target": [0.0, 0.0, 0.0], "fov_y_deg": 45.0},
                    "light": {"direction": [1.0, 2.0, 1.0], "color": [1.0, 1.0, 1.0], "intensity": 1.0},
                    "objects": [],
                }
            ),
            encoding="utf-8",
        )
        self.engine = Engine(self.cli)

    def tearDown(self) -> None:
        self.td.cleanup()

    def test_version_and_core_commands(self) -> None:
        self.assertEqual(self.engine.version(), "rozzmodeling 1.1.0-fake")
        res = self.engine.inspect(self.scene)
        self.assertEqual(res["argv"], ["inspect", "--scene", str(self.scene)])
        q = self.engine.quality(self.scene)
        self.assertEqual(q["argv"], ["quality", "--scene", str(self.scene)])
        cmp_res = self.engine.compare_images(self.root / "a.png", self.root / "b.png")
        self.assertEqual(
            cmp_res["argv"],
            ["quality", "--reference", str(self.root / "a.png"), "--candidate", str(self.root / "b.png")],
        )
        comp = self.engine.compile_script(self.root / "a.rozz", self.root / "a.json")
        self.assertEqual(comp["argv"][0], "compile")

    def test_trace_and_export_and_rig_commands(self) -> None:
        tr = self.engine.trace(
            self.scene,
            self.root / "out.exr",
            samples=64,
            exr=True,
            adaptive_error=0.08,
            lens_radius=0.1,
            focus_distance=4.5,
            water_optics="sea",
        )
        self.assertIn("--exr", tr["argv"])
        self.assertIn("--adaptive-error", tr["argv"])
        self.assertIn("--water-optics", tr["argv"])
        with self.assertRaises(ValueError):
            self.engine.trace(self.scene, self.root / "x.exr", hdr=True, exr=True)

        tp = self.engine.trace_progressive(
            self.scene, self.root / "prog.png", preview_dir=self.root / "prev", opaque_base_color=True
        )
        self.assertEqual(tp["argv"][0], "trace-progressive")
        self.assertIn("--opaque-base-color", tp["argv"])

        er = self.engine.import_external_rig(self.root / "a.glb", self.root / "r.json", blend_four_weights=True)
        self.assertEqual(er["argv"][0], "import-external-rig")
        self.assertIn("--blend-four-weights", er["argv"])

        sr = self.engine.sample_external_rig(self.root / "r.json", self.root / "s.json", clip="Walk", key=3)
        self.assertIn("--key", sr["argv"])
        with self.assertRaises(ValueError):
            self.engine.sample_external_rig(self.root / "r.json", self.root / "s.json")

        pt = self.engine.place_on_terrain(self.scene, "terr", "crate", 1.5, -2.0, self.root / "p.json", clearance=0.05)
        self.assertEqual(pt["argv"][0], "place-on-terrain")
        self.assertIn("--clearance", pt["argv"])

    def test_render_multiview_is_non_destructive(self) -> None:
        original = self.scene.read_text(encoding="utf-8")
        views = self.engine.render_multiview(
            self.scene, self.root / "views", angles_deg=(0.0, 90.0, 180.0), width=160, height=90
        )
        self.assertEqual(len(views), 3)
        for v in views:
            self.assertTrue(Path(v["path"]).is_file())
        # 90 deg rotation of eye (0, 2, 5) around target (0, 0, 0) -> (-5, 2, 0)
        self.assertAlmostEqual(views[1]["eye"][0], -5.0, places=4)
        self.assertAlmostEqual(views[1]["eye"][2], 0.0, places=4)
        self.assertEqual(self.scene.read_text(encoding="utf-8"), original)

    def test_structured_error_parsing(self) -> None:
        with self.assertRaises(EngineError) as ctx:
            self.engine._call("fail-test")
        self.assertEqual(ctx.exception.returncode, 2)
        self.assertEqual(ctx.exception.detail["code"], "bad_input")


class McpClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.server = _write_exec(
            self.root / "fake_mcp.py",
            FAKE_MCP_SCRIPT.format(python=sys.executable, tiny_png=TINY_PNG),
        )
        activate_fixture(self, self.server)

    def tearDown(self) -> None:
        self.td.cleanup()

    def test_handshake_tools_and_images(self) -> None:
        with McpClient(self.server, preset="studio") as client:
            self.assertIsNotNone(client.server_info)
            self.assertEqual(client.ping(), {})
            tools = client.list_tools()
            self.assertEqual(len(tools), 2)

            opened = client.scene_open()
            sid = opened["scene_id"]
            self.assertEqual(client.scene_inspect(sid, full=True)["tool"], "scene_inspect")
            self.assertEqual(client.scene_inspect_rig(sid)["tool"], "scene_inspect_rig")
            self.assertEqual(
                client.scene_pick_rig_surface(sid, [0, 1, 2], [0, 0, -1])["tool"],
                "scene_pick_rig_surface",
            )
            self.assertEqual(
                client.scene_validate(sid, quality=True)["args"]["quality"],
                True,
            )
            prev = client.scene_preview(sid, width=160, height=90, yaw_deg=45.0, pick_receipt=True)
            self.assertEqual(prev["images"], [TINY_PNG])
            self.assertEqual(
                client.scene_locate_static_bend_anchor(sid, 1, "rcpt_1", [10, 20])["tool"],
                "scene_locate_static_bend_anchor",
            )
            draft = client.scene_preview_draft(sid, 1, {"version": 1, "commands": []})
            self.assertEqual(len(draft["images"]), 2)
            self.assertEqual(client.scene_undo(sid, 1)["tool"], "scene_undo")
            self.assertEqual(client.scene_redo(sid, 1)["tool"], "scene_redo")

            with self.assertRaises(McpError):
                client.scene_close("bad_id")


class OpenAIAdapterTests(unittest.TestCase):
    def test_secret_hygiene_and_budget_enforcement(self) -> None:
        secret_env = "ROZZ_TEST_FAKE_API_KEY"
        secret_val = "sk-super-secret-value-999999"
        os.environ[secret_env] = secret_val
        try:
            seen_payloads = []

            def fake_transport(url, headers, payload, timeout):
                seen_payloads.append((url, headers, payload, timeout))
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"defects": [], "visual_score": 92.5, "stop": True}
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 100},
                }

            adapter = OpenAICompatibleAdapter(
                model="gpt-4.1-mini",
                base_url="https://api.openai.com/v1",
                api_key_env=secret_env,
                budget=ProviderBudget(max_requests=1, max_total_tokens=1000, max_estimated_usd=0.5),
                transport=fake_transport,
            )
            self.assertNotIn(secret_val, repr(adapter))

            res = adapter.review_multiview_json(
                system_prompt="sys",
                user_prompt="usr",
                png_images=[TINY_PNG],
            )
            self.assertEqual(res["review"]["visual_score"], 92.5)
            self.assertEqual(res["budget"]["requests_used"], 1)
            self.assertNotIn(secret_val, json.dumps(res))
            self.assertEqual(seen_payloads[0][1]["Authorization"], f"Bearer {secret_val}")

            # Second call must fail before hitting transport
            with self.assertRaises(BudgetExceededError):
                adapter.chat([{"role": "user", "content": "hi"}])

            # Error scrubbing must redact the API key if transport raises it
            def leaking_transport(url, headers, payload, timeout):
                raise RuntimeError(f"failed with key {secret_val}")

            adapter2 = OpenAICompatibleAdapter(
                model="gpt-4.1-mini",
                api_key_env=secret_env,
                transport=leaking_transport,
            )
            with self.assertRaises(ProviderError) as err_ctx:
                adapter2.chat([{"role": "user", "content": "hi"}])
            self.assertNotIn(secret_val, str(err_ctx.exception))
            self.assertIn("[REDACTED]", str(err_ctx.exception))
        finally:
            os.environ.pop(secret_env, None)

    def test_rejects_insecure_url_and_bad_png(self) -> None:
        with self.assertRaises(ValueError):
            OpenAICompatibleAdapter(model="m", base_url="http://example.com/v1")
        with self.assertRaises(ValueError):
            OpenAICompatibleAdapter.encode_png_data_uri(b"NOT_A_PNG")


if __name__ == "__main__":
    unittest.main()
