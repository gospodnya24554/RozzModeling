"""SDK and visual-loop verification through an explicitly supplied real engine."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import ai_visual_loop
from sdk import Engine, McpClient, McpError, OpenAICompatibleAdapter, ProviderBudget


def png_dimensions(data):
    if data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        raise AssertionError("expected a real PNG with IHDR")
    return struct.unpack_from(">II", data, 16)


def scene_with_sliver():
    return {
        "version": 1,
        "camera": {"eye": [0, 0.5, 4], "target": [0, 0, 0], "fov_y_deg": 40},
        "light": {"direction": [0.2, 1, 0.8], "color": [1, 1, 1], "intensity": 2},
        "objects": [{
            "id": "shape", "position": [0, 0, 0],
            "geometry": {
                "kind": "mesh",
                "positions": [[-1.3, -0.6, 0], [-0.1, -0.6, 0], [-0.5, 0.65, 0],
                              [0.1, -0.55, 0], [1.2, -0.55, 0], [0.62, -0.5499, 0]],
                "indices": [0, 1, 2, 3, 4, 5],
            },
            "material": {"base_color": [0.7, 0.25, 0.12], "roughness": 0.8, "metallic": 0.0},
        }],
    }


@unittest.skipUnless(os.environ.get("ROZZ_TEST_ENGINE"), "set ROZZ_TEST_ENGINE to the built executable")
class NativeSdkTests(unittest.TestCase):
    def setUp(self):
        self.exe = Path(os.environ["ROZZ_TEST_ENGINE"]).resolve(strict=True)
        self.engine = Engine(self.exe)
        room = tempfile.TemporaryDirectory(prefix="rozz SDK native ")
        self.addCleanup(room.cleanup)
        self.room = room.name

    def put_scene(self):
        path = Path(self.room) / "fixture scene.json"
        path.write_text(json.dumps(scene_with_sliver()), encoding="utf-8")
        return path

    def test_legacy_defaults_and_prestructured_text_compatibility(self):
        for version in ("2025-11-25", "2025-03-26"):
            with self.subTest(version=version), McpClient(self.exe, preset="studio", protocol_version=version) as client:
                self.assertEqual(client.server_info["protocolVersion"], version)
                self.exercise_stdio(client)

    def test_modern_discovery_and_per_request_metadata(self):
        modern = "2026-07-28"
        with McpClient(self.exe, preset="studio", protocol_version=modern) as client:
            self.assertIn(modern, client.server_info["supportedVersions"])
            self.exercise_stdio(client)

    def exercise_stdio(self, client):
        self.assertIn("scene_check_triangle_crossings", {t["name"] for t in client.list_tools()})
        state = client.scene_open()
        sid, rev = state["scene_id"], state["revision"]
        self.assertEqual(rev, 0)
        before = client.scene_inspect(sid, full=True)
        self.assertTrue(client.scene_validate(sid, quality=True)["valid"])
        drawn = client.scene_preview(sid, width=64, height=48)
        self.assertEqual([png_dimensions(x) for x in drawn["images"]], [(64, 48)])
        batch = {"version": 1, "commands": [{"op": "modify_object", "id": "chalk", "position": [0.2, 1.0, 0.1]}]}
        trial = client.scene_preview_draft(sid, rev, batch, width=64, height=48)
        self.assertEqual([png_dimensions(x) for x in trial["images"]], [(64, 48), (64, 48)])
        self.assertEqual(client.scene_inspect(sid, full=True), before)
        self.assertEqual(client.scene_apply(sid, rev, batch)["revision"], 1)
        with self.assertRaises(McpError) as caught:
            client.scene_apply(sid, rev, batch)
        self.assertEqual(caught.exception.detail["code"], "revision_conflict")
        self.assertEqual(client.scene_undo(sid, 1)["revision"], 2)
        self.assertEqual(client.scene_inspect(sid, full=True)["scene"], before["scene"])
        self.assertTrue(client.scene_close(sid)["closed"])

    def test_named_custom_preview_sends_revision_bound_selector(self):
        with self.engine.mcp_client(preset="human") as client:
            sid = client.scene_open()["scene_id"]
            with self.assertRaises(McpError) as caught:
                client.scene_preview(sid, width=64, height=48, actor="adult_manikin",
                                     custom_joint_pose="not_installed", expected_revision=1)
            self.assertEqual(caught.exception.detail["code"], "revision_conflict")
            self.assertEqual(caught.exception.detail["path"], "custom_joint_pose.expected_revision")

    def test_actual_quality_and_mocked_multiview_refinement(self):
        source = self.put_scene()
        control = source.read_bytes()
        fixed = scene_with_sliver()["objects"][0]["geometry"]
        fixed["positions"][-1][1] = 0.65
        batch = {"version": 1, "commands": [{"op": "modify_object", "id": "shape", "geometry": fixed}]}
        sent = []

        def fake_transport(url, headers, payload, timeout):
            parts = payload["messages"][-1]["content"]
            proof = json.loads(parts[0]["text"])
            self.assertEqual(len(parts), 3)
            self.assertTrue(all(x["image_url"]["url"].startswith("data:image/png;base64,") for x in parts[1:]))
            sent.append(proof)
            verdict = {"defects": [], "visual_score": 75.0, "stop": len(sent) == 2}
            if len(sent) == 1:
                verdict["commands_batch"] = batch
            return {"choices": [{"message": {"content": json.dumps(verdict)}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 8}}

        dst = Path(self.room) / "approved scene.json"
        report_path = Path(self.room) / "private report.json"
        with patch.dict(os.environ, {"ROZZ_TEST_MOCK_KEY": "synthetic-only-test-key"}), patch(
            "urllib.request.urlopen", side_effect=AssertionError("real transport disabled")
        ):
            adapter = OpenAICompatibleAdapter(model="synthetic", api_key_env="ROZZ_TEST_MOCK_KEY",
                                               transport=fake_transport, budget=ProviderBudget(max_requests=2))
            report = ai_visual_loop.run_visual_loop(
                self.engine, source, dst, adapter=adapter, report_out=report_path,
                config=ai_visual_loop.LoopConfig(max_iterations=2, angles_deg=(0.0, 50.0), width=64, height=48),
            )
        self.assertEqual([q["quality_assessment"]["rating"]["percent"] for q in sent], [50.0, 100.0])
        self.assertEqual([q["geometry_score"] for q in sent], [50.0, 100.0])
        self.assertTrue(any("sliver" in issue for issue in sent[0]["objective_defects"]))
        self.assertEqual(report["history"][1]["status"], "accepted")
        self.assertEqual(report["stop_reason"], "reviewer_accepted")
        self.assertEqual(report["budget"]["requests_used"], 2)
        self.assertEqual(source.read_bytes(), control)
        self.assertEqual(self.engine.quality(dst)["assessment"]["rating"]["percent"], 100.0)
        self.assertNotIn("synthetic-only-test-key", report_path.read_text(encoding="utf-8"))

    def test_visual_loop_refuses_input_output_alias_before_rendering(self):
        source = self.put_scene()
        initial = source.read_bytes()
        config = ai_visual_loop.LoopConfig(max_iterations=1, angles_deg=(0.0,), width=64, height=48)
        with self.assertRaises(ValueError):
            ai_visual_loop.run_visual_loop(self.engine, source, source, config=config)
        dst = Path(self.room) / "not created.scene.json"
        with self.assertRaises(ValueError):
            ai_visual_loop.run_visual_loop(self.engine, source, dst, report_out=source, config=config)
        self.assertEqual(source.read_bytes(), initial)
        self.assertFalse(dst.exists())


if __name__ == "__main__":
    unittest.main()
