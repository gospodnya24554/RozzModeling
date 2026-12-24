"""Unit tests for the §12 autonomous visual self-inspection loop."""
from __future__ import annotations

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
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from sdk import Engine, OpenAICompatibleAdapter, ProviderBudget  # noqa: E402
import ai_visual_loop  # noqa: E402
from tools._sdk_test_process import activate as activate_fixture  # noqa: E402

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc``\x00\x00"
    b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)

FAKE_ENGINE_LOOP = """#!{python}
import json, sys
from pathlib import Path

args = sys.argv[1:]
cmd = args[0]

def arg_val(flag):
    return args[args.index(flag) + 1]

if cmd == "apply":
    scene = json.loads(Path(arg_val("--scene")).read_text(encoding="utf-8"))
    batch = json.loads(Path(arg_val("--commands")).read_text(encoding="utf-8"))
    for c in batch["commands"]:
        if c["op"] == "set_camera":
            scene["camera"] = c["camera"]
        elif c["op"] == "modify_object":
            if c.get("id") == "FAIL_ME":
                print(json.dumps({{"error": {{"code": "invalid_id", "message": "cannot modify FAIL_ME"}}}}), file=sys.stderr)
                raise SystemExit(1)
            for obj in scene["objects"]:
                if obj["id"] == c["id"]:
                    obj.update({{k: v for k, v in c.items() if k != "op"}})
    Path(arg_val("--out")).write_text(json.dumps(scene), encoding="utf-8")
    print(json.dumps({{"ok": True}}))
elif cmd == "render":
    Path(arg_val("--out")).write_bytes({tiny_png!r})
    print(json.dumps({{"ok": True}}))
elif cmd == "quality":
    scene = json.loads(Path(arg_val("--scene")).read_text(encoding="utf-8"))
    mat_r = scene["objects"][0]["material"]["roughness"]
    if abs(mat_r - 0.5) < 1e-6:
        assessment = {{"score": 96.0, "degenerate_triangles": 0}}
    elif mat_r > 0.9:
        assessment = {{"score": 40.0, "degenerate_triangles": 3}}
    else:
        assessment = {{"score": 65.0, "degenerate_triangles": 1}}
    print(json.dumps({{"ok": True, "assessment": assessment}}))
else:
    print(json.dumps({{"ok": True}}))
"""


class VisualLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.exe = self.root / "fake_engine.py"
        self.exe.write_text(
            FAKE_ENGINE_LOOP.format(python=sys.executable, tiny_png=TINY_PNG),
            encoding="utf-8",
            newline="\n",
        )
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        activate_fixture(self, self.exe)
        self.engine = Engine(self.exe)
        self.input_scene = self.root / "input.scene.json"
        self.input_scene.write_text(
            json.dumps(
                {
                    "version": 1,
                    "camera": {"eye": [0, 1, 4], "target": [0, 0, 0], "fov_y_deg": 45},
                    "light": {"direction": [1, 2, 1], "color": [1, 1, 1], "intensity": 1},
                    "objects": [
                        {
                            "id": "hero",
                            "position": [0, 0, 0],
                            "material": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.2, "metallic": 0.0},
                            "geometry": {"kind": "box", "size": [1, 1, 1]},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.td.cleanup()

    def test_accepts_improvement_and_keeps_input_immutable(self) -> None:
        orig_text = self.input_scene.read_text(encoding="utf-8")
        out_scene = self.root / "best.scene.json"
        report_path = self.root / "report.json"

        def reviewer(ctx):
            if ctx["iteration"] == 0:
                return {
                    "defects": ["roughness too glossy"],
                    "visual_score": 60.0,
                    "stop": False,
                    "commands_batch": {
                        "version": 1,
                        "commands": [
                            {
                                "op": "modify_object",
                                "id": "hero",
                                "material": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.5, "metallic": 0.0},
                            }
                        ],
                    },
                }
            return {"defects": [], "visual_score": 94.0, "stop": True}

        report = ai_visual_loop.run_visual_loop(
            self.engine,
            self.input_scene,
            out_scene,
            config=ai_visual_loop.LoopConfig(max_iterations=3, angles_deg=(0.0, 90.0)),
            reviewer=reviewer,
            report_out=report_path,
        )
        self.assertEqual(report["stop_reason"], "reviewer_accepted")
        self.assertEqual(report["history"][1]["status"], "accepted")
        self.assertGreater(report["best_combined_score"], 90.0)
        saved = json.loads(out_scene.read_text(encoding="utf-8"))
        self.assertEqual(saved["objects"][0]["material"]["roughness"], 0.5)
        self.assertEqual(self.input_scene.read_text(encoding="utf-8"), orig_text)
        self.assertTrue(report_path.is_file())

    def test_rejects_regression_and_preserves_baseline(self) -> None:
        out_scene = self.root / "best_reg.scene.json"

        def bad_reviewer(ctx):
            if ctx["iteration"] == 0:
                return {
                    "defects": ["try tweak"],
                    "visual_score": 70.0,
                    "stop": False,
                    "commands_batch": {
                        "version": 1,
                        "commands": [
                            {
                                "op": "modify_object",
                                "id": "hero",
                                "material": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.95, "metallic": 0.0},
                            }
                        ],
                    },
                }
            return {"defects": ["worse"], "visual_score": 30.0, "stop": True}

        report = ai_visual_loop.run_visual_loop(
            self.engine,
            self.input_scene,
            out_scene,
            config=ai_visual_loop.LoopConfig(max_iterations=2, angles_deg=(0.0,)),
            reviewer=bad_reviewer,
        )
        self.assertEqual(report["history"][1]["status"], "rejected_regression")
        saved = json.loads(out_scene.read_text(encoding="utf-8"))
        self.assertEqual(saved["objects"][0]["material"]["roughness"], 0.2)

    def test_openai_adapter_budget_stops_cleanly_without_secret_leak(self) -> None:
        env_name = "ROZZ_LOOP_TEST_KEY"
        secret = "sk-loop-secret-77777"
        os.environ[env_name] = secret
        try:
            def fake_transport(url, headers, payload, timeout):
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "defects": ["minor"],
                                        "visual_score": 70.0,
                                        "stop": False,
                                        "commands_batch": {
                                            "version": 1,
                                            "commands": [
                                                {
                                                    "op": "modify_object",
                                                    "id": "hero",
                                                    "material": {
                                                        "base_color": [0.5, 0.5, 0.5],
                                                        "roughness": 0.5,
                                                        "metallic": 0.0,
                                                    },
                                                }
                                            ],
                                        },
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 50},
                }

            adapter = OpenAICompatibleAdapter(
                model="gpt-4.1-mini",
                api_key_env=env_name,
                budget=ProviderBudget(max_requests=1),
                transport=fake_transport,
            )
            report_path = self.root / "budget_report.json"
            report = ai_visual_loop.run_visual_loop(
                self.engine,
                self.input_scene,
                self.root / "out_budget.scene.json",
                config=ai_visual_loop.LoopConfig(max_iterations=3, angles_deg=(0.0,)),
                adapter=adapter,
                report_out=report_path,
            )
            self.assertTrue(report["stop_reason"].startswith("budget_exceeded"))
            self.assertEqual(report["budget"]["requests_used"], 1)
            self.assertNotIn(secret, report_path.read_text(encoding="utf-8"))
        finally:
            os.environ.pop(env_name, None)

    def test_recovers_on_patch_apply_error(self) -> None:
        def invalid_patch_reviewer(ctx):
            return {
                "defects": ["bad id"],
                "visual_score": 50.0,
                "stop": False,
                "commands_batch": {
                    "version": 1,
                    "commands": [
                        {
                            "op": "modify_object",
                            "id": "FAIL_ME",
                            "position": [1, 2, 3],
                        }
                    ],
                },
            }

        out_scene = self.root / "out_err.scene.json"
        report = ai_visual_loop.run_visual_loop(
            self.engine,
            self.input_scene,
            out_scene,
            config=ai_visual_loop.LoopConfig(max_iterations=2, angles_deg=(0.0,)),
            reviewer=invalid_patch_reviewer,
        )
        self.assertEqual(report["stop_reason"], "patch_apply_failed")
        self.assertEqual(report["history"][1]["status"], "rejected_apply_error")
        self.assertTrue(out_scene.is_file())


if __name__ == "__main__":
    unittest.main()
