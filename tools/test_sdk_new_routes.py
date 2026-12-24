import unittest
from unittest.mock import patch
from sdk.rozzmodeling import Engine

class EngineRoutes(unittest.TestCase):
    def test_planar_projection(self):
        engine = object.__new__(Engine)
        with patch.object(engine, "_call", return_value={"ok": True}) as call:
            self.assertEqual(engine.project_planar_uv0("scene a.json", "mesh", "new.json"), {"ok": True})
            call.assert_called_once_with("project-planar-uv0", "--scene", "scene a.json", "--object", "mesh", "--out", "new.json")

    def test_gpu_window_and_timing(self):
        engine = object.__new__(Engine)
        with patch.object(engine, "_call") as call:
            engine.window_gpu("scene.json")
            call.assert_called_once_with("window-gpu", "--scene", "scene.json")
            call.reset_mock()
            engine.window_gpu("scene.json", width=640, height=360, frames=5, warmup=0)
            call.assert_called_once_with("window-gpu", "--scene", "scene.json", "--width", "640", "--height", "360", "--frames", "5", "--warmup", "0")
            call.reset_mock()
            with self.assertRaises(ValueError):
                engine.window_gpu("scene.json", warmup=3)
            call.assert_not_called()
