"""Run with Python's stdlib only; the child cases are real subprocesses."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from capture_cli_process import (
    CaptureError,
    capture_child,
    checked_bench,
    exclusive_json,
    fingerprint,
    require_unchanged,
)

class Process(unittest.TestCase):
    def run_python(self, work, code, *args, **kw):
        return capture_child([sys.executable, "-c", code, *args], cwd=work,
                             timeout=kw.get("timeout", 8), limit=kw.get("limit", 4096))

    def test_literal_argv_and_two_streams(self):
        with tempfile.TemporaryDirectory(prefix="Rozz путь ") as work:
            marker = str(Path(work) / "модель и свет &.json")
            result = self.run_python(
                work, "import os,sys,json;print(json.dumps([os.getcwd(),sys.argv[1]]));"
                "sys.stderr.write('separate')", marker,
            )
            cwd, argv = json.loads(result.stdout)
            self.assertEqual(Path(cwd).resolve(), Path(work).resolve())
            self.assertEqual(argv, marker)
            self.assertEqual(result.stderr, b"separate")
            self.assertEqual(result.returncode, 0)
            self.assertGreaterEqual(result.wall_ns, 0)

    def test_each_pipe_enforces_its_cap(self):
        with tempfile.TemporaryDirectory() as work:
            for stream in ("stdout", "stderr"):
                with self.subTest(stream=stream), self.assertRaisesRegex(CaptureError, stream + " exceeds"):
                    self.run_python(work, f"import sys;sys.{stream}.buffer.write(b'x'*10000)", limit=200)

    def test_exact_cap_is_allowed_and_exit_status_is_retained(self):
        with tempfile.TemporaryDirectory() as work:
            result = self.run_python(work, "import sys;sys.stdout.buffer.write(b'z'*200);sys.exit(7)", limit=200)
            self.assertEqual(result.stdout, b"z" * 200)
            self.assertEqual(result.returncode, 7)

    def test_deadline_kills_our_child(self):
        with tempfile.TemporaryDirectory() as work, self.assertRaisesRegex(CaptureError, "timed out"):
            self.run_python(work, "import time;time.sleep(5)", timeout=0.1)

class Receipt(unittest.TestCase):
    def bench_reply(self, **changed):
        data = {
            "ok": True, "command": "bench", "backend": "software",
            "width": 17, "height": 11, "frames": 1, "warmup": 0,
            "debug_assertions": True, "geometry": {"meshes": 0, "vertices": 0, "triangles": 0},
            "p50_ms": 0.8, "p95_ms": 0.8, "generation_ms": 0.05, "warmup_ms": 0.,
            "rss_bytes": None, "rss_bytes_after_warmup": 3000, "renderer_bytes": 4518,
            "phase_timings": {"version": 1, "scene_input_ms": 0.1},
        }
        data.update(changed)
        return json.dumps(data).encode()

    def test_smoke_strips_all_measurement_values_and_debug_is_explicit(self):
        args = dict(width=17, height=11, frames=1, warmup=0)
        with self.assertRaisesRegex(CaptureError, "debug"):
            checked_bench(self.bench_reply(), smoke=False, **args)
        smoke = checked_bench(self.bench_reply(), smoke=True, **args)
        for name in ("p50_ms", "rss_bytes", "rss_bytes_after_warmup", "renderer_bytes",
                     "phase_timings", "generation_ms", "warmup_ms"):
            self.assertNotIn(name, smoke)
        self.assertEqual(smoke["geometry"]["triangles"], 0)

    def test_measurement_keeps_null_and_validates_workload(self):
        args = dict(width=17, height=11, frames=1, warmup=0, smoke=False)
        measured = checked_bench(self.bench_reply(debug_assertions=False), **args)
        self.assertIsNone(measured["rss_bytes"])
        self.assertEqual(measured["rss_bytes_after_warmup"], 3000)
        with self.assertRaisesRegex(CaptureError, "workload"):
            checked_bench(self.bench_reply(debug_assertions=False, width=18), **args)
        with self.assertRaisesRegex(CaptureError, "resident"):
            checked_bench(self.bench_reply(debug_assertions=False, rss_bytes=True), **args)

    def test_before_after_identity_and_no_clobber(self):
        with tempfile.TemporaryDirectory() as work:
            source, out = Path(work) / "исходник.bin", Path(work) / "old.json"
            source.write_bytes(b"known")
            identity = fingerprint(source, expected=None, limit=30)
            self.assertEqual(identity["bytes"], 5)
            require_unchanged(identity, limit=30)
            with self.assertRaisesRegex(CaptureError, "SHA-256"):
                fingerprint(source, expected="0"*64, limit=30)
            source.write_bytes(b"other")
            with self.assertRaisesRegex(CaptureError, "changed"):
                require_unchanged(identity, limit=30)
            exclusive_json(out, {"good": True})
            expected = out.read_bytes()
            with self.assertRaises(FileExistsError):
                exclusive_json(out, {"evil": True})
            self.assertEqual(out.read_bytes(), expected)

if __name__ == "__main__":
    unittest.main()
