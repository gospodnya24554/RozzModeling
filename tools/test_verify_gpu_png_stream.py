"""Exercise parity CLI identity preflight without touching any GPU."""
import contextlib
import hashlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def load(path):
    spec = importlib.util.spec_from_file_location("verify_gpu_png_stream", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT = Path(os.environ.get(
    "ROZZ_GPU_PNG_VERIFIER", Path(__file__).with_name("verify_gpu_png_stream.py"),
))
PIN = os.environ.get("ROZZ_GPU_PNG_SAME_ELF")
OTHER = os.environ.get("ROZZ_GPU_PNG_DIFFERENT_ELF")


class IdentityPreflight(unittest.TestCase):
    def invoke(self, old, new, out, *, refuse):
        tool = load(SCRIPT)
        stderr = io.StringIO()
        args = [str(SCRIPT), str(new), "--baseline", str(old), "--proof-dir", str(out)]
        with patch.object(sys, "argv", args), patch.dict(os.environ, {"WGPU_BACKEND": "gl"}):
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                # Avoid the expensive backend below this scope. The real CLI
                # still reads both executable paths and owns proof-dir creation.
                with patch.object(tool, "run", return_value={"reached": True}) as launch:
                    if refuse:
                        with self.assertRaises(SystemExit) as result:
                            tool.main()
                        self.assertEqual(result.exception.code, 2)
                        launch.assert_not_called()
                    else:
                        tool.main()
                        launch.assert_called_once()
        if refuse:
            self.assertIn("identical executable SHA-256", stderr.getvalue())
            self.assertFalse(out.exists(), "identical inputs must not leave even a proof directory")
        else:
            self.assertTrue(out.is_dir())
            return launch.call_args

    def test_identical_bytes_at_distinct_paths_are_rejected_before_any_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = root / "packed", root / "mapped"
            old.write_bytes(b"the same executable")
            new.write_bytes(old.read_bytes())
            self.invoke(old, new, root / "results", refuse=True)

    @unittest.skipUnless(PIN, "optional actual pinned ELF input")
    def test_identical_real_elf_is_rejected_before_any_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            known = Path(PIN).resolve(strict=True)
            self.invoke(known, known, Path(tmp) / "r58-identical-elf", refuse=True)

    def test_different_bytes_enter_normal_proof_flow_with_exact_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = root / "packed", root / "mapped"
            old.write_bytes(b"packed executable")
            new.write_bytes(b"mapped executable")
            call = self.invoke(old, new, root / "results", refuse=False)
            self.assertEqual(call.args[1:3], (old.resolve(), new.resolve()))
            self.assertEqual(call.args[-1], {
                "baseline_sha256": hashlib.sha256(old.read_bytes()).hexdigest(),
                "candidate_sha256": hashlib.sha256(new.read_bytes()).hexdigest(),
            })

    @unittest.skipUnless(PIN and OTHER, "optional distinct actual ELF inputs")
    def test_different_real_elf_pair_enters_normal_proof_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(OTHER).resolve(strict=True)
            new = Path(PIN).resolve(strict=True)
            call = self.invoke(old, new, Path(tmp) / "r57-r58-accepted", refuse=False)
            self.assertEqual(call.args[1:3], (old, new))
            identity = call.args[-1]
            self.assertNotEqual(identity["baseline_sha256"], identity["candidate_sha256"])



if __name__ == "__main__":
    unittest.main()
