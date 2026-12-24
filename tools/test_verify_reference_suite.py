"""Offline suite contract tests; fake child output is fault injection, not renderer proof."""

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path


MAGIC = b"\x89PNG\r\n\x1a\n"
W, H = 17, 11


def chunk(kind, data):
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data)))


def sample(w=W, h=H, channels=3):
    return bytes(c for y in range(h) for x in range(w)
                 for c in (((24 + 3*x) % 256, (10 + 11*y) % 256,
                            (x*29 + y*17) % 256, 255)[:channels]))


def raw_rows(pixels, w, h, channels, filters=(0,)):
    stride = w * channels
    rows = bytearray()
    for y in range(h):
        kind = filters[y % len(filters)]
        rows.append(kind)
        origin = y * stride
        for x in range(stride):
            at = origin + x
            left = pixels[at - channels] if x >= channels else 0
            above = pixels[at - stride] if y else 0
            corner = pixels[at - stride - channels] if y and x >= channels else 0
            if kind == 4:
                prediction = left + above - corner
                base = min((left, above, corner), key=lambda v: abs(prediction-v))
            else:
                base = (0, left, above, (left + above) // 2)[kind]
            rows.append((pixels[at] - base) % 256)
    return bytes(rows)


def png(w=W, h=H, channels=3, pixels=None, *, filters=(0,), stream=None, split=False):
    if stream is None:
        pixels = sample(w, h, channels) if pixels is None else pixels
        stream = zlib.compress(raw_rows(pixels, w, h, channels, filters))
    head = struct.pack(">IIBBBBB", w, h, 8, 2 if channels == 3 else 6, 0, 0, 0)
    idat = (stream[:1], stream[1:-2], stream[-2:]) if split else (stream,)
    return (MAGIC + chunk(b"IHDR", head)
            + b"".join(chunk(b"IDAT", part) for part in idat) + chunk(b"IEND", b""))


class PngContract(unittest.TestCase):
    def test_exact_rgb_digest_from_all_five_filters_and_split_idat(self):
        from reference_scene_png import inspect_png

        raw = sample()
        encoded = png(pixels=raw, filters=(0, 1, 2, 3, 4), split=True)
        with tempfile.TemporaryDirectory() as work:
            frame = Path(work) / "полный кадр.png"
            frame.write_bytes(encoded)
            self.assertEqual(inspect_png(frame, W, H), {
                "width": W, "height": H, "channels": 3,
                "png_bytes": len(encoded),
                "png_sha256": hashlib.sha256(encoded).hexdigest(),
                "pixel_sha256": hashlib.sha256(raw).hexdigest(),
                "rgb_min": [min(raw[i::3]) for i in range(3)],
                "rgb_max": [max(raw[i::3]) for i in range(3)],
                "nonuniform": True, "depth_sha256": None,
            })

    def test_wrong_dimension_corrupt_or_unbounded_png_is_not_confirmed(self):
        from reference_scene_png import PngError, inspect_png

        valid = png()
        rows = raw_rows(sample(), W, H, 3)
        rgba = bytearray(sample(channels=4))
        rgba[-1] = 254
        cases = {
            "dimension": png(W + 1, H),
            "bad_crc": valid[:-1] + bytes([valid[-1] ^ 1]),
            "missing_iend": valid[:-12],
            "trailing": valid + b"unexpected suffix",
            "beyond_exact_rows": png(stream=zlib.compress(rows + b"\0" * 1024)),
            "short_rows": png(stream=zlib.compress(rows[:-1])),
            "late_alpha": png(channels=4, pixels=bytes(rgba)),
        }
        with tempfile.TemporaryDirectory() as work:
            frame = Path(work) / "bad.png"
            for label, encoded in cases.items():
                with self.subTest(label=label), self.assertRaises(PngError):
                    frame.write_bytes(encoded)
                    inspect_png(frame, W, H)

    def test_file_cap_and_uniform_or_opaque_profile(self):
        from reference_scene_png import PngError, inspect_png

        with tempfile.TemporaryDirectory() as work:
            frame = Path(work) / "frame.png"
            rgba = bytes([12, 72, 131, 255]) * W * H
            data = png(channels=4, pixels=rgba)
            frame.write_bytes(data)
            report = inspect_png(frame, W, H)
            self.assertEqual(report["channels"], 4)
            self.assertEqual(report["pixel_sha256"], hashlib.sha256(rgba).hexdigest())
            self.assertEqual(report["rgb_min"], [12, 72, 131])
            self.assertEqual(report["rgb_max"], [12, 72, 131])
            self.assertIs(report["nonuniform"], False)
            with frame.open("r+b") as large:
                large.truncate(40 * 1024 * 1024 + 1)
            with self.assertRaises(PngError):
                inspect_png(frame, W, H)


# Fault injector only. It never uses the inspector or executes a renderer.
# Log the actual argv received before responding, so CLI errors cannot be
# mistaken for a passed negative test just because they also exit nonzero.
FAKE_ENGINE = r'''#!/usr/bin/env python3
import json
import shutil
import signal
import sys
from pathlib import Path

root = Path(__file__).parent
argv = sys.argv[1:]
mode = json.loads((root / "control.json").read_text(encoding="utf-8"))
log = root / "calls.jsonl"
index = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0

def option(name):
    return argv[argv.index(name) + 1]

scene = None
if "--scene" in argv:
    scene = json.loads(Path(option("--scene")).read_text(encoding="utf-8"))
with log.open("a", encoding="utf-8") as f:
    row = {"argv": argv}
    if index in (1, 3) and scene is not None:
        row.update(camera=scene["camera"], objects=scene["objects"])
    f.write(json.dumps(row) + "\n")
if argv == ["--version"]:
    print("rozzmodeling synthetic-suite-fixture")
    sys.exit(0)

verb = argv[0]
fault = mode.get("fault") if index == mode.get("index") else None
if fault == "timeout":
    while True:
        signal.pause()
width, height = (int(option(flag)) for flag in ("--width", "--height"))
receipt = {
    "ok": True, "command": verb, "backend": "path_trace_cpu" if verb == "trace" else "software",
    "width": width, "height": height, "generation_ms": 0.125,
    "geometry": {"meshes": 2, "vertices": 12, "triangles": 6, "buffer_bytes": 481},
    "rss_bytes": None,
}
if verb == "bench":
    receipt.update(
        frames=int(option("--frames")), warmup=int(option("--warmup")),
        debug_assertions=False, p50_ms=0.25, p95_ms=0.5, warmup_ms=0.125,
        fps=4., elapsed_ms=0.625, min_ms=0.25, max_ms=0.5, mean_ms=0.375,
        renderer_bytes=503, renderer_bytes_after_warmup=503, rss_bytes_after_warmup=None,
        uncached_shadows=False, executable_bytes=Path(__file__).stat().st_size,
        phase_timings={"version": 1, "scene_input_ms": 0.125},
    )
elif verb in ("render", "trace"):
    out = Path(option("--out"))
    if fault != "missing_png":
        source = root / (fault + ".png" if fault in {"bad_png", "wrong_dims", "flat_png", "rgba_png"}
                         else f"good-{(index - 1) // 2}.png")
        shutil.copyfile(source, out)
        if fault == "too_big":
            with out.open("r+b") as f:
                f.truncate(40 * 1024 * 1024 + 1)
    receipt.update(render_ms=0.5, out=str(out), output_bytes=out.stat().st_size if out.exists() else 0)
    if verb == "trace":
        n = int(option("--samples"))
        receipt.update(format="png", bvh_build_ms=0.125, encode_ms=0.25,
                       tracer_bytes=503, samples=n, traced_samples=width * height * n,
                       seed=int(option("--seed")), denoise="--denoise" in argv)
        if "--water-optics" in argv:
            receipt["water_optics"] = {"object": option("--water-optics"), "profile": "finite_clear_interface"}
    else:
        receipt.update(png_ms=0.25, renderer_bytes=503)
else:
    raise SystemExit(f"unplanned child command: {argv}")

if fault == "missing_record":
    sys.exit(0)
if fault == "bad_record":
    receipt["width"] += 1
if fault == "bad_size_record":
    receipt["output_bytes"] += 1
if fault == "bad_path_record":
    receipt["out"] += ".other"
print(json.dumps(receipt))
if fault == "exit_error":
    sys.stderr.write("injected failure despite a receipt and file if requested\n")
    sys.exit(23)
'''


SCRIPT = Path(os.environ.get(
    "ROZZ_REFERENCE_SUITE", Path(__file__).with_name("verify_reference_suite.py"),
)).resolve()
IDS = ("portrait", "full_body", "island", "forest", "creature", "interior", "ocean")
CAPTURES = ("render",) * 5 + ("trace",) * 2
RUN_W, RUN_H = 41, 33


@unittest.skipUnless(os.name == "posix", "fault-injection fixture is a POSIX executable script")
class SuiteCLI(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="Rozz контроль с пробелами ")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.engine = self.root / "подмена & engine"
        self.engine.write_text(FAKE_ENGINE, encoding="utf-8")
        self.engine.chmod(0o700)
        self.out = self.root / "семь результатов & test"
        self.log = self.root / "calls.jsonl"
        self.receipts = []
        for i in range(len(IDS)):
            pixels = bytearray(sample(RUN_W, RUN_H))
            pixels[0] += i
            data = png(RUN_W, RUN_H, pixels=bytes(pixels))
            (self.root / f"good-{i}.png").write_bytes(data)
            self.receipts.append((data, bytes(pixels)))
        bad = self.receipts[0][0]
        (self.root / "bad_png.png").write_bytes(bad[:-1] + bytes([bad[-1] ^ 1]))
        (self.root / "wrong_dims.png").write_bytes(png(RUN_W + 1, RUN_H))
        (self.root / "rgba_png.png").write_bytes(png(RUN_W, RUN_H, channels=4))
        (self.root / "flat_png.png").write_bytes(
            png(RUN_W, RUN_H, pixels=bytes([14, 36, 200]) * (RUN_W * RUN_H)),
        )

    def run_suite(self, fault=None, index=None, timeout=5):
        (self.root / "control.json").write_text(json.dumps({"fault": fault, "index": index}),
                                                encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--engine", str(self.engine), "--out", str(self.out),
             "--width", str(RUN_W), "--height", str(RUN_H), "--frames", "2", "--warmup", "1",
             "--timeout", str(timeout)],
            cwd=self.root, capture_output=True, timeout=25,
        )

    def calls(self):
        return [json.loads(row) for row in self.log.read_text(encoding="utf-8").splitlines()]

    def assert_rejected(self, reply, at):
        self.assertNotEqual(reply.returncode, 0, reply.stdout)
        self.assertFalse(reply.stdout.strip(), reply.stdout)
        self.assertTrue(reply.stderr.strip())
        calls = self.calls()
        self.assertEqual(len(calls), at + 1, reply.stderr)
        self.assertEqual(calls[0]["argv"], ["--version"])
        self.assertFalse(self.out.exists(), "even a partial proof directory must not be published")

    def test_preexisting_directory_is_not_clobbered_and_engine_is_not_launched(self):
        self.out.mkdir()
        sentinel = self.out / "report.json"
        sentinel.write_bytes(b"keeper: prior archived report")
        reply = self.run_suite()
        self.assertNotEqual(reply.returncode, 0, reply.stdout)
        self.assertFalse(reply.stdout.strip())
        self.assertRegex(reply.stderr.decode(errors="replace").lower(), r"exist|already|new|refus")
        self.assertFalse(self.log.exists(), "preflight must prevent any subprocess")
        self.assertEqual(sorted(self.out.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_bytes(), b"keeper: prior archived report")

    def test_malformed_overlarge_wrong_size_or_uniform_png_cannot_confirm_even_one_case(self):
        for fault in ("bad_png", "wrong_dims", "too_big", "flat_png", "rgba_png", "missing_png"):
            with self.subTest(fault=fault):
                self.assert_rejected(self.run_suite(fault, index=1), at=1)
                self.assertEqual(self.calls()[-1]["argv"][0], "render")
                self.log.unlink()

    def test_child_failure_timeout_and_late_missing_receipt_never_publish(self):
        scenarios = [
            # First render emits a good-looking image and success JSON, then exits nonzero.
            ("exit_error", 1, 5),
            ("bad_path_record", 1, 5),
            ("bad_size_record", 1, 5),
            # A real CPU pair would be complete before this later timeout.
            ("timeout", 3, 1),
            ("bad_record", 4, 5),
            # All seven PNGs already exist privately; six cases are confirmed.
            ("missing_record", 14, 5),
        ]
        for fault, at, timeout in scenarios:
            with self.subTest(fault=fault, at=at):
                reply = self.run_suite(fault, at, timeout=timeout)
                self.assert_rejected(reply, at)
                if fault == "timeout":
                    self.assertRegex(reply.stderr.decode(errors="replace").lower(), r"timed?\s*out|timeout")
                self.log.unlink()

    def test_success_only_after_all_seven_images_and_measurement_pairs(self):
        reply = self.run_suite()
        self.assertEqual(reply.returncode, 0, reply.stderr)
        self.assertEqual(reply.stderr, b"")
        summary = json.loads(reply.stdout)
        self.assertIs(summary["ok"], True)
        self.assertEqual(summary["cases"], 7)
        proof = self.out / "report.json"
        self.assertEqual(Path(summary["report"]).resolve(), proof.resolve())
        self.assertEqual({p.name for p in self.out.iterdir()}, {"report.json", *(f"{i}.png" for i in IDS)})

        report = json.loads(proof.read_bytes())
        self.assertEqual(report["schema"], "rozz-reference-suite-v1")
        self.assertIs(report["ok"], True)
        self.assertEqual([row["id"] for row in report["cases"]], list(IDS))
        self.assertEqual(report["engine"]["sha256"], hashlib.sha256(self.engine.read_bytes()).hexdigest())
        self.assertTrue(report["unmeasured"])
        self.assertTrue(all(v is None for v in report["unmeasured"].values()))
        calls = self.calls()
        self.assertEqual(calls[0]["argv"], ["--version"])
        self.assertEqual(len(calls), 15)
        self.assertEqual(calls[1]["objects"], calls[3]["objects"])
        self.assertNotEqual(calls[1]["camera"], calls[3]["camera"])
        for i, (row, verb) in enumerate(zip(report["cases"], CAPTURES)):
            with self.subTest(case=row["id"]):
                cap, bench = (sample["argv"] for sample in calls[1 + 2*i:3 + 2*i])
                self.assertEqual((cap[0], bench[0]), (verb, "bench"))
                self.assertEqual(cap[cap.index("--width") + 1], str(RUN_W))
                self.assertEqual(cap[cap.index("--height") + 1], str(RUN_H))
                self.assertEqual(bench[bench.index("--backend") + 1], "cpu")
                self.assertEqual(bench[bench.index("--scene") + 1], cap[cap.index("--scene") + 1])
                if verb == "render":
                    self.assertEqual(cap[cap.index("--backend") + 1], "cpu")
                else:
                    self.assertEqual(cap[cap.index("--samples") + 1], "8")
                    self.assertEqual(cap[cap.index("--seed") + 1], "641")
                    self.assertEqual("--water-optics" in cap, row["id"] == "ocean")
                    self.assertEqual("--denoise" in cap, row["id"] == "interior")
                data, pixels = self.receipts[i]
                meta = row["image"]
                self.assertEqual(meta["file"], f"{row['id']}.png")
                self.assertEqual((self.out / meta["file"]).read_bytes(), data)
                self.assertEqual((meta["width"], meta["height"]), (RUN_W, RUN_H))
                self.assertIs(meta["nonuniform"], True)
                self.assertEqual(meta["png_sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(meta["pixel_sha256"], hashlib.sha256(pixels).hexdigest())
                self.assertIsNone(meta["depth_sha256"])
                self.assertEqual(row["render"]["command"], verb)
                self.assertEqual(row["bench"]["command"], "bench")
                self.assertGreaterEqual(row["render"]["external_wall_ns"], 0)
                self.assertGreaterEqual(row["bench"]["external_wall_ns"], 0)


if __name__ == "__main__":
    unittest.main()
