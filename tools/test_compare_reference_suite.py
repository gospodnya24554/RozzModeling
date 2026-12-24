"""Offline compare fault injections; synthesized images/measurements are not performance proof."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare_reference_suite as pair
from reference_scene_png import inspect_png
from test_verify_reference_suite import chunk, png, sample
from verify_reference_suite import BENCH_FLAGS, REFERENCE_SCENES, SCHEMA, UNMEASURED, effective_input, source_bytes


def encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PairContract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="rozz compare fixture ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        sources = {n: source_bytes(n) for n in dict.fromkeys(c.scene_source for c in REFERENCE_SCENES)}
        self.s = 32
        self.frames = {}
        self.reports = {}
        for label in ("left", "right"):
            room = self.root / label
            room.mkdir()
            rows = []
            for i, case in enumerate(REFERENCE_SCENES):
                raw = bytearray(sample(self.s, self.s, 3))
                raw[0] += i
                self.frames[case.id] = bytes(raw)
                file = case.id + ".png"
                path = room / file
                path.write_bytes(png(self.s, self.s, pixels=raw))
                _, effective, source = effective_input(case, sources[case.scene_source])
                geo = {"meshes": 2, "vertices": 9, "triangles": 5, "buffer_bytes": 17}
                trace = case.operation == "trace"
                capture = {
                    "command": case.operation, "backend":"path_trace_cpu" if trace else "software",
                    "flags": list(case.flags), "geometry": geo.copy(), "external_wall_ns": 10,
                    "engine": {"scene_input_ms":None, "generation_ms":0.2, "render_ms":0.3,
                               "encode_ms":0.1, "bvh_build_ms":0.2 if trace else None,
                               "rss_bytes":None, "renderer_bytes":19, "tracer_bytes":29 if trace else None},
                }
                if trace:
                    capture["engine"]["traced_samples"] = 8 * self.s ** 2
                bench = {
                    "command":"bench", "backend":"software", "scope":"software_raster_same_scene",
                    "flags":list(BENCH_FLAGS), "geometry":geo.copy(), "external_wall_ns":12,
                    "engine":{"scene_input_ms":0.06, "generation_ms":0.1, "warmup_ms":0.,
                              "p50_ms":0.3, "p95_ms":0.4, "rss_bytes":None,
                              "rss_bytes_after_warmup":None, "renderer_bytes":31, "renderer_bytes_after_warmup":31},
                }
                rows.append(dict(id=case.id,label=case.label,scope=case.scope,source=source,effective_scene=effective,
                                 image={"file":file,**inspect_png(path,self.s,self.s)},render=capture,bench=bench))
            self.reports[label] = dict(
                schema=SCHEMA, ok=True, scope="offline_cpu_reference_observations",
                captured_utc=f"2026-01-01T12:00:0{int(label == 'right')}+00:00",
                engine=dict(path=f"/{label}/fixture",bytes=43,sha256=sha(label.encode()),
                            version="rozzmodeling synthetic-test",debug_assertions=False),
                host=dict(system="Linux",release="fixture",machine="x86_64",python="3.10"),
                workload=dict(width=self.s,height=self.s,frames=1,warmup=0,timeout_seconds=45.0,
                              output_limit_per_pipe_bytes=65536),unmeasured=UNMEASURED.copy(),cases=rows,
            )

    def run_pair(self, *, pins=None):
        paths = {side: self.root/side/"report.json" for side in self.reports}
        for side, path in paths.items():
            path.write_bytes(encode(self.reports[side]))
        if pins is None:
            pins = {side: sha(path.read_bytes()) for side, path in paths.items()}
        return pair.compare(paths["left"],pins["left"],paths["right"],pins["right"])

    def update_right_image(self, index, image):
        row = self.reports["right"]["cases"][index]
        f = self.root/"right"/row["image"]["file"]
        f.write_bytes(image)
        row["image"] = {"file": f.name, **inspect_png(f,self.s,self.s)}

    def test_exact_rgb_keeps_uncompared_phases_and_memory_separate(self):
        result = self.run_pair()
        self.assertEqual(result["status"],"exact_rgb")
        self.assertEqual(result["performance_status"],"unverified")
        self.assertIsNone(result["unmeasured"]["identical_physical_host"])
        self.assertTrue(all(c["different_rgb_pixels"] == 0 for c in result["cases"]))
        data = result["raw_observations"]
        self.assertEqual(data["scope"],"independent_raw_records_not_a_performance_comparison")
        case = data["left"]["interior"]
        self.assertEqual(case["capture"]["whole_child_wall_ns"],10)
        self.assertIsNone(case["capture"]["engine_phase_ms"]["scene_input_ms"])
        self.assertEqual(case["capture"]["engine_phase_ms"]["bvh_build_ms"],0.2)
        self.assertEqual(case["software_raster_bench"]["engine_phase_ms"]["scene_input_ms"],0.06)
        self.assertIsNone(case["software_raster_bench"]["engine_memory_bytes"]["rss_bytes"])
        self.assertEqual(case["software_raster_bench"]["engine_memory_bytes"]["renderer_bytes"],31)
        self.assertIsNone(result["unmeasured"]["generated_geometry_buffer_identity"])

    def test_true_color_counter_does_not_compare_metrics_on_different_pixels(self):
        raw = bytearray(self.frames["island"])
        raw[0] += 3
        raw[1] += 2
        raw[17] += 1
        self.update_right_image(2, png(self.s, self.s, pixels=raw, filters=(0, 1, 2, 3, 4), split=True))
        result = self.run_pair()
        self.assertEqual(result["status"],"outputs_differ")
        island = result["cases"][2]
        self.assertEqual((island["different_rgb_pixels"],island["max_abs_channel_delta_8bit"],
                          island["sum_abs_rgb_channel_deltas_8bit"]), (2,3,6))
        self.assertIsNone(result["raw_observations"])
        self.assertEqual(result["raw_observations_omitted_because"],"decoded_rgb_or_color_signal_differs")

    def test_encoding_change_is_not_rgb_change_but_color_signal_mismatch_suppresses_observations(self):
        raw = self.frames["island"]
        different_compression = png(self.s, self.s, pixels=raw, filters=(4,), split=True)
        self.update_right_image(2,different_compression)
        result = self.run_pair()
        self.assertEqual(result["status"],"exact_rgb")
        self.assertNotEqual(result["cases"][2]["left_image"]["png_sha256"],result["cases"][2]["right_image"]["png_sha256"])
        rgb_with_srgb = different_compression[:33]+chunk(b"sRGB",b"\x00")+different_compression[33:]
        self.update_right_image(2,rgb_with_srgb)
        result = self.run_pair()
        self.assertEqual(result["status"],"outputs_differ")
        self.assertEqual(result["cases"][2]["different_rgb_pixels"],0)
        self.assertFalse(result["cases"][2]["same_srgb_intent"])
        self.assertIsNone(result["raw_observations"])

    def test_unlike_host_descriptors_keep_rgb_not_numbers(self):
        self.reports["right"]["host"]["machine"] = "aarch64"
        result = self.run_pair()
        self.assertEqual(result["status"],"exact_rgb")
        self.assertFalse(result["host_descriptors_match"])
        self.assertIsNone(result["raw_observations"])
        self.assertEqual(result["raw_observations_omitted_because"],"coarse_host_descriptors_differ")

    def test_incomparable_width_camera_geometry_and_gpu_flags(self):
        work = self.reports["right"]["workload"]
        work["width"] += 1
        with self.assertRaisesRegex(pair.Incomparable,"dimensions"):
            self.run_pair()
        work["width"] -= 1
        self.reports["right"]["cases"][0]["effective_scene"]["camera_override"]["fov_y_deg"] = 36.0
        with self.assertRaisesRegex(pair.Incomparable,"effective native scene"):
            self.run_pair()
        self.reports["right"]["cases"][0]["effective_scene"]["camera_override"]["fov_y_deg"] = 28.0
        row = self.reports["right"]["cases"][2]
        for op in ("render", "bench"):
            row[op]["geometry"]["triangles"] += 1
        with self.assertRaisesRegex(pair.Incomparable,"geometry counts differ"):
            self.run_pair()
        for op in ("render", "bench"):
            row[op]["geometry"]["triangles"] -= 1
        row["render"]["flags"] = ["--backend","gpu"]
        with self.assertRaisesRegex(pair.Incomparable,"different declared CPU backend"):
            self.run_pair()

    def test_corrupt_png_refused_on_identity_before_decode(self):
        path = self.root/"right/island.png"
        original = path.read_bytes()
        invalid = original[:-1]+bytes([original[-1]^1])
        path.write_bytes(invalid)
        with patch.object(pair,"decoded_reference_rgb",wraps=pair.decoded_reference_rgb) as decoded:
            with self.assertRaisesRegex(pair.CaptureError,"right/island PNG: SHA-256 mismatch before interpretation"):
                self.run_pair()
            self.assertFalse(any(c.args[0]==invalid for c in decoded.call_args_list))
        self.reports["right"]["cases"][2]["image"]["png_sha256"] = sha(invalid)
        with self.assertRaisesRegex(pair.CaptureError,"CRC"):
            self.run_pair()

    def test_invalid_depth_claim_timing_and_report_pins_refused(self):
        with self.assertRaisesRegex(pair.CaptureError,"SHA-256 mismatch before interpretation"):
            self.run_pair(pins={"left":"a"*64,"right":"b"*64})
        row = self.reports["right"]["cases"][2]
        row["image"]["depth_sha256"] = "a"*64
        with self.assertRaisesRegex(pair.CaptureError,"invalid image identity"):
            self.run_pair()
        row["image"]["depth_sha256"] = None
        row["render"]["engine"]["scene_input_ms"] = 3
        with self.assertRaisesRegex(pair.CaptureError,"unavailable phase must remain null"):
            self.run_pair()

    def test_traversal_and_linked_png_are_refused(self):
        row = self.reports["right"]["cases"][2]
        row["image"]["file"] = "../left/island.png"
        with self.assertRaisesRegex(pair.CaptureError,"match the requested file"):
            self.run_pair()
        row["image"]["file"] = "island.png"
        path = self.root/"right/island.png"
        dst = path.with_suffix(".held")
        path.rename(dst)
        try:
            path.symlink_to(dst)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation unavailable")
        with self.assertRaisesRegex(pair.CaptureError,"not a link/reparse point"):
            self.run_pair()


if __name__ == "__main__":
    unittest.main()
