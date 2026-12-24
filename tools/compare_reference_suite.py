#!/usr/bin/env python3
"""Compare two independently pinned, existing seven-case CPU reference captures offline."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

from capture_cli_process import CaptureError, EXE_LIMIT, OUTPUT_LIMIT, SCENE_LIMIT, require_unchanged
from reference_scene_png import PngError, decoded_reference_rgb
from verify_reference_suite import (
    BENCH_FLAGS, COUNTS, IDS, PNG_LIMIT, REFERENCE_SCENES, SCHEMA as CAPTURE_SCHEMA,
    UNMEASURED, capacity, duration, effective_input, geometry, json_object, shape, source_bytes,
)


SCHEMA = "rozz-reference-pair-v1"
REPORT_LIMIT = 128 * 1024
DIGEST = re.compile(r"[0-9a-f]{64}")
HOST_FIELDS = ("system", "release", "machine", "python")
WORK_FIELDS = ("width", "height", "frames", "warmup", "timeout_seconds", "output_limit_per_pipe_bytes")
CAPTURE_PHASES = ("scene_input_ms", "generation_ms", "render_ms", "encode_ms", "bvh_build_ms")
BENCH_PHASES = ("scene_input_ms", "generation_ms", "warmup_ms", "p50_ms", "p95_ms")
CAPTURE_MEMORY = ("rss_bytes", "renderer_bytes", "tracer_bytes")
BENCH_MEMORY = ("rss_bytes", "rss_bytes_after_warmup", "renderer_bytes", "renderer_bytes_after_warmup")


class Incomparable(CaptureError):
    """The declared measured inputs or settings do not meet the paired contract."""


def need(condition, why):
    if not condition:
        raise CaptureError(why)


def need_pair(condition, why):
    if not condition:
        raise Incomparable(why)


def pins(value):
    return type(value) is str and DIGEST.fullmatch(value) is not None


def fields(obj, keys, label):
    need(type(obj) is dict and obj.keys() == set(keys), f"{label}: unexpected fields")
    return obj


def exact(a, b):
    # JSON's booleans and numeric representations are not interchangeable
    # here, even where Python compares them equal.
    return json.dumps(a, allow_nan=False, sort_keys=True, separators=(",", ":")) == json.dumps(
        b, allow_nan=False, sort_keys=True, separators=(",", ":"),
    )


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _regular_leaf(path, limit, label):
    st = path.lstat()
    reparse = getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    need(stat.S_ISREG(st.st_mode) and not reparse, f"{label}: expected a regular file, not a link/reparse point")
    need(0 < st.st_size <= limit, f"{label}: file size outside bounds")
    return st


def read_pinned(path, expected, limit, label):
    need(pins(expected), f"{label}: expected lowercase SHA-256 pin")
    before = _regular_leaf(path, limit, label)
    flags = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    with open(path, "rb", opener=lambda name, mode: os.open(name, mode | flags)) as stream:
        opened = os.fstat(stream.fileno())
        need(stat.S_ISREG(opened.st_mode) and opened.st_size == before.st_size,
             f"{label}: file changed before reading")
        if before.st_ino and opened.st_ino:
            need(before.st_ino == opened.st_ino and (
                not before.st_dev or not opened.st_dev or before.st_dev == opened.st_dev
            ), f"{label}: file changed before reading")
        data = stream.read(limit + 1)
        need(len(data) == opened.st_size and _stamp(opened) == _stamp(os.fstat(stream.fileno())),
             f"{label}: file changed during reading")
    need(_stamp(before) == _stamp(_regular_leaf(path, limit, label)), f"{label}: file changed during reading")
    need(hashlib.sha256(data).hexdigest() == expected, f"{label}: SHA-256 mismatch before interpretation")
    return data


def load_report(path, pinned, label):
    path = path.expanduser().absolute()
    report = json_object(read_pinned(path, pinned, REPORT_LIMIT, label), label)
    fields(report, (
        "schema", "ok", "scope", "captured_utc", "engine", "host", "workload", "unmeasured", "cases",
    ), label)
    shape(report, {"schema": CAPTURE_SCHEMA, "ok": True, "scope": "offline_cpu_reference_observations"})
    need(exact(report["unmeasured"], UNMEASURED), f"{label}: unsupported measurement labels")
    captured = report["captured_utc"]
    need(type(captured) is str and 0 < len(captured) <= 64, f"{label}: invalid capture time label")
    try:
        captured = datetime.fromisoformat(captured)
    except ValueError as exc:
        raise CaptureError(f"{label}: invalid capture time label") from exc
    need(captured.utcoffset() == timedelta(0), f"{label}: expected a UTC capture time label")
    engine = fields(report["engine"], ("path", "bytes", "sha256", "version", "debug_assertions"), f"{label}: engine")
    need(engine["debug_assertions"] is False and integer(engine["bytes"], 1, EXE_LIMIT) and pins(engine["sha256"])
         and type(engine["path"]) is str and 0 < len(engine["path"]) <= 4096
         and type(engine["version"]) is str and re.fullmatch(r"rozzmodeling [!-~]{1,63}", engine["version"]),
         f"{label}: invalid Release binary identity")
    host = fields(report["host"], HOST_FIELDS, f"{label}: host")
    need(all(type(v) is str and len(v) <= 256 for v in host.values()), f"{label}: invalid host descriptors")
    work = fields(report["workload"], WORK_FIELDS, f"{label}: workload")
    w, h = work["width"], work["height"]
    need(integer(w, 32, 1024) and integer(h, 32, 1024) and w * h <= 262144
         and integer(work["frames"], 1, 120) and integer(work["warmup"], 0, 30)
         and duration(work, "timeout_seconds") > 0 and work["timeout_seconds"] <= 120
         and integer(work["output_limit_per_pipe_bytes"], OUTPUT_LIMIT, OUTPUT_LIMIT),
         f"{label}: reference workload outside bounds")
    rows = report["cases"]
    need(type(rows) is list and len(rows) == len(IDS) and all(type(row) is dict for row in rows)
         and tuple(row.get("id") for row in rows) == IDS, f"{label}: expected all seven ordered cases")
    return path, report


def checked_phase(value, case, work, bench):
    phase = "bench" if bench else "render"
    top = ("command", "backend", "flags", "geometry", "external_wall_ns", "engine")
    row = fields(value, top + (("scope",) if bench else ()), f"{case.id}: {phase}")
    tracer = not bench and case.operation == "trace"
    expected = {"command": "bench" if bench else case.operation,
                "backend": "path_trace_cpu" if tracer else "software",
                "flags": list(BENCH_FLAGS if bench else case.flags)}
    if bench:
        expected["scope"] = "software_raster_same_scene"
    need_pair(all(exact(row[k], want) for k, want in expected.items()),
              f"{case.id}: different declared CPU backend, phase or quality flags")
    geometry_info = geometry(row)
    fields(row["geometry"], (*COUNTS, "buffer_bytes"), f"{case.id}: geometry")
    phases = BENCH_PHASES if bench else CAPTURE_PHASES
    memory = BENCH_MEMORY if bench else CAPTURE_MEMORY
    engine = fields(row["engine"], (*phases, *memory, *(("traced_samples",) if tracer else ())), f"{case.id}: {phase} engine")
    if tracer:
        need_pair(integer(engine["traced_samples"], 8 * work["width"] * work["height"], 8 * work["width"] * work["height"]),
                  f"{case.id}: different trace sample workload")
    phase_ms = {}
    for key in phases:
        if not bench and (key == "scene_input_ms" or (key == "bvh_build_ms" and not tracer)):
            need(engine[key] is None, f"{case.id}: unavailable phase must remain null: {key}")
            phase_ms[key] = None
        else:
            phase_ms[key] = duration(engine, key)
    need(not bench or phase_ms["p50_ms"] <= phase_ms["p95_ms"], f"{case.id}: invalid raster percentile order")
    memory_bytes = {k: capacity(engine, k, resident=k.startswith("rss")) for k in memory}
    memory_bytes["geometry_buffer_bytes"] = geometry_info["buffer_bytes"]
    wall = row["external_wall_ns"]
    need(integer(wall, 0, 2**64 - 1), f"{case.id}: invalid whole child wall time")
    return {k: geometry_info[k] for k in COUNTS}, {
        "whole_child_wall_ns": wall, "engine_phase_ms": phase_ms, "engine_memory_bytes": memory_bytes,
    }


def checked_case(row, case, source, work):
    fields(row, ("id", "label", "scope", "source", "effective_scene", "image", "render", "bench"), case.id)
    _, effective, expected_source = effective_input(case, source)
    need_pair(exact(row["source"], expected_source) and exact(row["effective_scene"], effective),
              f"{case.id}: source bytes or effective native scene/camera differ from the trusted reference")
    need_pair(row["label"] == case.label and row["scope"] == case.scope,
              f"{case.id}: different reference recipe")
    capture_counts, capture = checked_phase(row["render"], case, work, bench=False)
    bench_counts, bench = checked_phase(row["bench"], case, work, bench=True)
    need(capture_counts == bench_counts, f"{case.id}: capture/bench geometry counts disagree")
    return capture_counts, {"capture": capture, "software_raster_bench": bench}


def checked_frame(directory, row, case, work, side):
    label = f"{side}/{case.id} PNG"
    file = case.id + ".png"
    fields(row, ("file", "width", "height", "channels", "png_bytes", "png_sha256", "pixel_sha256",
                 "rgb_min", "rgb_max", "nonuniform", "depth_sha256"), label)
    shape(row, {"file": file, "width": work["width"], "height": work["height"], "channels": 3,
                "nonuniform": True})
    need(row["depth_sha256"] is None and pins(row["pixel_sha256"])
         and integer(row["png_bytes"], 1, PNG_LIMIT), f"{label}: invalid image identity")
    # Interpret only the same immutable compressed bytes whose digest was
    # pinned by the independently trusted report. Never open a path from
    # the report or re-open the file for decoding.
    raw = read_pinned(directory / file, row["png_sha256"], row["png_bytes"], label)
    need(len(raw) == row["png_bytes"], f"{label}: PNG length does not match receipt")
    try:
        info, rgb, srgb = decoded_reference_rgb(raw, work["width"], work["height"])
    except PngError as exc:
        raise CaptureError(f"{label}: {exc}") from exc
    need(exact(row, {"file": file, **info}), f"{label}: decoded image does not match receipt")
    return info, rgb, srgb


def rgb_delta(left, right):
    if left == right:
        return {"pixels_compared": len(left) // 3, "different_rgb_pixels": 0,
                "max_abs_channel_delta_8bit": 0, "sum_abs_rgb_channel_deltas_8bit": 0}
    delta = [0, 0, 0]
    pixels = changed = largest = abs_sum = 0
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        delta[i % 3] = abs(a - b)
        if i % 3 == 2:
            pixels += 1
            high = max(delta)
            largest = max(largest, high)
            changed += int(high > 0)
            abs_sum += sum(delta)
    return {
        "pixels_compared": pixels, "different_rgb_pixels": changed,
        "max_abs_channel_delta_8bit": largest, "sum_abs_rgb_channel_deltas_8bit": abs_sum,
    }


def compare(left, left_pin, right, right_pin):
    need(left_pin != right_pin, "use two distinct report snapshots, not the same capture twice")
    left_path, a = load_report(left, left_pin, "left report")
    right_path, b = load_report(right, right_pin, "right report")
    work = a["workload"]
    need_pair(exact(work, b["workload"]),
              "declared dimensions, frame count, warm-up, timeout or output cap differ")
    need(tuple(case.id for case in REFERENCE_SCENES) == IDS, "invalid trusted reference case order")
    sources = {name: source_bytes(name) for name in dict.fromkeys(c.scene_source for c in REFERENCE_SCENES)}
    verified = []
    for case, l, r in zip(REFERENCE_SCENES, a["cases"], b["cases"], strict=True):
        ag, left_obs = checked_case(l, case, sources[case.scene_source], work)
        bg, right_obs = checked_case(r, case, sources[case.scene_source], work)
        need_pair(ag == bg, f"{case.id}: declared geometry counts differ across captures")
        verified.append((case, l, r, ag, left_obs, right_obs))

    result, observed = [], {"left": {}, "right": {}}
    outputs_exact = True
    for case, l, r, geo, left_obs, right_obs in verified:
        li, lg, lt = checked_frame(left_path.parent, l["image"], case, work, "left")
        ri, rg, rt = checked_frame(right_path.parent, r["image"], case, work, "right")
        diff = rgb_delta(lg, rg)
        exact_case = diff["different_rgb_pixels"] == 0 and lt == rt
        outputs_exact = outputs_exact and exact_case
        result.append({
            "id": case.id, "source": l["source"], "effective_scene": l["effective_scene"],
            "geometry_counts": geo, "capture": {"command": l["render"]["command"],
                "backend": l["render"]["backend"], "flags": l["render"]["flags"]},
            "software_raster_bench_flags": l["bench"]["flags"],
            "left_image": {"png_sha256": li["png_sha256"], "pixel_sha256": li["pixel_sha256"], "srgb_intent": lt},
            "right_image": {"png_sha256": ri["png_sha256"], "pixel_sha256": ri["pixel_sha256"], "srgb_intent": rt},
            "same_srgb_intent": lt == rt, **diff,
        })
        observed["left"][case.id] = left_obs
        observed["right"][case.id] = right_obs
    for side in ("left_image", "right_image"):
        need(result[0][side]["pixel_sha256"] != result[1][side]["pixel_sha256"],
             f"{side}: reference portrait and full body decoded to the same image")
    for identity, _ in sources.values():
        require_unchanged(identity, limit=SCENE_LIMIT)
    aligned_hosts = a["host"] == b["host"]
    reason = ("decoded_rgb_or_color_signal_differs" if not outputs_exact
              else "coarse_host_descriptors_differ" if not aligned_hosts else None)
    if reason is None:
        observations = {"scope": "independent_raw_records_not_a_performance_comparison", **observed}
    else:
        observations = None

    return {
        "schema": SCHEMA, "scope": "offline_cpu_reference_pair", "status": "exact_rgb" if outputs_exact else "outputs_differ",
        "declared_inputs_match": True, "workload": work, "performance_status": "unverified",
        "host_descriptors_match": aligned_hosts, "raw_observations": observations, "raw_observations_omitted_because": reason,
        "left": {"report_sha256": left_pin, "engine": a["engine"], "host": a["host"]},
        "right": {"report_sha256": right_pin, "engine": b["engine"], "host": b["host"]},
        "unmeasured": {**UNMEASURED, "identical_physical_host": None, "generated_geometry_buffer_identity": None,
                       "calibrated_display_color": None},
        "cases": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True, help="first run's report.json")
    parser.add_argument("--left-sha256", required=True, help="first trusted report SHA-256")
    parser.add_argument("--right", type=Path, required=True, help="second run's report.json")
    parser.add_argument("--right-sha256", required=True, help="second trusted report SHA-256")
    opts = parser.parse_args()
    try:
        answer = compare(opts.left, opts.left_sha256, opts.right, opts.right_sha256)
    except Incomparable as why:
        print(json.dumps({"schema": SCHEMA, "status": "incomparable", "reason": str(why)}, ensure_ascii=True), file=sys.stderr)
        return 3
    except (OSError, ValueError, RecursionError, OverflowError) as why:
        print(json.dumps({"schema": SCHEMA, "status": "invalid", "reason": str(why)}, ensure_ascii=True), file=sys.stderr)
        return 2
    print(json.dumps(answer, ensure_ascii=True, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
