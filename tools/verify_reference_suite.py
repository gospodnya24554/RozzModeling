#!/usr/bin/env python3
"""Render and check seven bundled reference scenes with a chosen CPU engine."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import tempfile

from capture_cli_process import (
    EXE_LIMIT, OUTPUT_LIMIT, SCENE_LIMIT, CaptureError, capture, checked_bench,
    exclusive_json, fingerprint, require_unchanged,
)
from reference_scene_manifest import REFERENCE_SCENES
from reference_scene_png import inspect_png


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "rozz-reference-suite-v1"
IDS = ("portrait", "full_body", "island", "forest", "creature", "interior", "ocean")
COUNTS = ("meshes", "vertices", "triangles")
PNG_LIMIT = 2 * 1024 * 1024
BENCH_FLAGS = ("--backend", "cpu", "--phase-timings")
UNMEASURED = dict.fromkeys(
    ("native_windows", "physical_gpu", "weak_pc", "ue5", "live_window", "depth"),
)


def json_object(blob, label):
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise CaptureError(f"{label}: duplicate JSON key")
        return data

    def nonfinite(_value):
        raise CaptureError(f"{label}: nonfinite JSON number")

    obj = json.loads(blob.decode("utf-8-sig"), object_pairs_hook=unique, parse_constant=nonfinite)
    if not isinstance(obj, dict):
        raise CaptureError(f"{label}: expected a JSON object")
    return obj


def duration(data, key):
    value = data.get(key)
    try:
        valid = type(value) in (float, int) and math.isfinite(value) and value >= 0
    except OverflowError:
        valid = False
    if not valid:
        raise CaptureError(f"missing or invalid engine timing: {key}")
    return value


def capacity(data, key, *, resident=False):
    value = data.get(key)
    if value is not None and (type(value) is not int or value < int(resident)):
        raise CaptureError(f"invalid engine capacity: {key}")
    return value


def shape(data, expected):
    for key, value in expected.items():
        if type(data.get(key)) is not type(value) or data[key] != value:
            raise CaptureError(f"engine reply does not match the requested {key}")


def geometry(data):
    geo = data.get("geometry")
    if not isinstance(geo, dict) or any(type(geo.get(k)) is not int or geo[k] <= 0 for k in COUNTS):
        raise CaptureError("expected nonempty reference geometry")
    return {**{k: geo[k] for k in COUNTS}, "buffer_bytes": capacity(geo, "buffer_bytes")}


def checked_render(blob, operation, scene_id, width, height, output, png):
    data = json_object(blob, operation)
    raster = operation == "render"
    backend = "software" if raster else "path_trace_cpu"
    shape(data, {"ok": True, "command": operation, "backend": backend,
                 "width": width, "height": height, "output_bytes": png["png_bytes"]})
    if type(data.get("out")) is not str or Path(data["out"]) != output:
        raise CaptureError("engine reply points at a different output")
    if data.get("debug_assertions", False) is not False:
        raise CaptureError("unexpected debug capture reply")
    if not raster:
        shape(data, {"samples": 8, "traced_samples": 8 * width * height, "seed": 641,
                     "denoise": scene_id == "interior", "format": "png"})
        if scene_id == "ocean" and data.get("water_optics") != {
            "object": "open-sea", "profile": "finite_clear_interface",
        }:
            raise CaptureError("ocean capture did not use the requested optical surface")
    timings = {
        # R98 only exposes input/parse timing for bench; PNG timing includes
        # compression and publication. Never infer one from process wall.
        "scene_input_ms": None,
        "generation_ms": duration(data, "generation_ms"),
        "render_ms": duration(data, "render_ms"),
        "encode_ms": duration(data, "png_ms" if raster else "encode_ms"),
        "bvh_build_ms": None if raster else duration(data, "bvh_build_ms"),
        "rss_bytes": capacity(data, "rss_bytes", resident=True),
        "renderer_bytes": capacity(data, "renderer_bytes"),
        "tracer_bytes": capacity(data, "tracer_bytes"),
    }
    if not raster:
        timings["traced_samples"] = data["traced_samples"]
    return backend, geometry(data), timings


def checked_raster_bench(blob, options, captured_geo):
    # Validate the exact existing versioned receipt; do not treat these
    # raster samples as trace performance for the two trace captures.
    json_object(blob, "bench")
    data = checked_bench(
        blob, width=options.width, height=options.height,
        frames=options.frames, warmup=options.warmup, smoke=False,
    )
    bench_geo = geometry(data)
    if any(bench_geo[k] != captured_geo[k] for k in COUNTS):
        raise CaptureError("capture and raster bench geometry disagree")
    if data["p50_ms"] > data["p95_ms"] or data.get("uncached_shadows", False) is not False:
        raise CaptureError("unexpected raster bench percentile order or shadow mode")
    timings = {k: data[k] for k in ("generation_ms", "warmup_ms", "p50_ms", "p95_ms")}
    timings["scene_input_ms"] = data["phase_timings"]["scene_input_ms"]
    timings.update({k: capacity(data, k, resident=k.startswith("rss")) for k in (
        "rss_bytes", "rss_bytes_after_warmup", "renderer_bytes", "renderer_bytes_after_warmup",
    )})
    return bench_geo, timings


def source_bytes(relative):
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or not relative.endswith(".scene.json"):
        raise CaptureError("unexpected manifest scene path")
    path = (ROOT / Path(*parts.parts)).resolve(strict=True)
    if not path.is_relative_to(ROOT):
        raise CaptureError("manifest scene is outside this source tree")
    identity = fingerprint(path, expected=None, limit=SCENE_LIMIT)
    with path.open("rb") as f:
        raw = f.read(SCENE_LIMIT + 1)
    if len(raw) != identity["bytes"] or hashlib.sha256(raw).hexdigest() != identity["sha256"]:
        raise CaptureError(f"{relative}: input changed during snapshot")
    return identity, raw


def effective_input(case, source):
    """Describe the exact bytes that the runner hands to both CPU paths."""
    identity, raw = source
    camera = case.camera_override.as_dict() if case.camera_override is not None else None
    if camera is not None:
        scene = json_object(raw, case.scene_source)
        scene["camera"] = camera
        raw = (json.dumps(scene, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
    if not 0 < len(raw) <= SCENE_LIMIT:
        raise CaptureError("effective scene exceeds source byte budget")
    checked = {
        "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "camera_override": camera,
    }
    source_info = {k: identity[k] for k in ("bytes", "sha256")}
    return raw, checked, {"path": case.scene_source, **source_info}


def snapshot(case, work, source):
    raw, checked, source_info = effective_input(case, source)
    path = work / f"{case.id}.scene.json"
    with path.open("xb") as f:
        f.write(raw)
    return path, checked, source_info


def require_regular(path, *, limit=None):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise CaptureError("expected a regular file, not a link or other file type")
    if limit is not None and not 0 < info.st_size <= limit:
        raise CaptureError("file is empty or exceeds the reference suite byte limit")


def run_case(options, exe, case, work, source):
    if set(case.flags) & {"--scene", "--out", "--width", "--height", "--commands", "--script"}:
        raise CaptureError("unexpected runner-owned flag in manifest")
    scene_path, effective, source_info = snapshot(case, work, source)
    output = work / f"{case.id}.png"
    dims = ["--width", str(options.width), "--height", str(options.height)]
    render_argv = [
        exe["path"], case.operation, *case.flags, "--scene", str(scene_path), *dims,
        "--out", str(output),
    ]
    reply = capture(render_argv, cwd=work, timeout=options.timeout)
    require_regular(output, limit=PNG_LIMIT)
    image = inspect_png(output, options.width, options.height)
    if image["channels"] != 3:
        raise CaptureError("CPU reference capture requires an RGB8 PNG")
    if image["nonuniform"] is not True:
        raise CaptureError("reference frame is uniform")
    backend, render_geo, render_timings = checked_render(
        reply.stdout, case.operation, case.id, options.width, options.height, output, image,
    )
    render = {
        "command": case.operation, "backend": backend, "flags": list(case.flags),
        "geometry": render_geo, "external_wall_ns": reply.wall_ns, "engine": render_timings,
    }
    bench_argv = [
        exe["path"], "bench", *BENCH_FLAGS, "--scene", str(scene_path), *dims,
        "--frames", str(options.frames), "--warmup", str(options.warmup),
    ]
    reply = capture(bench_argv, cwd=work, timeout=options.timeout)
    bench_geo, bench_timings = checked_raster_bench(reply.stdout, options, render_geo)
    bench = {
        "command": "bench", "backend": "software", "scope": "software_raster_same_scene",
        "flags": list(BENCH_FLAGS), "geometry": bench_geo,
        "external_wall_ns": reply.wall_ns, "engine": bench_timings,
    }
    return {
        "id": case.id, "label": case.label, "scope": case.scope, "source": source_info,
        "effective_scene": effective, "image": {"file": output.name, **image},
        "render": render, "bench": bench,
    }


def destination(path):
    raw = path.expanduser().absolute()
    if raw.name in ("", ".", ".."):
        raise CaptureError("choose a new output directory")
    parent = raw.parent.resolve(strict=True)
    if not parent.is_dir():
        raise CaptureError("output parent must be an existing directory")
    out = parent / raw.name
    if os.path.lexists(out):
        raise CaptureError("output directory already exists; choose a new --out")
    return out


def publish(stage, out, report):
    packet = stage / "report.pending"
    exclusive_json(packet, report)
    # Reserve the final name exclusively; POSIX rename could replace an
    # existing empty directory. Link complete files only, and publish
    # report.json last. A failed transfer cannot create a success packet.
    out.mkdir(mode=0o700)
    try:
        for row in report["cases"]:
            name = row["image"]["file"]
            os.link(stage / row["id"] / name, out / name, follow_symlinks=False)
        os.link(packet, out / "report.json", follow_symlinks=False)
    except (OSError, NotImplementedError) as why:
        raise CaptureError(
            f"could not publish complete report (requires hard-link support): {why}",
        ) from why


def run(options):
    out = destination(options.out)
    exe = fingerprint(options.engine, expected=None, limit=EXE_LIMIT)
    if os.name == "nt" and Path(exe["path"]).suffix.lower() != ".exe":
        raise CaptureError("on Windows select the EXE directly, not a launcher script")
    if tuple(case.id for case in REFERENCE_SCENES) != IDS:
        raise CaptureError("incorrect reference manifest order")
    sources = {
        name: source_bytes(name) for name in dict.fromkeys(c.scene_source for c in REFERENCE_SCENES)
    }
    with tempfile.TemporaryDirectory(prefix=".rozz-reference-", dir=out.parent) as temp:
        stage = Path(temp)
        version = capture([exe["path"], "--version"], cwd=stage, timeout=options.timeout)
        version = version.stdout.decode("utf-8").strip()
        if not re.fullmatch(r"rozzmodeling [!-~]{1,63}", version):
            raise CaptureError("unexpected --version reply")
        cases = []
        for case in REFERENCE_SCENES:
            work = stage / case.id
            work.mkdir(mode=0o700)
            try:
                cases.append(run_case(options, exe, case, work, sources[case.scene_source]))
            except (OSError, ValueError, RecursionError) as why:
                raise CaptureError(f"{case.id}: {why}") from why

        if cases[0]["source"] != cases[1]["source"]:
            raise CaptureError("portrait and full body must use the same source character")
        if cases[0]["image"]["pixel_sha256"] == cases[1]["image"]["pixel_sha256"]:
            raise CaptureError("portrait and full body produced identical decoded frames")

        require_unchanged(exe, limit=EXE_LIMIT)
        for identity, _ in sources.values():
            require_unchanged(identity, limit=SCENE_LIMIT)
        for row in cases:
            work = stage / row["id"]
            scene_path = work / f'{row["id"]}.scene.json'
            png_path = work / row["image"]["file"]
            for path, digest, limit in (
                (scene_path, row["effective_scene"]["sha256"], SCENE_LIMIT),
                (png_path, row["image"]["png_sha256"], PNG_LIMIT),
            ):
                require_regular(path)
                fingerprint(path, expected=digest, limit=limit)

        report = {
            "schema": SCHEMA, "ok": True, "scope": "offline_cpu_reference_observations",
            "captured_utc": datetime.now(timezone.utc).isoformat(),
            "engine": {**{k: exe[k] for k in ("path", "bytes", "sha256")},
                       "version": version, "debug_assertions": False},
            "host": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine(), "python": platform.python_version()},
            "workload": {"width": options.width, "height": options.height, "frames": options.frames,
                         "warmup": options.warmup, "timeout_seconds": options.timeout,
                         "output_limit_per_pipe_bytes": OUTPUT_LIMIT},
            "unmeasured": UNMEASURED, "cases": cases,
        }
        publish(stage, out, report)
    return {"ok": True, "report": str(out / "report.json"), "cases": len(cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True, help="caller-selected engine binary")
    parser.add_argument("--out", type=Path, required=True, help="new directory, never overwritten")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=45.0, help="seconds per child")
    options = parser.parse_args()
    if not (
        32 <= options.width <= 1024 and 32 <= options.height <= 1024
        and options.width * options.height <= 262144
    ):
        parser.error("each dimension must be 32..1024, with up to 262144 pixels")
    if not (1 <= options.frames <= 120 and 0 <= options.warmup <= 30):
        parser.error("--frames must be 1..120 and --warmup 0..30")
    if not 0 < options.timeout <= 120:
        parser.error("--timeout must be above zero and at most 120 seconds per child")
    try:
        receipt = run(options)
    except (OSError, ValueError, RecursionError) as why:
        parser.error(str(why))
    print(json.dumps(receipt, ensure_ascii=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
