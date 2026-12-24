#!/usr/bin/env python3
"""Capture bounded CLI observations from a caller-selected RozzModeling binary."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import re
import subprocess
import tempfile
import threading
import time
from typing import NamedTuple

SCHEMA = "rozz-cli-process-v1"
OUTPUT_LIMIT = 65536  # Per stdout/stderr, not per successful packet.
EXE_LIMIT = 512 * 1024 * 1024
SCENE_LIMIT = 2 * 1024 * 1024
HASH = re.compile(r"[0-9a-f]{64}")


class CaptureError(ValueError):
    pass


class Child(NamedTuple):
    returncode: int
    stdout: bytes
    stderr: bytes
    wall_ns: int


def capture_child(argv, *, cwd, timeout, limit=OUTPUT_LIMIT):
    """Parent-observed spawn-to-exit and pipe collection, no shell or OS tool."""
    replies = queue.SimpleQueue()

    def drain(name, pipe):
        try:
            with pipe:
                data = bytearray()
                while chunk := pipe.read(min(4096, limit - len(data) + 1)):
                    if len(data) + len(chunk) > limit:
                        raise CaptureError(f"{name} exceeds {limit} bytes")
                    data.extend(chunk)
                replies.put((name, bytes(data)))
        except (OSError, CaptureError) as error:
            replies.put((name, error))

    def wait():
        try:
            replies.put(("returncode", process.wait()))
        except OSError as error:
            replies.put(("returncode", error))

    started = time.perf_counter_ns()
    deadline = started + int(timeout * 1_000_000_000)
    process = subprocess.Popen(
        argv, cwd=cwd, shell=False, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
    )
    waiter = threading.Thread(target=wait, daemon=True)
    complete = False
    try:
        waiter.start()
        threading.Thread(target=drain, args=("stdout", process.stdout), daemon=True).start()
        threading.Thread(target=drain, args=("stderr", process.stderr), daemon=True).start()
        results = {}
        for _ in range(3):
            pending = (deadline - time.perf_counter_ns()) / 1_000_000_000
            if pending <= 0:
                raise CaptureError("child timed out")
            try:
                name, value = replies.get(timeout=pending)
            except queue.Empty as error:
                raise CaptureError("child timed out") from error
            if isinstance(value, Exception):
                raise CaptureError(str(value)) from value
            results[name] = value
        finished = time.perf_counter_ns()
        if finished > deadline:
            raise CaptureError("child timed out")
        complete = True
        return Child(results["returncode"], results["stdout"], results["stderr"], finished - started)
    finally:
        if not complete:
            try:
                process.kill()
            except OSError:
                pass  # May have exited before the parent observed the failure.
            if waiter.ident is not None:
                waiter.join(timeout=2)


def fingerprint(path, *, expected, limit):
    if expected is not None and not HASH.fullmatch(expected):
        raise CaptureError("expected a lowercase SHA-256 hex digest")
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise CaptureError(f"{path}: expected a nonempty regular file up to {limit} bytes")
    size = 0
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(65536):
            size += len(chunk)
            if size > limit:
                raise CaptureError(f"{path}: file exceeds {limit} bytes")
            digest.update(chunk)
    sha256 = digest.hexdigest()
    if expected is not None and sha256 != expected:
        raise CaptureError(f"{path}: SHA-256 does not match the requested input pin")
    return {"path": str(path), "bytes": size, "sha256": sha256, "expected_sha256": expected}


def require_unchanged(identity, *, limit):
    observed = fingerprint(identity["path"], expected=None, limit=limit)
    if any(observed[key] != identity[key] for key in ("path", "bytes", "sha256")):
        raise CaptureError(f"{identity['path']}: input changed during capture")


def exclusive_json(path, payload):
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(encoded)


def checked_bench(blob, *, width, height, frames, warmup, smoke):
    def no_duplicates(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise CaptureError("duplicate JSON key in bench reply")
        return result

    def duration(value):
        try:
            return type(value) in (int, float) and math.isfinite(value) and value >= 0
        except OverflowError:
            return False

    data = json.loads(blob.decode("utf-8"), object_pairs_hook=no_duplicates)
    if not isinstance(data, dict) or data.get("ok") is not True:
        raise CaptureError("expected one successful bench JSON reply")
    shape = {
        "command": "bench", "backend": "software", "width": width,
        "height": height, "frames": frames, "warmup": warmup,
    }
    if any(type(data.get(key)) is not type(value) or data[key] != value for key, value in shape.items()):
        raise CaptureError("bench reply does not match the requested workload")
    debug = data.get("debug_assertions")
    if type(debug) is not bool or (debug and not smoke):
        raise CaptureError("debug assertions present or unknown; use --allow-debug for a function-only check")
    counts = data.get("geometry")
    keys = ("meshes", "vertices", "triangles")
    if not isinstance(counts, dict) or any(type(counts.get(k)) is not int or counts[k] < 0 for k in keys):
        raise CaptureError("invalid engine geometry counts")
    phases = data.get("phase_timings")
    if (
        not isinstance(phases, dict)
        or type(phases.get("version")) is not int
        or phases["version"] != 1
        or not duration(phases.get("scene_input_ms"))
        or not all(duration(data.get(k)) for k in ("generation_ms", "warmup_ms", "p50_ms", "p95_ms"))
    ):
        raise CaptureError("missing or invalid versioned bench timings")
    for key in ("rss_bytes", "rss_bytes_after_warmup"):
        value = data.setdefault(key, None)
        if value is not None and (type(value) is not int or value <= 0):
            raise CaptureError("invalid engine resident-memory snapshot")
    if smoke:
        return {**shape, "debug_assertions": debug, "geometry": {k: counts[k] for k in keys}}
    return data


def capture(args, *, cwd, timeout):
    reply = capture_child(args, cwd=cwd, timeout=timeout)
    if reply.returncode or reply.stderr:
        message = reply.stderr.decode("utf-8", errors="replace").strip()[:512]
        raise CaptureError(f"{args[1]}: exit {reply.returncode}; {message or 'unexpected child reply'}")
    return reply


def run(options):
    smoke = options.allow_debug
    if not smoke and (not options.exe_sha256 or not options.scene_sha256):
        raise CaptureError("pin the executable and scene SHA-256, or use --allow-debug for function only")
    out = options.out.expanduser().absolute()
    if not out.parent.is_dir():
        raise CaptureError("the report directory must already exist")
    if os.path.lexists(out):
        raise CaptureError("report already exists; choose a new --out")
    exe = fingerprint(options.exe, expected=options.exe_sha256, limit=EXE_LIMIT)
    scene = fingerprint(options.scene, expected=options.scene_sha256, limit=SCENE_LIMIT)
    if os.name == "nt" and Path(exe["path"]).suffix.lower() != ".exe":
        raise CaptureError("on Windows select the EXE directly, not a launcher script")

    dimensions = (17, 11) if smoke else (640, 360)
    width, height = dimensions
    warmup, frames = (1, 2) if smoke else (8, 60)
    repeats = options.repeats if options.repeats is not None else (1 if smoke else 5)
    cases = [
        (name, seed, mode, nwarm, nframe)
        for name, seed in (("empty", ["--preset", "empty"]), ("native", ["--scene", scene["path"]]))
        for mode, nwarm, nframe in (("first", 0, 1), ("warm", warmup, frames))
    ]

    samples = []
    with tempfile.TemporaryDirectory(prefix="RozzModeling CLI capture ") as work:
        for round_index in range(1, repeats + 1):
            launch_args = [exe["path"], "--version"]
            launch = capture(launch_args, cwd=work, timeout=options.timeout)
            version = launch.stdout.decode("utf-8").strip()
            if not re.fullmatch(r"rozzmodeling [^\s]+", version):
                raise CaptureError("unexpected --version reply")
            row = {"round": round_index, "case": "version_launch_exit", "argv": launch_args, "version": version}
            if not smoke:
                row["external_wall_ns"] = launch.wall_ns
            samples.append(row)
            # Alternate case order across rounds, not within a frame sample.
            for name, seed, mode, nwarm, nframe in cases[::1 if round_index % 2 else -1]:
                argv = [
                    exe["path"], "bench", "--backend", "cpu", "--phase-timings", *seed,
                    "--width", str(width), "--height", str(height), "--warmup", str(nwarm),
                    "--frames", str(nframe),
                ]
                reply = capture(argv, cwd=work, timeout=options.timeout)
                engine = checked_bench(reply.stdout, width=width, height=height, frames=nframe,
                                       warmup=nwarm, smoke=smoke)
                if name == "empty" and any(engine["geometry"][key] for key in ("meshes", "vertices", "triangles")):
                    raise CaptureError("empty seed unexpectedly produced geometry")
                row = {"round": round_index, "case": f"{name}_{mode}", "argv": argv, "engine": engine}
                if not smoke:
                    row["external_wall_ns"] = reply.wall_ns
                samples.append(row)

    require_unchanged(exe, limit=EXE_LIMIT)
    require_unchanged(scene, limit=SCENE_LIMIT)
    resident = {
        "Windows": "WorkingSetSize", "Linux": "VmRSS", "Darwin": "mach_task_basic_info.resident_size",
    }.get(platform.system())
    exclusive_json(out, {
        "schema": SCHEMA,
        "purpose": "function_only" if smoke else "cli_observations",
        "performance_eligible": not smoke,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "trust": {
            "basis": "caller_pinned" if exe["expected_sha256"] and scene["expected_sha256"] else "observed_bytes",
            "executable": exe, "scene": scene,
        },
        "host": {
            "system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "python": platform.python_version(), "engine_resident_snapshot": resident,
        },
        "workload": {
            "backend": "cpu", "width": width, "height": height, "repeats": repeats,
            "first": {"warmup": 0, "frames": 1}, "warm": {"warmup": warmup, "frames": frames},
            "launch_proxy": "--version", "max_child_seconds": options.timeout,
            "output_limit_per_pipe_bytes": OUTPUT_LIMIT,
        },
        "samples": samples,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new JSON report; never replaced")
    parser.add_argument("--exe-sha256", help="caller-pinned executable digest; required for measurements")
    parser.add_argument("--scene-sha256", help="caller-pinned scene digest; required for measurements")
    parser.add_argument("--repeats", type=int, choices=range(1, 21), metavar="1..20")
    parser.add_argument("--timeout", type=float, default=30.0, metavar="SECONDS")
    parser.add_argument("--allow-debug", action="store_true", help="tiny function-only run; no timing or memory values")
    options = parser.parse_args()
    if not 0 < options.timeout <= 120:
        parser.error("--timeout must be above zero and at most 120 seconds per child")
    try:
        run(options)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
