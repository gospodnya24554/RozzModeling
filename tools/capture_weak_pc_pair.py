#!/usr/bin/env python3
"""Capture paired local empty/Bindery observations, not a physical-PC certification."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import threading
import time

# Leave the issued R135 launcher, historical receipt and benchmark unchanged.
from capture_cli_process import CaptureError, EXE_LIMIT, SCENE_LIMIT
from capture_cli_process import capture_child, checked_bench, fingerprint, require_unchanged

SCHEMA = "rozz-weak-pc-pair-v1"
BINDERY_DIGEST = "6f421cd5e09cf17fe7ccf2cb27466c66ef70181ecd8e7168318e7f41bdcb89c6"
EMPTY_DIGEST = "14b07df68936154df47519b30f3ed0cf61dadb833645d18639398b709fa692d6"
# Exact bytes from the issued R135 CLI's "demo --preset empty", no final LF.
EMPTY_NATIVE = (b'{"version":1,"camera":{"eye":[4.0,3.0,7.0],"target":[0.0,0.0,0.0],'
                b'"fov_y_deg":40.0},"light":{"direction":[-0.66,0.82,0.42],'
                b'"color":[1.0,0.92,0.79],"intensity":4.15},"objects":[]}')
BASELINE = (640, 360, 8, 60)
PROFILES = {"observe": BASELINE, "probe": (128, 72, 2, 7), "smoke": (17, 11, 1, 2)}
COUNTS = {"empty": (0, 0, 0), "bindery": (20, 738, 632)}
GEOMETRY_KEYS = ("meshes", "vertices", "triangles")
SYSTEM_POLL_SECONDS = 0.2
SYSTEM_POLL_LIMIT = 64
FIFO_BASIS = "native FIFO queue-present return intervals; not compositor scanout"
FIFO_UNAVAILABLE = frozenset((
    "gpu_surface_disabled", "gpu_surface_window", "gpu_surface_create",
    "gpu_surface_adapter", "gpu_surface_format", "gpu_surface_extent",
    "gpu_surface_upload", "gpu_surface_configure", "gpu_surface_incomplete", "gpu_surface_lost",
))


class Problem(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Problem("usage", message)


def finite(v, *, positive=False):
    try:
        return type(v) in (float, int) and math.isfinite(v) and (v > 0 if positive else v >= 0)
    except OverflowError:
        return False


def strict_json(blob):
    def unique(pairs):
        values = {}
        for k, v in pairs:
            if k in values:
                raise Problem("child_reply", "duplicate child JSON key")
            values[k] = v
        return values

    def constant(_):
        raise Problem("child_reply", "nonfinite child JSON value")

    def float_value(raw):
        number = float(raw)
        if not math.isfinite(number):
            constant(raw)
        return number

    try:
        obj = json.loads(blob.decode("utf-8"), object_pairs_hook=unique,
                         parse_constant=constant, parse_float=float_value)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as e:
        raise Problem("child_reply", "expected exactly one UTF-8 child JSON object") from e
    except ValueError as e:
        if isinstance(e, Problem):
            raise
        raise Problem("child_reply", "invalid numeric value in child JSON") from e
    if not isinstance(obj, dict):
        raise Problem("child_reply", "expected one child JSON object")
    return obj


def exact_fields(obj, fields):
    return isinstance(obj, dict) and all(type(obj.get(k)) is type(v) and obj.get(k) == v
                                        for k, v in fields.items())


def pair_order(round_number):
    return ("empty", "bindery") if round_number % 2 else ("bindery", "empty")


def checked_geometry(raw, cased):
    expected = dict(zip(GEOMETRY_KEYS, COUNTS[cased]))
    if not exact_fields(raw, expected):
        raise Problem("fixture_geometry", f"unexpected {cased} geometry")
    return expected


def checked_resident(data, keys, *, exact=False):
    if not isinstance(data, dict) or (exact and set(data) != set(keys)):
        raise Problem("child_reply", "invalid process resident snapshot object")
    out = {}
    for key in keys:
        v = data.get(key)
        if v is not None and (type(v) is not int or not 0 < v <= 1 << 60):
            raise Problem("child_reply", "invalid process resident snapshot value")
        out[key] = v
    return out


def checked_cpu(blob, *, cased, width, height, warmup, frames, smoke, binary_size):
    strict_json(blob)
    try:
        row = checked_bench(blob, width=width, height=height, frames=frames, warmup=warmup, smoke=smoke)
    except (ValueError, KeyError) as e:
        raise Problem("child_reply", str(e)) from e
    counts = checked_geometry(row["geometry"], cased)
    if smoke:
        return {"geometry": counts, "debug_assertions": row["debug_assertions"]}
    if not exact_fields(row, {"debug_assertions": False, "executable_bytes": binary_size,
                              "uncached_shadows": False}):
        raise Problem("child_reply", "unexpected executable size or offscreen CPU settings")
    timing = ("generation_ms", "warmup_ms", "p50_ms", "p95_ms", "min_ms", "max_ms", "mean_ms", "elapsed_ms")
    if not all(finite(row.get(k)) for k in timing) or not (
            row["min_ms"] <= row["p50_ms"] <= row["p95_ms"] <= row["max_ms"]):
        raise Problem("child_reply", "invalid CPU offscreen times")
    heap = ("renderer_bytes_after_warmup", "renderer_bytes")
    if any(type(row.get(k)) is not int or not 0 <= row[k] <= 1 << 60 for k in heap):
        raise Problem("child_reply", "invalid logical CPU renderer bytes")
    resident = checked_resident(row, ("rss_bytes_after_warmup", "rss_bytes"))
    return {
        "geometry": counts,
        "process_resident_snapshots_bytes": {
            "after_warmup": resident["rss_bytes_after_warmup"], "after_run": resident["rss_bytes"],
        },
        "logical_cpu_renderer_bytes_not_process_rss": {
            "after_warmup": row["renderer_bytes_after_warmup"], "after_run": row["renderer_bytes"],
        },
        "engine_cpu_offscreen_ms": {"scene_input_ms": row["phase_timings"]["scene_input_ms"],
                                    **{k: row[k] for k in timing}},
    }


def fifo_unavailable(returncode, stdout, stderr):
    if returncode <= 0 or stdout:
        raise Problem("fifo_reply", "failed FIFO capture unexpectedly produced data")
    row = strict_json(stderr)
    details = row.get("error")
    if set(row) != {"ok", "error"} or row["ok"] is not False or not isinstance(details, dict):
        raise Problem("fifo_reply", "expected a typed unavailable FIFO reply without metrics")
    if (set(details) != {"code", "path", "message"} or
        any(not isinstance(details[k], str) or not details[k] or len(details[k]) > 1024 for k in details) or
        details["code"] not in FIFO_UNAVAILABLE):
        raise Problem("fifo_reply", "unexpected FIFO failure classification")
    return details


def checked_fifo(blob, *, cased, width, height, warmup, frames):
    row = strict_json(blob)
    if not exact_fields(row, {
        "ok": True, "command": "window-gpu", "backend": "wgpu_surface",
        "width": width, "height": height, "warmup_presents": warmup,
        "successful_presents": warmup + frames, "present_mode": "Fifo",
        "physical_scanout_measured": False, "capture_readback": False,
        "swapchain_and_driver_memory_included": False, "monitor_refresh_hz": None,
    }) or "monitor_refresh_hz" not in row:
        raise Problem("fifo_reply", "unexpected FIFO workload or claim")
    if not isinstance(row.get("adapter"), str) or not 0 < len(row["adapter"]) <= 512 or (
        type(row.get("adapter_is_software")) is not bool or
        row.get("window_backend") not in ("win32", "x11") or
        row.get("surface_format") not in ("Rgba8UnormSrgb", "Bgra8UnormSrgb")
    ):
        raise Problem("fifo_reply", "invalid FIFO adapter/surface identity")
    counts = checked_geometry(row.get("geometry"), cased)
    logical = row.get("logical_renderer_gpu_bytes")
    if type(logical) is not int or not 0 < logical <= 1 << 60:
        raise Problem("fifo_reply", "invalid retained GPU allocation count")
    r = checked_resident(row.get("process_rss_bytes"),
                         ("startup", "uploaded", "after_warmup", "after_run"), exact=True)
    stats = row.get("metrics")
    if not exact_fields(stats, {"measurement": FIFO_BASIS, "measured_presents": frames,
                                "sample_intervals": frames - 1}) or not (
        finite(stats.get("elapsed_seconds"), positive=True) and
        finite(stats.get("present_queue_fps"), positive=True) and
        math.isclose(stats["present_queue_fps"], (frames - 1) / stats["elapsed_seconds"], rel_tol=1e-8)
    ):
        raise Problem("fifo_reply", "invalid FIFO inter-present measurement")
    distributions = {}
    for phase in ("frame_gap_ms", "acquire_ms", "submit_and_present_call_ms"):
        quantum = stats.get(phase)
        levels = ("p50", "p95", "p99", "max")
        if not isinstance(quantum, dict) or not all(finite(quantum.get(k)) for k in levels):
            raise Problem("fifo_reply", f"invalid FIFO {phase}")
        values = [quantum[k] for k in levels]
        if values != sorted(values):
            raise Problem("fifo_reply", f"unordered FIFO {phase}")
        distributions[phase] = dict(zip(levels, values))
    return {
        "geometry": counts,
        "adapter": row["adapter"], "adapter_reports_software": row["adapter_is_software"],
        "window_backend": row["window_backend"], "surface_format": row["surface_format"],
        "process_resident_snapshots_bytes": r,
        "logical_gpu_renderer_bytes_not_residency": logical,
        "queue_present_intervals": {
            "basis": FIFO_BASIS, "measured_presents": frames, "interval_count": frames - 1,
            "elapsed_seconds": stats["elapsed_seconds"],
            "queue_present_rate_per_second": stats["present_queue_fps"], **distributions,
        },
    }


def linux_memory(text):
    seen = {}
    for line in text.splitlines():
        bits = line.split()
        if bits and bits[0] in ("MemTotal:", "MemAvailable:"):
            k = bits[0]
            if k in seen or len(bits) != 3 or bits[2] != "kB" or not 0 < len(bits[1]) <= 15:
                return None
            if not bits[1].isascii() or not bits[1].isdigit():
                return None
            seen[k] = int(bits[1]) * 1024
    total, available = seen.get("MemTotal:", 0), seen.get("MemAvailable:", -1)
    if not 0 < total <= 1 << 60 or not 0 <= available <= total:
        return None
    return {"total_physical_bytes": total, "available_physical_bytes": available}


def system_reader(system):
    if system == "Linux":
        def read_linux():
            try:
                with open("/proc/meminfo", encoding="ascii") as f:
                    return linux_memory(f.read(16384))
            except (OSError, UnicodeError):
                return None
        return "Linux procfs MemTotal/MemAvailable view (may reflect VM/host; not a cgroup cap)", read_linux
    if system == "Windows":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                ("total_phys", ctypes.c_uint64), ("avail_phys", ctypes.c_uint64),
                ("other_windows_counters", ctypes.c_uint64 * 5),
            ]

        try:
            query = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
            query.argtypes = [ctypes.POINTER(Status)]
            query.restype = ctypes.c_int32
        except (AttributeError, OSError):
            return None, lambda: None

        def read_windows():
            status = Status()
            status.length = ctypes.sizeof(Status)
            try:
                if query(ctypes.byref(status)) and (
                    0 < status.total_phys <= 1 << 60 and 0 <= status.avail_phys <= status.total_phys
                ):
                    return {"total_physical_bytes": status.total_phys, "available_physical_bytes": status.avail_phys}
            except OSError:
                pass
            return None
        return "Windows GlobalMemoryStatusEx total/available physical view", read_windows
    return None, lambda: None


def observed_child(argv, *, cwd, timeout, reader=None):
    if reader is None:
        return capture_child(argv, cwd=cwd, timeout=timeout), None
    before = reader()
    during = []
    stop = threading.Event()
    started = time.perf_counter_ns()

    def sample():
        for _ in range(SYSTEM_POLL_LIMIT):
            if stop.wait(SYSTEM_POLL_SECONDS):
                return
            at = time.perf_counter_ns()
            item = reader()
            if item is not None:
                during.append({"since_capture_start_ns": at - started, **item})

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        child = capture_child(argv, cwd=cwd, timeout=timeout)
    finally:
        stop.set()
        worker.join(timeout=1)
    return child, {
        "before_spawn": before, "capture_interval_samples": list(during), "after_exit": reader(),
        "sampler_finished": not worker.is_alive(),
    }


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def pinned(path, expected, limit, label):
    try:
        ident = fingerprint(path, expected=expected, limit=limit)
        return ident, stamp(Path(ident["path"]))
    except (OSError, CaptureError) as e:
        raise Problem("input_pin", f"{label}: {e}") from e


def verify(inputs, *, full):
    for ident, old_stamp, limit in inputs:
        try:
            if stamp(Path(ident["path"])) != old_stamp:
                raise Problem("source_changed", "pinned input identity or metadata changed during capture")
            if full:
                require_unchanged(ident, limit=limit)
        except (OSError, CaptureError) as e:
            raise Problem("source_changed", str(e)) from e


def publish(dest, document, before_publish):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         prefix=".weak-pc-pair-", suffix=".tmp",
                                         dir=dest.parent, delete=False) as f:
            temp = Path(f.name)
            json.dump(document, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        before_publish()
        try:
            os.link(temp, dest)
        except FileExistsError as e:
            raise Problem("output_conflict", "report already exists; choose a new destination") from e
        except OSError as e:
            raise Problem("output_io", f"atomic new-file publication failed: {e}") from e
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def run(opt):
    out = opt.out.expanduser().absolute()
    if out.suffix.lower() != ".json" or not out.parent.is_dir():
        raise Problem("output_io", "report must be a new .json file in an existing directory")
    out = out.parent.resolve(strict=True) / out.name
    if os.path.lexists(out):
        raise Problem("output_conflict", "report already exists; choose a new destination")
    if not finite(opt.timeout, positive=True) or opt.timeout > 45:
        raise Problem("usage", "--timeout must be above zero and at most 45 seconds per child")
    smoke = opt.profile == "smoke"
    if smoke and opt.fifo:
        raise Problem("usage", "function-only smoke never opens a FIFO window")
    width, height, warmup, frames = PROFILES[opt.profile]
    if opt.pairs is None:
        opt.pairs = 3 if opt.profile == "observe" else 2
    exe, exe_stamp = pinned(opt.exe, opt.exe_sha256, EXE_LIMIT, "executable")
    if os.name == "nt" and Path(exe["path"]).suffix.lower() != ".exe":
        raise Problem("input_pin", "select the pinned Windows EXE directly, not a launcher")
    bindery, bindery_stamp = pinned(opt.bindery, BINDERY_DIGEST, SCENE_LIMIT, "Daylight Bindery")
    inputs = [(exe, exe_stamp, EXE_LIMIT), (bindery, bindery_stamp, SCENE_LIMIT)]
    system = platform.system()
    source, reader = system_reader(system) if not smoke else (None, None)
    if source is None:
        reader = None
    began = datetime.now(timezone.utc).isoformat()
    recent = {"requested": opt.fifo, "status": "not_requested", "pairs": []}
    cpu = []
    empty_pin = None
    with tempfile.TemporaryDirectory(prefix="RozzModeling weak PC pair ") as td:
        empty_name = Path(td)/"empty.scene.json"
        if opt.fifo:
            empty_name.write_bytes(EMPTY_NATIVE)
            empty, empty_stamp = pinned(empty_name, EMPTY_DIGEST, SCENE_LIMIT, "native empty scene")
            inputs.append((empty, empty_stamp, SCENE_LIMIT))
            empty_pin = {k: empty[k] for k in ("bytes", "sha256", "expected_sha256")}

        def invoke(argv):
            verify(inputs, full=False)
            try:
                child, system_observation = observed_child(argv, cwd=td, timeout=opt.timeout, reader=reader)
            except CaptureError as e:
                raise Problem("child_capture", str(e)) from e
            verify(inputs, full=False)
            return child, system_observation

        settings = ["--width", str(width), "--height", str(height),
                    "--warmup", str(warmup), "--frames", str(frames)]
        for index in range(1, opt.pairs + 1):
            order = pair_order(index)
            samples = {}
            for case in order:
                scene = ["--preset","empty"] if case == "empty" else ["--scene",bindery["path"]]
                argv = [exe["path"], "bench", "--backend", "cpu", "--phase-timings", *scene, *settings]
                child, mem = invoke(argv)
                if child.returncode or child.stderr:
                    raise Problem("cpu_child", f"{case}: CPU bench exit {child.returncode}; "
                                  + child.stderr.decode("utf-8", "replace").strip()[:256])
                observed = checked_cpu(child.stdout, cased=case, width=width, height=height,
                                       warmup=warmup, frames=frames, smoke=smoke, binary_size=exe["bytes"])
                if not smoke:
                    observed.update(external_capture_wall_ns=child.wall_ns, system_memory_observations=mem)
                samples[case] = observed
            cpu.append({"round":index, "order":order, "cases":samples})

        if opt.fifo:
            recent["status"] = "observed_queue_intervals"
            for index in range(1, opt.pairs + 1):
                order = pair_order(index)
                samples = {}
                for case in order:
                    path = str(empty_name) if case == "empty" else bindery["path"]
                    child, mem = invoke([exe["path"], "window-gpu", "--scene", path, *settings])
                    if child.returncode:
                        why = fifo_unavailable(child.returncode, child.stdout, child.stderr)
                        recent.update(status="unavailable", pairs=[], failed_case=case,
                                      failed_round=index, typed_refusal=why)
                        break
                    if child.stderr:
                        raise Problem("fifo_reply", "successful FIFO capture wrote unexpected diagnostics")
                    observed = checked_fifo(child.stdout, cased=case, width=width,height=height,
                                            warmup=warmup,frames=frames)
                    observed.update(external_capture_wall_ns=child.wall_ns, system_memory_observations=mem)
                    samples[case] = observed
                if recent["status"] == "unavailable":
                    break
                recent["pairs"].append({"round":index, "order":order, "cases":samples})

        profile_environment = {
            "system":system, "os_release":platform.release(), "architecture":platform.machine(),
            "python":platform.python_version(), "logical_cpu_count_visible":os.cpu_count(),
            "system_memory_counter_basis":source,
            "engine_process_resident_counter_basis":{
                "Linux":"VmRSS", "Windows":"WorkingSetSize", "Darwin":"mach_task_basic_info.resident_size",
            }.get(system) if not smoke else None,
        }
        try:
            affinity = sorted(os.sched_getaffinity(0))
            profile_environment["linux_first_64_affinity_cpus"] = affinity[:64]
            profile_environment["linux_affinity_count"] = len(affinity)
        except (AttributeError, OSError):
            pass
        report = {
            "schema":SCHEMA, "profile":opt.profile,
            "purpose":{"observe":"local_paired_observations","probe":"protocol_probe_not_performance",
                       "smoke":"function_only_no_timing_or_memory"}[opt.profile],
            "physical_weak_pc_verified":False, "measured_monitor_fps":None,
            "measured_dedicated_vram_bytes":None, "measured_shared_gpu_residency_bytes":None,
            "captured_utc_start":began, "captured_utc_end":datetime.now(timezone.utc).isoformat(),
            "provenance":{"executable":exe, "bindery":bindery, "cpu_empty":"issued engine --preset empty",
                          "native_empty_fixture":empty_pin, "basis":"caller_pinned_files_not_machine_attestation"},
            "host":profile_environment,
            "protocol":{"pairs_requested":opt.pairs, "width":width, "height":height,
                        "warmup":warmup, "measured_frames":frames, "per_child_timeout_seconds":opt.timeout,
                        "system_sample_period_seconds":SYSTEM_POLL_SECONDS if reader else None,
                        "max_system_samples_per_child":SYSTEM_POLL_LIMIT if reader else 0,
                        "system_scope":"pre/post and approximate capture interval; not a peak, phase-aligned or additive with RSS",
                        "order":"empty,bindery then bindery,empty"},
            "cpu_offscreen":{"status":"captured", "pairs":cpu}, "fifo_native_queue":recent,
        }
        publish(out,report,lambda:verify(inputs,full=True))
    return {"ok":True,"schema":SCHEMA,"report":str(out),"fifo_status":recent["status"]}


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--exe-sha256", required=True)
    parser.add_argument("--bindery", type=Path,
                        default=Path(__file__).resolve().parents[1] / "examples/daylight-bindery.scene.json",
                        help="copy of the exact issued Daylight Bindery fixture")
    parser.add_argument("--out",required=True,type=Path,help="new local report JSON; cannot overwrite")
    parser.add_argument("--profile",choices=PROFILES,default="observe")
    parser.add_argument("--pairs",type=int,choices=range(2,6),metavar="2..5")
    parser.add_argument("--fifo",action="store_true",help="also try a separate actual window-gpu cohort")
    parser.add_argument("--timeout",type=float,default=30.)
    try:
        print(json.dumps(run(parser.parse_args()),allow_nan=False))
    except (OSError, Problem) as e:
        print(json.dumps({"ok":False,"error":{"code":getattr(e,"code","io"),"message":str(e)}}),file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
