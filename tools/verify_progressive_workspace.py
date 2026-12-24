#!/usr/bin/env python3
"""Actual Linux CLI workspace RED, exact stage/ordinary replay and paired timing."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "examples/studio.scene.json"
PAINTED = ROOT / "tests/fixtures/progressive-opaque-studio.scene.json"
FROZEN_ELF = "da4da466c7376f8712e191d0f90796e67c62ec14514ac6c02a0039936f9e8f60"
SOURCES = {
    STUDIO: "8eb213c9d9c0503fd6b926c598d43480e6eb294c35d22e34c2747c07a18d4cd8",
    PAINTED: "a4d7080016153fbb542ad427345e5794a13c8a6571922bcb148ae25e233cdf56",
}
# Independent prior pressure witness, on exactly this public seed/scene.
PRIOR_CAP = (
    "3bfc53741cabd54d17488eefaf89e9c19100269d1785c9a79d59f0085a2aaadd",
    "cb5e9f1882f021d5a647b436e5130583d5bd94a1659313e85ae017c73e021b08",
    "f6f448d35579ee77204c6a9dd80becf8e2365e7f28323b2ef99b3513f500381a",
    "e07bd06e1ff1769b035a2bbc3e91e2b9cb01928bf615ec1de7bcfd0df1edbe25",
)
STAGES = (4, 8, 16, 32)
HIGH = (1 << 64) - 1
CASES = (
    ("cap-43", STUDIO, 512, 512, 43),
    ("cap-max-u64", STUDIO, 512, 512, HIGH),
    ("plain-641", STUDIO, 137, 83, 641),
    ("plain-max-u64", STUDIO, 137, 83, HIGH),
    ("painted-641", PAINTED, 137, 83, 641),
    ("painted-max-u64", PAINTED, 137, 83, HIGH),
    ("painted-tail-one", PAINTED, 53, 29, 641),
)
SENTINEL = b"existing complete output (not a partial preview)\n"
THRESHOLD = 1.05
CANONICAL = {"painted-no-opt-in", "MASK", "LINEAR"}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def digits(path):
    return sha(path.read_bytes())


def emit(report):
    print(json.dumps(report, indent=2, sort_keys=True))


def expected_workspace(w, h, stride):
    return dict(state_bytes=w * h * stride, packed_frame_bytes=w * h * 4,
                total_bytes=w * h * (stride + 4))


def call(cpu, exe, *args, good=True):
    cmd = ["taskset", "-c", str(cpu), str(exe), *map(str, args)]
    p = subprocess.run(cmd, capture_output=True, timeout=180, check=False)
    assert (p.returncode == 0) == good, (cmd, p.stdout, p.stderr)
    return json.loads(p.stdout if good else p.stderr)


def decode(ffmpeg, path, w, h):
    p = subprocess.run(
        [ffmpeg, "-v", "error", "-threads", "1", "-i", str(path),
         "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads:v", "1", "pipe:1"],
        check=True, stdout=subprocess.PIPE, timeout=30,
    )
    assert len(p.stdout) == w * h * 3, path
    return p.stdout


def shot(case):
    _, scene, w, h, seed = case
    return ["--scene", scene, "--width", w, "--height", h, "--seed", seed]


def commands(case, work):
    out, preview = work / "final.png", work / "previews"
    _, scene, _, _, _ = case
    args = ["trace-progressive", *shot(case), "--out", out, "--preview-dir", preview]
    if scene == PAINTED:
        args.append("--opaque-base-color")
    return args, out, preview


def assert_receipt(case, result, stride):
    _, scene, w, h, seed = case
    profile = ("fixed32_opaque_base_color_pinhole" if scene == PAINTED else
               "fixed32_untextured_pinhole")
    assert result["ok"] and result["backend"] == "path_trace_cpu", result
    assert (result["profile"], result["width"], result["height"], result["seed"],
            result["samples"], result["traced_samples"]) == (
                profile, w, h, seed, 32, w * h * 32), result
    assert result["stages"] == [
        dict(samples=n, traced_samples=w * h * n) for n in STAGES
    ], result
    expected = expected_workspace(w, h, stride)
    if result["workspace"] != expected:
        raise WorkspaceMismatch(result["workspace"], expected)


class WorkspaceMismatch(Exception):
    pass


def stages(out, preview):
    assert sorted(p.name for p in preview.iterdir()) == [
        "0004.png", "0008.png", "0016.png",
    ], preview
    return [(n, out if n == 32 else preview / f"{n:04}.png") for n in STAGES]


def trace_case(cpu, exe, ffmpeg, case, work, stride):
    tag, scene, w, h, seed = case
    cmd, out, preview = commands(case, work)
    out.write_bytes(SENTINEL)
    result = call(cpu, exe, *cmd)
    assert_receipt(case, result, stride)
    rows = []
    for n, progressive in stages(out, preview):
        ordinary = work / f"ordinary-{n:04}.png"
        control = call(cpu, exe, "trace", *shot(case), "--samples", n, "--out", ordinary)
        assert control["ok"] and control["backend"] == "path_trace_cpu", control
        assert (control["format"], control["seed"], control["samples"],
                control["traced_samples"]) == ("png", seed, n, w * h * n), control
        rgb = decode(ffmpeg, progressive, w, h)
        observed = progressive.read_bytes()
        assert observed == ordinary.read_bytes(), (tag, n, "ordinary PNG")
        assert rgb == decode(ffmpeg, ordinary, w, h), (tag, n, "ordinary RGB")
        rows.append(dict(samples=n, paths=w*h*n, png_sha256=sha(observed), rgb_sha256=sha(rgb)))
        ordinary.unlink()
    assert len({r["rgb_sha256"] for r in rows}) == len(STAGES), tag
    assert not list(work.rglob(".rozz-*.tmp"))
    return dict(case=tag, source_sha256=digits(scene), size=[w, h], seed=seed,
                profile=result["profile"], band_tail_rows=h % 4, stages=rows,
                workspace=result["workspace"], tracer_bytes=result.get("tracer_bytes"))


def guards(cpu, exe, work, canonical):
    base = json.loads(PAINTED.read_bytes())
    variants = {}
    for prop, val in [("filter", "linear"), ("alpha_cutoff", .5)]:
        scene = json.loads(PAINTED.read_bytes())
        scene["objects"][-1]["base_color_texture"][prop] = val
        variants[prop] = work / f"{prop}.json"
        variants[prop].write_text(json.dumps(scene, separators=(",", ":")))
    assert base["objects"][-1]["base_color_texture"] == {"image": 0, "alpha_factor": 1.0}
    out, prev = work / "untouched.png", work / "must-not-exist"
    out.write_bytes(SENTINEL)
    reports = {}
    for label, src, flags, dims, code in [
        ("width-cap", STUDIO, [], [1025, 1], "progressive_budget"),
        ("area-cap", STUDIO, [], [1024, 257], "progressive_budget"),
        ("zero-height", STUDIO, [], [1, 0], "progressive_budget"),
        ("sample-override", STUDIO, ["--samples", 4], [137, 83], "unsupported_progressive"),
        ("adaptive", STUDIO, ["--adaptive-error", .01], [137, 83], "unsupported_progressive"),
        ("painted-no-opt-in", PAINTED, [], [137, 83], "unsupported_progressive"),
        ("unpainted-with-opt-in", STUDIO, ["--opaque-base-color"], [137, 83], "unsupported_progressive"),
        ("MASK", variants["alpha_cutoff"], ["--opaque-base-color"], [137, 83], "unsupported_progressive"),
        ("LINEAR", variants["filter"], ["--opaque-base-color"], [137, 83], "unsupported_progressive"),
    ]:
        if canonical and label in CANONICAL:
            target, against = work / f"{label}-allowed.png", work / f"{label}-ordinary.png"
            args = ["--scene", src, "--width", dims[0], "--height", dims[1]]
            actual = call(cpu, exe, "trace-progressive", *args, "--out", target, *flags)
            assert actual["profile"] == "fixed32_system_pinhole"
            assert actual["traced_samples"] == dims[0] * dims[1] * 32
            call(cpu, exe, "trace", *args, "--samples", 32, "--out", against)
            assert target.read_bytes() == against.read_bytes(), label
            continue
        ans = call(cpu, exe, "trace-progressive", "--scene", src, "--width", dims[0],
                   "--height", dims[1], "--out", out, "--preview-dir", prev, *flags, good=False)
        assert not ans["ok"] and ans["error"]["code"] == code, (label, ans)
        assert not prev.exists() and out.read_bytes() == SENTINEL
        reports[label] = ans["error"]["code"]
    return reports


def budget_red(cpu, exe, ffmpeg, work):
    case = CASES[0]
    cmd, out, preview = commands(case, work)
    result = call(cpu, exe, *cmd)
    try:
        assert_receipt(case, result, 24)
    except WorkspaceMismatch as error:
        assert error.args == (expected_workspace(512, 512, 32), expected_workspace(512, 512, 24))
    else:
        raise AssertionError("Expected the frozen R132 ELF to fail the packed budget")
    assert_receipt(case, result, 32)
    rows = stages(out, preview)
    assert tuple(digits(p) for _, p in rows) == PRIOR_CAP
    return {"gate": "RED: old real workspace exceeds packed 6-MiB state budget",
            "baseline_elf_sha256": digits(exe), "affinity_cpu": cpu,
            "actual_workspace": result["workspace"], "required_workspace": expected_workspace(512, 512, 24),
            "unchanged_frames": [{"samples": n, "png_sha256": digits(p),
                                  "rgb_sha256": sha(decode(ffmpeg, p, 512, 512))} for n,p in rows]}


def matrix(cpu, exe, ffmpeg, work, stride, *, canonical=False):
    rows = []
    for case in CASES:
        case_path = work / case[0]
        case_path.mkdir()
        rows.append(trace_case(cpu, exe, ffmpeg, case, case_path, stride))
    assert tuple(row["png_sha256"] for row in rows[0]["stages"]) == PRIOR_CAP
    refusal_path = work / "guards"
    refusal_path.mkdir()
    return dict(format="rozz-progressive-workspace-v1", elf_sha256=digits(exe),
                affinity_cpu=cpu, cases=rows, guard_codes=guards(cpu, exe, refusal_path, canonical))


def candidate_matrix(cpu, exe, ffmpeg, work, frozen):
    assert frozen["format"] == "rozz-progressive-workspace-v1"
    assert frozen["elf_sha256"] == FROZEN_ELF
    result = matrix(cpu, exe, ffmpeg, work, 24, canonical=True)
    assert result["guard_codes"] == {k: v for k, v in frozen["guard_codes"].items() if k not in CANONICAL}
    assert len(result["cases"]) == len(frozen["cases"]) == len(CASES)
    for result_row, old_row in zip(result["cases"], frozen["cases"], strict=True):
        a, b = result_row.copy(), old_row.copy()
        a_work, b_work = a.pop("workspace"), b.pop("workspace")
        w, h = a["size"]
        assert b_work == expected_workspace(w, h, 32), b_work
        assert a_work == expected_workspace(w, h, 24), a_work
        assert a_work["packed_frame_bytes"] == b_work["packed_frame_bytes"]
        assert b_work["state_bytes"] - a_work["state_bytes"] == w * h * 8
        assert a == b, (a, b)
    return result


def timed_shot(cpu, exe, work, stride):
    # taskset execs the engine in this exact child; wait4 harvests that
    # process's peak RSS and CPU rather than the parent Python high water.
    args, out, preview = commands(CASES[0], work)
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        started = time.monotonic_ns()
        process = subprocess.Popen(["taskset", "-c", str(cpu), str(exe), *map(str, args)],
                                   stdout=stdout, stderr=stderr)
        _, code, usage = os.wait4(process.pid, 0)
        elapsed = (time.monotonic_ns() - started) / 1e9
        process.returncode = os.waitstatus_to_exitcode(code)
        stdout.seek(0)
        stderr.seek(0)
        assert process.returncode == 0, stderr.read()
        result = json.load(stdout)
    assert_receipt(CASES[0], result, stride)
    assert tuple(digits(p) for _, p in stages(out, preview)) == PRIOR_CAP
    return dict(cpu_seconds=usage.ru_utime + usage.ru_stime, elapsed_seconds=elapsed,
                peak_process_rss_kib=usage.ru_maxrss, workspace=result["workspace"])


def benchmark(cpu, baseline, exe, work, pairs):
    assert pairs >= 6 and pairs % 2 == 0, "at least 6 balanced A/B pairs"
    sequence = [("warm-A", "A"), ("warm-B", "B")]
    sequence += [(f"control-{i}-{slot}", "A") for i in range(2) for slot in ("left", "right")]
    for i in range(pairs):
        sequence.extend((f"pair-{i}-{role}", role) for role in ("AB" if i % 2 == 0 else "BA"))
    observed = {}
    for name, role in sequence:
        with tempfile.TemporaryDirectory(prefix=name + "-", dir=work) as trial:
            observed[name] = timed_shot(cpu, baseline if role == "A" else exe, Path(trial),
                                        32 if role == "A" else 24)
    keys = ("cpu_seconds", "elapsed_seconds", "peak_process_rss_kib")
    stats = {}
    for key in keys:
        controls = [observed[f"control-{i}-right"][key] / observed[f"control-{i}-left"][key]
                    for i in range(2)]
        ratios = [observed[f"pair-{i}-B"][key] / observed[f"pair-{i}-A"][key] for i in range(pairs)]
        stats[key] = dict(A_median=statistics.median(observed[f"pair-{i}-A"][key] for i in range(pairs)),
                          B_median=statistics.median(observed[f"pair-{i}-B"][key] for i in range(pairs)),
                          AA_right_over_left=controls, BA_ratios=ratios,
                          median_B_over_A=statistics.median(ratios))
    passing = all(stats[key]["median_B_over_A"] <= THRESHOLD for key in keys[:2])
    return dict(affinity_cpu=cpu, baseline_elf_sha256=digits(baseline), candidate_elf_sha256=digits(exe),
                threshold_B_over_A=THRESHOLD, sequence=sequence, observed=observed, stats=stats,
                passes_total_cpu_and_elapsed_median_gate=passing,
                scope="single-core actual CLI including setup and all PNG publication; RSS is process high water")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["red", "freeze", "check", "benchmark"])
    parser.add_argument("engine", type=lambda p: Path(p).resolve())
    parser.add_argument("--baseline", type=lambda p: Path(p).resolve())
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    p = parser.parse_args()
    assert p.cpu in os.sched_getaffinity(0)
    for path, digest in SOURCES.items():
        assert digits(path) == digest, path
    with tempfile.TemporaryDirectory(prefix="rozz-progressive-workspace-") as tmp:
        work = Path(tmp)
        if p.mode in ("red", "freeze"):
            assert digits(p.engine) == FROZEN_ELF
            if p.mode == "red":
                emit(budget_red(p.cpu, p.engine, p.ffmpeg, work))
                return
            emit(matrix(p.cpu, p.engine, p.ffmpeg, work, 32))
        elif p.mode == "check":
            emit(candidate_matrix(p.cpu, p.engine, p.ffmpeg, work, json.loads(p.frozen.read_bytes())))
        else:
            assert digits(p.baseline) == FROZEN_ELF and digits(p.engine) != FROZEN_ELF
            report = benchmark(p.cpu, p.baseline, p.engine, work, p.pairs)
            emit(report)
            if not report["passes_total_cpu_and_elapsed_median_gate"]:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
