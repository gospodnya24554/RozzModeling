#!/usr/bin/env python3
"""Verify native painted CPU progressive checkpoints against actual ordinary Release trace."""

import argparse
import base64
import copy
import json
from pathlib import Path
import struct
import tempfile
import zlib

from verify_progressive_trace import H, SEED, SENTINEL, SOURCE, STAGES, W, cli, passed, rgb, sha

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/progressive-opaque-studio.scene.json"
PROFILE = "fixed32_opaque_base_color_pinhole"
OPT_IN = "--opaque-base-color"
FROZEN = "e7a7094b4c3d34d2d7487acec71da962d2764e71964080fcc0bd7bbea3f67535"


def frame(scene, dims=(W, H)):
    return ["--scene", scene, "--width", dims[0], "--height", dims[1], "--seed", SEED]


def count_rgb(first, second):
    return sum(first[i:i + 3] != second[i:i + 3] for i in range(0, len(first), 3))


def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def png(width, height, rows, rgba):
    header = struct.pack(">IIBBBBB", width, height, 8, 6 if rgba else 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"sRGB", b"\0")
            + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + row for row in rows)))
            + chunk(b"IEND", b""))


def source_channels(raw):
    # The committed *test fixture*, unlike arbitrary user PNG, is known RGBA
    # with a single IDAT and no row filtering. Do not silently normalize it.
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    cells = []
    for tag in [b"IHDR", b"sRGB", b"IDAT", b"IEND"]:
        length, got = struct.unpack_from(">I4s", raw, 8)
        assert got == tag
        data = raw[16:16 + length]
        if tag == b"IHDR":
            assert data == struct.pack(">IIBBBBB", 7, 4, 8, 6, 0, 0, 0)
        if tag == b"IDAT":
            scan = zlib.decompress(data)
            assert len(scan) == 29 * 4 and scan[::29] == b"\0" * 4
            cells = [[scan[y * 29 + x * 4 + 1:y * 29 + x * 4 + 5] for x in range(7)] for y in range(4)]
        raw = raw[:8] + raw[20 + length:]
    assert len(raw) == 8 and len(cells) == 4
    return cells


def one_trace(exe, scene, spp, out):
    result = passed(cli(exe, "trace", *frame(scene), "--samples", spp, "--out", out))
    assert result["backend"] == "path_trace_cpu" and result["format"] == "png", result
    assert result["seed"] == SEED and result["samples"] == spp and not result["denoise"], result
    assert result["traced_samples"] == W * H * spp and "mask_bvh_visits" not in result, result
    return result


def verify(engine, baseline, ffmpeg, work):
    frozen_digest = sha(baseline.read_bytes())
    assert frozen_digest == FROZEN, ("not the pinned R126 Linux Release", frozen_digest)
    origin = FIXTURE.read_bytes()
    native = json.loads(origin)
    source = work / "painted Studio.scene.json"
    source.write_bytes(origin)
    original_png = base64.b64decode(native["images"][0], validate=True)
    assert len(native["images"]) == 1
    assert [o["base_color_texture"] for o in native["objects"][-2:]] == [{"image": 0, "alpha_factor": 1.0}] * 2
    assert native["objects"][-2]["geometry"]["uv"] != native["objects"][-1]["geometry"]["uv"]
    geometry = passed(cli(engine, "inspect", "--scene", source))["geometry"]
    assert (geometry["meshes"], geometry["triangles"]) == (18, 23760), geometry
    prior, preview = work / "final.png", work / "preview"
    prior.write_bytes(SENTINEL)
    p = cli(engine, "trace-progressive", *frame(source), OPT_IN, "--out", prior, "--preview-dir", preview)
    if p.returncode:
        assert prior.read_bytes() == SENTINEL and not preview.exists()
    result = passed(p)
    assert (result["backend"], result["profile"], result["seed"], result["samples"]) == (
        "path_trace_cpu", PROFILE, SEED, 32), result
    expected_stages = [{"samples": n, "traced_samples": W * H * n} for n in STAGES]
    assert result["traced_samples"] == W * H * 32 and result["stages"] == expected_stages, result
    assert result["workspace"] == {"state_bytes": W * H * 24, "packed_frame_bytes": W * H * 4,
                                   "total_bytes": W * H * 28}, result
    assert sorted(x.name for x in preview.iterdir()) == ["0004.png", "0008.png", "0016.png"]
    stage_values = []
    for n in STAGES:
        actual = prior if n == 32 else preview / f"{n:04}.png"
        old, ordinary = work / f"frozen-{n:02}.png", work / f"ordinary-{n:02}.png"
        for exe, out in [(baseline, old), (engine, ordinary)]:
            receipt = one_trace(exe, source, n, out)
            assert receipt["tracer_bytes"] == result["tracer_bytes"], (n, receipt, result)
        output = actual.read_bytes()
        pixels = rgb(ffmpeg, actual)
        assert output == old.read_bytes() == ordinary.read_bytes(), ("PNG mismatch", n)
        assert pixels == rgb(ffmpeg, old) == rgb(ffmpeg, ordinary), ("decoded RGB mismatch", n)
        stage_values.append({**expected_stages[STAGES.index(n)], "png_sha256": sha(output), "rgb_sha256": sha(pixels)})
    assert len({x["rgb_sha256"] for x in stage_values}) == 4
    no_preview = work / "final-only.png"
    result2 = passed(cli(engine, "trace-progressive", *frame(source), "--out", no_preview, OPT_IN))
    assert result2["stages"] == result["stages"] and result2["preview_dir"] is None
    assert no_preview.read_bytes() == prior.read_bytes()

    def write(name, doc):
        path = work / (name + ".scene.json")
        path.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        return path

    def repl_image(doc, data):
        doc["images"][0] = base64.b64encode(data).decode()

    cells = source_channels(original_png)
    variants = {
        "perturbed": png(7, 4, [b"".join(bytes([b, r, g, a]) for r, g, b, a in row) for row in cells], True),
        "alpha_only": png(7, 4, [b"".join(bytes([r, g, b, 255]) for r, g, b, _ in row) for row in cells], True),
        "no_alpha": png(7, 4, [b"".join(cell[:3] for cell in row) for row in cells], False),
        "unbound_valid_png": original_png,
    }
    controls = {}
    original16 = rgb(ffmpeg, preview / "0016.png")
    for variant, image in variants.items():
        edit = copy.deepcopy(native)
        if variant == "unbound_valid_png":
            edit["images"].append(base64.b64encode(variants["perturbed"]).decode())
        else:
            assert image != original_png
            repl_image(edit, image)
        path = write(variant, edit)
        out, prev = work / f"{variant}.png", work / f"{variant}-preview"
        check = passed(cli(engine, "trace-progressive", *frame(path), OPT_IN, "--out", out, "--preview-dir", prev))
        assert check["stages"] == expected_stages and check["tracer_bytes"] == result["tracer_bytes"], check
        independent = work / f"frozen-{variant}-16.png"
        frozen = one_trace(baseline, path, 16, independent)
        assert frozen["tracer_bytes"] == check["tracer_bytes"]
        changed16 = prev / "0016.png"
        assert changed16.read_bytes() == independent.read_bytes()
        pixels = rgb(ffmpeg, changed16)
        diff = count_rgb(pixels, original16)
        assert (diff >= 300 if variant == "perturbed" else diff == 0), (variant, diff)
        controls[variant] = {"changed_rgb_pixels_at_16": diff, "rgb_sha256": sha(pixels)}

    failures = {}

    def refuse(label, path, code, flags=(OPT_IN,), dims=(W, H), *, present=True, occupied=False):
        out, prev = work / f"refusal-{label}.png", work / f"refusal-{label}-preview"
        if present:
            out.write_bytes(SENTINEL)
        if occupied:
            prev.mkdir()
            (prev / "retained").write_bytes(SENTINEL)
        p = cli(engine, "trace-progressive", *frame(path, dims), "--out", out, "--preview-dir", prev, *flags)
        assert p.returncode and not p.stdout, (label, p.returncode, p.stdout, p.stderr)
        q = json.loads(p.stderr)
        assert not q["ok"] and q["error"]["code"] == code, (label, q, code)
        assert (out.read_bytes() == SENTINEL if present else not out.exists()), label
        if occupied:
            assert list(prev.iterdir()) == [prev / "retained"] and (prev / "retained").read_bytes() == SENTINEL
        else:
            assert not prev.exists(), label
        failures[label] = q["error"]["code"]
        return q

    def admitted(label, path, flags=()):
        out = work / f"admitted-{label}.png"
        merged = passed(cli(engine, "trace-progressive", *frame(path), "--out", out, *flags))
        assert merged["profile"] == "fixed32_system_pinhole" and merged["stages"] == expected_stages
        ordinary = work / f"admitted-{label}-ordinary.png"
        denoise = ("--denoise",) if "--denoise" in flags else ()
        ordinary_result = passed(cli(engine, "trace", *frame(path), "--samples", "32", "--out", ordinary, *denoise))
        assert ordinary_result["traced_samples"] == W * H * 32
        assert out.read_bytes() == ordinary.read_bytes(), label
        return out

    plain_png = admitted("color-without-legacy-flag", source)
    assert plain_png.read_bytes() == prior.read_bytes()
    admitted("denoise", source, (OPT_IN, "--denoise"))
    refuse("no-base-map", SOURCE, "unsupported_progressive", present=False)
    refuse("already-existing-preview", source, "output_conflict", occupied=True)
    refuse("duplicate-opt-in", source, "usage", flags=(OPT_IN, OPT_IN))
    for flag in ("--hdr", "--exr", "--lens-radius", "--samples", "--adaptive-error", "--water-optics"):
        refuse("flag-" + flag[2:], source, "unsupported_progressive", (OPT_IN, flag))
    for label, dims in [("axis-size", (1025, 1)), ("frame-area", (1024, 257)), ("zero-dimension", (0, 23))]:
        refuse(label, source, "progressive_budget", dims=dims)

    changes = {
        "double-sided": (lambda d: d["objects"][-1].update(double_sided=True), "unsupported_double_sided_backend"),
        "water": (lambda d: d["objects"][0].update(geometry={"kind": "water", "size": 4., "resolution": 4, "amplitude": .02}), "unsupported_progressive"),
        "no-uv0": (lambda d: d["objects"][-1]["geometry"].pop("uv"), "unsupported_texture"),
        "bad-binding": (lambda d: d["objects"][-1]["base_color_texture"].update(image=4), "invalid_texture"),
        "invalid-png": (lambda d: repl_image(d, original_png[:-1] + bytes([original_png[-1] ^ 128])), "invalid_texture"),
        "too-many-images": (lambda d: d.update(images=d["images"] * 17), "invalid_json"),
    }
    for label, (change, code) in changes.items():
        edit = copy.deepcopy(native)
        change(edit)
        fault = write(label, edit)
        if label in {"double-sided", "water"}:
            passed(cli(baseline, "inspect", "--scene", fault))
        refuse(label, fault, code)
    edit = copy.deepcopy(native)
    edit["objects"][-1]["metallic_roughness_texture"] = {"image": 0}
    admitted("mr", write("mr", edit), (OPT_IN,))
    edit = copy.deepcopy(native)
    edit["objects"][-1]["base_color_texture"]["alpha_cutoff"] = .5
    admitted("mask", write("mask", edit), (OPT_IN,))
    edit = copy.deepcopy(native)
    repl_image(edit, png(512, 512, [bytes([3, 73, 125]) * 512] * 512, False))
    edit["images"] *= 5
    refuse("aggregate-texels", write("aggregate", edit), "texture_budget")
    edit = copy.deepcopy(native)
    normal_image = png(1, 1, [bytes([128, 128, 255])], False)
    edit["images"].append(base64.b64encode(normal_image).decode())
    edit["objects"][-1]["normal_texture"] = {"image": 1, "scale": 1.,
        "tangents_f32le": base64.b64encode(struct.pack("<16f", *([1., 0., 0., 1.] * 4))).decode()}
    fault = write("normal", edit)
    passed(cli(baseline, "inspect", "--scene", fault))
    admitted("normal", fault, (OPT_IN,))

    # Same literal output path and no previews: default receipt itself and PNG
    # must still match bytes from the frozen unpainted profile.
    legacy = work / "legacy.png"
    a = cli(baseline, "trace-progressive", *frame(SOURCE), "--out", legacy)
    assert passed(a)["profile"] == "fixed32_untextured_pinhole"
    legacy_png = legacy.read_bytes()
    b = cli(engine, "trace-progressive", *frame(SOURCE), "--out", legacy)
    passed(b)
    assert a.stdout == b.stdout and legacy_png == legacy.read_bytes()
    assert source.read_bytes() == origin == FIXTURE.read_bytes()
    assert not list(work.rglob(".rozz-*.tmp"))
    return {"engine_sha256": sha(engine.read_bytes()), "frozen_engine_sha256": frozen_digest,
            "fixture_sha256": sha(origin), "original_map_sha256": sha(original_png), "geometry": geometry,
            "size": [W, H], "seed": SEED, "stages": stage_values, "workspace": result["workspace"],
            "tracer_bytes": result["tracer_bytes"], "primary_paths": result["traced_samples"],
            "ordinary_restarts_primary_paths": W * H * sum(STAGES), "pixel_controls": controls,
            "refusals_leave_outputs_untouched": failures, "legacy_default_receipt_and_png_exact": True,
            "no_preview_final_exact": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", type=lambda p: Path(p).resolve())
    p.add_argument("--baseline", required=True, type=lambda p: Path(p).resolve())
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--proof-dir", type=lambda p: Path(p).resolve())
    args = p.parse_args()
    if args.proof_dir:
        args.proof_dir.mkdir(parents=True, exist_ok=False)
        result = verify(args.engine, args.baseline, args.ffmpeg, args.proof_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-painted-progressive-") as temp:
            result = verify(args.engine, args.baseline, args.ffmpeg, Path(temp))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
