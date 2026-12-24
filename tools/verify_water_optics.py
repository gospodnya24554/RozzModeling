#!/usr/bin/env python3
"""Separate Snell/reflection geometry oracle and FFmpeg linear-RGB witness."""
import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import tempfile
import struct

N = 1.333
W = 41
SPP = 96
SEED = 641


def material(rgb):
    return dict(base_color=rgb, roughness=0.82, metallic=0)


def box(name, x, y, z, size, rgb):
    return dict(id=name, position=[x, y, z], geometry=dict(kind="box", size=size), material=material(rgb))


def sheet():
    return dict(id="sheet", position=[0, 0, 0],
                geometry=dict(kind="water", size=12.0, resolution=16, amplitude=0.0),
                material=material([0.03, 0.06, 0.075]))


def scene(eye, objects):
    return dict(version=1, camera=dict(eye=eye, target=[0, 0, 0], fov_y_deg=7),
                light=dict(direction=[1, 1, 0], color=[1, 1, 1], intensity=0),
                objects=objects)


def cli(binary, folder, *argv):
    p = subprocess.run([str(binary), *argv], cwd=folder, text=True, capture_output=True)
    if not p.returncode:
        return json.loads(p.stdout)
    raise RuntimeError(f"{' '.join(argv)}: {p.stderr.strip()}")


def linear_rgb(exr):
    d = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(exr),
                        "-pix_fmt", "gbrpf32le", "-f", "rawvideo", "-threads:v", "1", "pipe:1"],
                       check=True, capture_output=True).stdout
    assert len(d) == W * W * 12
    floats = struct.unpack(f"<{W * W * 3}f", d)
    center = [i * W + j for i in range(W // 2 - 2, W // 2 + 3)
              for j in range(W // 2 - 2, W // 2 + 3)]
    means = [sum(floats[k * W * W + i] for i in center) / len(center) for k in (2, 0, 1)]
    assert all(math.isfinite(x) and x >= 0 for x in floats)
    return means


def trace(binary, folder, name, description, optical):
    (folder / f"{name}.json").write_text(json.dumps(description), encoding="utf-8")
    opt = ["--water-optics", "sheet"] if optical else []
    result = cli(binary, folder, "trace", "--scene", f"{name}.json", "--width", str(W),
                 "--height", str(W), "--samples", str(SPP), "--seed", str(SEED),
                 "--exr", "--out", f"{name}.exr", *opt)
    assert result["backend"] == "path_trace_cpu"
    assert result["traced_samples"] == W * W * SPP
    return linear_rgb(folder / f"{name}.exr")


def main(binary, baseline, folder):
    # x is measured from the hit at the origin, not from the eye.
    alpha = math.radians(45)
    depth = 0.8
    snell = math.asin(math.sin(alpha) / N)
    refracted_x = depth * math.tan(snell)
    straight_x = depth * math.tan(alpha)
    far = dict(id="distant-island", position=[50, 0, 80],
               geometry=dict(kind="island", seed=47, size=2, height=0.7, resolution=8, palms=0),
               material=material([0.27, 0.27, 0.27]))
    red = box("red-snell", refracted_x, -0.82, 0, [0.165, 0.04, 1.0], [0.9, 0.025, 0.025])
    blue = box("blue-straight", straight_x, -0.82, 0, [0.18, 0.04, 1.0], [0.025, 0.025, 0.9])
    eye = [-2, 2, 0]
    wet = scene(eye, [far, red, sheet(), blue])  # object index is not its generated mesh index.
    no_sheet = scene(eye, [far, red, blue])
    red_rgb = trace(binary, folder, "refracted", wet, True)
    dry_rgb = trace(binary, folder, "straight", no_sheet, False)
    opaque_rgb = trace(binary, folder, "legacy", wet, False)
    reordered = trace(binary, folder, "reordered", scene(eye, [sheet(), blue, red, far]), True)
    def red_dominance(rgb):
        return rgb[0] - max(rgb[1:])
    assert red_dominance(red_rgb) > 0.04, red_rgb
    assert dry_rgb[2] - max(dry_rgb[:2]) > 0.08, dry_rgb
    assert red_dominance(red_rgb) - red_dominance(opaque_rgb) > 0.045, (red_rgb, opaque_rgb)
    assert red_dominance(reordered) > 0.04, reordered

    grazing = math.radians(75)
    reflected_x = 0.8 * math.tan(grazing)
    mirror_eye = [-math.tan(grazing), 1, 0]
    mark = box("above-water-green", reflected_x, 0.8, 0, [0.8, 0.9, 0.8], [0.015, 0.9, 0.015])
    moved = dict(mark, position=[reflected_x, 0.8, 2.5])
    reflection_hit = trace(binary, folder, "reflection-hit", scene(mirror_eye, [sheet(), mark]), True)
    reflection_miss = trace(binary, folder, "reflection-miss", scene(mirror_eye, [sheet(), moved]), True)
    def green_excess(rgb):
        return rgb[1] - 0.5 * (rgb[0] + rgb[2])
    assert green_excess(reflection_hit) - green_excess(reflection_miss) > 0.025, (
        reflection_hit, reflection_miss)
    results = dict(angle_degrees=math.degrees(snell), refracted_x=refracted_x,
                   straight_x=straight_x, mirror_target_x=reflected_x, red_rgb=red_rgb, dry_rgb=dry_rgb,
                   opaque_rgb=opaque_rgb, reordered_rgb=reordered, reflection_hit=reflection_hit,
                   reflection_miss=reflection_miss, primary_paths_each=W*W*SPP)
    if baseline:
        fixed = ["--width", "48", "--height", "30"]
        for preset in ("island", "studio"):
            for op, fmt, extra in [("render", "png", fixed), ("trace", "png", fixed),
                                   ("trace", "exr", fixed+["--exr"]),
                                   ("trace", "hdr", fixed+["--hdr"]),
                                   ("export", "obj", []), ("export", "glb", [])]:
                if op == "trace":
                    extra = extra + ["--samples", "4", "--seed", "193"]
                a = f"new-{preset}-{op}.{fmt}"
                b = f"old-{preset}-{op}.{fmt}"
                cli(binary, folder, op, "--preset", preset, *extra, "--out", a)
                cli(baseline, folder, op, "--preset", preset, *extra, "--out", b)
                first = (folder / a).read_bytes()
                assert first == (folder / b).read_bytes(), (preset, op, fmt)
                results[f"default-{preset}-{op}-{fmt}"] = hashlib.sha256(first).hexdigest()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=lambda x: pathlib.Path(x).resolve())
    p.add_argument("--baseline", type=lambda x: pathlib.Path(x).resolve())
    p.add_argument("--proof-dir", type=lambda x: pathlib.Path(x).resolve())
    args = p.parse_args()
    if args.proof_dir:
        args.proof_dir.mkdir(parents=True, exist_ok=True)
        main(args.binary, args.baseline, args.proof_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-water-optics-") as folder:
            main(args.binary, args.baseline, pathlib.Path(folder))
