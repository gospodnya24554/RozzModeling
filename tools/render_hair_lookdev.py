#!/usr/bin/env python3
"""4-angle AI hair lookdev sheet generator for RozzModeling (100% MIT).

Renders a single compact 2x2 PNG (front, 3/4 left, 3/4 right, side profile)
from any human recipe JSON using tools/build_location.py once and re-rendering
the generated scene JSON from 4 camera angles — fast (~2-3s after Blender export!).

Usage:
  python tools/render_hair_lookdev.py recipe.json --out lookdev_4view.png
"""
import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
DEFAULT_EXE = REPO / "target" / "release" / "rozzmodeling.exe"


def _orbit_cam(target, dist, y_off, yaw_deg, fov=33.0):
    rad = math.radians(yaw_deg)
    return {
        "eye": [
            round(target[0] + math.sin(rad) * dist, 4),
            round(target[1] + y_off, 4),
            round(target[2] + math.cos(rad) * dist, 4),
        ],
        "target": [round(target[0], 4), round(target[1], 4), round(target[2], 4)],
        "fov_y_deg": fov,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipe", type=Path, help="Location/portrait JSON recipe containing a human")
    ap.add_argument("--out", type=Path, required=True, help="Output 2x2 4-angle PNG sheet")
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE, help="Path to rozzmodeling executable")
    ap.add_argument("--hdri", type=str, default="", help="Optional HDRI override path")
    ap.add_argument("--size", type=int, default=640, help="Tile size per view (default 640)")
    ap.add_argument("--taa-samples", type=int, default=8, help="Halton TAA sub-pixel samples per tile (1..16, default 8)")
    args = ap.parse_args()

    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    hdri = args.hdri or recipe.get("hdri", "")
    cam_base = recipe.get("camera", {"eye": [0.16, 1.56, 0.78], "target": [0.0, 1.50, 0.02], "fov_y_deg": 34.0})
    tgt = cam_base["target"]
    dist = math.hypot(cam_base["eye"][0] - tgt[0], cam_base["eye"][2] - tgt[2])
    y_off = cam_base["eye"][1] - tgt[1]

    with tempfile.TemporaryDirectory(prefix="rozz_hair_4v_") as td:
        tmp = Path(td)
        scene_path = tmp / "hero.scene.json"
        first_png = tmp / "front_seed.png"
        # Step 1: Build GLB/scene once via tools/build_location.py
        subprocess.run(
            ["python", str(REPO / "tools" / "build_location.py"), str(args.recipe),
             "--out", str(first_png), "--scene-out", str(scene_path), "--exe", str(args.exe)],
            check=True,
        )
        scene = json.loads(scene_path.read_text(encoding="utf-8"))
        # Auto-measure head target height from eyebrow/hair meshes
        for o in scene.get("objects", []):
            if "eyebrow" in o.get("id", "").lower() or "low-poly" in o.get("id", "").lower():
                vs = o.get("geometry", {}).get("positions", [])
                if vs:
                    tgt = [
                        sum(v[0] for v in vs) / len(vs),
                        sum(v[1] for v in vs) / len(vs) - 0.015,
                        sum(v[2] for v in vs) / len(vs) - 0.06,
                    ]
                    break

        views = [
            ("1. Front", 0.0),
            ("2. 3/4 Left", -38.0),
            ("3. 3/4 Right", 38.0),
            ("4. Profile", 82.0),
        ]
        # Remove close flat background wall for clean unobstructed side profile
        scene_no_wall = json.loads(json.dumps(scene))
        scene_no_wall["objects"] = [o for o in scene_no_wall["objects"] if not o.get("id", "").startswith("wall")]

        tiles = []
        for idx, (label, yaw) in enumerate(views):
            vscene = scene_no_wall if abs(yaw) > 65.0 else scene
            vscene["camera"] = _orbit_cam(tgt, max(dist, 0.72), y_off, yaw, fov=33.0)
            vp = tmp / f"view_{idx}.scene.json"
            vp.write_text(json.dumps(vscene), encoding="utf-8")
            out_p = tmp / f"view_{idx}.png"
            cmd = [
                str(args.exe), "render",
                "--scene", str(vp), "--backend", "gpu", "--out", str(out_p),
                "--width", str(args.size), "--height", str(args.size),
                "--exposure", str(float(recipe.get("exposure_ev", 0.05))),
            ]
            if hdri and Path(hdri).is_file():
                cmd += ["--env-hdr", hdri]
            if recipe.get("gi_cascade", True):
                cmd += ["--gi-cascade"]
            if args.taa_samples > 1:
                cmd += ["--taa-samples", str(max(1, min(16, args.taa_samples)))]
            subprocess.run(cmd, check=True)
            tiles.append((label, Image.open(out_p).convert("RGB")))

        hdr = 34
        sheet = Image.new("RGB", (args.size * 2, (args.size + hdr) * 2), (18, 20, 24))
        draw = ImageDraw.Draw(sheet)
        for i, (label, im) in enumerate(tiles):
            cx, cy = (i % 2) * args.size, (i // 2) * (args.size + hdr)
            sheet.paste(im, (cx, cy + hdr))
            draw.text((cx + 12, cy + 10), label, fill=(235, 238, 245))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(args.out)
        print(f"[PASS] Saved 4-angle lookdev sheet: {args.out} ({sheet.size[0]}x{sheet.size[1]})")


if __name__ == "__main__":
    main()
