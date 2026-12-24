#!/usr/bin/env python3
"""Declarative Location Builder for RozzModeling (AI-first & human-friendly).

Assembles complete, grounded, lit 3D locations from a compact JSON recipe using
RozzModeling's native MCP server (`rozzmodeling.exe mcp`):
  - Native terrain / eroded Island biomes (`temperate` / `arid` / `alpine`)
  - Architectural primitives (floors, walls, columns, plinths, arch frames)
  - Deterministic Poisson-disk prop scatter with hero exclusion zones
  - Real CC0 photogrammetry scan / `.glb` imports (`scene_import_glb`)
  - Live rigged CC0 MPFB2 humans (`scene_ai_bridge`, optional relaxed pose)
  - HDRI IBL + 3D GI Surface Cache + True Separable Gaussian Bloom render

Usage:
  python tools/build_location.py recipe.json --out location.png [--scene-out location.scene.json]
"""
import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_EXE = REPO / "target" / "release" / "rozzmodeling.exe"


def poisson_scatter(area_xz: list, count: int, min_dist: float, seed: int, exclude: list) -> list:
    """Deterministic dart-throwing Poisson-disk scatter in XZ plane avoiding exclusion circles."""
    x0, z0, x1, z1 = [float(v) for v in area_xz]
    rng = random.Random(int(seed))
    placed = []
    max_tries = max(200, count * 60)
    for _ in range(max_tries):
        if len(placed) >= count:
            break
        x = rng.uniform(x0, x1)
        z = rng.uniform(z0, z1)
        if any(math.hypot(x - ex, z - ez) < er + min_dist * 0.5 for ex, ez, er in exclude):
            continue
        if any(math.hypot(x - px, z - pz) < min_dist for px, pz, _ in placed):
            continue
        placed.append((x, z, rng.uniform(-180.0, 180.0)))
    return placed


def make_scatter_commands(spec: dict, exclude: list) -> list:
    area = spec.get("area_xz", [-4.0, -4.0, 4.0, 4.0])
    count = int(spec.get("count", 8))
    min_dist = float(spec.get("min_dist", 0.65))
    seed = int(spec.get("seed", 42))
    prefix = spec.get("id_prefix", "prop")
    kind = spec.get("kind", "pillar")
    y_base = float(spec.get("y_base", 0.0))
    rng = random.Random(seed + 1337)
    palette = spec.get("palette") or [
        [0.34, 0.30, 0.26],
        [0.28, 0.26, 0.24],
        [0.40, 0.34, 0.28],
    ]
    pts = poisson_scatter(area, count, min_dist, seed, exclude)
    cmds = []
    for idx, (x, z, _yaw) in enumerate(pts):
        col = palette[idx % len(palette)]
        s_min, s_max = spec.get("scale_range", [0.85, 1.25])
        sc = rng.uniform(float(s_min), float(s_max))
        if kind == "pillar":
            h = float(spec.get("height", 1.8)) * sc
            r = float(spec.get("radius", 0.14)) * rng.uniform(0.92, 1.10)
            cmds.append({
                "op": "create_object",
                "object": {
                    "id": f"{prefix}_{idx:02d}",
                    "position": [round(x, 4), round(y_base + h * 0.5, 4), round(z, 4)],
                    "geometry": {"kind": "cylinder", "radius": round(r, 4), "height": round(h, 4), "segments": int(spec.get("segments", 20))},
                    "material": {"base_color": col, "roughness": float(spec.get("roughness", 0.78)), "metallic": float(spec.get("metallic", 0.0))},
                },
            })
        elif kind == "boulder":
            r = float(spec.get("radius", 0.32)) * sc
            cmds.append({
                "op": "create_object",
                "object": {
                    "id": f"{prefix}_{idx:02d}",
                    "position": [round(x, 4), round(y_base + r * 0.45, 4), round(z, 4)],
                    "geometry": {"kind": "sphere", "radius": round(r, 4), "segments": int(spec.get("segments", 16))},
                    "material": {"base_color": col, "roughness": float(spec.get("roughness", 0.88)), "metallic": 0.0},
                },
            })
        else:
            sx, sy, sz = spec.get("size", [0.45, 0.45, 0.45])
            hx, hy, hz = float(sx) * sc, float(sy) * sc, float(sz) * sc
            cmds.append({
                "op": "create_object",
                "object": {
                    "id": f"{prefix}_{idx:02d}",
                    "position": [round(x, 4), round(y_base + hy * 0.5, 4), round(z, 4)],
                    "geometry": {"kind": "box", "size": [round(hx, 4), round(hy, 4), round(hz, 4)]},
                    "material": {"base_color": col, "roughness": float(spec.get("roughness", 0.80)), "metallic": float(spec.get("metallic", 0.0))},
                },
            })
    return cmds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipe", type=Path, help="Path to location recipe JSON")
    ap.add_argument("--out", type=Path, required=True, help="Output PNG path")
    ap.add_argument("--scene-out", type=Path, help="Optional saved .scene.json path")
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE, help="Path to rozzmodeling executable")
    args = ap.parse_args()

    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    base_dir = args.recipe.resolve().parent
    exe = args.exe.resolve()

    seed_scene = {
        "version": 1,
        "camera": recipe.get("camera", {"eye": [0.4, 1.5, 3.6], "target": [0.0, 1.0, 0.0], "fov_y_deg": 40.0}),
        "light": recipe.get("light", {"direction": [-0.72, 0.36, 0.58], "color": [1.0, 0.84, 0.64], "intensity": 2.8}),
        "objects": [],
    }
    seed_path = args.out.with_suffix(".seed.json")
    seed_path.parent.mkdir(parents=True, exist_ok=True)
    seed_path.write_text(json.dumps(seed_scene), encoding="utf-8")

    proc = subprocess.Popen(
        [str(exe), "mcp", "--scene", str(seed_path)],
        cwd=str(REPO),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    seq = 1

    def rpc(method, params=None):
        nonlocal seq
        msg = {"jsonrpc": "2.0", "id": seq, "method": method}
        seq += 1
        if params is not None:
            msg["params"] = params
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "build_location", "version": "1"}})
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    proc.stdin.flush()

    opened = rpc("tools/call", {"name": "scene_open", "arguments": {}})["result"]["structuredContent"]
    sid, rev = opened["scene_id"], opened["revision"]

    def resolve_path(p: str) -> str:
        import os
        expanded = os.path.expandvars(p)
        pp = Path(expanded)
        return str(pp if pp.is_absolute() else (base_dir / pp).resolve())

    # 1. Build exclusion circles around heroes/GLBs so scattered props never clip them
    exclude = []
    for h in recipe.get("humans", []):
        pos = h.get("position", [0.0, 0.0, 0.0])
        exclude.append((float(pos[0]), float(pos[2]), float(h.get("keepout_m", 0.75))))
    for g in recipe.get("glbs", []):
        if g.get("keepout_m", 0.0) > 0:
            pos = g.get("position", [0.0, 0.0, 0.0])
            exclude.append((float(pos[0]), float(pos[2]), float(g["keepout_m"])))

    # 2. Architectural blocks, native Island terrain, and deterministic Poisson-disk scatter
    batch_cmds = []
    glb_scatter_items = []
    if recipe.get("terrain"):
        batch_cmds.append({"op": "create_object", "object": recipe["terrain"]})
    for blk in recipe.get("blocks", []):
        batch_cmds.append({"op": "create_object", "object": blk})
    for sc in recipe.get("scatter", []):
        if sc.get("kind") == "glb":
            pts = poisson_scatter(
                sc.get("area_xz", [-4.0, -4.0, 4.0, 4.0]),
                int(sc.get("count", 6)),
                float(sc.get("min_dist", 0.9)),
                int(sc.get("seed", 42)),
                exclude,
            )
            rng = random.Random(int(sc.get("seed", 42)) + 901)
            h_min, h_max = sc.get("height_range", [0.35, 0.72])
            for idx, (x, z, yaw) in enumerate(pts):
                glb_scatter_items.append({
                    "id_prefix": f"{sc.get('id_prefix', 'glbprop')}_{idx:02d}",
                    "path": sc["path"],
                    "position": [round(x, 4), float(sc.get("y_base", 0.0)), round(z, 4)],
                    "yaw_deg": round(yaw, 2),
                    "target_height_m": round(rng.uniform(float(h_min), float(h_max)), 3),
                })
        else:
            batch_cmds.extend(make_scatter_commands(sc, exclude))

    if batch_cmds:
        res = rpc("tools/call", {"name": "scene_apply", "arguments": {
            "scene_id": sid, "expected_revision": rev,
            "batch": {"version": 1, "commands": batch_cmds},
        }})["result"]
        if res.get("isError"):
            proc.stdin.close(); proc.wait()
            raise RuntimeError(f"scene_apply error: {res['structuredContent']}")
        rev = res["structuredContent"]["revision"]
        print(f"[PASS] Placed {len(batch_cmds)} architectural/terrain/scattered objects")

    # 3. Live rigged CC0 MPFB2 humans
    for idx, h in enumerate(recipe.get("humans", [])):
        gen_args = {
            "action": "generate_human_mpfb",
            "scene_id": sid,
            "expected_revision": rev,
            "id_prefix": h.get("id_prefix", f"human_{idx}"),
            "ground": bool(h.get("ground", True)),
            "center_xz": bool(h.get("center_xz", True)),
            "position": h.get("position", [0.0, 0.0, 0.0]),
            "yaw_deg": float(h.get("yaw_deg", 0.0)),
            "target_height_m": float(h.get("target_height_m", 1.72)),
            "human_params": h.get("params", {}),
        }
        res = rpc("tools/call", {"name": "scene_ai_bridge", "arguments": gen_args})["result"]
        if res.get("isError"):
            proc.stdin.close(); proc.wait()
            raise RuntimeError(f"human error: {res['structuredContent']}")
        rev = res["structuredContent"]["revision"]
        ai = res["structuredContent"]["ai_import"]
        print(f"[PASS] Human '{gen_args['id_prefix']}': {ai['triangles']} tris, {ai['rig']['joints']} bones")

    # 4. Real CC0 photogrammetry scans, custom .glb props & GLB Poisson-disk scatter
    #    (identical embedded PNGs are deduplicated by RozzModeling's image table!)
    for idx, g in enumerate(list(recipe.get("glbs", [])) + glb_scatter_items):
        imp_args = {
            "scene_id": sid,
            "expected_revision": rev,
            "path": resolve_path(g["path"]),
            "id_prefix": g.get("id_prefix", f"glb_{idx}"),
            "ground": bool(g.get("ground", True)),
            "center_xz": bool(g.get("center_xz", True)),
            "position": g.get("position", [0.0, 0.0, 0.0]),
            "yaw_deg": float(g.get("yaw_deg", 0.0)),
        }
        if g.get("target_height_m") is not None:
            imp_args["target_height_m"] = float(g["target_height_m"])
        res = rpc("tools/call", {"name": "scene_import_glb", "arguments": imp_args})["result"]
        if res.get("isError"):
            proc.stdin.close(); proc.wait()
            raise RuntimeError(f"glb error ({imp_args['id_prefix']}): {res['structuredContent']}")
        rev = res["structuredContent"]["revision"]
        imp = res["structuredContent"]["import"]
        print(f"[PASS] GLB '{imp_args['id_prefix']}': {imp['triangles']} tris, warns={len(imp['warnings'])}")

    insp = rpc("tools/call", {"name": "scene_inspect", "arguments": {"scene_id": sid, "full": True}})["result"]
    if insp.get("isError"):
        proc.stdin.close(); proc.wait()
        raise RuntimeError(f"scene_inspect error: {insp['structuredContent']}")
    full = insp["structuredContent"]["scene"]
    if recipe.get("point_lights"):
        full["point_lights"] = recipe["point_lights"]
    if recipe.get("glass"):
        full["glass"] = recipe["glass"]
    if recipe.get("instances"):
        full["instances"] = recipe["instances"]
    nm_count = sum(1 for o in full["objects"] if o.get("normal_texture") is not None)
    n_imgs = len(full.get("images", []))
    proc.stdin.close()
    proc.wait(timeout=15)

    scene_out = args.scene_out or args.out.with_suffix(".scene.json")
    scene_out.write_text(json.dumps(full), encoding="utf-8")
    seed_path.unlink(missing_ok=True)

    w = int(recipe.get("width", 1280))
    h = int(recipe.get("height", 720))
    cmd = [
        str(exe), "render", "--scene", str(scene_out),
        "--backend", "gpu", "--width", str(w), "--height", str(h), "--out", str(args.out),
    ]
    if recipe.get("exposure_ev") is not None:
        cmd += ["--exposure", str(float(recipe["exposure_ev"]))]
    if recipe.get("hdri"):
        cmd += ["--env-hdr", resolve_path(recipe["hdri"])]
    if recipe.get("gi_cascade", True):
        cmd += ["--gi-cascade"]
    if recipe.get("taa_samples") and int(recipe["taa_samples"]) > 1:
        cmd += ["--taa-samples", str(int(recipe["taa_samples"]))]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    rep = json.loads(res.stdout)
    print(f"[PASS] Rendered {args.out} ({w}x{h}, objects={len(full['objects'])}, imgs={n_imgs}/64, normal_maps={nm_count}, render={rep.get('render_ms', 0):.1f} ms, upload={rep.get('upload_ms', 0):.1f} ms)")


if __name__ == "__main__":
    main()
