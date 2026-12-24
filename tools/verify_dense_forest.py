#!/usr/bin/env python3
"""Verify the authored forest via native JSON, the engine, FFmpeg, and Blender."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TREE = re.compile(r"tree-(\d{3})-(pine|spruce)-(trunk|crown)")
WIDTH, HEIGHT = 640, 360


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def series(indices):
    return zip(indices[0::3], indices[1::3], indices[2::3])


def owned_mesh(obj, closed):
    g = obj["geometry"]
    pos, ix = g["positions"], g["indices"]
    require(g["kind"] == "mesh" and ix and len(ix) % 3 == 0, obj["id"])
    require(all(len(p) == 3 and all(math.isfinite(x) for x in p) for p in pos), obj["id"])
    require(set(ix) == set(range(len(pos))), f"unused/out-of-range point: {obj['id']}")
    half, volume = Counter(), 0.0
    for a, b, c in series(ix):
        pa, pb, pc = pos[a], pos[b], pos[c]
        normal = cross(sub(pb, pa), sub(pc, pa))
        require(dot(normal, normal) > 1e-12, f"degenerate face: {obj['id']}")
        if closed:
            half.update([(a, b), (b, c), (c, a)])
            volume += dot(pa, cross(pb, pc))
    if closed:
        require(volume > 0 and all(n == half[v, u] == 1 for (u, v), n in half.items()),
                f"open or inconsistently wound closed mesh: {obj['id']}")
    offset = obj["position"]
    return [tuple(x + y for x, y in zip(p, offset)) for p in pos], len(ix) // 3


def terrain_triangles(obj):
    local = obj["geometry"]
    pts, _ = owned_mesh(obj, False)
    return [(pts[a], pts[b], pts[c]) for a, b, c in series(local["indices"])]


def ground_hits(tris, x, z):
    for a, b, c in tris:
        if not (min(a[0], b[0], c[0]) <= x <= max(a[0], b[0], c[0]) and
                min(a[2], b[2], c[2]) <= z <= max(a[2], b[2], c[2])):
            continue
        d = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2])
        u = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / d
        v = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / d
        if min(u, v, 1 - u - v) >= -1e-7:
            yield u * a[1] + v * b[1] + (1 - u - v) * c[1]


def check_scene(source):
    scene = json.loads(source)
    objects = scene["objects"]
    by_id = {obj["id"]: obj for obj in objects}
    require(scene["version"] == 1 and not scene.get("images"), "not a bare v1 scene")
    require(len(source) <= 1_048_576 and len(by_id) == len(objects) <= 180, "asset budget")
    ground = terrain_triangles(by_id["forest-floor"])
    path = terrain_triangles(by_id["forest-path"])
    camera = scene["camera"]["eye"]
    require(any(1.3 < camera[1] - y < 2.1 for y in ground_hits(path, camera[0], camera[2])),
            "primary camera should stand visibly on the path")
    spacing = float("inf")
    species, contacts, canopy = Counter(), [], set()
    pairs, xyz, faces = defaultdict(dict), [], 0
    for obj in objects:
        match = TREE.fullmatch(obj["id"])
        points, n = owned_mesh(obj, bool(match))
        require(not obj.get("base_color_texture") and not obj.get("normal_texture"),
                "external or embedded texture is outside this scene")
        faces += n
        xyz.extend(points)
        if not match:
            continue
        i, species_name, part = match.groups()
        pairs[int(i)][part] = obj
        if part == "crown":
            canopy.add(sha(json.dumps(obj["geometry"]["positions"]).encode()))
            continue
        species[species_name] += 1
        x, y, z = obj["position"]
        floor = list(ground_hits(ground, x, z))
        require(floor and not list(ground_hits(path, x, z)), "trunk not planted off-path")
        sink = max(floor) - y
        require(0.04 <= sink <= 0.13, f"trunk base not seated: {obj['id']} ({sink})")
        for px, pz, _ in contacts:
            spacing = min(spacing, math.hypot(x - px, z - pz))
        contacts.append((x, z, sink))
    require(set(pairs) == set(range(1, 81)) and species == {"pine": 40, "spruce": 40},
            "not 80 individually authored trees in two profiles")
    for pair in pairs.values():
        require(set(pair) == {"trunk", "crown"}, "unpaired tree mesh")
        a, b = pair["trunk"], pair["crown"]
        require(a["position"] == b["position"] and a["id"].rsplit("-", 1)[0] == b["id"].rsplit("-", 1)[0],
                "trunk and crown must have the same anchor and profile")
    require(len(canopy) == 80 and spacing >= 1.65, "repeated crowns or cramped placement")
    require(len(xyz) <= 18_000 and faces <= 30_000, "geometry budget")
    bounds = [[min(p[i] for p in xyz) for i in range(3)], [max(p[i] for p in xyz) for i in range(3)]]
    return scene, {"trees": sum(species.values()), "species": dict(species), "objects": len(objects),
                   "vertices": len(xyz), "triangles": faces,
                   "minimum_trunk_spacing_m": spacing,
                   "trunk_base_sunk_m": [min(c[2] for c in contacts), max(c[2] for c in contacts)],
                   "bounds": bounds}


def run(args):
    p = subprocess.run([str(a) for a in args], capture_output=True, timeout=90, check=False)
    if p.returncode:
        raise RuntimeError(f"{args[0]} exited {p.returncode}: {p.stderr[-3000:].decode(errors='replace')}")
    return p.stdout


BLENDER_WITNESS = r'''
import bmesh, bpy, json, sys
from mathutils import Vector
from mathutils.bvhtree import BVHTree
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
meshes=[o for o in bpy.context.scene.objects if o.type=='MESH']
points, trunk_bases=[], []
triangles=closed_crowns=0
materials=set()
floor=path=None
for m in meshes:
    verts=[m.matrix_world@v.co for v in m.data.vertices]
    points.extend((a.x,a.z,-a.y) for a in verts)
    faces=[tuple(p.vertices) for p in m.data.polygons]
    assert faces and all(len(f)==3 for f in faces)
    triangles+=len(faces)
    slots=[slot.material.diffuse_color[:3] for slot in m.material_slots if slot.material]
    materials.update(slots)
    for color in slots:
        if max(abs(a-b) for a,b in zip(color,(.118,.135,.069)))<1e-5:
            assert floor is None
            floor=BVHTree.FromPolygons(verts,faces,all_triangles=True)
        if max(abs(a-b) for a,b in zip(color,(.226,.155,.088)))<1e-5:
            assert path is None
            path=BVHTree.FromPolygons(verts,faces,all_triangles=True)
    if len(verts) in (42,110):
        mesh=bmesh.new()
        mesh.from_mesh(m.data)
        assert all(e.is_manifold for e in mesh.edges) and mesh.calc_volume(signed=True)>0
        mesh.free()
        if len(verts)==42:
            trunk_bases.append(min(verts,key=lambda v:v.z))
        else:
            closed_crowns+=1
assert floor is not None and path is not None
sunk=[]
for root in trunk_bases:
    above=Vector((root.x,root.y,28.0))
    down=Vector((0.0,0.0,-1.0))
    hit,*_=floor.ray_cast(above,down)
    assert hit is not None and path.ray_cast(above,down)[0] is None
    depth=hit.z-root.z
    assert .09 <= depth <= .13
    sunk.append(depth)
print('FOREST_WITNESS '+json.dumps({'meshes':len(meshes),'vertices':len(points),'triangles':triangles,
      'materials':len(materials),'closed_trunks':len(trunk_bases),'closed_crowns':closed_crowns,
      'trunk_cap_sunk_m':[min(sunk),max(sunk)],
      'bounds':[[min(p[i] for p in points) for i in range(3)],[max(p[i] for p in points) for i in range(3)]]}))
'''


def verify(cli, scene_path, ffmpeg, blender, proof):
    src = scene_path.read_bytes()
    generated = [run([sys.executable, ROOT / "tools/generate_dense_forest.py"]) for _ in range(2)]
    require(src == generated[0] == generated[1], "authored file is not reproducible from the recipe")
    scene, metrics = check_scene(src)
    report = json.loads(run([cli, "inspect", "--scene", scene_path]))
    for k in ("vertices", "triangles"):
        require(report["geometry"][k] == metrics[k], f"CLI {k} differs from authoring geometry")
    require(report["geometry"]["meshes"] == metrics["objects"], "some authored meshes did not reach the engine")

    def rgb(p):
        result = run([ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", p,
                      "-frames:v", "1", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        require(len(result) == WIDTH * HEIGHT * 3, "PNG dimensions or decoded RGB length")
        return result

    def render(s, name):
        out = proof / name
        run([cli, "render", "--backend", "cpu", "--scene", s, "--width", WIDTH, "--height", HEIGHT, "--out", out])
        return out

    first = render(scene_path, "forest.png")
    again = render(scene_path, "forest-repeat.png")
    pixels = rgb(first)
    require(pixels == rgb(again) and first.read_bytes() == again.read_bytes(), "frame is not deterministic")
    flat = proof / "terrain-only.json"
    flat.write_text(json.dumps({**scene, "objects": [o for o in scene['objects'] if o['id'] in
                                                      {'forest-floor', 'forest-path'}]}, separators=(",", ":")), encoding="utf-8")
    without = rgb(render(flat, "terrain-only.png"))
    changed = sum(pixels[i:i + 3] != without[i:i + 3] for i in range(0, len(pixels), 3))
    fraction = changed / (WIDTH * HEIGHT)
    require(fraction >= 0.15, f"trees do not visibly contribute ({fraction:.1%})")
    model = proof / "dense-forest.glb"
    run([cli, "export", "--scene", scene_path, "--out", model])
    witness = None
    if blender:
        data = run([blender, "--background", "--factory-startup", "--threads", "1", "--python-exit-code", "2",
                    "--python-expr", BLENDER_WITNESS, "--", model]).decode()
        lines = [l for l in data.splitlines() if l.startswith("FOREST_WITNESS ")]
        require(len(lines) == 1, "missing independent Blender report")
        witness = json.loads(lines[0].split(" ", 1)[1])
        require(witness["triangles"] == metrics["triangles"] and witness["vertices"] == metrics["vertices"]
                and witness["meshes"] == metrics["objects"] and witness["materials"] >= 5,
                "Blender import did not preserve authored mesh counts/materials")
        require(witness["closed_trunks"] == witness["closed_crowns"] == 80,
                "Blender did not recover all closed and independently grounded tree parts")
        require(all(abs(a - b) < 2e-5 for r, s in zip(witness["bounds"], metrics["bounds"])
                    for a, b in zip(r, s)), "independent GLB world bounds differ")
    return {**metrics, "scene_bytes": len(src), "scene_sha256": sha(src), "preview_size": [WIDTH, HEIGHT],
            "preview_png_sha256": sha(first.read_bytes()), "preview_rgb24_sha256": sha(pixels),
            "changed_pixels_vs_ground_only": changed, "changed_fraction": fraction,
            "glb_sha256": sha(model.read_bytes()), "independent_blender": witness}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", type=Path)
    p.add_argument("--scene", type=Path, default=ROOT / "examples/dense-forest.scene.json")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--blender")
    p.add_argument("--proof-dir", type=Path)
    a = p.parse_args()
    if a.proof_dir:
        a.proof_dir.mkdir(parents=True, exist_ok=True)
        result = verify(a.engine.resolve(), a.scene.resolve(), a.ffmpeg, a.blender, a.proof_dir.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-forest-") as d:
            result = verify(a.engine.resolve(), a.scene.resolve(), a.ffmpeg, a.blender, Path(d))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
