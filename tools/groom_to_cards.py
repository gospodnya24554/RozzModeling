#!/usr/bin/env python3
"""Convert Blender Hair Curves / Particle Hair grooms into RozzModeling hair cards (MIT).

Takes ANY author-sculpted or CC0 Blender groom (.blend) and bakes it into
game-ready multi-layer V-cambered Kajiya-Kay hair cards using RozzModeling's
1024x1024 silky fiber atlas + tangent-space normal map, exported cleanly as .glb.

Usage:
  blender --background groom.blend --python tools/groom_to_cards.py -- --out hair_cards.glb [--width 0.024] [--max-cards 400] [--tint 0.14,0.09,0.07]
"""
import argparse
import math
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Output .glb path")
    ap.add_argument("--width", type=float, default=0.026, help="Base card width in meters")
    ap.add_argument("--max-cards", type=int, default=420, help="Max hair cards to emit")
    ap.add_argument("--steps", type=int, default=12, help="Segments along each ribbon")
    ap.add_argument("--tint", type=str, default="0.14,0.09,0.07", help="Linear RGB tint R,G,B")
    return ap.parse_args(argv)


def main():
    import bpy
    import bmesh
    from mathutils import Vector
    import hair_card_generator as hcg

    args = parse_args()
    tint = tuple(float(c) for c in args.tint.split(","))
    out_glb = args.out.resolve()
    out_glb.parent.mkdir(parents=True, exist_ok=True)

    # Collect curve polylines from Blender Hair Curves (`CURVES`) or legacy `CURVE` objects
    strands = []
    deps = bpy.context.evaluated_depsgraph_get()
    for obj in bpy.context.scene.objects:
        if obj.type == "CURVES":
            eval_obj = obj.evaluated_get(deps)
            mw = eval_obj.matrix_world
            for c in eval_obj.data.curves:
                pts = [mw @ p.position for p in c.points]
                if len(pts) >= 2:
                    strands.append(pts)
        elif obj.type == "CURVE":
            mw = obj.matrix_world
            for sp in obj.data.splines:
                if sp.type == "BEZIER":
                    pts = [mw @ bp.co for bp in sp.bezier_points]
                else:
                    pts = [mw @ Vector(p.co[:3]) for p in sp.points]
                if len(pts) >= 2:
                    strands.append(pts)

    if not strands:
        raise RuntimeError("No CURVES or CURVE hair groom objects found in blend file.")

    # Evenly subsample down to --max-cards
    if len(strands) > args.max_cards:
        step = len(strands) / args.max_cards
        strands = [strands[int(i * step)] for i in range(args.max_cards)]

    all_roots = [s[0] for s in strands]
    center = sum(all_roots, Vector((0.0, 0.0, 0.0))) / len(all_roots)
    img_a, img_n = hcg.generate_strand_atlas(out_glb, tint=tint, res=1024)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    side_dir = Vector((1.0, 0.0, 0.0))
    face_dir = Vector((0.0, -1.0, 0.0))
    for i, raw_pts in enumerate(strands):
        sm = hcg._smooth_polyline(raw_pts, steps=args.steps)
        n = len(sm)
        widths = [args.width * (0.58 + 0.42 * math.sin((k / (n - 1)) * math.pi * 0.78)) for k in range(n)]
        twists = [0.0 for _ in range(n)]
        col_idx = i % 3
        hcg._build_card_mesh(bm, uv_layer, sm, widths, col_idx, twists, center, side_dir, face_dir)

    mesh = bpy.data.meshes.new("__RozzGroomCards")
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    card_obj = bpy.data.objects.new("GroomHairCards", mesh)
    bpy.context.scene.collection.objects.link(card_obj)

    mat = bpy.data.materials.new("__RozzGroomHairMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.64
    spec = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
    if spec:
        spec.default_value = 0.10
    ta = nt.nodes.new("ShaderNodeTexImage"); ta.image = img_a
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ta.outputs["Alpha"], bsdf.inputs["Alpha"])
    tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = img_n
    nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 0.78
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    if hasattr(mat, "blend_method"):
        mat.blend_method = "CLIP"
    if hasattr(mat, "alpha_threshold"):
        mat.alpha_threshold = 0.25
    card_obj.data.materials.append(mat)

    bpy.ops.object.select_all(action="DESELECT")
    card_obj.select_set(True)
    bpy.context.view_layer.objects.active = card_obj
    bpy.ops.export_scene.gltf(filepath=str(out_glb), export_format="GLB", use_selection=True, export_yup=True)
    print(f"[PASS] Exported {len(strands)} hair cards -> {out_glb}")


if __name__ == "__main__":
    main()
