#!/usr/bin/env python3
"""Headless Blender 4.2+ / MPFB2 rigged human generator for RozzModeling.

Produces game-ready CC0 characters with real skeletons (Game Engine / Default /
Mixamo / Rigify), weight painting, eyes, hair, clothes, and optional tattooed
skin textures, exported straight to binary glTF 2.0 (.glb).

Prerequisites (one-time install):
  1. Blender 4.2 or newer: https://www.blender.org/download/
  2. Inside Blender: Edit -> Preferences -> Get Extensions -> search "MPFB" -> Install.
  3. Optional CC0 asset packs inside MPFB2 (skin, hair, clothes, eyes, teeth).

Usage:
  blender --background --python tools/mpfb2_generate_human.py -- \\
      --config params.json --out character.glb

Example params.json:
  {
    "gender": 0.0,
    "age": 0.35,
    "muscle": 0.6,
    "weight": 0.45,
    "height": 0.55,
    "rig_type": "game_engine",
    "skin_name": "young_caucasian_female",
    "eye_color": [0.35, 0.52, 0.48, 1.0],
    "subdivide": false,
    "tattoos": [
      {
        "path": "assets/tattoos/sleeve.png",
        "u": 0.32,
        "v": 0.62,
        "scale": 0.14,
        "opacity": 0.88,
        "rotation_deg": 0.0,
        "white_to_alpha": true
      }
    ]
  }
"""
import argparse
import json
import os
import sys
from pathlib import Path


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="JSON parameter file")
    p.add_argument("--out", required=True, help="Output .glb path")
    return p.parse_args(argv)


def composite_tattoo_on_image(base_path: str, tattoos: list, out_path: str) -> str:
    """Optionally composite transparent/flash-sheet tattoo PNGs onto skin albedo."""
    try:
        from PIL import Image
    except ImportError:
        print("[mpfb2] Pillow not installed in Blender Python; skipping tattoo baking.", file=sys.stderr)
        return base_path

    base = Image.open(base_path).convert("RGBA")
    bw, bh = base.size
    for t in tattoos:
        tp = Path(t["path"])
        if not tp.is_file():
            print(f"[mpfb2] tattoo not found: {tp}", file=sys.stderr)
            continue
        decal = Image.open(tp).convert("RGBA")
        if t.get("white_to_alpha"):
            thr = float(t.get("white_threshold", 0.85))
            lo = max(0.05, thr - 0.28)
            px = decal.load()
            for y in range(decal.height):
                for x in range(decal.width):
                    r, g, b, a = px[x, y]
                    rn, gn, bn = r / 255.0, g / 255.0, b / 255.0
                    luma = 0.2126 * rn + 0.7152 * gn + 0.0722 * bn
                    mx, mn = max(rn, gn, bn), min(rn, gn, bn)
                    sat = (mx - mn) / mx if mx > 1e-4 else 0.0
                    whiteness = luma * (1.0 - sat * 0.75)
                    k = max(0.0, min(1.0, (whiteness - lo) / max(0.01, thr - lo)))
                    smooth = k * k * (3.0 - 2.0 * k)
                    px[x, y] = (r, g, b, int(a * (1.0 - smooth)))
        scale = float(t.get("scale", 0.15))
        dw = max(1, int(round(bw * scale)))
        dh = max(1, int(round(dw * (decal.height / max(1, decal.width)))))
        decal = decal.resize((dw, dh), Image.Resampling.LANCZOS)
        rot = float(t.get("rotation_deg", 0.0))
        if abs(rot) > 0.01:
            decal = decal.rotate(-rot, expand=True, resample=Image.Resampling.BICUBIC)
        op = max(0.0, min(1.0, float(t.get("opacity", 0.9))))
        if op < 0.999:
            r, g, b, a = decal.split()
            a = a.point(lambda v: int(v * op))
            decal = Image.merge("RGBA", (r, g, b, a))
        cx = int(round(float(t.get("u", 0.5)) * bw - decal.width * 0.5))
        cy = int(round(float(t.get("v", 0.5)) * bh - decal.height * 0.5))
        base.alpha_composite(decal, (cx, cy))
    base.save(out_path, "PNG")
    return out_path


def main():
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_glb = Path(args.out).resolve()
    out_glb.parent.mkdir(parents=True, exist_ok=True)

    try:
        import bpy
    except ImportError:
        print(json.dumps({
            "ok": False,
            "error": "blender_required",
            "message": "Run this script with Blender: blender --background --python tools/mpfb2_generate_human.py -- --config params.json --out char.glb",
        }))
        return 2

    mpfb_available = False
    try:
        from bl_ext.blender_org.mpfb.services.humanservice import HumanService
        from bl_ext.blender_org.mpfb.services.rigservice import RigService
        mpfb_available = True
    except ImportError:
        try:
            from mpfb.services.humanservice import HumanService
            from mpfb.services.rigservice import RigService
            mpfb_available = True
        except ImportError:
            pass

    if not mpfb_available:
        print(json.dumps({
            "ok": False,
            "error": "mpfb2_not_installed",
            "message": "Install MPFB2 inside Blender: Edit -> Preferences -> Get Extensions -> search 'MPFB' -> Install.",
        }))
        return 3

    bpy.ops.wm.read_factory_settings(use_empty=True)

    race_cfg = cfg.get("race") or {"african": 0.0, "asian": 0.0, "caucasian": 1.0}
    phenotype = {
        "gender": float(cfg.get("gender", 0.5)),
        "age": float(cfg.get("age", 0.45)),
        "muscle": float(cfg.get("muscle", 0.5)),
        "weight": float(cfg.get("weight", 0.5)),
        "height": float(cfg.get("height", 0.5)),
        "proportions": float(cfg.get("proportions", 0.5)),
        "cupsize": float(cfg.get("cupsize", 0.5)),
        "firmness": float(cfg.get("firmness", 0.5)),
        "race": {
            "african": float(race_cfg.get("african", 0.0)),
            "asian": float(race_cfg.get("asian", 0.0)),
            "caucasian": float(race_cfg.get("caucasian", 1.0)),
        },
    }

    skin_mhmat = cfg.get("skin_mhmat", "")
    skin_mat_type = cfg.get("skin_material_type", "GAMEENGINE" if skin_mhmat else "MAKESKIN")
    human_info = {
        "phenotype": phenotype,
        "name": cfg.get("name", "RozzCharacter"),
        "rig": cfg.get("rig_type", "game_engine"),
        "skin_mhmat": skin_mhmat,
        "skin_material_type": skin_mat_type,
        "eyes": cfg.get("eyes", ""),
        "eyebrows": cfg.get("eyebrows", ""),
        "eyelashes": cfg.get("eyelashes", ""),
        "teeth": cfg.get("teeth", ""),
        "tongue": cfg.get("tongue", ""),
        "hair": "" if cfg.get("hair_style_gen") else cfg.get("hair", ""),
        "clothes": cfg.get("clothes", []),
        "proxy": cfg.get("proxy", ""),
        "makeup": cfg.get("makeup", []),
    }

    # Note: for GAMEENGINE skin materials, MPFB2 uses Principled BSDF with direct
    # image texture links so Blender's glTF 2.0 exporter embeds clean PNGs.
    deserialization_settings = {
        "mask_helpers": True,
        "detailed_helpers": False,
        "extra_vertex_groups": True,
        # Keep False so the 53-bone skeleton stays at exact 0.00 mm alignment with
        # basemesh/garment vertices (MPFB2 shifts vertices up ~0.86 m when True!).
        # RozzModeling's `ground: true` places the character's feet exactly on y = 0.
        "feet_on_ground": False,
        "scale": 0.1,
        "subdiv_levels": int(cfg.get("subdiv_levels", 0)),
        "load_clothes": bool(cfg.get("load_clothes", True)),
        "material_instances": "NEVER",
        "override_rig": cfg.get("rig_type", "game_engine"),
        "override_skin_model": cfg.get("override_skin_model", "GAMEENGINE" if skin_mhmat else "PRESET"),
        "override_clothes_model": cfg.get("override_clothes_model", "GAMEENGINE"),
        "override_eyes_model": cfg.get("override_eyes_model", "GAMEENGINE"),
    }

    basemesh = HumanService.deserialize_from_dict(human_info, deserialization_settings)

    # Apply real MakeHuman/MPFB2 anatomical FACS facial expression targets (CC0!)
    # BEFORE baking shape keys so eyebrows, eyelashes, eyes, teeth & clothes all
    # refit cleanly onto the morphed face via HumanService.refit().
    expr_name = str(cfg.get("expression", "neutral")).lower().strip()
    expr_units_custom = cfg.get("expression_units") if isinstance(cfg.get("expression_units"), dict) else {}
    expr_intensity = float(cfg.get("expression_intensity", 1.0))
    EXPRESSION_PRESETS = {
        "neutral": {},
        "warm": {
            "mouth-corner-puller": 0.42,
            "eye-left-slit": 0.14,
            "eye-right-slit": 0.14,
            "eyebrows-left-extern-up": 0.15,
            "eyebrows-right-extern-up": 0.15,
        },
        "smile": {
            "mouth-corner-puller": 0.78,
            "mouth-upward-retraction": 0.25,
            "eye-left-slit": 0.28,
            "eye-right-slit": 0.28,
            "eyebrows-left-up": 0.12,
            "eyebrows-right-up": 0.12,
        },
        "joy": {
            "mouth-corner-puller": 0.76,
            "mouth-upward-retraction": 0.36,
            "mouth-open": 0.18,
            "eye-left-slit": 0.34,
            "eye-right-slit": 0.34,
            "eyebrows-left-up": 0.22,
            "eyebrows-right-up": 0.22,
            "nose-left-dilatation": 0.15,
            "nose-right-dilatation": 0.15,
        },
        "grin": {
            "mouth-corner-puller": 0.74,
            "mouth-upward-retraction": 0.38,
            "mouth-open": 0.20,
            "eye-left-slit": 0.32,
            "eye-right-slit": 0.32,
            "eyebrows-left-extern-up": 0.26,
            "eyebrows-right-extern-up": 0.26,
        },
        "smirk": {
            "mouth-corner-puller": 0.40,
            "mouth-compression": 0.28,
            "mouth-elevation": 0.14,
            "eyebrows-left-extern-up": 0.42,
            "eyebrows-right-down": 0.30,
            "eye-right-slit": 0.34,
            "eye-left-slit": 0.08,
        },
        "determined": {
            "eyebrows-left-down": 0.56,
            "eyebrows-right-down": 0.56,
            "eye-left-slit": 0.26,
            "eye-right-slit": 0.26,
            "mouth-compression": 0.42,
            "mouth-depression": 0.20,
            "nose-left-dilatation": 0.14,
            "nose-right-dilatation": 0.14,
        },
        "grim": {
            "eyebrows-left-down": 0.78,
            "eyebrows-right-down": 0.78,
            "eye-left-slit": 0.36,
            "eye-right-slit": 0.36,
            "mouth-depression": 0.62,
            "mouth-compression": 0.42,
            "nose-depression": 0.22,
            "neck-platysma": 0.14,
        },
        "angry": {
            "eyebrows-left-down": 0.92,
            "eyebrows-right-down": 0.92,
            "eye-left-slit": 0.44,
            "eye-right-slit": 0.44,
            "nose-left-elevation": 0.48,
            "nose-right-elevation": 0.48,
            "nose-left-dilatation": 0.42,
            "nose-right-dilatation": 0.42,
            "mouth-depression-retraction": 0.44,
            "mouth-open": 0.12,
            "mouth-compression": 0.32,
            "neck-platysma": 0.22,
        },
        "scowl": {
            "eyebrows-left-down": 0.96,
            "eyebrows-right-down": 0.96,
            "eye-left-slit": 0.48,
            "eye-right-slit": 0.48,
            "nose-compression": 0.38,
            "mouth-depression": 0.72,
            "mouth-compression": 0.50,
        },
        "sad": {
            "eyebrows-left-inner-up": 0.80,
            "eyebrows-right-inner-up": 0.80,
            "eyebrows-left-down": 0.18,
            "eyebrows-right-down": 0.18,
            "mouth-depression": 0.68,
            "mouth-pursing": 0.18,
            "eye-left-closure": 0.22,
            "eye-right-closure": 0.22,
        },
        "weary": {
            "eyebrows-left-inner-up": 0.36,
            "eyebrows-right-inner-up": 0.36,
            "eyebrows-left-down": 0.44,
            "eyebrows-right-down": 0.44,
            "eye-left-closure": 0.28,
            "eye-right-closure": 0.28,
            "mouth-depression": 0.48,
            "mouth-compression": 0.26,
        },
        "surprised": {
            "eyebrows-left-up": 0.88,
            "eyebrows-right-up": 0.88,
            "eye-left-opened-up": 0.58,
            "eye-right-opened-up": 0.58,
            "mouth-open": 0.42,
            "mouth-eversion": 0.16,
        },
        "fear": {
            "eyebrows-left-inner-up": 0.88,
            "eyebrows-right-inner-up": 0.88,
            "eyebrows-left-up": 0.32,
            "eyebrows-right-up": 0.32,
            "eye-left-opened-up": 0.70,
            "eye-right-opened-up": 0.70,
            "mouth-open": 0.32,
            "mouth-retraction": 0.36,
            "neck-platysma": 0.28,
        },
    }
    expr_weights = dict(EXPRESSION_PRESETS.get(expr_name, {}))
    for k, v in expr_units_custom.items():
        expr_weights[str(k)] = float(v)
    applied_expr_count = 0
    if expr_weights and abs(expr_intensity) > 1e-4:
        try:
            try:
                from bl_ext.blender_org.mpfb.services.targetservice import TargetService
                from bl_ext.blender_org.mpfb.services.locationservice import LocationService
            except ImportError:
                from mpfb.services.targetservice import TargetService
                from mpfb.services.locationservice import LocationService
            # Pick race unit folder matching phenotype
            r_dict = phenotype["race"]
            race_folder = max(r_dict, key=lambda k: r_dict[k]) if r_dict else "caucasian"
            t_root = Path(LocationService.get_mpfb_data("targets")) / "expression" / "units" / race_folder
            if not t_root.is_dir():
                t_root = Path(LocationService.get_mpfb_data("targets")) / "expression" / "units" / "caucasian"
            for unit_name, w in expr_weights.items():
                val = max(0.0, min(1.0, float(w) * expr_intensity))
                if val < 1e-4:
                    continue
                t_file = t_root / f"{unit_name}.target.gz"
                if not t_file.is_file():
                    t_file = t_root / f"{unit_name}.target"
                if t_file.is_file():
                    TargetService.load_target(basemesh, str(t_file), weight=val, name=f"__rozz_expr_{unit_name}")
                    applied_expr_count += 1
            if applied_expr_count > 0:
                bpy.context.view_layer.update()
                # Refit eyebrows, eyelashes, eyes, teeth & clothes onto the morphed face!
                HumanService.refit(basemesh)
                print(f"[mpfb2] Applied expression='{expr_name}' ({applied_expr_count} FACS targets, race={race_folder})", file=sys.stderr)
        except Exception as exc:
            print(f"[mpfb2] FACS expression warning: {exc}", file=sys.stderr)

    # Optionally override eye texture color (e.g. "brown.mhmat", "blue.mhmat", "green.mhmat").
    eye_mhmat = cfg.get("eye_mhmat", "")
    if eye_mhmat:
        try:
            from bl_ext.blender_org.mpfb.services.assetservice import AssetService
            from bl_ext.blender_org.mpfb.services.objectservice import ObjectService
            from bl_ext.blender_org.mpfb.services.materialservice import MaterialService
            eyes_obj = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Eyes")
            eye_path = AssetService.find_asset_absolute_path(eye_mhmat, "eyes")
            if eyes_obj and eye_path:
                MaterialService.delete_all_materials(eyes_obj, also_destroy_groups=True)
                from bl_ext.blender_org.mpfb.entities.material.mhmaterial import MhMaterial
                from bl_ext.blender_org.mpfb.entities.nodemodel.v2.materials.nodewrappergameengine import NodeWrapperGameEngine
                mat = MaterialService.create_empty_material("RozzEyes", eyes_obj)
                mh = MhMaterial()
                mh.populate_from_mhmat(eye_path)
                NodeWrapperGameEngine.create_instance(mat.node_tree, mhmat=mh)
        except Exception as exc:
            print(f"[mpfb2] warning applying eye_mhmat: {exc}", file=sys.stderr)

    # Ensure a clean Principled BSDF skin material exists even when no external
    # MakeSkin asset pack is installed yet (so RozzModeling can tattoo/decal it immediately!).
    if not basemesh.data.materials:
        mat = bpy.data.materials.new(name="RozzSkin")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            skin_tone = cfg.get("skin_tone", [0.76, 0.56, 0.45, 1.0])
            bsdf.inputs["Base Color"].default_value = tuple(float(c) for c in skin_tone[:4])
            bsdf.inputs["Roughness"].default_value = 0.50
        basemesh.data.materials.append(mat)

    # Ensure skin material has baked tattoos if requested.
    tattoos = cfg.get("tattoos") or []
    if tattoos and basemesh.data.materials:
        for mat in basemesh.data.materials:
            if not mat or not mat.use_nodes:
                continue
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image and node.image.filepath:
                    src = bpy.path.abspath(node.image.filepath)
                    if os.path.isfile(src) and ("diffuse" in src.lower() or "albedo" in src.lower() or "skin" in src.lower()):
                        baked = str(out_glb.with_suffix(".skin_tattoo.png"))
                        result_path = composite_tattoo_on_image(src, tattoos, baked)
                        if result_path != src and os.path.isfile(result_path):
                            img = bpy.data.images.load(result_path, check_existing=False)
                            try:
                                img.pack()
                            except Exception:
                                pass
                            node.image = img
                        break

    # Bake MPFB2 phenotype shape keys into the base mesh BEFORE exporting so
    # base body POSITION matches fitted eyes, brows, lashes, teeth, hair, and
    # clothes to exact sub-millimeter precision (instead of exporting un-morphed Basis!).
    if basemesh.data.shape_keys and len(basemesh.data.shape_keys.key_blocks) > 1:
        try:
            bpy.context.view_layer.objects.active = basemesh
            # Mix all current active shape keys (gender, age, height, weight, muscle, race...)
            baked_key = basemesh.shape_key_add(name="__RozzBaked", from_mix=True)
            for kb in list(basemesh.data.shape_keys.key_blocks):
                if kb.name != "__RozzBaked":
                    basemesh.shape_key_remove(kb)
            basemesh.shape_key_remove(baked_key)
        except Exception as exc:
            print(f"[mpfb2] warning baking shape keys: {exc}", file=sys.stderr)

    # Remove MakeHuman helper proxy geometry AND body vertices hidden beneath
    # fitted clothes (MPFB2 adds MASK modifiers for `body` + each garment's
    # `delete` vertex group — removing those faces eliminates ALL skin poke-through!).
    mask_mods = [m for m in list(basemesh.modifiers) if m.type == "MASK"]
    if mask_mods:
        try:
            import bmesh
            bpy.context.view_layer.objects.active = basemesh
            bm = bmesh.new()
            bm.from_mesh(basemesh.data)
            deform = bm.verts.layers.deform.active
            if deform is not None:
                # Start keeping vertices in "body" group (or all if absent).
                keep_body = basemesh.vertex_groups.get("body")
                hide_groups = []
                for m in mask_mods:
                    if m.vertex_group and m.vertex_group != "body":
                        vg = basemesh.vertex_groups.get(m.vertex_group)
                        if vg is not None:
                            hide_groups.append((vg.index, bool(m.invert_vertex_group)))
                to_del = []
                for v in bm.verts:
                    d = v[deform]
                    drop = False
                    if keep_body is not None:
                        if keep_body.index not in d or d[keep_body.index] < 0.01:
                            drop = True
                    if not drop:
                        for gi, inv in hide_groups:
                            in_g = (gi in d and d[gi] >= 0.5)
                            # MASK hides vertices where condition is False:
                            #   normal (inv=False): keeps vertices IN group -> hide NOT in group
                            #   inverted (inv=True): keeps vertices NOT in group -> hide IN group
                            if (in_g if inv else not in_g):
                                drop = True
                                break
                    if drop:
                        to_del.append(v)
                if to_del:
                    bmesh.ops.delete(bm, geom=to_del, context="VERTS")
                bm.to_mesh(basemesh.data)
                bm.free()
                basemesh.data.update()
            for m in mask_mods:
                basemesh.modifiers.remove(m)
        except Exception as exc:
            print(f"[mpfb2] warning stripping helpers/masks: {exc}", file=sys.stderr)

    # Optionally cap oversized textures (e.g. 4096px cloth normal maps) so the
    # exported GLB stays fast and well inside real-time 4K engine budgets.
    max_tex = int(cfg.get("max_texture_size", 2048))
    if max_tex > 0:
        for img in bpy.data.images:
            w, h = img.size[0], img.size[1]
            if w > max_tex or h > max_tex:
                scale_f = max_tex / float(max(w, h))
                nw = max(1, int(round(w * scale_f)))
                nh = max(1, int(round(h * scale_f)))
                try:
                    img.scale(nw, nh)
                    img.pack()
                except Exception as exc:
                    print(f"[mpfb2] warning scaling image {img.name}: {exc}", file=sys.stderr)

    # Tune Principled BSDF roughness & specular so skin & cotton clothing look
    # natural/photographic under HDRI sun lighting instead of glossy plastic.
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not obj.data.materials:
            continue
        nm = obj.name.lower()
        is_cloth = any(k in nm for k in ("suit", "shirt", "pant", "dress", "skirt", "coat", "jean", "jacket", "tshirt", "shoe"))
        is_skin = (obj == basemesh)
        is_eyes = any(k in nm for k in ("low-poly", "high-poly", "eye")) and "brow" not in nm and "lash" not in nm
        is_hair = any(k in nm for k in ("hair", "bob", "ponytail", "braid", "long0", "short0", "afro", "eyebrow", "eyelash"))
        is_brows_lashes = "eyebrow" in nm or "eyelash" in nm
        for mat in obj.data.materials:
            if not mat or not mat.use_nodes:
                continue
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            spec_inp = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
            rough_inp = bsdf.inputs.get("Roughness")
            if is_eyes:
                if rough_inp is not None:
                    for lnk in list(rough_inp.links):
                        mat.node_tree.links.remove(lnk)
                    rough_inp.default_value = 0.035
                if spec_inp is not None and not spec_inp.is_linked:
                    spec_inp.default_value = 0.90
                coat_inp = bsdf.inputs.get("Coat Weight")
                if coat_inp is not None:
                    coat_inp.default_value = 1.0
            elif is_cloth:
                if rough_inp is not None and not rough_inp.is_linked:
                    rough_inp.default_value = max(float(rough_inp.default_value), 0.86)
                elif rough_inp is not None and rough_inp.is_linked:
                    # Drop linked glossy roughness map on cotton garments so fabric stays velvety matte
                    for lnk in list(rough_inp.links):
                        mat.node_tree.links.remove(lnk)
                    rough_inp.default_value = 0.86
                if spec_inp is not None and not spec_inp.is_linked:
                    spec_inp.default_value = 0.18
                # Optional procedural CC0 herringbone wool / weave upgrade on flat skirt panels
                # (turns flat olive `female_elegantsuit01` skirt into tailored charcoal-slate wool).
                if bool(cfg.get("enhance_cloth", True)) and "female_elegantsuit01" in nm:
                    try:
                        import numpy as np
                        bc_inp = bsdf.inputs.get("Base Color")
                        nm_inp = bsdf.inputs.get("Normal")
                        if bc_inp and bc_inp.is_linked:
                            src = bc_inp.links[0].from_node
                            if src.type == "TEX_IMAGE" and src.image and src.image.size[0] >= 256:
                                img_c = src.image
                                cw, ch = img_c.size[0], img_c.size[1]
                                buf = np.array(img_c.pixels[:], dtype=np.float32).reshape((ch, cw, 4))
                                # Blender pixels are bottom-to-top: top half of image = high y index (0.49..0.88)
                                yy, xx = np.meshgrid(np.linspace(0, 1, ch, endpoint=False), np.linspace(0, 1, cw, endpoint=False), indexing="ij")
                                skirt_mask = (yy > 0.47) & (yy < 0.88) & (xx > 0.01) & (xx < 0.795)
                                # Tailored diagonal herringbone wool weave + subtle vertical drape folds
                                herring = (np.sin((xx * 185.0 + yy * 185.0) * np.pi) * 0.5 + 0.5) * 0.5 + (np.sin((xx * 185.0 - yy * 185.0) * np.pi) * 0.5 + 0.5) * 0.5
                                stripe_dir = np.where(((np.floor(xx * 38.0)).astype(np.int32) % 2) == 0, xx * 210.0 + yy * 210.0, xx * 210.0 - yy * 210.0)
                                twill = np.sin(stripe_dir) * 0.5 + 0.5
                                drape = np.sin(xx * 28.0 + 0.4 * np.sin(yy * 9.0)) * 0.5 + 0.5
                                weave = 0.84 + 0.16 * (twill * 0.65 + herring * 0.35)
                                fold_ao = 0.90 + 0.12 * drape
                                # Subtle stitched hem line near bottom edge of skirt UV
                                hem = np.exp(-((yy - 0.498) / 0.004) ** 2) * 0.22
                                # Convert olive to rich charcoal-slate wool matching crimson-striped blouse
                                target_r = 0.092 * weave * fold_ao + hem * 0.06
                                target_g = 0.096 * weave * fold_ao + hem * 0.055
                                target_b = 0.112 * weave * fold_ao + hem * 0.065
                                buf[:, :, 0] = np.where(skirt_mask, np.clip(target_r, 0.0, 1.0), buf[:, :, 0])
                                buf[:, :, 1] = np.where(skirt_mask, np.clip(target_g, 0.0, 1.0), buf[:, :, 1])
                                buf[:, :, 2] = np.where(skirt_mask, np.clip(target_b, 0.0, 1.0), buf[:, :, 2])
                                c_img = bpy.data.images.new(name="__RozzSuitAlbedo", width=cw, height=ch, alpha=True)
                                c_img.pixels.foreach_set(buf.ravel())
                                c_path = str(out_glb.with_suffix(".suit_albedo.png"))
                                c_img.filepath_raw = c_path
                                c_img.file_format = "PNG"
                                c_img.save()
                                c_loaded = bpy.data.images.load(c_path, check_existing=False)
                                c_loaded.pack()
                                src.image = c_loaded
                        # Also add subtle twill + vertical fold normal relief on the skirt region
                        if nm_inp and nm_inp.is_linked:
                            nm_node = nm_inp.links[0].from_node
                            if nm_node.type == "NORMAL_MAP" and nm_node.inputs["Color"].is_linked:
                                nsrc = nm_node.inputs["Color"].links[0].from_node
                                if nsrc.type == "TEX_IMAGE" and nsrc.image and nsrc.image.size[0] >= 256:
                                    nimg = nsrc.image
                                    nw, nh = nimg.size[0], nimg.size[1]
                                    nbuf = np.array(nimg.pixels[:], dtype=np.float32).reshape((nh, nw, 4))
                                    yy, xx = np.meshgrid(np.linspace(0, 1, nh, endpoint=False), np.linspace(0, 1, nw, endpoint=False), indexing="ij")
                                    sm = (yy > 0.47) & (yy < 0.88) & (xx > 0.01) & (xx < 0.795)
                                    sd = np.where(((np.floor(xx * 38.0)).astype(np.int32) % 2) == 0, xx * 210.0 + yy * 210.0, xx * 210.0 - yy * 210.0)
                                    h_cloth = np.sin(sd) * 0.14 + np.sin(xx * 28.0 + 0.4 * np.sin(yy * 9.0)) * 0.28 + np.exp(-((yy - 0.498) / 0.004) ** 2) * 0.35
                                    dx = (np.roll(h_cloth, -1, axis=1) - np.roll(h_cloth, 1, axis=1)) * 0.85
                                    dy = (np.roll(h_cloth, -1, axis=0) - np.roll(h_cloth, 1, axis=0)) * 0.85
                                    ln = np.sqrt(dx * dx + dy * dy + 1.0)
                                    nbuf[:, :, 0] = np.where(sm, np.clip((-dx / ln) * 0.5 + 0.5, 0.0, 1.0), nbuf[:, :, 0])
                                    nbuf[:, :, 1] = np.where(sm, np.clip((-dy / ln) * 0.5 + 0.5, 0.0, 1.0), nbuf[:, :, 1])
                                    nbuf[:, :, 2] = np.where(sm, np.clip((1.0 / ln) * 0.5 + 0.5, 0.72, 1.0), nbuf[:, :, 2])
                                    n_out = bpy.data.images.new(name="__RozzSuitNormal", width=nw, height=nh, alpha=False)
                                    n_out.colorspace_settings.name = "Non-Color"
                                    n_out.pixels.foreach_set(nbuf.ravel())
                                    n_path = str(out_glb.with_suffix(".suit_normal.png"))
                                    n_out.filepath_raw = n_path
                                    n_out.file_format = "PNG"
                                    n_out.save()
                                    n_loaded = bpy.data.images.load(n_path, check_existing=False)
                                    n_loaded.colorspace_settings.name = "Non-Color"
                                    n_loaded.pack()
                                    nsrc.image = n_loaded
                    except Exception as exc:
                        print(f"[mpfb2] enhance_cloth warning: {exc}", file=sys.stderr)
            elif is_skin:
                if rough_inp is not None and not rough_inp.is_linked:
                    rough_inp.default_value = max(float(rough_inp.default_value), 0.62)
                elif rough_inp is not None and rough_inp.is_linked:
                    for lnk in list(rough_inp.links):
                        mat.node_tree.links.remove(lnk)
                    rough_inp.default_value = 0.62
                if spec_inp is not None and not spec_inp.is_linked:
                    spec_inp.default_value = 0.34
            elif is_hair:
                if rough_inp is not None:
                    for lnk in list(rough_inp.links):
                        mat.node_tree.links.remove(lnk)
                    # 0.54 activates RozzModeling's dual-lobe Kajiya-Kay hair strand sheen!
                    rough_inp.default_value = 0.54
                hair_tint = cfg.get("hair_tint")
                if hair_tint and len(hair_tint) >= 3 and not is_brows_lashes:
                    bc = bsdf.inputs.get("Base Color")
                    if bc is not None:
                        tr, tg, tb = float(hair_tint[0]), float(hair_tint[1]), float(hair_tint[2])
                        for lnk in list(bc.links):
                            if lnk.from_node.type == "TEX_IMAGE" and lnk.from_node.image:
                                try:
                                    img = lnk.from_node.image
                                    w, h = img.size[0], img.size[1]
                                    if w > 0 and h > 0:
                                        px = list(img.pixels[:])
                                        for i in range(0, len(px), 4):
                                            px[i] = max(0.0, min(1.0, px[i] * tr))
                                            px[i+1] = max(0.0, min(1.0, px[i+1] * tg))
                                            px[i+2] = max(0.0, min(1.0, px[i+2] * tb))
                                            # Remove stray faint alpha flecks that create smudges on skin close-ups
                                            if px[i+3] < 0.18:
                                                px[i+3] = 0.0
                                        new_img = bpy.data.images.new(name=f"{img.name}_tinted", width=w, height=h, alpha=True)
                                        new_img.pixels[:] = px
                                        out_png = str(out_glb.with_suffix(".hair_tint.png"))
                                        new_img.filepath_raw = out_png
                                        new_img.file_format = "PNG"
                                        new_img.save()
                                        loaded = bpy.data.images.load(out_png, check_existing=False)
                                        loaded.pack()
                                        lnk.from_node.image = loaded
                                except Exception as exc:
                                    print(f"[mpfb2] hair_tint warning: {exc}", file=sys.stderr)
                        if not bc.is_linked:
                            bc.default_value = (tr, tg, tb, 1.0)

    # Subtle fallback smile lift ONLY if no real FACS expression targets were applied.
    if applied_expr_count == 0 and expr_name in ("warm", "smile"):
        try:
            lift = 0.0040 if expr_name == "warm" else 0.0082
            zs = [v.co.z for v in basemesh.data.vertices]
            z_min, z_max = min(zs), max(zs)
            h_tot = max(z_max - z_min, 0.5)
            z_mouth = z_min + h_tot * 0.886
            import math
            for v in basemesh.data.vertices:
                if v.co.y < -0.04 and abs(v.co.z - z_mouth) < 0.028 and 0.010 < abs(v.co.x) < 0.042:
                    wx = math.exp(-((abs(v.co.x) - 0.026) / 0.012) ** 2)
                    wz = math.exp(-((v.co.z - z_mouth) / 0.014) ** 2)
                    v.co.z += lift * wx * wz
                    v.co.y += lift * 0.25 * wx * wz
            basemesh.data.update()
        except Exception as exc:
            print(f"[mpfb2] expression warning: {exc}", file=sys.stderr)

    # Optional relaxed standing pose (drops arms naturally out of T/A-pose using
    # bone-roll-independent world-axis rotation around the character's forward axis).
    pose_name = str(cfg.get("pose", "")).lower()
    if pose_name == "relaxed":
        arm_obj = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
        if arm_obj is not None:
            try:
                from mathutils import Matrix, Vector
                import math
                bpy.context.view_layer.objects.active = arm_obj
                bpy.ops.object.mode_set(mode="POSE")
                pbones = arm_obj.pose.bones
                def aim_bone_dir(bname: str, target_world: Vector):
                    pb = pbones.get(bname)
                    if pb is None:
                        return
                    bpy.context.view_layer.update()
                    mw = arm_obj.matrix_world
                    head_w = mw @ pb.head
                    tail_w = mw @ pb.tail
                    cur_dir = (tail_w - head_w)
                    if cur_dir.length < 1e-5:
                        return
                    cur_dir.normalize()
                    tgt = target_world.normalized()
                    rot_q = cur_dir.rotation_difference(tgt)
                    rot_m = rot_q.to_matrix().to_4x4()
                    cur_m = mw @ pb.matrix
                    new_m = Matrix.Translation(head_w) @ rot_m @ Matrix.Translation(-head_w) @ cur_m
                    pb.matrix = mw.inverted() @ new_m
                    bpy.context.view_layer.update()
                # Mathematically aim arms in world space (Blender: +Z up, -Y forward, +X character's left).
                # Zero sign guesswork across rig versions or bone rolls!
                # Check actual upperarm side from bone head x-coordinate so left/right can never invert.
                mw = arm_obj.matrix_world
                for b_up, b_lo, b_hand in [
                    ("upperarm_l", "lowerarm_l", "hand_l"),
                    ("upperarm_r", "lowerarm_r", "hand_r"),
                ]:
                    pb_u = pbones.get(b_up)
                    if pb_u is None:
                        continue
                    side_sign = 1.0 if (mw @ pb_u.head).x >= 0.0 else -1.0
                    # Natural relaxed hang: comfortably clear of torso/hips (no sleeve pinch), slight elbow bend
                    aim_bone_dir(b_up, Vector((side_sign * 0.34, -0.04, -0.94)))
                    aim_bone_dir(b_lo, Vector((side_sign * 0.28, -0.20, -0.94)))
                    aim_bone_dir(b_hand, Vector((side_sign * 0.22, -0.24, -0.95)))
                # Subtle natural head turn & tilt (split 35% neck_01 / 65% head)
                head_yaw = float(cfg.get("head_yaw_deg", 0.0))
                head_pitch = float(cfg.get("head_pitch_deg", 0.0))
                if abs(head_yaw) > 0.1 or abs(head_pitch) > 0.1:
                    for bname, frac in [("neck_01", 0.35), ("head", 0.65)]:
                        pb = pbones.get(bname)
                        if pb is None:
                            continue
                        bpy.context.view_layer.update()
                        mw = arm_obj.matrix_world
                        hw = mw @ pb.head
                        rz = Matrix.Rotation(math.radians(head_yaw * frac), 4, Vector((0.0, 0.0, 1.0)))
                        rx = Matrix.Rotation(math.radians(head_pitch * frac), 4, Vector((1.0, 0.0, 0.0)))
                        cur_m = mw @ pb.matrix
                        new_m = Matrix.Translation(hw) @ rz @ rx @ Matrix.Translation(-hw) @ cur_m
                        pb.matrix = mw.inverted() @ new_m
                        bpy.context.view_layer.update()
                bpy.ops.object.mode_set(mode="OBJECT")
                # Optionally bake posed vertices into meshes when generating a static HDR preview
                # (keeps rest armature intact if bake_pose is False for animation engines).
                if bool(cfg.get("bake_pose", True)):
                    depsgraph = bpy.context.evaluated_depsgraph_get()
                    for obj in list(bpy.context.scene.objects):
                        if obj.type != "MESH":
                            continue
                        arm_mods = [m for m in obj.modifiers if m.type == "ARMATURE"]
                        if not arm_mods:
                            continue
                        # Gently smooth linear-blend elbow/shoulder pinch before baking static preview
                        try:
                            cs = obj.modifiers.new(name="__RozzSmooth", type="CORRECTIVE_SMOOTH")
                            cs.factor = 0.60
                            cs.iterations = 6
                            cs.smooth_type = "LENGTH_WEIGHTED"
                        except Exception:
                            pass
                        eval_obj = obj.evaluated_get(depsgraph)
                        new_mesh = bpy.data.meshes.new_from_object(eval_obj)
                        old_mesh = obj.data
                        obj.data = new_mesh
                        if old_mesh.users == 0:
                            bpy.data.meshes.remove(old_mesh)
                        for m in list(obj.modifiers):
                            if m.type in ("ARMATURE", "CORRECTIVE_SMOOTH"):
                                obj.modifiers.remove(m)
            except Exception as exc:
                print(f"[mpfb2] warning applying relaxed pose: {exc}", file=sys.stderr)
                try:
                    bpy.ops.object.mode_set(mode="OBJECT")
                except Exception:
                    pass

    # Optional out-of-the-box parametric multi-layer AAA hair-card generator (100% MIT/CC0)
    # Supports: rockstar_mid, long_layered, short_messy, bob_wispy, ponytail_layered, curly_afro
    if cfg.get("hair_style_gen"):
        try:
            tools_dir = str(Path(__file__).resolve().parent)
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            import hair_card_generator
            hair_card_generator.build_layered_hair(basemesh, cfg, out_glb)
        except Exception as exc:
            print(f"[mpfb2] hair_style_gen warning: {exc}", file=sys.stderr)

    # Gently relax upper eyelids when expression doesn't already drive eyelids
    if bool(cfg.get("natural_lids", True)) and expr_name in ("neutral", "warm", "smile"):
        try:
            zs = [v.co.z for v in basemesh.data.vertices]
            z_min, z_max = min(zs), max(zs)
            h_tot = max(z_max - z_min, 0.5)
            # Approximate eye center height in MPFB2 proportions (~0.927 of body height)
            z_eye = z_min + h_tot * 0.928
            import math
            for v in basemesh.data.vertices:
                if v.co.y < -0.055 and 0.012 < abs(v.co.x) < 0.048 and 0.002 < (v.co.z - z_eye) < 0.018:
                    wx = math.exp(-((abs(v.co.x) - 0.030) / 0.014) ** 2)
                    wz = math.exp(-((v.co.z - (z_eye + 0.009)) / 0.006) ** 2)
                    v.co.z -= 0.0032 * wx * wz
            basemesh.data.update()
        except Exception as exc:
            print(f"[mpfb2] natural_lids warning: {exc}", file=sys.stderr)

    # Optional procedural seamless 512x512 dermal pore tangent-space normal map
    # (100% original CC0 numpy math, zero external files) wired straight into skin BSDF!
    if bool(cfg.get("skin_pores", True)) and basemesh.data.materials:
        try:
            import numpy as np
            res = int(cfg.get("skin_pore_res", 512))
            rng = np.random.default_rng(1337)
            # Multi-scale smooth tileable heightfield simulating fine facial pores & micro-ridges
            y_idx, x_idx = np.meshgrid(np.linspace(0, 1, res, endpoint=False), np.linspace(0, 1, res, endpoint=False), indexing="ij")
            def tile_noise(freq):
                g = rng.standard_normal((freq, freq)).astype(np.float32)
                xs = x_idx * freq
                ys = y_idx * freq
                x0 = np.floor(xs).astype(np.int32) % freq
                y0 = np.floor(ys).astype(np.int32) % freq
                x1 = (x0 + 1) % freq
                y1 = (y0 + 1) % freq
                fx = xs - np.floor(xs); fx = fx * fx * (3.0 - 2.0 * fx)
                fy = ys - np.floor(ys); fy = fy * fy * (3.0 - 2.0 * fy)
                a = g[y0, x0] * (1.0 - fx) + g[y0, x1] * fx
                b = g[y1, x0] * (1.0 - fx) + g[y1, x1] * fx
                return a * (1.0 - fy) + b * fy
            # Fine dermal pores (negative dimples) + delicate secondary micro-grain
            p_dimple = np.clip(tile_noise(96), -2.5, 2.5)
            h_map = -np.maximum(p_dimple - 0.55, 0.0) * 0.60 + tile_noise(48) * 0.22 + tile_noise(160) * 0.14
            dx = (np.roll(h_map, -1, axis=1) - np.roll(h_map, 1, axis=1)) * 0.68
            dy = (np.roll(h_map, -1, axis=0) - np.roll(h_map, 1, axis=0)) * 0.68
            nz = np.ones_like(dx)
            ln = np.sqrt(dx * dx + dy * dy + nz * nz)
            nx = np.clip((-dx / ln) * 0.5 + 0.5, 0.0, 1.0)
            ny = np.clip((-dy / ln) * 0.5 + 0.5, 0.0, 1.0)
            nz_n = np.clip((nz / ln) * 0.5 + 0.5, 0.72, 1.0)
            rgba = np.stack([nx, ny, nz_n, np.ones_like(nx)], axis=-1).astype(np.float32)
            p_img = bpy.data.images.new(name="__RozzSkinPores", width=res, height=res, alpha=False)
            p_img.colorspace_settings.name = "Non-Color"
            p_img.pixels.foreach_set(rgba.ravel())
            pore_path = str(out_glb.with_suffix(".skin_pores.png"))
            p_img.filepath_raw = pore_path
            p_img.file_format = "PNG"
            p_img.save()
            p_loaded = bpy.data.images.load(pore_path, check_existing=False)
            p_loaded.colorspace_settings.name = "Non-Color"
            p_loaded.pack()
            for mat in basemesh.data.materials:
                if not mat or not mat.use_nodes:
                    continue
                nt = mat.node_tree
                bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf is None or bsdf.inputs["Normal"].is_linked:
                    continue
                tn = nt.nodes.new("ShaderNodeTexImage")
                tn.image = p_loaded
                nm_node = nt.nodes.new("ShaderNodeNormalMap")
                nm_node.inputs["Strength"].default_value = float(cfg.get("skin_pore_strength", 0.38))
                nt.links.new(tn.outputs["Color"], nm_node.inputs["Color"])
                nt.links.new(nm_node.outputs["Normal"], bsdf.inputs["Normal"])
        except Exception as exc:
            print(f"[mpfb2] skin_pores warning: {exc}", file=sys.stderr)

    # Optional AI per-pixel face sculpting & 3D-projected PBR scars (face_spec)
    # Supports: scars (cheek_slash, brow_nick, nose_bridge, lip_cut, forehead_gash, jaw_scar),
    # freckles, stubble, blush, and raw custom_overlays PNGs (albedo_png, normal_png).
    if isinstance(cfg.get("face_spec"), dict):
        try:
            tools_dir = str(Path(__file__).resolve().parent)
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            import face_paint_and_scars
            face_paint_and_scars.apply_face_spec(basemesh, cfg, out_glb)
        except Exception as exc:
            print(f"[mpfb2] face_spec warning: {exc}", file=sys.stderr)

    # Ensure smooth shading for anatomical surfaces
    for poly in basemesh.data.polygons:
        poly.use_smooth = True

    # Scale garment meshes outward by ~2.5 mm along vertex normals as a clean
    # guard against z-fighting on low/medium-precision depth buffers.
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj != basemesh and any(k in obj.name.lower() for k in ("suit", "shirt", "pant", "dress", "skirt", "coat", "shoe")):
            try:
                import bmesh
                bm = bmesh.new()
                bm.from_mesh(obj.data)
                bm.normal_update()
                for v in bm.verts:
                    v.co += v.normal * 0.0025
                bm.to_mesh(obj.data)
                bm.free()
                obj.data.update()
            except Exception:
                pass

    # Select all mesh & armature objects cleanly without relying on operator poll context.
    for obj in bpy.context.scene.objects:
        obj.select_set(obj.type in ("MESH", "ARMATURE"))
    bpy.context.view_layer.objects.active = basemesh

    # Export clean glTF 2.0 binary (.glb) with real skeleton & weights preserved!
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_skins=True,
        export_morph=bool(cfg.get("export_morph", True)),
        export_yup=True,
        export_animations=True,
    )
    print(json.dumps({
        "ok": True,
        "out": str(out_glb),
        "bytes": out_glb.stat().st_size,
        "rig_type": cfg.get("rig_type", "game_engine"),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
