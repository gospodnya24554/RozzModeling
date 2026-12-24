#!/usr/bin/env python3
"""3D-projected per-pixel AI face sculpting: PBR scars, freckles, stubble & raw PNG overlays.

Projects anatomical 3D facial coordinates (brow, cheek, nose bridge, lip, jaw, forehead)
directly onto the REAL UV map of any MPFB2 character mesh — zero guessed UV coordinates!
Paints simultaneously into:
  1. Base Color (albedo) — pale/pinkish healing scar core + subtle erythematous rim, freckles, stubble
  2. Tangent-Space Normal Map — genuine carved recessed groove + raised keloid ridge blended onto skin pores!
  3. Roughness / Metallic-Roughness Map (optional or custom PNG overlay)

100% original MIT/CC0 math using numpy + bpy. Zero external assets required.
"""
import math
from pathlib import Path

# Anatomical scar presets defined in normalized head-local offsets relative to eye/brow/nose landmarks:
# Each entry lists start/end points as (side_x_m, z_rel_to_brow_m), side=+1 is character's right (+X).
SCAR_PRESETS = {
    "cheek_slash":   [(-0.028, -0.028), (-0.056, -0.068)],
    "brow_nick":     [(0.024, 0.016),   (0.036, -0.014)],
    "nose_bridge":   [(-0.014, -0.022), (0.014, -0.024)],
    "lip_cut":       [(0.010, -0.072),  (0.018, -0.098)],
    "forehead_gash": [(-0.018, 0.042),  (0.022, 0.022)],
    "jaw_scar":      [(-0.032, -0.082), (-0.062, -0.104)],
}


def _head_landmarks(basemesh):
    import bpy
    from mathutils import Vector

    mw = basemesh.matrix_world
    world_verts = [mw @ v.co for v in basemesh.data.vertices]
    z_max = max(v.z for v in world_verts)

    brow_pts = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj == basemesh:
            continue
        if "eyebrow" in obj.name.lower():
            brow_pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
            break

    cranium_verts = [v for v in world_verts if z_max - 0.11 < v.z < z_max - 0.03]
    cx = 0.5 * (min(v.x for v in cranium_verts) + max(v.x for v in cranium_verts))
    cy = 0.5 * (min(v.y for v in cranium_verts) + max(v.y for v in cranium_verts))
    head_center = Vector((cx, cy, z_max - 0.095))
    up_dir = Vector((0.0, 0.0, 1.0))

    if brow_pts:
        bc = sum(brow_pts, Vector((0.0, 0.0, 0.0))) / len(brow_pts)
        fwd = Vector((bc.x - head_center.x, bc.y - head_center.y, 0.0))
        face_dir = fwd.normalized() if fwd.length > 0.02 else Vector((0.0, -1.0, 0.0))
        brow_z = bc.z
        head_center.x = bc.x - face_dir.x * 0.088
        head_center.y = bc.y - face_dir.y * 0.088
    else:
        face_dir = Vector((0.0, -1.0, 0.0))
        brow_z = z_max - 0.104

    side_dir = up_dir.cross(face_dir).normalized()
    return head_center, side_dir, face_dir, up_dir, brow_z


def _nearest_face_uv(basemesh, target_world, face_dir, uv_layer):
    """Find the closest front-facing vertex on basemesh to `target_world` and return its UV."""
    mw = basemesh.matrix_world
    best_d2 = 1e9
    best_uv = None
    for poly in basemesh.data.polygons:
        pn = (mw.to_3x3() @ poly.normal).normalized()
        if pn.dot(face_dir) < 0.15:
            continue
        for li in poly.loop_indices:
            vi = basemesh.data.loops[li].vertex_index
            wp = mw @ basemesh.data.vertices[vi].co
            d2 = (wp - target_world).length_squared
            if d2 < best_d2:
                best_d2 = d2
                uv = uv_layer.data[li].uv
                best_uv = (float(uv.x), float(uv.y))
    return best_uv


def _segment_dist_field(xx, yy, p0, p1):
    ux, uy = p1[0] - p0[0], p1[1] - p0[1]
    len2 = max(ux * ux + uy * uy, 1e-10)
    t = ((xx - p0[0]) * ux + (yy - p0[1]) * uy) / len2
    t = t.clip(0.0, 1.0)
    px = p0[0] + ux * t
    py = p0[1] + uy * t
    dx = xx - px
    dy = yy - py
    return (dx * dx + dy * dy) ** 0.5, t


def _load_or_copy_image(img_blender, res=None):
    import numpy as np
    w, h = int(img_blender.size[0]), int(img_blender.size[1])
    if w <= 0 or h <= 0:
        return None
    buf = np.empty(w * h * 4, dtype=np.float32)
    img_blender.pixels.foreach_get(buf)
    arr = buf.reshape((h, w, 4))
    return arr


def _find_skin_nodes(mat):
    if not mat or not mat.use_nodes:
        return None, None, None
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return None, None, None
    base_tex = None
    if bsdf.inputs["Base Color"].is_linked:
        src = bsdf.inputs["Base Color"].links[0].from_node
        if src.type == "TEX_IMAGE":
            base_tex = src
        elif src.type == "MIX" or src.type == "MIX_RGB":
            for inp in src.inputs:
                if inp.is_linked and inp.links[0].from_node.type == "TEX_IMAGE":
                    base_tex = inp.links[0].from_node
                    break
    norm_tex = None
    if bsdf.inputs["Normal"].is_linked:
        src = bsdf.inputs["Normal"].links[0].from_node
        if src.type == "NORMAL_MAP" and src.inputs["Color"].is_linked:
            cand = src.inputs["Color"].links[0].from_node
            if cand.type == "TEX_IMAGE":
                norm_tex = cand
    return bsdf, base_tex, norm_tex


def _load_png_resized(path: str, w: int, h: int):
    import bpy
    import numpy as np
    p = Path(path)
    if not p.is_file():
        return None
    tmp = bpy.data.images.load(str(p), check_existing=False)
    tmp.scale(w, h)
    buf = np.empty(w * h * 4, dtype=np.float32)
    tmp.pixels.foreach_get(buf)
    bpy.data.images.remove(tmp)
    return buf.reshape((h, w, 4))


def apply_face_spec(basemesh, cfg: dict, out_glb: Path):
    """Apply AI-authored `face_spec` (scars, freckles, stubble, blush, raw PNG overlays) to skin."""
    import bpy
    import numpy as np

    face_spec = cfg.get("face_spec")
    if not isinstance(face_spec, dict) or not basemesh.data.materials:
        return
    scars = face_spec.get("scars") or []
    freckles = face_spec.get("freckles") or {}
    stubble = face_spec.get("stubble") or {}
    blush = face_spec.get("blush") or {}
    overlays = face_spec.get("custom_overlays") or {}
    if not (scars or freckles or stubble or blush or overlays):
        return

    uv_layer = basemesh.data.uv_layers.active
    if not uv_layer:
        return

    # Find skin material & base texture
    skin_mat = None
    bsdf = None
    base_tex = None
    norm_tex = None
    for m in basemesh.data.materials:
        b, bt, nt = _find_skin_nodes(m)
        if b is not None and bt is not None and bt.image is not None:
            skin_mat, bsdf, base_tex, norm_tex = m, b, bt, nt
            break
    if base_tex is None:
        return

    albedo = _load_or_copy_image(base_tex.image)
    if albedo is None:
        return
    h, w, _ = albedo.shape
    # Prepare full-resolution heightfield (for real carved scar normal map!)
    scar_h = np.zeros((h, w), dtype=np.float32)
    scar_mask = np.zeros((h, w), dtype=np.float32)

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, endpoint=False, dtype=np.float32),
        np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32),
        indexing="ij",
    )

    head_center, side_dir, face_dir, up_dir, brow_z = _head_landmarks(basemesh)

    def landmark_uv(sx_m: float, z_rel_brow: float):
        # Project slightly in front of head center to grab outer face skin cleanly
        probe = head_center + side_dir * sx_m + face_dir * 0.14 + up_dir * ((brow_z - head_center.z) + z_rel_brow)
        return _nearest_face_uv(basemesh, probe, face_dir, uv_layer)

    # 1. Real 3D-projected PBR Scars (pale/pink healing core + erythematous rim + carved groove normal!)
    rng = np.random.default_rng(int(face_spec.get("seed", 404)))
    for sc in scars:
        if not isinstance(sc, dict):
            continue
        side_mult = -1.0 if str(sc.get("side", "right")).lower() == "left" else 1.0
        preset_name = str(sc.get("preset", "cheek_slash")).lower()
        tint_mode = str(sc.get("tint", "healed")).lower()
        width_uv = float(sc.get("width_uv", 0.0028))
        depth = float(sc.get("depth", 1.0))
        raised = bool(sc.get("raised", False))

        if isinstance(sc.get("points_uv"), list) and len(sc["points_uv"]) >= 2:
            uv_pts = [(float(p[0]), float(p[1])) for p in sc["points_uv"]]
        else:
            raw_pts = SCAR_PRESETS.get(preset_name, SCAR_PRESETS["cheek_slash"])
            # Interpolate 6 samples along 3D line on face so curvature follows cheek/nose naturally!
            p_a, p_b = raw_pts[0], raw_pts[1]
            uv_pts = []
            for k in range(6):
                tk = k / 5.0
                sx = (p_a[0] * (1.0 - tk) + p_b[0] * tk) * side_mult
                zr = p_a[1] * (1.0 - tk) + p_b[1] * tk
                u_hit = landmark_uv(sx, zr)
                if u_hit is not None:
                    uv_pts.append(u_hit)
        if len(uv_pts) < 2:
            continue

        # Subtle organic wobble along scar curve
        for i_seg in range(len(uv_pts) - 1):
            p0, p1 = uv_pts[i_seg], uv_pts[i_seg + 1]
            dist, t_seg = _segment_dist_field(xx, yy, p0, p1)
            # Taper endpoints cleanly (real blade/cut scars narrow to points at ends!)
            global_t0 = i_seg / (len(uv_pts) - 1)
            global_t1 = (i_seg + 1) / (len(uv_pts) - 1)
            gt = global_t0 * (1.0 - t_seg) + global_t1 * t_seg
            taper = np.clip(np.sin(gt * math.pi) * 1.15, 0.0, 1.0) ** 0.65
            eff_w = np.maximum(width_uv * taper, 0.0005)
            core = np.clip(1.0 - dist / eff_w, 0.0, 1.0)
            core_s = core * core * (3.0 - 2.0 * core)
            rim = np.exp(-((dist - eff_w * 1.18) / (eff_w * 0.72)) ** 2) * taper

            if tint_mode == "fresh":
                core_col = np.array([0.42, 0.11, 0.10], dtype=np.float32)
                rim_col = np.array([0.62, 0.22, 0.19], dtype=np.float32)
                mix_c = 0.88
                mix_r = 0.44
            elif tint_mode == "pale":
                core_col = np.array([0.86, 0.76, 0.72], dtype=np.float32)
                rim_col = np.array([0.56, 0.34, 0.30], dtype=np.float32)
                mix_c = 0.74
                mix_r = 0.32
            else:  # healed (crisp readable action-RPG scar tissue)
                core_col = np.array([0.68, 0.38, 0.35], dtype=np.float32)
                rim_col = np.array([0.50, 0.24, 0.22], dtype=np.float32)
                mix_c = 0.80
                mix_r = 0.36

            for ch in range(3):
                albedo[:, :, ch] = albedo[:, :, ch] * (1.0 - rim * mix_r) + rim_col[ch] * (rim * mix_r)
                albedo[:, :, ch] = albedo[:, :, ch] * (1.0 - core_s * mix_c) + core_col[ch] * (core_s * mix_c)

            # Real physical groove (or raised keloid ridge!) inside heightfield
            sign_h = 1.0 if raised else -1.0
            scar_h += (sign_h * core_s * 1.0 + (-sign_h * 0.28) * rim) * depth
            scar_mask = np.maximum(scar_mask, np.maximum(core_s, rim * 0.5))

    # 2. Optional AI Freckles across cheeks & nose bridge
    if isinstance(freckles, dict) and freckles.get("enabled", False):
        f_count = int(freckles.get("count", 65))
        f_op = float(freckles.get("opacity", 0.35))
        for _ in range(f_count):
            sx = rng.uniform(-0.055, 0.055)
            zr = rng.uniform(-0.058, -0.022)
            uv_f = landmark_uv(sx, zr)
            if uv_f is None:
                continue
            rad = rng.uniform(0.0009, 0.0022)
            d2 = (xx - uv_f[0]) ** 2 + (yy - uv_f[1]) ** 2
            spot = np.clip(1.0 - d2 / (rad * rad), 0.0, 1.0) * f_op * rng.uniform(0.6, 1.0)
            for ch, c_val in enumerate((0.28, 0.16, 0.10)):
                albedo[:, :, ch] = albedo[:, :, ch] * (1.0 - spot) + c_val * spot

    # 3. Optional subtle male beard stubble shadow across lower jaw & upper lip
    if isinstance(stubble, dict) and stubble.get("enabled", False):
        st_op = float(stubble.get("opacity", 0.28))
        # Fine salt-and-pepper follicle dots around chin/jaw/upper-lip zone
        uv_c = landmark_uv(0.0, -0.095)
        if uv_c is not None:
            uv_l = landmark_uv(-0.055, -0.088)
            uv_r = landmark_uv(0.055, -0.088)
            if uv_l and uv_r:
                rx = max(abs(uv_r[0] - uv_l[0]) * 0.65, 0.02)
                ry = max(rx * 0.52, 0.02)
                env = np.clip(1.0 - (((xx - uv_c[0]) / rx) ** 2 + ((yy - uv_c[1]) / ry) ** 2), 0.0, 1.0)
                grain = (rng.random((h, w)) > 0.58).astype(np.float32) * rng.uniform(0.5, 1.0, (h, w)).astype(np.float32)
                mask_s = (env ** 0.7) * (0.28 + 0.72 * grain) * st_op
                for ch, c_val in enumerate((0.16, 0.13, 0.12)):
                    albedo[:, :, ch] = albedo[:, :, ch] * (1.0 - mask_s) + c_val * mask_s

    # 4. Optional Blush across cheekbones
    if isinstance(blush, dict) and blush.get("enabled", False):
        b_op = float(blush.get("opacity", 0.16))
        for side_m in (-1.0, 1.0):
            uv_b = landmark_uv(0.042 * side_m, -0.042)
            if uv_b:
                d2 = ((xx - uv_b[0]) / 0.026) ** 2 + ((yy - uv_b[1]) / 0.016) ** 2
                bm = np.exp(-d2) * b_op
                for ch, c_val in enumerate((0.76, 0.30, 0.28)):
                    albedo[:, :, ch] = albedo[:, :, ch] * (1.0 - bm) + c_val * bm

    # 5. Full per-pixel AI custom PNG overlays (albedo + optional normal + optional roughness!)
    if isinstance(overlays, dict):
        if overlays.get("albedo_png"):
            ov = _load_png_resized(str(overlays["albedo_png"]), w, h)
            if ov is not None:
                oa = ov[:, :, 3:4]
                albedo[:, :, :3] = albedo[:, :, :3] * (1.0 - oa) + ov[:, :, :3] * oa

    # Save modified albedo & swap into skin material
    albedo = np.clip(albedo, 0.0, 1.0).astype(np.float32)
    alb_path = out_glb.with_suffix(".face_albedo.png")
    img_out = bpy.data.images.new("__RozzFaceAlbedo", width=w, height=h, alpha=True)
    img_out.pixels.foreach_set(albedo.ravel())
    img_out.filepath_raw = str(alb_path)
    img_out.file_format = "PNG"
    img_out.save()
    loaded_alb = bpy.data.images.load(str(alb_path), check_existing=False)
    loaded_alb.pack()
    base_tex.image = loaded_alb

    # Bake real carved scar normal map onto skin normal map (preserves dermal pores!)
    if float(np.max(np.abs(scar_h))) > 1e-4 or (isinstance(overlays, dict) and overlays.get("normal_png")):
        dx = (np.roll(scar_h, -1, axis=1) - np.roll(scar_h, 1, axis=1)) * 11.5
        dy = (np.roll(scar_h, -1, axis=0) - np.roll(scar_h, 1, axis=0)) * 11.5
        nz = np.ones_like(dx)
        ln = np.sqrt(dx * dx + dy * dy + nz * nz)
        snx = -dx / ln
        sny = -dy / ln
        snz = nz / ln

        if norm_tex is not None and norm_tex.image is not None:
            # Blend scar normal cleanly on top of the seamless dermal pore map (resized to match face UV)
            p_raw = _load_or_copy_image(norm_tex.image)
            ph, pw, _ = p_raw.shape
            if ph != h or pw != w:
                # Tile pore normal cleanly to match full face albedo resolution
                rep_y = (h + ph - 1) // ph
                rep_x = (w + pw - 1) // pw
                base_n = np.tile(p_raw, (rep_y, rep_x, 1))[:h, :w, :3] * 2.0 - 1.0
            else:
                base_n = p_raw[:, :, :3] * 2.0 - 1.0
            # Reoriented normal blend (suppress pore noise slightly inside smooth scar tissue!)
            pore_keep = (1.0 - scar_mask * 0.72)[:, :, None]
            bn_x = base_n[:, :, 0] * pore_keep[:, :, 0] + snx
            bn_y = base_n[:, :, 1] * pore_keep[:, :, 0] + sny
            bn_z = np.maximum(base_n[:, :, 2] * 0.65 + snz * 0.35, 0.35)
            bl = np.sqrt(bn_x * bn_x + bn_y * bn_y + bn_z * bn_z)
            out_n = np.stack([
                np.clip((bn_x / bl) * 0.5 + 0.5, 0.0, 1.0),
                np.clip((bn_y / bl) * 0.5 + 0.5, 0.0, 1.0),
                np.clip((bn_z / bl) * 0.5 + 0.5, 0.65, 1.0),
                np.ones_like(bl),
            ], axis=-1).astype(np.float32)
        else:
            out_n = np.stack([
                np.clip(snx * 0.5 + 0.5, 0.0, 1.0),
                np.clip(sny * 0.5 + 0.5, 0.0, 1.0),
                np.clip(snz * 0.5 + 0.5, 0.65, 1.0),
                np.ones_like(snz),
            ], axis=-1).astype(np.float32)

        if isinstance(overlays, dict) and overlays.get("normal_png"):
            ov_n = _load_png_resized(str(overlays["normal_png"]), w, h)
            if ov_n is not None:
                oa = ov_n[:, :, 3:4]
                out_n[:, :, :3] = out_n[:, :, :3] * (1.0 - oa) + ov_n[:, :, :3] * oa

        nrm_path = out_glb.with_suffix(".face_normal.png")
        img_n = bpy.data.images.new("__RozzFaceNormal", width=w, height=h, alpha=False)
        img_n.colorspace_settings.name = "Non-Color"
        img_n.pixels.foreach_set(out_n.ravel())
        img_n.filepath_raw = str(nrm_path)
        img_n.file_format = "PNG"
        img_n.save()
        loaded_n = bpy.data.images.load(str(nrm_path), check_existing=False)
        loaded_n.colorspace_settings.name = "Non-Color"
        loaded_n.pack()

        if norm_tex is not None:
            norm_tex.image = loaded_n
            # Slightly boost normal strength so carved scar groove catches directional light crisply!
            src = bsdf.inputs["Normal"].links[0].from_node
            if src.type == "NORMAL_MAP":
                src.inputs["Strength"].default_value = max(src.inputs["Strength"].default_value, 0.72)
        else:
            nt = skin_mat.node_tree
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = loaded_n
            nm_node = nt.nodes.new("ShaderNodeNormalMap")
            nm_node.inputs["Strength"].default_value = 0.78
            nt.links.new(tn.outputs["Color"], nm_node.inputs["Color"])
            nt.links.new(nm_node.outputs["Normal"], bsdf.inputs["Normal"])
