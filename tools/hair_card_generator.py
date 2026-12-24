#!/usr/bin/env python3
"""Parametric multi-layer AAA hair-card generator for RozzModeling (100% MIT/CC0).

Key realism principles (matching real-time film/game hair-card practice):
  - Opaque-core silky 1024x1024 atlas (NO repeating barcode stripes, NO noisy specks!)
  - Soft feathered tapered tips on outer layers; dense continuous base volume inside
  - Smooth soft fiber normal map (glossy ribbon sheen, zero jagged static)
  - Real Blender BVH skull projection with natural crown lift (7-12mm off scalp!)
  - Anatomical hairline & temple wrap covering behind the ears cleanly
  - Full AI-controllable `hair_spec` DSL: parting, zones, baby_hair, hero_strands
"""
import math
from pathlib import Path

PRESETS = {
    "rockstar_mid": {
        "length": 0.27,
        "wave": 0.015,
        "wave_freq": 1.8,
        "part": 0.0,
        "card_count": 290,
        "card_width": 0.042,
        "flyaways": 48,
        "back_bias": 0.16,
        "front_theta": 1.04,
        "temple_sweep": 0.16,
        "crown_lift": 0.008,
        "ponytail": False,
        "curl_mode": False,
        "flare": 0.015,
    },
    "long_layered": {
        "length": 0.39,
        "wave": 0.016,
        "wave_freq": 1.7,
        "part": 0.0,
        "card_count": 310,
        "card_width": 0.044,
        "flyaways": 52,
        "back_bias": 0.18,
        "front_theta": 1.04,
        "temple_sweep": 0.16,
        "crown_lift": 0.009,
        "ponytail": False,
        "curl_mode": False,
        "flare": 0.016,
    },
    "short_messy": {
        "length": 0.12,
        "wave": 0.012,
        "wave_freq": 2.2,
        "part": 0.008,
        "card_count": 250,
        "card_width": 0.036,
        "flyaways": 36,
        "back_bias": 0.08,
        "front_theta": 1.06,
        "temple_sweep": 0.10,
        "crown_lift": 0.008,
        "ponytail": False,
        "curl_mode": False,
        "flare": 0.012,
    },
    "bob_wispy": {
        "length": 0.21,
        "wave": 0.011,
        "wave_freq": 1.5,
        "part": -0.010,
        "card_count": 270,
        "card_width": 0.040,
        "flyaways": 42,
        "back_bias": 0.14,
        "front_theta": 1.05,
        "temple_sweep": 0.14,
        "crown_lift": 0.008,
        "ponytail": False,
        "curl_mode": False,
        "flare": 0.014,
    },
    "ponytail_layered": {
        "length": 0.35,
        "wave": 0.014,
        "wave_freq": 1.9,
        "part": 0.0,
        "card_count": 280,
        "card_width": 0.040,
        "flyaways": 28,
        "back_bias": 0.45,
        "front_theta": 1.02,
        "temple_sweep": 0.08,
        "crown_lift": 0.005,
        "ponytail": True,
        "curl_mode": False,
        "flare": 0.006,
    },
    "curly_afro": {
        "length": 0.14,
        "wave": 0.024,
        "wave_freq": 4.4,
        "part": 0.0,
        "card_count": 320,
        "card_width": 0.042,
        "flyaways": 56,
        "back_bias": 0.04,
        "front_theta": 1.02,
        "temple_sweep": 0.10,
        "crown_lift": 0.012,
        "ponytail": False,
        "curl_mode": True,
        "flare": 0.020,
    },
}


def generate_strand_atlas(out_prefix: Path, tint=(0.12, 0.08, 0.06), res=1024):
    """Synthesize a crisp AAA multi-tonal hair-card atlas (non-saturating fiber relief!).

    Uses warped multi-frequency hair-lock ridges + individual sharp strands so
    roots, mid-lengths AND tips ALL carry silky dark-to-glint fiber definition
    (zero muddy flat painted rectangles, zero repeating barcode stripes!).
    """
    import numpy as np

    rng = np.random.default_rng(7712)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32),
        np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    t_along = 1.0 - yy  # 0.0 = root (top, v=1), 1.0 = tip (bottom, v=0)

    alpha_acc = np.zeros((res, res), dtype=np.float32)
    height_acc = np.zeros((res, res), dtype=np.float32)
    shade_acc = np.zeros((res, res), dtype=np.float32)

    # (u0, u1, n_fibers, clump_freq, tip_pinch, wav_amp, body_end, min_len, s_min, s_max)
    col_specs = [
        (0.00, 0.25, 130, 5.5, 0.22, 0.008, 0.66, 0.56, 0.022, 0.044),  # col 0: rich continuous base
        (0.25, 0.50, 115, 4.5, 0.28, 0.011, 0.52, 0.46, 0.020, 0.038),  # col 1: sculpted primary locks
        (0.50, 0.75, 92,  3.5, 0.36, 0.014, 0.34, 0.38, 0.018, 0.034),  # col 2: tapered framing wisps
        (0.75, 1.00, 62,  3.0, 0.44, 0.018, 0.00, 0.30, 0.014, 0.028),  # col 3: delicate wisps / baby hair
    ]

    for col_i, (u0, u1, n_fibers, clump_freq, tip_pinch, wav_amp, body_end, min_len, s_min, s_max) in enumerate(col_specs):
        uc = 0.5 * (u0 + u1)
        uw = (u1 - u0) * 0.5
        col_mask = (xx >= u0) & (xx < u1)
        x_local = (xx - uc) / uw

        # Gentle organic lock-flow warp across length (eliminates rigid vertical barcode!)
        warp = (
            np.sin(t_along * 2.4 + col_i * 1.7 + x_local * 1.8) * 0.075
            + np.sin(t_along * 4.8 + x_local * 3.1) * 0.028
        ) * (0.25 + 0.75 * t_along)
        xw = x_local * (1.0 + tip_pinch * (t_along ** 1.3)) + warp

        # Crisp non-saturating hair texture: macro sculpted locks + sharp micro-strands!
        macro = np.sin(xw * math.pi * clump_freq + col_i * 0.8) * 0.5 + 0.5
        macro_ridge = macro ** 0.72
        micro_a = np.sin(xw * math.pi * 29.0 + np.sin(t_along * 3.1) * 1.4) * 0.5 + 0.5
        micro_b = np.sin(xw * math.pi * 53.0 - np.cos(t_along * 2.2) * 1.8) * 0.5 + 0.5
        micro_c = np.sin(xw * math.pi * 87.0 + t_along * 1.6) * 0.5 + 0.5
        strand_tex = 0.42 * macro_ridge + 0.26 * (micro_a ** 1.4) + 0.20 * (micro_b ** 1.5) + 0.12 * micro_c

        # Continuous soft opacity backing ONLY for inner cols (0..2) so roots have zero gaps
        col_a = np.zeros((res, res), dtype=np.float32)
        if body_end > 0.05:
            bw = (0.90 if col_i == 0 else (0.80 if col_i == 1 else 0.68)) * (1.0 - tip_pinch * (t_along ** 1.3))
            bx = np.clip(1.0 - np.abs(x_local) / np.maximum(bw, 0.08), 0.0, 1.0)
            bx = bx * bx * (3.0 - 2.0 * bx)
            bv = np.clip((body_end - t_along) / 0.28, 0.0, 1.0)
            br = np.clip(t_along / 0.025, 0.0, 1.0)
            col_a = bx * bv * br * (0.96 if col_i == 0 else 0.82)

        # Carve razor-sharp feathery tapered wisps along edges and tips!
        tip_mask = np.zeros((res, res), dtype=np.float32)
        for _ in range(n_fibers):
            cx = rng.uniform(-0.82, 0.82)
            freq = rng.uniform(1.0, 2.2)
            phase = rng.uniform(0.0, math.tau)
            amp = rng.uniform(0.28, 1.0) * wav_amp / uw
            strand_len = rng.uniform(min_len, 1.0)
            root_s = rng.uniform(0.0, 0.02 if col_i < 2 else 0.08)
            s_thick = rng.uniform(s_min, s_max)
            drift = cx * (1.0 - t_along * tip_pinch) + np.sin(t_along * freq * math.pi + phase) * amp * (0.14 + 0.86 * t_along)
            dist = np.abs(x_local - drift)
            half_w = s_thick * (1.0 - 0.66 * (t_along ** 1.1))
            prof = np.clip(1.0 - dist / np.maximum(half_w, 0.005), 0.0, 1.0)
            fiber = prof * prof * (3.0 - 2.0 * prof)
            end_fade = np.clip((strand_len - t_along) / 0.20, 0.0, 1.0)
            root_fade = np.clip((t_along - root_s) / (0.03 if col_i < 2 else 0.10), 0.0, 1.0)
            tip_mask = np.maximum(tip_mask, fiber * end_fade * root_fade)

        col_a = np.maximum(col_a, tip_mask)
        edge_guard = np.clip((0.94 - np.abs(x_local)) / 0.12, 0.0, 1.0)
        col_a = col_a * edge_guard

        # Crisp fiber luminance & height ALWAYS stay high-contrast (never muddled flat!)
        col_s = 0.42 + 0.78 * strand_tex
        col_h = np.clip(strand_tex * np.clip(col_a * 1.4, 0.0, 1.0), 0.0, 1.0)

        alpha_acc = np.where(col_mask, col_a, alpha_acc)
        height_acc = np.where(col_mask, col_h, height_acc)
        shade_acc = np.where(col_mask, col_s, shade_acc)

    # Rich deep warm root-to-tip ambient occlusion
    root_ao = 0.46 + 0.54 * np.clip(t_along * 1.35 + 0.14, 0.0, 1.0)
    shaft_luma = np.clip(shade_acc * root_ao, 0.22, 1.22)
    tr, tg, tb = float(tint[0]), float(tint[1]), float(tint[2])
    r_ch = np.clip(tr * shaft_luma, 0.0, 1.0)
    g_ch = np.clip(tg * shaft_luma, 0.0, 1.0)
    b_ch = np.clip(tb * shaft_luma, 0.0, 1.0)
    a_ch = np.where(alpha_acc < 0.14, 0.0, np.clip(alpha_acc * 1.12, 0.0, 1.0))

    albedo_rgba = np.stack([r_ch, g_ch, b_ch, a_ch], axis=-1).astype(np.float32)

    # Crisp silky directional hair-strand normal map across ENTIRE length!
    dx = (np.roll(height_acc, -1, axis=1) - np.roll(height_acc, 1, axis=1)) * 2.8
    dy = (np.roll(height_acc, -1, axis=0) - np.roll(height_acc, 1, axis=0)) * 0.42
    nz = np.ones_like(dx)
    ln = np.sqrt(dx * dx + dy * dy + nz * nz)
    nx = np.clip((-dx / ln) * 0.5 + 0.5, 0.0, 1.0)
    ny = np.clip((-dy / ln) * 0.5 + 0.5, 0.0, 1.0)
    nz_n = np.clip((nz / ln) * 0.5 + 0.5, 0.76, 1.0)
    normal_rgba = np.stack([nx, ny, nz_n, np.ones_like(nx)], axis=-1).astype(np.float32)

    albedo_path = out_prefix.with_suffix(".hair_atlas.png")
    normal_path = out_prefix.with_suffix(".hair_normal.png")

    import bpy

    img_a = bpy.data.images.new("__RozzHairAtlas", width=res, height=res, alpha=True)
    img_a.pixels.foreach_set(albedo_rgba.ravel())
    img_a.filepath_raw = str(albedo_path)
    img_a.file_format = "PNG"
    img_a.save()

    img_n = bpy.data.images.new("__RozzHairNormal", width=res, height=res, alpha=False)
    img_n.colorspace_settings.name = "Non-Color"
    img_n.pixels.foreach_set(normal_rgba.ravel())
    img_n.filepath_raw = str(normal_path)
    img_n.file_format = "PNG"
    img_n.save()

    loaded_a = bpy.data.images.load(str(albedo_path), check_existing=False)
    loaded_a.pack()
    loaded_n = bpy.data.images.load(str(normal_path), check_existing=False)
    loaded_n.colorspace_settings.name = "Non-Color"
    loaded_n.pack()
    return loaded_a, loaded_n


def _smooth_polyline(pts, steps=15):
    """Uniform Catmull-Rom spline resampling for liquid-smooth zero-kink hair cards."""
    if len(pts) < 3:
        return list(pts)
    ext = [pts[0] + (pts[0] - pts[1])] + list(pts) + [pts[-1] + (pts[-1] - pts[-2])]
    out = []
    n_seg = len(pts) - 1
    for i in range(steps + 1):
        u = (i / steps) * n_seg
        seg = min(int(u), n_seg - 1)
        t = u - seg
        t2 = t * t
        t3 = t2 * t
        p0, p1, p2, p3 = ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3]
        p = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(p)
    return out


def _detect_head_frame(basemesh):
    """Compute exact pose-aware head center, brow elevation, and (side, forward, up) basis."""
    import bpy
    from mathutils import Vector

    mw = basemesh.matrix_world
    world_verts = [mw @ v.co for v in basemesh.data.vertices]
    z_max = max(v.z for v in world_verts)

    brow_pts = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj == basemesh:
            continue
        lname = obj.name.lower()
        if "eyebrow" in lname or "low-poly" in lname or "eye" in lname:
            if "eyelash" in lname:
                continue
            omw = obj.matrix_world
            pts = [omw @ v.co for v in obj.data.vertices]
            if pts:
                brow_pts.extend(pts)
                if "eyebrow" in lname:
                    brow_pts = pts
                    break

    cranium_verts = [v for v in world_verts if z_max - 0.105 < v.z < z_max - 0.035]
    if not cranium_verts:
        cranium_verts = [v for v in world_verts if v.z > z_max - 0.20]
    cx = 0.5 * (min(v.x for v in cranium_verts) + max(v.x for v in cranium_verts))
    cy = 0.5 * (min(v.y for v in cranium_verts) + max(v.y for v in cranium_verts))
    head_center = Vector((cx, cy, z_max - 0.095))

    up_dir = Vector((0.0, 0.0, 1.0))
    if brow_pts:
        brow_center = sum(brow_pts, Vector((0.0, 0.0, 0.0))) / len(brow_pts)
        fwd_raw = Vector((brow_center.x - head_center.x, brow_center.y - head_center.y, 0.0))
        face_dir = fwd_raw.normalized() if fwd_raw.length > 0.02 else Vector((0.0, -1.0, 0.0))
        brow_z = brow_center.z
        head_center.x = brow_center.x - face_dir.x * 0.088
        head_center.y = brow_center.y - face_dir.y * 0.088
    else:
        face_dir = Vector((0.0, -1.0, 0.0))
        brow_z = z_max - 0.104

    side_dir = up_dir.cross(face_dir).normalized()
    local_top = [v.z for v in world_verts if math.hypot(v.x - head_center.x, v.y - head_center.y) < 0.09]
    if local_top:
        z_max = max(local_top)
        head_center.z = z_max - 0.095

    return head_center, side_dir, face_dir, up_dir, z_max, brow_z


def _build_head_bvh(basemesh, head_center, z_max):
    """Build world-space BVHTree of head, neck & upper shoulders."""
    import bmesh
    from mathutils.bvhtree import BVHTree

    bm = bmesh.new()
    bm.from_mesh(basemesh.data)
    bm.transform(basemesh.matrix_world)
    to_del = [
        v for v in bm.verts
        if v.co.z < z_max - 0.56 or math.hypot(v.co.x - head_center.x, v.co.y - head_center.y) > 0.30
    ]
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="VERTS")
    bm.normal_update()
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def _hairline_theta_max(phi: float, front_theta: float = 1.04, side_theta: float = 1.56, nape_theta: float = 2.02) -> float:
    """Smooth anatomical hairline polar angle (phi=0: right, pi/2: front, pi: left, 3pi/2: nape)."""
    s = math.sin(phi)
    front_w = max(0.0, s) ** 1.35
    back_w = max(0.0, -s) ** 1.10
    return side_theta * (1.0 - front_w - back_w) + front_theta * front_w + nape_theta * back_w


def _ray_skull(bvh, head_center, d_world, fallback_r=0.095):
    origin = head_center + d_world * 0.24
    hit, normal, _idx, _dist = bvh.ray_cast(origin, -d_world, 0.24)
    if hit is not None and (hit - head_center).length > 0.055:
        if normal.dot(d_world) < 0.0:
            normal = -normal
        return hit, normal.normalized()
    return head_center + d_world * fallback_r, d_world.normalized()


def _dir_from_angles(theta, phi, side_dir, face_dir, up_dir):
    st = math.sin(theta)
    return (
        side_dir * (st * math.cos(phi))
        + face_dir * (st * math.sin(phi))
        + up_dir * math.cos(theta)
    ).normalized()


def _build_scalp_cap(bvh, head_center, side_dir, face_dir, up_dir, front_theta, side_theta, nape_theta, tint, parent=None):
    """Build recessed inner root-shadow ScalpCap tucked cleanly underneath all hair cards."""
    import bpy
    import bmesh

    bm = bmesh.new()
    rings = 11
    segs = 36
    grid = []
    theta_min = 0.08
    for r_i in range(rings + 1):
        frac = r_i / rings
        row = []
        for s_i in range(segs):
            phi = (s_i / segs) * math.tau
            t_max = _hairline_theta_max(phi, front_theta=front_theta, side_theta=side_theta, nape_theta=nape_theta)
            theta = theta_min + frac * (t_max - theta_min)
            d_w = _dir_from_angles(theta, phi, side_dir, face_dir, up_dir)
            hit, nrm = _ray_skull(bvh, head_center, d_w)
            row.append(bm.verts.new(hit + nrm * 0.0014))
        grid.append(row)

    pole_hit, pole_n = _ray_skull(bvh, head_center, up_dir)
    pole = bm.verts.new(pole_hit + pole_n * 0.0014)
    for s_i in range(segs):
        s1 = (s_i + 1) % segs
        try:
            f = bm.faces.new((pole, grid[0][s_i], grid[0][s1]))
            f.smooth = True
        except ValueError:
            pass
    for r_i in range(rings):
        for s_i in range(segs):
            s1 = (s_i + 1) % segs
            try:
                f = bm.faces.new((grid[r_i][s_i], grid[r_i + 1][s_i], grid[r_i + 1][s1], grid[r_i][s1]))
                f.smooth = True
            except ValueError:
                pass

    bm.normal_update()
    for f in bm.faces:
        if f.normal.dot(f.calc_center_median() - head_center) < 0.0:
            f.normal_flip()

    mesh = bpy.data.meshes.new("__RozzScalpCapMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("ScalpCap", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent
    mat = bpy.data.materials.new("__RozzScalpCapMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (tint[0] * 0.24, tint[1] * 0.24, tint[2] * 0.24, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.94
    obj.data.materials.append(mat)
    return obj


def _build_card_mesh(bm, uv_layer, pts, widths, col_idx, twists, head_center, side_dir, face_dir):
    from mathutils import Vector

    n = len(pts)
    if n < 2:
        return
    u0 = col_idx * 0.25 + 0.005
    u1 = (col_idx + 1) * 0.25 - 0.005
    um = 0.5 * (u0 + u1)
    rows = []
    for i in range(n):
        p = pts[i]
        w = widths[i]
        t_frac = i / (n - 1)
        if i == 0:
            tang = pts[1] - p
        elif i == n - 1:
            tang = p - pts[i - 1]
        else:
            tang = pts[i + 1] - pts[i - 1]
        tang = tang.normalized() if tang.length > 1e-6 else Vector((0.0, 0.0, -1.0))

        rel = p - head_center
        ref = rel.normalized() if rel.length > 1e-4 else face_dir.copy()
        side = tang.cross(ref)
        side = side.normalized() if side.length > 1e-4 else side_dir.copy()
        out_n = side.cross(tang).normalized()
        if out_n.dot(ref) < 0.0:
            side = -side
            out_n = -out_n
        if twists is not None:
            tw = twists[i]
            ct, st = math.cos(tw), math.sin(tw)
            side, out_n = side * ct + out_n * st, -side * st + out_n * ct
        camber = w * 0.16 * math.sin(t_frac * math.pi * 0.85 + 0.15)
        vl = bm.verts.new(p - side * (w * 0.5) - out_n * camber)
        vm = bm.verts.new(p + out_n * (camber * 0.5))
        vr = bm.verts.new(p + side * (w * 0.5) - out_n * camber)
        rows.append((vl, vm, vr, 1.0 - t_frac))

    for i in range(n - 1):
        l0, m0, r0, v0 = rows[i]
        l1, m1, r1, v1 = rows[i + 1]
        for verts, uvs in [
            ((l0, m0, m1, l1), ((u0, v0), (um, v0), (um, v1), (u0, v1))),
            ((m0, r0, r1, m1), ((um, v0), (u1, v0), (u1, v1), (um, v1))),
        ]:
            try:
                f = bm.faces.new(verts)
                f.smooth = True
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass


def _classify_zone(phi: float, theta: float, t_max: float) -> str:
    c, s = math.cos(phi), math.sin(phi)
    if theta < 0.42:
        return "crown"
    if s > 0.55:
        if theta > t_max * 0.68:
            return "bangs"
        return "right_temple" if c >= 0.0 else "left_temple"
    if s > -0.25:
        if theta > t_max * 0.72:
            return "right_cheek" if c >= 0.0 else "left_cheek"
        return "right_temple" if c >= 0.0 else "left_temple"
    return "nape"


_HERO_ANCHORS = {
    "forehead_center": (0.94, math.pi * 0.5),
    "forehead_right":  (0.98, math.pi * 0.5 - 0.32),
    "forehead_left":   (0.98, math.pi * 0.5 + 0.32),
    "right_temple":    (1.08, math.pi * 0.5 - 0.68),
    "left_temple":     (1.08, math.pi * 0.5 + 0.68),
    "right_cheek":     (1.24, math.pi * 0.5 - 1.05),
    "left_cheek":      (1.24, math.pi * 0.5 + 1.05),
    "crown":           (0.24, math.pi * 0.5),
    "nape":            (1.62, math.pi * 1.5),
}


def build_layered_hair(basemesh, cfg: dict, out_prefix: Path):
    """Generate recessed ScalpCap + silky volumetric hair cards + AI hair_spec DSL."""
    import random
    import bpy
    import bmesh
    from mathutils import Vector

    style_name = str(cfg.get("hair_style_gen", "rockstar_mid")).lower()
    preset = dict(PRESETS.get(style_name, PRESETS["rockstar_mid"]))
    for k in ("length", "wave", "wave_freq", "part", "card_count", "card_width", "flyaways", "flare"):
        if k in cfg:
            preset[k] = cfg[k]

    hair_spec = cfg.get("hair_spec") if isinstance(cfg.get("hair_spec"), dict) else {}
    part_cfg = hair_spec.get("parting") if isinstance(hair_spec.get("parting"), dict) else {}
    zones_cfg = hair_spec.get("zones") if isinstance(hair_spec.get("zones"), dict) else {}
    baby_cfg = hair_spec.get("baby_hair") if isinstance(hair_spec.get("baby_hair"), dict) else {}
    hero_specs = hair_spec.get("hero_strands") if isinstance(hair_spec.get("hero_strands"), list) else []

    tint = cfg.get("hair_tint") or [0.12, 0.08, 0.06]
    head_center, side_dir, face_dir, up_dir, z_max, brow_z = _detect_head_frame(basemesh)
    bvh = _build_head_bvh(basemesh, head_center, z_max)
    parent = basemesh.parent if basemesh.parent else None

    front_theta = float(preset.get("front_theta", 1.04))
    is_ponytail = bool(preset.get("ponytail", False))
    is_curly = bool(preset.get("curl_mode", False))

    # Tuck ScalpCap strictly INSIDE hair roots on ALL styles (zero exposed swimming-cap rim!)
    _build_scalp_cap(
        bvh, head_center, side_dir, face_dir, up_dir,
        front_theta=front_theta - 0.14,
        side_theta=1.32 if is_ponytail else 1.44,
        nape_theta=1.84 if is_ponytail else 1.94,
        tint=tint, parent=parent,
    )

    img_a, img_n = generate_strand_atlas(out_prefix, tint=tint, res=int(cfg.get("hair_atlas_res", 1024)))
    rng = random.Random(int(cfg.get("hair_seed", 2077)))
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    part_x = float(part_cfg.get("offset", preset["part"]))
    part_zigzag = float(part_cfg.get("zigzag", 0.0))
    crown_lift = float(part_cfg.get("root_lift", preset.get("crown_lift", 0.008)))
    length = float(preset["length"])
    wave_amp = float(preset["wave"])
    wave_freq = float(preset["wave_freq"])
    base_w = float(preset["card_width"])
    flare_amp = float(preset["flare"])
    back_bias = float(preset["back_bias"])
    temple_sweep = float(preset.get("temple_sweep", 0.14))

    hairline_z = brow_z + 0.032

    def push_outside_head_and_eyes(p: Vector, side_sign: float, min_clear: float, apply_corridor: bool = True) -> Vector:
        if apply_corridor:
            rel = p - head_center
            s_coord = rel.dot(side_dir)
            f_coord = rel.dot(face_dir)
            if p.z < hairline_z and f_coord > 0.012:
                ramp = min(max((hairline_z - p.z) / 0.036, 0.0), 1.0)
                ramp = math.sqrt(ramp)
                eye_clear = 0.068 if abs(part_x) > 0.004 else 0.060
                corridor = ramp * eye_clear
                if abs(s_coord - part_x) < corridor:
                    target_s = part_x + side_sign * corridor
                    p = p + side_dir * (target_s - s_coord)

        loc, nrm, _idx, dist = bvh.find_nearest(p, 0.08)
        if loc is not None:
            to_p = p - loc
            if to_p.dot(nrm) < min_clear:
                p = loc + nrm * min_clear
            elif dist < min_clear:
                p = loc + to_p.normalized() * min_clear if to_p.length > 1e-5 else loc + nrm * min_clear
        return p

    def emit_lock(tier: int, theta: float, phi: float, lock_len: float, w_scale: float, col_idx: int, zone_ov: dict = None):
        t_max_here = _hairline_theta_max(phi, front_theta=front_theta)
        z_name = _classify_zone(phi, theta, t_max_here)
        zc = zone_ov if zone_ov is not None else zones_cfg.get(z_name, {})
        if isinstance(zc, dict) and zc.get("enabled") is False:
            return
        z_len_m = float(zc.get("length_mult", 1.0)) if isinstance(zc, dict) else 1.0
        z_wave_m = float(zc.get("wave_mult", 1.0)) if isinstance(zc, dict) else 1.0
        z_tuck = bool(zc.get("tuck_behind_ear", False)) if isinstance(zc, dict) else False
        z_sweep_ov = zc.get("sweep") if isinstance(zc, dict) else None
        lock_len *= z_len_m

        # Natural volumetric lift off crown & sides (NOT plastered flat like a wet wig!)
        lift_curve = crown_lift * math.cos(min(theta, 1.35))
        shell_off = 0.0025 + tier * 0.0040 + max(lift_curve, 0.0) * (0.45 + 0.55 * (tier > 0)) + rng.uniform(0.0, 0.002)
        d_w = _dir_from_angles(theta, phi, side_dir, face_dir, up_dir)
        hit, hit_n = _ray_skull(bvh, head_center, d_w)
        root = hit + hit_n * shell_off

        rel_root = root - head_center
        s_root = rel_root.dot(side_dir)
        f_root = rel_root.dot(face_dir)
        local_part = part_x + (math.sin(f_root * 48.0) * part_zigzag if part_zigzag > 0.0 else 0.0)
        side_sign = 1.0 if (s_root - local_part) >= 0.0 else -1.0

        raw_flow = (
            side_dir * (side_sign * (0.24 if f_root > -0.02 else 0.14))
            - face_dir * (0.30 if z_tuck else (0.12 if f_root > -0.02 else 0.10))
            - up_dir * (0.88 if theta < 0.72 else 0.96)
        ).normalized()
        tang_flow = raw_flow - hit_n * raw_flow.dot(hit_n)
        tang_flow = tang_flow.normalized() if tang_flow.length > 1e-4 else side_dir * side_sign

        ctrl_n = 7
        ctrl_pts = [root]
        phase = rng.uniform(0.0, math.tau)
        l_wave = wave_amp * z_wave_m * rng.uniform(0.65, 1.22) * (1.12 if tier == 2 else 1.0)
        eff_sweep = float(z_sweep_ov) if z_sweep_ov is not None else (temple_sweep if f_root > 0.015 else 0.08)
        eff_back = max(back_bias, 0.56) if z_tuck else back_bias
        for k in range(1, ctrl_n):
            t = k / (ctrl_n - 1)
            hug = math.exp(-t * 3.2)
            slide_d = lock_len * t
            # Outward silky cushion gives natural sculpted cheek/shoulder volume!
            lat_rad = hit_n * (flare_amp * (1.0 - hug) * math.sin(t * math.pi * 0.88))
            if is_ponytail:
                gather = head_center - face_dir * 0.126 + up_dir * 0.012
                if t < 0.44:
                    g_t = t / 0.44
                    d_r = (root - head_center).normalized()
                    d_g = (gather - head_center).normalized()
                    d_m = d_r.lerp(d_g, g_t).normalized()
                    hit_m, nrm_m = _ray_skull(bvh, head_center, d_m)
                    # Smooth taut swept skull wrap (zero wavy ridges on skull!)
                    cp = hit_m + nrm_m * (shell_off + 0.002 + g_t * 0.006)
                    if g_t > 0.72:
                        cp = cp.lerp(gather, (g_t - 0.72) / 0.28)
                else:
                    pt = (t - 0.44) / 0.56
                    cp = gather + side_dir * (math.sin(pt * wave_freq * math.pi + phase) * l_wave * (0.5 + 0.8 * pt)) \
                        - face_dir * (0.046 * math.sin(pt * 1.4) + pt * 0.026) \
                        - up_dir * (pt * lock_len * 0.86)
            elif is_curly:
                ang = t * wave_freq * math.pi * (1.5 + rng.uniform(0.0, 0.45)) + phase
                out_d = (rel_root - up_dir * rel_root.dot(up_dir))
                out_d = out_d.normalized() if out_d.length > 1e-4 else face_dir
                cp = root + out_d * (0.032 * t) + side_dir * (math.cos(ang) * l_wave) \
                    + face_dir * (math.sin(ang) * l_wave) - up_dir * (lock_len * t * 0.56)
            else:
                sweep_ramp = max(0.0, (t - 0.22) / 0.78) ** 1.25
                w_side = math.sin(t * wave_freq * math.pi + phase) * l_wave * (0.3 + 0.7 * t)
                w_fwd = math.cos(t * wave_freq * math.pi + phase * 0.7) * l_wave * 0.38 * t
                cp = (
                    root
                    + tang_flow * (min(slide_d, 0.05) * hug * 0.70)
                    + side_dir * (side_sign * eff_sweep * lock_len * sweep_ramp + w_side)
                    - face_dir * (eff_back * lock_len * (t * 0.46) - w_fwd)
                    - up_dir * (lock_len * (t ** 1.06) * (1.0 - 0.16 * hug))
                    + lat_rad
                )
                if cp.z > z_max + crown_lift + 0.012:
                    cp.z = z_max + crown_lift + 0.012
                cp = push_outside_head_and_eyes(cp, side_sign, min_clear=shell_off + 0.003)
            ctrl_pts.append(cp)

        smooth_pts = _smooth_polyline(ctrl_pts, steps=15)
        n_s = len(smooth_pts)
        if not is_ponytail and not is_curly:
            for idx_s in range(1, n_s):
                p_cur = smooth_pts[idx_s]
                if p_cur.z > z_max + crown_lift + 0.012:
                    p_cur.z = z_max + crown_lift + 0.012
                smooth_pts[idx_s] = push_outside_head_and_eyes(p_cur, side_sign, min_clear=shell_off + 0.003, apply_corridor=True)
            for _ in range(4):
                nxt = [smooth_pts[0]]
                for idx_s in range(1, n_s - 1):
                    sm = smooth_pts[idx_s - 1] * 0.25 + smooth_pts[idx_s] * 0.50 + smooth_pts[idx_s + 1] * 0.25
                    nxt.append(push_outside_head_and_eyes(sm, side_sign, min_clear=shell_off + 0.003, apply_corridor=False))
                nxt.append(smooth_pts[-1])
                smooth_pts = nxt

        widths = [
            base_w * w_scale * (0.58 + 0.42 * math.sin(min(i / (n_s - 1), 1.0) * math.pi * 0.78)) * (1.0 if tier < 2 else 0.58)
            for i in range(n_s)
        ]
        tw_amp = rng.uniform(-0.14, 0.14) + (0.14 if tier == 2 else 0.06)
        twists = [
            math.sin((i / (n_s - 1)) * math.pi) * (tw_amp + math.sin((i / (n_s - 1)) * 2.0 + phase) * 0.07)
            for i in range(n_s)
        ]
        _build_card_mesh(bm, uv_layer, smooth_pts, widths, col_idx, twists, head_center, side_dir, face_dir)

    # For ponytail_layered: start 90% of ALL hair cleanly around the outer hairline ring
    # pulling backward in ONE silky unbroken curtain (ZERO mid-skull horizontal shingle steps!)
    if is_ponytail:
        n_ring = 108
        for idx_p in range(n_ring):
            phi = (idx_p / n_ring) * math.tau
            t_max = _hairline_theta_max(phi, front_theta=front_theta)
            theta = t_max * rng.uniform(0.88, 0.99)
            emit_lock(0, theta, phi, length * rng.uniform(0.88, 1.08), rng.uniform(1.20, 1.40), 0)
        for idx_p in range(84):
            phi = (idx_p / 84.0) * math.tau + rng.uniform(-0.04, 0.04)
            t_max = _hairline_theta_max(phi, front_theta=front_theta)
            theta = t_max * rng.uniform(0.68, 0.94)
            emit_lock(1, theta, phi, length * rng.uniform(0.80, 1.12), rng.uniform(0.98, 1.20), 1)
        # Smooth crown cap strands close top-rear parting gap seen in profile
        for _ in range(36):
            phi = rng.uniform(0.0, math.tau)
            theta = rng.uniform(0.14, 0.56)
            emit_lock(0, theta, phi, length * rng.uniform(0.86, 1.04), rng.uniform(1.12, 1.32), 0)
    else:
        # Layer 0 (dense silky opaque-core base volume covering skull & behind ears!)
        for _ in range(int(preset["card_count"] * 0.48)):
            phi = rng.uniform(0.0, math.tau)
            t_max = _hairline_theta_max(phi, front_theta=front_theta)
            theta = rng.uniform(0.06, t_max * 0.98)
            emit_lock(0, theta, phi, length * rng.uniform(0.72, 1.12), rng.uniform(1.06, 1.28), 0)

        # Layer 1 (primary sculpted wavy locks with soft tapered ends)
        for _ in range(int(preset["card_count"] * 0.52)):
            phi = rng.uniform(0.0, math.tau)
            t_max = _hairline_theta_max(phi, front_theta=front_theta)
            theta = rng.uniform(0.10, t_max * 0.98)
            front_k = 0.84 if math.sin(phi) > 0.15 else 1.0
            col = 1 if rng.random() < 0.72 else 2
            emit_lock(1, theta, phi, length * front_k * rng.uniform(0.68, 1.16), rng.uniform(0.90, 1.14), col)

    # Tight crown/parting overlap bridge (completely hides ScalpCap seam!)
    if not is_curly and not is_ponytail:
        for _ in range(84):
            phi = math.pi * 0.5 + rng.uniform(-1.15, 1.15)
            t_max = _hairline_theta_max(phi, front_theta=front_theta)
            theta = rng.uniform(0.03, t_max * 0.98)
            emit_lock(0, theta, phi, length * rng.uniform(0.74, 1.06), rng.uniform(1.04, 1.26), 0)

    # Optional AI bangs burst
    bangs_cfg = zones_cfg.get("bangs") if isinstance(zones_cfg.get("bangs"), dict) else {}
    bangs_extra = int(bangs_cfg.get("count", 0)) if bangs_cfg.get("enabled", True) else 0
    for _ in range(bangs_extra):
        phi = math.pi * 0.5 + rng.uniform(-0.56, 0.56)
        t_max = _hairline_theta_max(phi, front_theta=front_theta)
        theta = rng.uniform(t_max * 0.55, t_max * 0.98)
        emit_lock(1, theta, phi, length * 0.62 * rng.uniform(0.84, 1.12), rng.uniform(0.80, 1.02), 2, zone_ov=bangs_cfg)

    # Layer 2 (gentle silky framing flyaways)
    for _ in range(int(preset["flyaways"])):
        phi = rng.uniform(0.0, math.tau)
        t_max = _hairline_theta_max(phi, front_theta=front_theta)
        theta = rng.uniform(0.18, t_max * 0.96)
        emit_lock(2, theta, phi, length * rng.uniform(0.58, 1.14), rng.uniform(0.66, 0.90), 3)

    # Layer 3 (soft feathered baby_hair along hairline, temples & behind ears — NO mascara flecks!)
    if bool(baby_cfg.get("enabled", True)):
        b_count = int(baby_cfg.get("count", 132 if is_ponytail else 64))
        b_len_rng = baby_cfg.get("length_mm", [18, 42])
        b_wid_rng = baby_cfg.get("width_mm", [12, 22])
        b_curl = float(baby_cfg.get("curl", 0.22))
        b_sideburns = bool(baby_cfg.get("temple_sideburns", True))
        for _ in range(b_count):
            if b_sideburns and rng.random() < 0.54:
                side_pick = -1.0 if rng.random() < 0.5 else 1.0
                phi = math.pi * 0.5 + side_pick * rng.uniform(0.60, 2.25)
            else:
                phi = math.pi * 0.5 + rng.uniform(-1.05, 1.05)
            t_max = _hairline_theta_max(phi, front_theta=front_theta - 0.08, side_theta=1.52, nape_theta=1.98)
            theta = t_max * rng.uniform(0.80, 0.96 if not is_ponytail else 1.02)
            d_w = _dir_from_angles(theta, phi, side_dir, face_dir, up_dir)
            hit, hit_n = _ray_skull(bvh, head_center, d_w)
            shell_off = rng.uniform(0.0020, 0.0040)
            root = hit + hit_n * shell_off
            rel_r = root - head_center
            s_sign = 1.0 if rel_r.dot(side_dir) >= part_x else -1.0
            blen = rng.uniform(float(b_len_rng[0]), float(b_len_rng[1])) * 0.001
            bwid = rng.uniform(float(b_wid_rng[0]), float(b_wid_rng[1])) * 0.001
            phase = rng.uniform(0.0, math.tau)
            pts_b = [root]
            is_side_back = abs(phi - math.pi * 0.5) > 0.90
            back_pull = 0.88 if (is_ponytail or is_side_back) else 0.30
            for k in range(1, 8):
                tf = k / 7.0
                dir_flow = (
                    side_dir * (s_sign * (0.64 + 0.10 * math.sin(tf * 2.6 + phase) * b_curl))
                    - face_dir * back_pull
                    - up_dir * (0.34 if (is_ponytail or is_side_back) else 0.66)
                ).normalized()
                cp = root + dir_flow * (blen * tf)
                loc, nrm, _i, _d = bvh.find_nearest(cp, 0.05)
                if loc is not None:
                    cp = loc + nrm * (shell_off + 0.0012)
                pts_b.append(cp)
            sm_b = _smooth_polyline(pts_b, steps=9)
            ws_b = [bwid * (0.68 + 0.32 * math.sin((i / (len(sm_b) - 1)) * math.pi)) for i in range(len(sm_b))]
            tw_b = [0.0 for _ in sm_b]
            # Always use ultra-feathered col 3 wisps for baby_hair so ZERO blunt brown tabs ever appear!
            _build_card_mesh(bm, uv_layer, sm_b, ws_b, 3, tw_b, head_center, side_dir, face_dir)

    # Layer 4 (AI-placed individual asymmetric hero_strands!)
    for hs in hero_specs:
        if not isinstance(hs, dict):
            continue
        anchor_name = str(hs.get("anchor", "right_temple")).lower()
        base_th, base_ph = _HERO_ANCHORS.get(anchor_name, _HERO_ANCHORS["right_temple"])
        phi = base_ph + math.radians(float(hs.get("angle_deg", 0.0)))
        theta = max(0.08, base_th + float(hs.get("offset_theta", 0.0)))
        h_len = float(hs.get("length", length * 0.88))
        h_w = float(hs.get("width", base_w * 0.56))
        h_wave = float(hs.get("wave", wave_amp * 1.15))
        h_freq = float(hs.get("wave_freq", wave_freq * 1.05))
        h_lift = float(hs.get("lift", 0.005))
        h_twist = float(hs.get("twist", 0.12))
        h_col = int(hs.get("col_idx", 2))
        sweep_mode = str(hs.get("sweep", "cheekbone_inward")).lower()

        d_w = _dir_from_angles(theta, phi, side_dir, face_dir, up_dir)
        hit, hit_n = _ray_skull(bvh, head_center, d_w)
        shell_off = 0.0060 + h_lift
        root = hit + hit_n * shell_off
        s_sign = 1.0 if (root - head_center).dot(side_dir) >= part_x else -1.0

        pts_h = [root]
        phase = float(hs.get("phase", rng.uniform(0.0, math.tau)))
        for k in range(1, 9):
            t = k / 8.0
            hug = math.exp(-t * 3.0)
            lat = 0.0
            fwd = 0.0
            if sweep_mode == "cheekbone_inward":
                lat = s_sign * (0.020 * math.sin(t * math.pi * 0.72) - 0.015 * (t ** 1.3))
                fwd = 0.018 * math.sin(t * math.pi * 0.85)
            elif sweep_mode == "away_from_face":
                lat = s_sign * 0.044 * (t ** 1.1)
                fwd = -0.028 * t
            elif sweep_mode == "behind_ear":
                lat = s_sign * 0.024 * math.sin(t * math.pi * 0.65)
                fwd = -0.072 * t
            elif sweep_mode == "across_forehead_right":
                lat = 0.068 * t
                fwd = 0.012 * math.sin(t * math.pi)
            elif sweep_mode == "across_forehead_left":
                lat = -0.068 * t
                fwd = 0.012 * math.sin(t * math.pi)
            w_s = math.sin(t * h_freq * math.pi + phase) * h_wave * t
            w_f = math.cos(t * h_freq * math.pi + phase * 0.6) * h_wave * 0.42 * t
            cp = (
                root
                + side_dir * (lat + w_s)
                + face_dir * (fwd + w_f)
                - up_dir * (h_len * (t ** 1.05))
                + hit_n * (0.009 * (1.0 - hug))
            )
            cp = push_outside_head_and_eyes(cp, s_sign, min_clear=shell_off + 0.002, apply_corridor=False)
            pts_h.append(cp)

        sm_h = _smooth_polyline(pts_h, steps=15)
        n_sh = len(sm_h)
        ws_h = [h_w * (0.52 + 0.48 * math.sin((i / (n_sh - 1)) * math.pi * 0.78)) for i in range(n_sh)]
        tw_h = [math.sin((i / (n_sh - 1)) * math.pi) * h_twist for i in range(n_sh)]
        _build_card_mesh(bm, uv_layer, sm_h, ws_h, h_col, tw_h, head_center, side_dir, face_dir)

    mesh = bpy.data.meshes.new("__RozzLayeredHairMesh")
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True

    hair_obj = bpy.data.objects.new(f"{basemesh.name}.hair_layered", mesh)
    bpy.context.scene.collection.objects.link(hair_obj)

    mat = bpy.data.materials.new("__RozzLayeredHairMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.64
    spec = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
    if spec:
        spec.default_value = 0.10

    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = img_a
    nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_a.outputs["Alpha"], bsdf.inputs["Alpha"])

    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = img_n
    nm_node = nt.nodes.new("ShaderNodeNormalMap")
    nm_node.inputs["Strength"].default_value = 0.78
    nt.links.new(tex_n.outputs["Color"], nm_node.inputs["Color"])
    nt.links.new(nm_node.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    if hasattr(mat, "blend_method"):
        mat.blend_method = "CLIP"
    if hasattr(mat, "alpha_threshold"):
        mat.alpha_threshold = 0.25
    hair_obj.data.materials.append(mat)
    hair_obj.parent = parent
    return hair_obj
