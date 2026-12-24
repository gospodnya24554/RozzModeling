#!/usr/bin/env python3
"""Deterministic hero showcase builder for the Eclipse Knight 3D portrait.

Generates bespoke PBR textures (hammered blackened steel + raised gold eclipse
sunburst normal/ORM, woven crimson wool collar/cloak with snow dusting, weathered
freckled warrior face with eyebrow scar, pale gray-green radial iris, alpha-MASK
hair wisps), a custom equirectangular twilight-sunset HDRI, and an articulated
over-the-shoulder 3D scene built directly from the canonical MakeHuman mesh
(`assets/human-body.rzm`). Uses pure Python stdlib only.
"""
import base64
import json
import math
import pathlib
import struct
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
RZM_PATH = ROOT / "assets" / "human-body.rzm"

# ---------------------------------------------------------------------------
# Pure-stdlib PNG & Radiance HDR writers
# ---------------------------------------------------------------------------

def write_png_rgba(width: int, height: int, rgba: bytes) -> bytes:
    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw.extend(rgba[y * stride : (y + 1) * stride])
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )

def write_radiance_hdr(path: pathlib.Path, width: int, height: int, rgb_fn) -> None:
    lines = [
        b"#?RADIANCE\n",
        b"FORMAT=32-bit_rle_rgbe\n\n",
        f"-Y {height} +X {width}\n".encode("ascii"),
    ]
    buf = bytearray()
    for y in range(height):
        v = (y + 0.5) / height
        theta = v * math.pi  # 0 zenith, pi nadir
        sin_t, cos_t = math.sin(theta), math.cos(theta)
        for x in range(width):
            u = (x + 0.5) / width
            phi = (u - 0.5) * 2.0 * math.pi
            dx = math.cos(phi) * sin_t
            dy = cos_t
            dz = math.sin(phi) * sin_t
            r, g, b = rgb_fn(dx, dy, dz)
            mx = max(r, g, b, 0.0)
            if mx < 1e-32:
                buf.extend(b"\x00\x00\x00\x00")
            else:
                m, e = math.frexp(mx)
                sc = m * 256.0 / mx
                buf.extend((
                    min(255, max(0, int(r * sc))),
                    min(255, max(0, int(g * sc))),
                    min(255, max(0, int(b * sc))),
                    min(255, max(0, e + 128)),
                ))
    lines.append(bytes(buf))
    path.write_bytes(b"".join(lines))

# ---------------------------------------------------------------------------
# Fast deterministic math & noise helpers
# ---------------------------------------------------------------------------

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)

def smoothstep(e0: float, e1: float, x: float) -> float:
    t = clamp((x - e0) / (e1 - e0))
    return t * t * (3.0 - 2.0 * t)

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def hash2(x: int, y: int) -> float:
    n = (x * 374761393 + y * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / 16777216.0

def vnoise(x: float, y: float) -> float:
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    ux, uy = fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy)
    a = hash2(ix, iy)
    b = hash2(ix + 1, iy)
    c = hash2(ix, iy + 1)
    d = hash2(ix + 1, iy + 1)
    return lerp(lerp(a, b, ux), lerp(c, d, ux), uy)

def fbm(x: float, y: float, octaves: int = 4) -> float:
    s, amp, f = 0.0, 0.5, 1.0
    for _ in range(octaves):
        s += amp * vnoise(x * f, y * f)
        f *= 2.03
        amp *= 0.5
    return s

def pack_tangents(tans) -> str:
    buf = bytearray()
    for t in tans:
        buf.extend(struct.pack("<4f", t[0], t[1], t[2], t[3]))
    return base64.b64encode(bytes(buf)).decode("ascii")

def vadd(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def vsub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def vmul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def vdot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def vcross(a, b): return (
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
)
def vnorm(a, fb=(0.0, 1.0, 0.0)):
    l = math.sqrt(vdot(a, a))
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-8 else fb

def rot_y(p, rad):
    c, s = math.cos(rad), math.sin(rad)
    return (p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c)

def rot_x(p, rad):
    c, s = math.cos(rad), math.sin(rad)
    return (p[0], p[1] * c - p[2] * s, p[1] * s + p[2] * c)

def rot_z(p, rad):
    c, s = math.cos(rad), math.sin(rad)
    return (p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2])

def to_srgb_byte(lin: float) -> int:
    c = clamp(lin)
    s = 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
    return int(round(clamp(s) * 255.0))

def make_normal_png(heights, w: int, h: int, strength: float = 3.0) -> bytes:
    rgba = bytearray(w * h * 4)
    for y in range(h):
        ym = (y - 1) % h
        yp = (y + 1) % h
        for x in range(w):
            xm = (x - 1) % w
            xp = (x + 1) % w
            dx = (heights[y * w + xp] - heights[y * w + xm]) * strength
            dy = (heights[yp * w + x] - heights[ym * w + x]) * strength
            nx, ny, nz = vnorm((-dx, -dy, 1.0), (0.0, 0.0, 1.0))
            o = (y * w + x) * 4
            rgba[o] = int(round((nx * 0.5 + 0.5) * 255.0))
            rgba[o + 1] = int(round((ny * 0.5 + 0.5) * 255.0))
            rgba[o + 2] = int(round((nz * 0.5 + 0.5) * 255.0))
            rgba[o + 3] = 255
    return write_png_rgba(w, h, bytes(rgba))

def compute_tangents(pos, nrm, uvs, indices):
    tx = [[0.0, 0.0, 0.0] for _ in pos]
    bx = [[0.0, 0.0, 0.0] for _ in pos]
    for i in range(0, len(indices), 3):
        a, b, c = indices[i], indices[i + 1], indices[i + 2]
        e1 = vsub(pos[b], pos[a])
        e2 = vsub(pos[c], pos[a])
        du1 = uvs[b][0] - uvs[a][0]
        dv1 = uvs[b][1] - uvs[a][1]
        du2 = uvs[c][0] - uvs[a][0]
        dv2 = uvs[c][1] - uvs[a][1]
        det = du1 * dv2 - du2 * dv1
        if abs(det) < 1e-8:
            continue
        inv = 1.0 / det
        t = ((e1[0] * dv2 - e2[0] * dv1) * inv,
             (e1[1] * dv2 - e2[1] * dv1) * inv,
             (e1[2] * dv2 - e2[2] * dv1) * inv)
        bt = ((e2[0] * du1 - e1[0] * du2) * inv,
              (e2[1] * du1 - e1[1] * du2) * inv,
              (e2[2] * du1 - e1[2] * du2) * inv)
        for vi in (a, b, c):
            for k in range(3):
                tx[vi][k] += t[k]
                bx[vi][k] += bt[k]
    out = []
    for i, n in enumerate(nrm):
        tv = tuple(tx[i])
        # Gram-Schmidt orthogonalize against vertex normal.
        d = vdot(n, tv)
        to = (tv[0] - n[0] * d, tv[1] - n[1] * d, tv[2] - n[2] * d)
        l = math.sqrt(vdot(to, to))
        if l < 1e-6:
            ref = (1.0, 0.0, 0.0) if abs(n[0]) < 0.8 else (0.0, 0.0, 1.0)
            to = vnorm(vcross(ref, n), (1.0, 0.0, 0.0))
            sign = 1.0
        else:
            to = (to[0] / l, to[1] / l, to[2] / l)
            sign = -1.0 if vdot(vcross(n, to), tuple(bx[i])) < 0.0 else 1.0
        out.append((to[0], to[1], to[2], sign))
    return out

# ---------------------------------------------------------------------------
# Bespoke procedural PBR texture generators
# ---------------------------------------------------------------------------

def gen_eclipse_pauldron_pbr(size: int = 384):
    """Blackened hammered steel pauldron with forged gold border trim,
    obsidian eclipse disc, gleaming gold crescent moon, 30 wavy golden sunburst
    rays, battle scratches, rivets, and fine snow specks."""
    alb = bytearray(size * size * 4)
    orm = bytearray(size * size * 4)
    hgt = [0.0] * (size * size)
    n_rays = 30

    for y in range(size):
        v = y / (size - 1)
        for x in range(size):
            u = x / (size - 1)
            # Hammered blackened iron base + diagonal battle scratches.
            hammer = fbm(u * 14.0 + 3.1, v * 14.0 + 1.7, 4)
            fine = fbm(u * 42.0, v * 42.0, 3)
            sc1 = max(0.0, 1.0 - abs(math.sin((u * 11.0 + v * 7.5 + fine * 0.45) * math.pi)) * 28.0)
            sc2 = max(0.0, 1.0 - abs(math.sin((u * -8.5 + v * 14.0 + hammer * 0.35) * math.pi)) * 34.0)
            scratch = max(sc1 * 0.55, sc2 * 0.45) * smoothstep(0.45, 0.78, fbm(u * 6.0, v * 6.0, 2))

            # Center of the iconic ECLIPSE SUNBURST emblem.
            cx, cy = 0.52, 0.46
            dx, dy = (u - cx) * 1.15, (v - cy)
            r = math.sqrt(dx * dx + dy * dy)
            ang = math.atan2(dy, dx)

            # Black obsidian inner eclipse disc + crescent gold rim shifted slightly left.
            cdx, cdy = dx + 0.022, dy
            cr = math.sqrt(cdx * cdx + cdy * cdy)
            eclipse_disc = smoothstep(0.142, 0.134, r)
            crescent = smoothstep(0.168, 0.158, cr) * (1.0 - smoothstep(0.136, 0.128, r))
            inner_gold_ring = (1.0 - smoothstep(0.0, 0.011, abs(r - 0.144))) * 0.85

            # 30 sculpted wavy golden sunburst rays radiating around the disc!
            wave = math.sin(r * 34.0 + ang * 2.0) * 0.065
            ray_ang = (ang + wave) * n_rays
            ray_prof = clamp((math.cos(ray_ang) - 0.62) / 0.38) ** 1.65
            ray_len = 0.375 + 0.032 * math.sin(ang * 7.0 + 0.5)
            ray_mask = ray_prof * smoothstep(0.138, 0.156, r) * (1.0 - smoothstep(ray_len - 0.09, ray_len, r))
            # Outer fine border gold trim along the curved edge of the pauldron.
            edge_dist = min(v, 1.0 - v, u, 1.0 - u)
            trim_mask = 1.0 - smoothstep(0.045, 0.072, edge_dist)
            trim_bevel = smoothstep(0.028, 0.048, edge_dist) * (1.0 - smoothstep(0.055, 0.078, edge_dist))
            gold = clamp(max(crescent, inner_gold_ring, ray_mask * 0.96, trim_mask * 0.92))

            # Subtle snow specks resting on upper pauldron crest (low v).
            snow_n = fbm(u * 26.0 + 7.2, v * 26.0 + 4.4, 3)
            snow = smoothstep(0.68, 0.82, snow_n) * smoothstep(0.42, 0.04, v) * 0.85

            # Albedo in linear RGB.
            st_r = 0.040 + 0.036 * hammer + 0.015 * fine + 0.095 * scratch
            st_g = 0.042 + 0.037 * hammer + 0.015 * fine + 0.098 * scratch
            st_b = 0.048 + 0.040 * hammer + 0.018 * fine + 0.105 * scratch

            # Dark matte obsidian core inside eclipse disc.
            st_r = lerp(st_r, 0.014, eclipse_disc * (1.0 - crescent))
            st_g = lerp(st_g, 0.014, eclipse_disc * (1.0 - crescent))
            st_b = lerp(st_b, 0.018, eclipse_disc * (1.0 - crescent))

            # Aged forged gold patina.
            g_pat = 0.72 + 0.28 * hammer
            gd_r, gd_g, gd_b = 0.78 * g_pat, 0.56 * g_pat, 0.20 * g_pat

            rr = lerp(st_r, gd_r, gold)
            gg = lerp(st_g, gd_g, gold)
            bb = lerp(st_b, gd_b, gold)
            rr = lerp(rr, 0.86, snow)
            gg = lerp(gg, 0.88, snow)
            bb = lerp(bb, 0.92, snow)

            # Metallic & Roughness (ORM: R=AO, G=Rough, B=Metal).
            ao = clamp(0.76 + 0.24 * hammer - 0.18 * trim_bevel)
            rough = lerp(0.36 - 0.10 * scratch + 0.10 * (1.0 - hammer), 0.26, gold)
            rough = lerp(rough, 0.62, eclipse_disc * (1.0 - crescent))
            rough = lerp(rough, 0.88, snow)
            metal = lerp(0.84, 0.98, gold)
            metal = lerp(metal, 0.12, eclipse_disc * (1.0 - crescent))
            metal = lerp(metal, 0.0, snow)

            idx = y * size + x
            hgt[idx] = (
                hammer * 0.18
                + fine * 0.06
                - scratch * 0.10
                + gold * 0.58
                + crescent * 0.28
                + trim_mask * 0.45
                - eclipse_disc * 0.18
            )
            o = idx * 4
            alb[o] = to_srgb_byte(rr)
            alb[o + 1] = to_srgb_byte(gg)
            alb[o + 2] = to_srgb_byte(bb)
            alb[o + 3] = 255
            orm[o] = int(round(clamp(ao) * 255.0))
            orm[o + 1] = int(round(clamp(rough) * 255.0))
            orm[o + 2] = int(round(clamp(metal) * 255.0))
            orm[o + 3] = 255

    return (
        write_png_rgba(size, size, bytes(alb)),
        make_normal_png(hgt, size, size, strength=5.2),
        write_png_rgba(size, size, bytes(orm)),
    )

def gen_crimson_wool_pbr(size: int = 192):
    """Heavy woven crimson/oxblood wool cloak & collar texture with snow dusting."""
    alb = bytearray(size * size * 4)
    orm = bytearray(size * size * 4)
    hgt = [0.0] * (size * size)
    for y in range(size):
        v = y / size
        for x in range(size):
            u = x / size
            warp = math.sin(u * math.pi * 40.0) * 0.5 + 0.5
            weft = math.sin(v * math.pi * 40.0 + math.floor(u * 20.0) * math.pi) * 0.5 + 0.5
            weave = warp * 0.5 + weft * 0.5
            fold = fbm(u * 5.0 + 1.2, v * 5.0 + 4.3, 4)
            snow = smoothstep(0.76, 0.89, fbm(u * 26.0 + 5.1, v * 26.0 + 2.7, 3)) * 0.55
            dark = 0.56 + 0.44 * fold
            rr = lerp((0.18 + 0.04 * weave) * dark, 0.82, snow)
            gg = lerp((0.014 + 0.006 * weave) * dark, 0.84, snow)
            bb = lerp((0.018 + 0.007 * weave) * dark, 0.90, snow)
            idx = y * size + x
            hgt[idx] = weave * 0.35 + fold * 0.65
            o = idx * 4
            alb[o] = to_srgb_byte(rr)
            alb[o + 1] = to_srgb_byte(gg)
            alb[o + 2] = to_srgb_byte(bb)
            alb[o + 3] = 255
            orm[o] = int(round(clamp(0.72 + 0.28 * fold) * 255.0))
            orm[o + 1] = int(round(clamp(0.88 + 0.08 * weave) * 255.0))
            orm[o + 2] = 0
            orm[o + 3] = 255
    return (
        write_png_rgba(size, size, bytes(alb)),
        make_normal_png(hgt, size, size, strength=0.95),
        write_png_rgba(size, size, bytes(orm)),
    )

def gen_dark_steel_pbr(size: int = 192):
    """Articulated blackened plate steel for lames, gorget, and chest armor."""
    alb = bytearray(size * size * 4)
    orm = bytearray(size * size * 4)
    hgt = [0.0] * (size * size)
    for y in range(size):
        v = y / size
        for x in range(size):
            u = x / size
            h = fbm(u * 12.0 + 9.1, v * 12.0 + 2.3, 4)
            f = fbm(u * 38.0, v * 38.0, 2)
            sc = max(0.0, 1.0 - abs(math.sin((u * 9.0 + v * 13.0 + h * 0.4) * math.pi)) * 28.0) * 0.5
            rr = 0.045 + 0.035 * h + 0.085 * sc
            gg = 0.047 + 0.036 * h + 0.088 * sc
            bb = 0.054 + 0.042 * h + 0.095 * sc
            idx = y * size + x
            hgt[idx] = h * 0.35 + f * 0.15 - sc * 0.25
            o = idx * 4
            alb[o] = to_srgb_byte(rr)
            alb[o + 1] = to_srgb_byte(gg)
            alb[o + 2] = to_srgb_byte(bb)
            alb[o + 3] = 255
            orm[o] = int(round(clamp(0.76 + 0.24 * h) * 255.0))
            orm[o + 1] = int(round(clamp(0.35 - 0.10 * sc + 0.10 * (1.0 - h)) * 255.0))
            orm[o + 2] = int(round(0.86 * 255.0))
            orm[o + 3] = 255
    return (
        write_png_rgba(size, size, bytes(alb)),
        make_normal_png(hgt, size, size, strength=2.6),
        write_png_rgba(size, size, bytes(orm)),
    )

def gen_brow_card(w: int = 256, h: int = 64) -> bytes:
    """Rich dark full arched eyebrow alpha-MASK card (solid core, softly feathered edges — zero dotted gaps!)."""
    rgba = bytearray(w * h * 4)
    for y in range(h):
        v = y / (h - 1)
        edge_v = math.sin(v * math.pi) ** 0.50
        for x in range(w):
            u = x / (w - 1)
            env_u = smoothstep(0.0, 0.10, u) * (1.0 - smoothstep(0.76, 1.0, u))
            slant = u - v * lerp(0.10, 0.22, u)
            h1 = math.sin(slant * 115.0 + 0.3) * 0.5 + 0.5
            h2 = math.sin(slant * 210.0 + 1.9) * 0.5 + 0.5
            # Dense full hair core (0.85..1.0) so 4x MSAA never breaks brows into dashed dots!
            strands = 0.62 + 0.22 * h1 + 0.16 * h2
            alpha = clamp(edge_v * env_u * strands * 1.65)
            lum = clamp(0.42 + 0.58 * (0.65 + 0.35 * h1), 0.28, 1.0)
            b = int(round(lum * 255))
            o = (y * w + x) * 4
            rgba[o] = b; rgba[o + 1] = b; rgba[o + 2] = b
            rgba[o + 3] = int(round(alpha * 255))
    return write_png_rgba(w, h, bytes(rgba))

def gen_warrior_face_pbr(size: int = 768, lm=None):
    """Natural olive-ivory weathered warrior face PBR maps using exact MakeHuman landmark UVs.
    Includes softly painted anatomical lips (zero floating patch / zero corner cracks!),
    deep eye-socket & under-eye AO, clean dark nostrils (no dirt dots!), sculpted cheeks,
    delicate organic freckles, soot smudge, subtle eyebrow scar, and glossy lower lip ORM."""
    if lm is None:
        lm = {}
    eye_l = lm.get("eye_l", (0.64, 0.40))
    eye_r = lm.get("eye_r", (0.36, 0.40))
    brow_l = lm.get("brow_l", (0.64, 0.31))
    brow_r = lm.get("brow_r", (0.36, 0.31))
    nose_tip = lm.get("nose_tip", (0.50, 0.50))
    mouth_c = lm.get("mouth_c", (0.50, 0.625))
    mouth_hw = lm.get("mouth_hw", 0.19)
    chin_y = lm.get("chin_y", 0.76)

    alb = bytearray(size * size * 4)
    orm = bytearray(size * size * 4)
    hgt = [0.0] * (size * size)
    for y in range(size):
        v = y / (size - 1)  # 0 top of head, 1 lower neck
        for x in range(size):
            u = x / (size - 1)  # 0 right cheek (-X), 0.5 nose, 1 left cheek (+X)
            sx = (u - 0.5) * 2.0
            skin_n = fbm(u * 14.0 + 2.1, v * 14.0 + 5.7, 4)
            pores = fbm(u * 112.0 + 1.3, v * 112.0 + 4.9, 2)

            # Balanced natural cool-olive-ivory warrior skin (avoiding flat orange!).
            rr = 0.44 + 0.042 * (skin_n - 0.5)
            gg = 0.305 + 0.032 * (skin_n - 0.5)
            bb = 0.235 + 0.026 * (skin_n - 0.5)

            # Natural forehead-to-jaw tonal zones (slightly cooler/darker lower face).
            jaw_t = smoothstep(mouth_c[1] - 0.02, chin_y + 0.06, v)
            rr *= lerp(1.0, 0.90, jaw_t)
            gg *= lerp(1.0, 0.90, jaw_t)
            bb *= lerp(1.0, 0.92, jaw_t)

            # Warm subtle rosy blush on cheekbones & nose bridge.
            cheek_l = math.exp(-(((u - (eye_l[0] + 0.03)) / 0.14) ** 2 + ((v - (nose_tip[1] + 0.01)) / 0.08) ** 2))
            cheek_r = math.exp(-(((u - (eye_r[0] - 0.03)) / 0.14) ** 2 + ((v - (nose_tip[1] + 0.01)) / 0.08) ** 2))
            nose_b = math.exp(-(((u - nose_tip[0]) / 0.055) ** 2 + ((v - nose_tip[1]) / 0.045) ** 2))
            blush = clamp((cheek_l + cheek_r) * 0.44 + nose_b * 0.36)
            rr = lerp(rr, 0.49, blush * 0.36)
            gg = lerp(gg, 0.225, blush * 0.34)
            bb = lerp(bb, 0.175, blush * 0.28)

            # Subtle cheekbone sculpting shadow (below zygomatic arch for fierce warrior structure).
            hol_l = math.exp(-(((u - (eye_l[0] + 0.11)) / 0.12) ** 2 + ((v - (mouth_c[1] - 0.03)) / 0.075) ** 2))
            hol_r = math.exp(-(((u - (eye_r[0] - 0.11)) / 0.12) ** 2 + ((v - (mouth_c[1] - 0.03)) / 0.075) ** 2))
            hollow = clamp(hol_l + hol_r)
            rr *= 1.0 - 0.20 * hollow
            gg *= 1.0 - 0.22 * hollow
            bb *= 1.0 - 0.20 * hollow

            # Crisp dramatic eye-socket, upper-crease & cool under-eye tear-trough shadow!
            sock_l = math.exp(-(((u - eye_l[0]) / 0.095) ** 2 + ((v - (eye_l[1] - 0.012)) / 0.052) ** 2))
            sock_r = math.exp(-(((u - eye_r[0]) / 0.095) ** 2 + ((v - (eye_r[1] - 0.012)) / 0.052) ** 2))
            sock = clamp(sock_l + sock_r)
            # Soft dark upper lash-shadow lining right above eyelids.
            lid_l = math.exp(-(((u - eye_l[0]) / 0.075) ** 2 + ((v - (eye_l[1] - 0.022)) / 0.016) ** 2))
            lid_r = math.exp(-(((u - eye_r[0]) / 0.075) ** 2 + ((v - (eye_r[1] - 0.022)) / 0.016) ** 2))
            lid_ao = clamp(lid_l + lid_r)
            rr *= (1.0 - 0.34 * sock) * (1.0 - 0.38 * lid_ao)
            gg *= (1.0 - 0.36 * sock) * (1.0 - 0.42 * lid_ao)
            bb *= (1.0 - 0.30 * sock) * (1.0 - 0.40 * lid_ao)

            # Soft nose-bridge highlight & clean sculpted nostril-wing AO (ZERO dirt speckles!).
            bridge_hi = math.exp(-(((u - nose_tip[0]) / 0.026) ** 2 + ((v - lerp(eye_l[1], nose_tip[1], 0.55)) / 0.075) ** 2))
            rr += bridge_hi * 0.045
            gg += bridge_hi * 0.035
            bb += bridge_hi * 0.028
            nose_under = math.exp(-(((u - nose_tip[0]) / 0.068) ** 2 + ((v - (nose_tip[1] + 0.028)) / 0.020) ** 2))
            nost_l = math.exp(-(((u - (nose_tip[0] + 0.044)) / 0.020) ** 2 + ((v - (nose_tip[1] + 0.020)) / 0.011) ** 2))
            nost_r = math.exp(-(((u - (nose_tip[0] - 0.044)) / 0.020) ** 2 + ((v - (nose_tip[1] + 0.020)) / 0.011) ** 2))
            nost_ao = clamp(nose_under * 0.52 + (nost_l + nost_r) * 0.85)
            rr *= 1.0 - 0.62 * nost_ao
            gg *= 1.0 - 0.66 * nost_ao
            bb *= 1.0 - 0.66 * nost_ao

            # Protection mask keeping freckles out of eyes, nostrils & lips!
            clear_zone = clamp(
                lid_ao * 1.5 + nost_ao * 1.6
                + math.exp(-(((u - mouth_c[0]) / (mouth_hw * 1.15)) ** 2 + ((v - mouth_c[1]) / 0.055) ** 2))
                + math.exp(-(((u - eye_l[0]) / 0.078) ** 2 + ((v - eye_l[1]) / 0.036) ** 2))
                + math.exp(-(((u - eye_r[0]) / 0.078) ** 2 + ((v - eye_r[1]) / 0.036) ** 2))
            )

            # Fine natural weathered freckles across nose bridge & cheeks ONLY.
            frek_band = math.exp(-(((v - (nose_tip[1] + 0.01)) / 0.09) ** 2)) * math.exp(-((sx / 0.62) ** 2))
            fx_cell, fy_cell = int(x * 0.14), int(y * 0.14)
            fd = hash2(fx_cell * 7 + 3, fy_cell * 13 + 5)
            dx_c = (x * 0.14 - fx_cell) - 0.5
            dy_c = (y * 0.14 - fy_cell) - 0.5
            dot_r = math.sqrt(dx_c * dx_c + dy_c * dy_c)
            frek = smoothstep(0.26, 0.08, dot_r) * smoothstep(0.68, 0.90, fd) * frek_band * (1.0 - clear_zone)
            rr = lerp(rr, 0.16, frek * 0.42)
            gg = lerp(gg, 0.095, frek * 0.42)
            bb = lerp(bb, 0.068, frek * 0.42)

            # Subtle battle dirt/soot smudge across visible right cheekbone (u < 0.42).
            smudge = math.exp(-(((u - (eye_r[0] - 0.04)) / 0.12) ** 2 + ((v - (nose_tip[1] + 0.055)) / 0.065) ** 2))
            smudge *= smoothstep(0.40, 0.72, fbm(u * 15.0 + 11.2, v * 15.0 + 6.4, 3)) * (1.0 - clear_zone)
            rr = lerp(rr, 0.13, smudge * 0.45)
            gg = lerp(gg, 0.088, smudge * 0.45)
            bb = lerp(bb, 0.070, smudge * 0.45)

            # Soft hair-shadow hairline darkening around upper forehead & temples.
            hair_sh = smoothstep(brow_l[1] - 0.07, 0.04, v) * 0.42
            rr *= 1.0 - hair_sh
            gg *= 1.0 - hair_sh
            bb *= 1.0 - hair_sh * 0.85

            # Razor-thin healed diagonal scar over viewer's-left eyebrow.
            sc_u = brow_r[0] + 0.025
            sc_v = brow_r[1] - 0.004
            scar_d = abs((u - sc_u) * 0.82 + (v - sc_v) * 0.57)
            scar_len = math.exp(-(((v - sc_v) / 0.032) ** 2))
            scar = smoothstep(0.0075, 0.0020, scar_d) * scar_len
            rr = lerp(rr, 0.50, scar * 0.55)
            gg = lerp(gg, 0.34, scar * 0.55)
            bb = lerp(bb, 0.29, scar * 0.55)

            # === ANATOMICALLY PAINTED LIPS (ZERO floating oval patch, ZERO black corner cracks!) ===
            mx = (u - mouth_c[0]) / max(mouth_hw, 0.05)
            my = v - mouth_c[1]
            lip_fade_x = clamp(1.0 - smoothstep(0.72, 1.04, abs(mx)))
            # Classic cupid's bow upper curve & gentle fuller lower lip!
            cupid = 0.0085 * math.exp(-((mx / 0.26) ** 2)) * (1.0 - math.exp(-((mx / 0.11) ** 2)))
            upper_edge = -(0.020 * math.sqrt(max(0.0, 1.0 - mx * mx)) + cupid)
            lower_edge = 0.027 * math.sqrt(max(0.0, 1.0 - mx * mx)) ** 0.82
            in_upper = smoothstep(upper_edge - 0.008, upper_edge + 0.005, my) * (1.0 - smoothstep(-0.003, 0.004, my))
            in_lower = smoothstep(-0.002, 0.005, my) * (1.0 - smoothstep(lower_edge - 0.005, lower_edge + 0.009, my))
            lip_u_m = clamp(in_upper * lip_fade_x)
            lip_l_m = clamp(in_lower * lip_fade_x)
            lip_m = clamp(lip_u_m + lip_l_m)
            # Richer natural muted crimson-rose warrior lips (distinct warm shape against olive-ivory skin!).
            rr = lerp(rr, 0.255, lip_u_m * 0.94)
            gg = lerp(gg, 0.088, lip_u_m * 0.94)
            bb = lerp(bb, 0.092, lip_u_m * 0.94)
            rr = lerp(rr, 0.355, lip_l_m * 0.92)
            gg = lerp(gg, 0.125, lip_l_m * 0.92)
            bb = lerp(bb, 0.128, lip_l_m * 0.92)
            # Deep subtle lip parting line & oral commissure dimples at mouth corners.
            part_line = math.exp(-((my / 0.0032) ** 2)) * smoothstep(1.06, 0.10, abs(mx))
            corner_ao = (
                math.exp(-(((mx - 0.96) / 0.14) ** 2 + (my / 0.009) ** 2))
                + math.exp(-(((mx + 0.96) / 0.14) ** 2 + (my / 0.009) ** 2))
            )
            under_lip = math.exp(-(((mx) / 0.72) ** 2 + ((my - (lower_edge + 0.012)) / 0.014) ** 2))
            mouth_ao = clamp(part_line * 0.78 + corner_ao * 0.48 + under_lip * 0.28)
            rr *= 1.0 - 0.56 * mouth_ao
            gg *= 1.0 - 0.62 * mouth_ao
            bb *= 1.0 - 0.60 * mouth_ao
            # Subtle vertical micro-creases on lips for realistic texture.
            lip_crease = (math.sin(mx * 95.0 + pores * 2.0) * 0.5 + 0.5) * lip_m
            # Soft chin crease highlight beneath lower-lip shadow.
            chin_hi = math.exp(-((mx / 0.55) ** 2 + ((v - (mouth_c[1] + 0.068)) / 0.025) ** 2))
            rr += chin_hi * 0.028; gg += chin_hi * 0.022; bb += chin_hi * 0.018

            # Realistic T-zone sheen + glossy lower lip center vs soft matte cheeks.
            t_zone = clamp(
                math.exp(-(((u - nose_tip[0]) / 0.075) ** 2)) * math.exp(-(((v - 0.40) / 0.18) ** 2))
                + math.exp(-(((v - 0.22) / 0.08) ** 2)) * math.exp(-((sx / 0.40) ** 2))
            )
            lip_gloss = lip_l_m * math.exp(-((mx / 0.55) ** 2))
            rough = clamp(lerp(0.66, 0.42, t_zone) + smudge * 0.12 - lip_gloss * 0.34 - lip_u_m * 0.16, 0.24, 0.88)
            ao = clamp(1.0 - sock * 0.32 - lid_ao * 0.36 - nost_ao * 0.55 - mouth_ao * 0.45 - scar * 0.12 - hair_sh * 0.30)

            idx = y * size + x
            hgt[idx] = skin_n * 0.14 + pores * 0.26 - scar * 0.55 - part_line * 0.60 + lip_crease * 0.14 * lip_m
            o = idx * 4
            alb[o] = to_srgb_byte(rr)
            alb[o + 1] = to_srgb_byte(gg)
            alb[o + 2] = to_srgb_byte(bb)
            alb[o + 3] = 255
            orm[o] = int(round(ao * 255.0))
            orm[o + 1] = int(round(rough * 255.0))
            orm[o + 2] = 0
            orm[o + 3] = 255
    return (
        write_png_rgba(size, size, bytes(alb)),
        make_normal_png(hgt, size, size, strength=0.85),
        write_png_rgba(size, size, bytes(orm)),
    )

def gen_gray_green_iris(size: int = 256) -> bytes:
    """Piercing cool ice-gray-green radial iris that reads crisp even under warm sunset key light."""
    rgba = bytearray(size * size * 4)
    for y in range(size):
        ny = 1.0 - (y / (size - 1)) * 2.0
        for x in range(size):
            nx = (x / (size - 1)) * 2.0 - 1.0
            r = math.sqrt(nx * nx + ny * ny)
            phi = math.atan2(ny, nx)
            a = phi + math.sin(r * 11.0 + phi * 5.0) * 0.035
            f1 = math.sin(a * 23.0) * 0.5 + 0.5
            f2 = math.sin(a * 51.0 + 1.2) * 0.5 + 0.5
            f3 = math.sin(a * 97.0 + 2.5) * 0.5 + 0.5
            crypt = (f1 * 0.34 + f2 * 0.40 + f3 * 0.26) ** 1.12
            col = math.exp(-((r - 0.30) ** 2) / 0.015)
            limb = 1.0 - smoothstep(0.62, 0.90, r) * 0.90
            lid = 1.0 - smoothstep(-0.05, 0.62, ny) * 0.50
            lum = (0.42 + 0.68 * crypt) * limb * lid
            # Cool pale ice-sage compensating for warm sunset light so eyes never turn muddy brown!
            rr = clamp(lum * 0.58 + col * 0.14, 0.04, 1.0)
            gg = clamp(lum * 0.92 + col * 0.16, 0.06, 1.0)
            bb = clamp(lum * 0.94 + col * 0.10, 0.07, 1.0)
            o = (y * size + x) * 4
            rgba[o] = int(round(rr * 255))
            rgba[o + 1] = int(round(gg * 255))
            rgba[o + 2] = int(round(bb * 255))
            rgba[o + 3] = 255
    return write_png_rgba(size, size, bytes(rgba))

def gen_hair_card(w: int = 512, h: int = 256) -> bytes:
    """Silky solid-core hair card (rounded smooth roots y=0, pointed wispy tips y=H-1,
    zero checkerboard MSAA dither inside lock body!)."""
    rgba = bytearray(w * h * 4)
    for y in range(h):
        v = y / (h - 1)  # 0 = roots, 1 = wispy tips
        root_taper = smoothstep(0.0, 0.16, v)
        for x in range(w):
            u = x / (w - 1)
            edge_u = smoothstep(0.0, 0.14, u) * smoothstep(1.0, 0.86, u)
            sway = math.sin(v * 3.0 + u * math.tau) * 0.014 * v
            us = clamp(u + sway, 0.0, 1.0)
            s1 = math.sin(us * math.tau * 14.0) * 0.5 + 0.5
            s2 = math.sin(us * math.tau * 31.0 + 1.1) * 0.5 + 0.5
            s3 = math.sin(us * math.tau * 67.0 + 2.7) * 0.5 + 0.5
            strands = s1 * 0.32 + s2 * 0.38 + s3 * 0.30
            tip_len = 0.62 + 0.22 * s1 + 0.12 * s2 + 0.04 * s3
            tip_fade = 1.0 - smoothstep(tip_len - 0.24, tip_len, v)
            # Keep body solid (0.95..1.0) so 4x MSAA alpha-to-coverage never stipples hair gray!
            core_alpha = lerp(0.95, clamp(strands * 1.45), smoothstep(0.55, 0.92, v))
            alpha = clamp(edge_u * lerp(0.65, 1.0, root_taper) * tip_fade * core_alpha * 1.18)
            lum = clamp((0.55 + 0.45 * smoothstep(0.0, 0.35, v)) * (0.58 + 0.42 * strands), 0.32, 1.0)
            b = int(round(lum * 255))
            o = (y * w + x) * 4
            rgba[o] = b; rgba[o + 1] = b; rgba[o + 2] = b
            rgba[o + 3] = int(round(alpha * 255.0))
    return write_png_rgba(w, h, bytes(rgba))

def make_hair_lock(center_fn, width_fn, skull_ctr, segs_u: int = 16, segs_v: int = 3):
    """Build a smoothly arched hair-card lock oriented STRICTLY tangent to the skull
    sphere so ribbons NEVER twist into centipede spikes or accordion strips."""
    pos, nrm, uvs, idx = [], [], [], []
    pts = [center_fn(iu / segs_u) for iu in range(segs_u + 1)]
    cols = segs_v + 1
    for iu in range(segs_u + 1):
        u = iu / segs_u
        p = pts[iu]
        t_raw = vsub(pts[min(segs_u, iu + 1)], pts[max(0, iu - 1)])
        tang = vnorm(t_raw, (0.0, -1.0, 0.0))
        rad_out = vnorm(vsub(p, skull_ctr), (0.0, 0.0, 1.0))
        side = vnorm(vcross(tang, rad_out), (1.0, 0.0, 0.0))
        surf_n = vnorm(vcross(side, tang), rad_out)
        hw = width_fn(u) * 0.5
        for iv in range(segs_v + 1):
            v = iv / segs_v  # 0..1 across lock width
            off = (v - 0.5) * 2.0
            arch = (1.0 - off * off) * hw * 0.24
            pos.append(vadd(vadd(p, vmul(side, off * hw)), vmul(surf_n, arch)))
            nrm.append(vnorm(vadd(surf_n, vmul(side, off * 0.35)), surf_n))
            # v = width -> texture U, u = root->tip -> texture V (wgpu top-down y=0 roots!)
            uvs.append((v, u))
    for iu in range(segs_u):
        for iv in range(segs_v):
            a = iu * cols + iv
            b = a + 1
            c = a + cols
            d = c + 1
            idx.extend((a, b, c, b, d, c))
    return pos, nrm, uvs, idx

# ---------------------------------------------------------------------------
# Geometry builders (clean outward CCW windings)
# ---------------------------------------------------------------------------

def append_tube(pos, nrm, uvs, idx, center_fn, r_fn, segs_u: int, segs_v: int):
    base = len(pos)
    cols = segs_v + 1
    for iu in range(segs_u + 1):
        u = iu / segs_u
        c = center_fn(u)
        c0 = center_fn(max(0.0, u - 0.02))
        c1 = center_fn(min(1.0, u + 0.02))
        t = vnorm(vsub(c1, c0), (1.0, 0.0, 0.0))
        ref = (0.0, 1.0, 0.0) if abs(t[1]) < 0.85 else (0.0, 0.0, 1.0)
        b1 = vnorm(vcross(t, ref), (0.0, 0.0, 1.0))
        b2 = vnorm(vcross(t, b1), (0.0, 1.0, 0.0))
        rad = r_fn(u)
        for iv in range(segs_v + 1):
            v = iv / segs_v
            phi = v * math.tau
            cp, sp = math.cos(phi), math.sin(phi)
            n = vnorm((b1[0] * cp + b2[0] * sp, b1[1] * cp + b2[1] * sp, b1[2] * cp + b2[2] * sp))
            pos.append(vadd(c, vmul(n, rad)))
            nrm.append(n)
            uvs.append((u * 2.0, v))
    for iu in range(segs_u):
        for iv in range(segs_v):
            a = base + iu * cols + iv
            b = a + 1
            c = a + cols
            d = c + 1
            idx.extend((a, b, c, b, d, c))

def make_curved_ribbon(center_fn, width_fn, up_hint, segs_u: int, segs_v: int, uv_scale=(1.0, 1.0)):
    pos, nrm, uvs, idx = [], [], [], []
    cols = segs_v + 1
    for iu in range(segs_u + 1):
        u = iu / segs_u
        c = center_fn(u)
        c0 = center_fn(max(0.0, u - 0.02))
        c1 = center_fn(min(1.0, u + 0.02))
        t = vnorm(vsub(c1, c0), (1.0, 0.0, 0.0))
        side = vnorm(vcross(t, up_hint), (0.0, 1.0, 0.0))
        n = vnorm(vcross(side, t), (0.0, 0.0, 1.0))
        hw = width_fn(u) * 0.5
        for iv in range(segs_v + 1):
            v = iv / segs_v
            s = v * 2.0 - 1.0
            puff = (1.0 - s * s) * hw * 0.22
            pos.append(vadd(vadd(c, vmul(side, s * hw)), vmul(n, puff)))
            nrm.append(vnorm(vadd(n, vmul(side, s * 0.35)), n))
            uvs.append((u * uv_scale[0], v * uv_scale[1]))
    for iu in range(segs_u):
        for iv in range(segs_v):
            a = iu * cols + iv
            b = a + 1
            c = a + cols
            d = c + 1
            idx.extend((a, c, b, b, c, d))
    return pos, nrm, uvs, idx

def make_box(cx, cy, cz, sx, sy, sz):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        ([(-hx,-hy,hz),(hx,-hy,hz),(hx,hy,hz),(-hx,hy,hz)], (0,0,1)),
        ([(hx,-hy,-hz),(-hx,-hy,-hz),(-hx,hy,-hz),(hx,hy,-hz)], (0,0,-1)),
        ([(hx,-hy,hz),(hx,-hy,-hz),(hx,hy,-hz),(hx,hy,hz)], (1,0,0)),
        ([(-hx,-hy,-hz),(-hx,-hy,hz),(-hx,hy,hz),(-hx,hy,-hz)], (-1,0,0)),
        ([(-hx,hy,hz),(hx,hy,hz),(hx,hy,-hz),(-hx,hy,-hz)], (0,1,0)),
        ([(-hx,-hy,-hz),(hx,-hy,-hz),(hx,-hy,hz),(-hx,-hy,hz)], (0,-1,0)),
    ]
    pos, nrm, idx = [], [], []
    for verts, n in faces:
        b = len(pos)
        for vx, vy, vz in verts:
            pos.append((cx + vx, cy + vy, cz + vz))
            nrm.append(n)
        idx.extend((b, b + 1, b + 2, b, b + 2, b + 3))
    return pos, nrm, idx

def make_thick_shell(grid_p, grid_n, grid_uv, su, sv, thick=0.008):
    """Build a closed, solid two-sided curved armor/collar plate from an open grid."""
    pos, nrm, uvs, idx = [], [], [], []
    cols = sv + 1
    # Outer surface
    for i in range(len(grid_p)):
        pos.append(grid_p[i])
        nrm.append(grid_n[i])
        uvs.append(grid_uv[i])
    for iu in range(su):
        for iv in range(sv):
            a = iu * cols + iv
            b = a + 1
            c = a + cols
            d = c + 1
            idx.extend((a, c, b, b, c, d))
    # Inner surface
    base_in = len(pos)
    for i in range(len(grid_p)):
        pos.append(vsub(grid_p[i], vmul(grid_n[i], thick)))
        nrm.append(vmul(grid_n[i], -1.0))
        uvs.append(grid_uv[i])
    for iu in range(su):
        for iv in range(sv):
            a = base_in + iu * cols + iv
            b = a + 1
            c = a + cols
            d = c + 1
            idx.extend((a, b, c, b, d, c))
    return pos, nrm, uvs, idx

def make_sphere(cx, cy, cz, r, segs_u=10, segs_v=6):
    pos, nrm, idx = [], [], []
    cols = segs_u + 1
    for iv in range(segs_v + 1):
        theta = (iv / segs_v) * math.pi
        st, ct = math.sin(theta), math.cos(theta)
        for iu in range(segs_u + 1):
            phi = (iu / segs_u) * math.tau
            sp, cp = math.sin(phi), math.cos(phi)
            n = (st * sp, ct, st * cp)
            pos.append((cx + r * n[0], cy + r * n[1], cz + r * n[2]))
            nrm.append(n)
    for iv in range(segs_v):
        for iu in range(segs_u):
            a = iv * cols + iu
            b = a + 1
            c = a + cols
            d = c + 1
            idx.extend((a, c, b, b, c, d))
    return pos, nrm, idx

def load_canonical_head(height: float = 1.72):
    data = RZM_PATH.read_bytes()
    count = struct.unpack_from("<I", data, 4)[0]
    tcount = struct.unpack_from("<I", data, 8)[0]
    raw_v = [tuple(c / 32767.0 for c in struct.unpack_from("<hhh", data, 12 + i * 6)) for i in range(count)]
    idx_off = 12 + count * 6
    tris = [struct.unpack_from("<HHH", data, idx_off + i * 6) for i in range(tcount)]

    # Keep head, neck, and upper shoulders cleanly for the over-the-shoulder bust.
    def keep_bust(v):
        return v[1] >= 0.72 and abs(v[0]) <= 0.165

    # Strong sculpted warrior face adjustments (sharper jawline, defined cheekbones).
    def sculpt(v):
        x, y, z = v
        # Slightly narrow chin, strengthen cheekbones, sharpen nose bridge slightly.
        if y > 0.86 and y < 0.90 and z > 0.01:
            t_chin = clamp((0.89 - y) / 0.03)
            x *= 1.0 - 0.08 * t_chin
        if y > 0.895 and y < 0.925 and abs(x) > 0.018 and z > 0.005:
            x *= 1.055
            z += 0.0018
        if y > 0.902 and y < 0.930 and abs(x) < 0.009 and z > 0.020:
            z += 0.0012
        return (x * height, y * height, z * height)

    # Rotate head smoothly to stare over her right shoulder directly into camera!
    head_pivot = (0.0, 0.865 * height, 0.0)
    def xform(v):
        p = sculpt(v)
        # Neck twist + strong over-shoulder gaze turn toward camera.
        t_head = smoothstep(0.79 * height, 0.88 * height, p[1])
        yaw = lerp(-0.88, -0.18, t_head)  # body angled ~-50 deg, head turned back to stare at camera!
        pitch = lerp(0.0, -0.04, t_head)
        rel = vsub(p, head_pivot)
        rel = rot_x(rel, pitch)
        rel = rot_y(rel, yaw)
        return vadd(rel, head_pivot)

    vmap = {}
    pos, uvs, idx = [], [], []
    raw_by_new = []
    for a, b, c in tris:
        if not (keep_bust(raw_v[a]) and keep_bust(raw_v[b]) and keep_bust(raw_v[c])):
            continue
        out_tri = []
        for vi in (a, b, c):
            ni = vmap.get(vi)
            if ni is None:
                ni = len(pos)
                vmap[vi] = ni
                rv = raw_v[vi]
                pos.append(xform(rv))
                # Frontal cylindrical/planar UV matching gen_warrior_face_albedo.
                u = clamp((rv[0] / 0.056) * 0.5 + 0.5, 0.01, 0.99)
                vv = clamp((0.975 - rv[1]) / 0.145, 0.01, 0.99)
                uvs.append((u, vv))
                raw_by_new.append(rv)
            out_tri.append(ni)
        idx.extend(out_tri)

    # Smooth area-weighted normals.
    nrm = [[0.0, 0.0, 0.0] for _ in pos]
    for i in range(0, len(idx), 3):
        a, b, c = idx[i], idx[i + 1], idx[i + 2]
        n = vcross(vsub(pos[b], pos[a]), vsub(pos[c], pos[a]))
        for vi in (a, b, c):
            nrm[vi][0] += n[0]
            nrm[vi][1] += n[1]
            nrm[vi][2] += n[2]
    nrm = [vnorm(tuple(n)) for n in nrm]
    # Smooth deeply recessed mouth-corner & nostril-pit normals gently forward so
    # zero inverted pinhole black triangles poke out at lips or nostril wings!
    for i, rv in enumerate(raw_by_new):
        if rv[2] > 0.018 and abs(rv[0]) < 0.022 and 0.878 < rv[1] < 0.912:
            nx, ny, nz = nrm[i]
            if nz < 0.42:
                nrm[i] = vnorm((nx * 0.65, ny * 0.65, max(nz, 0.48)))
    return pos, nrm, uvs, idx, xform, raw_v, head_pivot

# ---------------------------------------------------------------------------
# Assemble full Eclipse Knight hero scene
# ---------------------------------------------------------------------------

def build_scene(out_dir: pathlib.Path) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    height = 1.72

    # Cool overcast stormy slate-blue twilight sky with dramatic dark shadows.
    hdr_path = out_dir / "eclipse-twilight.hdr"
    def sky_rgb(dx, dy, dz):
        zen = (0.09, 0.13, 0.21)
        hor = (0.28, 0.34, 0.44)
        gnd = (0.04, 0.06, 0.10)
        if dy >= 0.0:
            t = dy ** 0.55
            r = lerp(hor[0], zen[0], t)
            g = lerp(hor[1], zen[1], t)
            b = lerp(hor[2], zen[2], t)
        else:
            t = (-dy) ** 0.65
            r = lerp(hor[0], gnd[0], t)
            g = lerp(hor[1], gnd[1], t)
            b = lerp(hor[2], gnd[2], t)
        # Blazing warm amber-gold sunset slit low on far LEFT (-X, -Z) backlighting her braid & collar!
        sun_dir = vnorm((-0.90, 0.10, -0.42))
        sdot = max(0.0, dx * sun_dir[0] + dy * sun_dir[1] + dz * sun_dir[2])
        glow = (sdot ** 6.0) * 1.9 + (sdot ** 28.0) * 4.2
        horizon_slit = math.exp(-((dy - 0.04) / 0.14) ** 2) * (sdot ** 3.0) * 1.6
        r += (glow + horizon_slit) * 1.00
        g += (glow + horizon_slit) * 0.48
        b += (glow + horizon_slit) * 0.14
        return (r, g, b)
    write_radiance_hdr(hdr_path, 256, 128, sky_rgb)

    # 2. Load canonical head FIRST so exact landmark UVs drive face painting (zero offset!).
    h_pos, h_nrm, h_uv, h_idx, xform, raw_v, head_pivot = load_canonical_head(height)
    def rv_to_uv(rv):
        return (
            clamp((rv[0] / 0.056) * 0.5 + 0.5, 0.01, 0.99),
            clamp((0.975 - rv[1]) / 0.145, 0.01, 0.99),
        )
    def uv_mid(*ids):
        us = [rv_to_uv(raw_v[i])[0] for i in ids]
        vs = [rv_to_uv(raw_v[i])[1] for i in ids]
        return (sum(us) / len(us), sum(vs) / len(vs))
    eye_l_uv = uv_mid(13360, 7780, 7787, 7774)
    eye_r_uv = uv_mid(6764, 1088, 1095, 1082)
    brow_l_uv = uv_mid(7006, 7002, 6998, 7005, 11869)
    brow_r_uv = uv_mid(233, 229, 224, 232, 5261)
    mouth_c_uv = rv_to_uv((0.0, 0.8868, 0.025))
    mouth_hw_uv = abs(rv_to_uv((0.0132, 0.8868, 0.025))[0] - mouth_c_uv[0])
    nose_tip_uv = rv_to_uv((0.0, 0.9035, 0.036))
    chin_y_uv = rv_to_uv((0.0, 0.8655, 0.022))[1]
    lm = {
        "eye_l": eye_l_uv, "eye_r": eye_r_uv,
        "brow_l": brow_l_uv, "brow_r": brow_r_uv,
        "nose_tip": nose_tip_uv,
        "mouth_c": mouth_c_uv, "mouth_hw": mouth_hw_uv,
        "chin_y": chin_y_uv,
    }

    # Generate all custom PBR PNG textures (high-res 1K pauldron, 768 face, 512 wool/steel/hair, 256 iris/brow!).
    ec_alb, ec_nrm, ec_orm = gen_eclipse_pauldron_pbr(1024)
    wl_alb, wl_nrm, wl_orm = gen_crimson_wool_pbr(512)
    st_alb, st_nrm, st_orm = gen_dark_steel_pbr(512)
    fc_alb, fc_nrm, fc_orm = gen_warrior_face_pbr(768, lm=lm)
    iris_png = gen_gray_green_iris(256)
    hair_png = gen_hair_card(512, 256)
    brow_png = gen_brow_card(256, 64)

    images = [base64.b64encode(b).decode("ascii") for b in (
        fc_alb, ec_alb, ec_nrm, ec_orm, wl_alb, wl_nrm, wl_orm,
        st_alb, st_nrm, st_orm, iris_png, hair_png, fc_nrm, fc_orm, brow_png
    )]
    IMG_FACE, IMG_EC_A, IMG_EC_N, IMG_EC_O = 0, 1, 2, 3
    IMG_WL_A, IMG_WL_N, IMG_WL_O = 4, 5, 6
    IMG_ST_A, IMG_ST_N, IMG_ST_O = 7, 8, 9
    IMG_IRIS, IMG_HAIR = 10, 11
    IMG_FC_N, IMG_FC_O, IMG_BROW = 12, 13, 14

    objects = []

    def add_mesh(oid, pos, nrm, idx, color, rough=0.5, metal=0.0, uvs=None,
                 bcol_img=None, bcol_filter="nearest", alpha_cutoff=None,
                 nrm_img=None, nrm_scale=1.0, orm_img=None):
        # Filter degenerate triangles and compact unreferenced vertices safely.
        clean_idx = []
        for i in range(0, len(idx), 3):
            a, b, c = idx[i], idx[i + 1], idx[i + 2]
            cr = vcross(vsub(pos[b], pos[a]), vsub(pos[c], pos[a]))
            if vdot(cr, cr) > 1e-11:
                clean_idx.extend((a, b, c))
        if not clean_idx:
            return
        remap = {}
        c_pos, c_nrm, c_uv, c_idx = [], [], ([] if uvs is not None else None), []
        for vi in clean_idx:
            ni = remap.get(vi)
            if ni is None:
                ni = len(c_pos)
                remap[vi] = ni
                c_pos.append(pos[vi])
                c_nrm.append(vnorm(nrm[vi], (0.0, 1.0, 0.0)))
                if c_uv is not None:
                    c_uv.append(uvs[vi])
            c_idx.append(ni)
        pos, nrm, uvs, idx = c_pos, c_nrm, c_uv, c_idx
        # Round BEFORE tangent computation so authored NORMAL/TANGENT frames stay exact.
        pos = [[round(c, 4) for c in p] for p in pos]
        nrm = [list(vnorm(n, (0.0, 1.0, 0.0))) for n in nrm]
        nrm = [[round(c, 5) for c in n] for n in nrm]
        geom = {
            "kind": "mesh",
            "positions": pos,
            "normals": nrm,
            "indices": idx,
        }
        if uvs is not None:
            uvs = [[round(c, 4) for c in u] for u in uvs]
            geom["uv"] = uvs
        obj = {
            "id": oid,
            "position": [0.0, 0.0, 0.0],
            "geometry": geom,
            "material": {"base_color": list(color), "roughness": max(0.04, min(1.0, rough)), "metallic": metal},
        }
        if bcol_img is not None:
            tex = {"image": bcol_img, "filter": bcol_filter, "alpha_factor": 1.0}
            if alpha_cutoff is not None:
                tex["alpha_cutoff"] = alpha_cutoff
            obj["base_color_texture"] = tex
        if nrm_img is not None and uvs is not None:
            tans = compute_tangents(pos, [tuple(vnorm(n, (0.0, 1.0, 0.0))) for n in nrm], uvs, idx)
            # Guard against opposite handedness inside thick shells: ensure valid orthonormal frame.
            ok_tan = True
            for k in range(0, len(idx), 3):
                a, b, c = idx[k], idx[k + 1], idx[k + 2]
                sa, sb, sc = tans[a][3], tans[b][3], tans[c][3]
                if sa != sb or sb != sc:
                    ok_tan = False
                    break
            if ok_tan:
                obj["normal_texture"] = {
                    "image": nrm_img,
                    "scale": nrm_scale,
                    "tangents_f32le": pack_tangents(tans),
                }
        if orm_img is not None:
            obj["metallic_roughness_texture"] = {"image": orm_img}
        objects.append(obj)

    # 3. Canonical deformed female warrior bust with exact-UV 768 PBR face (painted lips, nostrils, eye AO, scar!).
    add_mesh("warrior_head", h_pos, h_nrm, h_idx, (0.94, 0.86, 0.82),
             rough=1.0, metal=0.0, uvs=h_uv, bcol_img=IMG_FACE, bcol_filter="nearest",
             nrm_img=IMG_FC_N, nrm_scale=0.65, orm_img=IMG_FC_O)

    # 4. Piercing gray-green eyes with FULL SEALED upper & lower lash frames (ZERO corner holes!)
    # and sharp glossy HDR catchlights (rough=0.025).
    eye_sets = [
        ([13360, 7780, 7787, 7774], False), # +X (anatomical left)
        ([6764, 1088, 1095, 1082], True),   # -X (anatomical right)
    ]
    for ei, (ids, mirror) in enumerate(eye_sets):
        inner = xform(raw_v[ids[0]])
        outer = xform(raw_v[ids[1]])
        lower = xform(raw_v[ids[2]])
        upper = xform(raw_v[ids[3]])
        horiz = vsub(inner, outer) if mirror else vsub(outer, inner)
        w = math.sqrt(vdot(horiz, horiz))
        right = vmul(horiz, 1.0 / w)
        raw_up = vsub(upper, lower)
        up = vnorm(vsub(raw_up, vmul(right, vdot(raw_up, right))), (0, 1, 0))
        fwd = vnorm(vcross(right, up), (0, 0, 1))
        rad = w * 0.56
        # Seat eyeball properly so bright gray-green iris & sclera fill aperture cleanly (NEVER buried inside head!).
        ctr = vsub(vmul(vadd(lower, upper), 0.5), vmul(fwd, rad * 0.60))

        def eye_patch(t_list, segs=24, rad_boost=0.0):
            ep, en, euv, eix = [], [], [], []
            rr_ball = rad + rad_boost
            for ti, td in enumerate(t_list):
                tr = math.radians(td)
                st, ct = math.sin(tr), math.cos(tr)
                rr = clamp((td - 6.0) / 25.0, 0.06, 0.98)
                for s in range(segs):
                    ph = s * math.tau / segs
                    sp, cp = math.sin(ph), math.cos(ph)
                    n = vnorm(vadd(vmul(fwd, ct), vmul(vadd(vmul(right, cp), vmul(up, sp)), st)))
                    ep.append(vadd(ctr, vmul(n, rr_ball)))
                    en.append(n)
                    euv.append((clamp(0.5 + rr * 0.48 * cp, 0.01, 0.99), clamp(0.5 - rr * 0.48 * sp, 0.01, 0.99)))
            for ri in range(len(t_list) - 1):
                r0, r1 = ri * segs, (ri + 1) * segs
                for s in range(segs):
                    nx = (s + 1) % segs
                    a, b, c, d = r0 + s, r0 + nx, r1 + s, r1 + nx
                    eix.extend((a, c, b, b, c, d))
            return ep, en, euv, eix

        sp, sn, _, si = eye_patch([27.0, 50.0, 76.0, 106.0], rad_boost=0.0)
        add_mesh(f"sclera_{ei}", sp, sn, si, (0.76, 0.78, 0.80), rough=0.04)
        ip, in_, iuv, ii = eye_patch([8.0, 17.5, 27.5], rad_boost=0.00045)
        add_mesh(f"iris_{ei}", ip, in_, ii, (0.76, 0.96, 0.92), rough=0.025,
                 uvs=iuv, bcol_img=IMG_IRIS, bcol_filter="linear")
        pp, pn, _, pi = eye_patch([1.5, 4.8, 8.4], rad_boost=0.00070)
        add_mesh(f"pupil_{ei}", pp, pn, pi, (0.005, 0.005, 0.007), rough=0.02)

        # Two-sided curved lash frames wrapping tightly along upper & lower eyelid rim!
        def build_lid(is_upper: bool):
            lp, ln, _, li = [], [], [], []
            segs_l = 14
            for s in range(segs_l + 1):
                u = s / segs_l
                ang = lerp(-0.46 * math.pi, 0.46 * math.pi, u)
                # Follow eyeball dome curve right around eye aperture (never buried inside!).
                c_pos = vadd(
                    vadd(ctr, vmul(right, math.sin(ang) * rad * 0.90)),
                    vmul(up, (1.0 if is_upper else -1.0) * math.cos(ang) * rad * (0.34 if is_upper else 0.30)),
                )
                p_in = vadd(c_pos, vmul(fwd, rad * (0.86 - 0.24 * math.sin(ang) ** 2)))
                hh = rad * ((0.11 + 0.08 * math.cos(ang)) if is_upper else (0.045 + 0.025 * math.cos(ang)))
                p_out = vadd(p_in, vmul(up, hh if is_upper else -hh))
                lp.append(p_in if is_upper else p_out)
                lp.append(p_out if is_upper else p_in)
                n_l = vnorm(vadd(fwd, vmul(up, 0.15 if is_upper else -0.15)), fwd)
                ln.extend((n_l, n_l))
            for s in range(segs_l):
                b0 = s * 2
                v0, v1, v2 = lp[b0], lp[b0 + 2], lp[b0 + 1]
                if vdot(vcross(vsub(v1, v0), vsub(v2, v0)), fwd) >= 0.0:
                    li.extend((b0, b0 + 2, b0 + 1, b0 + 1, b0 + 2, b0 + 3))
                else:
                    li.extend((b0, b0 + 1, b0 + 2, b0 + 1, b0 + 3, b0 + 2))
            return lp, ln, li
        up_p, up_n, up_i = build_lid(True)
        add_mesh(f"lash_up_{ei}", up_p, up_n, up_i, (0.008, 0.006, 0.006), rough=0.45)
        lo_p, lo_n, lo_i = build_lid(False)
        add_mesh(f"lash_lo_{ei}", lo_p, lo_n, lo_i, (0.020, 0.015, 0.013), rough=0.52)

    # Tapered, arched, LOWERED fierce eyebrow hair-stroke alpha-MASK cards (intense stare!).
    brow_sets = [
        ([7006, 7002, 6998, 7005, 11869], False, False),
        ([233, 229, 224, 232, 5261], True, True),  # viewer's left brow with thin scar notch
    ]
    for bi, (bids, mirror, has_scar) in enumerate(brow_sets):
        bp = [xform(raw_v[i]) for i in bids]
        segs = [(0.0, 0.48), (0.54, 1.0)] if has_scar else [(0.0, 1.0)]
        for si, (u0, u1) in enumerate(segs):
            def sample_b(t, bp=bp, u0=u0, u1=u1):
                u = lerp(u0, u1, t)
                idx_f = u * 4.0
                k = min(3, int(idx_f))
                f = idx_f - k
                p = vadd(vmul(bp[k], 1.0 - f), vmul(bp[k + 1], f))
                # Full arched brow hugging curved forehead cleanly out to the tail (NEVER tucked inside skin!).
                arch_y = -0.0018 * (1.0 - u) + math.sin(u * math.pi) * 0.0016
                proud_z = lerp(0.0042, 0.0072, u * u)
                return vadd(p, (0.0, -0.0006 + arch_y, proud_z))
            pos_b, nrm_b, uv_b, idx_b = [], [], [], []
            su_b = 10
            for iu in range(su_b + 1):
                t = iu / su_b
                u = lerp(u0, u1, t)
                p = sample_b(t)
                half_h = 0.0044 * (1.0 - 0.56 * (u ** 1.5)) * (0.78 + 0.30 * smoothstep(0.0, 0.14, u))
                p_bot = (p[0], p[1] - half_h * 0.72, p[2])
                p_top = (p[0], p[1] + half_h * 1.10, p[2] - 0.0008)
                pos_b.extend((p_bot, p_top))
                nb = vnorm((0.0, 0.10, 1.0))
                nrm_b.extend((nb, nb))
                uv_b.extend(((u, 0.02), (u, 0.98)))
            for iu in range(su_b):
                b0 = iu * 2
                v0, v1, v2 = pos_b[b0], pos_b[b0 + 2], pos_b[b0 + 1]
                if vcross(vsub(v1, v0), vsub(v2, v0))[2] >= 0.0:
                    idx_b.extend((b0, b0 + 2, b0 + 1, b0 + 1, b0 + 2, b0 + 3))
                else:
                    idx_b.extend((b0, b0 + 1, b0 + 2, b0 + 1, b0 + 3, b0 + 2))
            add_mesh(f"brow_{bi}_{si}", pos_b, nrm_b, idx_b, (0.012, 0.009, 0.008), rough=0.56,
                     uvs=uv_b, bcol_img=IMG_BROW, bcol_filter="nearest", alpha_cutoff=0.40)

    # Gold ear cuff on her visible right ear (-X before head yaw).
    ear_p = xform((-0.049, 0.922 * height, -0.003))
    cuff_p, cuff_n, cuff_uv, cuff_ix = [], [], [], []
    append_tube(
        cuff_p, cuff_n, cuff_uv, cuff_ix,
        lambda u: vadd(ear_p, (math.cos(u * math.tau * 0.78 - 0.8) * 0.009, (u - 0.5) * 0.006, math.sin(u * math.tau * 0.78 - 0.8) * 0.009)),
        lambda u: 0.0040,
        12, 8,
    )
    add_mesh("ear_cuff", cuff_p, cuff_n, cuff_ix, (0.85, 0.62, 0.24), rough=0.22, metal=0.96)

    # 5. FULL ENVELOPING DARK ESPRESSO HAIR DOME + SCALP-TANGENT LOCKS + HUGGING 3-STRAND BRAID
    # + SILKY SILVER STREAK + FINE WISPS (ZERO bald patch, ZERO Lego cut, ZERO centipede teeth!).
    hp_c = vadd(head_pivot, (0.0, 0.116, -0.012))
    h_yaw = -0.18
    def hx(local):
        return vadd(rot_y(local, h_yaw), hp_c)

    # Inner SOLID rich dark hair dome wrapping lower around temples & nape (ZERO bald patch!).
    dp, dn, duv, dix = [], [], [], []
    segs_s, segs_r = 40, 18
    for ir in range(segs_r + 1):
        u = ir / segs_r
        for isg in range(segs_s + 1):
            ph = (isg / segs_s) * math.tau - math.pi
            sp, cp = math.sin(ph), math.cos(ph)
            # cp=1 front forehead, cp=0 sides/temples, cp=-1 nape
            front = clamp(cp * 0.5 + 0.5)
            temple = math.exp(-((abs(cp) - 0.18) / 0.34) ** 2)
            max_th = lerp(2.38, 1.04, front) + temple * 0.28
            th_eff = 0.04 + u * (max_th - 0.04)
            ste, cte = math.sin(th_eff), math.cos(th_eff)
            wave = 1.0 + 0.032 * math.sin(ph * 13.0 + u * 2.0) + 0.016 * math.cos(ph * 27.0 - u * 1.4)
            rx_h, ry_h, rz_h = 0.098 * wave, 0.118 * wave, 0.112 * wave
            loc = (rx_h * ste * sp, ry_h * cte, rz_h * ste * cp)
            p = hx(loc)
            n = vnorm(rot_y((ste * sp / rx_h, cte / ry_h, ste * cp / rz_h), h_yaw))
            dp.append(p); dn.append(n); duv.append((isg / segs_s * 3.0, u))
    cols = segs_s + 1
    for ir in range(segs_r):
        for isg in range(segs_s):
            a = ir * cols + isg
            dix.extend((a, a + cols, a + 1, a + 1, a + cols, a + cols + 1))
    add_mesh("hair_dome", dp, dn, dix, (0.015, 0.011, 0.010), rough=0.46)

    # Swept dark-espresso parted hair locks curving smoothly OFF forehead down both temples
    # (ZERO square front cardboard flaps, ZERO top-corner horns!).
    hair_lock_defs = []
    # Left & right swept temple curtains cleanly parting away from center forehead.
    for side_s in (-1.0, 1.0):
        for k in range(8):
            frac = k / 7.0
            a0 = side_s * lerp(0.14, 0.92, frac)
            a1 = side_s * lerp(0.68, 1.58, frac)
            y0 = lerp(0.072, 0.048, frac)
            y1 = lerp(-0.025, -0.105, frac)
            r_l = lerp(0.095, 0.101, frac * 0.6)
            hair_lock_defs.append((a0, a1, y0, y1, r_l, lerp(0.028, 0.036, frac % 1.0)))
    # Delicate cheek-framing longer strands hugging jaw silhouette.
    for a0, a1, y0, y1, r_l, w_l in [
        (0.68, 0.94, 0.052, -0.115, 0.099, 0.018),
        (-0.74, -1.00, 0.048, -0.118, 0.099, 0.018),
        (0.84, 1.15, 0.040, -0.098, 0.102, 0.020),
        (-0.90, -1.24, 0.038, -0.104, 0.102, 0.020),
    ]:
        hair_lock_defs.append((a0, a1, y0, y1, r_l, w_l))

    for li_h, (a0, a1, y0, y1, r_l, w_l) in enumerate(hair_lock_defs):
        lp, ln, luv, lix = make_hair_lock(
            lambda u, a0=a0, a1=a1, y0=y0, y1=y1, r=r_l: hx((
                math.sin(lerp(a0, a1, u)) * (lerp(r - 0.010, r + 0.005, math.sin(u * math.pi * 0.65))),
                lerp(y0, y1, u) + math.sin(u * 3.8) * 0.0025,
                math.cos(lerp(a0, a1, u)) * (lerp(r - 0.010, r + 0.005, math.sin(u * math.pi * 0.65))),
            )),
            lambda u, w=w_l: w * (1.0 - 0.42 * u),
            hp_c, 14, 3,
        )
        add_mesh(f"hair_lock_{li_h}", lp, ln, lix, (0.008, 0.006, 0.006), rough=0.56,
                 uvs=luv, bcol_img=IMG_HAIR, bcol_filter="nearest", alpha_cutoff=0.40)

    # Refined delicate 3-strand BRAIDED CROWN hugging skull closely (NO floating sausage!).
    bp_all, bn_all, buv_all, bix_all = [], [], [], []
    for strand in range(3):
        phase = strand * math.tau / 3.0
        def braid_c(u, phase=phase):
            ang = lerp(-0.52, -2.52, u)
            elev = lerp(0.86, -0.30, u)
            base_r = 0.095 + 0.007 * math.sin(u * math.pi)
            twist = u * 18.0 * math.pi + phase
            bx_l = math.sin(ang) * base_r + math.cos(twist) * 0.008
            by_l = elev * 0.092 + math.sin(twist) * 0.009
            bz_l = math.cos(ang) * base_r + math.sin(twist) * 0.007
            return hx((bx_l, by_l, bz_l))
        append_tube(bp_all, bn_all, buv_all, bix_all, braid_c, lambda u: 0.0115 * (0.88 + 0.18 * math.sin(u * math.pi)), 44, 8)
    add_mesh("hair_braid_crown", bp_all, bn_all, bix_all, (0.014, 0.011, 0.010), rough=0.48)

    # SIGNATURE SILVER-WHITE TEMPLE STREAK tucked snugly into dome at roots (zero flat paper bar!).
    for si_s, (a0, a1, y0, y1, r_s, w_s) in enumerate([
        (-0.34, -1.42, 0.070, -0.056, 0.095, 0.019),
        (-0.42, -1.55, 0.062, -0.070, 0.099, 0.016),
        (-0.28, -1.24, 0.074, -0.032, 0.094, 0.014),
        (-0.50, -1.62, 0.054, -0.082, 0.101, 0.013),
    ]):
        svp, svn, svuv, svix = make_hair_lock(
            lambda u, a0=a0, a1=a1, y0=y0, y1=y1, r=r_s: hx((
                math.sin(lerp(a0, a1, u)) * (lerp(r - 0.011, r + 0.006, math.sin(u * math.pi * 0.68))),
                lerp(y0, y1, u) + math.sin(u * 4.2) * 0.0025,
                math.cos(lerp(a0, a1, u)) * (lerp(r - 0.011, r + 0.006, math.sin(u * math.pi * 0.68))),
            )),
            lambda u, w=w_s: w * (1.0 - 0.42 * u),
            hp_c, 16, 3,
        )
        add_mesh(f"hair_silver_{si_s}", svp, svn, svix, (0.58, 0.60, 0.65), rough=0.56,
                 uvs=svuv, bcol_img=IMG_HAIR, bcol_filter="nearest", alpha_cutoff=0.40)

    # Delicate backlit cheek/jaw flyaway wisps (fine natural strands hugging face!).
    for wi, (a0, a1, y0, y1, rad_w) in enumerate([
        (0.66, 0.88, 0.065, -0.095, 0.102),
        (0.80, 1.04, 0.050, -0.082, 0.105),
        (-0.76, -1.04, 0.045, -0.105, 0.102),
        (-0.94, -1.25, 0.058, -0.090, 0.106),
    ]):
        wp, wn, wuv, wix = make_hair_lock(
            lambda u, a0=a0, a1=a1, y0=y0, y1=y1, r=rad_w: hx((
                math.sin(lerp(a0, a1, u)) * (r + 0.010 * math.sin(u * math.pi)),
                lerp(y0, y1, u) + math.sin(u * 4.8) * 0.005,
                math.cos(lerp(a0, a1, u)) * (r + 0.010 * math.sin(u * math.pi)),
            )),
            lambda u: 0.012 * (1.0 - 0.58 * u),
            hp_c, 14, 2,
        )
        add_mesh(f"hair_wisp_{wi}", wp, wn, wix, (0.030, 0.022, 0.019), rough=0.56,
                 uvs=wuv, bcol_img=IMG_HAIR, bcol_filter="nearest", alpha_cutoff=0.42)

    # 6. High stiff CRIMSON VELVET COLLAR smoothly curving behind her jaw & cheek (no stiff side wing!).
    cp_g, cn_g, cuv_g = [], [], []
    su_c, sv_c = 28, 10
    for iu in range(su_c + 1):
        u = iu / su_c
        # Smooth continuous horseshoe hugging back of neck around left jaw & dipping cleanly at chest.
        ang = lerp(-2.75, 0.32, u)
        for iv in range(sv_c + 1):
            v = iv / sv_c
            flare = 0.088 + v * 0.036 + math.sin(u * math.pi) * 0.010
            # Lower in front so full chin/neck breathe, softly flared up behind her ear/nape.
            t_back = math.sin(u * math.pi * 0.90)
            h_col = 1.385 + v * lerp(0.055, 0.118, t_back)
            x = math.sin(ang) * flare + 0.008
            z = math.cos(ang) * flare - 0.014
            cp_g.append((x, h_col, z))
            cn_g.append(vnorm((math.sin(ang), -0.10, math.cos(ang))))
            cuv_g.append((u * 1.4, v * 0.8))
    cp_p, cp_n, cp_uv, cp_ix = make_thick_shell(cp_g, cn_g, cuv_g, su_c, sv_c, thick=0.010)
    add_mesh("crimson_collar", cp_p, cp_n, cp_ix, (0.76, 0.56, 0.56), rough=0.92,
             uvs=cp_uv, bcol_img=IMG_WL_A, nrm_img=IMG_WL_N, nrm_scale=0.55, orm_img=IMG_WL_O)

    # Heavy draped CRIMSON CLOAK sweeping behind neck & completely filling lower-left frame!
    clp_g, cln_g, cluv_g = [], [], []
    su_k, sv_k = 30, 18
    for iu in range(su_k + 1):
        u = iu / su_k
        for iv in range(sv_k + 1):
            v = iv / sv_k
            fold = math.sin(u * 16.0 + v * 4.5) * 0.022 + math.sin(u * 28.0 - v * 2.2) * 0.010
            x = lerp(-0.62, 0.30, u) - v * 0.12
            y = lerp(1.425, 0.72, v) + math.sin(u * math.pi) * 0.042 + fold * 0.25
            z = lerp(-0.10, 0.09, u) - v * 0.04 + fold
            clp_g.append((x, y, z))
            cln_g.append(vnorm((math.cos(u * 16.0) * 0.30, 0.42, 0.85)))
            cluv_g.append((u * 2.0, v * 1.6))
    kp_p, kp_n, kp_uv, kp_ix = make_thick_shell(clp_g, cln_g, cluv_g, su_k, sv_k, thick=0.014)
    add_mesh("crimson_cloak", kp_p, kp_n, kp_ix, (0.70, 0.52, 0.52), rough=0.94,
             uvs=kp_uv, bcol_img=IMG_WL_A, nrm_img=IMG_WL_N, nrm_scale=0.72, orm_img=IMG_WL_O)

    # Solid blackened-steel CUIRASS / UNDER-ARMOR slab closing 100% of lower-right gaps!
    cg_g, cg_n, cg_uv = [], [], []
    for iu in range(17):
        uu = iu / 16.0
        for iv in range(11):
            vv = iv / 10.0
            cg_g.append((lerp(-0.08, 0.46, uu), lerp(1.32, 0.78, vv), 0.13 + math.sin(uu * math.pi) * 0.09))
            cg_n.append(vnorm((lerp(-0.2, 0.4, uu), 0.15, 0.92)))
            cg_uv.append((uu * 1.6, vv * 1.4))
    cp2_p, cp2_n, cp2_uv, cp2_ix = make_thick_shell(cg_g, cg_n, cg_uv, 16, 10, thick=0.016)
    add_mesh("steel_cuirass_backing", cp2_p, cp2_n, cp2_ix, (1.0, 1.0, 1.0),
             rough=1.0, metal=1.0, uvs=cp2_uv,
             bcol_img=IMG_ST_A, nrm_img=IMG_ST_N, nrm_scale=1.0, orm_img=IMG_ST_O)

    # 7. HERO BLACKENED-STEEL PAULDRON with raised GOLD ECLIPSE SUNBURST emblem in foreground!
    pp_g, pn_g, puv_g = [], [], []
    su_p, sv_p = 28, 20
    p_ctr = (0.148, 1.305, 0.145)
    for iu in range(su_p + 1):
        u = iu / su_p
        az = lerp(0.55, 2.55, u)
        for iv in range(sv_p + 1):
            v = iv / sv_p
            el = lerp(0.24, 1.50, v)
            r = 0.198 + 0.022 * math.sin(v * math.pi)
            loc = (r * math.sin(el) * math.cos(az), r * math.cos(el) * 0.90, r * math.sin(el) * math.sin(az))
            p = vadd(loc, p_ctr)
            n = vnorm(loc)
            pp_g.append(p); pn_g.append(n); puv_g.append((u, v))
    p_pos, p_nrm, p_uv, p_ix = make_thick_shell(pp_g, pn_g, puv_g, su_p, sv_p, thick=0.016)
    add_mesh("eclipse_pauldron", p_pos, p_nrm, p_ix, (1.0, 1.0, 1.0),
             rough=1.0, metal=1.0, uvs=p_uv,
             bcol_img=IMG_EC_A, nrm_img=IMG_EC_N, nrm_scale=1.35, orm_img=IMG_EC_O)

    # Solid articulated blackened steel gorget & upper-arm lames filling lower-right armor completely!
    for li, (yc, rc, hc, zoff, cx_l) in enumerate([
        (1.405, 0.142, 0.095, 0.016, 0.0),    # gorget neck ring
        (1.205, 0.215, 0.115, 0.185, 0.165),  # upper arm lame 1
        (1.120, 0.215, 0.115, 0.190, 0.165),  # upper arm lame 2
        (1.035, 0.220, 0.125, 0.195, 0.165),  # upper arm lame 3
        (0.945, 0.225, 0.145, 0.200, 0.165),  # lower vambrace edge
    ]):
        lg, ln, luv = [], [], []
        for iu in range(21):
            uu = iu / 20.0
            ang = lerp(-2.2, 1.4, uu) if li == 0 else lerp(-1.8, 1.9, uu)
            for iv in range(7):
                vv = iv / 6.0
                rr = rc + vv * 0.008
                px = cx_l + math.sin(ang) * rr
                py = yc - vv * hc
                pz = zoff + math.cos(ang) * rr * 0.78
                lg.append((px, py, pz))
                ln.append(vnorm((math.sin(ang), 0.12, math.cos(ang))))
                luv.append((uu * 2.0, vv * 0.6))
        ap, an, auv, aix = make_thick_shell(lg, ln, luv, 20, 6, thick=0.012)
        add_mesh(f"armor_lame_{li}", ap, an, aix, (1.0, 1.0, 1.0),
                 rough=1.0, metal=1.0, uvs=auv,
                 bcol_img=IMG_ST_A, nrm_img=IMG_ST_N, nrm_scale=1.0, orm_img=IMG_ST_O)

    # Raised brass rivets accenting the gorget & lame border.
    for ri, rp in enumerate([
        (-0.07, 1.385, 0.12), (0.02, 1.375, 0.13), (0.09, 1.22, 0.25),
        (0.16, 1.19, 0.28), (0.23, 1.17, 0.26), (0.11, 1.14, 0.25),
    ]):
        sp, sn, si = make_sphere(rp[0], rp[1], rp[2], 0.0085, 8, 5)
        add_mesh(f"rivet_{ri}", sp, sn, si, (0.82, 0.60, 0.22), rough=0.26, metal=0.96)

    # 8. Sculpted misty Gothic citadel spires & jagged snowy mountain peaks (zero boxy blocks!).
    def add_spire(sid, cx, cy, cz, r_bot, h, col):
        sp, sn, si = [], [], []
        segs = 8
        apex = (cx, cy + h, cz)
        for i in range(segs):
            a0 = i * math.tau / segs
            a1 = (i + 1) * math.tau / segs
            p0 = (cx + math.cos(a0) * r_bot, cy, cz + math.sin(a0) * r_bot)
            p1 = (cx + math.cos(a1) * r_bot, cy, cz + math.sin(a1) * r_bot)
            n = vnorm(vcross(vsub(p1, p0), vsub(apex, p0)))
            b = len(sp)
            sp.extend((p0, p1, apex)); sn.extend((n, n, n)); si.extend((b, b + 1, b + 2))
        add_mesh(sid, sp, sn, si, col, rough=0.94)

    add_spire("citadel_main", 0.96, 1.25, -2.7, 0.12, 0.98, (0.11, 0.14, 0.20))
    add_spire("citadel_l", 0.80, 1.22, -2.75, 0.09, 0.66, (0.13, 0.16, 0.23))
    add_spire("citadel_r", 1.12, 1.20, -2.75, 0.09, 0.58, (0.12, 0.15, 0.22))
    add_spire("citadel_far", 0.66, 1.15, -2.85, 0.10, 0.48, (0.17, 0.21, 0.28))
    add_spire("mtn_left", -1.15, 0.85, -3.2, 0.95, 1.05, (0.20, 0.25, 0.34))
    add_spire("mtn_mid", -0.25, 0.78, -3.4, 1.05, 0.92, (0.24, 0.29, 0.38))
    add_spire("mtn_right", 0.95, 0.80, -3.1, 1.10, 1.02, (0.19, 0.24, 0.33))
    # Tiny glowing warm amber citadel window dots!
    for wi, (wx, wy, wz) in enumerate([
        (0.95, 1.66, -2.62), (0.98, 1.56, -2.60), (0.81, 1.48, -2.67),
        (0.93, 1.42, -2.58), (0.72, 1.32, -2.76),
    ]):
        wp, wn, wi_ = make_box(wx, wy, wz, 0.015, 0.026, 0.010)
        add_mesh(f"castle_win_{wi}", wp, wn, wi_, (1.0, 0.58, 0.18), rough=0.20)

    # 9. Subtle drifting distant snow specks (no hard ping-pong balls in front of face!).
    for fi in range(28):
        u = hash2(fi, 11)
        v = hash2(fi, 29)
        w = hash2(fi, 47)
        fx = lerp(-0.82, 0.86, u)
        fy = lerp(1.06, 1.98, v)
        fz = lerp(-0.65, -2.40, w)
        fr = 0.0018 + 0.0028 * hash2(fi, 63)
        fp, fn, fix = make_sphere(fx, fy, fz, fr, 6, 4)
        add_mesh(f"snow_{fi}", fp, fn, fix, (0.94, 0.96, 1.0), rough=0.80)

    scene = {
        "version": 1,
        "images": images,
        "camera": {
            "eye": [-0.04, 1.565, 1.06],
            "target": [0.02, 1.495, 0.02],
            "fov_y_deg": 33.0,
        },
        # Dramatic low golden sunset rim-key from far left backlighting braid, silver streak & collar!
        "light": {
            "direction": [-0.84, 0.30, 0.45],
            "color": [1.0, 0.72, 0.44],
            "intensity": 3.40,
        },
        "objects": objects,
    }
    scene_path = out_dir / "eclipse-knight.scene.json"
    scene_path.write_text(json.dumps(scene, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {scene_path} ({scene_path.stat().st_size} B, {len(objects)} objects, {len(images)} images)")
    return scene_path

if __name__ == "__main__":
    import sys
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "scratch_eclipse"
    build_scene(out)
