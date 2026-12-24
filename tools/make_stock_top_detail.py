#!/usr/bin/env python3
"""Reproduce the two CC0 stock_athletic_top_uv_v1 'Switchback' color maps."""
# SPDX-License-Identifier: CC0-1.0
import argparse
from bisect import bisect_right
from decimal import Decimal, ROUND_HALF_UP, localcontext
import hashlib
from pathlib import Path
import struct
import zlib

SMALL = 64
SCALE = 4
LARGE = SMALL * SCALE
# Inclusive 64px chart rectangles, in the engine's exact top-left orientation.
RECTS = (
    (3, 28, 3, 40), (35, 60, 3, 40),  # front, rear (already UV-mirrored)
    (3, 13, 47, 60), (18, 28, 47, 60),  # sides
    (34, 44, 47, 60), (49, 59, 47, 60),  # shoulders
)
BASE = (70, 115, 126)
INK = (43, 76, 91)
THREAD = (126, 158, 159)
AMBER = (237, 177, 108)
COOL = (157, 211, 210)


def ramp(v, lo, hi):
    return max(0, min(255, (v - lo) * 255 // (hi - lo)))


def band(d, inner, outer):
    return 255 - ramp(abs(d), inner, outer)


def span(v, lo, hi):
    return min(ramp(v, lo - 1, lo + 2), 255 - ramp(v, hi - 2, hi + 1))


def mix(a, b, coverage):
    return tuple((x * (255 - coverage) + y * coverage + 127) // 255
                 for x, y in zip(a, b))


def hash8(x, y, seed):
    key = (x * 0x9E3779B1 + y * 0x85EBCA77 + seed * 0xC2B2AE3D) & 0xFFFFFFFF
    key = ((key ^ (key >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    return (key ^ (key >> 15)) & 255


def mottling(x, y, seed):
    # Interpolated low-contrast cloth variation, not a resampling-sensitive grid.
    i, u = divmod(x, 9)
    j, v = divmod(y, 13)
    a = hash8(i, j, seed) * (9 - u) + hash8(i + 1, j, seed) * u
    b = hash8(i, j + 1, seed) * (9 - u) + hash8(i + 1, j + 1, seed) * u
    return (a * (13 - v) + b * v) * 11 // (9 * 13 * 256) - 5


def thread(x, y, seed):
    # Tiny staggered dashes only along constructed seams; maximum two-pixel width.
    segment, u = divmod(x, 7)
    jitter = hash8(segment, 0, seed)
    start = jitter % 3
    if start <= u < start + 2 + (jitter >> 3) % 3:
        return band(y, 0, 2) * 86 // 255
    return 0


def pigment(chart, x, y, w, h):
    dx = min(x, w - 1 - x)
    dl = min(dx, y, h - 1 - y)
    edge = ramp(dl, 3, 11)
    if not edge:
        return BASE  # the nearest low-resolution edge texel also stays exact
    k = mottling(x, y, chart + 9) + (hash8(x, y, 81 + chart) % 3) - 1
    cloth = tuple(c + k for c in BASE)
    if chart < 2:
        rear = chart == 1
        ox = x - w // 2
        # Quiet yoke, a curved lower seam and a muted side facing.
        upper = 22 + ox * ox // (230 if rear else 310)
        lower = h - 17 - ox * ox // 425
        side = 13 - max(0, y - 64) // 12
        cloth = mix(cloth, INK, (255 - ramp(y, upper - 4, upper + 1)) // 3)
        cloth = mix(cloth, INK, band(y - upper, 1, 4) * 100 // 255)
        cloth = mix(cloth, THREAD, thread(x, y - upper - 4, chart + 3))
        cloth = mix(cloth, INK, (ramp(y, lower - 3, lower + 4) // 3))
        cloth = mix(cloth, THREAD, thread(x, y - lower - 2, chart + 7))
        inset = ramp(y, 34, 51) * (255 - ramp(y, 117, 132)) // 255
        cloth = mix(cloth, INK, band(dx - side, 1, 5) * inset // 750)
        if rear:
            # Two cool upward chevrons, shifted right on the outward view.
            for lo, hi, row, gain in ((34, 89, 46, 232), (43, 80, 57, 153)):
                d = 4 * (y - row) - 2 * abs(x - 64)
                a = band(d, 6, 12) * span(x, lo, hi) * gain // (255 * 255)
                cloth = mix(cloth, COOL, a)
        else:
            # Warm asymmetric chest mark. The slant is deliberately not periodic.
            for lo, hi, row, ink, gain in ((20, 61, 55, AMBER, 245),
                                          (23, 49, 64, AMBER, 202),
                                          (26, 42, 72, COOL, 157)):
                d = 4 * (y - row) + x - lo
                a = band(d, 6, 12) * span(x, lo, hi) * gain // (255 * 255)
                cloth = mix(cloth, ink, a)
    else:
        # Solid-color bridge endpoints; tone-on-tone tape on the strip interior.
        cx = x - w // 2
        cloth = mix(cloth, INK, band(cx, 5, 12) // 3)
        cloth = mix(cloth, THREAD, thread(y, abs(cx) - 7, chart))
    return mix(BASE, cloth, edge)


def full_pixels():
    pixels = bytearray(bytes(BASE) * (LARGE * LARGE))
    for chart, (x0, x1, y0, y1) in enumerate(RECTS):
        w, h = SCALE * (x1 - x0 + 1), SCALE * (y1 - y0 + 1)
        for y in range(h):
            for x in range(w):
                at = 3 * ((SCALE * y0 + y) * LARGE + SCALE * x0 + x)
                pixels[at:at + 3] = bytes(pigment(chart, x, y, w, h))
    return pixels


def transfer_tables():
    # Compare mean linear intensity with the sRGB half-byte boundaries,
    # not with arithmetic means of encoded bytes or half-linear boundaries.
    with localcontext() as ctx:
        ctx.prec = 48
        def q(i, scale):
            c = Decimal(i) / 510
            f = c / Decimal("12.92") if c <= Decimal(".04045") else (
                (c + Decimal(".055")) / Decimal("1.055")) ** Decimal("2.4")
            return int((f * scale).to_integral_value(rounding=ROUND_HALF_UP))
        unit = 1 << 36
        return ([q(2 * i, unit) for i in range(256)],
                [q(2 * i + 1, unit * SCALE**2) for i in range(255)])


def box_downsample(pixels):
    linear, boundaries = transfer_tables()
    out = bytearray()
    for y in range(0, LARGE, SCALE):
        for x in range(0, LARGE, SCALE):
            taps = tuple(3 * ((y + j) * LARGE + x + i)
                         for j in range(SCALE) for i in range(SCALE))
            for c in range(3):
                out.append(bisect_right(boundaries, sum(linear[pixels[t + c]] for t in taps)))
    return out


def png(size, pixels):
    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    raw = bytearray()
    stride = 3 * size
    for at in range(0, len(pixels), stride):
        row = pixels[at:at + stride]
        raw += b"\x01" + row[:3]  # PNG Sub filter, each channel against the previous pixel
        raw.extend((here - left) & 255 for here, left in zip(row[3:], row))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"sRGB", b"\x00") + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace only the two example PNGs")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "examples"
    fine = full_pixels()
    for size, pixels in ((LARGE, fine), (SMALL, box_downsample(fine))):
        path = folder / f"stock-top-detail-{size}.png"
        data = png(size, pixels)
        if args.write:
            path.write_bytes(data)
        elif path.read_bytes() != data:
            parser.exit(1, f"{path.name} does not match the generated PNG\n")
        print(f"{hashlib.sha256(data).hexdigest()}  {path.name}")


if __name__ == "__main__":
    main()
