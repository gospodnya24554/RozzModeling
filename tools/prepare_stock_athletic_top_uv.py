#!/usr/bin/env python3
"""Build the private stock-athletic-top UV v1 view map from exact owned RZV1."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import struct
import tempfile
import zlib

HOME = Path(__file__).resolve().parents[1]
RZV_SHA = "e560cdbb14c3196712f6dc1c88fd929d61b00e160dfcfa4bc6d1cf037a2874f2"
RECIPE_SHA = "966dd42b8dd5fc11a975868813686fc0cd14f107d3c0ae07e61473c9cda4c29d"
RZV_CRC = 0xD314C911
N, SOURCE, TRIANGLES, VIEW, ALIASES = 64, 1118, 2060, 1158, 40
HEADER = struct.Struct("<4s6H2I")
LENGTH = HEADER.size + 8 * VIEW + 2 * ALIASES + 6 * TRIANGLES
RECTS = (
    (3, 28, 3, 40), (35, 60, 3, 40),
    (3, 13, 47, 60), (18, 28, 47, 60),
    (34, 44, 47, 60), (49, 59, 47, 60),
)
assert HEADER.size == 24 and LENGTH == 21728


def checked_bytes(path, count, digest):
    with path.open("rb") as handle:
        b = handle.read(count + 1)
    if len(b) != count or hashlib.sha256(b).hexdigest() != digest:
        raise ValueError(f"{path.name} does not match the pinned stock input")
    return b


def recipe_shape(path):
    with path.open("rb") as handle:
        data = handle.read(8192)
    if hashlib.sha256(data).hexdigest() != RECIPE_SHA:
        raise ValueError("stock-top authoring recipe fingerprint mismatch")
    shape = {}
    for stmt in ast.parse(data).body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            key = getattr(stmt.targets[0], "id", "")
            if key in {"ROWS", "CELL_HALF", "SIDE_LAST"}:
                shape[key] = ast.literal_eval(stmt.value)
    h, w, side = len(shape["ROWS"]), 2 * shape["CELL_HALF"] + 1, shape["SIDE_LAST"]
    if (h, w, side) != (21, 25, 5):
        raise ValueError("unexpected authored panel or port dimensions")
    return h, w, side


def faces(grid, reverse=False):
    for row, nxt in zip(grid, grid[1:]):
        for c in range(len(row) - 1):
            a, b, x, y = row[c], row[c + 1], nxt[c], nxt[c + 1]
            for t in ((a, b, y), (a, y, x)):
                yield t[::-1] if reverse else t


def six_charts(base_faces, h, w, side):
    panel = tuple(tuple(r * w + c for c in range(w)) for r in range(h))
    n_panel = h * w
    aft = tuple(tuple(k + n_panel for k in row) for row in panel)
    authored_panels = tuple(faces(panel)) + tuple(faces(aft, reverse=True))
    if base_faces[:len(authored_panels)] != authored_panels:
        raise ValueError("frozen RZV panel triangle order differs from recipe")
    boundary = {(a, b) for a, b, c in authored_panels for a, b in ((a, b), (b, c), (c, a))}
    cursor = 2 * n_panel

    def bridge(port, steps):
        nonlocal cursor
        port = tuple(port)
        if port[:2] in boundary:
            port = port[::-1]
        back = tuple(k + n_panel for k in port)
        if not all((b, a) in boundary for a, b in zip(port, port[1:])):
            raise ValueError("front seam is not an opposite oriented canonical port")
        if not all((a, b) in boundary for a, b in zip(back, back[1:])):
            raise ValueError("back seam is not an opposite oriented canonical port")
        inside = []
        for _ in range(steps):
            inside.append(tuple(range(cursor, cursor + len(port))))
            cursor += len(port)
        return (port, *inside, back)

    side_r = bridge((r * w for r in range(side + 1)), 3)
    side_l = bridge((r * w + w - 1 for r in range(side + 1)), 3)
    seam_r = bridge(((h - 1) * w + c for c in range(1, 5)), 4)
    seam_l = bridge(((h - 1) * w + c for c in range(20, 24)), 4)
    if cursor != SOURCE:
        raise ValueError("chart source count changed")
    charts = (panel, aft, side_r, side_l, seam_r, seam_l)
    actual = tuple(face for i, grid in enumerate(charts) for face in faces(grid, reverse=i == 1))
    if actual != base_faces:
        raise ValueError("chart grid no longer reconstructs every canonical triangle in order")
    return charts


def uv_word(coord_min, coord_max, index, steps):
    # Pixel centers, integer numerator. One f64 division, one LE-f32 packing
    # round. No f32 intermediate or approximate position-derived endpoint.
    return struct.pack("<f", ((2 * coord_min + 1) * steps + 2 * (coord_max - coord_min) * index)
                       / (2 * N * steps))


def check_rectangles():
    guard = set()
    for (x0, x1, y0, y1) in RECTS:
        if min(x0, y0) < 2 or max(x1, y1) + 2 >= N:
            raise ValueError("UV guard would leave the atlas")
        area = {(x, y) for x in range(x0 - 2, x1 + 3) for y in range(y0 - 2, y1 + 3)}
        if guard & area:
            raise ValueError("two chart guard bands overlap")
        guard |= area


def author(rzv, recipe):
    raw = checked_bytes(rzv, 61568, RZV_SHA)
    if struct.unpack_from("<4s4HI", raw) != (b"RZV1", SOURCE, TRIANGLES, 163, 0, RZV_CRC):
        raise ValueError("unexpected canonical RZV1 header")
    if zlib.crc32(raw[16:]) != RZV_CRC:
        raise ValueError("unexpected canonical RZV1 integrity record")
    canonical = tuple(struct.iter_unpack("<3H", raw[16 + SOURCE * 44:]))
    charts = six_charts(canonical, *recipe_shape(recipe))
    check_rectangles()
    coords = [None] * VIEW
    aliases, view_faces, seen = [], [], set()
    for i, (grid, (x0, x1, y0, y1)) in enumerate(zip(charts, RECTS)):
        h, w = len(grid), len(grid[0])
        view_grid = []
        for r, row in enumerate(grid):
            rendered = []
            for c, source in enumerate(row):
                k = source
                if source in seen:
                    k = SOURCE + len(aliases)
                    aliases.append(source)
                seen.add(source)
                if k >= VIEW or coords[k] is not None:
                    raise ValueError("view vertex sequence no longer matches the frozen layout")
                coords[k] = uv_word(x0, x1, w - 1 - c if i == 1 else c, w - 1) + uv_word(y0, y1, h - 1 - r, h - 1)
                rendered.append(k)
            view_grid.append(rendered)
        view_faces.extend(faces(view_grid, reverse=i == 1))
    ids = tuple(range(SOURCE)) + tuple(aliases)
    resolve = tuple(tuple(ids[i] for i in f) for f in view_faces)
    if resolve != canonical or len(seen) != SOURCE or len(set(aliases)) != ALIASES or any(c is None for c in coords):
        raise ValueError("view mapping no longer preserves canonical face or seam identity")
    payload = b"".join(coords) + struct.pack(f"<{ALIASES}H", *aliases) + b"".join(
        struct.pack("<3H", *row) for row in view_faces
    )
    h = HEADER.pack(b"RZU1", N, SOURCE, TRIANGLES, VIEW, ALIASES, len(charts), RZV_CRC, zlib.crc32(payload))
    out = h + payload
    if len(out) != LENGTH:
        raise ValueError("RZU1 extent changed")
    return out


def publish(path, data):
    # An authoring check does not replace any prior asset. Complete the small
    # bytes in the destination directory before publishing under a new name.
    if path.suffix != ".rzu":
        raise ValueError("authoring output needs a new .rzu filename")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".rozz-top-uv-", dir=path.parent, delete=False) as sink:
            tmp = Path(sink.name)
            sink.write(data)
            sink.flush()
        os.link(tmp, path)  # exclusive on either a real entry or a symlink
    finally:
        if tmp is not None:
            tmp.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rzv", type=Path, default=HOME / "assets/stock-athletic-top.rzv")
    p.add_argument("--recipe", type=Path, default=HOME / "tools/stock_athletic_top_recipe.py")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path)
    mode.add_argument("--out", type=Path)
    args = p.parse_args()
    data = author(args.rzv, args.recipe)
    if args.check:
        with args.check.open("rb") as handle:
            if handle.read(LENGTH + 1) != data:
                raise ValueError("checked-in RZU1 differs from the exact stock recipe")
    else:
        publish(args.out, data)
    print(f"RZU1 {len(data)} bytes SHA-256 {hashlib.sha256(data).hexdigest()} payload CRC {zlib.crc32(data[HEADER.size:]):08x}")


if __name__ == "__main__":
    main()
