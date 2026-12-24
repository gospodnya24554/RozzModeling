#!/usr/bin/env python3
"""Independent RZIMT1 producer witness; exercises the actual native CLI."""
import argparse
import base64
from copy import deepcopy
import json
from pathlib import Path
import shutil
import struct

from verify_indexed_tiles import (
    LIGHT, OUT, VIEWS, archive, call, checked, crc, cuboid, digest, f32,
    material, native, rgba, torus, write_json,
)


def first_pack(engine, root):
    # The independent fixture code has no access to the Rust producer. Negative
    # axis normals keep their signed-zero bits, and the extents are asymmetric.
    tiles = [(cuboid((0., 0., 0.), (1., 1.5, 2.)), material((.25, .75, .125), .375, .5))]
    doc = native(VIEWS[0], (0,), tiles)
    source = root / "native mesh.json"
    write_json(source, doc)
    source_bytes = source.read_bytes()
    produced = root / "new archive.rzim"
    assert not produced.exists()
    result = call(engine, "pack-indexed", "--scene", source, "--out", produced)
    receipt = checked(result)
    assert not result.stderr
    assert receipt["ok"] is True
    expected, _ = archive(tiles)
    assert produced.read_bytes() == expected
    assert source.read_bytes() == source_bytes
    assert not list(root.glob(".rozz-*.tmp"))
    return {"archive_bytes": len(expected), "tiles": len(tiles), "sha256": digest(expected)}


def pack(engine, source, produced, *extra):
    return call(engine, "pack-indexed", "--scene", source, "--out", produced, *extra)


def require_pack(engine, source, produced, expected, tiles):
    before = source.read_bytes()
    result = pack(engine, source, produced)
    report = checked(result)
    assert not result.stderr
    assert report["ok"] is True and report["command"] == "pack-indexed", report
    assert report["profile"] == "RZIMT1" and report["format"] == "rzim", report
    assert report["out"] == str(produced) and report["output_bytes"] == len(expected), report
    assert report["tiles"] == len(tiles), report
    assert report["vertices"] == sum(len(points) for (points, _, _), _ in tiles), report
    assert report["triangles"] == sum(len(faces) for (_, _, faces), _ in tiles), report
    assert 0 < report["directory_staging_bytes"] <= 64 * 1024, report
    assert 0 < report["payload_staging_bytes"] <= 49_152, report
    assert produced.read_bytes() == expected
    assert source.read_bytes() == before
    assert not list(produced.parent.glob(".rozz-*.tmp"))
    return report


def authored_catalog():
    # Deliberately unequal lengths, non-lexical IDs, ordinary local placements,
    # negative/tiled world coordinates and nonaxis normals. The last tile is
    # never on the route; all of its bytes must still be correctly written.
    locals_ = [
        (cuboid((0., 0., 0.), (6.5, .25, 5.75)), material((.125, .25, .375), .875, 0.)),
        (torus(16, 8, .75, .125, 0., 0., .125), material((.75, .1875, .0625), .375, .25)),
        (torus(20, 7, .6875, .1875, 0., 0., -.25), material((.0625, .3125, .75), .625, .5)),
        (cuboid((0., .5, 0.), (1.25, 1., .75)), material((.25, .75, .125), .375, .125)),
        (cuboid((0., .25, 0.), (.5, .5, 1.75)), material((.9375, .625, .25), .5, 0.)),
    ]
    placements = [(.0, -.25, -.125), (-.75, .0625, .25), (.625, .125, -.125),
                  (.3125, .125, -.625), (3.25, .25, -.5)]
    ids = ["z-floor", "y-left", "a-right", "q-front", "b-cold"]
    scene = native(VIEWS[0], range(len(locals_)), locals_)
    authored = []
    for obj, place, name, (mesh, mat) in zip(scene["objects"], placements, ids, locals_, strict=True):
        obj["id"], obj["position"] = name, place
        points, normals, faces = mesh
        placed = [tuple(f32(f32(value) + f32(shift)) for value, shift in zip(point, place, strict=True))
                  for point in points]
        authored.append(((placed, normals, faces), mat))
    return scene, authored


def alternate_native_meshes(engine, root):
    tri = ([(0., 0., 0.), (1., 0., 0.), (0., 1., 0.)], [(0., 0., 1.)] * 3, [(2, 0, 1)])
    tiles = [(tri, material((.25, .75, .125), .375, .5))]
    expected, _ = archive(tiles)
    observed = {}
    for variant in ("synthesized", "mesh_packed", "mesh_compact"):
        doc = native(VIEWS[0], [0], tiles)
        geometry = doc["objects"][0]["geometry"]
        if variant == "synthesized":
            geometry.pop("normals")
        else:
            geometry["kind"] = variant
            for role in ("positions", "normals"):
                geometry[role] = base64.b64encode(b"".join(struct.pack("<3f", *row) for row in geometry[role])).decode()
            if variant == "mesh_compact":
                geometry["indices"] = "u16le:" + base64.b64encode(struct.pack("<3H", *geometry["indices"])).decode()
        source = root / f"{variant}.json"
        write_json(source, doc)
        out = root / f"{variant}.rzim"
        require_pack(engine, source, out, expected, tiles)
        observed[variant] = digest(out.read_bytes())
    return observed


def independent_png(decoder, path):
    decoded = rgba(decoder, path)
    assert any(decoded[i:i+4] != decoded[:4] for i in range(4, len(decoded), 4)), path
    return decoded


def rendered_route(reader, path, route, png, *, prefetch):
    args = ["--prefetch"] if prefetch else []
    return checked(call(reader, "render-indexed", "--atlas", path, "--route", route,
                        "--out", png, *args))


def view_witness(engine, baseline, decoder, root):
    source = root / "ordered mesh source.JSON"
    produced = root / "ordered atlas.RzIm"
    doc, tiles = authored_catalog()
    write_json(source, doc)
    expected, table = archive(tiles)
    receipt = require_pack(engine, source, produced, expected, tiles)
    # Camera/light do not enter the wire, and output is deterministic across
    # repeat requests to distinct new files, not a path-specific artifact.
    changed = deepcopy(doc)
    changed["camera"] = VIEWS[1]
    changed["light"] = dict(LIGHT, intensity=1.75)
    second_source = root / "same geometry new view.json"
    write_json(second_source, changed)
    require_pack(engine, second_source, root / "same geometry.rzim", expected, tiles)

    visits = [(0, 1), (0, 2), (0, 3)]
    route = root / "three made tiles.json"
    write_json(route, {"version": 1, "light": LIGHT, "visits": [
        {"camera": cam, "tiles": ids} for cam, ids in zip(VIEWS, visits, strict=True)
    ]})
    direct = []
    for i, (cam, ids) in enumerate(zip(VIEWS, visits, strict=True)):
        direct_path = root / f"ordinary-{i}.json"
        # Ordinary CPU renders the original authored local rows/placements.
        write_json(direct_path, dict(doc, camera=cam, objects=[doc["objects"][k] for k in ids]))
        ordinary = root / f"ordinary-{i}.png"
        checked(call(baseline, "render", "--backend", "cpu", "--scene", direct_path,
                     "--out", ordinary, "--width", OUT[0], "--height", OUT[1]))
        direct.append((ordinary.read_bytes(), independent_png(decoder, ordinary)))
    assert len({digest(decoded) for _, decoded in direct}) == len(visits)

    expected_atlas = [[0, 64], [64, 64 * len(tiles)], *[list(row) for row in table[:4]]]
    expected_frames = [dict(tiles=list(ids), vertices=sum(len(tiles[k][0][0]) for k in ids),
                            triangles=sum(len(tiles[k][0][2]) for k in ids), rgba_crc32=crc(rgba_bytes))
                       for ids, (_, rgba_bytes) in zip(visits, direct, strict=True)]
    sync_atlas = None
    for label, reader, prefetch in [("issued-sync", baseline, False), ("issued-prefetch", baseline, True),
                                    ("current-sync", engine, False), ("current-prefetch", engine, True)]:
        path = root / f"{label}.png"
        result = rendered_route(reader, produced, route, path, prefetch=prefetch)
        assert result["frames"] == expected_frames, (label, result["frames"], expected_frames)
        assert result["profile"] == ("RZIMT1_prefetch" if prefetch else "RZIMT1_sync")
        observed = result["atlas"]
        assert observed["read_ranges"] == expected_atlas, (label, observed)
        assert observed["tile_misses"] == [0, 1, 2, 3] and observed["tile_hits"] == [0, 0], observed
        assert observed["logical_bytes"] == observed["positioned_bytes"] == sum(length for _, length in expected_atlas)
        if sync_atlas is None:
            sync_atlas = observed
        assert observed == sync_atlas, (label, observed, sync_atlas)
        if prefetch:
            events = result["prefetch"]["transitions"]
            assert result["prefetch"]["worker_count"] == 1
            assert [(e["from_visit"], e["to_visit"], e["tile"]) for e in events] == [(0, 1, 2), (1, 2, 3)]
        assert path.read_bytes() == direct[-1][0]
        assert independent_png(decoder, path) == direct[-1][1]
    # Observe all three PNGs, not just the final PNG or a frame checksum.
    for i, (cam, ids) in enumerate(zip(VIEWS, visits, strict=True)):
        one = root / f"one-{i}.json"
        write_json(one, {"version": 1, "light": LIGHT, "visits": [{"camera": cam, "tiles": ids}]})
        frame = root / f"issued-exact-{i}.png"
        rendered_route(baseline, produced, one, frame, prefetch=False)
        assert frame.read_bytes() == direct[i][0]
        assert independent_png(decoder, frame) == direct[i][1]
    return {"archive_sha256": digest(expected), "tiles": receipt["tiles"],
            "reads": expected_atlas, "frames": expected_frames,
            "png_sha256": [digest(raw) for raw, _ in direct]}


def terrain_scene(resolution):
    return {"version": 1,
            "camera": {"eye": [12., 9., 17.], "target": [0., 1.5, 0.], "fov_y_deg": 48.},
            "light": LIGHT, "objects": [{"id": "finite-valley", "position": [0., 0., 0.],
                "geometry": {"kind": "terrain", "seed": 10004, "min_chunk": [-1, 0], "chunks": [2, 1],
                             "chunk_size": 16., "height": 8., "resolution": resolution, "lod_pixels": 0.},
                "material": {"base_color": [.125, .375, .0625], "roughness": .75, "metallic": .125}}]}


def ply_terrain_oracle(path):
    # R102 ordinary PLY export is an independent actual geometry source. Split
    # exactly two known 16x16 chunks and undo PLY's global index rebasing.
    header, data = path.read_bytes().split(b"end_header\n", 1)
    for line in (b"format binary_little_endian 1.0", b"element vertex 578", b"element face 1024",
                 b"property float nx", b"property float ny", b"property float nz"):
        assert line in header.splitlines(), header
    assert b"property float s" not in header and b"property float t" not in header
    assert len(data) == 578 * 24 + 1024 * 13, len(data)
    points_normals = list(struct.iter_unpack("<6f", data[:578 * 24]))
    faces = list(struct.iter_unpack("<B3I", data[578 * 24:]))
    out = []
    for i in range(2):
        start = i * 289
        rows = points_normals[start:start + 289]
        p, n = [r[:3] for r in rows], [r[3:] for r in rows]
        f = []
        for count, a, b, c in faces[i * 512:(i + 1) * 512]:
            assert count == 3 and all(start <= k < start + 289 for k in (a, b, c)), (i, a, b, c)
            f.append((a - start, b - start, c - start))
        out.append(((p, n, f), material((.125, .375, .0625), .75, .125)))
    return out


def terrain_witness(engine, baseline, decoder, root):
    scene = terrain_scene(16)
    source = root / "small finite terrain.json"
    write_json(source, scene)
    ply = root / "issued CPU terrain.ply"
    checked(call(baseline, "export", "--scene", source, "--out", ply))
    tiles = ply_terrain_oracle(ply)
    expected, _ = archive(tiles)
    produced = root / "small finite terrain.rzim"
    receipt = require_pack(engine, source, produced, expected, tiles)
    assert len(expected) == 26_352
    direct = root / "ordinary small terrain.png"
    checked(call(baseline, "render", "--backend", "cpu", "--scene", source,
                 "--out", direct, "--width", OUT[0], "--height", OUT[1]))
    route = root / "finite terrain route.json"
    write_json(route, {"version": 1, "light": LIGHT, "visits": [{"camera": scene["camera"], "tiles": [0, 1]}]})
    indexed = root / "issued indexed terrain.png"
    result = rendered_route(baseline, produced, route, indexed, prefetch=False)
    plain_rgb = independent_png(decoder, direct)
    assert indexed.read_bytes() == direct.read_bytes() and independent_png(decoder, indexed) == plain_rgb
    assert result["frames"] == [dict(tiles=[0, 1], vertices=578, triangles=1024, rgba_crc32=crc(plain_rgb))]
    return {"archive_sha256": digest(expected), "tiles": receipt["tiles"], "png_sha256": digest(direct.read_bytes())}


def bounded_mesh(vertices, triangles):
    # Independent use of every vertex. Multiple faces may share coordinates,
    # but no one face is degenerate or cancels an authored +Z normal.
    points = [(0., 0., 0.)] + [(1., 0., 0.) if i % 2 else (0., 1., 0.) for i in range(1, vertices)]
    faces = [(0, i, i+1) if i % 2 else (0, i+1, i) for i in range(1, vertices - 1)]
    assert triangles >= len(faces)
    faces += [faces[0]] * (triangles - len(faces))
    return (points, [(0., 0., 1.)] * vertices, faces), material((.25, .5, .75), .5, 0.)


def refusal(result, codes):
    assert result.returncode != 0 and not result.stdout, (result.returncode, result.stdout, result.stderr)
    report = json.loads(result.stderr)
    assert report["ok"] is False and report["error"]["code"] in codes, report
    return report["error"]["code"]


def rejection_witness(engine, root):
    sentinel = root / "new archive.rzim"  # Successfully published by first_pack.
    prior = sentinel.read_bytes()
    source, tiles = authored_catalog()
    native_path = root / "guarded authored source.json"
    write_json(native_path, source)
    original = native_path.read_bytes()
    no_replace = ("output_conflict",)
    refusal(pack(engine, native_path, sentinel), no_replace)
    alias = root / "symlink to source.rzim"
    alias.symlink_to(native_path.name)
    refusal(pack(engine, native_path, alias), no_replace)
    assert alias.is_symlink() and alias.readlink() == Path(native_path.name)
    alias.unlink()
    link = root / "hard link to source.rzim"
    link.hardlink_to(native_path)
    refusal(pack(engine, native_path, link), no_replace)
    assert link.samefile(native_path) and link.read_bytes() == original
    link.unlink()

    cases = []
    for label, mutate in [
        ("UV", lambda doc: doc["objects"][-1]["geometry"].update(uv=[(0., 0.)] * 24)),
        ("primitive", lambda doc: doc["objects"][-1].update(geometry={"kind": "box", "size": [1., 1., 1.]})),
        ("unused image table", lambda doc: doc.update(images=[base64.b64encode(
            (Path(__file__).resolve().parents[1] / "examples/stock-top-pattern-64.png").read_bytes()).decode()])),
    ]:
        changed = deepcopy(source)
        mutate(changed)
        cases.append((label, changed, ("indexed_pack_scope",)))
    cases.append(("empty", dict(source, objects=[]), ("indexed_pack_scope", "indexed_pack_geometry")))
    too_far = deepcopy(source)
    too_far["objects"][-1]["position"] = [8192., 0., 0.]
    cases.append(("late world bounds", too_far, ("indexed_pack_geometry",)))
    malformed = deepcopy(source)
    malformed["objects"][-1]["geometry"]["indices"][-1] = 24
    cases.append(("late bad index", malformed, ("invalid_mesh",)))
    zero = deepcopy(source)
    zero["objects"][-1]["position"] = [-0.0, 0., 0.]
    zero["objects"][-1]["geometry"] = {"kind": "mesh", "positions": [[-0.0, 0., 0.], [1., 0., 0.], [-0.0, 1., 0.]],
                                      "normals": [[0., 0., 1.]] * 3, "indices": [0, 1, 2]}
    cases.append(("signed zero position", zero, ("indexed_pack_geometry",)))
    for label, mesh in [("vertex cap", bounded_mesh(1_025, 2_048)), ("triangle cap", bounded_mesh(1_024, 2_049))]:
        late = deepcopy(source)
        late["objects"].append(native(VIEWS[0], [1], [tiles[0], mesh])["objects"][0])
        late["objects"][-1]["id"] = "late-outside-tile-limit"
        cases.append((label, late, ("indexed_pack_geometry",)))
    cases.append(("terrain cannot be split", terrain_scene(32), ("indexed_pack_geometry",)))
    absent = root / "must not appear.rzim"
    observed = {}
    for label, doc, codes in cases:
        bad = root / f"{label}.json"
        write_json(bad, doc)
        before = bad.read_bytes()
        observed[label] = refusal(pack(engine, bad, absent), codes)
        assert not absent.exists() and bad.read_bytes() == before
        assert sentinel.read_bytes() == prior and native_path.read_bytes() == original
        assert not list(root.glob(".rozz-*.tmp"))

    capped = root / "beyond native raw cap.json"
    capped.write_bytes(original)
    with capped.open("r+b") as f:
        f.truncate(2 * 1024 * 1024 + 1)
    observed["raw byte cap"] = refusal(pack(engine, capped, absent), ("input_too_large",))
    assert capped.stat().st_size == 2 * 1024 * 1024 + 1 and not absent.exists()
    for flag in ("--route", "--prefetch", "--commands"):
        refusal(pack(engine, native_path, absent, flag), ("usage",))
        assert not absent.exists()

    boundary = root / "exactly one maximum tile.json"
    cap_tiles = [bounded_mesh(1_024, 2_048)]
    write_json(boundary, native(VIEWS[0], [0], cap_tiles))
    complete, layout = archive(cap_tiles)
    assert layout == [(128, 49_152)]
    require_pack(engine, boundary, root / "maximum tile.rzim", complete, cap_tiles)
    assert sentinel.read_bytes() == prior and native_path.read_bytes() == original
    return observed


def main():
    if not __debug__:
        raise RuntimeError("run this witness without Python -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--baseline", type=lambda value: Path(value).resolve(strict=True),
                        help="frozen R102 reader; without this only the minimal producer test is run")
    parser.add_argument("--ffmpeg", help="local independent PNG decoder (default: ffmpeg from PATH)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    decoder = args.ffmpeg or shutil.which("ffmpeg")
    if args.baseline and not decoder:
        parser.error("--baseline requires a local ffmpeg for independent RGBA checks")
    root = args.out.resolve()
    root.mkdir()
    report = {"minimal_pack": first_pack(args.engine, root)}
    if args.baseline:
        report["authored"] = view_witness(args.engine, args.baseline, decoder, root)
        report["terrain"] = terrain_witness(args.engine, args.baseline, decoder, root)
        report["alternate_native_meshes"] = alternate_native_meshes(args.engine, root)
        report["refusals"] = rejection_witness(args.engine, root)
        # The public frozen routes expose RGBA, not an f32 depth surface.
        report["public_cli_depth"] = None
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
