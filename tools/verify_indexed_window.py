#!/usr/bin/env python3
"""Real packer and frozen indexed CPU oracles for the opt-in native window.

No X11 activity is claimed. These subprocesses deliberately have no display.
Interactive worker/render behavior is tested offscreen by the Rust witness.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from reference_scene_png import inspect_png
from verify_indexed_tiles import LIGHT, OUT, VIEWS, archive, cuboid, material, native, write_json

SCHEDULE = [(0, 1), (2, 3), (3, 7), (7, 11), (12, 17), (18, 19), (1, 19), (0, 1)]
ATLAS_FLAG, ROUTE_FLAG = "--indexed-atlas", "--indexed-route"


def run(engine, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY")}
    return subprocess.run([engine, *map(str, args)], capture_output=True, timeout=30, env=env)


def good(r):
    assert r.returncode == 0 and not r.stderr, (r.args, r.stderr)
    doc = json.loads(r.stdout)
    assert doc["ok"] is True, doc
    return doc


def refused(r, code, path):
    assert r.returncode and not r.stdout, (r.args, r.stdout, r.stderr)
    doc = json.loads(r.stderr)
    assert doc["ok"] is False and doc["error"]["code"] == code and doc["error"]["path"] == path, (r.args, doc)
    return doc["error"]


def independent_tiles():
    return [
        (cuboid((((i % 5) - 2) * 0.4375 + 0.15625, 0.5 + (i % 3) * .125, (i // 5) * .3125 - .71875),
                (.75 + (i % 3) * .125, .625 + (i % 2) * .25, .8125)),
         material(((i + 1) / 32, (25 - i) / 32, (3 + i % 7) / 16),
                  .375 + (i % 4) / 16, (i % 3) / 8))
        for i in range(22)
    ]


def inputs(issued, out):
    tiles = independent_tiles()
    full, atlas_path, route_path = (out / n for n in
        ("native catalog.scene.json", "real packed atlas.rzim", "route visits.json"))
    write_json(full, native(VIEWS[0], range(len(tiles)), tiles))
    packed = good(run(issued, "pack-indexed", "--scene", full, "--out", atlas_path))
    actual = atlas_path.read_bytes()
    expected, wire = archive(tiles)
    assert actual == expected
    assert (packed["tiles"], packed["vertices"], packed["triangles"]) == (len(tiles), 22 * 24, 22 * 12)
    visits = [{"camera": VIEWS[0 if i == len(SCHEDULE) - 1 else i % len(VIEWS)], "tiles": ids}
              for i, ids in enumerate(SCHEDULE)]
    write_json(route_path, {"version": 1, "light": LIGHT, "visits": visits})
    native_zero = out / "first selected visit.scene.json"
    write_json(native_zero, native(visits[0]["camera"], SCHEDULE[0], tiles))
    old_indexed = out / "old route.png"
    report = good(run(issued, "render-indexed", "--atlas", atlas_path, "--route", route_path, "--out", old_indexed))
    assert [row["tiles"] for row in report["frames"]] == [list(ids) for ids in SCHEDULE]
    native_last = out / "old native last.png"
    good(run(issued, "render", "--backend", "cpu", "--scene", native_zero, "--width", OUT[0], "--height", OUT[1],
             "--out", native_last))
    assert old_indexed.read_bytes() == native_last.read_bytes()
    assert inspect_png(old_indexed, *OUT)["nonuniform"]
    return atlas_path, route_path, native_zero, report, wire


def exact_native_visits(issued, out, atlas, route, old):
    folder = out / "independent route views"
    folder.mkdir()
    visits = json.loads(route.read_bytes())["visits"]
    tiles = independent_tiles()
    evidence = []
    for i, visit in enumerate(visits):
        single = folder / f"{i}.json"
        source = folder / f"{i}.scene.json"
        indexed_png, native_png = (folder / f"{i}-{tag}.png" for tag in ("indexed", "native"))
        write_json(single, {"version": 1, "light": LIGHT, "visits": [visit]})
        write_json(source, native(visit["camera"], SCHEDULE[i], tiles))
        indexed = good(run(issued, "render-indexed", "--atlas", atlas, "--route", single, "--out", indexed_png))
        good(run(issued, "render", "--backend", "cpu", "--scene", source, "--width", OUT[0], "--height", OUT[1],
                 "--out", native_png))
        assert indexed["frames"] == [old["frames"][i]]
        assert indexed_png.read_bytes() == native_png.read_bytes(), i
        info = inspect_png(native_png, *OUT)
        assert info["nonuniform"], info
        evidence.append({"png": info["png_sha256"], "pixels": info["pixel_sha256"]})
    assert evidence[0] == evidence[-1]
    assert len({f["pixels"] for f in evidence}) == len(SCHEDULE) - 1
    return evidence


def old_routes_unchanged(engine, out, atlas, route, pinned, spans):
    original = atlas.read_bytes()

    def modified(name, tile):
        data = bytearray(original)
        data[spans[tile][0] + 8] ^= 0x40
        path = out / name
        path.write_bytes(data)
        return path

    cold = modified("unselected-cold-damaged.rzim", 21)
    for source, file_name, extra in [
        (atlas, "legacy actual sync.png", ()),
        (cold, "legacy cold damage tolerated.png", ()),
        (atlas, "legacy actual prefetch.png", ("--prefetch",)),
    ]:
        out_png = out / file_name
        answer = good(run(engine, "render-indexed", "--atlas", source, "--route", route, "--out", out_png, *extra))
        assert answer["frames"] == pinned["frames"]
        assert out_png.read_bytes() == (out / "old route.png").read_bytes()
        for field in ("read_ranges", "logical_reads", "logical_bytes", "positioned_bytes",
                      "tile_misses", "tile_hits", "lru_evictions"):
            assert answer["atlas"][field] == pinned["atlas"][field], (field, answer["atlas"], pinned["atlas"])
        assert [spans[21][0], spans[21][1]] not in answer["atlas"]["read_ranges"]

    bad = modified("selected second tile damaged.rzim", 3)
    held = out / "previous output.png"
    sentinel = b"existing output that an invalid selected second tile must not replace"
    held.write_bytes(sentinel)
    before = bad.read_bytes()
    absent = out / "no failed route output.png"
    for dest in (held, absent):
        refused(run(engine, "render-indexed", "--atlas", bad, "--route", route, "--out", dest),
                "indexed_checksum", "--atlas")
        assert held.read_bytes() == sentinel and not absent.exists() and bad.read_bytes() == before
    assert atlas.read_bytes() == original
    return {"sync_prefetch_cold_same": True, "failed_second_preserves_output": True,
            "legacy_verified_ranges": pinned["atlas"]["read_ranges"]}


def cli_guards(engine, atlas, route, native_one, out):
    both = [ATLAS_FLAG, atlas, ROUTE_FLAG, route]
    should_not_exist = out / "indexed window must not write.png"
    bad = [
        ([ATLAS_FLAG, atlas], "usage", ROUTE_FLAG),
        ([ROUTE_FLAG, route], "usage", ATLAS_FLAG),
        ([*both, ATLAS_FLAG, atlas], "usage", ATLAS_FLAG),
        ([*both, "--scene", native_one], "usage", "--scene"),
        ([*both, "--preset", "studio"], "usage", "--preset"),
        ([*both, "--smoke-frames", "1"], "usage", "--smoke-frames"),
        ([*both, "--recovery-dir", out], "usage", "--recovery-dir"),
        ([*both, "--out", should_not_exist], "usage", "--out"),
        ([ATLAS_FLAG, out / "wrong extension.glb", ROUTE_FLAG, route], "indexed_path", ATLAS_FLAG),
        ([ATLAS_FLAG, atlas, ROUTE_FLAG, out / "wrong route.txt"], "indexed_path", ROUTE_FLAG),
    ]
    reply = [refused(run(engine, "window", *args), code, path) for args, code, path in bad]
    assert not should_not_exist.exists()
    return reply

def snapshot(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*") if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True, help="candidate, or frozen R110 for red")
    parser.add_argument("--issued", type=Path, required=True, help="frozen R110 packer/CPU")
    parser.add_argument("--work", type=Path, required=True, help="new directory for generated witnesses")
    parser.add_argument("--frozen-red", action="store_true", help="assert the actual old unknown-flag behavior")
    args = parser.parse_args()
    args.work.mkdir()
    engine, issued, root = args.engine.resolve(), args.issued.resolve(), args.work.resolve()
    atlas, route, native_one, old, spans = inputs(issued, root)
    exact = exact_native_visits(issued, root, atlas, route, old)
    legacy = old_routes_unchanged(engine, root, atlas, route, old, spans)
    before = snapshot(root)
    guards = [] if args.frozen_red else cli_guards(engine, atlas, route, native_one, root)
    builtin = refused(run(issued, "window", "--scene", native_one), "desktop", "window")
    refusals = []
    for argv in ([ATLAS_FLAG, atlas, ROUTE_FLAG, route], [ROUTE_FLAG, route, ATLAS_FLAG, atlas]):
        expect = ("usage", argv[0]) if args.frozen_red else ("desktop", "window")
        refusals.append(refused(run(engine, "window", *argv), *expect))
    assert before == snapshot(root)
    assert not list(root.glob(".rozz-*.tmp"))
    print(json.dumps({"frozen_red": args.frozen_red, "frozen_engine_sha256": hashlib.sha256(issued.read_bytes()).hexdigest(),
                      "atlas_sha256": before[atlas.name], "catalog_tiles": len(spans),
                      "old_route_frame_crc32": [f["rgba_crc32"] for f in old["frames"]],
                      "ordinary_native_and_indexed_frames": exact, "headless_legacy": legacy,
                      "cli_guards": guards, "native_red_control": builtin, "window_probes": refusals,
                      "no_files_written": True}, sort_keys=True))


if __name__ == "__main__":
    main()
