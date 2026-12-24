#!/usr/bin/env python3
"""Author and verify a complete RZHF1 file under a real child address-space cap."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import struct
import subprocess
import tempfile
import zlib

LIMIT = 48 * 1024 * 1024
MIN_TILE = -125
TILES = 128
CELLS = 32
SIDE = TILES * CELLS + 3
ORIGIN = MIN_TILE * CELLS - 1
BLOCKS = (SIDE + 63) // 64
RECORD = 260
EXPECTED = 64 + SIDE * BLOCKS * RECORD
WIDTH = "192"
HEIGHT = "128"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rendered(exe, root, args, limited=False):
    def set_limit():
        resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))

    env = os.environ.copy()
    env["MALLOC_ARENA_MAX"] = "1"
    out = root / "child.stdout"
    err = root / "child.stderr"
    with out.open("wb") as stdout, err.open("wb") as stderr:
        child = subprocess.Popen([str(exe), *args], cwd=root, stdout=stdout, stderr=stderr,
                                 env=env, preexec_fn=set_limit if limited else None)
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
    assert child.returncode == 0 and not err.stat().st_size, (args, child.returncode, err.read_text())
    return json.loads(out.read_text()), usage.ru_maxrss * 1024


def old_samples(exe, root, finite):
    data = json.loads(finite.read_text())
    field = data["objects"][0]["geometry"]
    assert field["kind"] == "terrain" and field["resolution"] == CELLS
    assert field["chunk_size"] == 16 and field["min_chunk"] == [-2, -2] and field["chunks"] == [4, 4]
    field.update({"min_chunk": [-3, -3], "chunks": [6, 6], "lod_pixels": 0})
    (root / "full authored.json").write_text(json.dumps(data))
    rendered(exe, root, ["export", "--scene", "full authored.json", "--out", "full.ply"])
    raw = (root / "full.ply").read_bytes()
    header, body = raw.split(b"end_header\n", 1)
    points = 6 * 6 * 33 * 33
    assert f"element vertex {points}\n".encode() in header and b"property float nx\n" in header
    tiles = {}
    for off in range(0, points * 24, 24):
        px, _, pz = struct.unpack_from("<3f", body, off)
        x = round(px * 2)
        z = round(pz * 2)
        assert (x, z) == (px * 2, pz * 2)
        y = body[off + 4:off + 8]
        assert tiles.setdefault((x, z), y) == y
    assert len(tiles) == (6 * CELLS + 1) ** 2
    return tiles


def write_atlas(path, existing):
    header = bytearray(64)
    header[:8] = b"RZHF1\0\0\0"
    struct.pack_into("<IIiiIIIf", header, 8, 64, 0, MIN_TILE, MIN_TILE, TILES, TILES, CELLS, 16.)
    struct.pack_into("<I", header, 60, zlib.crc32(header[:60]))
    # Entire file is independently authored. The finite window and halo are
    # harvested bit-exact from the existing terrain; an analytic nonconstant
    # field fills every other real sample (no sparse/truncated-only fixture).
    other = [
        struct.pack(f"<{SIDE}f", *((((x + 11 * z) % 37) + z / 8) * 0.0625 for x in range(SIDE)))
        + b"\0" * ((BLOCKS * 64 - SIDE) * 4)
        for z in range(31)
    ]
    patches = {}
    for (x, z), bits in existing.items():
        assert 0 <= x - ORIGIN < SIDE and 0 <= z - ORIGIN < SIDE
        patches.setdefault(z - ORIGIN, []).append(((x - ORIGIN) * 4, bits))
    with path.open("wb") as f:
        f.write(header)
        for z in range(SIDE):
            row = bytearray(other[z % len(other)])
            for at, bits in patches.get(z, ()):
                row[at:at + 4] = bits
            for at in range(0, len(row), 256):
                block = row[at:at + 256]
                f.write(struct.pack("<I", zlib.crc32(block)) + block)
        f.flush()
        os.fsync(f.fileno())
    stat = path.stat()
    assert stat.st_size == EXPECTED and stat.st_size > LIMIT


def change_height(src, dst):
    shutil.copyfile(src, dst)
    # Independent late-window data change; update CRC so the file remains valid.
    updates = {}
    for z in range(-13, 14):
        for x in range(-13, 14):
            block = x - ORIGIN
            key = (z - ORIGIN) * BLOCKS + block // 64
            updates.setdefault(key, []).append(block % 64)
    with dst.open("r+b") as f:
        for num, indices in updates.items():
            at = 64 + num * RECORD
            f.seek(at)
            block = bytearray(f.read(RECORD))
            assert struct.unpack_from("<I", block)[0] == zlib.crc32(block[4:])
            for i in indices:
                struct.pack_into("<f", block, 4 + 4 * i, struct.unpack_from("<f", block, 4 + 4 * i)[0] + 4.0)
            struct.pack_into("<I", block, 0, zlib.crc32(block[4:]))
            f.seek(at)
            f.write(block)


def proof(exe, before, scene, root):
    base = root / "base.rzhf"
    altered = root / "altered.rzhf"
    write_atlas(base, old_samples(before, root, scene))
    source_hash = digest(base)
    args = ["render", "--scene", str(scene), "--backend", "cpu", "--width", WIDTH, "--height", HEIGHT]
    prior, prior_rss = rendered(before, root, [*args, "--out", "direct-before.png"], limited=True)
    direct, direct_rss = rendered(exe, root, [*args, "--out", "direct.png"], limited=True)
    loaded, loaded_rss = rendered(exe, root, [*args, "--height-atlas", str(base), "--out", "loaded.png"], limited=True)
    expected_frame = (root / "direct-before.png").read_bytes()
    assert expected_frame == (root / "direct.png").read_bytes() == (root / "loaded.png").read_bytes()
    counts = ("meshes", "vertices", "triangles")
    measure = lambda r: [r["geometry"][name] for name in counts]
    assert measure(prior) == measure(direct) == measure(loaded), (prior, direct, loaded)
    stats = loaded["height_atlas"]
    assert stats["file_bytes"] == EXPECTED and stats["logical_bytes"] == 102244
    assert stats["read_requests"] == 394 and stats["retained_sample_bytes"] == 68644
    assert 0 < stats["staging_bytes"] <= 324
    check_rgb = None
    if shutil.which("ffmpeg"):
        pixels = []
        for name in ["direct-before.png", "direct.png", "loaded.png"]:
            rgb = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1", "-i",
                                           str(root / name), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            assert len(rgb) == int(WIDTH) * int(HEIGHT) * 3 and len(set(rgb)) > 20
            pixels.append(hashlib.sha256(rgb).hexdigest())
        assert len(set(pixels)) == 1
        check_rgb = pixels[0]
    distant = json.loads(scene.read_text())
    distant["camera"]["eye"] = [58, 37, 68]
    far_scene = root / "far scene.json"
    far_scene.write_text(json.dumps(distant))
    far_args = ["render", "--scene", str(far_scene), "--backend", "cpu", "--width", WIDTH, "--height", HEIGHT]
    far_direct, _ = rendered(before, root, [*far_args, "--out", "far direct.png"], limited=True)
    far_atlas, _ = rendered(exe, root, [*far_args, "--height-atlas", str(base), "--out", "far atlas.png"], limited=True)
    assert measure(far_direct) == measure(far_atlas) and far_atlas["geometry"]["vertices"] < loaded["geometry"]["vertices"]
    far_png = (root / "far direct.png").read_bytes()
    assert far_png == (root / "far atlas.png").read_bytes()
    assert far_atlas["height_atlas"] == stats
    change_height(base, altered)
    rendered(exe, root, [*args, "--height-atlas", str(altered), "--out", "changed.png"], limited=True)
    assert expected_frame != (root / "changed.png").read_bytes()
    assert digest(base) == source_hash
    result = {"atlas_sha256": source_hash, "binary_sha256": digest(exe), "baseline_exe_sha256": digest(before),
              "png_sha256": hashlib.sha256(expected_frame).hexdigest(), "optional_ffmpeg_rgb_sha256": check_rgb,
              "child_rlimit_as": LIMIT, "logical_atlas": stats, "allocated_source_bytes": base.stat().st_blocks * 512,
              "peak_child_rss_bytes": {"direct_before": prior_rss, "direct_after": direct_rss, "atlas": loaded_rss},
              "geometry": {"direct_before": prior["geometry"], "direct_after": direct["geometry"],
                           "atlas": loaded["geometry"]}, "changed_height_control_differs": True,
              "distant_lod": {"geometry": far_atlas["geometry"], "png_sha256": hashlib.sha256(far_png).hexdigest()},
              "scope": "finite CPU under a Linux process address-space cap, not physical RAM or Windows"}
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--baseline", type=Path, help="optional prior exact binary with no atlas feature")
    parser.add_argument("--scene", type=Path, default=Path(__file__).resolve().parents[1] / "examples/terrain.scene.json")
    parser.add_argument("--proof-dir", type=Path, help="keep locally authored files plus outputs")
    args = parser.parse_args()
    exe = args.binary.resolve()
    before = args.baseline.resolve() if args.baseline else exe
    scene = args.scene.resolve()
    if args.proof_dir:
        root = args.proof_dir.resolve()
        root.mkdir(parents=True, exist_ok=False)
        proof(exe, before, scene, root)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz pressure ") as tmp:
            proof(exe, before, scene, Path(tmp))


if __name__ == "__main__":
    main()
