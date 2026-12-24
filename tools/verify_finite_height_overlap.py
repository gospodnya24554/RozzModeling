#!/usr/bin/env python3
"""Compare the R129 offscreen records witness to issued R128 output and cold raw depth."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import zlib

ISSUED_R128 = "a09ef9a65bfc1a23652e76ea9a3ceb87bbcd0562422203ff7ed1ad26cc95e673"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(args, success=True):
    p = subprocess.run(list(map(str, args)), capture_output=True, timeout=90)
    check((p.returncode == 0) == success,
          f"{args[0]} returned {p.returncode}: {p.stderr[-1024:]!r}")
    return p


def wire_geometry(data):
    """Independently recover ordered P/N/I and scalar-material words from RZIMT1."""
    check(data[:8] == b"RZIMT1\0\0" and len(data) >= 64, "RZIMT1 header")
    u = lambda at: struct.unpack_from("<I", data, at)[0]
    count = u(16)
    cursor = 64 + count * 64
    check(u(8) == u(20) == 64 and zlib.crc32(data[:60]) == u(60), "RZIMT1 header CRC")
    check(zlib.crc32(data[64:cursor]) == u(40), "RZIMT1 directory CRC")
    words = bytearray(struct.pack("<I", count))
    for k in range(count):
        d = 64 * (k + 1)
        ordinal, nv, nt, crc, at, n = struct.unpack_from("<IIIIQI", data, d)
        check(ordinal == k and at == cursor and n == 24 * nv + 12 * nt, ("extent", k))
        payload = data[at:at + n]
        check(len(payload) == n and zlib.crc32(payload) == crc, ("payload", k))
        words.extend(struct.pack("<II", nv, nt * 3))
        words.extend(data[d + 32:d + 52])
        words.extend(payload)
        cursor += n
    check(cursor == len(data), "RZIMT1 trailing data")
    return bytes(words)


def checks_namespace(ref, candidate, atlas, scene, d, first_slot):
    broken = d / "corrupt.rzhf"
    data = bytearray(atlas.read_bytes())
    data[64 + first_slot * 260 + 5] ^= 0x80
    broken.write_bytes(data)
    sentinel = d / "untouched.png"
    sentinel.write_bytes(b"keep: prior independent bytes")
    report = []
    for src, extra, kind in [(broken, [], "atlas_checksum"),
                             (atlas, ["--backend", "gpu"], "unsupported_atlas_mode")]:
        args = ["render", "--scene", scene, "--height-atlas", src,
                "--out", sentinel, *extra]
        a = json.loads(run([ref, *args], False).stderr)["error"]
        b = json.loads(run([candidate, *args], False).stderr)["error"]
        check(a == b and a["code"] == kind, ("legacy diagnostic", kind, a, b))
        check(sentinel.read_bytes() == b"keep: prior independent bytes", "sentinel replaced")
        report.append(a)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="exact issued R128 executable")
    parser.add_argument("--candidate", type=Path, required=True, help="optimized candidate executable")
    parser.add_argument("--red", type=Path, required=True, help="R128 instrumented raw proof directory")
    parser.add_argument("--green", type=Path, required=True, help="candidate raw proof directory")
    parser.add_argument("--proof-dir", type=Path, required=True, help="new directory for comparisons")
    args = parser.parse_args()
    ref, candidate = args.reference.resolve(), args.candidate.resolve()
    check(sha(ref.read_bytes()) == ISSUED_R128, "not the exact issued Linux R128 binary")
    green, red, root = args.green.resolve(), args.red.resolve(), args.proof_dir.resolve()
    out = json.loads((green / "r129-positioned-reads.json").read_bytes())
    old = json.loads((red / "r128-positioned-reads.json").read_bytes())
    root.mkdir()
    report = {
        "reference_elf_sha256": ISSUED_R128, "candidate_elf_sha256": sha(candidate.read_bytes()),
        "r128_positioned_receipt_sha256": sha((red / "r128-positioned-reads.json").read_bytes()),
        "r129_positioned_receipt_sha256": sha((green / "r129-positioned-reads.json").read_bytes()),
        "frames": [], "legacy_guards": [],
    }

    for og, ng in zip(old, out, strict=True):
        n = og["n"]
        check(n == ng["n"] and n in (8, 16), "fixture resolution")
        old_dir, new_dir, d = (p / f"n{n}" for p in (red, green, root))
        d.mkdir()
        atlas = new_dir / "atlas.rzhf"
        check(atlas.read_bytes() == (old_dir / "atlas.rzhf").read_bytes(), "atlas changed")
        check(og["initial_header_bytes"] == ng["initial_header_bytes"] == 64, "startup header")
        for i, (before, after) in enumerate(zip(og["visits"], ng["visits"], strict=True)):
            check(before["target"] == after["target"] and before["packet"] == after["packet"],
                  ("demand moved", n, i))
            pni, rgb, depth = ((new_dir / f"{i}.{suffix}").read_bytes()
                               for suffix in ("pni", "rgb", "depth"))
            for suffix, blob in zip(("pni", "rgb", "depth"), (pni, rgb, depth), strict=True):
                check(blob == (old_dir / f"{i}.{suffix}").read_bytes(), (suffix, n, i))
            check(len(rgb) == 640*360*3 and len(depth) == 640*360*4, ("planes", n, i))
            scene = new_dir / f"{i}.json"
            check(scene.read_bytes() == (old_dir / f"{i}.json").read_bytes(), "cropped scene changed")
            base_png, new_png = d / f"{i}.r128.png", d / f"{i}.r129.png"
            cli = ["render", "--scene", scene, "--height-atlas", atlas,
                   "--width", 640, "--height", 360, "--out"]
            orig = json.loads(run([ref, *cli, base_png]).stdout)
            result = json.loads(run([candidate, *cli, new_png]).stdout)
            check(base_png.read_bytes() == new_png.read_bytes(), ("direct PNG", n, i))
            check(orig["height_atlas"] == result["height_atlas"] and orig["geometry"] == result["geometry"],
                  ("direct non-viewport receipt", n, i))
            decoded = run(["ffmpeg", "-v", "error", "-i", base_png, "-f", "rawvideo", "-pix_fmt",
                           "rgb24", "-threads", 1, "pipe:1"]).stdout
            check(rgb == decoded, ("RGB against issued CLI", n, i))
            z0, z1 = d / f"{i}.r128.rzim", d / f"{i}.r129.rzim"
            cli = ["pack-indexed", "--scene", scene, "--height-atlas", atlas, "--out"]
            run([ref, *cli, z0]); run([candidate, *cli, z1])
            check(z0.read_bytes() == z1.read_bytes(), ("indexed archive", n, i))
            check(pni == wire_geometry(z0.read_bytes()), ("geometry against issued CLI", n, i))
            wanted = before["height_slots"]
            previous = [] if i == 0 else og["visits"][i - 1]["height_slots"]
            check(after["height_slots"] == [s for s in wanted if s not in previous],
                  ("new slot ordering", n, i))
            demand = after["demand"]
            check(before["header_bytes"] == after["header_bytes"] == demand["header_bytes"] == 64,
                  ("per-frame header", n, i))
            check(demand["packet_payload_bytes"] == len(wanted)*260 <= 70*260
                  and demand["packet_metadata_bytes"] > 0
                  and after["co_live_packet_payload_bytes"] <= 2*70*260
                  and after["co_live_packet_metadata_bytes"] == demand["packet_metadata_bytes"] * (1 if i == 0 else 2),
                  ("packet storage", n, i))
            report["frames"].append({
                "resolution": n, "visit": i, "target": after["target"],
                "r128_record_reads": len(wanted), "r129_record_reads": after["height_records"],
                "r128_height_bytes": before["height_bytes"], "r129_height_bytes": after["height_bytes"],
                "r129_demand": demand, "co_live_packet_payload_bytes": after["co_live_packet_payload_bytes"],
                "co_live_packet_metadata_bytes": after["co_live_packet_metadata_bytes"],
                "geometry_sha256": sha(pni), "rgb_sha256": sha(rgb), "f32_depth_sha256": sha(depth),
                "legacy_png_sha256": sha(base_png.read_bytes()), "legacy_rzim_sha256": sha(z0.read_bytes()),
            })
        report["legacy_guards"].extend(checks_namespace(ref, candidate, atlas, new_dir/"0.json", d,
                                                       og["visits"][0]["height_slots"][0]))

    check(len(report["frames"]) == 6, "six matched native view frames required")
    result = root / "report.json"
    result.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified six exact P/N/I, RGB and f32 depth frames and old CPU PNG/RZIMT1 bytes: {result}")


if __name__ == "__main__":
    main()
