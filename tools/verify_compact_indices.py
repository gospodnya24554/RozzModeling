#!/usr/bin/env python3
"""Use the actual CLI and independent decoding to prove lossless Island import."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile


def run(cli, root, *args):
    r = subprocess.run([cli, *args], cwd=root, capture_output=True)
    assert r.returncode == 0 and not r.stderr, (args, r.stdout, r.stderr)
    return json.loads(r.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--prior-ply", type=Path, help="optional frozen same Island export")
    opts = p.parse_args()
    cli = opts.binary.resolve()
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        run(cli, root, "export", "--preset", "island", "--out", "source.ply")
        ply = (root / "source.ply").read_bytes()
        if opts.prior_ply:
            assert ply == opts.prior_ply.read_bytes()
        report = run(cli, root, "import", "--asset", "source.ply", "--out", "edit.json")["import"]
        vertices, faces = report["vertices"], report["triangles"]
        assert (vertices, faces) == (33709, 63536)
        data = (root / "edit.json").read_bytes()
        parsed = json.loads(data)
        g = parsed["objects"][0]["geometry"]
        assert parsed["version"] == 1 and g["kind"] == "mesh_compact"
        assert len(data) <= 2 * 1024 * 1024
        hdr, body = ply.split(b"end_header\n", 1)
        assert b"format binary_little_endian 1.0" in hdr
        pos = b"".join(body[i:i+12] for i in range(0, vertices*24, 24))
        nrm = b"".join(body[i+12:i+24] for i in range(0, vertices*24, 24))
        assert base64.b64decode(g["positions"], validate=True) == pos
        assert base64.b64decode(g["normals"], validate=True) == nrm
        payload = base64.b64decode(g["indices"].removeprefix("u16le:"), validate=True)
        want = [i for count, *indices in struct.iter_unpack("<B3i", body[vertices*24:])
                if count == 3 for i in indices]
        got = [i for i, in struct.iter_unpack("<H", payload)]
        assert got == want and len(got) == faces * 3
        assert g["indices"] == "u16le:" + base64.b64encode(payload).decode()
        run(cli, root, "export", "--scene", "edit.json", "--out", "saved.ply")
        assert (root / "saved.ply").read_bytes() == ply
        print(f"Island: {vertices} vertices, {faces} triangles, {len(got)} indices. Raw geometry and round-trip PLY identical.")
        print(f"Editable JSON: {len(data)} bytes; cap 2097152, headroom {2097152-len(data)}.")
        print(f"Wire lengths: coordinates {len(g['positions'])}, normals {len(g['normals'])}, index field {len(g['indices'])+2} incl. JSON quotes.")
        print(f"PLY {len(ply)} bytes SHA-256 {hashlib.sha256(ply).hexdigest()}.")
        legacy = dict(g, kind="mesh_packed", indices=got)
        old = dict(parsed, objects=[dict(parsed["objects"][0], geometry=legacy)])
        size = len(json.dumps(old, separators=(",", ":"), ensure_ascii=False).encode())
        print(f"Same exact scene in old packed vector/numeric index layout: {size} JSON bytes.")


if __name__ == "__main__":
    main()
