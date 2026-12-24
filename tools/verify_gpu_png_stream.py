#!/usr/bin/env python3
"""Compare GPU PNG capture with the prior packed path, without timing claims."""
import argparse
import base64
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as binary:
        for block in iter(lambda: binary.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data)))


def mixed_scene():
    # A single asymmetric RGBA8 source, used both as alpha-ignored OPAQUE
    # and as a real cut-out on a different mesh in front of a receiver.
    raw = bytes([0, 230, 23, 71, 255, 19, 210, 65, 0,
                 0, 74, 41, 237, 0, 253, 191, 37, 255])
    image = (b"\x89PNG\r\n\x1a\n"
             + chunk(b"IHDR", struct.pack(">2I5B", 2, 2, 8, 6, 0, 0, 0))
             + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))

    def quad(name, x0, x1, y0, y1, z, color, texture=None):
        obj = {
            "id": name, "position": [0, 0, 0],
            "geometry": {
                "kind": "mesh",
                "positions": [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]],
                "normals": [[0, 0, 1]] * 4, "indices": [0, 1, 2, 0, 2, 3],
                "uv": [[0, 1], [1, 1], [1, 0], [0, 0]],
            },
            "material": {"base_color": color, "roughness": 0.62, "metallic": 0.0},
        }
        if texture is not None:
            obj["base_color_texture"] = texture
        return obj

    return {
        "version": 1,
        "camera": {"eye": [0, 0, 5], "target": [0, 0, 0], "fov_y_deg": 45},
        "light": {"direction": [1.2, -0.35, 2], "color": [1, 0.93, 0.81], "intensity": 3.2},
        "images": [base64.b64encode(image).decode("ascii")],
        "objects": [
            quad("receiver", -3, 3, -2, 2, -0.8, [0.38, 0.26, 0.16]),
            quad("opaque", -1.5, -0.1, -0.9, 0.9, 0, [1, 0.86, 0.59], {"image": 0, "alpha_factor": 1}),
            quad("mask", 0.1, 1.5, -0.9, 0.9, 0.1, [0.67, 0.93, 1],
                 {"image": 0, "alpha_factor": 1, "alpha_cutoff": 0.5}),
        ],
    }


def invoke(binary, args, *, refuse=False):
    result = subprocess.run([str(binary), *map(str, args)], capture_output=True, timeout=50)
    assert bool(result.returncode) == refuse, (args, result.returncode, result.stdout, result.stderr)
    return json.loads(result.stderr if refuse else result.stdout)


def decode(ffmpeg, path):
    return subprocess.run(
        [ffmpeg, "-v", "error", "-threads", "1", "-i", str(path), "-f", "rawvideo",
         "-pix_fmt", "rgba", "-threads", "1", "pipe:1"],
        check=True, capture_output=True, timeout=45,
    ).stdout


def run(work, old, new, ffmpeg, identity):
    studio = work / "studio.scene.json"
    invoke(old, ["demo", "--preset", "studio", "--out", studio])
    mixed = work / "mixed.scene.json"
    masked = mixed_scene()
    mixed.write_text(json.dumps(masked, sort_keys=True, separators=(",", ":")) + "\n",
                     encoding="utf-8")
    evidence = {
        **identity,
        "native_scenes_sha256": {p.name: sha(p.read_bytes()) for p in (studio, mixed)}, "cases": [],
        "scope": "offscreen software Mesa GL bytes, no timing, residency or Windows inference",
    }
    for name, source in (("studio", studio), ("mixed", mixed)):
        for width in (64, 65):
            for angle in (0, 1.5):
                height = 37
                args = ["render", "--backend", "gpu", "--scene", source,
                        "--width", width, "--height", height, "--shadow-angle", angle]
                outputs = []
                for role, exe in (("packed", old), ("mapped", new)):
                    path = work / f"{name}-{width}-{angle}-{role}.png"
                    got = invoke(exe, [*args, "--out", path])
                    assert got["backend"] == "wgpu" and got["adapter_is_software"], got
                    assert "llvmpipe" in got["adapter"].lower() and "(Gl," in got["adapter"], got
                    assert got["samples_per_pixel"] == 4, got
                    assert got["shadow_filter"] == ("fixed_pcf" if angle == 0 else "contact_hardening"), got
                    assert got["measurement"] == "offscreen draw and readback", got
                    payload = path.read_bytes()
                    assert payload[:8] == b"\x89PNG\r\n\x1a\n" and payload[25] == 6, path
                    rgba = decode(ffmpeg, path)
                    assert len(rgba) == 4 * width * height and set(rgba[3::4]) == {255}, path
                    key = ("adapter", "samples_per_pixel", "shadow_filter", "renderer_bytes")
                    outputs.append((payload, rgba, tuple(got[k] for k in key)))
                assert outputs[0] == outputs[1], (name, width, height, angle)
                png, rgba, signature = outputs[0]
                evidence["cases"].append({
                    "scene": name, "dims": [width, height], "shadow_angle": angle,
                    "png_sha256": sha(png), "ffmpeg_rgba_sha256": sha(rgba),
                    "adapter": signature[0], "samples_per_pixel": signature[1],
                    "logical_gpu_bytes": signature[3],
                })
    denied = work / "held.png"
    denied.mkdir()
    sentinel = denied / "sentinel"
    sentinel.write_bytes(b"untouched")
    args = ["render", "--backend", "gpu", "--scene", mixed, "--width", 65,
            "--height", 37, "--shadow-angle", 0, "--out", denied]
    for exe in (old, new):
        expected = invoke(exe, args, refuse=True)["error"]
        assert expected["code"] == "output_io" and expected["path"] == str(denied), expected
        assert sentinel.read_bytes() == b"untouched" and list(denied.iterdir()) == [sentinel]
    assert not list(work.glob(".rozz-*.tmp"))
    return evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--proof-dir", type=Path)
    a = p.parse_args()
    old, new = a.baseline.resolve(strict=True), a.candidate.resolve(strict=True)
    if not old.is_file() or not new.is_file():
        p.error("baseline and candidate must be regular executable files")
    baseline_sha = sha_file(old)
    candidate_sha = baseline_sha if old == new else sha_file(new)
    if baseline_sha == candidate_sha:
        p.error(f"baseline and candidate have identical executable SHA-256: {baseline_sha}")
    identity = {"baseline_sha256": baseline_sha, "candidate_sha256": candidate_sha}
    if not os.environ.get("WGPU_BACKEND") == "gl":
        p.error("select the software GL witness with WGPU_BACKEND=gl and LIBGL_ALWAYS_SOFTWARE=1")
    if a.proof_dir:
        work = a.proof_dir.resolve()
        work.mkdir(mode=0o700)
        evidence = run(work, old, new, a.ffmpeg, identity)
    else:
        with tempfile.TemporaryDirectory(prefix="rozz-gpu-png-") as d:
            evidence = run(Path(d), old, new, a.ffmpeg, identity)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
