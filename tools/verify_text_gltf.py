#!/usr/bin/env python3
"""Independent check of self-contained CLI glTF, optionally imported by Blender."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

PREFIX = "data:application/gltf-buffer;base64,"
TOOLS = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cli(exe, cwd, *args):
    out = subprocess.run([exe, *args], cwd=cwd, capture_output=True)
    assert out.returncode == 0, out.stderr.decode(errors="replace")
    result = json.loads(out.stdout)
    assert result["ok"]
    return result


def unpack_glb(bytes_):
    magic, version, length, n, tag = struct.unpack_from("<4sIII4s", bytes_)
    assert (magic, version, length, tag) == (b"glTF", 2, len(bytes_), b"JSON")
    doc = json.loads(bytes_[20:20+n])
    bin_len, bin_tag = struct.unpack_from("<I4s", bytes_, 20+n)
    body = bytes_[28+n:]
    assert bin_tag == b"BIN\0" and len(body) == bin_len
    return doc, body


def verify(exe, baseline, blender, artifact_dir):
    with tempfile.TemporaryDirectory(prefix="rozz-text-gltf-") as d:
        work = Path(d)
        fixture = work / "fixture"
        legacy = subprocess.run([sys.executable, TOOLS / "verify_embedded_png.py",
                                 exe, "--proof-dir", fixture], cwd=work,
                                capture_output=True, text=True)
        assert legacy.returncode == 0, legacy.stderr
        standalone = work / "portable"
        standalone.mkdir()
        path = standalone / "only.gltf"
        report = cli(exe, work, "export", "--scene", fixture / "scene.json", "--out", path)
        assert report["format"] == "gltf" and report["scope"] == "static_self_contained"
        assert list(standalone.iterdir()) == [path]
        text = path.read_bytes()
        assert text.startswith(b"{") and not text.startswith(b"glTF")
        metadata = json.loads(text)
        buf, = metadata["buffers"]
        uri = buf.pop("uri")
        assert uri.startswith(PREFIX)
        decoded = base64.b64decode(uri[len(PREFIX):], validate=True)
        assert len(decoded) == buf["byteLength"]
        control = (fixture / "out.glb").read_bytes()
        assert unpack_glb(control) == (metadata, decoded)
        image, = metadata["images"]
        assert image["mimeType"] == "image/png" and "uri" not in image
        v = metadata["bufferViews"][image["bufferView"]]
        authored = (fixture / "authored.png").read_bytes()
        start = v.get("byteOffset", 0)
        assert decoded[start:start+v["byteLength"]] == authored
        assert metadata["meshes"][0]["primitives"][0]["attributes"].keys() >= {
            "POSITION", "NORMAL", "TEXCOORD_0",
        }
        # A procedural island spans many encoder-buffer flushes. Its
        # decoded text bytes must still be the exact regular GLB BIN.
        cli(exe, work, "export", "--preset", "island", "--out", "island.gltf")
        cli(exe, work, "export", "--preset", "island", "--out", "island.glb")
        island_text = (work/"island.gltf").read_bytes()
        island_doc = json.loads(island_text)
        island_uri = island_doc["buffers"][0].pop("uri")
        assert island_uri.startswith(PREFIX)
        island_body = base64.b64decode(island_uri[len(PREFIX):], validate=True)
        assert unpack_glb((work/"island.glb").read_bytes()) == (island_doc, island_body)
        assert len(island_text) > 1024 * 1024 and len(island_body) > 8192

        # Existing scene JSON limits apply to typed metadata, not the
        # one inlined buffer. An unused tail is legal binary glTF storage.
        substantial = json.loads(text)
        inlined = decoded + bytes(2 * 1024 * 1024)
        substantial["buffers"][0] = {
            "byteLength": len(inlined), "uri": PREFIX + base64.b64encode(inlined).decode(),
        }
        huge_text = work/"large-buffer.gltf"
        huge_text.write_text(json.dumps(substantial, separators=(",", ":")))
        assert huge_text.stat().st_size > 2 * 1024 * 1024
        cli(exe, work, "import", "--asset", huge_text, "--out", "large-buffer.json")

        if baseline:
            cli(baseline, work, "export", "--scene", fixture/"scene.json", "--out", "prior.glb")
            assert (work / "prior.glb").read_bytes() == control
            cli(baseline, work, "export", "--preset", "studio", "--out", "prior-studio.glb")
            cli(exe, work, "export", "--preset", "studio", "--out", "studio.glb")
            assert (work / "prior-studio.glb").read_bytes() == (work / "studio.glb").read_bytes()
        cli(exe, work, "import", "--asset", path, "--out", "reopened.json")
        assert (work/"large-buffer.json").read_bytes() == (work/"reopened.json").read_bytes()
        native = json.loads((work/"reopened.json").read_bytes())
        before = json.loads((fixture/"scene.json").read_bytes())
        assert native["images"] == before["images"]
        assert native["objects"][0]["geometry"] == before["objects"][0]["geometry"]
        assert native["objects"][0]["base_color_texture"] == before["objects"][0]["base_color_texture"]
        native["camera"], native["light"] = before["camera"], before["light"]
        (work/"reopened.json").write_text(json.dumps(native))
        cli(exe, work, "render", "--scene", "reopened.json", "--width", "96", "--height", "96",
            "--out", "paint.png")
        assert (work/"paint.png").read_bytes() == (fixture/"paint.png").read_bytes()
        blender_proof = None
        if blender:
            checked = subprocess.run([blender,"--background","--factory-startup","--threads","1",
                                      "--python-exit-code","2","--python",
                                      TOOLS/"verify_embedded_png_blender.py","--",path,
                                      fixture/"authored.png"], cwd=work,
                                     capture_output=True, text=True)
            assert checked.returncode == 0, checked.stdout + checked.stderr
            proof, = (s for s in checked.stdout.splitlines() if s.startswith("BLENDER-CHECK "))
            blender_proof = proof
        assert list(standalone.iterdir()) == [path]
        if artifact_dir:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            for p in (path, fixture/"authored.png", fixture/"out.glb", work/"paint.png"):
                shutil.copyfile(p, artifact_dir / p.name)
        print(json.dumps(dict(gltf_sha256=sha(text), text_bytes=len(text), decoded_buffer_bytes=len(decoded),
                              buffer_sha256=sha(decoded), image_sha256=sha(authored),
                              png_output_sha256=sha((work/"paint.png").read_bytes()),
                              metadata_and_bin_equal_glb=True, previous_glb_equal=bool(baseline),
                              single_portable_file=True, island_text_bytes=len(island_text),
                              island_bin_bit_identical=True,
                              accepted_text_above_metadata_cap=huge_text.stat().st_size,
                              blender=blender_proof), indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O: this verifier uses assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda p: Path(p).resolve())
    parser.add_argument("--baseline", type=lambda p: Path(p).resolve())
    parser.add_argument("--blender", help="Independent reader executable, for example blender")
    parser.add_argument("--proof-dir", type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    verify(args.binary, args.baseline, args.blender, args.proof_dir)
