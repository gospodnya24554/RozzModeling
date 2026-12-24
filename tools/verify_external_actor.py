#!/usr/bin/env python3
"""Replay real actor-project CLI commands using one caller-supplied Walk/Run GLB."""
import argparse
import base64
import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from io import BytesIO
from PIL import Image, ImageChops


def late_precision_fixture(path):
    """A valid thin edge survives local x=16 but collapses at x=32 in f32."""
    sealed = Path(__file__).resolve().parents[1] / "tests/fixtures/external-rig-r125-cancel.glb.b64"
    b = base64.b64decode(sealed.read_bytes())
    size = int.from_bytes(b[12:16], "little")
    doc = json.loads(b[20:20+size])
    raw = bytearray(b[28+size:])
    edge = 1.5 * 2**-20
    # Positive x separation rounds to one ULP at x=16. After adding the
    # project displacement, that ULP is a tie at x=32 and both vertices
    # are rounded to the same even float32. All source triangles stay valid.
    struct.pack_into("<f", raw, 12, edge)
    doc["accessors"][0]["max"][0] = edge
    doc["animations"][0]["name"] = "Walk"
    pos = doc["bufferViews"][8]["byteOffset"]
    struct.pack_into("<9f", raw, pos, 0,0,0, 0,0,0, 16,0,0)
    # A second pair of independently owned accessor/view rows for Run.
    for index in (7, 8):
        view = dict(doc["bufferViews"][index])
        old = view["byteOffset"]
        view["byteOffset"] = len(raw)
        raw.extend(raw[old:old+view["byteLength"]])
        doc["bufferViews"].append(view)
        acc = dict(doc["accessors"][index])
        acc["bufferView"] = len(doc["bufferViews"])-1
        doc["accessors"].append(acc)
    other = copy.deepcopy(doc["animations"][0])
    other.update(name="Run")
    other["samplers"][0].update(input=9,output=10)
    doc["animations"].append(other)
    doc["buffers"][0]["byteLength"] = len(raw)
    j = json.dumps(doc, separators=(",",":")).encode()
    j += b" " * (-len(j) % 4)
    path.write_bytes(struct.pack("<4sIII4s",b"glTF",2,28+len(j)+len(raw),len(j),b"JSON") +
                     j + struct.pack("<I4s",len(raw),b"BIN\0") + raw)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("binary", type=Path)
    arg.add_argument("asset", type=Path)
    arg.add_argument("--reference", type=Path, help="frozen R127 executable for raw GLB controls")
    arg.add_argument("--fps", type=int, default=8)
    args = arg.parse_args()
    exe = args.binary.resolve(strict=True)
    asset = args.asset.resolve(strict=True).read_bytes()

    reference = args.reference.resolve(strict=True) if args.reference else exe
    def run(*cmd, fail=False, binary=exe):
        result = subprocess.run([binary, *map(str, cmd)], capture_output=True)
        if fail:
            assert result.returncode != 0, (cmd, result.stdout)
            return json.loads(result.stderr)
        assert result.returncode == 0, (cmd, result.stderr.decode())
        return json.loads(result.stdout)

    with tempfile.TemporaryDirectory(prefix="rozz-actor-") as tmp:
        tmp = Path(tmp)
        src = tmp / "original.glb"
        src.write_bytes(asset)
        p0, p1, p2 = (tmp / (stem + ".rzactor") for stem in ("origin", "east", "west"))
        run("place-external-actor", "--asset", src, "--translate", "0,0,0", "--out", p0)
        run("place-external-actor", "--actor-project", p0, "--translate", "0.375,0,-0.125", "--out", p1)
        run("place-external-actor", "--actor-project", p1, "--translate", "-0.25,0,0.125", "--out", p2)
        assert src.read_bytes() == asset
        head = struct.Struct("<8sI3f")
        assert head.size == 24
        for path, xyz in [(p0, (0, 0, 0)), (p1, (.375, 0, -.125)), (p2, (-.25, 0, .125))]:
            assert path.read_bytes() == head.pack(b"RZACTR1\0", len(asset), *xyz) + asset

        flags = ["--fps", args.fps, "--width", 128, "--height", 112]
        controls = {}
        for clip in ("Walk", "Run"):
            dest = tmp / ("raw" + clip + ".png")
            receipt = run("play-external-rig", "--asset", src, "--clip", clip, *flags, "--out", dest, binary=reference)
            controls[clip] = (dest.read_bytes(), receipt)
        src.unlink()  # only sealed copies remain
        fresh = tmp / "moved"
        fresh.mkdir()
        p2 = Path(shutil.move(p2, fresh / p2.name))
        restored = fresh / "original.glb"
        run("extract-external-actor", "--actor-project", p2, "--out", restored)
        assert restored.read_bytes() == asset
        restored.unlink()
        summary = {}
        for clip, (raw, control) in controls.items():
            variants = []
            for name, project in [("origin", p0), ("east", p1), ("west", p2)]:
                dest = fresh / (name + clip + ".png")
                check = run("play-external-rig", "--actor-project", project, "--clip", clip,
                            *flags, "--out", dest)
                for k in ("camera", "light", "times_seconds", "intervals", "vertices", "triangles",
                          "mesh_root_order", "material_order"):
                    assert check[k] == control[k], (name, clip, k)
                variants.append(dest.read_bytes())
            assert variants[0] == raw, clip
            assert len(set(variants)) == 3, clip
            visible_changes = []
            for changed in variants[1:]:
                with Image.open(BytesIO(raw)) as a, Image.open(BytesIO(changed)) as b:
                    assert a.n_frames == b.n_frames == control["frames"]
                    diffs = []
                    for i in range(a.n_frames):
                        a.seek(i); b.seek(i)
                        d = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
                        red, green, blue = d.split()
                        max_channel = ImageChops.lighter(ImageChops.lighter(red, green), blue)
                        diffs.append(d.width * d.height - max_channel.histogram()[0])
                    assert min(diffs) > 0
                    visible_changes.append([min(diffs), max(diffs)])
            summary[clip] = {"changed_rgb_pixels_min_max": visible_changes,"frames": control["frames"], "raw_equal_at_origin": True,
                             "vertices": control["vertices"], "triangles": control["triangles"],
                             "apng_sha256": [hashlib.sha256(v).hexdigest() for v in variants]}

        sentinel = fresh / "used.glb"
        sentinel.write_bytes(b"existing")
        run("extract-external-actor", "--actor-project", p2, "--out", sentinel, fail=True)
        assert sentinel.read_bytes() == b"existing"
        for label, blob in [
            ("truncated", p2.read_bytes()[:-1]), ("trailing", p2.read_bytes() + b"x"),
            ("magic", b"!" + p2.read_bytes()[1:]),
            ("nan", head.pack(b"RZACTR1\0", len(asset), float("nan"), 0, 0) + asset),
            ("outside", head.pack(b"RZACTR1\0", len(asset), 0, 0, 32.5) + asset),
            ("fake", head.pack(b"RZACTR1\0", 3, 0, 0, 0) + b"bad"),
        ]:
            bad = fresh / (label + ".rzactor")
            bad.write_bytes(blob)
            dest = fresh / (label + ".glb")
            run("extract-external-actor", "--actor-project", bad, "--out", dest, fail=True)
            assert not dest.exists(), label
        for i, bad in enumerate(["32.0000001,0,0", "nan,0,0", "0,1e99,0", "0,0", "1e-50,0,0"]):
            dest = fresh / ("badshift" + str(i) + ".rzactor")
            run("place-external-actor", "--actor-project", p2, "--translate", bad, "--out", dest, fail=True)
            assert not dest.exists()
        # Refuse the entire output when a later posed triangle becomes
        # unrepresentable under world translation. Local/raw still succeeds.
        thin = fresh / "thin.glb"
        late_precision_fixture(thin)
        late = fresh / "thin.rzactor"
        run("place-external-actor", "--asset", thin, "--translate", "16,0,0", "--out", late)
        raw = fresh / "raw-thin.png"
        flags = ["--clip", "Walk", "--fps", "4", "--width", "65", "--height", "59"]
        local = run("play-external-rig", "--asset", thin, *flags, "--out", raw, binary=reference)
        assert local["frames"] == 5
        blocked = fresh / "late-thin.png"
        fault = run("play-external-rig", "--actor-project", late, *flags, "--out", blocked, fail=True)
        assert fault["error"]["code"] == "actor_placement_precision" and not blocked.exists(), fault
        print(json.dumps({"reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
                          "candidate_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
                          "input_sha256": hashlib.sha256(asset).hexdigest(),
                          "embedded_bytes": len(asset), "header": head.size,
                          "late_f32_placement_refusal": fault["error"]["code"],
                          "relocated_without_source": True, "clips": summary}, indent=2))


if __name__ == "__main__":
    main()
