#!/usr/bin/env python3
"""Independently check OBJ corner import, including exact own-writer replay."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from verify_static_obj import cli, fixture, glb_meshes

HINGE = """o seam
v 0 0 0
v 2 0 0
v 0 1 0
v 0 0 1
vt .125 .25
vt .375 .875
vt 1.25 -.25
vt -.375 .625
vt .875 1.5
vt .5 0
vn .6 0 .8
vn 0 .6 .8
s 1
f 1/1/1 2/2/1 3/3/1
f -4/-3/-1 -2/-2/-1 -1/-1/-1
"""


def sha(b):
    return hashlib.sha256(b).hexdigest()


def columns(path, prefix):
    return [list(map(float, line.split()[1:])) for line in path.read_text().splitlines()
            if line.startswith(prefix + " ")]


def verify(binary, baseline, blender, artifact_dir):
    with tempfile.TemporaryDirectory(prefix="rozz-obj-reader-") as where:
        work = Path(where)
        original = work/"corner.obj"
        original.write_text(HINGE, encoding="ascii")
        report = cli(binary, work, "import", "--asset", original, "--out", "editable.json")
        assert (report["import"]["vertices"], report["import"]["triangles"]) == (6, 2)
        assert report["import"]["warnings"] == []
        mesh = json.loads((work/"editable.json").read_bytes())["objects"][0]["geometry"]
        creator_vt = columns(original, "vt")
        creator_vn = columns(original, "vn")
        assert mesh["uv"] == [[u, 1.0-v] for u, v in creator_vt]
        assert mesh["normals"] == [creator_vn[0]]*3 + [creator_vn[1]]*3
        assert mesh["indices"] == list(range(6))
        cli(binary, work, "export", "--scene", "editable.json", "--out", "converted.glb")
        (pts, nrm, uv, indices), = glb_meshes(work/"converted.glb")
        assert [list(p) for p in pts] == mesh["positions"] and indices == list(range(6))
        assert [list(p) for p in uv] == mesh["uv"] and len(nrm) == 6
        cli(binary, work, "export", "--scene", "editable.json", "--out", "from-reader.obj")
        after = work/"from-reader.obj"
        assert columns(after, "vt") == creator_vt
        assert columns(after, "vn") == [creator_vn[0]]*3 + [creator_vn[1]]*3
        # The old writer fixture includes an authored-UV group, an absent-UV
        # group, then another authored-UV group. Verify the actual old CLI.
        (work/"writer-scene.json").write_text(json.dumps(fixture()), encoding="utf-8")
        cli(baseline or binary, work, "export", "--scene", "writer-scene.json", "--out", "own-old.obj")
        cli(binary, work, "import", "--asset", "own-old.obj", "--out", "round.json")
        cli(binary, work, "export", "--scene", "round.json", "--out", "own-new.obj")
        own = (work/"own-old.obj").read_bytes()
        assert own == (work/"own-new.obj").read_bytes()
        blender_out = None
        if blender:
            outer = Path(__file__).resolve().with_name("verify_static_obj.py")
            proc = subprocess.run([blender,"--background","--factory-startup","--threads","1",
                                   "--python-exit-code","2","--python",outer,"--",
                                   "--blender-inner",original,work/"converted.glb","2","6"],
                                  cwd=work, capture_output=True, text=True)
            assert proc.returncode == 0, proc.stdout+proc.stderr
            proof, = (line for line in proc.stdout.splitlines() if line.startswith("OBJ-BLENDER "))
            blender_out = json.loads(proof.removeprefix("OBJ-BLENDER "))
        if artifact_dir:
            artifact_dir.mkdir(parents=True,exist_ok=True)
            for n in ("corner.obj","editable.json","converted.glb","from-reader.obj","own-old.obj","own-new.obj"):
                shutil.copyfile(work/n,artifact_dir/n)
        print(json.dumps(dict(original_faces=2, native_corners=6, authored_uvs=6,
                              negative_indices_verified=True, own_writer_bytes_equal=True,
                              from_prior_binary=bool(baseline), own_writer_sha256=sha(own),
                              converted_glb_sha256=sha((work/"converted.glb").read_bytes()),
                              blender=blender_out), indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O: this verifier uses assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary",type=lambda p:Path(p).resolve())
    parser.add_argument("--baseline",type=lambda p:Path(p).resolve())
    parser.add_argument("--blender")
    parser.add_argument("--proof-dir",type=lambda p:Path(p).resolve())
    args=parser.parse_args()
    verify(args.binary,args.baseline,args.blender,args.proof_dir)
