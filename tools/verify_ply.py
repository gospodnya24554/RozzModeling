#!/usr/bin/env python3
"""Verify PLY CLI output and input with independent Blender 4.3.x PLY I/O."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

SEAM_POINTS = [(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 0., 0.), (1., 1., 0.), (0., 1., 0.)]
FACES = [(2, 0, 1), (3, 4, 5)]
BLENDER_POINTS = [p if i != 5 else (0., 1., 0.75) for i, p in enumerate(SEAM_POINTS)]
# Values a Blender lower-left UV layer would store; notably non-symmetric seams.
ST = [(-0.25, -0.5), (0.5, 0.875), (1.25, 1.125), (2.25, 1.5), (-1.25, -1.5), (0., 0.)]
NORMALS = [(0.6, 0., 0.8), (0., 0.6, 0.8), (0., 0., 1.)] * 2


def transpose_rows(meshes, attrs):
    return list(zip(*[[p[prop] for p in meshes] for prop in attrs]))


def run(binary, cwd, *args):
    proc = subprocess.run([str(binary), *args], cwd=cwd, capture_output=True, text=True)
    assert proc.returncode == 0 and not proc.stderr, (args, proc.stderr)
    return json.loads(proc.stdout)


def read_binary(path, blender_output=False):
    hdr, raw = path.read_bytes().split(b"end_header\n", 1)
    lines = hdr.decode().splitlines()
    assert lines[0] == "ply", lines
    text = blender_output and lines[1] == "format ascii 1.0"
    assert lines[1] == "format binary_little_endian 1.0" or text, lines
    count = next(int(line.split()[-1]) for line in lines if line.startswith("element vertex "))
    face_start = next(i for i, line in enumerate(lines) if line.startswith("element face "))
    faces = int(lines[face_start].split()[-1])
    attrs = [line.split()[-1] for line in lines[:face_start] if line.startswith("property float ")]
    index_type = "uint" if blender_output else "int"
    assert lines[face_start + 1] == f"property list uchar {index_type} vertex_indices"
    if text:
        rows = raw.decode().splitlines()
        assert len(rows) == count + faces
        vertices = [dict(zip(attrs, [struct.unpack("<f", struct.pack("<f", float(v)))[0] for v in row.split()]))
                    for row in rows[:count]]
        triangles = [[int(i) for i in row.split()] for row in rows[count:]]
        assert all(len(f) == 4 and f[0] == 3 for f in triangles)
        return vertices, [tuple(f[1:]) for f in triangles]
    offset = count * 4 * len(attrs)
    assert len(raw) == offset + faces * 13
    vertices = [dict(zip(attrs, row)) for row in struct.iter_unpack("<" + "f" * len(attrs), raw[:offset])]
    tris = []
    for n, *ids in struct.iter_unpack("<B3I" if blender_output else "<B3i", raw[offset:]):
        assert n == 3
        tris.append(tuple(ids))
    return vertices, tris


def glb_streams(path):
    raw = path.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20:20 + size])
    data = raw[28 + size:]

    def rows(accessor):
        a = gltf["accessors"][accessor]
        v = gltf["bufferViews"][a["bufferView"]]
        fmt = {(5126, "VEC3"): "<3f", (5126, "VEC2"): "<2f",
               (5123, "SCALAR"): "<H", (5125, "SCALAR"): "<I"}[(a["componentType"], a["type"])]
        offset = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride", struct.calcsize(fmt))
        return [struct.unpack_from(fmt, data, offset + i * stride) for i in range(a["count"])]

    positions, normals, triangles, st = [], [], [], []
    for m in gltf["meshes"]:
        prim = m["primitives"][0]
        attrs = prim["attributes"]
        base = len(positions)
        positions.extend(rows(attrs["POSITION"]))
        normals.extend(rows(attrs["NORMAL"]))
        if "TEXCOORD_0" in attrs:
            st.extend((s, 1 - t) for s, t in rows(attrs["TEXCOORD_0"]))
        indices = [base + i for i, in rows(prim["indices"])]
        triangles.extend(zip(indices[::3], indices[1::3], indices[2::3]))
    return positions, normals, triangles, st


def close_rows(actual, expected, tol=0.0):
    assert len(actual) == len(expected)
    for i, (a, b) in enumerate(zip(actual, expected)):
        assert math.dist(a, b) <= tol, (i, a, b, tol)


def inside_blender(root):
    import bpy
    print(f"Independent Blender {bpy.app.version_string} PLY import and export")
    expected = json.loads((root / "expected.json").read_text())
    for name, spec in expected.items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        opts = dict(filepath=str(root / (name + ".ply")), forward_axis="Y", up_axis="Z", merge_verts=False)
        assert "FINISHED" in bpy.ops.wm.ply_import(**opts)
        obj = bpy.context.object
        mesh = obj.data
        close_rows([tuple(v.co) for v in mesh.vertices], spec["positions"])
        assert [list(p.vertices) for p in mesh.polygons] == spec["faces"]
        if "st" in spec:
            corner_ids = [loop.vertex_index for loop in mesh.loops]
            assert mesh.uv_layers.active is not None
            close_rows([tuple(v.uv) for v in mesh.uv_layers.active.data],
                       [spec["st"][i] for i in corner_ids])
            assert mesh.has_custom_normals
            # Blender stores corner normals in an encoded normal frame (small numerical error).
            close_rows([tuple(n.vector) for n in mesh.corner_normals],
                       [spec["normals"][i] for i in corner_ids], 0.00025)
        else:
            assert mesh.uv_layers.active is None
        print(f"Blender read exact {name}: {len(mesh.vertices)} vertices, {len(mesh.polygons)} triangles")

    # Fresh source authored in the independent DCC, not parsed from Rozz output.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("ply_blender_witness")
    mesh.from_pydata(BLENDER_POINTS, [], FACES)
    for f in mesh.polygons:
        f.use_smooth = True
    mesh.update()
    uv = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        uv.data[loop.index].uv = ST[loop.vertex_index]
    obj = bpy.data.objects.new("ply_blender_witness", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    for name, ascii_format, normals, uv in [
        ("blender-binary", False, True, True),
        ("blender-ascii", True, True, True),
        ("blender-bare", False, False, False),
    ]:
        assert "FINISHED" in bpy.ops.wm.ply_export(
            filepath=str(root / (name + ".ply")), forward_axis="Y", up_axis="Z",
            ascii_format=ascii_format, export_colors="NONE", export_attributes=False,
            export_normals=normals, export_uv=uv, export_selected_objects=True)


def geom_scene():
    return {"version": 1, "camera": {"eye": [2, 3, 5], "target": [0, 0, 0], "fov_y_deg": 45},
            "light": {"direction": [0, 1, 0], "color": [1, 1, 1], "intensity": 1},
            "objects": [{"id": "seam", "position": [2, 3, 4],
                         "material": {"base_color": [1, 0, 0], "roughness": 1, "metallic": 0},
                         "geometry": {"kind": "mesh", "positions": SEAM_POINTS, "normals": NORMALS,
                                      "indices": [v for f in FACES for v in f], "uv": [(s, 1 - t) for s, t in ST]}}]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--baseline", type=Path, help="optional Recovery07 binary for GLB parity")
    p.add_argument("--blender", default="blender")
    args = p.parse_args()
    cli = args.binary.resolve()
    prev = args.baseline.resolve() if args.baseline else None
    with tempfile.TemporaryDirectory() as td:
        root = Path(td).resolve()
        (root / "seam.json").write_text(json.dumps(geom_scene()))
        expected = {}
        for name, flags in [("studio", ("--preset", "studio")), ("island", ("--preset", "island")),
                            ("seam", ("--scene", "seam.json"))]:
            report = run(cli, root, "export", *flags, "--out", name + ".ply")
            assert report["format"] == "ply" and report["scope"] == "geometry_only"
            assert "materials" in " ".join(report["warnings"])
            glb = root / (name + ".glb")
            run(cli, root, "export", *flags, "--out", glb.name)
            if prev:
                run(prev, root, "export", *flags, "--out", "baseline.glb")
                assert glb.read_bytes() == (root / "baseline.glb").read_bytes()
            points, normals, faces, st = glb_streams(glb)
            vertices, binary_faces = read_binary(root / (name + ".ply"))
            assert transpose_rows(vertices, ["x", "y", "z"]) == points
            assert transpose_rows(vertices, ["nx", "ny", "nz"]) == normals
            assert binary_faces == faces
            expected[name] = dict(positions=points, faces=faces)
            if st:
                assert transpose_rows(vertices, ["s", "t"]) == st
                expected[name].update(st=st, normals=normals)
                assert len(set(zip(points, st))) > len(set(points))
            else:
                assert all("s" not in row and "t" not in row for row in vertices)
            print(f"{name}: exact PLY relative to GLB points/normals/indices; GLB SHA256 {hashlib.sha256(glb.read_bytes()).hexdigest()}", flush=True)
        report = run(cli, root, "import", "--asset", "studio.ply", "--out", "studio-restored.json")
        assert report["import"]["vertices"] == len(expected["studio"]["positions"])
        assert report["import"]["triangles"] == len(expected["studio"]["faces"])
        run(cli, root, "export", "--scene", "studio-restored.json", "--out", "studio-restored.ply")
        assert (root / "studio.ply").read_bytes() == (root / "studio-restored.ply").read_bytes()
        print("Studio: PLY import/save/re-export byte-identical", flush=True)
        run(cli, root, "export", "--scene", "seam.json", "--out", "extensionless")
        assert (root / "extensionless").read_bytes() == (root / "seam.glb").read_bytes()
        (root / "expected.json").write_text(json.dumps(expected))
        subprocess.run([args.blender, "-b", "-t", "1", "--factory-startup", "--python-exit-code", "9",
                        "--python", str(Path(__file__).resolve()), "--", "--blender-stage", str(root)], check=True)

        for name in ("blender-binary", "blender-ascii", "blender-bare"):
            asset = root / (name + ".ply")
            result = run(cli, root, "import", "--asset", asset.name, "--out", "restored.json")
            assert result["import"]["vertices"] == 6 and result["import"]["triangles"] == 2
            mesh = json.loads((root / "restored.json").read_text())["objects"][0]["geometry"]
            run(cli, root, "export", "--scene", "restored.json", "--out", "restored.ply")
            original, original_faces = read_binary(asset, blender_output=True)
            vertices, faces = read_binary(root / "restored.ply")
            got = transpose_rows(vertices, ["x", "y", "z"])
            assert got == transpose_rows(original, ["x", "y", "z"])
            assert faces == original_faces
            # Blender numbers seam vertices in first-corner order; compare actual
            # topology/winding without assuming a particular external numbering.
            assert [[got[v] for v in face] for face in faces] == [[BLENDER_POINTS[i] for i in face] for face in FACES]
            if name == "blender-bare":
                assert "normals" not in mesh and "uv" not in mesh
                assert all("nx" not in v and "s" not in v for v in vertices)
            else:
                got_st = transpose_rows(vertices, ["s", "t"])
                assert got_st == transpose_rows(original, ["s", "t"])
                assert [[got_st[v] for v in face] for face in faces] == [[ST[i] for i in face] for face in FACES]
                got_normals = transpose_rows(vertices, ["nx", "ny", "nz"])
                assert got_normals == transpose_rows(original, ["nx", "ny", "nz"])
                assert len(set(got_normals)) > 1
            print(f"Rozz imported {name}: triangle order, coordinates, and UV/normal presence preserved.")


if __name__ == "__main__":
    if "--blender-stage" in sys.argv:
        inside_blender(Path(sys.argv[sys.argv.index("--blender-stage") + 1]))
    else:
        main()
