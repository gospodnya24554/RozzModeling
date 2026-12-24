#!/usr/bin/env python3
"""Check actual static USDA export/import via independent native, text and GLB readback.

Only this script's small authored fixture is read by the optional OpenUSD
oracle. Refusal fixtures go to the RozzModeling CLI only.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from verify_static_obj import glb_meshes


# This is an oracle for the known output of the existing writer, not a USD reader.
_STAGE = re.compile(
    r'#usda 1\.0\s*\(\s*defaultPrim = "RozzModeling"\s*upAxis = "Y"\s*'
    r'metersPerUnit = 1\s*\)\s*def Xform "RozzModeling"\s*\{(.*)\}\s*', re.S
)
_MESH = re.compile(
    r'\s*def Mesh "Mesh_([0-9]+)"\s*\{\s*uniform token subdivisionScheme = "none"\s*'
    r'uniform token orientation = "rightHanded"\s*point3f\[\] points = (\[[^]]*\])\s*'
    r'normal3f\[\] normals = (\[[^]]*\])\s*\(\s*interpolation = "vertex"\s*\)\s*'
    r'(?:texCoord2f\[\] primvars:st = (\[[^]]*\])\s*\(\s*interpolation = "vertex"\s*\)\s*)?'
    r'int\[\] faceVertexCounts = (\[[^]]*\])\s*int\[\] faceVertexIndices = (\[[^]]*\])\s*\}',
    re.S,
)
_MAX_OWN_STAGE = 64 * 1024
_F32 = struct.Struct("<f")


def f32(x):
    return _F32.unpack(_F32.pack(x))[0]


def f32_rows(rows):
    return tuple(tuple(f32(value) for value in row) for row in rows)


def fixture():
    points = [(0, 0, 0), (2, 0, 0), (0, 1.5, -1.125),
              (0, 0, 0), (0, 1.5, -1.125), (-1.25, 0.5, -0.375)]
    # Authored, unit f32, asymmetric, and not just the geometric face normal.
    normals = [(0, .6, .8), (.6, 0, .8), (.8, .6, 0),
               (-.6, 0, .8), (0, -.8, .6), (.6, -.8, 0)]
    uv = [(-0.0, .1), (-.375, .8), (1.25, -.125),
          (2.0, 1.5), (-3.125, -0.0), (2.0 ** -149, -(2.0 ** -24))]
    material = dict(base_color=[0.35, 0.55, 0.8], roughness=0.6, metallic=0.0)
    return dict(
        version=1,
        camera=dict(eye=[5, 6, 11], target=[0, 0, 0], fov_y_deg=49),
        light=dict(direction=[1, 2, 3], color=[1, 1, 1], intensity=2),
        objects=[
            dict(id="seam", position=[.75, -1.25, 2.5], material=material,
                 geometry=dict(kind="mesh", positions=points, normals=normals,
                               indices=[2, 0, 1, 4, 5, 3], uv=uv)),
            dict(id="no_uv", position=[-2.25, 1.5, -0.75], material=material,
                 geometry=dict(kind="mesh", positions=[(0, 0, 0), (0, 2, 0), (.5, 0, 1.25)],
                               normals=[(0, 0, 1), (0, .8, .6), (.6, .8, 0)], indices=[1, 2, 0])),
        ],
    )


def native_arrays(scene):
    arrays = []
    assert scene["version"] == 1 and not scene.get("images")
    for ob in scene["objects"]:
        data = ob["geometry"]
        assert data["kind"] == "mesh"
        assert not any(ob.get(k) for k in (
            "base_color_texture", "normal_texture", "metallic_roughness_texture"
        ))
        # The loaded native mesh is placed in world-space with one f32 add.
        points = tuple(tuple(f32(f32(offset) + f32(local))
                             for offset, local in zip(ob["position"], row, strict=True))
                       for row in data["positions"])
        arrays.append((points, f32_rows(data["normals"]), f32_rows(data.get("uv", ())),
                       data["indices"]))
    return arrays


def own_stage(path):
    with path.open("rb") as stream:
        raw = stream.read(_MAX_OWN_STAGE + 1)
    assert len(raw) <= _MAX_OWN_STAGE, path
    stage = _STAGE.fullmatch(raw.decode("ascii"))
    assert stage, f"unexpected metadata or outer structure in {path}"
    body, = stage.groups()

    def vectors(text, arity):
        rows = ast.literal_eval(text)
        assert type(rows) is list
        assert all(type(row) is tuple and len(row) == arity and
                   all(type(v) in (float, int) for v in row) for row in rows)
        return f32_rows(rows)

    def integers(text):
        values = ast.literal_eval(text)
        assert type(values) is list and all(type(v) is int for v in values)
        return values

    offset = 0
    result = []
    while body[offset:].strip():
        part = _MESH.match(body, offset)
        assert part, f"unexpected mesh structure at character {offset} in {path}"
        mesh_id, points, normals, st, counts, indices = part.groups()
        assert mesh_id == str(len(result))
        p, n, uv, idx = vectors(points, 3), vectors(normals, 3), (
            vectors(st, 2) if st is not None else ()
        ), integers(indices)
        assert integers(counts) == [3] * (len(idx) // 3) and len(idx) % 3 == 0
        assert len(p) == len(n) and all(0 <= i < len(p) for i in idx)
        assert not uv or len(uv) == len(p)
        result.append((p, n, uv, idx))
        offset = part.end()
    return result


def with_v_flipped(meshes):
    # Round each transform from the values actually persisted in the source.
    return [(points, normals, tuple((s, f32(1.0 - t)) for s, t in uv), indices)
            for points, normals, uv, indices in meshes]


def compare(actual, expected, label):
    def bits(rows):
        # Bytes distinguish signed zero, which numeric float equality does not.
        return [tuple(_F32.pack(value) for value in row) for row in rows]

    actual = list(actual)
    assert len(actual) == len(expected), (label, "mesh count")
    for i, (found, want) in enumerate(zip(actual, expected, strict=True)):
        for name, a, b in zip(("points", "normals", "UV/st"), found[:3], want[:3], strict=True):
            assert bits(a) == bits(b), (label, i, name, a, b)
        assert list(found[3]) == list(want[3]), (label, i, "indices", found[3], want[3])


def call(binary, cwd, *args, succeeds=True):
    process = subprocess.run([binary, *args], cwd=cwd, capture_output=True, timeout=30)
    diagnostics = process.stderr.decode("utf-8", errors="replace")
    if succeeds:
        assert process.returncode == 0, (args, diagnostics)
        report = json.loads(process.stdout)
        assert report["ok"] and report["command"] == args[0], report
        return report
    assert process.returncode != 0 and not process.stdout, (args, diagnostics)
    error = json.loads(diagnostics)
    assert error["ok"] is False and error["error"]["code"], error
    return error["error"]["code"]


def check_openusd(path, expected):
    # Both files are generated from fixture(), and own_stage has already
    # rejected any text outside the geometry-only profile before this is called.
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    assert stage and stage.GetDefaultPrim().GetPath() == Sdf.Path("/RozzModeling")
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    layer = stage.GetRootLayer()
    assert not layer.subLayerPaths and not layer.GetExternalReferences()
    meshes = []
    prims = list(stage.Traverse())
    assert [p.GetTypeName() for p in prims] == ["Xform"] + ["Mesh"] * len(expected)
    for i, prim in enumerate(prims[1:]):
        assert prim.GetName() == f"Mesh_{i}"
        mesh = UsdGeom.Mesh(prim)
        assert mesh.GetSubdivisionSchemeAttr().Get() == "none"
        assert mesh.GetOrientationAttr().Get() == "rightHanded"
        assert mesh.GetNormalsInterpolation() == "vertex"
        points = mesh.GetPointsAttr().Get()
        normals = mesh.GetNormalsAttr().Get()
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        assert counts == [3] * (len(indices) // 3)
        assert UsdGeom.Mesh.ValidateTopology(indices, counts, len(points))[0]
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if st:
            assert st.GetTypeName() == Sdf.ValueTypeNames.TexCoord2fArray
            assert st.GetInterpolation() == "vertex" and not st.IsIndexed()
        meshes.append((points, normals, st.Get() if st else (), indices))
    compare(meshes, expected, "OpenUSD readback")
    return list(Usd.GetVersion())


def verify(binary, openusd):
    with tempfile.TemporaryDirectory(prefix="rozz-usda-roundtrip-") as temp:
        cwd = Path(temp)
        authored = fixture()
        native = native_arrays(authored)
        assert native[0][0][0] == native[0][0][3] and native[0][2][0] != native[0][2][3]
        (cwd / "authored.json").write_text(json.dumps(authored), encoding="utf-8")
        original = call(binary, cwd, "export", "--scene", "authored.json", "--out", "own.usda")
        assert original["format"] == "usda" and original["scope"] == "geometry_only"
        exported_st = own_stage(cwd / "own.usda")
        compare(exported_st, with_v_flipped(native), "initial USDA export")

        expected = with_v_flipped(exported_st)
        v_changes = sum(_F32.pack(v) != _F32.pack(back_v)
                        for source, back in zip(native, expected, strict=True)
                        for (_, v), (_, back_v) in zip(source[2], back[2], strict=True))
        assert v_changes == 3 and _F32.pack(expected[0][2][0][1]) == _F32.pack(0.10000002384185791)
        assert _F32.pack(expected[0][2][0][0]) == _F32.pack(-0.0)
        imported = call(binary, cwd, "import", "--asset", "own.usda", "--out", "round.json")["import"]
        meshes, vertices, triangles, uv_rows = (2, 9, 3, 6)
        assert (imported["objects"], imported["vertices"], imported["triangles"]) == (
            meshes, vertices, triangles
        )
        round_scene = json.loads((cwd / "round.json").read_bytes())
        compare(native_arrays(round_scene), expected, "editable project")
        call(binary, cwd, "export", "--scene", "round.json", "--out", "round.glb")
        glb = cwd / "round.glb"
        compare(glb_meshes(glb), expected, "GLB binary accessors")
        call(binary, cwd, "export", "--scene", "round.json", "--out", "round.usda")
        reexport = with_v_flipped(expected)
        compare(own_stage(cwd / "round.usda"), reexport, "re-exported USDA")

        # No resolver sees this input. The first mesh is real and the second
        # contains a bad final index, so success would reveal a partial commit.
        source = (cwd / "own.usda").read_text(encoding="ascii")
        bad, count = re.subn(r"(?<=faceVertexIndices = \[)1, 2, 0(?=\])", "1, 2, 99", source)
        assert count == 1
        (cwd / "bad.usda").write_text(bad, encoding="ascii")
        (cwd / "untouched.json").write_bytes(b"not a project: preservation sentinel\n")
        sentinel = (cwd / "untouched.json").read_bytes()
        arguments = ("import", "--asset", "bad.usda", "--out")
        bad_code = call(binary, cwd, *arguments, "untouched.json", succeeds=False)
        assert bad_code == "invalid_usda", bad_code
        assert (cwd / "untouched.json").read_bytes() == sentinel
        assert call(binary, cwd, *arguments, "absent.json", succeeds=False) == bad_code
        assert not (cwd / "absent.json").exists()

        usd_version = None
        if openusd:
            usd_version = check_openusd(cwd / "own.usda", exported_st)
            assert check_openusd(cwd / "round.usda", reexport) == usd_version
        return dict(meshes=meshes, vertices=vertices, triangles=triangles, uv_rows=uv_rows,
                    v_rounding_changed_rows=v_changes, openusd_version=usd_version,
                    invalid_last_index_preserved_destination=True, invalid_last_index_code=bad_code,
                    source_stage_sha256=hashlib.sha256((cwd / "own.usda").read_bytes()).hexdigest(),
                    readback_glb_sha256=hashlib.sha256(glb.read_bytes()).hexdigest())


def main():
    if not __debug__:
        raise SystemExit("run without -O: the verifier uses assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="existing RozzModeling CLI executable")
    parser.add_argument("--openusd", action="store_true", help="also use a locally installed pxr reader")
    args = parser.parse_args()
    print(json.dumps(verify(args.binary.resolve(strict=True), args.openusd), indent=2))


if __name__ == "__main__":
    main()
