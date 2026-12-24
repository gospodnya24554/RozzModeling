#!/usr/bin/env python3
"""Independent OpenUSD reader for the public CLI. Requires Python package usd-core==25.11 only for verification."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path
from pxr import Sdf, Usd, UsdGeom, UsdUtils, UsdValidation

def run(exe, cwd, *args):
    return json.loads(subprocess.check_output([exe, *args], cwd=cwd))


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fixture(path, component, raw, normals):
    # Split both corners on the common edge: coincident points retain different UVs.
    points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 0, 0), (1, 1, 0), (0, 1, 0)]
    positions = b"".join(struct.pack("<3f", *row) for row in points)
    normal_bytes = struct.pack("<3f", 0, 0, 1) * len(points)
    fmt = {5121: "<2B2x", 5123: "<2H", 5126: "<2f"}[component]
    uvs = b"".join(struct.pack(fmt, *row) for row in raw)
    binary = positions + normal_bytes + uvs
    views = [{"buffer": 0, "byteLength": len(part), "byteOffset": offset}
             for part, offset in ((positions, 0), (normal_bytes, len(positions)),
                                  (uvs, len(positions) + len(normal_bytes)))]
    if component == 5121:
        views[2]["byteStride"] = 4
    attrs = {"POSITION": 0, "TEXCOORD_0": 2}
    if normals:
        attrs["NORMAL"] = 1
    doc = {
        "asset": {"version": "2.0"}, "buffers": [{"byteLength": len(binary)}], "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "count": 6, "type": "VEC3", "componentType": 5126, "min": [0,0,0], "max": [1,1,0]},
            {"bufferView": 1, "count": 6, "type": "VEC3", "componentType": 5126},
            {"bufferView": 2, "count": 6, "type": "VEC2", "componentType": component, "normalized": component != 5126},
        ], "scene": 0, "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"mesh": 0, "scale": [-2, 1, 1]}, {"mesh": 1}],
        "meshes": [{"primitives": [{"attributes": attrs}]}, {"primitives": [{"attributes": {"POSITION": 0}}]}],
    }
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(binary))
                     + struct.pack("<I4s", len(header), b"JSON") + header
                     + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def verify_stage(usda, glb, source_uv):
    diagnostics = UsdUtils.CoalescingDiagnosticDelegate()
    stage = Usd.Stage.Open(str(usda.resolve()))
    assert stage and stage.GetDefaultPrim().GetName() == "RozzModeling"
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y and UsdGeom.GetStageMetersPerUnit(stage) == 1
    layer = stage.GetRootLayer()
    assert not layer.subLayerPaths and not layer.GetExternalReferences()
    assert all(p.GetTypeName() in ("Mesh", "Xform") for p in stage.Traverse())
    raw = glb.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20+n])
    buffer = memoryview(raw)[28+n:]

    def rows(accessor):
        a = doc["accessors"][accessor]
        view = doc["bufferViews"][a["bufferView"]]
        fmt = {(5123, "SCALAR"): "<H", (5125, "SCALAR"): "<I",
               (5126, "VEC2"): "<2f", (5126, "VEC3"): "<3f"}[(a["componentType"], a["type"])]
        stride = view.get("byteStride", struct.calcsize(fmt))
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return [struct.unpack_from(fmt, buffer, start + i * stride) for i in range(a["count"])]

    count = len(doc["meshes"])
    assert len([p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]) == count
    vertices = faces = st_count = 0
    for i, obj in enumerate(doc["meshes"]):
        mesh = UsdGeom.Mesh.Get(stage, f"/RozzModeling/Mesh_{i}")
        assert mesh and mesh.GetOrientationAttr().Get() == "rightHanded"
        assert mesh.GetSubdivisionSchemeAttr().Get() == "none"
        assert mesh.GetNormalsInterpolation() == "vertex"
        primitive = obj["primitives"][0]
        attrs = primitive["attributes"]
        points = [tuple(x) for x in mesh.GetPointsAttr().Get()]
        inds = list(mesh.GetFaceVertexIndicesAttr().Get())
        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        assert points == rows(attrs["POSITION"])
        assert [tuple(x) for x in mesh.GetNormalsAttr().Get()] == rows(attrs["NORMAL"])
        assert inds == [x for x, in rows(primitive["indices"])] and counts == [3] * (len(inds) // 3)
        assert UsdGeom.Mesh.ValidateTopology(inds, counts, len(points))[0]
        st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
        if source_uv is None or i != 0:
            assert "TEXCOORD_0" not in attrs and not st
        else:
            uv = rows(attrs["TEXCOORD_0"])
            assert uv == source_uv, (uv, source_uv)
            assert st and st.GetTypeName() == Sdf.ValueTypeNames.TexCoord2fArray
            assert st.GetInterpolation() == "vertex" and not st.IsIndexed()
            got = [tuple(x) for x in st.Get()]
            assert got == [(u, f32(1 - v)) for u, v in source_uv]
            assert len(got) == len(points) and len(set(zip(points, got))) > len(set(points))
            st_count += len(got)
        vertices += len(points)
        faces += len(counts)
    check = UsdValidation.ValidationRegistry().GetOrLoadValidatorByName("usdGeomValidators:StageMetadataChecker")
    errors = UsdValidation.ValidationContext([check]).Validate(stage)
    assert not errors, errors
    messages = diagnostics.TakeUncoalescedDiagnostics()
    assert not messages, [message.commentary for message in messages]
    return count, vertices, faces, st_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--baseline", type=Path, help="optional earlier GLB writer for byte-for-byte comparison")
    parser.add_argument("--prior-usda", type=Path, help="optional directory with previously verified no-UV studio.usda and island.usda")
    args = parser.parse_args()
    assert Usd.GetVersion() == (0, 25, 11), Usd.GetVersion()
    exe = args.binary.resolve()
    baseline = args.baseline.resolve() if args.baseline else None
    prior = args.prior_usda.resolve() if args.prior_usda else None
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        def pair(stem, flags, expected):
            usda, glb = cwd / (stem + ".usda"), cwd / (stem + ".glb")
            report = run(exe, cwd, "export", *flags, "--out", usda.name)
            assert report["format"] == "usda" and report["scope"] == "geometry_only"
            run(exe, cwd, "export", *flags, "--out", glb.name)
            if baseline:
                run(baseline, cwd, "export", *flags, "--out", "prior.glb")
                assert glb.read_bytes() == (cwd / "prior.glb").read_bytes()
            if prior and expected is None:
                assert usda.read_bytes() == (prior / usda.name).read_bytes()
            result = verify_stage(usda, glb, expected)
            print(f"{stem}: meshes={result[0]}, vertices={result[1]}, triangles={result[2]}, "
                  f"st={result[3]}, GLB SHA256 {hashlib.sha256(glb.read_bytes()).hexdigest()}")
        for preset in ["studio", "island"]:
            pair(preset, ["--preset", preset], None)
        cases = [
            (5126, 1, [(-0.25, 1.5),(0.5, 0.125),(1.25,-0.125),(2.25,-0.5),(-1.25,2.5),(0,1)]),
            (5121, 255, [(0,255),(100,43),(72,199),(111,250),(120,79),(255,0)]),
            (5123, 65535, [(0,65535),(9999,52421),(6,32767),(20705,10020),(16000,313),(65535,0)]),
        ]
        for normals in (False, True):
            for component, scale, data in cases:
                fixture(cwd / "in.glb", component, data, normals)
                run(exe, cwd, "import", "--asset", "in.glb", "--out", "scene.json")
                order = range(6) if normals else [0,2,1,3,5,4]
                expected = [tuple(f32(x / scale) for x in data[i]) for i in order]
                pair(f"uv-{component}-normal-{int(normals)}", ["--scene", "scene.json"], expected)
        large = f32(3.4028234663852886e38)
        tiny = f32(2.0 ** -149)
        data = [(large, -1e20), (-large, tiny), (1e30, large), (tiny, -large), (-1e30, 0), (0, 1)]
        fixture(cwd / "extremes.glb", 5126, data, True)
        run(exe, cwd, "import", "--asset", "extremes.glb", "--out", "extremes.json")
        pair("uv-finite-range", ["--scene", "extremes.json"], [tuple(f32(x) for x in row) for row in data])
    print("OpenUSD 25.11: all stage metadata, topology, geometry, optional vertex st and UV seams agree.")
    if baseline:
        print("All nine GLBs are byte-identical to the supplied baseline.")
    if prior:
        print("Both no-UV USDA files are byte-identical to the prior writer.")


if __name__ == "__main__":
    main()
