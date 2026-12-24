#!/usr/bin/env python3
"""Interoperate with VTK's independent binary STL writer and reader."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

from vtkmodules.vtkCommonCore import vtkPoints, vtkVersion
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkIOGeometry import vtkSTLReader, vtkSTLWriter

# Asymmetric closed tetrahedron. Fractions are representable float32 values
# and are kept exactly across the raw binary record and scene JSON.
POINTS = [(0.125, -0.5, 2.0), (2.25, -0.125, 2.5),
          (0.5, 1.75, 1.5), (-0.25, 0.125, 4.75)]
FACES = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
SHIFT = (3.0, -2.0, 0.625)


def vtk_write_stl(path):
    points = vtkPoints()
    for v in POINTS:
        points.InsertNextPoint(v)
    faces = vtkCellArray()
    for f in FACES:
        faces.InsertNextCell(3)
        for i in f:
            faces.InsertCellPoint(i)
    mesh = vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(faces)
    writer = vtkSTLWriter()
    writer.SetInputData(mesh)
    writer.SetFileTypeToBinary()
    writer.SetFileName(str(path))
    assert writer.Write() == 1


def vtk_read_stl(path, merge):
    reader = vtkSTLReader()
    reader.SetFileName(str(path))
    reader.SetMerging(merge)
    reader.Update()
    out = reader.GetOutput()
    faces = [tuple(out.GetPoint(cell.GetPointId(i)) for i in range(3))
             for cell in (out.GetCell(i) for i in range(out.GetNumberOfCells()))
             if cell.GetNumberOfPoints() == 3]
    assert len(faces) == out.GetNumberOfCells() == 4
    return out.GetNumberOfPoints(), faces


def geometric_normal(triangle):
    a, b, c = triangle
    x, y, z = (b[i] - a[i] for i in range(3))
    u, v, w = (c[i] - a[i] for i in range(3))
    cross = (y*w - z*v, z*u - x*w, x*v - y*u)
    length = math.hypot(*cross)
    return tuple(axis / length for axis in cross)


def cli(binary, cwd, *args):
    out = subprocess.run([binary, *args], cwd=cwd, capture_output=True)
    assert out.returncode == 0, out.stderr.decode(errors="replace")
    result = json.loads(out.stdout)
    assert result["ok"]
    return result


def verify(binary, baseline):
    expected = [tuple(POINTS[i] for i in f) for f in FACES]
    alternate = [tuple(tuple(x + y for x, y in zip(p, SHIFT)) for p in f) for f in expected]
    with tempfile.TemporaryDirectory(prefix="rozz-stl-vtk-") as d:
        tmp = Path(d)
        vtk_write_stl(tmp / "from-vtk.STL")
        num, cells = vtk_read_stl(tmp / "from-vtk.STL", merge=False)
        assert (num, cells) == (12, expected)
        result = cli(binary, tmp, "import", "--asset", "from-vtk.STL", "--out", "native.json")
        native = json.loads((tmp / "native.json").read_bytes())
        obj, = native["objects"]
        mesh = obj["geometry"]
        assert (result["import"]["vertices"], result["import"]["triangles"]) == (12, 4)
        assert result["import"]["warnings"] == []
        assert obj["position"] == [0, 0, 0]
        assert mesh["positions"] == [list(p) for f in expected for p in f]
        assert mesh["indices"] == list(range(12))
        for i, f in enumerate(expected):
            normal = geometric_normal(f)
            assert all(math.dist(actual, normal) < 1e-6 for actual in mesh["normals"][3*i:3*i+3])
        (tmp / "shift.json").write_text(json.dumps({"version": 1, "commands": [
            {"op": "modify_object", "id": obj["id"], "position": SHIFT}
        ]}))
        result = cli(binary, tmp, "export", "--scene", "native.json", "--commands",
                     "shift.json", "--out", "baked.stl")
        path = tmp / "baked.stl"
        record = path.read_bytes()
        count, = struct.unpack_from("<I", record, 80)
        assert (count, len(record), result["output_bytes"]) == (4, 284, 284)
        for i, f in enumerate(alternate):
            *values, attributes = struct.unpack_from("<12fH", record, 84 + i * 50)
            assert attributes == 0
            assert math.dist(values[:3], geometric_normal(f)) < 1e-6
            assert values[3:] == [value for p in f for value in p]
        assert vtk_read_stl(path, merge=False) == (12, alternate)
        assert vtk_read_stl(path, merge=True) == (4, alternate)
        cli(binary, tmp, "import", "--asset", "baked.stl", "--out", "round.json")
        cli(binary, tmp, "export", "--scene", "round.json", "--out", "round.stl")
        assert (tmp / "round.stl").read_bytes() == record
        cli(binary, tmp, "export", "--preset", "studio", "--out", "mesh")
        cli(binary, tmp, "export", "--preset", "studio", "--out", "mesh.GlB")
        glb = (tmp / "mesh.GlB").read_bytes()
        assert glb.startswith(b"glTF\x02\0\0\0") and (tmp / "mesh").read_bytes() == glb
        if baseline:
            cli(baseline, tmp, "export", "--preset", "studio", "--out", "baseline.glb")
            assert (tmp / "baseline.glb").read_bytes() == glb
        print(json.dumps(dict(vtk=vtkVersion.GetVTKVersion(), facets=count, file_bytes=len(record),
                              imported_corners=12, vtk_welded_points=4,
                              assumed_world_offset=SHIFT, exact_vertices=True,
                              binary_roundtrip_identical=True, stl_sha256=sha256(record).hexdigest(),
                              legacy_glb_identical=bool(baseline), legacy_glb_sha256=sha256(glb).hexdigest()),
                         indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O: this verifier uses assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda p: Path(p).resolve())
    parser.add_argument("--baseline", type=lambda p: Path(p).resolve(),
                        help="prior CLI to compare default GLB bytes")
    args = parser.parse_args()
    verify(args.binary, args.baseline)
