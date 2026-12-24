#!/usr/bin/env python3
"""Check an actual static OBJ with a separate tokenizer and Blender."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture():
    pos = [[0.0, 0.0, 0.0], [2.125, 0.25, 0.0], [0.125, 1.25, 0.0]]
    authored = [[0.6, 0.0, 0.8], [0.0, 0.6, 0.8], [-0.6, 0.0, 0.8]]
    uv_a = [[0.125, 0.0625], [-0.25, 1.5], [1.125, -0.25]]
    uv_b = [[0.75, 0.375], [0.1875, 0.875], [1.25, 0.6875]]
    objects = [
        dict(id=name, position=at, material=dict(base_color=[0.75, 0.5, 0.25],
                                                 roughness=0.6, metallic=0.0),
             geometry=dict(kind="mesh", positions=pos, normals=list(authored), uv=uv, indices=[0, 1, 2]))
        for name, at, uv in (("side_a", [2.25, -1.0, 0.125], uv_a),
                             ("side_b", [-4.0, 1.5, 1.25], []),
                             ("side_c", [1.0, 3.125, -3.5], uv_b))
    ]
    return dict(version=1, camera=dict(eye=[3, 4, 8], target=[0, 0, 0], fov_y_deg=55),
                light=dict(direction=[1, 1, 1], color=[1, 1, 1], intensity=2), objects=objects)


def cli(exe, cwd, *args):
    p = subprocess.run([exe, *args], cwd=cwd, capture_output=True)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    out = json.loads(p.stdout)
    assert out["ok"]
    return out


def read_obj(path):
    attrs = {"v": [], "vn": [], "vt": []}
    faces, objects = [], []
    for line in path.read_text(encoding="ascii").splitlines():
        op, *args = line.split()
        if op == "#":
            continue
        if op == "o":
            assert len(args) == 1
            objects.append(args[0])
        elif op == "s":
            assert args == ["1"]
        elif op in attrs:
            assert len(args) == (2 if op == "vt" else 3)
            a = tuple(map(float, args))
            assert all(math.isfinite(v) for v in a)
            attrs[op].append(a)
        else:
            assert op == "f" and len(args) == 3, (op, args)
            per_corner = []
            for arg in args:
                i, j, k = arg.split("/")
                v, t, n = int(i), int(j) if j else None, int(k)
                assert 1 <= v <= len(attrs["v"]) and 1 <= n <= len(attrs["vn"])
                assert t is None or 1 <= t <= len(attrs["vt"])
                per_corner.append((v, t, n))
            faces.append(per_corner)
    assert len(objects) == 3 and len(faces) == 3
    return attrs, faces


def glb_meshes(path):
    raw = path.read_bytes()
    assert raw.startswith(b"glTF\x02\0\0\0")
    n, = struct.unpack_from("<I", raw, 12)
    doc = json.loads(raw[20:20+n])
    bin_ = raw[28+n:]
    def read_accessor(i, arity):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        c = {5126:"f", 5123:"H", 5125:"I"}[a["componentType"]]
        row = struct.Struct("<"+c*arity)
        off = a.get("byteOffset", 0) + v.get("byteOffset", 0)
        step = v.get("byteStride", row.size)
        return [row.unpack_from(bin_, off+i*step) for i in range(a["count"])]
    for mesh in doc["meshes"]:
        prim, = mesh["primitives"]
        attrs = prim["attributes"]
        p, n = (read_accessor(attrs[key], 3) for key in ("POSITION", "NORMAL"))
        uv = read_accessor(attrs["TEXCOORD_0"], 2) if "TEXCOORD_0" in attrs else []
        indices = [i for i, in read_accessor(prim["indices"], 1)]
        yield p, n, uv, indices


def blender_check(obj, glb, face_count=3, uv_corner_count=6):
    import bpy
    def inspect(path, text_obj):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if text_obj:
            status = bpy.ops.wm.obj_import(filepath=path, forward_axis="NEGATIVE_Z", up_axis="Y")
        else:
            status = bpy.ops.import_scene.gltf(filepath=path)
        assert status == {"FINISHED"}, status
        faces = {}
        for ob in bpy.context.scene.objects:
            if ob.type != "MESH":
                continue
            mesh = ob.data
            if text_obj:
                assert not mesh.materials, list(mesh.materials)
                assert mesh.has_custom_normals, ob.name
            normal_transform = ob.matrix_world.to_3x3().inverted().transposed()
            for face in mesh.polygons:
                data = []
                for i in face.loop_indices:
                    vertex = mesh.vertices[mesh.loops[i].vertex_index]
                    pos = tuple(ob.matrix_world @ vertex.co)
                    n = tuple((normal_transform @ mesh.corner_normals[i].vector).normalized())
                    uv = tuple(mesh.uv_layers.active.data[i].uv) if mesh.uv_layers.active else None
                    data.append((pos,n,uv))
                assert len(data) == 3
                # Allow the reader to cycle triangle corners but not reverse their order.
                j = min(range(3), key=lambda k: data[k][0])
                data = data[j:] + data[:j]
                key = tuple(tuple(round(c,5) for c in item[0]) for item in data)
                assert key not in faces
                faces[key] = data
        return faces

    want = inspect(glb, False)
    got = inspect(obj, True)
    assert got.keys() == want.keys() and len(got) == face_count, (got,want)
    pmax = nmax = uvmax = 0.0
    uv_count = 0
    for key, corners in want.items():
        for (p,n,uv), (p_obj,n_obj,uv_obj) in zip(corners, got[key]):
            assert (uv is None) == (uv_obj is None)
            pmax = max(pmax, math.dist(p,p_obj))
            nmax = max(nmax, math.dist(n,n_obj))
            if uv is not None:
                uv_count += 1
                uvmax = max(uvmax, math.dist(uv,uv_obj))
    assert uv_count == uv_corner_count and pmax < 2e-6 and nmax < 2e-4 and uvmax < 2e-6, (pmax,nmax,uvmax)
    print("OBJ-BLENDER", json.dumps(dict(version=bpy.app.version_string, triangles=len(got),
                                        uv_corners=uv_count, position_error=pmax,
                                        normal_error=nmax, uv_error=uvmax)))


def verify(binary, baseline, blender, artifact_dir):
    with tempfile.TemporaryDirectory(prefix="rozz-obj-witness-") as where:
        work = Path(where)
        standalone = work/"portable"
        standalone.mkdir()
        obj = standalone/"only.obj"
        (work/"scene.json").write_text(json.dumps(fixture()), encoding="utf-8")
        for name in (obj, "reference.glb", "reference.gltf"):
            result = cli(binary, work, "export", "--scene", "scene.json", "--out", name)
        assert list(standalone.iterdir()) == [obj]
        a, f = read_obj(obj)
        assert f == [[(1,1,1),(2,2,2),(3,3,3)],[(4,None,4),(5,None,5),(6,None,6)],
                     [(7,4,7),(8,5,8),(9,6,9)]]
        assert (len(a["v"]),len(a["vn"]),len(a["vt"])) == (9,9,6)
        reference = list(glb_meshes(work/"reference.glb"))
        def f32bits(values):
            return [struct.pack("<f", v) for v in values]
        for (p,n,uv,indices), face in zip(reference,f,strict=True):
            assert len(indices) == 3
            for i, (v,t,vn) in zip(indices,face):
                assert f32bits(p[i]) == f32bits(a["v"][v-1])
                assert f32bits(n[i]) == f32bits(a["vn"][vn-1])
                if uv:
                    assert t is not None
                    u,v_ = uv[i]
                    assert f32bits((u,)) == f32bits((a["vt"][t-1][0],))
                    assert abs(1.0-v_-a["vt"][t-1][1]) < 1e-13
                else:
                    assert t is None
        if baseline:
            for ext in ("glb","gltf"):
                cli(baseline, work, "export", "--scene", "scene.json", "--out", f"prior.{ext}")
                assert (work/f"prior.{ext}").read_bytes() == (work/f"reference.{ext}").read_bytes()
        blender_proof = None
        if blender:
            p = subprocess.run([blender, "--background","--factory-startup","--threads","1",
                                "--python-exit-code","2","--python",Path(__file__).resolve(),"--",
                                "--blender-inner",obj,work/"reference.glb"], cwd=work,
                               capture_output=True, text=True)
            assert p.returncode == 0, p.stdout+p.stderr
            line, =(s for s in p.stdout.splitlines() if s.startswith("OBJ-BLENDER "))
            blender_proof = json.loads(line.removeprefix("OBJ-BLENDER "))
        assert list(standalone.iterdir()) == [obj]
        if artifact_dir:
            artifact_dir.mkdir(parents=True,exist_ok=True)
            for p in [obj,work/"scene.json",work/"reference.glb",work/"reference.gltf"]:
                shutil.copyfile(p,artifact_dir/p.name)
        print(json.dumps(dict(obj_sha256=digest(obj.read_bytes()), triangles=len(f),
                              v_vn_vt=[9,9,6], obj_bytes=obj.stat().st_size,
                              obj_geometry_f32_equal_glb=True, obj_uv_expected_reflection=True,
                              prior_glb_gltf_identical=bool(baseline), blender=blender_proof),indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O: this verifier uses assertions")
    if "--blender-inner" in sys.argv:
        index = sys.argv.index("--blender-inner")
        blender_check(*sys.argv[index+1:index+3], *map(int, sys.argv[index+3:]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("binary",type=lambda p:Path(p).resolve())
        parser.add_argument("--baseline",type=lambda p:Path(p).resolve())
        parser.add_argument("--blender",help="For independent parsing, e.g. blender")
        parser.add_argument("--proof-dir",type=lambda p:Path(p).resolve())
        args = parser.parse_args()
        verify(args.binary,args.baseline,args.blender,args.proof_dir)
