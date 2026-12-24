#!/usr/bin/env python3
"""Independent matrix/skin witness of the one supported R129 actor pose."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from verify_external_actor_pose import BASE_ELF, BO_GLB, HEIGHT, TIME, WIDTH, sha
from verify_external_rig_direct import Oracle, authored_scene, topology, write_native

KEY_WORD = 0x3E9A40ED
RIGHT, LEFT = "lowerarm01.R", "lowerarm01.L"
DIMENSIONS = (WIDTH, HEIGHT)


def slots_under(model, node):
    stack = [node]
    slots = set()
    while stack:
        x = stack.pop()
        assert x not in slots
        slots.add(x)
        stack.extend(model.nodes[x].get("children", ()))
    return {model.slots[i] for i in slots}


def pick_nodes(model, name):
    return [i for i, n in enumerate(model.nodes) if n.get("name") == name]


def authored_rotation_and_skin(model, angle, wrong_order=False):
    """Use column vectors and separate NumPy matrix composition, not the product."""
    times, tracks = model.clips["Walk"]
    assert struct.unpack("<I", struct.pack("<f", times[12]))[0] == KEY_WORD
    assert times[12] == TIME
    p = model.restp.copy()
    r = Rotation.from_quat(model.restq).as_matrix()
    [target] = pick_nodes(model, RIGHT)
    target_slot = model.slots[target]
    for slot, role, track in tracks:
        if role == "rotation":
            r[slot] = track([TIME]).as_matrix()[0]
        elif role == "translation":
            p[slot] = track[12]
        else:
            raise AssertionError(role)
    if angle != 0:
        radians = np.deg2rad(angle)
        c, s = np.cos(radians), np.sin(radians)
        delta = np.array([[c,-s,0],[s,c,0],[0,0,1.]], dtype=np.float64)
        r[target_slot] = delta @ r[target_slot] if wrong_order else r[target_slot] @ delta

    # Recursively expand the glTF parent tree (its order is not assumed).
    transformed = {}
    def global_at(node):
        if node not in transformed:
            slot = model.slots[node]
            local = np.eye(4, dtype=np.float64)
            local[:3, :3] = r[slot]
            local[:3, 3] = p[slot]
            ancestor = model.parents.get(node)
            transformed[node] = local if ancestor is None else global_at(ancestor) @ local
        return transformed[node]
    return np.stack([global_at(n) for n in model.joints]) @ model.inverse


def capture_geometry(dirname, model, skin):
    posed = list(model.pose(skin))
    pp = np.concatenate([p for _,p,_,_,_ in posed])
    nn = np.concatenate([n for _,_,n,_,_ in posed])
    ii = np.concatenate([f.reshape(-1) for _,_,_,f,_ in posed]).astype("<u4")
    for label, p, _, ix, _ in posed:
        tiny, _, min_sq, _ = topology(p, ix)
        assert not tiny.size and min_sq>1e-24, (label,min_sq)
    pp.tofile(dirname / 'positions.f32le')
    nn.tofile(dirname / 'normals.f32le')
    ii.tofile(dirname / 'indices.u32le')
    skin.astype("<f8").tofile(dirname / "palette.f64le")
    return pp, nn


def render_static(exe, room, model, palette, key_camera, key_light, translation):
    scene = authored_scene(model, palette, key_camera, key_light)
    for o in scene["objects"]:
        o["position"] = translation
    scene_path = room / "scene.json"
    write_native(scene, scene_path)
    png = room / "render.png"
    r = subprocess.run([exe, "render", "--scene", scene_path, "--backend", "cpu",
                        "--width", str(WIDTH), "--height", str(HEIGHT), "--out", png],
                       capture_output=True, timeout=40)
    assert r.returncode==0, r.stderr.decode()
    with Image.open(png) as picture:
        assert picture.size == DIMENSIONS
        rgb = np.asarray(picture.convert("RGB"))
    (room / "rgb8").write_bytes(rgb.tobytes())
    return rgb


def benchmark(exe, source, cli, room):
    assert sha(exe)==BASE_ELF and sha(source)==BO_GLB
    observed = json.loads(cli.read_text())
    assert observed["frozen_exe_sha256"]==BASE_ELF and observed["glb_sha256"]==BO_GLB
    control = observed["original_clip_controls"]["Walk"]
    model = Oracle(source)
    [right_node] = pick_nodes(model, RIGHT)
    [left_node] = pick_nodes(model, LEFT)
    assert (right_node,left_node)==(78,52)
    names = [model.nodes[i].get("name") for i in [model.parents[right_node],right_node,
              *model.nodes[right_node]["children"],*model.nodes[79]["children"]]]
    assert names == ["upperarm02.R", "lowerarm01.R", "lowerarm02.R", "wrist.R"]
    right_slots = slots_under(model,right_node)
    left_slots = slots_under(model,left_node)
    assert right_slots.isdisjoint(left_slots)
    mask = lambda slots: np.concatenate([
        np.any((w>0)&np.isin(j,tuple(slots)),axis=1) for _,_,_,j,w,_,_ in model.parts
    ])
    right, left = mask(right_slots), mask(left_slots)
    target = mask({model.slots[right_node]})
    assert np.count_nonzero(target)>0 and np.count_nonzero(left)>0 and not (right&left).any()
    assert len(model.parts)==40 and len(model.joints)==163
    assert len(model.clips["Walk"][0])==48 and len(model.clips["Run"][0])==33
    for name in ("Walk","Run"):
        _, tracks = model.clips[name]
        [travel] = [t for slot, role, t in tracks if model.joints[slot]==model.root and role=="translation"]
        assert np.array_equal(travel[0],travel[-1]), name
        assert np.max(np.ptp(travel[:,(0,2)],axis=0)) < 0.10
    room.mkdir()
    right.astype("u1").tofile(room / "affected-mask.u8")
    left.astype("u1").tofile(room / "opposite-mask.u8")
    target.astype("u1").tofile(room / "weighted-joint-mask.u8")
    report = {
        "source_sha256": BO_GLB, "renderer_sha256": BASE_ELF, "key": 12, "time_f32_bits": hex(KEY_WORD),
        "time": TIME, "resolution": list(DIMENSIONS), "camera": control["camera"], "light": control["light"],
        "right_ancestor_chain": names, "affected_palette_slots": sorted(right_slots),
        "opposite_palette_slots": sorted(left_slots), "vertices": sum(len(a[1]) for a in model.parts),
        "right_weighted_or_descendant_vertices": int(right.sum()), "opposite_vertices": int(left.sum()),
        "target_directly_weighted_vertices": int(target.sum()), "sweeps": {},
    }
    reference = authored_rotation_and_skin(model,0.)
    scipy_reference = model.matrices("Walk",[TIME])[0]
    assert np.max(np.abs(reference-scipy_reference))<5e-14
    ref_geometry = ref_rgb = None
    for angle in (0.,5.,-5.,10.,-10.):
        folder = room / f"angle_{angle:+.0f}"
        folder.mkdir()
        skin=authored_rotation_and_skin(model,angle)
        actual=capture_geometry(folder,model,skin)
        rgb=render_static(exe,folder,model,skin,control["camera"],control["light"],[0.,0.,0.])
        row = {"palette_unchanged_outside_descendants": True,
               "files": {p.name: sha(p) for p in sorted(folder.iterdir())}}
        if ref_geometry is None:
            ref_geometry,ref_rgb=actual,rgb
        else:
            others = [i for i in range(len(model.joints)) if i not in right_slots]
            assert np.array_equal(skin[others].view("<u8"),reference[others].view("<u8"))
            for k, arr, ref in zip(("positions","normals"),actual,ref_geometry):
                assert np.array_equal(arr[~right].view("<u4"),ref[~right].view("<u4"))
                assert np.array_equal(arr[left].view("<u4"),ref[left].view("<u4"))
                d=np.linalg.norm(arr.astype(np.float64)-ref,axis=1)
                row[f"{k}_moved_rows"]=int(np.count_nonzero(d>0))
                row[f"{k}_max_l2"]=float(d.max())
                assert row[f"{k}_moved_rows"]>int(right.sum()/2)
            row["changed_rgb_pixels"]=int(np.count_nonzero(np.any(rgb!=ref_rgb,axis=2)))
            assert row["changed_rgb_pixels"]>20, row
        report["sweeps"][f"{angle:+.0f}"]=row
    plus = np.fromfile(room / "angle_+5" / "positions.f32le",dtype="<f4").reshape(-1,3)
    wrong = np.concatenate([p for _,p,_,_,_ in model.pose(authored_rotation_and_skin(model,5.,wrong_order=True))])
    gap = float(np.max(np.linalg.norm(plus.astype(np.float64)-wrong,axis=1)))
    assert gap>0.001, "fixture must detect pre-multiplication vs local +Z"
    report["wrong_order_plus5_max_position_l2_m"]=gap
    report["mask_sha256"]={p.name:sha(p) for p in sorted(room.glob("*.u8"))}
    path=room / "oracle.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(f"{path}: {sha(path)}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("frozen",type=Path)
    p.add_argument("bo",type=Path)
    p.add_argument("red_cli",type=Path)
    p.add_argument("new_output_directory",type=Path)
    args=p.parse_args()
    benchmark(args.frozen.resolve(strict=True),args.bo.resolve(strict=True),args.red_cli.resolve(strict=True),
              args.new_output_directory.resolve())
