"""Independent actual Wave GLB/RZG oracle for the new CLI's native key-19 raw CPU test."""
import argparse
import hashlib
import math
from pathlib import Path
import struct

from verify_nose_patch import glb


def normal(v):
    return [x / math.hypot(*v) for x in v]


def rigid(q, t):
    x, y, z, w = normal(q)
    return (
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), t[0],
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), t[1],
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), t[2], 0., 0., 0., 1.,
    )


def multiply(a, b):
    return tuple(math.fsum(a[4*r+k]*b[4*k+c] for k in range(4)) for r in range(4) for c in range(4))


def apply(a, v, direction=False):
    h = (*v, float(not direction))
    return [math.fsum(a[r*4+k]*h[k] for k in range(4)) for r in range(3)]


def inverse(index, data):
    matrix = struct.unpack_from("<16f", data, index * 64)
    return tuple(matrix[4*c+r] for r in range(4) for c in range(4))


def decode_wave(wave_path, saved_leaf):
    pose, get = glb(wave_path)
    leaf, leaf_get = glb(saved_leaf)
    ws, ls = pose["skins"][0], leaf["skins"][0]
    assert len(ws["joints"]) == 163 and ls["joints"][:163] == ws["joints"] and len(ls["joints"]) == 164
    assert pose["nodes"][ws["skeleton"]]["translation"] == [1.25, 0.375, -0.625]
    parent, added = ls["joints"][79], ls["joints"][163]
    assert leaf["nodes"][parent]["name"] == "lowerarm02.R"
    assert leaf["nodes"][added]["name"] == "demo_forearm_leaf"
    clip = pose["animations"][0]
    assert clip["name"] == "Wave"
    key = 19
    samples = clip["samplers"][0]["input"]
    count = pose["accessors"][samples]["count"]
    time_s = struct.unpack_from("<f", get(samples), key*4)[0]
    assert count == 79 and time_s == 0.6333333253860474
    overrides = {}
    for channel in clip["channels"]:
        target = channel["target"]
        samp = clip["samplers"][channel["sampler"]]
        assert samp["input"] == samples and samp["interpolation"] == "LINEAR"
        length = {"rotation":4, "translation":3}[target["path"]]
        overrides[target["node"],target["path"]] = struct.unpack_from(
            "<" + "f"*length, get(samp["output"]), key*4*length
        )
    world = {}
    pending = [(ws["skeleton"], rigid((0,0,0,1), (0,0,0)))]
    while pending:
        node, upstream = pending.pop()
        item = pose["nodes"][node]
        assert node not in world
        m = rigid(overrides.get((node,"rotation"),item["rotation"]),
                  overrides.get((node,"translation"),item["translation"]))
        world[node] = multiply(upstream,m)
        pending.extend((child,world[node]) for child in item.get("children", ()))
    old_ib = get(ws["inverseBindMatrices"])
    posed = [multiply(world[j], inverse(i, old_ib)) for i,j in enumerate(ws["joints"])]
    leaf_ib = inverse(163, leaf_get(ls["inverseBindMatrices"]))
    attachment = leaf["nodes"][added]
    root = world[parent]
    neutral = multiply(multiply(root,rigid(attachment["rotation"],attachment["translation"])),leaf_ib)
    assert max(abs(a-b) for a,b in zip(neutral,posed[79])) < 3e-7

    base = pose["meshes"][0]["primitives"][0]["attributes"]
    own = leaf["meshes"][0]["primitives"][0]["attributes"]
    coords = [list(struct.iter_unpack("<3f",get(base[semantic]))) for semantic in ("POSITION","NORMAL")]
    old_j, old_w = [list(struct.iter_unpack(fmt,get(base[tag]))) for fmt,tag in
                    (("<4H","JOINTS_0"),("<4f","WEIGHTS_0"))]
    new_j, new_w = [list(struct.iter_unpack(fmt,leaf_get(own[tag]))) for fmt,tag in
                    (("<4H","JOINTS_0"),("<4f","WEIGHTS_0"))]
    assert len(old_j) == 13380
    offsets = {}
    for i,(orig_ids, orig_w, next_ids, next_w) in enumerate(zip(old_j,old_w,new_j,new_w,strict=True)):
        if 163 in next_ids:
            # Reconstruct authored u16 splits independently of normalized GLB floats.
            old = {j:round(w*65535) for j,w in zip(orig_ids,orig_w) if w>0}
            remain = {j:round(w*65535) for j,w in zip(next_ids,next_w) if w>0}
            take = remain.pop(163)
            remain[79] = remain.get(79,0) + take
            assert remain == old and take > 0
            offsets[i] = take/65535
        else:
            assert orig_ids == next_ids and orig_w == next_w
    assert len(offsets) == 24
    return posed, root, leaf_ib, attachment, coords, offsets


def check(wave, leaf, raw):
    posed, parent, leaf_ib, node, (positions,normals), take = decode_wave(wave,leaf)
    asset = Path(__file__).resolve().parents[1]/"assets/human-rig.rzg"
    rig = asset.read_bytes()
    assert hashlib.sha256(rig).hexdigest() == "68a5f31438458d702104fa91e6937150547d3050bdafd7c3afdffc108ab21acc"
    rows = list(struct.iter_unpack("<4B4H", rig[-13380*12:]))
    assert len(rows) == len(positions) == 13380
    data = raw.read_bytes()
    frame_size = 13380*24
    assert len(data) == 4*frame_size
    # All actual world P/N, not just a sampled or projected neutral avatar.
    assert data[:frame_size] == data[frame_size:2*frame_size]
    metrics = {}

    def blend(mats, weights, vector, direction=False):
        terms = [apply(m,vector,direction) for m in mats]
        return [math.fsum(w*v[k] for w,v in zip(weights,terms)) for k in range(3)]

    for frame,angle in ((0,0),(2,10),(3,-10)):
        h = math.radians(angle/2)
        child = multiply(multiply(parent,rigid((math.sin(h),0,0,math.cos(h)),node["translation"])),leaf_ib)
        max_p = max_n = max_move = 0.
        exact_outside = 0
        for i,(p,n,row) in enumerate(zip(positions,normals,rows,strict=True)):
            ids, units = row[:4], row[4:]
            assert sum(units) == 65535
            mats, weight = [], []
            for j, u in zip(ids,units):
                if u == 0:
                    continue
                mats.append(posed[j])
                keep = u/65535 - (take.get(i,0) if angle and j==79 else 0)
                assert keep >= 0
                weight.append(keep)
            if angle and i in take:
                mats.append(child)
                weight.append(take[i])
            elif angle:
                before = data[24*i:24*i+24]
                now = data[frame_size*frame+24*i:frame_size*frame+24*i+24]
                assert now == before, i
                exact_outside += 1
            got = struct.unpack_from("<6f",data,frame_size*frame+24*i)
            max_p = max(max_p,math.dist(got[:3],blend(mats,weight,p)))
            max_n = max(max_n,math.dist(got[3:],normal(blend(mats,weight,n,True))))
            oldp = struct.unpack_from("<3f",data,24*i)
            max_move = max(max_move,math.dist(got[:3],oldp))
        assert max_p < 1e-6 and max_n < 1e-6, (angle,max_p,max_n)
        if angle:
            assert exact_outside == 13356 and 0.0006 < max_move < 0.0007
        metrics[angle] = max_p,max_n,max_move
        print(f"key19 {angle:+}°: all 13380 world P/N errors {max_p:.3g}m / {max_n:.3g}; "
              f"max movement {max_move*1e3:.5g} mm; {exact_outside} signed outside rows exact")
    assert metrics[0][2] == 0
    print("Actual CPU neutral equals ordinary Wave raw P/N byte-for-byte. No mixed clip or off-key product claim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock_wave",type=Path)
    parser.add_argument("saved_neutral_leaf",type=Path)
    parser.add_argument("cpu_dump",type=Path)
    args = parser.parse_args()
    check(args.stock_wave,args.saved_neutral_leaf,args.cpu_dump)
