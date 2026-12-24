#!/usr/bin/env python3
"""Independent raw fixture, persisted external-rig CLI and continuous pose oracle."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

from verify_external_skin_pose import (Glb, add, bits, good, native_indices, native_rows, replace_lane,
                                       negate, render, run, times, world_words)
from verify_weighted_skin_pose import (AUTHORED_NORMAL, CHILD_T, INDICES, MATERIAL,
                                       POSITIONS, ROOT_T, TIMES, WEIGHT_ROOT,
                                       f32, fixture, pose_at, unit)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def pose(start_fraction):
    # First interval changes spare child-relative rotation through 120 degrees
    # about (1,1,1), independently derived from its quaternion endpoints.
    # This computes axis-angle, intentionally not quaternion interpolation.
    u = start_fraction
    angle = 2 * math.pi * u / 3
    c, s = math.cos(angle), math.sin(angle)
    axis_scale = 1 / math.sqrt(3)
    def spin(v):
        x, y, z = v
        common = (x+y+z) * (1-c) / 3
        return (c*x + s*axis_scale*(z-y) + common,
                c*y + s*axis_scale*(x-z) + common,
                c*z + s*axis_scale*(y-x) + common)
    blend = lambda table: add(times(table[0],1-u),times(table[1],u))
    root_delta = add(blend(ROOT_T),negate(ROOT_T[0]))
    child_bind = add(ROOT_T[0],CHILD_T[0])
    child_world = add(blend(ROOT_T),blend(CHILD_T))
    p, n = [], []
    for row,w in zip(POSITIONS,WEIGHT_ROOT,strict=True):
        root_p = add(row,root_delta)
        child_p = add(spin(add(row,negate(child_bind))),child_world)
        p.append(tuple(map(f32,add(times(root_p,w),times(child_p,1-w)))))
        n.append(tuple(map(f32,unit(add(times(AUTHORED_NORMAL,w),times(spin(AUTHORED_NORMAL),1-w))))))
    return p,n

def sample_fields(p):
    scene=json.loads(p.read_bytes())
    o, = scene["objects"]
    geo=o["geometry"]
    coords=[add(row,o["position"]) for row in native_rows(geo["positions"],3)]
    vectors=native_rows(geo["normals"],3)
    assert native_indices(geo["indices"])==list(INDICES) and not geo.get("uv")
    assert not scene.get("images") and not scene.get("skins") and not scene.get("animations")
    m=o["material"]
    assert bits(m["base_color"]) == bits(MATERIAL["baseColorFactor"][:3])
    assert bits([m["roughness"],m["metallic"]]) == bits([MATERIAL["roughnessFactor"],MATERIAL["metallicFactor"]])
    return scene,coords,vectors

def close_rows(a,b):
    assert len(a)==len(b)
    return max(abs(v-w) for a,b in zip(a,b,strict=True) for v,w in zip(a,b,strict=True))

def main():
    if not __debug__:
        raise RuntimeError("run without optimized Python assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine",type=Path,required=True)
    cli.add_argument("--issued",type=Path,required=True)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--frozen-red",action="store_true")
    args=cli.parse_args()
    exe=args.engine.resolve(strict=True)
    old=args.issued.resolve(strict=True)
    root=args.work.resolve()
    root.mkdir()
    source=root/"original ribbon.glb"
    fixture(source)
    raw=source.read_bytes()
    assert sha(raw)=="5efc1bdfe8f472264f2ac9103b8e199e8de8a7e3c97e23656fa7abe8e3495683"
    pack=root/"transferred rig.rig.scene.json"
    assert not pack.exists()
    cmd=("import-external-rig","--asset",source,"--out",pack)
    if args.frozen_red:
        p=run(old,*cmd)
        assert p.returncode!=0 and b"unknown command" in p.stderr and not pack.exists()
        assert source.read_bytes()==raw
        print(json.dumps({"frozen_red":True,"asset_sha256":sha(raw)}))
        return
    imported=good(run(exe,*cmd))
    assert imported["scope"]=="portable_external_rig"
    assert imported["rig_saved"] and imported["animation_saved"]
    assert (imported["keys"],imported["joints"],imported["vertices"],imported["triangles"])==(3,2,10,8)
    env=json.loads(pack.read_bytes())
    assert set(env)=={"version","kind","glb_base64"} and env["version"]==1 and env["kind"]=="external_rig"
    assert env["glb_base64"]==base64.b64encode(raw).decode("ascii")
    assert source.read_bytes()==raw

    # Legacy key controls originate in issued R114, not in whichever stage is
    # under test. Compare entire persisted native file and independent rows.
    controls=[]
    for k in range(3):
        old_native=root/f"R114 original key {k}.scene.json"
        good(run(old,"import-skeletal-snapshot","--blend-two-weights","--asset",source,
                 "--key",k,"--out",old_native))
        controls.append(old_native)
    gone=root/"original off drive"
    gone.mkdir()
    source.rename(gone/source.name)
    isolated=root/"fresh home with spaces"
    isolated.mkdir()
    portable=isolated/pack.name
    pack.rename(portable)
    assert set(isolated.iterdir())=={portable} and not source.exists()
    original_project=portable.read_bytes()

    def sample(flags, out):
        return run(exe,"sample-external-rig","--scene",portable,*flags,"--out",out)

    rendered=[]
    for k in range(3):
        dest=isolated/f"key {k}.scene.json"
        rep=good(sample(("--key",k),dest))
        assert rep["scope"]=="external_rig_static_sample" and rep["key"]==k
        assert bits([rep["time_seconds"]])==bits([TIMES[k]])
        assert not rep["rig_saved"] and not rep["animation_saved"]
        assert dest.read_bytes()==controls[k].read_bytes()
        desc,p,n=sample_fields(dest)
        expected=pose_at(k)
        assert world_words(p)==world_words(expected[0]) and world_words(n)==world_words(expected[1])
    exact_by_time=isolated/"original by time.scene.json"
    good(sample(("--time",".375"),exact_by_time))
    assert exact_by_time.read_bytes()==controls[1].read_bytes()

    for fraction in (.25,.5,.75):
        value=fraction*TIMES[1]
        out=isolated/f"interior {fraction}.scene.json"
        receipt=good(sample(("--time",repr(value)),out))
        assert receipt["scope"]=="external_rig_static_sample" and receipt["key"] is None
        assert bits([receipt["time_seconds"]])==bits([value])
        got,p,n=sample_fields(out)
        ep,en=pose(fraction)
        poserr,nerr=close_rows(p,ep),close_rows(n,en)
        assert poserr <= 2e-6 and nerr <= 2e-6
        assert all(close_rows(p,pose_at(key)[0]) > .05 for key in (0,1))
        obj=got["objects"][0]
        obj["position"]=[0.,0.,0.]
        obj["geometry"]={"kind":"mesh","positions":ep,"normals":en,"indices":INDICES}
        control=isolated/f"math control {fraction}.scene.json"
        control.write_text(json.dumps(got))
        native_png=isolated/f"native {fraction}.png"
        control_png=isolated/f"control {fraction}.png"
        render(exe,out,native_png)
        render(exe,control,control_png)
        rendered.append(dict(time=value,max_position_abs=poserr,max_normal_abs=nerr,
                             native_png_sha256=sha(native_png.read_bytes()),
                             cpu_png_exact=native_png.read_bytes()==control_png.read_bytes()))
    assert len({x["native_png_sha256"] for x in rendered})==3
    assert any(q["cpu_png_exact"] for q in rendered), rendered

    # q and -q describe the same rotation, but fail a naïve very-long-path
    # interpolation. Change actual authored binary lanes and compare a real
    # interior output, not merely the selected key.
    flipped_input = isolated / "equivalent antipodal rotation.glb"
    original_glb = Glb(gone/source.name)
    doc = original_glb.doc
    clip = doc["animations"][0]
    rotation, = [clip["samplers"][channel["sampler"]]["output"] for channel in clip["channels"]
                 if channel["target"]["path"]=="rotation"]
    _, fmt, rawrows = original_glb.accessor(rotation,"VEC4",(5126,),3,None)
    flipped = raw
    for lane, value in enumerate(list(fmt.iter_unpack(rawrows))[1]):
        flipped = replace_lane(flipped,doc,rotation,1,lane,-value)
    assert flipped!=raw
    flipped_input.write_bytes(flipped)
    alternate=isolated/"same rotation, opposite sign.rig.scene.json"
    good(run(exe,"import-external-rig","--asset",flipped_input,"--out",alternate))
    flipped_input.unlink()
    flipped_pose=isolated/"antipodal interior.scene.json"
    good(run(exe,"sample-external-rig","--scene",alternate,"--time",repr(.25*TIMES[1]),"--out",flipped_pose))
    assert flipped_pose.read_bytes()==(isolated/"interior 0.25.scene.json").read_bytes()

    roundtrip=isolated/"re-export from project.glb"
    exported=good(run(exe,"export-external-rig","--scene",portable,"--out",roundtrip))
    assert exported["scope"]=="portable_external_rig" and exported["rig_saved"] and exported["animation_saved"]
    assert roundtrip.read_bytes()==raw and portable.read_bytes()==original_project
    never=isolated/"never.scene.json"
    prior=isolated/"prior.scene.json"
    prior.write_bytes(b"untouched")
    tests=[]
    for flags,code in [(("--time","-0.01"),"skeletal_snapshot_time"),
                       (("--time",".8751"),"skeletal_snapshot_time"),
                       (("--key",3),"skeletal_snapshot_key"),
                       (("--time",".125","--key",0),"usage")]:
        result=sample(flags,never)
        assert result.returncode!=0 and json.loads(result.stderr)["error"]["code"]==code,(flags,result)
        assert not never.exists()
        tests.append(code)
    refusal=sample(("--key",0),prior)
    assert refusal.returncode!=0 and json.loads(refusal.stderr)["error"]["code"]=="output_conflict"
    assert prior.read_bytes()==b"untouched" and portable.read_bytes()==original_project
    print(json.dumps(dict(package_sha256=sha(original_project),glb_exact_bytes=len(raw),
                         exact_R114_keys=3,antipodal_interpolation_native_exact=True,typed_refusals=tests+["output_conflict"],within_interval_poses=rendered),
                     sort_keys=True))

if __name__=="__main__":
    main()
