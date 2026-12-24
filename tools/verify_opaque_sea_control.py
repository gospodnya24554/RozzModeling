#!/usr/bin/env python3
"""Separate opaque specular control, never a water transport comparison."""
import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import struct

if not __debug__:
    raise RuntimeError("fixture verification requires Python assertions; omit -O")

from opaque_sea_fixture_math import CAMERA, H, RAD, ST, SUN, W, Shade, accepted, rgb_normals

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL=ROOT/"examples/open-sea-dawn.scene.json"
ORIGINAL_CHECK=ROOT/"tools/verify_open_sea_dawn.py"
BLENDER_PROBE=ROOT/"tools/opaque_sea_cycles_probe.py"
BASE_SHA="6ed15b2ae839b5801ca16238709553cd1a58381eff5f75438908b27db356828e"
ORAC_SHA="7f4e872f9796246d7caf5f64865cb5b2b7365dabe979a7fb9e299f41910e2482"
BASIS=[[1,0,0],[0,0,-1],[0,1,0]]
SAMPLES,SEED=32,641
MATERIAL={"base_color":[.85,.85,.85],"roughness":.09,"metallic":1.}
ENVS={**os.environ,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as fd:
        for block in iter(lambda:fd.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def emit(p,value):
    p.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n")


def command(args,sec):
    proc=subprocess.run([str(x) for x in args],env=ENVS,capture_output=True,timeout=sec)
    if proc.returncode:
        raise RuntimeError((proc.returncode,proc.stdout[-2400:].decode(errors="replace"),
                            proc.stderr[-2000:].decode(errors="replace")))
    return proc


def checked_glb(raw):
    jn=struct.unpack_from("<I",raw,12)[0]
    doc=json.loads(raw[20:20+jn])
    assert doc["nodes"]==[{"mesh":0}] and len(doc["meshes"])==1
    assert not {"cameras","images","textures","extensions","extensionsUsed","extensionsRequired"} & doc.keys()
    material,=doc["materials"]
    assert material.get("alphaMode","OPAQUE")=="OPAQUE"
    p=material["pbrMetallicRoughness"]
    assert set(p)=={"baseColorFactor","metallicFactor","roughnessFactor"}
    assert all(abs(a-b)<1e-6 for a,b in zip(p["baseColorFactor"],[.85,.85,.85,1.],strict=True))
    assert p["metallicFactor"]==1. and abs(p["roughnessFactor"]-.09)<1e-6
    return doc


def package(engine,work,reject=None):
    assert sha(ORIGINAL)==BASE_SHA and sha(ORIGINAL_CHECK)==ORAC_SHA
    if reject is not None:
        try:
            checked_glb(reject.read_bytes())
        except AssertionError:
            pass
        else:
            raise AssertionError("stock water GLB was accepted as the opaque control")
    cases={}
    raw=[]
    for n,amplitude in (("wave",.72),("flat",0.)):
        orig,=ST["objects"]
        o={**orig,"material":MATERIAL,"geometry":{**orig["geometry"],"amplitude":amplitude}}
        s={**ST,"camera":CAMERA,"objects":[o],"light":{
            "direction":ST["light"]["direction"],"color":[1.,1.,1.],"intensity":.18}}
        case=work/(n+".scene.json")
        export=work/(n+".glb")
        emit(case,s)
        command([engine,"export","--scene",case,"--out",export],5)
        assert 0<export.stat().st_size<350_000
        raw.append(export.read_bytes())
        checked_glb(raw[-1])
        cases[n]={"binary":export.name,"binary_sha256":sha(export),
                  "native":case.name,"native_sha256":sha(case)}
    wave,flat=(Shade(b,i==1) for i,b in enumerate(raw))
    assert wave.geometry[1]==flat.geometry[1]
    assert [p[::2] for p in wave.geometry[0]]==[p[::2] for p in flat.geometry[0]]
    assert all(x==z==0. and abs(y-1.)<1e-7 for x,y,z in rgb_normals(raw[1]))
    bounds,controls=accepted((wave,flat))
    m={
        "schema":"rozz-open-sea-opaque-specular-v1","source_sha256":BASE_SHA,
        "native_to_blender_rows":BASIS,"unit":"metre","native_up":"+Y",
        "profile":"opaque_core_metallic_roughness_not_water",
        "camera":CAMERA,"film":{"pixels":[W,H],"pixel_aspect":1,"first_pixel":"top-left","linear_rgb_exr":True},
        "light":{"toward_sun_native_unit":SUN,"angular_radius_deg":RAD,
                 "linear_color":[1.,1.,1.],"world_is_black":True,
                 "native_intensity":.18,"cycles_energy":2.,"absolute_units_not_equated":True},
        "material":MATERIAL,"normal_policy":"interpolated_exported_normals_no_fallback_in_probes",
        "samples":SAMPLES,"seed":SEED,"bounds":bounds,"controls":controls,"cases":cases,
        "scope":"relative_specular_separation_and_geometry_only",
    }
    path=work/"opaque-sea.render-inputs.v1.json"
    emit(path,m)
    return path,m


def decode(ffmpeg,path):
    data=command([ffmpeg,"-v","error","-threads","1","-i",path,"-pix_fmt","gbrpf32le",
                  "-f","rawvideo","-threads:v","1","pipe:1"],5).stdout
    assert len(data)==12*W*H
    rgb=array("f")
    rgb.frombytes(data)
    if sys.byteorder!="little":rgb.byteswap()
    assert all(math.isfinite(q) and q>=-1e-7 for q in rgb)
    return rgb


def assess(ffmpeg,m,work,label):
    observed={}
    for n in ("wave","flat"):
        p=work/f"{label}-{n}.exr"
        planes=decode(ffmpeg,p)
        size=W*H
        def luma(x,y):
            i=y*W+x
            return .2126*planes[2*size+i]+.7152*planes[i]+.0722*planes[size+i]
        values={c:[luma(*v["xy"]) for v in es] for c,es in m["controls"].items()}
        groups={c:statistics.median(v) for c,v in values.items()}
        spans={c:[min(v),max(v)] for c,v in values.items()}
        lit=spans[n+"_only"][0]
        off=max(spans[c][1] for c in spans if c!=n+"_only")
        # Every fixed lit probe must separate, not just a group median.
        assert lit>1e-6 and off/lit<.50,(label,n,spans)
        observed[n]={"median_linear_Y":groups,"linear_Y_spans":spans,
                     "max_off_to_min_lit_ratio":off/lit,"exr_sha256":sha(p)}
    return observed


def full(engine,blender,ffmpeg,work,reject):
    if not hasattr(os,"sched_getaffinity") or len(os.sched_getaffinity(0))!=1:
        raise RuntimeError("use single-CPU Linux affinity, e.g. taskset -c CPU")
    packet,m=package(engine,work,reject)
    native={}
    for n,c in m["cases"].items():
        proc=command([engine,"trace","--scene",work/c["native"],"--width",W,"--height",H,
                      "--samples",SAMPLES,"--seed",SEED,"--sun-angle",RAD,"--sky-strength","0",
                      "--exr","--out",work/f"native-{n}.exr"],12)
        report=json.loads(proc.stdout)
        assert "water_optics" not in report and report["backend"]=="path_trace_cpu"
        q={k:report[k] for k in ("width","height","denoise","samples","seed","format","traced_samples")}
        assert q==dict(width=W,height=H,denoise=False,samples=SAMPLES,seed=SEED,format="exr",traced_samples=W*H*SAMPLES)
        native[n]=q
    p=command([blender,"-b","--factory-startup","--disable-autoexec","-t","1",
               "--python-exit-code","2","--python",BLENDER_PROBE,"--",packet],21)
    (work/"blender.log").write_bytes(p.stdout+p.stderr)
    receipt={"fixture_sha256":sha(packet),"blender":json.loads((work/"blender-geometry.json").read_text()),
             "native_trace":native,"relative":{name:assess(ffmpeg,m,work,name) for name in ("native","cycles")},
             "no_timing_no_ue_equivalence_no_water_transport":True}
    emit(work/"verification.json",receipt)
    print(json.dumps(receipt["relative"],indent=2,sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine",type=lambda p:Path(p).resolve())
    parser.add_argument("--out",type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument("--package-only",action="store_true")
    parser.add_argument("--stock-negative",type=lambda p:Path(p).resolve())
    parser.add_argument("--blender",default="blender")
    parser.add_argument("--ffmpeg",default="ffmpeg")
    args=parser.parse_args()
    args.out.mkdir()
    ENVS["TMPDIR"]=str(args.out)
    if args.package_only:
        f,m=package(args.engine,args.out,args.stock_negative)
        print(sha(f),f,m["bounds"])
    else:
        full(args.engine,args.blender,args.ffmpeg,args.out,args.stock_negative)
