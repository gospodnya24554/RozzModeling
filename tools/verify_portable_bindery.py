#!/usr/bin/env python3
"""Build and prove the fixed Daylight Bindery open/shutter interchange case."""
import argparse
from array import array
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

if not __debug__:
    raise RuntimeError("fixture verification requires Python assertions; omit -O")

ROOT = Path(__file__).resolve().parents[1]
STOCK = ROOT / "examples/daylight-bindery.scene.json"
ORIGINAL = ROOT / "tools/verify_daylight_bindery.py"
BLENDER_PROBE = ROOT / "tools/bindery_cycles_probe.py"
WIDTH, HEIGHT, SAMPLES = 320, 200, 16
STOCK_SHA = "6f421cd5e09cf17fe7ccf2cb27466c66ef70181ecd8e7168318e7f41bdcb89c6"
ORIGINAL_SHA = "efdb1961b4b5e1faef0551858b348a7226f5ea039894e8d7a18eac616655cf58"
LUMA = (0.2126, 0.7152, 0.0722)
ENVS = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
LANDMARKS = [
    ("open-window-wall", [-3.0, 2.45, .45], [83.2000, 42.0419]),
    ("stool-seat", [.955, .555, -2.135], [257.9886, 115.3825]),
]
BASIS = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def emit(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def command(args, timeout):
    p = subprocess.run([str(x) for x in args], env=ENVS, capture_output=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError((p.returncode, p.stdout[-2800:].decode(errors="replace"),
                            p.stderr[-2800:].decode(errors="replace")))
    return p


def unit(a):
    l = math.hypot(*a)
    assert math.isfinite(l) and l > 0
    return tuple(x/l for x in a)


def sub(a, b):
    return tuple(x-y for x,y in zip(a,b,strict=True))


def dot(a, b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def project(camera, point):
    f = unit(sub(camera["target"], camera["eye"]))
    r = unit(cross(f, (0,1,0)))
    d = cross(f, r)
    v = sub(point,camera["eye"])
    z = dot(v,f)
    assert z > 0
    k = HEIGHT / (2*math.tan(math.radians(camera["fov_y_deg"])*.5)*z)
    return [WIDTH*.5 + dot(r,v)*k, HEIGHT*.5 + dot(d,v)*k]


def original_control():
    # Read only named literal stock verifier inputs; do not execute or require
    # NumPy/Blender for the portable package-only path.
    assert sha(STOCK)==STOCK_SHA and sha(ORIGINAL)==ORIGINAL_SHA
    names={}
    for elem in ast.parse(ORIGINAL.read_text()).body:
        if isinstance(elem,ast.Assign):
            for t in elem.targets:
                if isinstance(t,ast.Name) and t.id in ("ROIS","SUN_ANGLE","SEED","SHUTTER"):
                    names[t.id]=elem.value
    def literal(e):
        if isinstance(e,ast.Call):
            assert isinstance(e.func,ast.Name) and e.func.id=="dict" and not e.args
            assert all(k.arg is not None for k in e.keywords)
            return {k.arg:literal(k.value) for k in e.keywords}
        if isinstance(e,ast.Dict):
            return {literal(k):literal(v) for k,v in zip(e.keys,e.values,strict=True)}
        return ast.literal_eval(e)
    lamps = {k:literal(names[k]) for k in ("ROIS","SUN_ANGLE","SEED","SHUTTER")}
    assert lamps["SUN_ANGLE"]==.35 and lamps["SEED"]==641
    return lamps


def glb(raw):
    a,v,n,jl,j=struct.unpack_from("<5I",raw)
    assert (a,v,n,j)==(0x46546c67,2,len(raw),0x4e4f534a)
    binlen,tag=struct.unpack_from("<2I",raw,20+jl)
    assert tag==0x004e4942 and 28+jl+binlen==len(raw)
    data=json.loads(raw[20:20+jl])
    assert not any(k in data for k in ("images","textures","extensions","animations","skins","cameras"))
    assert data["nodes"]==[{"mesh":i} for i in range(len(data["meshes"]))]
    return data, memoryview(raw)[28+jl:]


def content(doc, binary, n):
    p,=doc["meshes"][n]["primitives"]
    assert p["mode"]==4 and set(p["attributes"])=={"POSITION","NORMAL"}
    def fetch(accessor):
        a=doc["accessors"][accessor];v=doc["bufferViews"][a["bufferView"]]
        typ={5126:"3f",5123:"H",5125:"I"}[a["componentType"]]
        f=struct.Struct("<"+typ); pos = v["byteOffset"]+a.get("byteOffset",0)
        return [f.unpack_from(binary,pos+i*v.get("byteStride",f.size)) for i in range(a["count"])]
    return fetch(p["attributes"]["POSITION"]), fetch(p["attributes"]["NORMAL"]), fetch(p["indices"]), doc["materials"][p["material"]]


def package(engine, work):
    c = original_control()
    scene=json.loads(STOCK.read_bytes())
    assert set(scene)=={"version","camera","light","objects"} and len(scene["objects"])==20
    closed={**scene,"objects":[*scene["objects"],c["SHUTTER"]]}
    native_open=work/"open.scene.json"
    native_closed=work/"shuttered.scene.json"
    native_open.write_bytes(STOCK.read_bytes())
    emit(native_closed,closed)
    paths={}
    data={}
    for label,p in (("open",native_open),("shuttered",native_closed)):
        dest=work/(label+".glb")
        command([engine,"export","--scene",p,"--out",dest],6)
        assert 0<dest.stat().st_size<=96*1024
        paths[label]={"native":p.name,"native_sha256":sha(p),"gltf_binary":dest.name,"gltf_binary_sha256":sha(dest)}
        data[label]=glb(dest.read_bytes())
    od,ob=data["open"];cd,cb=data["shuttered"]
    assert len(od["meshes"])==20 and len(cd["meshes"])==21
    meshes=[content(od,ob,i) for i in range(len(od["meshes"]))]
    assert all(mesh==content(cd,cb,i) for i,mesh in enumerate(meshes))
    assert sum(len(mesh[0]) for mesh in meshes)==738
    assert sum(len(mesh[2]) for mesh in meshes)==3*632
    shutter=content(cd,cb,20)
    assert len(shutter[0])==24 and len(shutter[2])==36
    for k in range(3):
        midpoint=c["SHUTTER"]["position"][k]
        half=c["SHUTTER"]["geometry"]["size"][k]*.5
        assert abs(min(v[k] for v in shutter[0])-(midpoint-half)) < 1e-6
        assert abs(max(v[k] for v in shutter[0])-(midpoint+half)) < 1e-6
    guards=[]
    for name,point,known in LANDMARKS:
        n,=[i for i,o in enumerate(scene["objects"]) if o["id"]==name]
        assert min(math.dist(v,point) for v in meshes[n][0])<1e-6
        xy=project(scene["camera"],point)
        assert math.dist(xy,known)<1e-4,(name,xy,known)
        guards.append({"object":name,"native_point_m":point,"pixel_top_left":xy})
    assert abs(guards[0]["pixel_top_left"][0]-guards[1]["pixel_top_left"][0])>160
    assert abs(guards[0]["pixel_top_left"][1]-guards[1]["pixel_top_left"][1])>65
    roi={k:[x//2,y//2] for k,(x,y) in c["ROIS"]["hero"].items()}
    packet={
        "schema":"rozz-bindery-geometry-light-v1",
        "stock_scene_sha256":STOCK_SHA,"stock_checker_sha256":ORIGINAL_SHA,
        "geometry":{"meshes_open":20,"vertices_open":738,"triangles_open":632,
                    "shutter":c["SHUTTER"],"files":paths},
        "reference_space":{"up":"+Y","handedness":"right","unit":"metre",
                           "native_to_blender_rows":BASIS},
        "camera":{"projection":"pinhole-perspective",**scene["camera"],"native_up":[0,1,0],
                  "landmarks":guards},
        "film":{"width":WIDTH,"height":HEIGHT,"pixel_aspect":1,
                "linear_encoding":"RGB float OpenEXR","first_pixel":"top-left"},
        "lighting":{"toward_sun_unit_native":unit(scene["light"]["direction"]),
                    "sun_rgb_linear":scene["light"]["color"],"angular_radius_deg":c["SUN_ANGLE"],
                    "black_environment":True, "native_relative_intensity":scene["light"]["intensity"],
                    "cycles_relative_energy":2.0,"absolute_intensity_equated":False},
        "control":{"lit":["near","far"],"occluded":["sill","header","jamb"],"roi_centers":roi,
                   "floor_roi_radius_px":1,"min_positive_Y":1e-6,"max_occluded_to_min_lit":.50,
                   "max_shutter_abs_rgb":1e-7,"seed":c["SEED"],"samples":SAMPLES,
                   "no_display_transform_in_comparison":True},
    }
    manifest=work/"bindery.render-inputs.v1.json"
    emit(manifest,packet)
    return manifest,packet


def read_exr(ffmpeg, path):
    raw=command([ffmpeg,"-v","error","-threads","1","-i",path,"-pix_fmt","gbrpf32le",
                 "-f","rawvideo","-threads:v","1","pipe:1"],5).stdout
    assert len(raw)==12*WIDTH*HEIGHT
    v=array("f")
    v.frombytes(raw)
    if sys.byteorder!="little":
        v.byteswap()
    assert all(math.isfinite(x) and x>=-1e-7 for x in v)
    return v


def assess(ffmpeg, packet, opened, shuttered):
    a=read_exr(ffmpeg,opened)
    z=read_exr(ffmpeg,shuttered)
    ctl=packet["control"]
    black=max(abs(v) for v in z)
    assert black<ctl["max_shutter_abs_rgb"],black
    n=WIDTH*HEIGHT
    def Y(x,y):
        i=y*WIDTH+x
        return dot(LUMA,(a[i+2*n],a[i],a[i+n])) # FFmpeg GBR planes
    means={}
    r=ctl["floor_roi_radius_px"]
    for tag,(x,y) in ctl["roi_centers"].items():
        means[tag]=sum(Y(i,j) for i in range(x-r,x+r+1) for j in range(y-r,y+r+1))/(2*r+1)**2
    lo=min(means[k] for k in ctl["lit"])
    hi=max(0.,*(means[k] for k in ctl["occluded"]))
    assert lo>ctl["min_positive_Y"] and hi/lo<ctl["max_occluded_to_min_lit"],means
    return {"open_roi_linear_Y":means,"occluded_to_min_lit_ratio":hi/lo,
            "shutter_max_abs_rgb":black,"open_exr_sha256":sha(opened),"shutter_exr_sha256":sha(shuttered)}


def verify(engine, blender, ffmpeg, work):
    # The direct CPU trace also discovers thread count from effective affinity.
    if not hasattr(os,"sched_getaffinity") or len(os.sched_getaffinity(0))!=1:
        raise RuntimeError("require a Linux single-CPU affinity, e.g. taskset -c CPU")
    manifest,packet=package(engine,work)
    native_controls={}
    for label,entry in packet["geometry"]["files"].items():
        proc=command([engine,"trace","--scene",work/entry["native"],"--width",WIDTH,"--height",HEIGHT,
                      "--samples",SAMPLES,"--seed",packet["control"]["seed"],"--sun-angle",
                      packet["lighting"]["angular_radius_deg"],"--sky-strength","0",
                      "--exr","--out",work/("native-"+label+".exr")],15)
        report=json.loads(proc.stdout)
        controls={k:report[k] for k in ("backend","width","height","samples","denoise","seed","format","traced_samples")}
        assert controls=={"backend":"path_trace_cpu","width":WIDTH,"height":HEIGHT,
                          "samples":SAMPLES,"denoise":False,"seed":packet["control"]["seed"],
                          "format":"exr","traced_samples":WIDTH*HEIGHT*SAMPLES},controls
        native_controls[label]=controls
    output=command([blender,"-b","--factory-startup","--disable-autoexec","-t","1",
                    "--python-exit-code","2","--python",BLENDER_PROBE,"--",manifest],25)
    (work/"blender.log").write_bytes(output.stdout+output.stderr)
    results={}
    for checker in ("native","cycles"):
        results[checker]=assess(ffmpeg,packet,work/(checker+"-open.exr"),work/(checker+"-shuttered.exr"))
    r={"manifest_sha256":sha(manifest),"native_engine_sha256":sha(engine),
       "fixture":"open/shuttered Daylight Bindery, hero only",
       "blender_projection_and_geometry":json.loads((work/"blender-geometry.json").read_text()),
       "native_controls":native_controls,"results":results,
       "no_absolute_color_or_performance_equivalence":True}
    emit(work/"verification.json",r)
    print(json.dumps(r,indent=2,sort_keys=True))


def path(v):
    return Path(v).resolve()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine",type=path)
    cli.add_argument("--out",required=True,type=path)
    cli.add_argument("--blender",default="blender")
    cli.add_argument("--ffmpeg",default="ffmpeg")
    cli.add_argument("--package-only",action="store_true")
    opts=cli.parse_args()
    opts.out.mkdir(parents=True,exist_ok=False)
    # Blender stores its session scratch inside the proof folder, not the user's files.
    ENVS["TMPDIR"]=str(opts.out)
    if opts.package_only:
        manifest,_=package(opts.engine,opts.out)
        print(sha(manifest),manifest)
    else:
        verify(opts.engine,opts.blender,opts.ffmpeg,opts.out)
