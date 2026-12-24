#!/usr/bin/env python3
"""Verify the real entry; no fake display or timing. JSON is the acceptance receipt."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess

parser=argparse.ArgumentParser()
parser.add_argument("binary",type=Path)
parser.add_argument("new_receipt",type=Path)
mode=parser.add_mutually_exclusive_group(required=True)
mode.add_argument("--red",action="store_true")
mode.add_argument("--no-display",action="store_true")
mode.add_argument("--display",action="store_true")
a=parser.parse_args()
a.new_receipt.mkdir()
scene=a.new_receipt/"empty.json"
scene.write_text('{"version":1,"camera":{"eye":[2,1.3,4],"target":[0,0,0],"fov_y_deg":49},"light":{"direction":[0.4,1,0.5],"color":[1,0.95,0.85],"intensity":1.1},"objects":[]}\n')
asset=a.new_receipt/"clock.json"
obj=json.loads(scene.read_text())
obj["objects"]=[{"id":"fixed-cube","position":[0.,0.,0.],
                 "geometry":{"kind":"box","size":[1.,1.,1.]},
                 "material":{"base_color":[.7,.3,.1],"metallic":.15,"roughness":.65}}]
asset.write_text(json.dumps(obj)+"\n")
orig={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (scene,asset)}
exe=a.binary.resolve()
headless=os.environ.copy()
headless.pop("DISPLAY",None)
headless.pop("WAYLAND_DISPLAY",None)
headless["EGL_PLATFORM"]="surfaceless"
headless["LIBGL_ALWAYS_SOFTWARE"]="1"
headless["MESA_SHADER_CACHE_DISABLE"]="true"
if platform.system()=="Linux":
    headless["WGPU_BACKEND"]="gl"


def cli(args,env=None):
    child=subprocess.run([str(exe),*map(str,args)],env=env,capture_output=True,text=True,timeout=40)
    body=child.stdout if child.returncode==0 else child.stderr
    lines=[x for x in body.splitlines() if x.startswith("{")]
    assert len(lines)==1, (args,child.returncode,child.stdout,child.stderr)
    return child.returncode,json.loads(lines[0])


def odm(why):
    return why["error"]["code"]

receipt={"binary_sha256":hashlib.sha256(exe.read_bytes()).hexdigest(),"os":platform.system(),
         "arch":platform.machine(),"fixture_sha256":orig}
args=["window-gpu","--scene",asset,"--width",128,"--height",96,"--warmup",2,"--frames",7]
if a.red:
    code,out=cli(args,headless)
    assert code!=0 and odm(out)=="usage" and out["error"]["path"]=="window-gpu",out
    receipt["flag_absent_frozen"]=out
    code,out=cli(["window","--scene",asset,"--smoke-frames",1],headless)
    assert code!=0 and odm(out)=="desktop",out
    receipt["separate_existing_native_without_display"]=out
    code,out=cli(["bench","--backend","gpu","--scene",asset,"--width",128,"--height",96,"--warmup",1,"--frames",3],headless)
    assert code==0 and out["measurement"]=="synchronized offscreen draw, no readback",out
    assert out["adapter_is_software"],out
    receipt["existing_software_offscreen_only"]=out
else:
    bad={}
    for name,tail in [("duplicate",["--width","129"]),("untrusted-output",["--out","existing"]),
                      ("whole-scene-edit",["--commands","anything"]),("alpha-and-gpu-fallback",["--backend","cpu"])]:
        rc,r=cli(args+tail,headless)
        assert rc!=0 and odm(r)=="usage",r
        bad[name]=r
    for name,call in [("bad-cap",["window-gpu","--scene",asset,"--width",1921,"--height",1080,"--frames",2]),
                      ("warm-alone",["window-gpu","--scene",asset,"--warmup",5]),
                      ("inadequate",["window-gpu","--scene",asset,"--frames",1])]:
        rc,r=cli(call,headless)
        assert rc!=0 and odm(r)=="usage",r
        bad[name]=r
    receipt["guards"]=bad
    if a.no_display:
        if platform.system()!="Linux":
            raise ValueError("use --display on Windows; unset ambient X11/Wayland Linux only")
        rc,r=cli(args,headless)
        assert rc!=0 and odm(r) in ("gpu_surface_window","gpu_surface_disabled"),r
        assert "metrics" not in r and "present_queue_fps" not in r and "rss_bytes" not in r
        receipt["explicit_display_unavailable_without_metrics"]=r
    else:
        metrics={}
        for src in (scene, asset):
            opts=args.copy()
            opts[2]=src
            rc,r=cli(opts)
            assert rc==0 and r["ok"] and r["command"]=="window-gpu",r
            assert r["backend"]=="wgpu_surface" and r["present_mode"]=="Fifo",r
            assert r["capture_readback"] is False and r["physical_scanout_measured"] is False,r
            assert (r["width"],r["height"])==(128,96) and r["successful_presents"]==9,r
            assert r["geometry"]["triangles"]==(0 if src==scene else 12),r
            assert r["metrics"]["measured_presents"]==7 and r["metrics"]["sample_intervals"]==6,r
            v=r["metrics"]
            assert math.isfinite(v["present_queue_fps"]) and v["present_queue_fps"]>0
            assert math.isclose(v["present_queue_fps"], 6/v["elapsed_seconds"],rel_tol=1e-8),v
            assert 0<v["frame_gap_ms"]["p50"]<=v["frame_gap_ms"]["p95"]<=v["frame_gap_ms"]["p99"]<=v["frame_gap_ms"]["max"],v
            assert r["logical_renderer_gpu_bytes"]>0,r
            assert r["monitor_refresh_hz"] is None,r
            metrics[src.stem]=r
        receipt["actual_native_surface"]=metrics
        if os.environ.get("DISPLAY") and shutil.which("xrandr"):
            m=subprocess.run(["xrandr","--current"],capture_output=True,text=True,timeout=8)
            if m.returncode==0:
                receipt["display_server_external_monitor_modes"]=m.stdout.strip().splitlines()
        assert metrics["clock"]["logical_renderer_gpu_bytes"] > metrics["empty"]["logical_renderer_gpu_bytes"]
assert {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (scene,asset)}==orig
assert {p.name for p in a.new_receipt.iterdir()}==set(orig)
(a.new_receipt/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+"\n")
print("OK", sorted(receipt))
