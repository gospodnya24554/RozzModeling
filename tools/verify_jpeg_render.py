#!/usr/bin/env python3
"""Independently decode a CPU JPEG and compare it to the unchanged PNG render."""
import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument("--baseline", type=Path, help="Optional verified pre-JPEG binary")
args = parser.parse_args()
binary = args.binary.resolve()
w, h = 159, 91
options = ("render", "--preset", "studio", "--backend", "cpu", "--width", str(w), "--height", str(h))

with tempfile.TemporaryDirectory() as tmp:
    wd = Path(tmp)
    def render(exe, name):
        p = subprocess.run([exe, *options, "--out", name], cwd=wd, capture_output=True)
        assert p.returncode == 0, p.stderr.decode("utf-8")
        return json.loads(p.stdout)

    png = render(binary, "control.png")
    j = render(binary, "still.JPEG")
    assert (png["width"], png["height"]) == (w,h)
    assert (j["width"], j["height"], j["backend"], j["format"]) == (w,h,"software","jpeg")
    if args.baseline:
        render(args.baseline.resolve(), "baseline.png")
        assert (wd / "control.png").read_bytes() == (wd / "baseline.png").read_bytes()
    def ffmpeg_rgb(name):
        return subprocess.check_output([
            "ffmpeg", "-v", "error", "-threads", "1", "-i", name,
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-frames:v", "1", "-threads", "1", "-"
        ], cwd=wd)
    reference, decoded = (ffmpeg_rgb(n) for n in ("control.png", "still.JPEG"))
    assert len(reference) == len(decoded) == w*h*3
    mse = sum((a-b)**2 for a,b in zip(reference,decoded)) / len(reference)
    psnr = 20*math.log10(255/math.sqrt(mse))
    assert psnr > 34, psnr
    fmt = subprocess.check_output([
        "ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=codec_name,pix_fmt,width,height","-of","json","still.JPEG"
    ], cwd=wd)
    info = json.loads(fmt)["streams"][0]
    assert (info["codec_name"], info["pix_fmt"], info["width"], info["height"]) == ("mjpeg","yuvj444p",w,h), info
    print(f"JPEG independently decoded: {w}x{h}, {info['pix_fmt']}, {psnr:.2f} dB, {(wd / 'still.JPEG').stat().st_size} B; PNG {(wd / 'control.png').stat().st_size} B.")
