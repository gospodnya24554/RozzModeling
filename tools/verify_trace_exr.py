#!/usr/bin/env python3
"""Decode real trace --exr output externally; optionally compare it to a prior renderer."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

# A narrow image keeps the reference Radiance output in uncompressed short-row
# format; the odd height and distinct channels make orientation mistakes visible.
W, H, SPP, SEED = 7, 11, 4, 907


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run_trace(exe, directory, denoise, out, *flags):
    args = [exe, "trace", "--preset", "studio", "--width", str(W), "--height", str(H),
            "--samples", str(SPP), "--seed", str(SEED), "--sky-strength", "2.75"]
    if denoise:
        args.append("--denoise")
    result = json.loads(subprocess.check_output([*args, *flags, "--out", out], cwd=directory))
    assert result["ok"] and result["backend"] == "path_trace_cpu"
    assert result["traced_samples"] == W * H * SPP
    return result["format"], (directory / out).read_bytes()


def make_float_oracle(reference, tmp):
    """Build a throwaway raw-float dumper using the original, unmodified trace sources.

    Cargo runs in a new temporary directory. The reference checkout is read only;
    no EXR encoder/decoder is used in this oracle.
    """
    scratch = tmp / "float-reference"
    (scratch / "src").mkdir(parents=True)
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(reference / name, scratch / name)
    # Rust's raw-string path literals allow ordinary Windows and Unix paths alike.
    modules = ""
    for name in ("character", "output", "scene", "trace"):
        path = (reference / "src" / (name + ".rs")).as_posix()
        if '"###' in path:
            raise ValueError("unsupported quote sequence in source directory")
        modules += f'#[path = r###"{path}"###] mod {name};\n'
    (scratch / "src/main.rs").write_text(
        "#![allow(dead_code, unused_imports)]\n" + modules + """
use std::io::{self, Write};
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let world = trace::studio_scene().generate().unwrap();
    let settings = trace::TraceOptions {
        width: a[0].parse().unwrap(), height: a[1].parse().unwrap(),
        samples: a[2].parse().unwrap(), seed: a[3].parse().unwrap(),
        sky_strength: a[4].parse().unwrap(), denoise: a[5] == "1",
        ..trace::TraceOptions::default()
    };
    let frame = trace::Tracer::new(&world).unwrap().render_hdr(&world.camera, settings).unwrap();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for p in frame.pixels {
        for c in p.to_array() { stdout.write_all(&c.to_le_bytes()).unwrap(); }
    }
    stdout.flush().unwrap();
}
""", encoding="utf-8")
    target = scratch / "build"
    subprocess.run(["cargo", "build", "--locked", "--offline", "--no-default-features",
                    "--jobs", "1", "--target-dir", target], cwd=scratch, check=True)
    return target / "debug" / ("rozzmodeling.exe" if os.name == "nt" else "rozzmodeling")


def verify(exe, baseline=None, reference=None):
    with tempfile.TemporaryDirectory(prefix="rozz-exr-cli-") as t:
        tmp = Path(t)
        oracle = make_float_oracle(reference, tmp) if reference else None
        reports = []
        for denoise in (False, True):
            fmt, image = run_trace(exe, tmp, denoise, "scene.ExR", "--exr")
            assert fmt == "exr" and image[:8] == bytes.fromhex("762f310102000000")
            probe = json.loads(subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=codec_name,width,height,pix_fmt", "-of", "json", tmp / "scene.ExR"]
            ))["streams"][0]
            assert (probe["codec_name"], probe["width"], probe["height"], probe["pix_fmt"]) == (
                "exr", W, H, "gbrpf32le"
            ), probe
            frame = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-apply_trc",
                 "linear", "-i", tmp / "scene.ExR", "-frames:v", "1", "-threads", "1",
                 "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-"]
            )
            n = W * H
            assert len(frame) == 3 * n * 4
            # FFmpeg gives three complete image planes G, B, R. Reassemble
            # interleaved original IEEE-754 words without a float conversion.
            rgb = b"".join(frame[4*(i+n*c):4*(i+n*c+1)] for i in range(n) for c in (2, 0, 1))
            if oracle:
                args = [str(W), str(H), str(SPP), str(SEED), "2.75", str(int(denoise))]
                original = subprocess.check_output([oracle, *args])
                assert len(original) == n * 12 and original == rgb, "linear samples differ bitwise"
            pixels = list(struct.iter_unpack("<fff", rgb))
            assert max(max(p) for p in pixels) > 1.0, "fixture needs HDR values"
            assert all(math.isfinite(x) and x >= 0 for p in pixels for x in p)
            assert len(set(pixels)) > W and any(p[0] != p[2] for p in pixels)
            # Independent RGBE quantization, not exact float reconstruction from RGBE.
            quantized = bytearray()
            for p in pixels:
                if max(p) < 1e-32:
                    quantized.extend(b"\0\0\0\0")
                else:
                    exponent = min(127, math.frexp(max(p))[1])
                    quantized.extend(min(255, int(math.ldexp(x, 8-exponent))) for x in p)
                    quantized.append(exponent + 128)
            fmt, hdr = run_trace(exe, tmp, denoise, "linear.hdr", "--hdr")
            assert fmt == "hdr"
            assert hdr == f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {H} +X {W}\n".encode() + quantized
            assert run_trace(exe, tmp, denoise, "rgbe-no-suffix", "--hdr") == ("hdr", hdr)
            fmt, png = run_trace(exe, tmp, denoise, "view.png")
            assert fmt == "png" and png.startswith(b"\x89PNG\r\n\x1a\n")
            assert run_trace(exe, tmp, denoise, "png-no-suffix") == ("png", png)
            if baseline:
                assert run_trace(baseline, tmp, denoise, "baseline.hdr", "--hdr") == ("hdr", hdr)
                assert run_trace(baseline, tmp, denoise, "baseline.png") == ("png", png)
            reports.append(dict(denoise=denoise, width=W, height=H, spp=SPP, seed=SEED,
                                peak=max(max(p) for p in pixels), exr_bytes=len(image),
                                exr_sha256=sha(image), rgb32f_sha256=sha(rgb),
                                png_sha256=sha(png), rgbe_sha256=sha(hdr),
                                oracle_f32_words=n*3 if oracle else None))
        print(json.dumps(dict(ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True)
                              .splitlines()[0], baseline_image_identity=bool(baseline),
                              reports=reports), indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O: this verifier uses assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary", type=lambda p: Path(p).resolve())
    ap.add_argument("--baseline", type=lambda p: Path(p).resolve(),
                    help="previous CLI for bytewise PNG and Radiance comparison")
    ap.add_argument("--reference-source", type=lambda p: Path(p).resolve(),
                    help="locked pre-change source for a separate bit-exact float32 oracle; requires Cargo")
    args = ap.parse_args()
    verify(args.binary, args.baseline, args.reference_source)
