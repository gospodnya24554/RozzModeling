#!/usr/bin/env python3
"""Package a previously verified Windows x64 build and its matching source."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

if __package__:
    from .windows_release_receipt import prepare_verified_source, source_paths, source_sha256
else:
    from windows_release_receipt import prepare_verified_source, source_paths, source_sha256

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("exe", type=Path)
parser.add_argument("metadata", type=Path, help="Cargo metadata --all-features --filter-platform x86_64-pc-windows-gnullvm")
parser.add_argument("out", type=Path)
parser.add_argument("--measurements", type=Path)
parser.add_argument("--detail-tools",action="store_true",help="Include the 1.2 preview shortcuts and guide")
parser.add_argument("--dxc-nupkg",type=Path,help="Microsoft.Direct3D.DXC 1.8.2505.32 with redistribution notices")
parser.add_argument("--build-target", choices=["x86_64-pc-windows-msvc","x86_64-pc-windows-gnu","x86_64-pc-windows-gnullvm"], default="x86_64-pc-windows-msvc")
parser.add_argument("--optics-preview", type=Path)
parser.add_argument("--verified-build-receipt", type=Path,
                    help="check the executable and exact source against a trusted build receipt")
args = parser.parse_args()
exe = args.exe.read_bytes()
pe = int.from_bytes(exe[60:64], "little")
if exe[:2] != b"MZ" or exe[pe:pe + 6] != b"PE\0\0\x64\x86":
    raise SystemExit("Expected a Windows x64 PE executable")
# Cargo metadata bytes are Unicode regardless of the Windows console locale.
metadata = json.loads(args.metadata.read_bytes())
id_to_package = {p["id"]: p for p in metadata["packages"]}
local = metadata["resolve"]["root"]
nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
version = id_to_package[local]["version"]
if args.out.name != f"RozzModeling-{version}-Windows-x64.zip":
    raise SystemExit("ZIP name must match the Cargo version")

temp = args.out.with_suffix(".zip.part")
with ExitStack() as stack:
    try:
        paths = source_paths(root, verified=args.verified_build_receipt is not None)
        verified = stack.enter_context(prepare_verified_source(root, paths, exe, args.verified_build_receipt))
    except (OSError, ValueError) as e:
        parser.error(f"Windows build receipt: {e}")
    release = stack.enter_context(zipfile.ZipFile(
        temp, "w", zipfile.ZIP_DEFLATED, compresslevel=7, strict_timestamps=False))

    def attach(p, name):
        release.write(p, "RozzModeling/" + name)

    def attach_source(name, attached_as):
        if verified is None:
            attach(root / name, attached_as)
        else:
            verified.attach_source(release, name, "RozzModeling/" + attached_as)

    release.writestr("RozzModeling/RozzModeling.exe", exe)
    for file in ("README.md", "AI_API.md", "KNOWN_ISSUES.md", "BENCHMARKS.md", "LICENSE"):
        attach_source(file, file)
    for d in ("examples", "schemas", "sdk"):
        members = (verified.direct_files(d) if verified is not None else
                   [p.relative_to(root).as_posix() for p in sorted((root / d).iterdir())
                    if p.is_file() and not p.is_symlink()])
        for name in members:
            attach_source(name, name)
    attach_source("assets/ASSET-LICENSES.md", "assets/ASSET-LICENSES.md")
    attach_source("src/desktop_glyphs_LICENSE.txt", "licenses/Bitmap-font.txt")

    pending = [local]
    seen = {local}
    license_rows = ["# Windows build third-party crates", "", "Crate | SPDX metadata", "--- | ---"]
    while pending:
        for dep in nodes[pending.pop()]["deps"]:
            if all(k["kind"] == "dev" for k in dep["dep_kinds"]):
                continue
            if dep["pkg"] not in seen:
                seen.add(dep["pkg"])
                pending.append(dep["pkg"])
    fallback_apache = []
    for pkg in sorted((id_to_package[i] for i in seen - {local}), key=lambda p: (p["name"], p["version"])):
        name = f"{pkg['name']}-{pkg['version']}"
        license_rows.append(f'{name} | {pkg["license"] or pkg["license_file"] or "See upstream"}')
        base = Path(pkg["manifest_path"]).parent
        notices = [p for p in base.iterdir() if p.is_file() and re.match(r'^(LICEN[CS]E|NOTICE|COPYING|COPYRIGHT)(\b|[_-])', p.name, re.I)]
        if pkg["license_file"] and (base / pkg["license_file"]).is_file():
            notices.append(base / pkg["license_file"])
        if not notices and "Apache-2.0" in (pkg["license"] or ""):
            fallback_apache.append(name)
        for p in sorted(set(notices)):
            attach(p, f"licenses/crates/{name}/{p.name}")
    if fallback_apache:
        attach_source("assets/APACHE-2.0.txt", "licenses/Apache-2.0.txt")
        license_rows.extend(["", "For registry crates without a bundled top-level notice, use the Apache-2.0 license supplied here: " + ", ".join(fallback_apache) + "."])
    release.writestr("RozzModeling/licenses/CRATES.md", "\n".join(license_rows) + "\n")

    for name, cmd in {
        "Start RozzModeling.cmd": "window",
        "Portrait Styled.cmd": 'window --scene "%~dp0examples\\portrait-styled.scene.json"',
        "Studio.cmd": 'window --scene "%~dp0examples\\studio.scene.json"',
        "Island.cmd": 'window --scene "%~dp0examples\\island.scene.json"',
        "Character.cmd": "window --preset human",
        "Live Terrain.cmd": 'window --scene "%~dp0examples\\terrain.scene.json"',
        "Optics Studio.cmd": 'window --scene "%~dp0examples\\optics.scene.json"',
    }.items():
        body = f'@echo off\r\ncd /d "%~dp0"\r\n"%~dp0RozzModeling.exe" {cmd}\r\nif errorlevel 1 pause\r\n'
        release.writestr("RozzModeling/" + name, body.encode("ascii"))
    if args.detail_tools:
        attach_source("START_HERE.md","START_HERE.md")
        for cmd in ("Sculpt Million.cmd","Sculpt Rosette.cmd","Virtual Geometry.cmd","Ray Tracing.cmd","Check RT.cmd"):
            attach_source("tools/detail/"+cmd,cmd)
    if args.dxc_nupkg is not None:
        if hashlib.sha256(args.dxc_nupkg.read_bytes()).hexdigest() != "c6e82b70c14552f1dd58e4a79c93eeab1567eeb0a9ee63a51564c410429bce3e":
            parser.error("Expected the pinned Microsoft.Direct3D.DXC 1.8.2505.32 package")
        with zipfile.ZipFile(args.dxc_nupkg) as compiler:
            for dll in ("dxcompiler.dll","dxil.dll"):
                release.writestr("RozzModeling/"+dll,compiler.read("build/native/bin/x64/"+dll))
            for notice in ("LICENCE-MIT.txt","LICENSE-LLVM.txt","LICENSE-MS.txt","distributable_files.txt","ReleaseNotes.md"):
                release.writestr("RozzModeling/licenses/DXC/"+notice,compiler.read(notice))
    if args.optics_preview is not None:
        attach(args.optics_preview, "examples/optics.png")
    if args.measurements is not None:
        for p in sorted(args.measurements.rglob("*")):
            if p.is_file() and not p.is_symlink() and p.suffix in (".json", ".txt", ".csv"):
                attach(p, "measurements/" + p.relative_to(args.measurements).as_posix())

    if verified is not None:
        release.writestr("RozzModeling/BuildReceipt.json", json.dumps(verified.receipt, sort_keys=True) + "\n")
        verified.copy_payload(release, "RozzModeling/Source.zip")
    else:
        # A ZIP entry is not seekable. Finalize local headers in a seekable
        # file so that the offline verifier can check them without descriptors.
        with tempfile.TemporaryFile(mode="w+b") as payload:
            with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED, compresslevel=7, strict_timestamps=False) as source:
                tree_sha256 = source_sha256(root, paths, source)
            payload.seek(0)
            with release.open("RozzModeling/Source.zip", "w") as dest:
                shutil.copyfileobj(payload, dest)
        receipt = {
            "schema": "rozz-windows-build-receipt-v1",
            "target": args.build_target,
            "executable_sha256": hashlib.sha256(exe).hexdigest(),
            "source_tree_sha256": tree_sha256,
        }
        release.writestr("RozzModeling/BuildReceipt.json", json.dumps(receipt, sort_keys=True) + "\n")

with zipfile.ZipFile(temp, "r") as reader:
    checksum_lines = []
    for info in sorted(reader.infolist(), key=lambda i: i.filename):
        if info.is_dir() or info.filename == "RozzModeling/SHA256SUMS":
            continue
        digest = hashlib.sha256()
        with reader.open(info, "r") as stream:
            for chunk in iter(lambda: stream.read(64 * 1024), b""):
                digest.update(chunk)
        rel = info.filename.removeprefix("RozzModeling/")
        checksum_lines.append(f"{digest.hexdigest()}  {rel}")
with zipfile.ZipFile(temp, "a", zipfile.ZIP_DEFLATED, compresslevel=7, strict_timestamps=False) as appender:
    appender.writestr("RozzModeling/SHA256SUMS", ("\n".join(checksum_lines) + "\n").encode("utf-8"))

temp.replace(args.out)
