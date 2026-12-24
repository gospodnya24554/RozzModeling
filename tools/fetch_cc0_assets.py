#!/usr/bin/env python3
"""Search & download verified FREE CC0 4K PBR materials, HDRIs, and 3D scans
from Poly Haven (https://polyhaven.com) and ambientCG (https://ambientcg.com).

Zero third-party dependencies (Python stdlib only). Keeps large scans/textures
outside the core engine repo — point `ROZZ_AI_ASSET_DIR` at your asset folder!

Examples:
  python tools/fetch_cc0_assets.py search textures stone --limit 10
  python tools/fetch_cc0_assets.py search models bust
  python tools/fetch_cc0_assets.py search hdris studio
  python tools/fetch_cc0_assets.py polyhaven-texture brick_moss_001 --res 4k --out "C:/Assets/pbr"
  python tools/fetch_cc0_assets.py polyhaven-hdri brown_photostudio_02 --res 2k --out "C:/Assets/hdri"
  python tools/fetch_cc0_assets.py polyhaven-model marble_bust_01 --res 2k --out "C:/Assets/scans"
  python tools/fetch_cc0_assets.py ambientcg-search metal --limit 10
"""
import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "RozzModeling-CC0-Fetcher/1.0"}


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def download_file(url: str, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    total = 0
    with urllib.request.urlopen(req, timeout=180) as r, dst.open("wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    return total


def cmd_search(args):
    data = get_json(f"https://api.polyhaven.com/assets?t={args.kind}")
    q = (args.query or "").lower()
    hits = [
        (k, v.get("name", k), v.get("tags", []))
        for k, v in data.items()
        if not q or q in k.lower() or q in v.get("name", "").lower() or any(q in t.lower() for t in v.get("tags", []))
    ]
    print(f"Found {len(hits)} CC0 Poly Haven {args.kind}:")
    for k, name, tags in hits[: args.limit]:
        print(f"  {k:32s} | {name} | tags={','.join(tags[:4])}")


def cmd_ambientcg_search(args):
    q = urllib.parse.quote(args.query or "")
    data = get_json(f"https://ambientcg.com/api/v2/full_json?q={q}&type=Material&limit={args.limit}&sort=Popular")
    assets = data.get("foundAssets", [])
    print(f"Found {data.get('numberOfResults', 0)} CC0 ambientCG materials (showing {len(assets)}):")
    for a in assets:
        aid = a.get("assetId")
        dls = a.get("downloadFolders", {}).get("default", {}).get("downloadFiletypes", {}).get("zip", {}).get("downloads", [])
        res4k = next((d.get("fullDownloadPath") for d in dls if "4K-PNG" in d.get("attribute", "") or "4K-JPG" in d.get("attribute", "")), None)
        print(f"  {aid:24s} | 4K={res4k or 'check ambientcg.com'}")


def cmd_ph_hdri(args):
    info = get_json(f"https://api.polyhaven.com/files/{args.asset_id}")
    entry = info.get("hdri", {}).get(args.res, {}).get("hdr")
    if not entry:
        raise SystemExit(f"Resolution '{args.res}' not found for HDRI '{args.asset_id}'")
    dst = Path(args.out) / f"{args.asset_id}_{args.res}.hdr"
    n = download_file(entry["url"], dst)
    print(f"Downloaded HDRI: {dst} ({n / 1048576:.2f} MiB)")


def cmd_ph_texture(args):
    info = get_json(f"https://api.polyhaven.com/files/{args.asset_id}")
    out_dir = Path(args.out) / args.asset_id
    for map_key in ("Diffuse", "nor_gl", "arm", "Rough", "AO", "Displacement"):
        res_block = info.get(map_key, {}).get(args.res, {})
        fmt = "jpg" if args.fmt == "jpg" and "jpg" in res_block else ("png" if "png" in res_block else next(iter(res_block), None))
        if not fmt or fmt not in res_block:
            continue
        url = res_block[fmt]["url"]
        dst = out_dir / f"{args.asset_id}_{map_key}_{args.res}.{fmt}"
        n = download_file(url, dst)
        print(f"  {map_key:12s} -> {dst.name} ({n / 1048576:.2f} MiB)")


def cmd_ph_model(args):
    info = get_json(f"https://api.polyhaven.com/files/{args.asset_id}")
    entry = info.get("gltf", {}).get(args.res, {}).get("gltf")
    if not entry:
        raise SystemExit(f"glTF '{args.res}' not found for model '{args.asset_id}'")
    out_dir = Path(args.out) / args.asset_id
    main_dst = out_dir / f"{args.asset_id}_{args.res}.gltf"
    n = download_file(entry["url"], main_dst)
    print(f"  gltf -> {main_dst.name} ({n / 1024:.1f} KiB)")
    for rel, meta in entry.get("include", {}).items():
        inc_dst = out_dir / rel
        sz = download_file(meta["url"], inc_dst)
        print(f"  dep  -> {rel} ({sz / 1048576:.2f} MiB)")


def cmd_pack_glb(args):
    """Pack a downloaded Poly Haven .gltf + .bin + JPG textures into a portable .glb."""
    import io
    import struct
    from PIL import Image
    import numpy as np

    gltf_path = Path(args.gltf)
    base_dir = gltf_path.parent
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    if not doc.get("buffers"):
        raise SystemExit("glTF has no buffers")
    bin_path = base_dir / doc["buffers"][0]["uri"]
    bin_data = bytearray(bin_path.read_bytes())

    def push_view(data: bytes) -> int:
        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        off = len(bin_data)
        bin_data.extend(data)
        idx = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": len(data)})
        return idx

    normal_sources = set()
    for mat in doc.get("materials", []):
        if "normalTexture" in mat:
            ti = mat["normalTexture"]["index"]
            normal_sources.add(doc["textures"][ti]["source"])

    new_images = []
    for i, im in enumerate(doc.get("images", [])):
        uri = im.get("uri")
        if not uri:
            new_images.append(im)
            continue
        img_path = base_dir / uri
        pil = Image.open(img_path).convert("RGB")
        if max(pil.size) > args.max_edge:
            pil = pil.resize((args.max_edge, args.max_edge), Image.Resampling.LANCZOS)
        if i in normal_sources:
            arr = np.asarray(pil, dtype=np.uint8).copy()
            arr[:, :, 2] = np.maximum(arr[:, :, 2], 128)
            pil = Image.fromarray(arr, "RGB")
        buf = io.BytesIO()
        pil.save(buf, "PNG", optimize=True)
        bv_idx = push_view(buf.getvalue())
        new_images.append({"bufferView": bv_idx, "mimeType": "image/png"})
    doc["images"] = new_images
    doc["buffers"] = [{"byteLength": len(bin_data)}]
    doc.pop("samplers", None)
    for t in doc.get("textures", []):
        t.pop("sampler", None)

    # Drop optional COLOR_0 on textured primitives so strict static glTF importers accept them.
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "COLOR_0" in attrs and "material" in prim:
                mat = doc["materials"][prim["material"]]
                if mat.get("pbrMetallicRoughness", {}).get("baseColorTexture") is not None:
                    attrs.pop("COLOR_0", None)

    jb = json.dumps(doc).encode("utf-8")
    while len(jb) % 4 != 0:
        jb += b" "
    while len(bin_data) % 4 != 0:
        bin_data.append(0)
    total = 12 + 8 + len(jb) + 8 + len(bin_data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(
        b"glTF" + struct.pack("<II", 2, total)
        + struct.pack("<I", len(jb)) + b"JSON" + jb
        + struct.pack("<I", len(bin_data)) + b"BIN\0" + bytes(bin_data)
    )
    print(f"Packed GLB: {out} ({total / 1048576:.2f} MiB, {len(new_images)} PNG maps; tangents auto-generated on import)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search")
    s.add_argument("kind", choices=["hdris", "textures", "models"])
    s.add_argument("query", nargs="?", default="")
    s.add_argument("--limit", type=int, default=15)
    s.set_defaults(func=cmd_search)

    acg = sub.add_parser("ambientcg-search")
    acg.add_argument("query", nargs="?", default="")
    acg.add_argument("--limit", type=int, default=12)
    acg.set_defaults(func=cmd_ambientcg_search)

    h = sub.add_parser("polyhaven-hdri")
    h.add_argument("asset_id")
    h.add_argument("--res", default="2k")
    h.add_argument("--out", required=True)
    h.set_defaults(func=cmd_ph_hdri)

    t = sub.add_parser("polyhaven-texture")
    t.add_argument("asset_id")
    t.add_argument("--res", default="4k")
    t.add_argument("--fmt", default="jpg", choices=["jpg", "png"])
    t.add_argument("--out", required=True)
    t.set_defaults(func=cmd_ph_texture)

    m = sub.add_parser("polyhaven-model")
    m.add_argument("asset_id")
    m.add_argument("--res", default="2k")
    m.add_argument("--out", required=True)
    m.set_defaults(func=cmd_ph_model)

    pk = sub.add_parser("pack-glb")
    pk.add_argument("gltf", help="Path to downloaded Poly Haven .gltf")
    pk.add_argument("--max-edge", type=int, default=1024)
    pk.add_argument("--out", required=True)
    pk.set_defaults(func=cmd_pack_glb)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
