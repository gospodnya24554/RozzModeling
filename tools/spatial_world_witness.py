"""Independent RZWORLD1 byte/mesh/seam, runoff, pixels and selective I/O witness.
python tools/spatial_world_witness.py ./rozzmodeling NEW_DIR [--baseline ../rozz-R147]
No third-party packages or services. NEW_DIR must not exist.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import subprocess as sp
import zlib


def read_pack(path):
    raw = path.read_bytes()
    magic, at, size, crc = struct.unpack_from("<8sQII", raw)
    assert magic == b"RZASSET1" and at + size == len(raw) and zlib.crc32(raw[at:]) == crc
    nr, np = struct.unpack_from("<II", raw, at)
    pos, extent, records, pages = at + 8, 32, [], []
    for _ in range(nr):
        kind, length, check = struct.unpack_from("<III", raw, pos)
        pos += 12
        assert kind == 1 and zlib.crc32(raw[extent:extent+length]) == check
        records.append((extent, length))
        extent += length
    assert extent == at
    for _ in range(np):
        body, objs, images = struct.unpack_from("<III", raw, pos)
        assert not images
        pos += 12
        off, ln = records[body]
        pages.append((raw[off:off+ln], off, objs))
    assert pos == len(raw)
    return json.loads(pages[0][0]), pages


def parts(raw):
    assert raw[:8] == b"RZTILE1\0"
    x, z, low = struct.unpack_from("<3I", raw, 8)
    pos, out = 20, []
    for _ in range(3):
        nv, ni = struct.unpack_from("<II", raw, pos)
        pos += 8
        pn = list(struct.iter_unpack("<6f", raw[pos:pos+24*nv]))
        pos += 24*nv
        ix = struct.unpack_from("<"+"I"*ni, raw, pos)
        pos += 4*ni
        out.append((pn, ix))
    assert pos == len(raw)
    return (x,z,low), out


def boundary(part, axis, plane):
    pts, ix = part
    edges = set()
    for a,b,c in zip(ix[::3],ix[1::3],ix[2::3]):
        for i,j in [(a,b),(b,c),(c,a)]:
            if pts[i][axis] == plane and pts[j][axis] == plane:
                edges.add(tuple(sorted((pts[i],pts[j]))))  # includes signed normal components
    return edges


def png_rgb(path):
    src = path.read_bytes()
    assert src[:8] == b'\x89PNG\r\n\x1a\n'
    at, packed = 8, bytearray()
    while at < len(src):
        n, kind = struct.unpack_from('>I4s', src, at)
        block = src[at + 8:at + 8 + n]
        assert zlib.crc32(kind + block) == struct.unpack_from('>I', src, at + 8 + n)[0]
        if kind == b'IHDR':
            W,H,depth,color,comp,filt,interlace=struct.unpack('>IIBBBBB',block)
            assert (depth,color,comp,filt,interlace)==(8,2,0,0,0) and W<=4096 and H<=2160
        elif kind == b'IDAT':
            packed.extend(block)
        at += n + 12
    stream = zlib.decompress(packed); step = W * 3
    assert len(stream) == (step + 1) * H
    prior, rgb = bytearray(step), bytearray()
    for y in range(H):
        at = y * (step + 1); flt = stream[at]; cur = bytearray()
        assert 0 <= flt <= 4
        for i, datum in enumerate(stream[at + 1:at + 1 + step]):
            a = cur[i - 3] if i >= 3 else 0; b = prior[i]; c = prior[i - 3] if i >= 3 else 0
            if flt == 4:
                dist = [abs(b-c), abs(a-c), abs(a+b-2*c)]
                delta = (a, b, c)[dist.index(min(dist))]
            else:
                delta = (0, a, b, (a+b)//2)[flt]
            cur.append((datum + delta) & 255)
        rgb.extend(cur); prior = cur
    return bytes(rgb)



def b64(b):
    return base64.b64encode(b).decode("ascii")


def scene(meta, records, ids):
    objects = []
    for i in ids:
        (x,z,_), pp = parts(records[i][0])
        for (role,mat),(pn,ix) in zip([
            ("land",meta["land"]),
            ("river",{"base_color":[0.025,0.22,0.32],"roughness":0.19,"metallic":0}),
            ("lake",{"base_color":[0.035,0.31,0.37],"roughness":0.14,"metallic":0})
        ], pp):
            if not ix:
                continue
            geom = {"kind":"mesh_compact","positions":b64(b''.join(struct.pack("<3f",*p[:3]) for p in pn)),
                    "normals":b64(b''.join(struct.pack("<3f",*p[3:]) for p in pn)),
                    "indices":"u16le:"+b64(struct.pack("<"+"H"*len(ix),*ix))}
            objects.append({"id":f"{role}_{x}_{z}","position":[0,0,0],"geometry":geom,"material":mat})
    return {"version":1,"camera":meta["camera"],"light":meta["light"],"objects":objects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary",type=Path);parser.add_argument("new_dir",type=Path)
    parser.add_argument("--baseline",type=Path)
    a=parser.parse_args(); binary=a.binary.resolve(strict=True); base=a.baseline.resolve(strict=True) if a.baseline else binary
    root=a.new_dir.resolve();root.mkdir()
    def run(args,exe=binary,ok=True):
        p=sp.run([str(exe),*map(str,args)],cwd=root,capture_output=True,timeout=240)
        assert (p.returncode==0)==ok,(args,p.stdout[-1200:],p.stderr[-1200:])
        return json.loads(p.stdout if ok else p.stderr)
    origin=[-45.5,17.25];cell=.75; side=81
    def coord(x,z):
        return [origin[0]+x*cell,origin[1]+z*cell]
    center=coord(38,38)
    camera={"eye":[center[0]+.5,19,center[1]+13],"target":[center[0],1.6,center[1]],"fov_y_deg":49}
    def field(notch):
        heights=[]
        for z in range(side):
            for x in range(side):
                h=1.2+0.013*(80-z)+0.01*abs(x-38)
                if 34<=x<=42 and 34<=z<=42:
                    h=6 if x in (34,42) or z in (34,42) else 0.6
                    if x==38 and z==42: h=notch
                heights.append(h)
        return {"version":1,"intervals":80,"origin_xz":origin,"cell_m":cell,"heights":heights,"river_cells":7,"cache_kib":128,"camera":camera}
    def build(name,notch):
        p=root/(name+".json");p.write_text(json.dumps(field(notch)))
        result=run(["asset-project","build-world","--heightfield",p.name,"--out",name+".rzworld"])
        p.rename(root/(name+"-withheld"))
        return result,read_pack(root/(name+".rzworld"))
    info,(meta,pages)=build("watershed",3.)
    _,(_,raised)=build("raised",4.)
    assert info["river_triangles"]>0 and info["lake_triangles"]>0
    data={parts(row[0])[0]:parts(row[0])[1] for row in pages[1:]}
    def levels(catalog):
        # The basin center and its neighbors are flat at the physical spill, not at bed height.
        levels=set()
        for row in catalog[1:]:
            (x,z,low), pp=parts(row[0])
            if not low and (x,z)==(4,4):
                levels |= {p[1] for p in pp[2][0] if abs(p[0]-center[0])<2*cell and abs(p[2]-center[1])<2*cell}
        return levels
    assert levels(pages)=={3.} and levels(raised)=={4.}
    seams=0
    for z in range(10):
        for x in range(10):
            for axis, nx, nz in ((0,x+1,z),(2,x,z+1)):
                if nx>=10 or nz>=10:continue
                plane=coord(nx*8,nz*8)[axis//2]
                for l in (0,1):
                    for r in (0,1):
                        left=boundary(data[x,z,l][0],axis,plane)
                        right=boundary(data[nx,nz,r][0],axis,plane)
                        assert len(left)==8 and left==right,(x,z,nx,nz,axis,l,r)
                        seams+=1
    # In a dry, translated catchment the low LOD reduces real indexed triangles.
    flat=field(3);flat.update(heights=[2.]*(side*side),river_cells=20)
    (root/"flat.json").write_text(json.dumps(flat))
    f=run(["asset-project","build-world","--heightfield","flat.json","--out","flat.rzworld"])
    assert f["lake_triangles"]==f["river_triangles"]==0
    # Sheet flow on a uniformly tilted plane has no converging channel heads.
    planar={**flat,"river_cells":5,"heights":[12.-(i//side)*0.08 for i in range(side*side)]}
    (root/"parallel.json").write_text(json.dumps(planar))
    plane=run(["asset-project","build-world","--heightfield","parallel.json","--out","parallel.rzworld"])
    assert plane["lake_triangles"]==plane["river_triangles"]==0
    _,flat_pages=read_pack(root/"flat.rzworld")
    hi=len(parts(flat_pages[1][0])[1][0][1])//3
    lo=len(parts(flat_pages[2][0])[1][0][1])//3
    assert 0<lo<hi
    ps=[coord(*p) for p in ((38,38),(39,38),(64,65),(6,5),(6.1,5),(18,73),(75,17),(38,38))]
    args=["asset-project","stream-world","--store","watershed.rzworld"]
    for x,z in ps: args+=["--at",f"{x},{z}"]
    r=run(args);steps=r["frames"]
    assert steps[0]["pages"]==steps[-1]["pages"] and steps[0]["visible_chunks"]>1
    assert steps[0]["high"] and steps[0]["low"] and steps[-1]["evictions"]>0
    assert steps[4]["cache_hits"]>0 and r["cache_budget_bytes"]==128*1024
    assert steps[0]["source_payload_bytes_read"]<info["file_bytes"]
    assert all(f["retained_payload_bytes"]<=r["cache_budget_bytes"] and f["active_mesh_bytes"]>0 for f in steps)
    # Ordinary native R147 renderer is an independent composition oracle.
    ref=scene(meta,pages,steps[0]["pages"])
    def dump(name, v): (root/name).write_text(json.dumps(v,separators=(",",":")))
    dump("reference.json",ref)
    for project,png,exe in [("watershed.rzworld","world.png",binary),("reference.json","ordinary.png",base)]:
        run(["render","--scene",project,"--width",256,"--height",144,"--out",png],exe)
    wp=(root/"world.png").read_bytes()
    assert wp==(root/"ordinary.png").read_bytes()
    wet_rgb=png_rgb(root/"world.png");changed_rgb={}
    for role in ["lake","river"]:
        dry={**ref,"objects":[o for o in ref["objects"] if not o["id"].startswith(role+"_")]}
        dump(role+"-absent.json",dry)
        run(["render","--scene",role+"-absent.json","--width",256,"--height",144,"--out",role+"-absent.png"],base)
        dry_rgb=png_rgb(root/(role+"-absent.png"))
        changed_rgb[role]=sum(wet_rgb[k:k+3]!=dry_rgb[k:k+3] for k in range(0,len(dry_rgb),3))
        assert changed_rgb[role]>0,role+" not visible"
    # Failing a distant payload cannot contaminate an otherwise valid window.
    damaged=bytearray((root/"watershed.rzworld").read_bytes())
    far=next(p for p in steps[2]["pages"] if p not in steps[0]["pages"])
    damaged[pages[far][1]+27]^=17
    (root/"damaged.rzworld").write_bytes(damaged)
    run(["render","--scene","damaged.rzworld","--width",256,"--height",144,"--out","undamaged.png"])
    assert wp==(root/"undamaged.png").read_bytes()
    fail=run(["asset-project","stream-world","--store","damaged.rzworld","--at",",".join(map(str,ps[2]))],ok=False)
    assert "checksum" in str(fail).lower()
    run(["render","--scene","watershed.rzworld","--asset-page","0","--out","invalid.png"],ok=False)
    assert not (root/"invalid.png").exists()
    print(json.dumps({"ok":True,"seam_pairs":seams,"samples_per_seam":9,"ground_triangles_flat_high_low":[hi,lo],"parallel_sheet_river_triangles":0,
        "basin_surface_y":[3,4],"river_triangles":info["river_triangles"],"lake_triangles":info["lake_triangles"],
        "world_bytes":info["file_bytes"],"home_payload_read_bytes":steps[0]["source_payload_bytes_read"],
        "visible_chunks":[f["visible_chunks"] for f in steps],"last_evictions":steps[-1]["evictions"],
        "resident_payload_peak_at_reports":max(f["retained_payload_bytes"] for f in steps),
        "decoded_geometry_peak_at_reports":max(f["decoded_geometry_bytes"] for f in steps),
        "generated_mesh_peak_at_reports":max(f["active_mesh_bytes"] for f in steps),
        "removed_role_changed_rgb_pixels":changed_rgb,
        "cpu_png_sha256":hashlib.sha256(wp).hexdigest(),"distant_corruption":"isolated_then_refused"},indent=2))


if __name__=="__main__":
    main()
