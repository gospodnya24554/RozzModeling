#!/usr/bin/env python3
"""Actual CLI RED/green: strict normalized GLB COLOR_0 vs an independent FLOAT reference."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile

import verify_static_vertex_colors as legacy

R137 = "3b976b3bf22d1e29ee60a78900c0d0ce96aa713c097851bbdcd232c16d194348"
FLAG = legacy.FLAG
SIDES = "--preserve-double-sided"
ARRAY = 34962
INDEX = 34963
FLOAT = 5126
U8, U16 = 5121, 5123


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def codes(comp):
    return [(0, 1, 255), (127, 128, 254), (17, 253, 37), (139, 43, 199), (67, 87, 111)] if comp == U8 else [
        (0, 1, 65535), (32767, 32768, 65534), (19, 65401, 257),
        (2541, 39281, 65343), (63255, 513, 21913),
    ]


def panel():
    return legacy.POSITIONS, legacy.NORMALS, legacy.INDICES


def grid(w, h):
    p = [(x/256, y/256, 0.) for y in range(h) for x in range(w)]
    n = [(0., 0., 1.)] * len(p)
    i = []
    for y in range(h-1):
        for x in range(w-1):
            k = y*w+x
            i += [k, k+1, k+w+1, k, k+w+1, k+w]
    return p, n, i


def form(data, comp, *, alpha=False, stride=None, offset=0, shared=False, sides=False, geo=None):
    """Build fresh glTF wire; padding is poison except final GLB chunk alignment."""
    p, n, i = panel() if geo is None else geo
    assert len(p) == len(n) == len(data)
    views, accs, body = [], [], bytearray()
    cc = {U8: "B", U16: "H", FLOAT: "f"}[comp]
    cols = 4 if alpha else 3
    cfmt = "<" + str(cols) + cc
    maximum = {U8: 255, U16: 65535, FLOAT: 1.0}[comp]
    colors = [struct.pack(cfmt, *row, *([maximum] if alpha else [])) for row in data]

    def view(payload, target, step=None):
        body.extend(b"\xda" * (-len(body) % 4))
        v = dict(buffer=0, byteLength=len(payload), byteOffset=len(body), target=target)
        if step is not None:
            v["byteStride"] = step
        views.append(v)
        body.extend(payload)
        return len(views)-1

    def accessor(v, component, count, shape, at=0, normalized=False):
        a = dict(bufferView=v, count=count, componentType=component, type=shape)
        if at:
            a["byteOffset"] = at
        if normalized:
            a["normalized"] = True
        accs.append(a)
        return len(accs)-1

    ps = [struct.pack("<3f", *row) for row in p]
    ns = [struct.pack("<3f", *row) for row in n]
    width = struct.calcsize(cfmt)
    step = stride or width
    if shared:
        assert offset >= 24
        packed = bytearray(b"\xa7" * (step*(len(data)-1) + offset+width))
        for j, (pp, nn, cc) in enumerate(zip(ps, ns, colors, strict=True)):
            at = j*step
            packed[at:at+12] = pp
            packed[at+12:at+24] = nn
            packed[at+offset:at+offset+width] = cc
        pv = nv = cv = view(packed, ARRAY, stride)
        pn, nn = accessor(pv,FLOAT,len(p),"VEC3"), accessor(nv,FLOAT,len(n),"VEC3",12)
    else:
        pn = accessor(view(b"".join(ps),ARRAY),FLOAT,len(p),"VEC3")
        nn = accessor(view(b"".join(ns),ARRAY),FLOAT,len(n),"VEC3")
        packed = bytearray(b"\xa7" * (offset + step*(len(data)-1) + width))
        for j, cc in enumerate(colors):
            at = offset+j*step
            packed[at:at+width] = cc
        cv = view(packed, ARRAY, stride)
    cn = accessor(cv, comp, len(data), "VEC4" if alpha else "VEC3", offset, comp!=FLOAT)
    accs[pn].update(min=list(map(min, zip(*p))), max=list(map(max, zip(*p))))
    ix = accessor(view(struct.pack(f"<{len(i)}H", *i), INDEX), U16, len(i), "SCALAR")
    m = dict(pbrMetallicRoughness=dict(baseColorFactor=[.75,.625,.5,1.],
                                        roughnessFactor=.5,metallicFactor=.25))
    if sides:
        m["doubleSided"] = True
    payload = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0,name="unorm-panel")], meshes=[dict(primitives=[
            dict(attributes=dict(POSITION=pn,NORMAL=nn,COLOR_0=cn),indices=ix,material=0,mode=4)])],
        materials=[m], buffers=[dict(byteLength=len(body))], bufferViews=views, accessors=accs)
    return payload, body


def encoded(comp, config, rows, geo):
    return legacy.write_glb(*form(rows, comp, geo=geo, **config))


def ref_rows(rows, comp):
    maximum = {U8:255, U16:65535}[comp]
    # Fill FLOAT wire from independently evaluated scalar ratios; struct.pack
    # rounds binary64 to binary32, with no sRGB transform or reciprocal multiply.
    return [[x/maximum for x in row] for row in rows]


def fixture_set():
    for name, comp, config in [
        ("u8-rgb-offset-stride4", U8, dict(stride=4,offset=4)),
        ("u8-rgba-tight", U8, dict(alpha=True)),
        ("u8-rgba-max-stride", U8, dict(alpha=True,stride=252,offset=248)),
        ("u16-rgb-interleaved-pni", U16, dict(stride=32,offset=24,shared=True)),
        ("u16-rgba-tight-offset", U16, dict(alpha=True,offset=4)),
        ("u16-rgba-double-sided", U16, dict(alpha=True,stride=16,offset=4,sides=True)),
    ]:
        yield name, comp, config, codes(comp), None
    geo = grid(256,128)
    # All 65,536 U16 values pass through real import, native save and export.
    rows = [tuple((3*j+k)%65536 for k in range(3)) for j in range(len(geo[0]))]
    yield "u16-full-code-range", U16, dict(stride=8), rows, geo
    geo = grid(10,9)
    rows = [tuple((3*j+k)%256 for k in range(3)) for j in range(len(geo[0]))]
    yield "u8-full-code-range", U8, dict(alpha=True), rows, geo


def color_meta(d):
    p = d["meshes"][0]["primitives"][0]
    a = d["accessors"][p["attributes"]["COLOR_0"]]
    return p, a, d["bufferViews"][a["bufferView"]]


def guard_fixtures():
    def case(name, comp, cfg, mutate, code, path):
        d,b = form(codes(comp),comp,**cfg)
        p,a,v = color_meta(d)
        mutate(d,b,p,a,v)
        return name,legacy.write_glb(d,b),code,path

    for comp,ctype in [(U8,"u8"),(U16,"u16")]:
        cfg = dict(alpha=True)
        for label, alpha in [("almost", {U8:254,U16:65534}[comp]), ("zero",0)]:
            def bad_alpha(d,b,p,a,v):
                width = {U8:1,U16:2}[comp]
                at = v["byteOffset"] + (a["count"]-1)*width*4 + 3*width
                b[at:at+width] = alpha.to_bytes(width,"little")
            yield case(f"{ctype}-alpha-{label}",comp,cfg,bad_alpha,"invalid_vertex_color","COLOR_0")
        yield case(f"{ctype}-not-normalized",comp,cfg,lambda d,b,p,a,v:a.pop("normalized"),
                   "unsupported_vertex_color","COLOR_0")
        yield case(f"{ctype}-rgb-unaligned-tight",comp,{},lambda *args:None,"invalid_glb","COLOR_0")

    cfg = dict(alpha=True,stride=16,offset=4)
    for name, mutate, code, path in [
        ("signed-byte",lambda d,b,p,a,v:a.update(componentType=5120),"unsupported_vertex_color","COLOR_0"),
        ("signed-short",lambda d,b,p,a,v:a.update(componentType=5122),"unsupported_vertex_color","COLOR_0"),
        ("normalized-uint",lambda d,b,p,a,v:a.update(componentType=5125),"unsupported_vertex_color","COLOR_0"),
        ("shape-vec2",lambda d,b,p,a,v:a.update(type="VEC2"),"unsupported_vertex_color","COLOR_0"),
        ("sparse",lambda d,b,p,a,v:a.update(sparse=dict(count=1)),"unsupported_glb","accessors.sparse"),
        ("view-oob",lambda d,b,p,a,v:a.update(bufferView=len(d["bufferViews"])),"invalid_glb","COLOR_0"),
        ("view-missing",lambda d,b,p,a,v:a.pop("bufferView"),"invalid_glb","COLOR_0"),
        ("view-component-offset",lambda d,b,p,a,v:v.update(byteOffset=v["byteOffset"]+1),"invalid_glb","COLOR_0"),
        ("relative-accessor-offset",lambda d,b,p,a,v:a.update(byteOffset=2),"invalid_glb","COLOR_0"),
        ("overflow-accessor-offset",lambda d,b,p,a,v:a.update(byteOffset=(1<<32)-4),"invalid_glb","COLOR_0"),
        ("too-short-view",lambda d,b,p,a,v:v.update(byteLength=v["byteLength"]-1),"invalid_glb","COLOR_0"),
        ("buffer-view-exceeds-bin",lambda d,b,p,a,v:v.update(byteLength=len(b)),"invalid_glb","bufferViews"),
        ("stride-too-narrow",lambda d,b,p,a,v:v.update(byteStride=4),"invalid_glb","COLOR_0"),
        ("stride-misaligned",lambda d,b,p,a,v:v.update(byteStride=14),"invalid_glb","bufferViews"),
        ("stride-over-maximum",lambda d,b,p,a,v:v.update(byteStride=256),"invalid_glb","bufferViews"),
        ("wrong-target",lambda d,b,p,a,v:v.update(target=INDEX),"invalid_glb","COLOR_0"),
        ("empty-color",lambda d,b,p,a,v:a.update(count=0),"invalid_glb","COLOR_0"),
        ("row-count",lambda d,b,p,a,v:a.update(count=4),"invalid_vertex_color","COLOR_0"),
        ("extra-color-role",lambda d,b,p,a,v:p["attributes"].update(COLOR_1=p["attributes"]["COLOR_0"]),
            "unsupported_vertex_color","attributes"),
        ("blend-material",lambda d,b,p,a,v:d["materials"][0].update(alphaMode="BLEND"),
            "unsupported_vertex_color","material"),
        ("unflagged-sides",lambda d,b,p,a,v:d["materials"][0].update(doubleSided=True),
            "unsupported_vertex_color","material"),
    ]:
        yield case(name,U16,cfg,mutate,code,path)

    def ambiguous_view(d,b,p,a,v):
        # Both accessors fit individually. Their shared view still needs a
        # byteStride under core glTF's per-vertex buffer layout rules.
        na = d["accessors"][p["attributes"]["NORMAL"]]
        nv = d["bufferViews"][na["bufferView"]]
        nv["byteLength"] = v["byteOffset"] + v["byteLength"] - nv["byteOffset"]
        a.update(bufferView=na["bufferView"],byteOffset=v["byteOffset"]-nv["byteOffset"])
    yield case("shared-unstrided",U8,dict(alpha=True),ambiguous_view,"invalid_glb","COLOR_0")
    for target in ("POSITION","NORMAL"):
        def replace_role(d,b,p,a,v):
            d["accessors"][p["attributes"][target]].update(componentType=U16,normalized=True)
        yield case(f"integer-{target.lower()}-still-unsupported",U16,cfg,replace_role,
                   "unsupported_glb","attributes")
    for label, alpha, normal in [("float-vec4",True,False),("float-normalized",False,True)]:
        yield case(label,FLOAT,dict(alpha=alpha),lambda d,b,p,a,v:a.update(normalized=normal),
                   "unsupported_vertex_color","COLOR_0")
    geo=grid(257,128)
    wire=encoded(U16,dict(stride=8),[(1,32768,65534)]*len(geo[0]),geo)
    yield "normalized-color-row-budget",wire,"vertex_color_budget","COLOR_0"


def refusal(exe, asset, dst, code, path=None, flags=(FLAG,)):
    raw = legacy.run(exe,["import","--asset",asset,*flags,"--out",dst],failure={code})
    assert not dst.exists() and (path is None or raw["error"]["path"]==path),raw
    return raw["error"]


def import_ok(exe, asset, dst, flags, expected_rows):
    raw = legacy.run(exe,["import","--asset",asset,*flags,"--out",dst])
    assert raw["scope"] == ("static_double_sided" if SIDES in flags else "static_vertex_rgb"),raw
    assert raw["vertex_color_rows"] == expected_rows and not raw["import"]["warnings"],raw
    return raw["import"]


def exports(exe, src, directory, label, expected, render, text=True):
    glb = directory/(label+".glb")
    legacy.run(exe,["inspect","--scene",src])
    legacy.run(exe,["export","--scene",src,"--out",glb])
    assert legacy.row_data(*legacy.read_glb(glb.read_bytes())) == expected
    out = dict(glb=digest(glb.read_bytes()),pni=[
        [digest(o["POSITION"]),digest(o["NORMAL"]),digest(struct.pack(f'<{len(o["INDICES"])}I',*o["INDICES"]))]
        for o in expected], rgb=[digest(o["COLOR_0"]) for o in expected])
    if text:
        gltf = directory/(label+".gltf")
        legacy.run(exe,["export","--scene",src,"--out",gltf])
        out["gltf"] = digest(gltf.read_bytes())
    if render:
        fixed = directory/(label+".fixed.scene.json")
        doc = json.loads(src.read_bytes());doc["camera"],doc["light"] = legacy.CAMERA,legacy.LIGHT
        fixed.write_bytes(legacy.compact(doc))
        image = directory/(label+".png")
        legacy.run(exe,["render","--scene",fixed,"--backend","cpu","--width",legacy.DIM[0],
                        "--height",legacy.DIM[1],"--out",image])
        out["png"] = digest(image.read_bytes())
        out["decoded_rgb8"] = digest(legacy.rgb_png(image))
    return out


def prove(baseline, candidate, directory):
    report = {"baseline":digest(baseline.read_bytes()),"candidate":digest(candidate.read_bytes()) if candidate else None,
              "native":[],"legacy":{},"refusals":{}}
    cold = directory/"cold without original GLBs";cold.mkdir()
    for name,comp,cfg,rows,geo in fixture_set():
        side_flags = [FLAG,SIDES] if cfg.get("sides") else [FLAG]
        a = directory/"integer.glb"; iwire = encoded(comp,cfg,rows,geo);a.write_bytes(iwire)
        ref = directory/"oracle.glb"
        fw = encoded(FLOAT,dict(sides=cfg.get("sides",False)),ref_rows(rows,comp),geo)
        ref.write_bytes(fw); expected = legacy.row_data(*legacy.read_glb(fw))
        red = refusal(baseline,a,directory/"old-absent.scene.json",
                      "unsupported_double_sided" if SIDES in side_flags else "unsupported_vertex_color",
                      "COLOR_0",side_flags)
        assert a.read_bytes()==iwire
        pre = directory/"old-float.scene.json"
        stats = import_ok(baseline,ref,pre,side_flags,len(rows))
        legacy.geometry_native(pre,expected)
        f = cold/(name+"-reference.scene.json");pre.rename(f)
        native = dict(case=name,integer_asset=digest(iwire),float_asset=digest(fw),baseline_red=red,
                      rows=len(rows),triangles=stats["triangles"],float_project=digest(f.read_bytes()))
        if candidate:
            inp = directory/"new-u.scene.json"
            assert import_ok(candidate,a,inp,side_flags,len(rows))==stats
            legacy.geometry_native(inp,expected)
            assert inp.read_bytes()==f.read_bytes() and a.read_bytes()==iwire
            float_dst = directory/(name+"-new-f.scene.json")
            assert import_ok(candidate,ref,float_dst,side_flags,len(rows))==stats
            assert float_dst.read_bytes()==f.read_bytes()
            # Fixed destination sentinel may not be changed, even on a valid input.
            old = inp.read_bytes()
            legacy.run(candidate,["import","--asset",a,*side_flags,"--out",inp],failure={"output_conflict"})
            assert inp.read_bytes()==old and a.read_bytes()==iwire
            c = cold/(name+"-normalized.scene.json");inp.rename(c)
        a.unlink();ref.unlink()
        native["baseline_exact"] = exports(baseline,f,cold,name+"-ref",expected,geo is None,text=geo is None)
        if candidate:
            exact = exports(candidate,c,cold,name+"-candidate",expected,geo is None,text=geo is None)
            assert exact == native["baseline_exact"],(name,exact,native)
        report["native"].append(native)
    if candidate:
        for name,blob,code,path in guard_fixtures():
            a = directory/(name+".glb");a.write_bytes(blob)
            report["refusals"][name] = refusal(candidate,a,directory/"bad-absent.scene.json",code,path)
            assert a.read_bytes()==blob
    for name,wire in [("float-precision",legacy.write_glb(*legacy.source_raw("precision"))),
                      ("float-plain",legacy.glb("plain")),
                      ("integer-unflagged",encoded(U16,dict(alpha=True),codes(U16),None))]:
        a=directory/(name+".glb");a.write_bytes(wire)
        preserve = name=="float-precision"
        flags = [FLAG] if preserve else []
        prev = None
        for tag,exe in [("old",baseline)]+([("new",candidate)] if candidate else []):
            dest = directory/(name+"-"+tag+".scene.json")
            raw = legacy.run(exe,["import","--asset",a,*flags,"--out",dest])
            x = dict(receipt=raw["import"],project=digest(dest.read_bytes()))
            if preserve:
                expected=legacy.row_data(*legacy.read_glb(wire))
                legacy.geometry_native(dest,expected)
                x["exact_exports"]=exports(exe,dest,directory,"legacy-precision-"+tag,expected,True)
            if prev:
                assert x==prev,(name,x,prev)
            prev=x
        report["legacy"][name]=prev
    if candidate:
        for comp in (U8,U16):
            rows=codes(comp)
            linear=ref_rows(rows,comp)
            dark=[[(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4) for v in row] for row in linear]
            a = directory/f"{comp}-incorrect-srgb.glb"; a.write_bytes(encoded(FLOAT,{},dark,None))
            dest=directory/f"{comp}-incorrect-srgb.scene.json"
            import_ok(baseline,a,dest,[FLAG],len(rows))
            model = json.loads(dest.read_bytes());model["camera"],model["light"] = legacy.CAMERA,legacy.LIGHT
            dest.write_bytes(legacy.compact(model))
            png = directory/f"{comp}-wrong-gamma.png"
            legacy.run(baseline,["render","--scene",dest,"--backend","cpu","--width",legacy.DIM[0],
                                 "--height",legacy.DIM[1],"--out",png])
            normal = legacy.rgb_png(cold/("u8-rgba-tight-candidate.png" if comp==U8
                                          else "u16-rgba-tight-offset-candidate.png"))
            wrong = legacy.rgb_png(png)
            diff=sum(a!=b for a,b in zip(struct.iter_unpack("BBB",normal),struct.iter_unpack("BBB",wrong),strict=True))
            assert diff>256,diff
            report["legacy"][f"{comp}-incorrect-srgb_changed_pixels"]=diff
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--baseline-sha256", default=R137)
    parser.add_argument("--candidate", type=Path, help="Omit to freeze old real RED and independent FLOAT controls")
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--out",required=True,type=Path,help="Fresh JSON proof; artifacts are locally temporary")
    a=parser.parse_args()
    base=a.baseline.resolve(strict=True)
    assert digest(base.read_bytes())==a.baseline_sha256
    cand=a.candidate.resolve(strict=True) if a.candidate else None
    if cand:
        assert a.candidate_sha256 and digest(cand.read_bytes())==a.candidate_sha256!=a.baseline_sha256
    with tempfile.TemporaryDirectory(prefix="rozz-glb-color-proof-") as tmp:
        report=prove(base,cand,Path(tmp))
    with a.out.open("x",encoding="utf-8",newline="\n") as out:
        out.write(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("actual normalized COLOR_0 gates:",len(report["native"]),"old/legacy",len(report["legacy"]),
          "new typed refusals",len(report["refusals"]),"candidate",report["candidate"])


if __name__=="__main__":
    main()
