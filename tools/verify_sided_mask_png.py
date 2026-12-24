#!/usr/bin/env python3
"""Real static double-sided MASK GLB, CPU camera and geometric shadow controls."""
import argparse
import base64
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import zlib

from reference_scene_png import decoded_reference_rgb
from verify_compact_uv_import import chunk, error, good, render, run
from verify_external_skin_pose import Builder, bits, native_indices, native_rows, write_glb
from verify_sided_base_png import patched_number, sized_png
from verify_stock_top_textured import Glb

if not __debug__:
    raise RuntimeError("run without Python optimization")

FROZEN = "3e1e1c3bc2a2cfb3e322e03694b5503307ed60a523112e76cc24718093fb7e6d"
FLAG = "--preserve-double-sided"
VERTEX_COLOR = "--preserve-vertex-colors"
SIZE = 161
CENTER = ((-.5, .5), (.5, .5), (-.5, -.5), (.5, -.5))
ALPHA = (255, 254, 0, 128)
BASE = (.8125, .125, .0625)
ROUGH, METAL = .5625, .125
P = [(-1., -1., 0.), (1., -1., 0.), (1., 1., 0.), (-1., 1., 0.)]
N = [(-0., 0., 1.)] * 4
UV = [(-0., 1.), (1., 1.), (1., 0.), (0., 0.)]
I = [2,0,1,3,0,2]
DEFAULT = object()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def compact(doc):
    return json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()


def mask_png(alphas=ALPHA, rgb=((255,255,255),)*4, *, key=False):
    a = bytearray()
    for y in range(2):
        a.append(0)
        for x in range(2):
            i = 2*y+x
            a.extend(rgb[i])
            if alphas is not None:
                a.append(alphas[i])
    head = struct.pack(">IIBBBBB", 2, 2, 8, 2 if alphas is None else 6, 0, 0, 0)
    assert not key or alphas is None
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR",head) + chunk(b"sRGB",b"\0")
            + (chunk(b"tRNS",struct.pack(">3H",*rgb[0])) if key else b"")
            + chunk(b"IDAT",zlib.compress(a)) + chunk(b"IEND",b""))


def asset(path, *, factor=.5, cutoff=.5, sided=True, image=None, uv=UV, mode="MASK"):
    b = Builder()
    p = b.rows(P, "VEC3", target=34962, bounds=True)
    n = b.rows(N, "VEC3", target=34962)
    st = b.rows(uv, "VEC2", target=34962)
    ix = b.rows([(x,) for x in I], "SCALAR", 5123, 34963)
    t = b.store(mask_png() if image is None else image)
    material = {"alphaMode":mode, "doubleSided":sided, "pbrMetallicRoughness":{
        "baseColorFactor":[*BASE,factor], "roughnessFactor":ROUGH, "metallicFactor":METAL,
        "baseColorTexture":{"index":0,"texCoord":0},
    }}
    if cutoff is not DEFAULT:
        material["alphaCutoff"] = cutoff
    b.write({"asset":{"version":"2.0","generator":"independent aperture stencil"}, "scene":0,
             "scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"name":"aperture-stencil"}],
             "meshes":[{"primitives":[{"attributes":{"POSITION":p,"NORMAL":n,"TEXCOORD_0":st},
                                       "indices":ix,"material":0,"mode":4}]}],
             "materials":[material], "images":[{"bufferView":t,"mimeType":"image/png"}],
             "textures":[{"source":0,"sampler":0}],
             "samplers":[{"minFilter":9728,"magFilter":9728,"wrapS":10497,"wrapT":10497}]},path)


def load_asset(engine, src, dst, *flags):
    return run(engine,"import","--asset",src,*flags,"--out",dst)


def f32(n):
    return struct.unpack("<f",struct.pack("<f",n))[0]


def bits_kept(alphas, factor, cutoff):
    cutoff = .5 if cutoff is DEFAULT else cutoff
    return tuple(f32(f32(a/255)*f32(factor)) >= f32(cutoff)
                 for a in ((255,)*4 if alphas is None else alphas))


def camera(sign):
    return {"eye":[0.,0.,6.*sign],"target":[0.,0.,0.],"fov_y_deg":48.}


def light(sign):
    return {"direction":[2.5,0.,1.*sign],"color":[1.,1.,1.],"intensity":4.}


def quad(id_, box, z, direction, base=BASE, rough=ROUGH, metal=METAL):
    x0,y0,x1,y1=box
    return {"id":id_,"position":[0.,0.,0.],
            "geometry":{"kind":"mesh","positions":[[x0,y0,z],[x1,y0,z],[x1,y1,z],[x0,y1,z]],
                        "normals":[[0.,0.,direction]]*4,"indices":I},
            "material":{"base_color":base,"roughness":rough,"metallic":metal}}


def receiver(sign):
    return quad("sunlight-receiver",[-4.,-2.5,4.,2.5],-.8*sign,float(sign),(.23,.24,.26),.8,0.)


def physical(sign, bits):
    """Reference with no alpha code path: hole regions don't have geometry."""
    objects=[receiver(sign)]
    for i,((x,y),keep) in enumerate(zip(CENTER,bits,strict=True)):
        if keep:
            objects.append(quad("real-piece-"+str(i), [x-.5,y-.5,x+.5,y+.5],0.,float(sign)))
    return {"version":1,"camera":camera(sign),"light":light(sign),"objects":objects}


def manual(sign, *, flip=None, factor=.5, cutoff=.5, image=None, sided=False, uv=UV):
    """Hand-authored same mesh, with the analytical sign of the desired normal."""
    front = quad("manual-stencil", [-1.,-1.,1.,1.],0.,float(sign if flip is None else flip))
    front["geometry"]["uv"]=uv
    front["base_color_texture"]={"image":0,"alpha_factor":factor,
                                 "alpha_cutoff":.5 if cutoff is DEFAULT else cutoff}
    if sided:
        front["double_sided"]=True
    src = mask_png() if image is None else image
    return {"version":1,"camera":camera(sign),"light":light(sign),"objects":[receiver(sign),front],
            "images":[base64.b64encode(src).decode()]}


def plot(engine, work, name, doc):
    s,p = work/(name+".scene.json"),work/(name+".png")
    s.write_bytes(compact(doc))
    render(engine,s,p,(SIZE,SIZE))
    _,pixels,_ = decoded_reference_rgb(p.read_bytes(),SIZE,SIZE)
    return pixels


def probes(pixels, sign):
    samples=[]
    for shadow in (False,True):
        for x,y in CENTER:
            # Receiver plane is .8 farther from camera. The light is
            # 2.5:1 oblique, so shadows move 2m left in world coordinates;
            # those probes are outside the caster's visible square.
            if shadow:
                x -= 2.
            distance = 6.8 if shadow else 6.
            half = distance * math.tan(math.radians(24.))
            col = round(SIZE/2*(1+x*sign/half)-.5)
            row = round(SIZE/2*(1-y/half)-.5)
            off=3*(row*SIZE+col)
            samples.append(tuple(pixels[off:off+3]))
    return samples


def cdiff(a,b):
    return max(abs(x-y) for x,y in zip(a,b,strict=True))


def frozen(engine, work):
    src,old=work/"two sided MASK authored.glb",work/"legacy one sided MASK.glb"
    asset(src)
    asset(old,sided=False)
    initial=src.read_bytes()
    prior,absent=work/"prior.scene.json",work/"never.scene.json"
    sentinel=b"previous native work must not be modified"
    prior.write_bytes(sentinel)
    start=set(work.iterdir())
    refused={}
    for label,flags,code,path in (("default",(),"unsupported_texture","textures"),
                                  ("explicit",(FLAG,),"unsupported_double_sided","material")):
        refused[label]=[error(load_asset(engine,src,out,*flags),code,path) for out in (absent,prior)]
    assert src.read_bytes()==initial and prior.read_bytes()==sentinel
    assert not absent.exists() and set(work.iterdir())==start
    legacy=work/"legacy successful native.scene.json"
    receipt=good(load_asset(engine,old,legacy))["import"]
    assert (receipt["vertices"],receipt["triangles"])==(4,2) and receipt["warnings"]==[]
    native_src=work/"direct native red.scene.json"
    native_src.write_bytes(compact(manual(+1,sided=True)))
    no=work/"native rendering must not appear.png"
    example=error(run(engine,"render","--scene",native_src,"--backend","cpu","--out",no),
                  "unsupported_double_sided","objects[1]")
    assert not no.exists()

    expected=bits_kept(ALPHA,.5,.5)
    assert expected==(True,False,False,False), expected
    frames={}
    for sign, side in ((1,"front"),(-1,"back")):
        full=probes(plot(engine,work,side+" fully solid physical",physical(sign,[True]*4)),sign)
        open_=probes(plot(engine,work,side+" fully open physical",physical(sign,[False]*4)),sign)
        mask=plot(engine,work,side+" exact preflipped single-sided mask",manual(sign))
        true_geometry=probes(plot(engine,work,side+" hand cut pieces",physical(sign,expected)),sign)
        signals=[cdiff(a,b) for a,b in zip(full,open_,strict=True)]
        assert min(signals)>12, (side,signals)
        assert all(cdiff(q,a if keep else b)<=1 for q,a,b,keep in
                   zip(true_geometry,full,open_,expected*2,strict=True)), (side,true_geometry,full,open_)
        assert probes(mask,sign)==true_geometry, (side,probes(mask,sign),true_geometry)
        wrong=plot(engine,work,side+" wrong normal sign",manual(sign,flip=-sign))
        assert wrong!=mask and probes(wrong,sign)[4:]==true_geometry[4:]
        frames[side]={"correct_pixel_sha256":sha(mask), "wrong_normal_sha256":sha(wrong),
                      "physical_pass_and_shadow_probes_RGB":true_geometry,
                      "solid_vs_open_channel_deltas":signals}
    return {"frozen_sha256":sha(engine.read_bytes()),"authored_glb_sha256":sha(initial),
            "image_sha256":sha(mask_png()),"main_alpha":ALPHA,"main_alpha_factor":.5,"main_cutoff":.5,
            "kept_camera_and_shadow_cells":expected,"actual_import_refusals":refused,
            "actual_native_refusal":example,"legacy_one_sided_import":receipt,
            "physical_controls":frames,"source_and_destinations_unchanged":True}


def words(rows):
    return b"".join(bits(row) for row in rows)


def native_exact(j, image, factor, cutoff, uv=UV):
    obj, = j["objects"]
    geo = obj["geometry"]
    assert obj["double_sided"] is True and bits(obj["position"]) == bits([0.,0.,0.])
    assert not set(obj).intersection(("normal_texture","metallic_roughness_texture"))
    binding = obj["base_color_texture"]
    assert set(binding) == {"image","alpha_factor","alpha_cutoff"} and binding["image"] == 0
    assert bits([binding["alpha_factor"],binding["alpha_cutoff"]]) == bits([factor,cutoff])
    assert bits(obj["material"]["base_color"]) == bits(BASE)
    assert bits([obj["material"]["roughness"],obj["material"]["metallic"]]) == bits([ROUGH,METAL])
    assert native_indices(geo["indices"]) == I
    for field,rows,width in (("positions",P,3),("normals",N,3),("uv",uv,2)):
        slot="uv_f32le" if field=="uv" and geo["kind"]=="mesh_compact_uv" else field
        assert words(native_rows(geo[slot],width))==words(rows),field
    encoded, = j["images"]
    assert base64.b64decode(encoded,validate=True) == image


def glb_exact(path, image, factor, cutoff, uv=UV):
    g=Glb(path)
    j=g.doc
    prim,=j["meshes"][0]["primitives"]
    a=prim["attributes"]
    assert set(a)=={"POSITION","NORMAL","TEXCOORD_0"}
    for key,typ,rows in (("POSITION","VEC3",P),("NORMAL","VEC3",N),("TEXCOORD_0","VEC2",uv)):
        assert g.accessor(a[key],typ,(5126,),4,34962)[2]==words(rows),key
    _,fmt,data=g.accessor(prim["indices"],"SCALAR",(5123,5125),6,34963)
    assert [i for i, in fmt.iter_unpack(data)]==I
    m=j["materials"][prim["material"]]
    assert m["doubleSided"] is True and m["alphaMode"]=="MASK"
    f=m["pbrMetallicRoughness"]
    assert bits([m["alphaCutoff"],f["baseColorFactor"][3]])==bits([cutoff,factor])
    assert bits(f["baseColorFactor"][:3])==bits(BASE)
    assert bits([f["roughnessFactor"],f["metallicFactor"]])==bits([ROUGH,METAL])
    assert not set(m).intersection(("normalTexture","occlusionTexture","emissiveTexture"))
    assert not set(f).intersection(("metallicRoughnessTexture","extensions"))
    tex,=j["textures"]
    a,=j["images"]
    sampler,=j["samplers"]
    assert f["baseColorTexture"]["index"]==tex["source"]==tex["sampler"]==0
    assert f["baseColorTexture"].get("texCoord",0)==0
    assert a["mimeType"]=="image/png" and "uri" not in a and g.view(a["bufferView"])[1]==image
    assert tuple(sampler[k] for k in ("minFilter","magFilter","wrapS","wrapT"))==(9728,9728,10497,10497)
    return g.digest


def world_for_display(doc, sign):
    return dict(doc,camera=camera(sign),light=light(sign),objects=[receiver(sign),*doc["objects"]])


def exact_candidate(engine, base, work, red):
    source_dir=work/"original candidate inputs"
    native_dir=work/"relocated and reopened"
    source_dir.mkdir()
    native_dir.mkdir()
    report={}
    opaque=mask_png()
    no_alpha=mask_png(None)
    extra_rgb=((121,42,242),(31,255,162),(201,47,63),(255,145,38))
    repeat=[(u-1.,v-1.) for u,v in UV]
    above_half=struct.unpack("<f",struct.pack("<I",0x3f000001))[0]
    for label, alpha, factor, cutoff, pixels, uv, midpoint in [
        ("half threshold exact",ALPHA,.5,.5,opaque,UV,False),
        ("glTF default cutoff",ALPHA,1.,DEFAULT,opaque,UV,False),
        ("signed zero cutoff",ALPHA,.3125,-0.,opaque,UV,False),
        ("above one fully cut",ALPHA,1.,1.25,opaque,UV,False),
        ("RGB implied unit alpha",None,.5,.5,no_alpha,UV,False),
        ("rounded midpoint fully cut",ALPHA,.5,above_half,opaque,UV,True),
        ("patterned negative-repeat UV",ALPHA,1.,DEFAULT,mask_png(ALPHA,extra_rgb),repeat,False),
    ]:
        src=source_dir/(label+".glb")
        if midpoint:
            temp=source_dir/"just before decimal mutation.glb"
            asset(temp,factor=factor,cutoff=.5,image=pixels)
            patched_number(temp,src,b'"alphaCutoff":0.5',
                           b'"alphaCutoff":0.50000002980232238769531250000000000001')
            temp.unlink()
        else:
            asset(src,factor=factor,cutoff=cutoff,image=pixels,uv=uv)
        initial=src.read_bytes()
        dest=source_dir/(label+".scene.json")
        response=good(load_asset(engine,src,dest,FLAG))
        assert response["scope"]=="static_double_sided" and response["double_sided_objects"]==1
        assert response["vertex_color_rows"]==0 and response["import"]==red["legacy_one_sided_import"]
        assert src.read_bytes()==initial
        assert response["output_bytes"]==dest.stat().st_size
        src.unlink() # only the self-contained native copy travels forward now
        dest=dest.rename(native_dir/dest.name)
        stored=json.loads(dest.read_bytes())
        cutoff=.5 if cutoff is DEFAULT else cutoff
        native_exact(stored,pixels,factor,cutoff,uv)
        output=dest.with_name(label+".glb")
        good(run(engine,"export","--scene",dest,"--out",output))
        wire=glb_exact(output,pixels,factor,cutoff,uv)
        reopened=native_dir/(label+" imported again.scene.json")
        good(load_asset(engine,output,reopened,FLAG))
        native_exact(json.loads(reopened.read_bytes()),pixels,factor,cutoff,uv)
        second=native_dir/(label+" exported again.glb")
        good(run(engine,"export","--scene",reopened,"--out",second))
        assert output.read_bytes()==second.read_bytes()

        frames={}
        visible=bits_kept(alpha,factor,cutoff)
        for side,sign in (("front",1),("back",-1)):
            ref=plot(base,native_dir,label+" frozen reference "+side,
                     manual(sign,factor=factor,cutoff=cutoff,image=pixels,uv=uv))
            actual=plot(engine,native_dir,label+" actual "+side,world_for_display(stored,sign))
            assert actual==ref,(label,side,sha(actual),sha(ref))
            assert (native_dir/(label+" actual "+side+".png")).read_bytes()==(
                native_dir/(label+" frozen reference "+side+".png")).read_bytes()
            if label=="half threshold exact":
                assert sha(actual)==red["physical_controls"][side]["correct_pixel_sha256"]
            if label=="patterned negative-repeat UV":
                wrong=plot(base,native_dir,label+" wrong V "+side,
                           manual(sign,factor=factor,cutoff=cutoff,image=pixels,uv=[(u,1.-v) for u,v in uv]))
                assert actual!=wrong
            else:
                physical_rgb=plot(base,native_dir,label+" actual hand-cut "+side,physical(sign,visible))
                assert probes(actual,sign)==probes(physical_rgb,sign),(label,side,probes(actual,sign),probes(physical_rgb,sign))
            frames[side]=sha(actual)
        report[label]={"glb_sha256":wire,"embedded_png_sha256":sha(pixels),"source_sha256":sha(initial),
                       "factor_bits":bits([factor]).hex(),"cutoff_bits":bits([cutoff]).hex(),
                       "camera_and_sun_coverage_bits_from_exact_f32_rule":visible,
                       "whole_cpu_rgb_matches_expectation":frames,"repeat_export_exact":True}

    old_input=work/"legacy one sided MASK.glb"
    old_output=work/"legacy successful native.scene.json"
    new_output=native_dir/"legacy unchanged.scene.json"
    assert good(load_asset(engine,old_input,new_output))["import"]==red["legacy_one_sided_import"]
    assert new_output.read_bytes()==old_output.read_bytes()
    fa,fb=old_output.with_suffix(".glb"),new_output.with_suffix(".glb")
    good(run(base,"export","--scene",old_output,"--out",fa))
    good(run(engine,"export","--scene",new_output,"--out",fb))
    assert fa.read_bytes()==fb.read_bytes()
    return report


def two_roles(path, src, *, invalid=False):
    first=Glb(src)
    j=deepcopy(first.doc)
    b=Builder()
    b.binary=bytearray(first.bin)
    b.views=j["bufferViews"]
    b.accessors=j["accessors"]
    second=[(x+2.5,y,z-.125) for x,y,z in P]
    accessor=b.rows(second,"VEC3",target=34962,bounds=True)
    prim=deepcopy(j["meshes"][0]["primitives"][0])
    prim["attributes"]["POSITION"]=accessor
    prim["material"]=1
    j["meshes"].append({"primitives":[prim]})
    j["scenes"][0]["nodes"].append(1)
    j["nodes"].append({"mesh":1,"name":"opaque same PNG"})
    opaque=deepcopy(j["materials"][0])
    opaque["alphaMode"]="OPAQUE"
    opaque.pop("alphaCutoff",None)
    if invalid:
        opaque["normalTexture"]={"index":0}
    j["materials"].append(opaque)
    b.write(j,path)
    return second


def guarded(engine, work):
    room=work/"typed refusals"
    room.mkdir()
    orig=work/"two sided MASK authored.glb"
    initial=orig.read_bytes()
    bank=Glb(orig)
    absent=room/"new output must not appear.scene.json"
    prior=room/"prior.scene.json"
    sentinel=b"keep this previous output"
    prior.write_bytes(sentinel)
    refusals={}

    def reject(label, source, code, field, flags=(FLAG,)):
        raw=source.read_bytes()
        start=set(room.iterdir())
        refusals[label]=[error(load_asset(engine,source,dest,*flags),code,field)
                         for dest in (prior,absent)]
        assert source.read_bytes()==raw and prior.read_bytes()==sentinel
        assert not absent.exists() and set(room.iterdir())==start

    def change(label, code, field, mutate):
        j,data=deepcopy(bank.doc),bytearray(bank.bin)
        mutate(j,data)
        p=room/(label+".glb")
        write_glb(p,j,data)
        reject(label,p,code,field)

    def m(j): return j["materials"][0]
    def pbr(j): return m(j)["pbrMetallicRoughness"]
    def attr(j): return j["meshes"][0]["primitives"][0]["attributes"]
    def alpha_png_end(j):
        a=j["bufferViews"][j["images"][0]["bufferView"]]
        return a["byteOffset"]+a["byteLength"]-1

    scoped="unsupported_double_sided"
    for label,code,field,mutate in (
        ("BLEND stays refused",scoped,"material",lambda j,b:m(j).update(alphaMode="BLEND")),
        ("OPAQUE explicit cutoff stays refused",scoped,"material",lambda j,b:m(j).update(alphaMode="OPAQUE")),
        ("MASK without base role",scoped,"material",lambda j,b:pbr(j).pop("baseColorTexture")),
        ("negative cutoff", "invalid_texture","textures",lambda j,b:m(j).update(alphaCutoff=-.25)),
        ("explicit null cutoff is not absent","invalid_glb","JSON",lambda j,b:m(j).update(alphaCutoff=None)),
        ("normal role",scoped,"material",lambda j,b:m(j).update(normalTexture={"index":0})),
        ("metallic roughness role",scoped,"material",lambda j,b:pbr(j).update(metallicRoughnessTexture={"index":0})),
        ("occlusion role",scoped,"material",lambda j,b:m(j).update(occlusionTexture={"index":0})),
        ("authored normal absent",scoped,"NORMAL",lambda j,b:attr(j).pop("NORMAL")),
        ("UV0 absent",scoped,"TEXCOORD_0",lambda j,b:attr(j).pop("TEXCOORD_0")),
        ("UV1 selector",scoped,"material",lambda j,b:pbr(j)["baseColorTexture"].update(texCoord=1)),
        ("vertex RGB role","unsupported_vertex_color","COLOR_0",lambda j,b:attr(j).update(COLOR_0=attr(j)["NORMAL"])),
        ("camera vertex frame tangent",scoped,"attributes",lambda j,b:attr(j).update(TANGENT=attr(j)["NORMAL"])),
        ("external URI",scoped,"textures",lambda j,b:j["images"][0].update(uri="outside.png")),
        ("multiple images",scoped,"textures",lambda j,b:j["images"].append(dict(j["images"][0]))),
        ("different minifier",scoped,"textures",lambda j,b:j["samplers"][0].update(minFilter=9984)),
        ("different wrap",scoped,"textures",lambda j,b:j["samplers"][0].update(wrapT=33648)),
        ("zero bounds are not assumed for node transform",scoped,"nodes",lambda j,b:j["nodes"][0].update(translation=[0,0,0])),
        ("bad encoded CRC","invalid_texture","textures",lambda j,b:b.__setitem__(alpha_png_end(j),b[alpha_png_end(j)]^1)),
    ):
        change(label,code,field,mutate)
    reject("ordinary input still refuses",orig,"unsupported_texture","textures",())
    reject("combined RGB flag still refuses",orig,scoped,"asset",(FLAG,VERTEX_COLOR))

    for label,image,code in (("mask keyed transparency not supported",mask_png(None,key=True),"unsupported_texture"),
                             ("too many decoded pixels",sized_png(1024,257),"texture_budget")):
        v=room/(label+".glb")
        asset(v,image=image)
        reject(label,v,code,"textures")
    keyed=room/"valid old OPAQUE tRNS.glb"
    key_native=room/"old OPAQUE keyed native.scene.json"
    asset(keyed,mode="OPAQUE",cutoff=DEFAULT,image=mask_png(None,key=True))
    good(load_asset(engine,keyed,key_native,FLAG))
    assert "alpha_cutoff" not in json.loads(key_native.read_bytes())["objects"][0]["base_color_texture"]

    good_mix=room/"one PNG used as both MASK and OPAQUE.glb"
    second=two_roles(good_mix,orig)
    mix=room/"same image with both exact roles.scene.json"
    rec=good(load_asset(engine,good_mix,mix,FLAG))
    assert rec["double_sided_objects"]==2
    merged=json.loads(mix.read_bytes())
    masked,opaque=merged["objects"]
    native_exact(dict(merged,objects=[masked]),mask_png(),.5,.5)
    assert opaque["double_sided"] and opaque["base_color_texture"]=={"image":0,"alpha_factor":.5}
    assert words(native_rows(opaque["geometry"]["positions"],3))==words(second)
    out=room/"mixed MASK and OPAQUE re-export.glb"
    good(run(engine,"export","--scene",mix,"--out",out))
    g=Glb(out);a,b=g.doc["materials"]
    assert a["alphaMode"]=="MASK" and a["alphaCutoff"]==.5 and b.get("alphaMode","OPAQUE")=="OPAQUE"
    assert len(g.doc["images"])==1
    broken=room/"invalid late second material.glb"
    two_roles(broken,orig,invalid=True)
    reject("late unsupported material",broken,scoped,"material")

    refusals["new-output-only"]=[error(load_asset(engine,orig,prior,FLAG),"output_conflict",str(prior))]
    assert prior.read_bytes()==sentinel
    if os.name=="posix":
        hard,sym=room/"same inode.scene.json",room/"same source symlink.scene.json"
        os.link(orig,hard)
        sym.symlink_to(orig)
        for path in (hard,sym):
            refusals[path.stem]=[error(load_asset(engine,orig,path,FLAG),"output_conflict",str(path))]
        assert hard.read_bytes()==sym.read_bytes()==initial and sym.is_symlink()
    assert orig.read_bytes()==initial

    native=work/"relocated and reopened"/"half threshold exact.scene.json"
    for label,opts,suf,code,field in (
        ("gpu",("render","--backend","gpu"),".png","unsupported_double_sided_backend","--backend"),
        ("trace",("trace","--width","64","--height","64","--samples","8"),".png","unsupported_double_sided_backend","geometry"),
        ("trace-progressive",("trace-progressive",),".png","unsupported_progressive","scene"),
        ("indexed",("pack-indexed",),".rzim","indexed_pack_scope","images"),
        ("pieces",("export-ply-pieces",),".ply.zip","unsupported_ply_pieces","geometry"),
        *[(x,("export",),"."+x,"unsupported_double_sided_backend","--out") for x in ("obj","ply","stl","usda")],
    ):
        dest=room/("unsupported "+label+suf)
        refusals[label]=[error(run(engine,*opts,"--scene",native,"--out",dest),code,field)]
        assert not dest.exists()
        dest.write_bytes(sentinel)
        pc,pf={"indexed":("output_conflict",str(dest)),"pieces":("output_conflict","--out")}.get(label,(code,field))
        refusals[label].append(error(run(engine,*opts,"--scene",native,"--out",dest),pc,pf))
        assert dest.read_bytes()==sentinel
    return {"typed_refusals":refusals,"original_and_destinations_unchanged":True,
            "mixed_opaque_mask_roles_one_png":True,"legacy_keyed_opaque_unchanged":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--engine",type=Path,help="candidate; omit to run only the frozen red")
    a=parser.parse_args()
    base=a.baseline.resolve(strict=True)
    assert sha(base.read_bytes())==FROZEN
    out=a.out.resolve()
    out.mkdir()
    report=frozen(base,out)
    if a.engine:
        engine=a.engine.resolve(strict=True)
        report["candidate_sha256"]=sha(engine.read_bytes())
        report["verified_candidate_cases"]=exact_candidate(engine,base,out,report)
        report["guards"]=guarded(engine,out)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
