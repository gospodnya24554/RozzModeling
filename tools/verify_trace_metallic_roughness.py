#!/usr/bin/env python3
"""Independent on-disk linear EXR and scalar controls for trace's OPAQUE MR role."""
import argparse
import base64
import copy
import json
import math
from pathlib import Path
import struct

from verify_metallic_roughness import BASE, CAM, COLOR, DATA, MF, RF, asset, png, source
from verify_normal_map import image, unpack
from verify_trace_opaque_png import (
    CONTRACT, ROOT, SENTINEL, call, decode, imported, legacy, pixel, probe_matches,
    reject_trace, scene_file, sha, srgb, surface,
)

DIM = 97
PROBES = ((79,22), (59,22), (16,22), (79,48), (59,48), (16,48))
SUN = (0.26, 0.12, 1.0)
FLOOR = 0.055
LIGHT = {"direction": SUN, "color": [1,1,1], "intensity": 2.0}


def f32(values):
    return tuple(struct.unpack("<"+"f"*len(values),struct.pack("<"+"f"*len(values),*values)))


def global_cell(x, y, shape):
    step=2*math.tan(math.radians(CAM["fov_y_deg"]/2))*CAM["eye"][2]/DIM
    px=(x-DIM*.5)*step
    py=(DIM*.5-y)*step
    assert max(abs(px),abs(py))<.98
    # Independent ray intersection with the z=0 plane; affine UV chart from
    # the authored quad, no engine transform, ray, or UV helper called.
    return [(1+1.25*px)*shape[0],(.75-.75*py)*shape[1]]


def certified_cell(point, shape):
    x,y=point
    footprint=[global_cell(x+dx,y+dy,shape) for dx,dy in
               ((0,0),(1,0),(0,1),(1,1),(.5,.5))]
    ids={tuple(math.floor(p) for p in uv) for uv in footprint}
    assert len(ids)==1 and min(abs(p-round(p)) for uv in footprint for p in uv)>.12
    ix,iy=ids.pop()
    return iy%shape[1]*shape[0]+ix%shape[0],(ix,iy)


def glancing_sun_is_overlapped():
    # The first positive probe's perfect mirror direction sits well inside
    # the finite disk, so both the direct-light and GGX draw can see the sun.
    x,y=PROBES[0]
    step=2*math.tan(math.radians(CAM["fov_y_deg"]/2))*CAM["eye"][2]/DIM
    r=((x+.5-DIM*.5)*step,(DIM*.5-y-.5)*step,CAM["eye"][2])
    c=sum(a*b for a,b in zip(SUN,r))/(math.hypot(*SUN)*math.hypot(*r))
    angle=math.degrees(math.acos(c))
    assert 0<angle<8,angle
    return angle


def fixture(exe, work, name, role=None, rf=RF, data=DATA, solar=True, normal=False):
    src=work/(name+".glb")
    images=asset(src,data=data,base=role,rough=rf,normal=normal)
    native=source(exe,src)
    native["light"]=dict(LIGHT,intensity=2.0 if solar else 0.0)
    obj=native["objects"][0]
    mr=obj["metallic_roughness_texture"]
    assert base64.b64decode(native["images"][mr["image"]],validate=True)==images[0]
    assert f32([obj["material"]["roughness"],obj["material"]["metallic"]])==f32([rf,MF])
    if role is None:
        assert "base_color_texture" not in obj
    else:
        base=obj["base_color_texture"]["image"]
        assert (base==mr["image"])==(role=="alias")
        assert base64.b64decode(native["images"][base],validate=True)==images[0 if role=="alias" else 1]
    return native,images


def reference(scene, data, base, mode="raw"):
    clone=copy.deepcopy(scene)
    clone.pop("images")
    target=clone["objects"][0]
    target.pop("metallic_roughness_texture")
    target.pop("base_color_texture",None)
    mat=target["material"]
    if base is not None:
        mat["base_color"]=[f*srgb(v) for f,v in zip(mat["base_color"],base)]
    if mode!="unsampled":
        _,g,b,*_=data
        g,b=(srgb(g),srgb(b)) if mode=="gamma" else ((b/255,g/255) if mode=="swap" else (g/255,b/255))
        # The source's R44 raster BRDF floor is .045. The existing trace
        # floor is .055; feed that scalar to an otherwise identical asset.
        mat["roughness"]=max(FLOOR,mat["roughness"]*g)
        mat["metallic"]*=b
    return clone


def take(exe, work, name, src, solar, angle=12., extension="exr", size=DIM, samples=12):
    out=work/(name+"."+extension)
    opts=[] if extension=="png" else ["--"+extension]
    result=call(exe,work,"trace","--scene",src,"--width",size,"--height",size,
                "--samples",samples,"--seed",56812,"--sun-angle",angle,
                "--sky-strength",0 if solar else 1,*opts,"--out",out)
    assert result["format"]==extension and result["backend"]=="path_trace_cpu"
    assert result["traced_samples"]==size*size*samples,result
    return out


def pixels(exe, ffmpeg,work,name,scene,solar,angle=12.):
    path=scene_file(work,name,scene)
    saved=path.read_bytes()
    frame=decode(ffmpeg,take(exe,work,name,path,solar,angle),DIM,DIM)
    assert path.read_bytes()==saved
    return frame


def transfer_checks(exe, work, name, scene, images, role):
    path=scene_file(work,name,scene)
    for ext in ("glb","gltf"):
        out=work/(name+"."+ext)
        call(exe,work,"export","--scene",path,"--out",out)
        doc,raw=unpack(out)
        material=doc["materials"][0]["pbrMetallicRoughness"]
        assert image(doc,raw,material["metallicRoughnessTexture"]["index"])==images[0]
        obj=scene["objects"][0]
        assert f32([material["roughnessFactor"],material["metallicFactor"]])==f32(
            [obj["material"]["roughness"],obj["material"]["metallic"]])
        expected=obj["material"]["base_color"]
        alpha=obj.get("base_color_texture",{}).get("alpha_factor",1.0)
        assert f32(material["baseColorFactor"])[:3]==f32(expected)
        if role:
            assert f32(material["baseColorFactor"])[3]==alpha
            assert image(doc,raw,material["baseColorTexture"]["index"])==images[0 if role=="alias" else 1]
        accessor=doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]]
        v=doc["bufferViews"][accessor["bufferView"]]
        start=v.get("byteOffset",0)+accessor.get("byteOffset",0)
        assert accessor["type"]=="VEC2" and accessor["componentType"]==5126
        pairs=[struct.unpack_from("<2f",raw,start+i*v.get("byteStride",8)) for i in range(accessor["count"])]
        assert pairs==[f32(uv) for uv in obj["geometry"]["uv"]]


def red(exe, ffmpeg, work):
    modes={"mr":None,"separate":"other","alias":"alias"}
    witness={}
    for name,role in modes.items():
        scene,_=fixture(exe,work,"prior-"+name,role)
        path=scene_file(work,"prior-"+name,scene)
        for ext in ("png","hdr","exr"):
            reject_trace(exe,work,path,ext=ext)
        if role is None:
            mark=PROBES[1]
            i,_=certified_cell(mark,(3,2))
            assert i==1
            scalar=reference(scene,DATA[i],None)
            data=pixels(exe,ffmpeg,work,"prior-real-scalar",scalar,True)
            witness={"scalar_probe":pixel(data,mark,DIM,DIM),"linear_f32_sha256":sha(data)}
            assert max(witness["scalar_probe"])>.03
    print(json.dumps({"immutable_prior_sha256":sha(exe.read_bytes()),"typed_red_cases":9,**witness},indent=2))


def positive(exe, ffmpeg,work):
    results={"mirror_inside_sun_angle_deg":glancing_sun_is_overlapped()}
    for name,role,solar in (("mr-sun",None,True),("mr-sky",None,False),("base-and-mr","other",True),
                            ("dual-role-alias","alias",False),("dual-role-alias-sun","alias",True)):
        d,images=fixture(exe,work,name,role,solar=solar)
        actual=pixels(exe,ffmpeg,work,name,d,solar)
        maximum=0.
        for j,pt in enumerate(PROBES):
            idx,_=certified_cell(pt,(3,2))
            assert idx==j
            second,_=certified_cell(pt,(2,3))
            raw=DATA[idx]
            base=DATA[idx] if role=="alias" else COLOR[second] if role=="other" else None
            expected=pixels(exe,ffmpeg,work,f"{name}-scalar-{j}",reference(d,raw,base),solar)
            diff=probe_matches(pixel(actual,pt,DIM,DIM),pixel(expected,pt,DIM,DIM))
            assert diff<.00011,(name,j,pt,diff)
            maximum=max(diff,maximum)
            if j==1 and solar:
                for mode in ("gamma","swap","unsampled"):
                    wrong=pixels(exe,ffmpeg,work,f"{name}-wrong-{mode}",reference(d,raw,base,mode),solar)
                    delta=probe_matches(pixel(actual,pt,DIM,DIM),pixel(wrong,pt,DIM,DIM))
                    assert delta>.001,(name,mode,delta)
        results[name]={"probes":len(PROBES),"max_rgb_error":maximum,"linear_f32_sha256":sha(actual)}
        if role:
            transfer_checks(exe,work,name+"-transfer",d,images,role)
        if name=="mr-sun":
            for ext in ("png","hdr"):
                out=take(exe,work,"mr-output-"+ext,scene_file(work,"mr-output",d),True,extension=ext,size=26)
                assert out.stat().st_size>32

    low,images=fixture(exe,work,"low-floor",rf=.02)
    expected=pixels(exe,ffmpeg,work,"low-floor",low,True)
    transfer_checks(exe,work,"floor-preserved",low,images,None)
    for tag,change in (
        ("green-mutation",[(r,255-g,b,a) for r,g,b,a in DATA]),
        ("red-alpha-mutation",[(255-r,g,b,255-a) for r,g,b,a in DATA]),
        ("rgb-only",[p[:3] for p in DATA]),
    ):
        scene,_=fixture(exe,work,tag,rf=.02,data=change)
        assert pixels(exe,ffmpeg,work,tag,scene,True)==expected,tag
    raw=DATA[0]
    scalar=pixels(exe,ffmpeg,work,".055-scalar-oracle",reference(low,raw,None),True)
    assert probe_matches(pixel(expected,PROBES[0],DIM,DIM),pixel(scalar,PROBES[0],DIM,DIM))<.00011
    results["floor_twins_full_exr_sha256"]=sha(expected)
    return results


def coverage(exe, ffmpeg,work):
    base_texture=png(3,2,[(205,205,205,0)]*6)
    rgb_data=(73,0,167,0)
    data=png(3,2,[rgb_data]*6)
    RECEIVER=((-3,0,-3),(-3,0,3),(3,0,3),(3,0,-3))
    COVER=((-0.48,.55,-.48),(-.48,.55,.48),(.48,.55,.48),(.48,.55,-.48))
    REAR=((-3,-3,-.6),(3,-3,-.6),(3,3,-.6),(-3,3,-.6))
    FRONT=((-1,-1,.23),(1,-1,.23),(1,1,.23),(-1,1,.23))
    out={}
    for role in ("mr-only","base-and-mr"):
        for place in ("depth","shadow"):
            color=role=="base-and-mr"
            sun=place=="shadow"
            p=surface(COVER if sun else FRONT,list(BASE),"cover")
            p["geometry"]["uv"]=[[-.3,-.4],[-.3,1.4],[1.7,1.4],[1.7,-.4]]
            p["metallic_roughness_texture"]={"image":0}
            p["material"]["roughness"]=RF
            p["material"]["metallic"]=MF
            if color:
                p["base_color_texture"]={"image":1,"alpha_factor":0}
            q=surface(RECEIVER if sun else REAR,[.72,.72,.72] if sun else [.69,.07,.022],"receiver")
            scene={"version":1,"images":[base64.b64encode(x).decode() for x in
                                         ([data,base_texture] if color else [data])],
                   "camera":({"eye":[0,1.4,3.2],"target":[0,0,0],"fov_y_deg":CAM["fov_y_deg"]} if sun else CAM),
                   "light":{"direction":[0,1,0] if sun else SUN,"color":[1,1,1],"intensity":2.5 if sun else 0},
                   "objects":[p,q]}
            baked=reference(scene,rgb_data,(205,)*3 if color else None)
            off=copy.deepcopy(baked)
            off["objects"].pop(0)
            probes=[pixel(pixels(exe,ffmpeg,work,role+"-"+place+"-"+k,d,sun,.1),
                          (DIM//2,DIM//2),DIM,DIM)
                    for k,d in (("opaque",scene),("solid",baked),("removed",off))]
            assert probe_matches(*probes[:2])<.00011,(role,place,probes)
            assert probe_matches(probes[0],probes[2])>(.15 if sun else .035),(role,place,probes)
            out[role+"-"+place]=probes
    return out


def negative(exe,work):
    n=0
    for role in (None,"other"):
        name="mr-only" if role is None else "base-plus-mr"
        scene,_=fixture(exe,work,name+"-gate",role)
        opaque=scene_file(work,name+"-gate",scene)
        reject_trace(exe,work,opaque,("--denoise","--lens-radius",.04))
        prior=work/(name+"-wrong-suffix.png")
        prior.write_bytes(SENTINEL)
        snapshot=set(work.iterdir())
        call(exe,work,"trace","--scene",opaque,"--exr","--out",prior,rejects="output_format")
        assert prior.read_bytes()==SENTINEL and set(work.iterdir())==snapshot
        alias=work/(name+"-alias.png")
        alias.symlink_to(opaque)
        saved=opaque.read_bytes()
        snapshot=set(work.iterdir())
        call(exe,work,"trace","--scene",opaque,"--out",alias,rejects="output_conflict")
        assert alias.is_symlink() and opaque.read_bytes()==saved and set(work.iterdir())==snapshot
        normal,_=fixture(exe,work,name+"-normal",role,normal=.65)
        reject_trace(exe,work,scene_file(work,name+"-normal",normal),ext="exr")
        mask=copy.deepcopy(scene)
        p=copy.deepcopy(scene["objects"][0])
        p["id"]="separate-mask"
        p.pop("metallic_roughness_texture")
        p["base_color_texture"]={"image":0,"alpha_factor":1,"alpha_cutoff":0}
        mask["objects"].append(p)
        reject_trace(exe,work,scene_file(work,name+"-mask",mask),ext="hdr")
        water=json.loads((ROOT/"examples/island.scene.json").read_bytes())
        water["images"]=scene["images"]
        p=copy.deepcopy(scene["objects"][0])
        p["id"]="outside-water-object"
        water["objects"].append(p)
        wet=scene_file(work,name+"-water",water)
        reject_trace(exe,work,wet,("--water-optics","ocean"))
        reject_trace(exe,work,wet,("--water-optics","ocean","--shore-foam","island"))
        n+=7
    return n


def compare_old_base(exe, old,work):
    # The base-only part of the texture plan must not change at all.
    from verify_trace_opaque_png import REGULAR
    scene=imported(old,work,"base-only-prior",REGULAR,.44,True)
    path=scene_file(work,"base-only-prior",scene)
    r={}
    for ext in ("exr","hdr","png"):
        a=take(old,work,"base-only-old-"+ext,path,True,extension=ext)
        b=take(exe,work,"base-only-new-"+ext,path,True,extension=ext)
        assert a.read_bytes()==b.read_bytes(),ext
        r[ext]=sha(a.read_bytes())
    r.update(legacy(exe,old,work))
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe",type=lambda p:Path(p).resolve())
    p.add_argument("--baseline",type=lambda p:Path(p).resolve())
    p.add_argument("--proof-dir",type=lambda p:Path(p).resolve(),required=True)
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--expected-exe-sha256")
    p.add_argument("--expect-red",action="store_true")
    a=p.parse_args()
    a.proof_dir.mkdir(parents=True,exist_ok=True)
    if a.expected_exe_sha256:
        assert sha(a.exe.read_bytes())==a.expected_exe_sha256
    if a.expect_red:
        red(a.exe,a.ffmpeg,a.proof_dir)
        return
    r={"positive":positive(a.exe,a.ffmpeg,a.proof_dir),
       "visibility":coverage(a.exe,a.ffmpeg,a.proof_dir),
       "negative_cases":negative(a.exe,a.proof_dir)}
    if a.baseline:
        r["prior_byte_exact"]=compare_old_base(a.exe,a.baseline,a.proof_dir)
    print(json.dumps(r,indent=2))


if __name__=="__main__":
    main()
