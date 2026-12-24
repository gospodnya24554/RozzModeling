#!/usr/bin/env python3
"""Real on-disk CPU trace oracle; independent GLB, PNG, ray and scalar references."""
import argparse
import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib


ROOT = Path(__file__).resolve().parents[1]
W, H, FOV = 96, 72, 43.0
EYE = (0.0, 0.0, 3.0)
UV = ((-.47, 1.28), (1.57, .49), (.40, -.73))
FACTOR = (.75, .42, .91)
MARKER = ((9,18,45,0), (240,31,57,247), (49,218,107,128),
          (178,95,220,0), (96,194,14,223), (214,161,76,255))
REGULAR = ((-1.2,-.9,.2), (1.6,-.7,.2), (-.1,1.3,.2))
EYE_CROSS = ((-.7,-.7,3.1), (1.4,-.65,-.15), (-.65,1.02,.18))
ORDINARY_PROBES = ((81,43), (51,35), (66,39), (38,15), (50,14), (22,48))
EYE_CROSS_PROBES = ((73,45), (46,36), (61,40), (33,67), (37,17), (51,26))
CONTRACT = "unsupported_texture_backend"
SENTINEL = b"do not replace previous result"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def call(exe, work, *argv, rejects=None):
    cmd = [str(exe), *map(str,argv)]
    p = subprocess.run(cmd,cwd=work,capture_output=True,timeout=45)
    if rejects:
        assert p.returncode and not p.stdout,(cmd,p.stdout,p.stderr)
        r = json.loads(p.stderr)
        assert not r["ok"] and r["error"]["code"]==rejects,(cmd,r)
    else:
        assert p.returncode==0 and not p.stderr,(cmd,p.returncode,p.stderr)
        r = json.loads(p.stdout)
        assert r["ok"],(cmd,r)
    return r


def png(rgba=MARKER, rgb=False):
    def chunk(tag, body):
        return struct.pack(">I",len(body))+tag+body+struct.pack(">I",zlib.crc32(tag+body))
    cells = [bytes(p[:3] if rgb else p) for p in rgba]
    rows = b"".join(b"\0"+b"".join(cells[i:i+3]) for i in (0,3))
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",3,2,8,2 if rgb else 6,0,0,0))
            +chunk(b"sRGB",b"\0")+chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b""))


def glb(path, positions, image, metallic, factor=FACTOR, alpha=0.0):
    blob=bytearray()
    views=[]
    accessors=[]
    def view(payload):
        blob.extend(b"\0"*(-len(blob)%4))
        i=len(views)
        views.append({"buffer":0,"byteOffset":len(blob),"byteLength":len(payload)})
        blob.extend(payload)
        return i
    def floats(rows):
        return b"".join(struct.pack("<"+"f"*len(row),*row) for row in rows)
    for values,dimension in ((positions,3),(UV,2)):
        data={"bufferView":view(floats(values)),"componentType":5126,"count":3,"type":f"VEC{dimension}"}
        if dimension==3:
            data["min"]=[min(p[j] for p in values) for j in range(3)]
            data["max"]=[max(p[j] for p in values) for j in range(3)]
        accessors.append(data)
    accessors.append({"bufferView":view(struct.pack("<3H",0,1,2)),"componentType":5123,
                      "count":3,"type":"SCALAR"})
    img=view(image)
    doc={"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
         "nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},
                    "indices":2,"material":0,"mode":4}]}],
         "materials":[{"alphaMode":"OPAQUE","pbrMetallicRoughness":{"baseColorTexture":{"index":0},
                        "baseColorFactor":[*factor,alpha],"metallicFactor":metallic,"roughnessFactor":.31}}],
         "samplers":[{"minFilter":9728,"magFilter":9728,"wrapS":10497,"wrapT":10497}],
         "textures":[{"source":0,"sampler":0}],"images":[{"bufferView":img,"mimeType":"image/png"}],
         "buffers":[{"byteLength":len(blob)}],"bufferViews":views,"accessors":accessors}
    text=json.dumps(doc,separators=(",",":")).encode()
    text+=b" "*(-len(text)%4)
    blob.extend(b"\0"*(-len(blob)%4))
    path.write_bytes(struct.pack("<4sIII4s",b"glTF",2,28+len(text)+len(blob),len(text),b"JSON")
                     +text+struct.pack("<I4s",len(blob),b"BIN\0")+blob)


def f32(values):
    return tuple(struct.unpack("<"+"f"*len(values),struct.pack("<"+"f"*len(values),*values)))


def verify_glb(path, image, metallic, alpha):
    raw=path.read_bytes()
    magic, ver, total, jlen, jtag = struct.unpack_from("<4sIII4s",raw)
    assert (magic,ver,total,jtag)==(b"glTF",2,len(raw),b"JSON")
    blen,btag=struct.unpack_from("<I4s",raw,20+jlen)
    assert btag==b"BIN\0" and 28+jlen+blen==len(raw)
    doc=json.loads(raw[20:20+jlen])
    p=doc["materials"][0]
    assert p.get("alphaMode","OPAQUE")=="OPAQUE" and "alphaCutoff" not in p
    p=p["pbrMetallicRoughness"]
    assert f32(p["baseColorFactor"])==f32([*FACTOR,alpha]) and f32([p["metallicFactor"]])==f32([metallic])
    tx=doc["textures"][p["baseColorTexture"]["index"]]
    im=doc["images"][tx["source"]]
    v=doc["bufferViews"][im["bufferView"]]
    off=28+jlen+v.get("byteOffset",0)
    assert raw[off:off+v["byteLength"]]==image
    a=doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]]
    v=doc["bufferViews"][a["bufferView"]]
    off=28+jlen+v.get("byteOffset",0)+a.get("byteOffset",0)
    assert a["count"]==3 and a["componentType"]==5126 and a["type"]=="VEC2"
    assert [struct.unpack_from("<2f",raw,off+i*v.get("byteStride",8)) for i in range(3)]==list(map(f32,UV))


def scene_file(work, name, obj):
    out=work/(name+".json")
    out.write_text(json.dumps(obj,separators=(",",":")),encoding="utf-8")
    return out


def imported(exe, work, name, positions, metallic, solar, image=None, alpha=0.0):
    if image is None:
        image=png()
    source=work/(name+".glb")
    glb(source,positions,image,metallic,alpha=alpha)
    native=work/(name+"-imported.json")
    call(exe,work,"import","--asset",source,"--out",native)
    scene=json.loads(native.read_bytes())
    scene["camera"]={"eye":EYE,"target":[0,0,0],"fov_y_deg":FOV}
    scene["light"]={"direction":[.35,.4,.8],"color":[1,1,1],"intensity":2.5 if solar else 0}
    obj=scene["objects"][0]
    p=obj["base_color_texture"]
    assert p["alpha_factor"]==alpha and "alpha_cutoff" not in p
    assert base64.b64decode(scene["images"][p["image"]],validate=True)==image
    assert f32(obj["material"]["base_color"])==f32(FACTOR)
    assert [f32(q) for q in obj["geometry"]["uv"]]==list(map(f32,UV))
    return scene


def decode(exe, path, w, h):
    data=subprocess.check_output([exe,"-hide_banner","-loglevel","error","-threads","1","-i",str(path),
                                  "-frames:v","1","-threads","1","-f","rawvideo","-pix_fmt","gbrpf32le","-"],
                                 timeout=20)
    assert len(data)==w*h*12,(path,len(data))
    return data


def pixel(image, xy, w=W, h=H):
    x,y=xy
    at=4*(y*w+x)
    return tuple(struct.unpack_from("<f",image,at+w*h*4*k)[0] for k in (2,0,1))


def render(exe, work, name, src, solar, w=W, h=H, seed=735, options=()):
    path=work/(name+".exr")
    r=call(exe,work,"trace","--scene",src,"--exr","--out",path,
           "--width",w,"--height",h,"--samples",12,"--seed",seed,
           "--sky-strength",0 if solar else 1,"--sun-angle",.1,*options)
    assert r["backend"]=="path_trace_cpu" and r["format"]=="exr" and r["traced_samples"]==w*h*12,r
    return path


def srgb(value):
    x=value/255.0
    return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4


def constant(scene, source_rgb, use_srgb=True):
    ref=copy.deepcopy(scene)
    ref.pop("images")
    obj=ref["objects"][0]
    obj.pop("base_color_texture")
    obj["material"]["base_color"]=[f*(srgb(b) if use_srgb else b/255) for f,b in zip(FACTOR,source_rgb)]
    return ref


def certify_probe(positions, xy, expected):
    # Intersect independently with a plane then solve a Gram matrix for
    # barycentrics. All four pixel corners agree, so every camera jitter
    # in their convex footprint belongs to the same repeat cell.
    def dot(x,y):
        return sum(a*b for a,b in zip(x,y))
    def sub(x,y):
        return tuple(a-b for a,b in zip(x,y))
    a,b,c=positions
    e,f=sub(b,a),sub(c,a)
    n=tuple(e[(j+1)%3]*f[(j+2)%3]-e[(j+2)%3]*f[(j+1)%3] for j in range(3))
    g00,g01,g11=dot(e,e),dot(e,f),dot(f,f)
    denom=g00*g11-g01*g01
    step=2*math.tan(math.radians(FOV/2))/H
    cells=set()
    for dx,dy in ((0,0),(1,0),(0,1),(1,1),(.5,.5)):
        x,y=xy
        ray=((x+dx-W*.5)*step,(H*.5-y-dy)*step,-1)
        t=dot(n,sub(a,EYE))/dot(n,ray)
        p=tuple(q+t*d-r for q,d,r in zip(EYE,ray,a))
        u=(g11*dot(p,e)-g01*dot(p,f))/denom
        v=(g00*dot(p,f)-g01*dot(p,e))/denom
        b=(1-u-v,u,v)
        assert t>.04 and min(b)>.035,(xy,t,b)
        q=[sum(weight*uv[j] for weight,uv in zip(b,UV))*size for j,size in enumerate((3,2))]
        cells.add(tuple(math.floor(z) for z in q))
        assert min(abs(z-round(z)) for z in q)>.12,(xy,q)
    assert len(cells)==1
    x,y=cells.pop()
    assert y%2*3+x%3==expected,(xy,expected,x,y)
    return [x,y]


def probe_matches(a,b):
    assert all(math.isfinite(x) and x>=0 for x in a+b)
    return max(abs(x-y) for x,y in zip(a,b))


def reject_trace(exe,work,scene,args=(), ext="png"):
    dest=work/("prior."+ext)
    blank=work/("absent."+ext)
    assert not blank.exists()
    dest.write_bytes(SENTINEL)
    format_args=("--"+ext,) if ext!="png" else ()
    for out in (dest,blank):
        call(exe,work,"trace","--scene",scene,"--width",12,"--height",10,"--samples",3,
             *args,*format_args,"--out",out,rejects=CONTRACT)
    assert dest.read_bytes()==SENTINEL and not blank.exists()


def baseline_red(exe, ffmpeg, work):
    scene=imported(exe,work,"baseline-marker",REGULAR,.63,True)
    source=scene_file(work,"baseline marker",scene)
    expected=scene_file(work,"baseline scalar",constant(scene,MARKER[1]))
    data=decode(ffmpeg,render(exe,work,"baseline scalar",expected,True),W,H)
    at=ORDINARY_PROBES[1]
    certify_probe(REGULAR,at,1)
    p=pixel(data,at)
    assert max(p)>.055,(at,p)
    for fmt in ("png","exr","hdr"):
        reject_trace(exe,work,source,ext=fmt)
    print(json.dumps({"red_baseline":sha(exe.read_bytes()),"opaque_trace_refused_formats":3,
                      "scalar_visible_probe":p,"scalar_RGB_float_sha":sha(data)},indent=2))


def compare_cases(exe, ffmpeg, work):
    report={}
    cases=(("regular-metal-sun",REGULAR,ORDINARY_PROBES,.63,True),
           ("regular-diffuse-sky",REGULAR,ORDINARY_PROBES,0,False),
           ("eye-cross-metal-sky",EYE_CROSS,EYE_CROSS_PROBES,.63,False),
           ("eye-cross-diffuse-sun",EYE_CROSS,EYE_CROSS_PROBES,0,True))
    for name,vertices,probes,metal,solar in cases:
        scene=imported(exe,work,name,vertices,metal,solar)
        native=scene_file(work,name,scene)
        before=native.read_bytes()
        actual=decode(ffmpeg,render(exe,work,name,native,solar),W,H)
        cells,maximum=[],0.
        for index,(color,at) in enumerate(zip(MARKER,probes)):
            cells.append(certify_probe(vertices,at,index))
            ref=scene_file(work,name+f"-scalar-{index}",constant(scene,color))
            comparison=decode(ffmpeg,render(exe,work,name+f"-scalar-{index}",ref,solar),W,H)
            claimed,expected=pixel(actual,at),pixel(comparison,at)
            error=probe_matches(claimed,expected)
            assert error<.000055,(name,index,at,claimed,expected,error)
            maximum=max(error,maximum)
        for tag, wrong_color, gamma in (("wrong-gamma",MARKER[0],False),("wrong-cell",MARKER[3],True)):
            ref=scene_file(work,name+tag,constant(scene,wrong_color,gamma))
            wrong=decode(ffmpeg,render(exe,work,name+tag,ref,solar),W,H)
            delta=probe_matches(pixel(actual,probes[0]),pixel(wrong,probes[0]))
            assert delta>.0025,(name,tag,delta)
        assert native.read_bytes()==before
        report[name]={"tested_probes":len(probes),"max_rgb_error":maximum,"repeat_cells":cells,
                      "float_rgb_sha256":sha(actual)}
        if name=="regular-metal-sun":
            original=work/"source image roundtrip.glb"
            call(exe,work,"export","--scene",native,"--out",original)
            verify_glb(original,png(),metal,0.0)
            for tag,image,alpha in (("rgb",png(rgb=True),1),("rgba-opaque",png(tuple((*c[:3],255) for c in MARKER)),1)):
                other=imported(exe,work,tag,vertices,metal,solar,image,alpha)
                other=scene_file(work,tag,other)
                assert decode(ffmpeg,render(exe,work,tag,other,solar),W,H)==actual,tag
            for tag,ext,flags in (("opaque-sdr","png",()),("opaque-hdr","hdr",("--hdr",))):
                dest=work/(tag+"."+ext)
                result=call(exe,work,"trace","--scene",native,"--width",20,"--height",16,
                            "--samples",4,*flags,"--out",dest)
                assert result["format"]==ext and dest.stat().st_size>32
    return report


def surface(positions, color, name):
    return {"id":name,"position":[0,0,0],
            "geometry":{"kind":"mesh","positions":positions,"indices":[0,1,2,0,2,3]},
            "material":{"base_color":color,"metallic":0.0,"roughness":.68}}


def depth_and_shadow(exe, ffmpeg, work):
    white=png(((205,205,205,0),)*6)
    front=imported(exe,work,"depth-source",REGULAR,0,False,white)
    front["objects"].append(surface(((-3,-3,-.6),(3,-3,-.6),(3,3,-.6),(-3,3,-.6)),[.69,.07,.022],"rear"))
    off=copy.deepcopy(front)
    off["objects"].pop(0)
    solid=constant(front,(205,205,205))
    imgs=[decode(ffmpeg,render(exe,work,"depth-"+k,scene_file(work,"depth-"+k,s),False),W,H)
          for k,s in (("opaque",front),("solid",solid),("removed",off))]
    at=ORDINARY_PROBES[0]
    depth=[pixel(im,at) for im in imgs]
    assert probe_matches(*depth[:2])<.000055 and probe_matches(depth[0],depth[2])>.035,depth

    receive=surface(((-3,0,-3),(-3,0,3),(3,0,3),(3,0,-3)),[.72,.72,.72],"receiver")
    cover=surface(((-.48,.55,-.48),(-.48,.55,.48),(.48,.55,.48),(.48,.55,-.48)),
                  list(FACTOR),"cover")
    cover["geometry"]["uv"]=[[-.3,-.4],[-.3,1.4],[1.7,1.4],[1.7,-.4]]
    cover["base_color_texture"]={"image":0,"alpha_factor":0}
    shadow={"version":1,"images":[base64.b64encode(white).decode()],
            "camera":{"eye":[0,1.4,3.2],"target":[0,0,0],"fov_y_deg":FOV},
            "light":{"direction":[0,1,0],"color":[1,1,1],"intensity":2.5},"objects":[receive,cover]}
    ss=copy.deepcopy(shadow)
    ss.pop("images")
    ss["objects"][1].pop("base_color_texture")
    ss["objects"][1]["material"]["base_color"]=[f*srgb(205) for f in FACTOR]
    sr=copy.deepcopy(ss)
    sr["objects"].pop()
    imgs=[decode(ffmpeg,render(exe,work,"shadow-"+k,scene_file(work,"shadow-"+k,s),True),W,H)
          for k,s in (("opaque",shadow),("solid",ss),("removed",sr))]
    probe=[pixel(im,(W//2,H//2)) for im in imgs]
    assert probe_matches(*probe[:2])<.000055 and min(probe[2])>max(probe[0])+.15,probe
    return {"front_receiver_RGB":depth,"occluded_receiver_RGB":probe}


def unsupported(exe, work):
    base=imported(exe,work,"guards",REGULAR,.63,True)
    a=scene_file(work,"guard opaque",base)
    reject_trace(exe,work,a,("--denoise","--lens-radius",.04))
    mask=copy.deepcopy(base)
    mask["objects"][0]["base_color_texture"]["alpha_cutoff"]=0
    for fmt in ("png","exr","hdr"):
        reject_trace(exe,work,scene_file(work,"guard keeps-all mask",mask),("--denoise",),ext=fmt)
    normal=work/"guard normal.json"
    call(exe,work,"import","--asset",ROOT/"tests/fixtures/normal-authored-uv0.glb","--out",normal)
    reject_trace(exe,work,normal)
    for mix in (False,True):
        n=json.loads(normal.read_bytes())
        b=n["objects"][0]
        b["metallic_roughness_texture"]={"image":b["base_color_texture"]["image"]}
        if not mix:
            b.pop("base_color_texture")
        reject_trace(exe,work,scene_file(work,"guard normal and metallic "+str(mix),n))
    island=json.loads((ROOT/"examples/island.scene.json").read_bytes())
    island["images"]=base["images"]
    item=copy.deepcopy(base["objects"][0])
    item["id"]="painted-shore-test"
    island["objects"].append(item)
    a=scene_file(work,"guard water",island)
    reject_trace(exe,work,a,("--water-optics","ocean"))
    reject_trace(exe,work,a,("--water-optics","ocean","--shore-foam","island"))
    return 9


def legacy(exe, old, work):
    eq={}
    jobs=[("empty","png",["--preset","empty"],[]),
          ("studio","png",["--preset","studio"],[]),
          ("island","hdr",["--preset","island"],["--hdr"]),
          ("island","exr",["--preset","island"],["--exr"]),
          ("studio-denoise","png",["--preset","studio"],["--denoise"]),
          ("studio-adaptive","png",["--preset","studio"],["--samples","24","--adaptive-error",".08"]),
          ("island-water","png",["--preset","island"],["--water-optics","ocean"]),
          ("island-shore","png",["--preset","island"],["--water-optics","ocean","--shore-foam","island"]),
          ("forest","png",["--scene",ROOT/"examples/dense-forest.scene.json"],[])]
    for name,ext,input_args,opt in jobs:
        sizes=["--width","43","--height","27","--seed","371"]
        if "--samples" not in opt:
            sizes+=["--samples","6"]
        paths=[work/(tag+"-"+name+"."+ext) for tag in ("old","new")]
        reports=[call(bin,work,"trace",*input_args,*sizes,*opt,"--out",out)
                 for bin,out in zip((old,exe),paths)]
        assert paths[0].read_bytes()==paths[1].read_bytes(),(name,ext)
        assert reports[0]["traced_samples"]==reports[1]["traced_samples"]
        eq[name+"."+ext]=sha(paths[0].read_bytes())
    return eq


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe",type=lambda v:Path(v).resolve())
    p.add_argument("--baseline",type=lambda v:Path(v).resolve())
    p.add_argument("--expect-red",action="store_true")
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--proof-dir",type=Path,required=True)
    p.add_argument("--expected-exe-sha256")
    a=p.parse_args()
    a.proof_dir=a.proof_dir.resolve()
    a.proof_dir.mkdir(parents=True,exist_ok=True)
    if a.expected_exe_sha256:
        assert sha(a.exe.read_bytes())==a.expected_exe_sha256
    if a.expect_red:
        baseline_red(a.exe,a.ffmpeg,a.proof_dir)
        return
    result={"positive":compare_cases(a.exe,a.ffmpeg,a.proof_dir),
            "depth_and_shadow":depth_and_shadow(a.exe,a.ffmpeg,a.proof_dir),
            "typed_refusal_cases":unsupported(a.exe,a.proof_dir)}
    if a.baseline:
        result["legacy_exact_sha256"]=legacy(a.exe,a.baseline,a.proof_dir)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
