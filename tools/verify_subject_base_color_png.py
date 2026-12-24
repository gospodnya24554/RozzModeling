#!/usr/bin/env python3
"""Read-only acceptance of one approved opaque UV0 base-color PNG replacement."""
import argparse
import base64
import binascii
from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import struct
import sys
import tempfile
import time

from camera_feedback import (
    CHILD_TIMEOUT, HEIGHT, WIDTH, MAX_WORLD_COORD, FeedbackError, camera, engine_reply, member_spans, read_local,
    replace, require, sha,
)
from capture_cli_process import EXE_LIMIT, SCENE_LIMIT, CaptureError, capture_child, fingerprint, require_unchanged
from subject_feedback import (
    engine_metadata, expanded_context_mask, projected_intervals, render, spans_in_array,
)
from verify_subject_tint import Once, float32_expected, joint_difference, sides


SCHEMA = "rozz-subject-base-color-png-acceptance-v1"
MAX_OBJECTS, MAX_VERTICES, MAX_TRIANGLES = 8, 24, 36
PNG_BYTES, PNG_COUNT, PNG_TEXELS = 768 * 1024, 16, 1_048_576
GLB_BYTES = 1024 * 1024
MIN_CHANGED = 16
CAM = {"eye","target","fov_y_deg"}
LIGHT = {"direction","color","intensity"}
BASE = "base_color_texture"
MR = "metallic_roughness_texture"
NORMAL = "normal_texture"
ROLES = (BASE, MR, NORMAL)
OBJECT = {"id","position","geometry","material"}
MAT = {"base_color","roughness","metallic"}
GEO = {"kind","positions","normals","uv","indices"}
KEYS = ("full","without_target","isolated_target","empty")
GLB_CORE = {"asset","scene","buffers","scenes","nodes","meshes","materials","bufferViews","accessors"}
GLB_TEXTURE = {"images","samplers","textures"}


class EditError(FeedbackError):
    def __init__(self,status,code,message,**facts):
        super().__init__(code,message)
        self.status,self.facts=status,facts


def check(test,status,code,message,**facts):
    if not test:
        raise EditError(status,code,message,**facts)


def strict_json(raw, label):
    def fail(_):
        raise ValueError("nonfinite number")

    def values(pairs):
        result=dict(pairs)
        if len(result)!=len(pairs):
            raise ValueError("duplicate member")
        return result

    def integer(token):
        if len(token)>96:
            raise ValueError("overlong integer")
        return Decimal("-0") if token=="-0" else int(token)

    def real(token):
        if len(token)>96:
            raise ValueError("overlong decimal")
        value=Decimal(token)
        if not value.is_finite() or not -256 <= value.as_tuple().exponent <= 256:
            raise ValueError("decimal exponent outside scope")
        return value

    try:
        result=json.loads(raw.decode("utf-8-sig"),object_pairs_hook=values,
                          parse_int=integer,parse_float=real,parse_constant=fail)
        if type(result) is not dict:
            raise ValueError("expected a JSON object")
        return result
    except (ValueError,RecursionError,ArithmeticError) as exc:
        raise FeedbackError("invalid_json",f"{label}: invalid, unbounded, or duplicate JSON") from exc


def number(v, lo, hi):
    return type(v) in (int,Decimal) and lo<=v<=hi


def vector(v,n,lo,hi):
    return type(v) is list and len(v)==n and all(number(x,lo,hi) for x in v)


def same(a,b,*,native_f32=False):
    """Ignore JSON layout, never array order or numeric zero sign."""
    if type(a) in (int,Decimal) and type(b) in (int,Decimal):
        if native_f32:
            return (number(a,-128,128) and number(b,-128,128) and f32_word(a)==f32_word(b))
        return a==b and (a!=0 or Decimal(a).is_signed()==Decimal(b).is_signed())
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys()==b.keys() and all(same(v,b[k],native_f32=native_f32) for k,v in a.items())
    if type(a) is list:
        return len(a)==len(b) and all(same(v,w,native_f32=native_f32) for v,w in zip(a,b,strict=True))
    return a==b


def unpack_base64(text, maximum):
    require(type(text) is str and 0<len(text)<=((maximum+2)//3)*4,
            "embedded_profile","expected bounded standard base64 data")
    try:
        raw=base64.b64decode(text,validate=True)
    except (binascii.Error,ValueError) as exc:
        raise FeedbackError("embedded_profile","invalid embedded base64") from exc
    require(0<len(raw)<=maximum and base64.b64encode(raw).decode("ascii")==text,
            "embedded_profile","expected canonical bounded base64 data")
    return raw


def png_shape(raw):
    """Cheap native admission before any actual child can try to decode the PNG."""
    require(33<=len(raw)<=PNG_BYTES and raw[:16]==b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR",
            "png_profile","expected a bounded embedded PNG header")
    w,h,depth,color,comp,filt,interlace=struct.unpack_from(">IIBBBBB",raw,16)
    require(0<w<=1024 and 0<h<=1024 and w*h<=262_144 and depth==8 and color in (2,6)
            and comp==filt==0 and interlace in (0,1),"png_profile","expected bounded static RGB8/RGBA8 PNG")
    return w,h,3 if color==2 else 4


def f32_word(v):
    d=Decimal(v)
    return float32_expected(d.copy_abs()) | (0x80000000 if d.is_signed() else 0)


def f32(v):
    return struct.unpack("<f",struct.pack("<I",f32_word(v)))[0]


def words(values):
    return b"".join(struct.pack("<I",f32_word(v)) for v in values)


class Scene:
    def __init__(self,raw,name):
        self.doc=strict_json(raw,"native scene")
        d=self.doc
        require(d.keys()=={"version","camera","light","objects","images"}
                and type(d["version"]) is int and d["version"]==1,
                "unsupported_scene","expected a native image-bearing Scene V1 without extra controls")
        cam,light,objects,images=(d[k] for k in ("camera","light","objects","images"))
        require(type(cam) is dict and cam.keys()==CAM and type(light) is dict and light.keys()==LIGHT
                and all(vector(cam[k],3,-MAX_WORLD_COORD,MAX_WORLD_COORD) for k in ("eye","target"))
                and number(cam["fov_y_deg"],5,110) and vector(light["direction"],3,-128,128)
                and vector(light["color"],3,0,1) and number(light["intensity"],0,128),
                "unsupported_view","expected a bounded native pinhole camera and a single native directional light")
        self.view=camera({k:list(map(f32,v)) if type(v) is list else f32(v) for k,v in cam.items()})
        require(type(images) is list and 1<=len(images)<=PNG_COUNT,
                "texture_budget","expected 1..16 image slots")
        self.images=tuple(unpack_base64(im,PNG_BYTES) for im in images)
        shape=[png_shape(im) for im in self.images]
        require(sum(map(len,self.images))<=PNG_BYTES and sum(w*h for w,h,_ in shape)<=PNG_TEXELS,
                "texture_budget","encoded or decoded image table exceeds native limits")
        require(type(objects) is list and 1<=len(objects)<=MAX_OBJECTS,
                "object_budget","expected 1..8 bounded direct authored meshes")
        self.objects,self.counts,self.tangents=objects,[],[]
        ids=[]
        for obj in objects:
            require(type(obj) is dict and OBJECT<=obj.keys()<=OBJECT|set(ROLES)
                    and type(obj["id"]) is str and 0<len(obj["id"].encode("utf-8"))<=64
                    and vector(obj["position"],3,-MAX_WORLD_COORD,MAX_WORLD_COORD),
                    "object_profile","expected ordinary direct opaque static native objects")
            g,m=obj["geometry"],obj["material"]
            require(type(g) is dict and g.keys()==GEO and g["kind"]=="mesh"
                    and all(type(g[k]) is list for k in ("positions","normals","uv","indices")),
                    "geometry_profile","expected a direct authored mesh with P/N/UV0 and triangles")
            n,ni=len(g["positions"]),len(g["indices"])
            require(3<=n<=MAX_VERTICES and 3<=ni<=3*MAX_TRIANGLES and ni%3==0
                    and all(len(g[k])==n and all(vector(v,width,-bound,bound) for v in g[k])
                            for k,width,bound in (("positions",3,MAX_WORLD_COORD),("normals",3,1),("uv",2,128)))
                    and all(type(i) is int and 0<=i<n for i in g["indices"])
                    and all(len(set(g["indices"][i:i+3]))==3 for i in range(0,ni,3)),
                    "geometry_profile","mesh geometry or UV0 does not fit the direct small bounds")
            require(type(m) is dict and m.keys()==MAT and vector(m["base_color"],3,0,1)
                    and all(number(m[k],0,1) for k in ("metallic","roughness")),
                    "material_profile","expected finite ordinary RGB and metallic/roughness factors")
            tangent=b""
            for k,fields in ((BASE,{"image","alpha_factor"}),(MR,{"image"}),
                             (NORMAL,{"image","scale","tangents_f32le"})):
                if k not in obj:
                    continue
                v=obj[k]
                require(type(v) is dict and v.keys()==fields and type(v["image"]) is int and 0<=v["image"]<len(self.images),
                        "opaque_uv0_profile","only ordinary OPAQUE UV0 bindings with valid slots are admitted")
                if k==BASE:
                    require(number(v["alpha_factor"],0,1),"opaque_uv0_profile","invalid opaque alpha factor")
                elif k==NORMAL:
                    require(number(v["scale"],0,2),"normal_profile","normal map scale outside native bounds")
                    tangent=unpack_base64(v["tangents_f32le"],MAX_VERTICES*16)
                    require(len(tangent)==n*16,"normal_profile","normal frame cardinality does not match vertices")
            self.tangents.append(tangent)
            ids.append(obj["id"])
            self.counts.append((n,ni//3))
        require(len(set(ids))==len(ids) and name in ids,"object_id","expected a unique explicitly named object")
        self.target=ids.index(name)
        require(BASE in objects[self.target],"existing_base_color_required","selected object needs a saved OPAQUE base-color map")
        self.raw,self.text=raw,raw.decode("utf-8-sig")
        self.bom=raw[:3] if raw.startswith(b"\xef\xbb\xbf") else b""
        self.array=member_spans(self.text)["objects"]
        self.entries=spans_in_array(self.text[slice(*self.array)])
        require(len(self.entries)==len(ids),"invalid_json","ambiguous native object slices")

    def bytes_for(self, selection):
        if tuple(selection)==tuple(range(len(self.entries))):
            return self.raw
        array="["+",".join(self.entries[i] for i in selection)+"]"
        return self.bom+replace(self.text,[(self.array,array)]).encode("utf-8")


def transition(before, after, approved, hashes):
    left,right=before.objects[before.target],after.objects[after.target]
    old,new=left[BASE]["image"],right[BASE]["image"]
    old_bytes=before.images[old]
    check(old_bytes!=approved,"wrong_edit","png_bytes_noop","the selected map already has the exact approved PNG bytes",**hashes)
    expected_objects=list(before.objects)
    expected_objects[before.target]={**left,BASE:{**left[BASE],"image":new}}
    def unchanged(*,native_f32):
        return (same(expected_objects,after.objects,native_f32=native_f32)
                and all(same(before.doc[k],after.doc[k],native_f32=native_f32) for k in ("camera","light","version")))

    exact_numbers=unchanged(native_f32=False)
    check(exact_numbers or unchanged(native_f32=True),"wrong_edit","non_target_fields_changed",
          "scene, owner, material, geometry or unrelated binding changed",**hashes)
    check(after.images[new]==approved,"wrong_edit","target_png_mismatch",
          "candidate target does not resolve to the exact approved embedded PNG bytes",**hashes)

    users=[{"object":obj["id"],"role":r} for i,obj in enumerate(before.objects) for r in ROLES
           if (i,r)!=(before.target,BASE) and r in obj and obj[r]["image"]==old]
    desired=list(before.images)
    if approved in before.images:
        slot,method=before.images.index(approved),"reused"
    elif users:
        slot,method=len(before.images),"appended"
        desired.append(approved)
    else:
        slot,method=old,"replaced"
        desired[old]=approved
    check(new==slot,"wrong_edit","selected_slot_mismatch",
          "target doesn't use the exact expected stable image slot",**hashes)
    check(after.images==tuple(desired),"wrong_edit","image_table_changed",
          "candidate changes unrelated image bytes, slots or order",**hashes)
    w,h,n=png_shape(approved)
    return {"disposition":method,"before_image":old,"candidate_image":new,"old_slot_other_users":users,
            "before_png_sha256":sha(old_bytes),"approved_png_sha256":sha(approved),
            "candidate_embedded_png_sha256":sha(after.images[new]),"approved_png_bytes":len(approved),
            "approved_png_width":w,"approved_png_height":h,"approved_png_channels":n,
            "image_slots_before":len(before.images),"image_slots_candidate":len(after.images)},not exact_numbers


@dataclass(frozen=True)
class Mesh:
    rows: bytes
    indices: bytes
    stride: int

    def points(self):
        return [struct.unpack_from("<3f",self.rows,i) for i in range(0,len(self.rows),self.stride)]

    def faces(self):
        return struct.iter_unpack("<3H",self.indices)


def glb_need(condition,message):
    require(condition,"glb_witness",message)


def glb_document(raw):
    glb_need(len(raw)>=28 and struct.unpack_from("<4sII",raw)==(b"glTF",2,len(raw)),
             "expected actual self-contained GLB 2.0")
    n,kind=struct.unpack_from("<I4s",raw,12)
    glb_need(kind==b"JSON" and n%4==0 and 0<n<=len(raw)-28,"invalid GLB JSON component extent")
    m,kind=struct.unpack_from("<I4s",raw,20+n)
    glb_need(kind==b"BIN\0" and m%4==0 and m==len(raw)-28-n,"invalid GLB BIN component extent")
    return strict_json(raw[20:20+n],"GLB JSON"),raw[28+n:]


def actual_geometry(parts):
    data=bytearray()
    for mesh in parts:
        data+=struct.pack("<3I",mesh.stride,len(mesh.rows),len(mesh.indices))+mesh.rows+mesh.indices
    return sha(data)


def export(exe, work, path, counts, project, selection):
    dst=path.with_suffix(".glb")
    rep=engine_reply(exe,work,"export","--scene",path,"--out",dst)
    raw,_=read_local(dst,GLB_BYTES,"glb_witness")
    engine_metadata(rep,counts,dst,len(raw))
    doc,data=glb_document(raw)
    owners=[project.objects[i] for i in selection]
    peers=[{r:project.images[obj[r]["image"]] for r in ROLES if r in obj} for obj in owners]
    unique={payload for row in peers for payload in row.values()}
    n,k=len(owners),len(unique)
    glb_need(doc.keys()==GLB_CORE|(GLB_TEXTURE if k else set())
             and same(doc["asset"],{"version":"2.0","generator":"RozzModeling"})
             and type(doc["scene"]) is int and doc["scene"]==0
             and same(doc["nodes"],[{"mesh":i} for i in range(n)])
             and same(doc["scenes"],[{"nodes":list(range(n))}])
             and same(doc["buffers"],[{"byteLength":len(data)}]),"GLB must contain ordered direct static in-file meshes")
    names=("meshes","materials","bufferViews","accessors")
    extents=(n,n,2*n+k,sum(4+int(NORMAL in obj) for obj in owners))
    glb_need(all(type(doc[key]) is list and len(doc[key])==amount for key,amount in zip(names,extents,strict=True)),
             "GLB table extents do not match the direct authored meshes")
    if k:
        glb_need(same(doc["samplers"],[{"minFilter":9728,"magFilter":9728,"wrapS":10497,"wrapT":10497}])
                 and same(doc["textures"],[{"sampler":0,"source":i} for i in range(k)])
                 and same(doc["images"],[{"bufferView":2*n+i,"mimeType":"image/png"} for i in range(k)]),
                 "GLB sampler or embedded texture structure is not the expected nearest/repeat UV0")
    offset=0

    def view(i,length,**kwargs):
        nonlocal offset
        expected={"buffer":0,"byteOffset":offset,"byteLength":length,**kwargs}
        end=offset+length
        glb_need(end<=len(data) and same(doc["bufferViews"][i],expected),"invalid GLB buffer view or byte count")
        result=data[offset:end]
        offset=(end+3)&~3
        glb_need(offset<=len(data) and data[end:offset]==b"\0"*(offset-end),"invalid GLB padding")
        return result

    geo=[]
    accessor=0
    for i,source in enumerate(selection):
        obj=project.objects[source]
        g=obj["geometry"]
        nv,nt=project.counts[source]
        geom,access=doc["meshes"][i],doc["accessors"]
        t=project.tangents[source]
        stride=48 if t else 32
        a=accessor
        accessor+=4+bool(t)
        attributes={"POSITION":a,"NORMAL":a+1,"TEXCOORD_0":a+3}
        if t:
            attributes["TANGENT"]=a+4
        glb_need(same(geom,{"primitives":[{"attributes":attributes,"indices":a+2,"material":i,"mode":4}]}),
                 "GLB primitive bindings are not direct indexed triangles")
        incoming=access[a]
        glb_need(type(incoming) is dict and all(vector(incoming.get(v),3,-MAX_WORLD_COORD,MAX_WORLD_COORD)
                                               for v in ("min","max")),"invalid GLB world bounds")
        specs=[{"bufferView":2*i,"componentType":5126,"type":"VEC3","count":nv,"min":incoming["min"],"max":incoming["max"]},
               {"bufferView":2*i,"componentType":5126,"type":"VEC3","count":nv,"byteOffset":12},
               {"bufferView":2*i+1,"componentType":5123,"type":"SCALAR","count":3*nt},
               {"bufferView":2*i,"componentType":5126,"type":"VEC2","count":nv,"byteOffset":24}]
        if t:
            specs.append({"bufferView":2*i,"componentType":5126,"type":"VEC4","count":nv,"byteOffset":32})
        glb_need(same(access[a:accessor],specs),"GLB accessors do not address exact P/N/UV0/tangent/index rows")
        vertex,index=view(2*i,nv*stride,target=34962,byteStride=stride),view(2*i+1,nt*6,target=34963)
        origin=tuple(map(f32,obj["position"]))
        independently_expected=[]
        for j,(p,normal,uv) in enumerate(zip(g["positions"],g["normals"],g["uv"],strict=True)):
            world=struct.pack("<3f",*(x+f32(y) for x,y in zip(origin,p,strict=True)))
            independently_expected.append(world+words(normal)+words(uv)+t[16*j:16*(j+1)])
        require(vertex==b"".join(independently_expected) and index==struct.pack(f"<{nt*3}H",*g["indices"]),
                "glb_native_geometry_mismatch","actual GLB geometry differs from independently read native P/N/UV0/tangent/index data")
        mesh=Mesh(vertex,index,stride)
        points=mesh.points()
        glb_need(all(f32(lo)==min(axis) and f32(hi)==max(axis) for lo,hi,axis in
                     zip(incoming["min"],incoming["max"],zip(*points,strict=True),strict=True)),
                 "GLB bounds do not match the actual vertex records")
        geo.append(mesh)

    images=[]
    for i in range(k):
        entry=doc["bufferViews"][2*n+i]
        size=entry.get("byteLength") if type(entry) is dict else None
        glb_need(type(size) is int and 0<size<=PNG_BYTES,"invalid GLB PNG view extent")
        images.append(view(2*n+i,size))
    glb_need(offset==len(data) and set(images)==unique,"GLB includes omitted, extra or changed PNG bytes")
    for obj,material,roles in zip(owners,doc["materials"],peers,strict=True):
        authored=obj["material"]
        glb_need(type(material) is dict and material.keys()==({"pbrMetallicRoughness","normalTexture"} if NORMAL in roles
                                                              else {"pbrMetallicRoughness"}),
                 "GLB material is not the expected OPAQUE profile")
        pbr=material["pbrMetallicRoughness"]
        expected_keys={"baseColorFactor","roughnessFactor","metallicFactor"}
        if BASE in roles:
            expected_keys.add("baseColorTexture")
        if MR in roles:
            expected_keys.add("metallicRoughnessTexture")
        glb_need(type(pbr) is dict and pbr.keys()==expected_keys and vector(pbr["baseColorFactor"],4,0,1)
                 and all(number(pbr[z],0,1) for z in ("roughnessFactor","metallicFactor")),
                 "GLB base and scalar PBR factor layout changed")
        alpha=obj[BASE]["alpha_factor"] if BASE in roles else 1
        glb_need(words(pbr["baseColorFactor"])==words([*authored["base_color"],alpha])
                 and words([pbr["roughnessFactor"],pbr["metallicFactor"]])==words([authored["roughness"],authored["metallic"]]),
                 "GLB PBR factors differ from native factors")
        for role,info in ((BASE,pbr.get("baseColorTexture")),(MR,pbr.get("metallicRoughnessTexture")),
                          (NORMAL,material.get("normalTexture"))):
            if role not in roles:
                continue
            keys={"index"} if role==BASE else {"index","texCoord"}
            if role==NORMAL:
                keys.add("scale")
            glb_need(type(info) is dict and info.keys()==keys and type(info["index"]) is int and 0<=info["index"]<k
                     and (role==BASE or (type(info["texCoord"]) is int and info["texCoord"]==0))
                     and (role!=NORMAL or (number(info["scale"],0,2) and words([info["scale"]])==words([obj[role]["scale"]])))
                     and images[info["index"]]==roles[role],
                     "GLB material does not bind the exact native embedded PNG to its original owner/role")
    return tuple(geo),sha(raw)


class Controls:
    def __init__(self,exe,work):
        self.exe,self.work=exe,work
        self.paths,self.glbs,self.frames={},{},{}
        self.deadline=time.monotonic()+30

    def within_budget(self):
        require(time.monotonic()<=self.deadline,"evidence_budget","actual GLB/CPU observations exceeded the local evidence deadline")

    def path(self, raw):
        if raw not in self.paths:
            p=self.work/f"view-{len(self.paths)}.scene.json"
            p.write_bytes(raw)
            self.paths[raw]=p
        return self.paths[raw]

    def inspect_native_numbers(self, project, counts):
        # Full native inspect can contain the base64 table. Bound it separately
        # and call it only when the writer has re-encoded a numeric token.
        self.within_budget()
        p=self.path(project.raw)
        try:
            out=capture_child([self.exe,"inspect","--scene",str(p)],cwd=self.work,
                              timeout=CHILD_TIMEOUT,limit=SCENE_LIMIT+64*1024)
        except CaptureError as exc:
            raise FeedbackError("native_inspect","could not bound the native numeric inspection") from exc
        self.within_budget()
        require(out.returncode==0 and not out.stderr,"native_inspect","native inspection did not accept the saved project")
        doc=strict_json(out.stdout,"native numeric inspection")
        require(doc.get("ok") is True and doc.get("command")=="inspect" and type(doc.get("geometry")) is dict
                and all(type(doc["geometry"].get(k)) is int and doc["geometry"][k]==v
                        for k,v in zip(("meshes","vertices","triangles"),counts,strict=True))
                and same(doc.get("scene"),project.doc,native_f32=True),"native_numeric_mismatch",
                "the engine did not confirm the independently rounded native numeric values")

    def glb(self, raw, counts, project, selection):
        if not selection:
            return (),None  # the static GLB writer deliberately refuses empty geometry
        p=self.path(raw)
        if p not in self.glbs:
            self.within_budget()
            self.glbs[p]=export(self.exe,self.work,p,counts,project,selection)
            self.within_budget()
        return self.glbs[p]

    def frame(self, raw, counts):
        p=self.path(raw)
        if p not in self.frames:
            self.within_budget()
            frame=render(self.exe,self.work,p,counts)
            self.within_budget()
            require(frame[0]["channels"]==3 and len(frame[1])==WIDTH*HEIGHT*3,
                    "frame_encoding","expected actual ordinary CPU RGB8 samples")
            self.frames[p]=frame
        return self.frames[p]


def context_meshes(meshes):
    points,faces=[],[]
    for m in meshes:
        base=len(points)
        points.extend(m.points())
        faces.extend(tuple(base+i for i in face) for face in m.faces())
    return points,faces


def diagnose(engine,before,candidate,name,png):
    exe=fingerprint(engine,expected=None,limit=EXE_LIMIT)
    paths=tuple(p.expanduser().absolute() for p in (before,candidate,png))
    limits=(SCENE_LIMIT,SCENE_LIMIT,PNG_BYTES)
    inputs=tuple(read_local(p,limit,k) for p,limit,k in zip(paths,limits,
                 ("before_input","candidate_input","approved_input"),strict=True))
    one,two,approved=(pair[0] for pair in inputs)
    png_shape(approved)
    a=Scene(one,name)
    try:
        b=Scene(two,name)
    except (FeedbackError,ValueError,RecursionError,ArithmeticError) as exc:
        raise EditError("wrong_edit","candidate_outside_profile","candidate is not the same bounded opaque native mesh scope") from exc
    hashes={"before_sha256":sha(one),"candidate_sha256":sha(two)}
    changed,inspect_precision=transition(a,b,approved,hashes)
    all_rows=tuple(range(len(a.objects)))
    choices=(all_rows,tuple(i for i in all_rows if i!=a.target),(a.target,),())
    groups=(sides(a),sides(b))
    with tempfile.TemporaryDirectory(prefix="rozz-subject-color-png-") as temp:
        pool=Controls(exe["path"],Path(temp).resolve())
        if inspect_precision:
            for native,spec in zip((a,b),groups,strict=True):
                pool.inspect_native_numbers(native,spec[0][1])
        samples=[]
        for native,spec in zip((a,b),groups,strict=True):
            rows=tuple(pool.glb(*v,native,sel) for v,sel in zip(spec[:3],choices[:3],strict=True))
            (full,_),(retained,_),(isolated,_)=rows
            require(retained==tuple(x for i,x in enumerate(full) if i!=native.target) and isolated==(full[native.target],),
                    "glb_control_partition","actual GLB controls did not preserve the exact per-object geometry partition")
            samples.append(rows)
        ga,gb=samples
        require(all(x[0]==y[0] for x,y in zip(ga,gb,strict=True)),"generated_geometry_changed",
                "actual before/candidate P/N/UV0/tangent and index rows changed")
        full_rgb,updated_rgb=[dict(zip(KEYS,(pool.frame(*v) for v in spec),strict=True)) for spec in groups]
        require(len({frame[2] for group in (full_rgb,updated_rgb) for frame in group.values()})==1,
                "frame_encoding","actual paired CPU captures disagree on the output encoding")
        point,faces=context_meshes(ga[1][0])
        evidence=joint_difference(full_rgb,updated_rgb,projected_intervals(ga[2][0][0].points(),a.view),
                                  expanded_context_mask(projected_intervals(point,a.view),faces))
        pool.within_budget()
    for p,limit,(raw,stamp) in zip(paths,limits,inputs,strict=True):
        require(read_local(p,limit,"source_changed") == (raw,stamp),"source_changed","a scene or approved PNG changed during observation")
    require_unchanged(exe,limit=EXE_LIMIT)
    extra={"authored_edit_verified":True,"unchanged_native_fields_exact":True,"same_authored_camera_light":True,
           "native_numeric_reencoding_inspected":inspect_precision,
           "transition":changed,"evidence":evidence,
           "actual_glb":{"geometry_and_control_partition_exact":True,"per_mesh_material_and_embedded_roles_match_native":True,
                         "geometry_sha256":actual_geometry(ga[0][0]),
                         "before_glb_sha256":dict(zip(KEYS[:3],(v[1] for v in ga),strict=True)),
                         "candidate_glb_sha256":dict(zip(KEYS[:3],(v[1] for v in gb),strict=True))},**hashes}
    check(all(evidence["controls"][k]["visibility_status"]=="visible_lower_bound" for k in ("before","after")),
          "inconclusive","target_not_certified_both","exact PNG replacement, but subject visibility could not be certified in both views",**extra)
    check(evidence["jointly_certified_target_rgb_changed_pixels"]>=MIN_CHANGED,"inconclusive","insufficient_target_rgb_change",
          "exact PNG replacement, but too few jointly certified target pixels change in the two CPU frames",**extra)
    check(evidence["unattributed_full_rgb_changed_pixels"]==0,"inconclusive","unattributed_rgb_changes",
          "not every full-frame RGB change is jointly certified to the selected object",**extra)
    return {"ok":True,"schema":SCHEMA,"scope":"single_existing_opaque_uv0_base_color_png_replacement_fixed_cpu_view",
            "status":"verified_edit","object":name,"field":BASE,"engine_sha256":exe["sha256"],"dimensions":[WIDTH,HEIGHT],
            "publication":None,"unmeasured":{"depth":None,"occlusion":None,"aesthetic_quality":None,"total_visibility":None,
                                              "live_window":None,"physical_gpu":None,"native_windows":None,"ue5":None},**extra}


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for flag in ("--engine","--before","--candidate","--png"):
        parser.add_argument(flag,type=Path,required=True,action=Once)
    parser.add_argument("--object",required=True,action=Once)
    args=parser.parse_args()
    try:
        result=diagnose(args.engine,args.before,args.candidate,args.object,args.png)
    except (ValueError,OSError,RecursionError,ArithmeticError,struct.error) as exc:
        status=exc.status if isinstance(exc,EditError) else "inconclusive"
        details=exc.facts if isinstance(exc,EditError) else {}
        code=exc.code if isinstance(exc,FeedbackError) else "local_evidence_unavailable"
        print(json.dumps({"ok":False,"status":status,"schema":SCHEMA,"code":code,"message":str(exc),
                          "publication":None,**details},ensure_ascii=True,allow_nan=False),file=sys.stderr)
        return 2 if status=="wrong_edit" else 3
    print(json.dumps(result,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":")))
    return 0


if __name__=="__main__":
    sys.exit(main())
