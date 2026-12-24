#!/usr/bin/env python3
"""Compose bounded native opaque UV0 mesh context without losing authored slots or rows."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time

from camera_feedback import (
    HEIGHT, WIDTH, FeedbackError, member_spans, no_link, prepared_destination, publish,
    read_local, replace, require, sha, skip_ws, stamp,
)
from capture_cli_process import EXE_LIMIT, SCENE_LIMIT
from subject_feedback import counts_for, render, spans_in_array
from verify_subject_base_color_png import (
    BASE, CAM, GEO, LIGHT, MAT, MR, NORMAL, OBJECT, PNG_BYTES, PNG_COUNT, PNG_TEXELS, ROLES,
    MAX_OBJECTS, MAX_TRIANGLES, MAX_VERTICES, actual_geometry, export, number, png_shape, same,
    strict_json, unpack_base64, vector,
)
from verify_subject_tint import Once


SCHEMA="rozz-compose-native-context-v1"
WANT_SOURCE_MAX=2
SECONDS=45
BLOCK=64*1024
TOP={"version","camera","light","objects"}
BINDINGS=((BASE,{"image","alpha_factor"}),(MR,{"image"}),(NORMAL,{"image","scale","tangents_f32le"}))


def release(fd):
    try:
        os.close(fd)
    except OSError:
        pass    # No cleanup error can undo an already-verified successful link.


@dataclass(frozen=True)
class PinnedLeaf:
    path: Path
    fd: int
    identity: tuple
    limit: int

    def check(self,code):
        try:
            on_path=self.path.lstat()
            opened=os.fstat(self.fd)
            require(no_link(on_path) and stat.S_ISREG(opened.st_mode)
                    and stamp(opened)==stamp(on_path)==self.identity,code,
                    "local file identity or contents changed",invalid=True)
        except OSError as exc:
            raise FeedbackError(code,"cannot recheck the pinned local file",invalid=True) from exc

    def capture(self, code, *, digest_only=False):
        self.check(code)
        total=0
        data=hashlib.sha256() if digest_only else bytearray()
        size=self.identity[3]
        try:
            while total<size:
                part=os.pread(self.fd,min(BLOCK,size-total),total)
                require(bool(part),code,"local file ended within its pinned extent",invalid=True)
                if digest_only:
                    data.update(part)
                else:
                    data.extend(part)
                total+=len(part)
            require(not os.pread(self.fd,1,total) and 0<total<=self.limit,code,
                    "local file changed size during capture",invalid=True)
        except OSError as exc:
            raise FeedbackError(code,"cannot read the bounded pinned local file",invalid=True) from exc
        self.check(code)
        return data.hexdigest() if digest_only else bytes(data)

    def executable_path(self):
        by_fd=f"/proc/{os.getpid()}/fd/{self.fd}"
        try:
            require(stamp(os.stat(by_fd))==self.identity,"engine_input","cannot execute the descriptor-pinned local engine",invalid=True)
        except OSError as exc:
            raise FeedbackError("engine_input","cannot execute the descriptor-pinned local engine",invalid=True) from exc
        return by_fd


def pin(stack,path,maximum,code,*,engine=False):
    path=path.expanduser().absolute()
    require(".." not in path.parts,code,"choose an ordinary local path without parent traversal",invalid=True)
    try:
        if engine:
            path=path.resolve(strict=True)
        visible=path.lstat()
        require(no_link(visible) and stat.S_ISREG(visible.st_mode) and 0<visible.st_size<=maximum,code,
                "expected an ordinary nonempty local file inside its byte limit",invalid=True)
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
        stack.callback(release,fd)
        got=PinnedLeaf(path,fd,stamp(visible),maximum)
        got.check(code)
    except OSError as exc:
        raise FeedbackError(code,"could not pin an ordinary readable local file",invalid=True) from exc
    return got


class Project:
    """Strict bounded native mesh subset; all projected rows are independently rechecked by actual export."""
    def __init__(self,raw):
        self.doc=strict_json(raw,"native scene")
        d=self.doc
        require(TOP<=d.keys()<=TOP|{"images"} and type(d["version"]) is int and d["version"]==1,
                "unsupported_scene","expected a native Scene V1 with no rig, terrain attachments or extra controls",invalid=True)
        cam,light,objects=d["camera"],d["light"],d["objects"]
        require(type(cam) is dict and cam.keys()==CAM and type(light) is dict and light.keys()==LIGHT
                and all(vector(cam[k],3,-128,128) for k in ("eye","target")) and number(cam["fov_y_deg"],5,150)
                and vector(light["direction"],3,-128,128) and vector(light["color"],3,0,1) and number(light["intensity"],0,100),
                "view_profile","expected a finite authored pinhole camera and a single native directional light",invalid=True)
        image=d.get("images",[])
        require(type(image) is list and len(image)<=PNG_COUNT,"texture_budget","native image slot budget exceeded",invalid=True)
        self.images=tuple(unpack_base64(v,PNG_BYTES) for v in image)
        self.shapes=tuple(png_shape(im) for im in self.images)
        require(sum(map(len,self.images))<=PNG_BYTES and sum(w*h for w,h,_ in self.shapes)<=PNG_TEXELS,
                "texture_budget","native scene image bytes or texels exceed the image table budget",invalid=True)
        require(type(objects) is list and 1<=len(objects)<=MAX_OBJECTS,"object_budget","expected 1..8 small direct UV0 meshes",invalid=True)
        self.objects,self.counts,self.tangents=objects,[],[]
        ids=[]
        for obj in objects:
            require(type(obj) is dict and OBJECT<=obj.keys()<=OBJECT|set(ROLES) and type(obj["id"]) is str
                    and 0<len(obj["id"].encode("utf-8"))<=64 and vector(obj["position"],3,-128,128),
                    "object_profile","expected an ordinary opaque direct static object without extra controls",invalid=True)
            geo,m=obj["geometry"],obj["material"]
            require(type(geo) is dict and geo.keys()==GEO and geo["kind"]=="mesh"
                    and all(type(geo[k]) is list for k in ("positions","normals","uv","indices")),
                    "geometry_profile","expected a direct authored mesh with position, normals, UV0 and triangle indices",invalid=True)
            nv,nidx=len(geo["positions"]),len(geo["indices"])
            require(3<=nv<=MAX_VERTICES and 3<=nidx<=3*MAX_TRIANGLES and nidx%3==0
                    and all(len(geo[k])==nv and all(vector(row,w,-limit,limit) for row in geo[k]) for k,w,limit in
                            (("positions",3,128),("normals",3,1),("uv",2,128)))
                    and all(type(i) is int and 0<=i<nv for i in geo["indices"])
                    and all(len(set(geo["indices"][i:i+3]))==3 for i in range(0,nidx,3)),
                    "geometry_profile","authored mesh rows do not fit the small direct P/N/UV0/triangle profile",invalid=True)
            require(type(m) is dict and m.keys()==MAT and vector(m["base_color"],3,0,1)
                    and all(number(m[k],0,1) for k in ("metallic","roughness")),
                    "material_profile","base, roughness and metallic need ordinary finite scalar factors",invalid=True)
            tangent=b""
            for k,fields in BINDINGS:
                if k not in obj:
                    continue
                v=obj[k]
                require(type(v) is dict and v.keys()==fields and type(v["image"]) is int and 0<=v["image"]<len(self.images),
                        "opaque_profile","only ordinary OPAQUE RGB(A)8 UV0 roles with explicit local slots are admitted",invalid=True)
                if k==BASE:
                    require(number(v["alpha_factor"],0,1),"opaque_profile","invalid authored base factor",invalid=True)
                elif k==NORMAL:
                    require(number(v["scale"],0,2),"normal_profile","invalid authored normal scale",invalid=True)
                    tangent=unpack_base64(v["tangents_f32le"],MAX_VERTICES*16)
                    require(len(tangent)==nv*16,"normal_profile","expected one authored tangent per vertex",invalid=True)
            self.tangents.append(tangent)
            self.counts.append((nv,nidx//3))
            ids.append(obj["id"])
        require(len(set(ids))==len(ids),"object_id_collision","native source contains duplicate object IDs",invalid=True)
        self.raw,self.text=raw,raw.decode("utf-8-sig")
        self.bom=raw[:3] if raw.startswith(b"\xef\xbb\xbf") else b""
        self.sections=member_spans(self.text)
        self.entries=spans_in_array(self.section("objects"))
        self.image_entries=spans_in_array(self.section("images")) if "images" in d else []
        require(len(self.entries)==len(self.objects) and len(self.image_entries)==len(self.images),"invalid_json",
                "native authored array offsets are ambiguous",invalid=True)

    def section(self,key):
        return self.text[slice(*self.sections[key])]


@dataclass(frozen=True)
class SelectedDonor:
    path: Path
    id_list: str


@dataclass(frozen=True)
class Selection:
    object_rows: tuple
    image_slots: tuple
    requested: tuple | None


def selected_ids(text):
    require(type(text) is str and 0<len(text)<=MAX_OBJECTS*65,"invalid_selection_ids",
            "provide a comma-separated explicit native ID list",invalid=True)
    ids=tuple(text.split(","))
    require(1<=len(ids)<=MAX_OBJECTS and len(set(ids))==len(ids),"invalid_selection_ids",
            "provide one to eight distinct native IDs without repeated or empty comma fields",invalid=True)
    for value in ids:
        require(value not in ("", ".", "..") and not value.startswith("-")
                and all(c.isalnum() or c in "_.-" for c in value) and len(value.encode("utf-8"))<=64,
                "invalid_selection_ids","each selected ID must be an unambiguous exact native ID, without spaces or a leading dash",invalid=True)
    return ids


def plan_for(src, ids=None):
    if ids is None:
        return Selection(tuple(range(len(src.objects))),tuple(range(len(src.images))),None)
    rows={obj["id"]:i for i,obj in enumerate(src.objects)}
    require(all(name in rows for name in ids),"unknown_selected_object", "a selected ID is not in its explicitly named donor",invalid=True)
    indexes=tuple(rows[name] for name in ids)
    closure=tuple(sorted({src.objects[i][role]["image"] for i in indexes for role in ROLES if role in src.objects[i]}))
    return Selection(indexes,closure,ids)


def remap_tokens(entry, offset, mapping=None):
    if offset==0 and mapping is None:
        return entry
    roles=member_spans(entry)
    edits=[]
    for key in ROLES:
        if key in roles:
            a,b=roles[key]
            lo,hi=member_spans(entry[a:b])["image"]
            slot=int(entry[a+lo:a+hi])
            mapped=slot+offset if mapping is None else mapping[slot]
            require(type(mapped) is int,"native_merge_mismatch","a selected authored role has no retained image slot")
            if mapped!=slot:
                edits.append(((a+lo,a+hi),str(mapped)))
    return replace(entry,edits)


def extend_array(raw, incoming, prior):
    require(raw.startswith("[") and raw.endswith("]"),"invalid_json","expected an exact native array span",invalid=True)
    if not incoming:
        return raw
    return raw[:-1]+("," if prior else "")+",".join(incoming)+"]"


def merge(projects, plans=None):
    base,*donors=projects
    if plans is None:
        plans=tuple(plan_for(src) for src in projects)
    entries=tuple((src,plan) for src,plan in zip(projects,plans,strict=True))
    keys=[src.objects[row]["id"] for src,plan in entries for row in plan.object_rows]
    require(len(keys)<=MAX_OBJECTS,"object_budget","composition would exceed eight direct UV0 meshes",invalid=True)
    require(len(set(keys))==len(keys),"object_id_collision","an object ID is already present; rename it explicitly in its source project",invalid=True)
    material_pngs=tuple(src.images[i] for src,plan in entries for i in plan.image_slots)
    image_count=len(material_pngs)
    image_bytes=sum(map(len,material_pngs))
    texels=sum(src.shapes[i][0]*src.shapes[i][1] for src,plan in entries for i in plan.image_slots)
    require(image_count<=PNG_COUNT and image_bytes<=PNG_BYTES and texels<=PNG_TEXELS,
            "texture_budget","complete native composition would exceed the image slot, PNG byte or texel budget",invalid=True)
    expected={**base.doc,"objects":list(base.objects)}
    if image_count or "images" in base.doc:
        expected["images"]=list(base.doc.get("images",[]))
    image_offset=len(base.images)
    donor_entries,donor_images=[],[]
    slots=[list(range(image_offset))]
    for source,plan in zip(donors,plans[1:],strict=True):
        mapping=[None]*len(source.images)
        for shift,index in enumerate(plan.image_slots):
            mapping[index]=image_offset+shift
        donor_entries.extend(remap_tokens(source.entries[row],0,mapping) for row in plan.object_rows)
        donor_images.extend(source.image_entries[i] for i in plan.image_slots)
        slots.append(mapping)
        if plan.image_slots:
            expected["images"].extend(source.doc["images"][i] for i in plan.image_slots)
        # Independent typed composition is not built from the text rewrite.
        for row in plan.object_rows:
            src=source.objects[row]
            dst=dict(src)
            for role in ROLES:
                if role in src:
                    dst[role]={**src[role],"image":mapping[src[role]["image"]]}
            expected["objects"].append(dst)
        image_offset+=len(plan.image_slots)
    edits=[(base.sections["objects"],extend_array(base.section("objects"),donor_entries,len(base.entries)))]
    if donor_images:
        if "images" in base.sections:
            edits.append((base.sections["images"],extend_array(base.section("images"),donor_images,len(base.images))))
        else:
            insert=skip_ws(base.text,0)+1
            edits.append(((insert,insert),'"images":['+','.join(donor_images)+'],'))
    payload=base.bom+replace(base.text,edits).encode("utf-8")
    require(0<len(payload)<=SCENE_LIMIT,"native_size_budget","the authored composite text exceeds the native save limit",invalid=True)
    candidate=Project(payload)
    native_proof=(same(candidate.doc,expected) and candidate.entries==base.entries+donor_entries
                  and candidate.image_entries==base.image_entries+donor_images
                  and candidate.images==material_pngs
                  and all(candidate.section(k)==base.section(k) for k in ("camera","light")))
    require(native_proof,"native_merge_mismatch","composed native spans or independent slot/owner mapping disagree")
    # From the freshly parsed output, independently guard that each selected
    # donor's published slots are exactly its selected owners' live bindings.
    output_row=0
    for plan,mapping in zip(plans,slots,strict=True):
        last=output_row+len(plan.object_rows)
        if plan.requested is not None:
            live={o[role]["image"] for o in candidate.objects[output_row:last] for role in ROLES if role in o}
            require(live=={i for i in mapping if i is not None},"selected_closure_mismatch",
                    "the selected owners do not use exactly their retained image slots")
        output_row=last
    return candidate,slots


def within_time(end):
    require(time.monotonic()<=end,"evidence_budget","local composition evidence exceeded its bounded deadline")


def witness(exe, work, sources, candidate, end, plans=None):
    combined=tuple(sources)+(candidate,)
    originals=[]
    glbs=[]
    paths=[]
    for i,src in enumerate(combined):
        name=f"source-{i}" if i<len(sources) else "composed"
        path=work/(name+".scene.json")
        path.write_bytes(src.raw)
        sel=tuple(range(len(src.objects)))
        counts=counts_for(src,sel)
        within_time(end)
        meshes,digest=export(exe,work,path,counts,src,sel)
        within_time(end)
        originals.append(meshes)
        glbs.append(digest)
        paths.append(path)
    # Every complete donor was exported and validated above, including the
    # omitted objects and image slots. Only then take the exact requested rows.
    if plans is None:
        joined=tuple(v for group in originals[:-1] for v in group)
    else:
        joined=tuple(group[i] for group,plan in zip(originals[:-1],plans,strict=True) for i in plan.object_rows)
    require(joined==originals[-1],"glb_partition_mismatch",
            "actual composed GLB does not preserve the exact partition of world P/N/UV0/tangent/index rows")
    frames=[]
    for path,src in ((paths[0],sources[0]),(paths[-1],candidate)):
        counts=counts_for(src,tuple(range(len(src.objects))))
        within_time(end)
        frame=render(exe,work,path,counts)
        within_time(end)
        require(frame[0]["channels"]==3 and len(frame[1])==WIDTH*HEIGHT*3,
                "cpu_artifact","expected actual ordinary fixed software RGB8 output")
        frames.append(frame)
    left,right=frames
    require(left[2]==right[2],"cpu_artifact","composed and base actual CPU output color encodings differ")
    before_px,after_px=left[1],right[1]
    changed=sum(before_px[i:i+3]!=after_px[i:i+3] for i in range(0,len(before_px),3))
    return {"exact_glb_mesh_partition":True,"exact_glb_material_factors_and_resolved_png_roles":True,
            "native_object_and_image_spans_exact_except_donor_role_indices":True,"base_camera_light_bytes_exact":True,
            "source_glb_sha256":glbs[:-1],"composed_glb_sha256":glbs[-1],"actual_glb_geometry_sha256":actual_geometry(joined),
            "cpu_dimensions":[WIDTH,HEIGHT],"decoded_cpu_rgb_sha256":right[0]["pixel_sha256"],
            "decoded_base_cpu_rgb_sha256":left[0]["pixel_sha256"],"base_vs_composed_rgb_difference_pixels":changed}


def compose(engine, base, donors, out):
    require(sys.platform.startswith("linux"),"local_platform","native context publication requires local Linux",invalid=True)
    require(type(donors) in (tuple,list) and 1<=len(donors)<=WANT_SOURCE_MAX,"source_count",
            "provide one base and one or two ordered native add scenes",invalid=True)
    target=prepared_destination(out)
    require(target is not None,"output_path","choose an explicit new output .scene.json name",invalid=True)
    paths=[base]
    selectors=[None]
    for value in donors:
        if isinstance(value,SelectedDonor):
            paths.append(value.path)
            selectors.append(selected_ids(value.id_list))
        else:
            paths.append(value)
            selectors.append(None)
    with ExitStack() as stack:
        proc=pin(stack,engine,EXE_LIMIT,"engine_input",engine=True)
        sources=[pin(stack,p,SCENE_LIMIT,"scene_input") for p in paths]
        require(len({p.identity[:2] for p in sources})==len(sources),"input_alias",
                "base and each add scene must be different local files",invalid=True)
        binary_sha=proc.capture("engine_input",digest_only=True)
        physical_exe=proc.executable_path()
        inputs=[leaf.capture("scene_input") for leaf in sources]
        projects=[Project(raw) for raw in inputs]
        plans=tuple(plan_for(proj,ids) for proj,ids in zip(projects,selectors,strict=True))
        candidate,slots=merge(projects,plans)
        end=time.monotonic()+SECONDS
        with tempfile.TemporaryDirectory(prefix="rozz-compose-native-context-") as temp:
            proof=witness(physical_exe,Path(temp).resolve(),projects,candidate,end,plans)
        sources_seen=[]
        owners=[]
        for i,(src,raw,mapping,plan) in enumerate(zip(projects,inputs,slots,plans,strict=True)):
            picked=[src.objects[row] for row in plan.object_rows]
            snap={"source_sha256":sha(raw),"source_bytes":len(raw),"camera_light_adopted":i==0,
                  "object_ids":[o["id"] for o in picked],"image_index_map":mapping,
                  "image_sha256":[sha(image) for image in src.images]}
            if plan.requested is not None:
                snap["selection"]={"mode":"explicit_named","requested_object_ids":list(plan.requested),
                                   "omitted_object_ids":[o["id"] for row,o in enumerate(src.objects) if row not in plan.object_rows],
                                   "retained_source_image_slots":list(plan.image_slots),
                                   "omitted_source_image_slots":[j for j in range(len(src.images)) if mapping[j] is None]}
            sources_seen.append(snap)
            for owner in picked:
                roles={k:{"source_image":owner[k]["image"],"output_image":mapping[owner[k]["image"]],
                          "png_sha256":sha(src.images[owner[k]["image"]])} for k in ROLES if k in owner}
                owners.append({"id":owner["id"],"source":i,"roles":roles})

        def verify():
            require(proc.capture("engine_changed",digest_only=True)==binary_sha,"engine_changed",
                    "the exact local engine changed before publication",invalid=True)
            for leaf,old in zip(sources,inputs,strict=True):
                require(leaf.capture("source_changed")==old,"source_changed","an input scene changed before publication",invalid=True)
            for leaf in sources:
                leaf.check("source_changed")
            proc.check("engine_changed")
            within_time(end)

        result={"ok":True,"schema":SCHEMA,"scope":"local_native_opaque_direct_uv0_mesh_context",
                "status":"published","engine_sha256":binary_sha,"sources":sources_seen,"objects":owners,"proof":proof,
                "unmeasured":{"raw_depth":None,"sampled_depth":None,"full_ownership_mask":None,"visual_quality":None,
                              "designed_visibility":None,"live_window":None,"physical_gpu":None,"native_windows":None,"ue5":None},
                "publication":{"path":str(target[0]),"bytes":len(candidate.raw),"sha256":sha(candidate.raw)}}
        within_time(end)
        publish(candidate.raw,target,verify)
        return result


class AddSelected(argparse.Action):
    def __call__(self,parser,namespace,values,option_string=None):
        path,ids=values
        existing=getattr(namespace,self.dest,None)
        setattr(namespace,self.dest,[*(existing or []),SelectedDonor(Path(path),ids)])


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for flag in ("--engine","--base","--out"):
        parser.add_argument(flag,type=Path,required=True,action=Once)
    parser.add_argument("--add",type=Path,action="append",dest="donors",metavar="DONOR.scene.json")
    parser.add_argument("--add-selected",action=AddSelected,nargs=2,dest="donors",metavar=("DONOR.scene.json","ID[,ID...]"))
    args=parser.parse_args()
    if not args.donors:
        parser.error("the following arguments are required: --add or --add-selected")
    try:
        result=compose(args.engine,args.base,args.donors,args.out)
    except (ValueError,OSError,RecursionError,ArithmeticError) as exc:
        code=exc.code if isinstance(exc,FeedbackError) else "local_evidence_unavailable"
        print(json.dumps({"ok":False,"status":"not_published","schema":SCHEMA,"code":code,"message":str(exc),"publication":None},
                         ensure_ascii=True,allow_nan=False),file=sys.stderr)
        return 2 if isinstance(exc,FeedbackError) and exc.invalid else 3
    print(json.dumps(result,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":")))
    return 0


if __name__=="__main__":
    sys.exit(main())
