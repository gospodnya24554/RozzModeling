#!/usr/bin/env python3
"""Read-only, same-view CPU evidence for one named subject among simple opaque objects."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
import tempfile

from camera_feedback import (
    EDGES, HEIGHT, MAX_PNG, MAX_WORLD_COORD, PLY_HEADER, WIDTH, FeedbackError,
    camera, dot, engine_reply, member_spans, read_local, replace, require, sha, skip_ws, sub,
)
from capture_cli_process import CaptureError, EXE_LIMIT, SCENE_LIMIT, fingerprint, require_unchanged
from reference_scene_png import decoded_reference_rgb
from verify_reference_suite import json_object


SCHEMA = "rozz-subject-feedback-v1"
MAX_OBJECTS = 8
MAX_PLY = 16 * 1024
VTX = struct.Struct("<6f")         # authored/exported world P/N, no UV or extra data
FACE = struct.Struct("<B3I")
MIN_LOOK_DEPTH = 0.10
COORD_PAD = 0.01                  # conservative camera-space P uncertainty in metres
LENS_REL_PAD = 0.0001
PIXEL_PAD = 3.0
CONTROL_IDS = ("full", "without_target", "isolated_target", "empty")


def spans_in_array(text):
    """Object byte-preserving slices, after the strict JSON pass has succeeded."""
    decoder = json.JSONDecoder()
    at = skip_ws(text, 0)
    require(text[at:at+1] == "[", "subject_scope", "expected a native object array")
    at = skip_ws(text, at+1)
    entries = []
    while text[at:at+1] != "]":
        _, end = decoder.raw_decode(text, at)
        entries.append(text[at:end])
        at = skip_ws(text, end)
        if text[at:at+1] == "]":
            break
        require(text[at:at+1] == ",", "invalid_scene", "ambiguous object array boundary")
        at = skip_ws(text, at+1)
    return entries


def admitted_geometry(obj):
    g = obj["geometry"]
    require(type(g) is dict, "unsupported_geometry", "expected a direct box or single authored triangle")
    if g.get("kind") == "box":
        require(g.keys() == {"kind","size"}, "unsupported_geometry", "expected a direct procedural box")
        return 24, 12
    pos, normals, ix = (g.get(k) for k in ("positions","normals","indices"))
    require(g.get("kind") == "mesh" and g.keys() <= {"kind","positions","normals","indices","uv"}
            and all(type(v) is list and len(v) == 3 for v in (pos,normals,ix))
            and all(type(v) is int for v in ix) and set(ix) == {0,1,2}
            and g.get("uv",[]) == [],
            "unsupported_geometry", "expected one direct triangle with three normals; no UV, blends or seams")
    return 3, 1


class Scene:
    def __init__(self, raw, target):
        doc = json_object(raw,"scene")
        require(type(doc.get("version")) is int and doc["version"] == 1
                and doc.keys() <= {"version","camera","light","objects","images"}
                and doc.get("images",[]) == [],
                "unsupported_scene", "expected untextured native Scene V1 without extra control fields")
        cam, light, objects = (doc.get(key) for key in ("camera","light","objects"))
        require(type(cam) is dict and cam.keys() == {"eye","target","fov_y_deg"}
                and type(light) is dict and light.keys() == {"direction","color","intensity"},
                "unsupported_view", "only a native pinhole camera and a single native directional light are admitted")
        require(type(objects) is list and 2 <= len(objects) <= MAX_OBJECTS,
                "object_budget", "expected 2..8 ordinary objects including the named subject")
        ids, counts = [], []
        for obj in objects:
            require(type(obj) is dict and obj.keys() == {"id","position","geometry","material"}
                    and type(obj["id"]) is str and 0 < len(obj["id"]) <= 64
                    and type(obj["material"]) is dict
                    and obj["material"].keys() == {"base_color","roughness","metallic"},
                    "object_profile", "only untextured opaque static native scalar objects are admitted")
            ids.append(obj["id"])
            counts.append(admitted_geometry(obj))
        require(len(set(ids)) == len(ids), "ambiguous_subject", "duplicate object IDs cannot be partitioned")
        require(target in ids,"unknown_subject","the requested subject ID is not in this scene")
        self.raw, self.camera, self.light = raw, cam, light
        self.view = camera(cam)
        self.counts = counts
        self.target = ids.index(target)
        self.text = raw.decode("utf-8-sig")
        self.bom = raw[:3] if raw.startswith(b"\xef\xbb\xbf") else b""
        self.array = member_spans(self.text)["objects"]
        self.entries = spans_in_array(self.text[slice(*self.array)])
        require(len(self.entries)==len(ids),"invalid_scene","ambiguous native object slices")

    def bytes_for(self, selection):
        if tuple(selection) == tuple(range(len(self.entries))):
            return self.raw
        replacement = "[" + ",".join(self.entries[i] for i in selection) + "]"
        return self.bom + replace(self.text,[(self.array,replacement)]).encode("utf-8")


@dataclass(frozen=True)
class Ply:
    p_n_rows: bytes
    faces: tuple
    sha256: str

    def points(self):
        return [r[:3] for r in VTX.iter_unpack(self.p_n_rows)]


def counts_for(scene, selection):
    return len(selection), sum(scene.counts[i][0] for i in selection), sum(scene.counts[i][1] for i in selection)


def engine_metadata(receipt, counts, path, size):
    g = receipt.get("geometry")
    keys = ("meshes","vertices","triangles")
    require(type(g) is dict and all(type(g.get(k)) is int for k in keys)
            and tuple(g[k] for k in keys)==counts and receipt.get("out")==str(path)
            and type(receipt.get("output_bytes")) is int and receipt["output_bytes"]==size,
            "engine_receipt","the actual command receipt did not match the fixed view/geometry payload")


def export(exe, work, scene, counts):
    path = scene.with_suffix(".ply")
    rep = engine_reply(exe,work,"export","--scene",scene,"--out",path)
    raw, _ = read_local(path,MAX_PLY,"geometry_payload")
    engine_metadata(rep,counts,path,len(raw))
    header, sep, body = raw.partition(b"end_header\n")
    m = PLY_HEADER.fullmatch(header)
    require(sep and m and m[2] and not m[3] and (int(m[1]),int(m[4]))==counts[1:],
            "geometry_payload","expected canonical generated world P/N and indexed triangle PLY")
    nv, nt = counts[1:]
    end = nv*VTX.size
    require(len(body)==end+nt*FACE.size,"geometry_payload","unexpected PLY payload extent")
    rows = body[:end]
    require(all(all(math.isfinite(v) for v in row) and max(map(abs,row[:3]))<=MAX_WORLD_COORD
                for row in VTX.iter_unpack(rows)),
            "geometry_scope","cannot certify submitted world geometry outside the finite coordinate budget")
    faces = []
    for n,i,j,k in FACE.iter_unpack(body[end:]):
        require(n==3 and len({i,j,k})==3 and max(i,j,k)<nv,"geometry_payload","invalid generated face")
        faces.append((i,j,k))
    return Ply(rows,tuple(faces),sha(raw))


def verify_partition(full, retained, isolated, counts, target):
    """Prove each full mesh's exact P/N rows and index-local faces survived selection."""
    vertex, face = 0, 0
    rows = [bytearray(),bytearray()]
    faces = [[],[]]
    for i, (nv,nt) in enumerate(counts):
        v0, f0 = vertex, face
        vertex, face = vertex+nv, face+nt
        side = int(i==target)              # retained = 0, isolated named subject = 1
        newbase = len(rows[side])//VTX.size
        rows[side].extend(full.p_n_rows[v0*VTX.size:vertex*VTX.size])
        for tri in full.faces[f0:face]:
            require(all(v0<=n<vertex for n in tri), "partition_unproven",
                    "a submitted face does not belong to the expected source object's PLY interval")
            faces[side].append(tuple(newbase+n-v0 for n in tri))
    for section, got in enumerate((retained,isolated)):
        require(rows[section]==got.p_n_rows and tuple(faces[section])==got.faces,
                "partition_unproven","render controls do not reproduce the original generated P/N and rebased face bytes")


def render(exe, work, src, counts):
    path = src.with_suffix(".png")
    rep = engine_reply(exe,work,"render","--scene",src,"--out",path,
                       "--backend","cpu","--width",WIDTH,"--height",HEIGHT)
    raw, _ = read_local(path,MAX_PNG,"frame_payload")
    engine_metadata(rep,counts,path,len(raw))
    require(rep.get("backend")=="software" and type(rep.get("width")) is int and type(rep.get("height")) is int
            and (rep["width"],rep["height"])==(WIDTH,HEIGHT),
            "engine_receipt","expected the actual fixed-size software CPU frame")
    return decoded_reference_rgb(raw,WIDTH,HEIGHT)


def projected_intervals(points, view):
    """Conservative bounds in continuous viewport coordinates; no depth claim."""
    eye, _, forward, right, up, focal = view
    focal_ends = (focal*(1-LENS_REL_PAD),focal*(1+LENS_REL_PAD))
    bounds = []
    for world in points:
        r = sub(world,eye)
        z = dot(r,forward)
        if z-COORD_PAD<=MIN_LOOK_DEPTH:
            return None                    # don't reason over near clipping, sign changes or seams
        z_ends = (z-COORD_PAD,z+COORD_PAD)

        def spread(x, center):
            possible = [center + a*b/c for a in (x-COORD_PAD,x+COORD_PAD) for b in focal_ends for c in z_ends]
            return min(possible),max(possible)
        lo_x,hi_x = spread(dot(r,right),WIDTH/2)
        lo_y,hi_y = spread(-dot(r,up),HEIGHT/2)
        bounds.append((lo_x,lo_y,hi_x,hi_y))
    return bounds


def always_outside(projected):
    if projected is None:
        return []
    min_x = min(x[0] for x in projected)
    min_y = min(x[1] for x in projected)
    max_x = max(x[2] for x in projected)
    max_y = max(x[3] for x in projected)
    return [edge for edge,beyond in zip(
        EDGES,(max_x < -PIXEL_PAD,min_x > WIDTH+PIXEL_PAD,max_y < -PIXEL_PAD,min_y > HEIGHT+PIXEL_PAD),strict=True,
    ) if beyond]


def expanded_context_mask(projected, faces):
    """No pixel inside a padded context-triangle AABB can certify target visibility."""
    if projected is None:
        return None
    blocked = bytearray(WIDTH*HEIGHT)
    for ids in faces:
        boxes = [projected[i] for i in ids]
        x0 = max(0,math.floor(min(p[0] for p in boxes)-PIXEL_PAD))
        y0 = max(0,math.floor(min(p[1] for p in boxes)-PIXEL_PAD))
        x1 = min(WIDTH,math.ceil(max(p[2] for p in boxes)+PIXEL_PAD)+1)
        y1 = min(HEIGHT,math.ceil(max(p[3] for p in boxes)+PIXEL_PAD)+1)
        if x1 > x0 and y1 > y0:
            filler = b"\1"*(x1-x0)
            for y in range(y0,y1):
                blocked[y*WIDTH+x0:y*WIDTH+x1] = filler
    return blocked


def analyze(frames, iso_bounds, context_mask):
    a,b,c,d = [frames[key][1] for key in CONTROL_IDS]
    visible = isolated = impact = inside = potential = 0
    witness = []
    for n in range(WIDTH*HEIGHT):
        p = slice(3*n,3*n+3)
        f,w,t,e = a[p],b[p],c[p],d[p]
        isolation, changed = t!=e, f!=w
        isolated += int(isolation)
        impact += int(changed)
        inside += int(isolation and changed)
        same_controls = isolation and f==t and w==e
        potential += int(same_controls)
        if same_controls and iso_bounds is not None and context_mask is not None and context_mask[n]==0:
            visible += 1
            if len(witness)<8:
                witness.append([n%WIDTH,n//WIDTH])

    off = always_outside(iso_bounds)
    if off and not isolated:
        status, code, action = "outside_frame","isolated_clear_with_common_side","review_camera_on_reported_side"
    elif off:
        status, code, action = "unresolved","projection_rgb_disagreement","inspect_the_actual_preview"
        visible, witness = 0,[]
    elif visible:
        status, code, action = "visible_lower_bound","isolated_rgb_and_exclusive_projection","review_only_certified_pixels"
    elif iso_bounds is None or context_mask is None:
        status, code, action = "unresolved","near_or_behind_projection","inspect_another_fixed_view"
    elif isolated:
        status, code, action = "unresolved","isolated_but_no_exclusive_witness","inspect_overlap_or_change_view_manually"
    else:
        status, code, action = "unresolved","no_isolated_rgb_evidence","inspect_contrast_and_camera"
    return status, code, action, {
        "isolated_target_rgb_changed_pixels":isolated, "full_without_rgb_changed_pixels":impact,
        "full_without_delta_inside_isolated_pixels":inside, "full_without_delta_outside_isolated_pixels":impact-inside,
        "matching_control_candidates_before_geometry_guard":potential, "certified_visible_lower_bound_pixels":visible,
        "witness_pixel_xy":witness,"common_off_frame_sides":off,
    }


def diagnose(engine, source, requested):
    exe = fingerprint(engine,expected=None,limit=EXE_LIMIT)
    source = source.expanduser().absolute()
    raw, src_stamp = read_local(source,SCENE_LIMIT,"scene_input")
    try:
        project = Scene(raw,requested)
    except (UnicodeError, RecursionError, OverflowError, CaptureError, json.JSONDecodeError) as exc:
        raise FeedbackError("invalid_scene","ambiguous or invalid input scene") from exc
    all_objects = tuple(range(len(project.entries)))
    sets = (all_objects,tuple(i for i in all_objects if i!=project.target),(project.target,),())
    with tempfile.TemporaryDirectory(prefix="rozz-subject-feedback-") as directory:
        work = Path(directory).resolve()
        inputs = {}
        for name, selection in zip(CONTROL_IDS,sets,strict=True):
            path = work/(name+".scene.json")
            path.write_bytes(project.bytes_for(selection))
            inputs[name] = (path,counts_for(project,selection))
        geometry = {k:export(exe["path"],work,*inputs[k]) for k in CONTROL_IDS[:3]}
        full, ret, iso = [geometry[k] for k in CONTROL_IDS[:3]]
        verify_partition(full,ret,iso,project.counts,project.target)
        frames = {k:render(exe["path"],work,*inputs[k]) for k in CONTROL_IDS}
    require(all(v[2]==frames["full"][2] for v in frames.values()),
            "frame_encoding","all four actual CPU panels must use the same color encoding")
    ib = projected_intervals(iso.points(),project.view)
    blocked = expanded_context_mask(projected_intervals(ret.points(),project.view),ret.faces)
    status, reason, action, observation = analyze(frames,ib,blocked)
    current, observed_stamp = read_local(source,SCENE_LIMIT,"source_changed")
    require(src_stamp==observed_stamp and raw==current,"source_changed","source changed during the local evidence pass")
    require_unchanged(exe,limit=EXE_LIMIT)
    return {
        "ok":True,"schema":SCHEMA,"scope":"fixed_cpu_view_one_named_opaque_subject","status":status,
        "reason":reason,"suggested_manual_check":action,"object":requested,"source_sha256":sha(raw),
        "engine_sha256":exe["sha256"],"dimensions":[WIDTH,HEIGHT],"camera":project.camera,"light":project.light,
        "frames":{k:{"png_sha256":img[0]["png_sha256"],"pixel_sha256":img[0]["pixel_sha256"],
                     "scene_counts":dict(zip(("meshes","vertices","triangles"),counts_for(project,sel),strict=True))}
                  for k,img,sel in zip(CONTROL_IDS,frames.values(),sets,strict=True)},
        "partition":{"exact_P_N_rows_and_rebased_triangles":True,"ply_sha256":{k:v.sha256 for k,v in geometry.items()}},
        "evidence":observation,"unmeasured":{"total_visibility":None,"occlusion":None,"depth":None,
                                           "physical_gpu":None,"native_windows":None,"ue5":None},
        "publication":None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,required=True,help="trusted local engine executable")
    parser.add_argument("--scene",type=Path,required=True,help="unchanged native scene with 2..8 admitted objects")
    parser.add_argument("--object",required=True,help="exact native subject ID")
    args = parser.parse_args()
    try:
        receipt = diagnose(args.engine,args.scene,args.object)
    except (OSError,ValueError,RecursionError,OverflowError) as exc:
        error = exc.code if isinstance(exc,FeedbackError) else "local_evidence_unavailable"
        print(json.dumps({"ok":False,"schema":SCHEMA,"status":"inconclusive","code":error,
                          "message":str(exc),"publication":None},ensure_ascii=True),file=sys.stderr)
        return 3
    print(json.dumps(receipt,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(",",":")))
    return 0


if __name__=="__main__":
    sys.exit(main())
