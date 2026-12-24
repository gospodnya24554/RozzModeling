#!/usr/bin/env python3
"""Native-side CLI/shading/export oracle; optional sealed real Bo pose subset."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct

from verify_static_vertex_colors import (DIM, access, compact, read_glb, rgb_png,
                                         row_data, run, write_glb)

FROZEN="086b766e9b7d829be573a88f4a88d813d3e7ef9b42e3bfce45f31c80a386d1c6"
BO_SUBSET="be0d27c8c49f03440ab277d305eb05c41985a91973bcb76c538641b246b58989"
BO_FACE_RGB="2cca2d7a59d77bc83ba684dd28fc228d2373994a9dce706bb5098f9be36e79d2"
CAM={"eye":[0.,0.,0.],"target":[0.,0.,-1.],"fov_y_deg":90.}
LIGHT={"direction":[.125,.25,1.],"color":[1.,.9375,.875],"intensity":2.5}
SIDE="--preserve-double-sided"
RGB="--preserve-vertex-colors"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def analytic(depths, back, colored, side, reverse_authored_normal=False):
    """Independent steep perspective and actual near-plane triangle."""
    material=dict(pbrMetallicRoughness=dict(baseColorFactor=[.875,.625,.375,1.],
                 roughnessFactor=.5,metallicFactor=.125))
    if side:
        material["doubleSided"]=True
    body=bytearray(); views=[]; acs=[]

    def attr(rows,fmt,typ,component,target,bounds=None):
        data=b"".join(struct.pack("<"+fmt, *row) for row in rows)
        body.extend(b"\0"*(-len(body)%4))
        v=len(views);views.append(dict(buffer=0,byteOffset=len(body),byteLength=len(data),target=target))
        a=dict(bufferView=v,type=typ,componentType=component,count=len(rows))
        if bounds:
            a.update(min=bounds[0],max=bounds[1])
        acs.append(a);body.extend(data)
        return len(acs)-1

    p=[(x*z,y*z,-z) for (x,y),z in zip([(-.75,-.75),(.75,-.75),(0.,.75)],depths)]
    # Use the actual binary float bounds on POSITION.
    p=[struct.unpack("<3f",struct.pack("<3f",*r)) for r in p]
    pb=(list(map(min,zip(*p))),list(map(max,zip(*p))))
    pos=attr(p,"3f","VEC3",5126,34962,pb)
    sign=-1. if back!=reverse_authored_normal else 1.
    n=attr([(0.,sign*y,sign*z) for y,z in [(.6,.8),(-.6,.8),(0.,1.)]],
           "3f","VEC3",5126,34962)
    inds=attr([(0,),(2 if back else 1,),(1 if back else 2,)],"H","SCALAR",5123,34963)
    attrs=dict(POSITION=pos,NORMAL=n)
    if colored:
        attrs["COLOR_0"]=attr([(.875,.125,.25),(.125,.875,.375),(.25,.125,.875)],"3f","VEC3",5126,34962)
    body.extend(b"\0"*(-len(body)%4))
    return write_glb(dict(asset=dict(version="2.0"),scene=0,scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0)],meshes=[dict(primitives=[dict(attributes=attrs,indices=inds,material=0)])],
        materials=[material],accessors=acs,buffers=[dict(byteLength=len(body))],bufferViews=views),body)


def pixel_frame(exe, model, target):
    run(exe,["render","--scene",model,"--backend","cpu","--width",DIM[0],"--height",DIM[1],"--out",target])
    return rgb_png(target)


def fixed(source,target,camera=CAM):
    d=json.loads(source.read_bytes());d["camera"]=camera;d["light"]=LIGHT
    target.write_bytes(compact(d))
    return target


def scalar_bits(rgb):
    return tuple(struct.pack("<f",x) for x in
                 [*rgb["baseColorFactor"],rgb["roughnessFactor"],rgb["metallicFactor"]])


def exact_export(reference, result):
    sd,sb=read_glb(reference)
    rd,rb=result
    se=row_data(sd,sb); re=row_data(rd,rb)
    assert len(se)==len(re)
    for i,(a,b) in enumerate(zip(se,re,strict=True)):
        for field in ("POSITION","NORMAL","INDICES","COLOR_0"):
            assert a.get(field)==b.get(field),(i,field)
        assert scalar_bits(a["PBR"])==scalar_bits(b["PBR"])
        sm=sd["materials"][sd["meshes"][i]["primitives"][0]["material"]]
        rm=rd["materials"][rd["meshes"][i]["primitives"][0]["material"]]
        assert rm.get("doubleSided",False)==sm.get("doubleSided",False)
    return se


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--engine",type=Path,required=True)
    arg.add_argument("--baseline",type=Path,required=True)
    arg.add_argument("--out",type=Path,required=True)
    arg.add_argument("--bo",type=Path,help="sealed exact two-piece Bo Walk key 13 control (optional)")
    opts=arg.parse_args()
    base=opts.baseline.resolve(strict=True); engine=opts.engine.resolve(strict=True)
    assert sha(base.read_bytes())==FROZEN
    out=opts.out.resolve();out.mkdir()
    assets=out/"temporary GLBs";assets.mkdir()
    projects=out/"relocated-native";projects.mkdir()
    report={"baseline":FROZEN,"candidate":sha(engine.read_bytes()),"checks":{},"refusals":{}}
    def failure(tag, exe, args, dst, code):
        r=run(exe,args,failure={code})
        assert not dst.exists()
        report["refusals"][tag]=r["error"]
    paired_positive=None
    for name,depths,back,colors in [
        ("front-scalar",(1.,1.5,2.),False,False),
        ("back-scalar",(1.,1.5,2.),True,False),
        ("near-split-back-rgb",(.01,.20,.20),True,True)
    ]:
        d=analytic(depths,back,colors,True)
        source=assets/(name+".glb"); source.write_bytes(d)
        flags=[SIDE]+([RGB] if colors else [])
        native=assets/(name+".scene.json")
        raw=run(engine,["import","--asset",source,*flags,"--out",native])
        assert raw["scope"]=="static_double_sided" and raw["double_sided_objects"]==1
        assert raw["vertex_color_rows"]==(3 if colors else 0)
        scene=json.loads(native.read_bytes())
        assert scene["objects"][0]["double_sided"] is True
        source.unlink()
        moved=projects/native.name;native.rename(moved)
        ex=projects/(name+".glb")
        run(engine,["export","--scene",moved.name,"--out",ex.name],cwd=projects)
        exact_export(d,read_glb(ex.read_bytes()))
        reference=assets/(name+"-preflipped-normal-control.glb")
        reference.write_bytes(analytic(depths,back,colors,False,back))
        refscene=assets/(name+"-preflipped.scene.json")
        oldflags=[RGB] if colors else []
        run(base,["import","--asset",reference,*oldflags,"--out",refscene])
        if back:
            original=assets/(name+"-unflipped-normal-control.glb")
            original.write_bytes(analytic(depths,back,colors,False))
            oldscene=assets/(name+"-unflipped.scene.json")
            run(base,["import","--asset",original,*oldflags,"--out",oldscene])
            wrong=pixel_frame(base,fixed(oldscene,assets/(name+"-unflipped.fixed.json")),out/(name+"-unflipped.png"))
        else:
            wrong=None
        p=pixel_frame(engine,fixed(moved,projects/(name+".fixed.scene.json")),out/(name+".png"))
        q=pixel_frame(base,fixed(refscene,assets/(name+"-preflipped.fixed.json")),out/(name+"-preflipped.png"))
        assert p==q,(name,sha(p),sha(q))
        changed=0 if wrong is None else sum(
            x!=y for x,y in zip(struct.iter_unpack("BBB",p),struct.iter_unpack("BBB",wrong),strict=True))
        assert not back or changed>256,(name,changed)
        report["checks"][name]=dict(side=back, exact_preflipped_normal_oracle_pixels_sha256=sha(p),
                                    old_unflipped_back_pixels_differ=changed, exact_reexport=True)
        if colors:
            paired_positive=moved
            for tag,exe,extra,code in [
                ("frozen_explicit_both",base,[RGB,SIDE],"usage"),
                ("frozen_rgb_alone",base,[RGB],"unsupported_vertex_color"),
                ("candidate_rgb_alone",engine,[RGB],"unsupported_vertex_color"),
                ("candidate_side_requires_rgb_opt_in",engine,[SIDE],"unsupported_vertex_color")
            ]:
                dest=out/(tag+".scene.json")
                failure(tag,exe,["import","--asset",ex,*extra,"--out",dest],dest,code)
    assert paired_positive
    for id,argv,ext in [
        ("gpu",["render","--backend","gpu"],".png"),
        ("trace",["trace"],".png"),
        ("trace-progressive",["trace-progressive"],".png"),
        ("pack-indexed",["pack-indexed"],".rzim"),
        *[(fmt,["export"],"."+fmt) for fmt in ("obj","ply","usda","stl")]
    ]:
        dst=out/(id+ext)
        failure(id,engine,[*argv,"--scene",paired_positive,"--out",dst],dst,"unsupported_double_sided_backend")
    a=assets/"no-double-sided.glb"; a.write_bytes(analytic((1.,1.,1.),False,False,False))
    dst=out/"no-double-sided.scene.json"
    failure("no_authored_true",engine,["import","--asset",a,SIDE,"--out",dst],dst,"unsupported_double_sided")
    a=assets/"alpha-blend.glb"
    doc,b=read_glb(analytic((1.,1.,1.),False,False,True));doc["materials"][0]["alphaMode"]="BLEND"
    a.write_bytes(write_glb(doc,b));dst=out/"alpha-blend.scene.json"
    failure("alpha_blend",engine,["import","--asset",a,SIDE,"--out",dst],dst,"unsupported_double_sided")
    oldbytes=paired_positive.read_bytes()
    src=projects/"near-split-back-rgb.glb"
    r=run(engine,["import","--asset",src,SIDE,RGB,"--out",paired_positive],failure={"output_conflict"})
    assert paired_positive.read_bytes()==oldbytes
    report["refusals"]["occupied_destination"]=r["error"]
    if opts.bo:
        with opts.bo.open("rb") as f: bo=f.read((1<<20)+1)
        assert len(bo)<=(1<<20) and sha(bo)==BO_SUBSET
        f=assets/"two real Bo pieces.glb";f.write_bytes(bo)
        scene=assets/"real-bo.scene.json"
        rec=run(engine,["import","--asset",f,SIDE,RGB,"--out",scene])
        assert rec["scope"]=="static_double_sided" and rec["double_sided_objects"]==2
        assert (rec["import"]["vertices"],rec["import"]["triangles"],rec["vertex_color_rows"])==(6404,12206,4315)
        prepared=json.loads(scene.read_bytes())
        assert [o["double_sided"] for o in prepared["objects"]]==[True,True]
        f.unlink(); moved=projects/scene.name;scene.rename(moved)
        glb=projects/"real-bo.glb";gltf=projects/"real-bo.gltf"
        run(engine,["export","--scene",moved.name,"--out",glb.name],cwd=projects)
        gld=exact_export(bo,read_glb(glb.read_bytes()))
        assert sha(gld[1]["COLOR_0"])==BO_FACE_RGB and "COLOR_0" not in gld[0]
        run(engine,["export","--scene",moved.name,"--out",gltf.name],cwd=projects)
        j=json.loads(gltf.read_bytes())
        x=j["buffers"][0]["uri"]
        assert x.startswith("data:application/gltf-buffer;base64,")
        exact_export(bo,(j,base64.b64decode(x.split(",",1)[1],validate=True)))
        p=projects/"real-bo.png"
        run(engine,["render","--scene",moved.name,"--backend","cpu","--width",DIM[0],"--height",DIM[1],"--out",p.name],cwd=projects)
        report["checks"]["two_real_bo_pieces"]={"source_sha256":BO_SUBSET,"pose":"Walk/13 offline",
            "authored_COLOR_0_sha256":BO_FACE_RGB,"preserved_GLTF_and_GLB_roles":True,
            "actual_pixels_sha256":sha(rgb_png(p)),"receipt":rec}
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("double-sided live witnesses:",len(report["checks"]), "refusals:",len(report["refusals"]))

if __name__=="__main__":
    main()
