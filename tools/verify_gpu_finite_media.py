#!/usr/bin/env python3
"""Actual wgpu capture: finite camera chord/source clipping and object ownership.
Call with an explicit authorized adapter; tested with software Vulkan, not physical hardware."""
import argparse, json, math, subprocess, tempfile
from pathlib import Path
from PIL import Image

def base():
    return dict(version=1,objects=[],camera=dict(eye=[0,0,4],target=[0,0,0],fov_y_deg=49),
                light=dict(direction=[0,1,1],color=[1,1,1],intensity=0))

def capture(exe,root,name,scene):
    path=root/(name+'.json'); out=root/(name+'.png');path.write_text(json.dumps(scene))
    r=subprocess.run([exe,'render','--backend','gpu','--scene',path,'--width','113','--height','81','--out',out],check=True,capture_output=True)
    stats=json.loads(r.stdout); assert stats.get("ok") and out.is_file(),stats
    im=Image.open(out).convert("RGB")
    return list(im.get_flattened_data() if hasattr(im,"get_flattened_data") else im.getdata()),stats

def ray(x,y):
    # Pixel centers, right +X, no world translation-dependent media.
    scale=math.tan(math.radians(49)/2)
    d=((x+.5-113/2)*2/81*scale,(81/2-y-.5)*2/81*scale,-1)
    n=math.sqrt(sum(v*v for v in d)); return [v/n for v in d]
def chord(o,d,lo,hi,limit=1e20):
    a=0;b=limit
    for org,v,l,h in zip(o,d,lo,hi):
        if v==0:
            if not l<=org<=h:return 0
        else:
            t=sorted(((l-org)/v,(h-org)/v));a=max(a,t[0]);b=min(b,t[1])
    return max(0,b-a)
def rgb(x):
    v=max(0,min(1,x*(2.51*x+.03)/(x*(2.43*x+.59)+.14)))
    return round(255*(12.92*v if v<=.0031308 else 1.055*v**(1/2.4)-.055))
def witness(exe,baseline=None):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d); s=base()
        clear,stats=capture(exe,root,'clear',s)
        if baseline:
            old,_=capture(baseline,root,"old_clear",s);assert old==clear
        lo=[-.7,-.6,0];hi=[.7,.6,1];s["trace_media"]={"fog":dict(min=lo,max=hi,extinction=1,albedo=[0,0,0])}
        fog,_=capture(exe,root,'fog',s)
        worst=changed=outside=0
        for y in range(81):
            for x in range(113):
                r=ray(x,y);length=chord([0,0,4],r,lo,hi);factor=math.exp(-length)
                t=math.sqrt(abs(r[1]));far=[.105,.32,.72] if r[1]>=0 else [.055,.15,.205]
                want=[rgb(((1-t)*a+t*b)*factor) for a,b in zip([.64,.84,1.04],far)]
                i=y*113+x
                worst=max(worst,max(abs(a-b) for a,b in zip(want,fog[i])))
                changed+=clear[i]!=fog[i]
                if not length:
                    outside+=1;assert fog[i]==clear[i]
        assert worst<=2 and 200<changed<6000 and outside>1000,(worst,changed,outside)
        s=base();s['light']['intensity']=2
        obj=lambda name,x:dict(id=name,position=[x,0,0],geometry=dict(kind='sphere',radius=.7,segments=32),
                            material=dict(base_color=[.8,.34,.19],roughness=.55,metallic=0))
        s["objects"]=[obj("Warm_left",-1),obj("Warm_right",1)]
        a,_=capture(exe,root,"twins",s)
        if baseline:
            old,_=capture(baseline,root,"old_twins",s);assert old==a
        counts=[]
        for idx,name in enumerate(["Warm_left","Warm_right"]):
            s["trace_media"]={"subsurface":[dict(object=name,albedo=[.9,.4,.15],strength=.85,extinction=1.5)]}
            b,_=capture(exe,root,name,s)
            diff=[i for i,(before,after) in enumerate(zip(a,b)) if before!=after]
            assert len(diff)>200 and all((i%113<56)==(idx==0) for i in diff),(name,len(diff))
            counts.append(len(diff))
        # Two different physical materials remain independent with one owner's binding.
        s["objects"][0]["material"]["base_color"]=[0,.8,.2]
        c,_=capture(exe,root,"different",s)
        assert any(p!=q for p,q in zip(c,b))
        assert all(p==q for i,(p,q) in enumerate(zip(c,b)) if i%113>=56)
        # In front of finite fog, the center of opaque material must be bit-exact.
        s=base();o=obj("front",0);o["position"]=[0,0,2.5];s["objects"]=[o]
        ab,_=capture(exe,root,"front_clear",s);s["trace_media"]={"fog":dict(min=lo,max=hi,extinction=4,albedo=[0,0,0])}
        ac,_=capture(exe,root,"front_fog",s)
        assert ac[40*113+56]==ab[40*113+56]
        # A normal/base-color/MR-bound primitive is deliberately LAST in the
        # scene, hence packed FIRST. The named sphere is not identified by
        # authored index or equal material factors.
        native=json.loads((Path(__file__).resolve().parents[1]/"examples/trace-composed-media.scene.json").read_text())
        native["objects"].reverse()
        bound,_=capture(exe,root,"mixed",native)
        del native["trace_media"]["subsurface"]
        unbound,_=capture(exe,root,"mixed_clear",native)
        mixed=sum(p!=q for p,q in zip(bound,unbound));assert mixed>15,mixed
        # Moving the same primitives (no coplanar ties) cannot change an owner assignment.
        native["objects"].reverse()
        restored,_=capture(exe,root,"ordered_clear",native)
        same_order=sum(p!=q for p,q in zip(unbound,restored))
        native["trace_media"]["subsurface"]=[dict(object="wax",strength=.75,extinction=2.1,albedo=[.9,.34,.12])]
        rebound,_=capture(exe,root,"ordered_mixed",native)
        rebound_delta=sum(p!=q for p,q in zip(bound,rebound))
        # Reordering coplanar/edge raster ownership can change the unmapped
        # control; the *effect* should be invariant across both orders, not
        # the incidental boundary samples of the base raster.
        delta=lambda p,q:tuple(a-b for a,b in zip(p,q))
        diffs=[(i,delta(bound[i],unbound[i]),delta(rebound[i],restored[i])) for i in range(len(bound)) if delta(bound[i],unbound[i])!=delta(rebound[i],restored[i])]
        worst_delta=max((abs(a-b) for _,v,w in diffs for a,b in zip(v,w)),default=0)
        # Reordering changes raster triangle interpolation/8-bit rounding at
        # several shared edges. Do not claim identical shaded pixels there.
        # Independently constrain every changed sample to its named sphere's
        # projected silhouette (+ one pixel of MSAA footprint), in both orders.
        assert worst_delta<=1,(worst_delta,diffs[:8])
        cam=native['camera'];wax=next(o for o in native["objects"] if o['id']=='wax')
        sub=lambda a,b:[x-y for x,y in zip(a,b)]
        dot=lambda a,b:sum(x*y for x,y in zip(a,b))
        norm=lambda a:[x/math.sqrt(dot(a,a)) for x in a]
        cross=lambda a,b:[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
        f=norm(sub(cam["target"],cam["eye"]));right=norm(cross(f,[0,1,0]));up=cross(right,f)
        k=math.tan(math.radians(cam["fov_y_deg"])/2)*2/81
        center=sub(wax['position'],cam['eye']);distance=math.sqrt(dot(center,center));radius=wax['geometry']['radius']
        for i in range(len(bound)):
            if bound[i]==unbound[i] and rebound[i]==restored[i]:continue
            u,v=(i%113+.5-113/2)*k,(81/2-i//113-.5)*k
            r=norm([a+u*b+v*c for a,b,c in zip(f,right,up)])
            assert dot(center,r)>0 and math.sqrt(max(0,distance**2-dot(center,r)**2))<=radius+k*(distance+radius),(i,center)
        print(json.dumps(dict(order_effect_max_rgb8=worst_delta,projected_owner_only=True,mixed_input_binding_pixels=mixed,order_change_differences=[same_order,rebound_delta],legacy_controls_exact=bool(baseline),width=113,height=81,sky_oracle_max_rgb8=worst,changed=changed,zero_chord_exact=outside,
                              sss_left_right=counts,front_surface_exact=True,materials_isolated=True,adapter=stats.get("adapter",stats.get("gpu",{})))))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("binary",type=Path);p.add_argument("--baseline",type=Path);args=p.parse_args();witness(str(args.binary.resolve()),str(args.baseline.resolve()) if args.baseline else None)
