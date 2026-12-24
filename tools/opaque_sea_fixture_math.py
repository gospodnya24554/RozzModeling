"""Geometry-only preflight; never reads a rendered image."""
import json
import math
import struct

if not __debug__:
    raise RuntimeError("fixture verification requires Python assertions; omit -O")
from verify_open_sea_dawn import Sheet,View,angle_deg,add,sub,dot,cross,mul,unit,W,H,UP,read_native

RAD=1.2
ON,OFF=1.0,4.0
ST=read_native()
SUN=unit(ST["light"]["direction"])


def rgb_normals(raw):
    jn=struct.unpack_from("<I",raw,12)[0]; j=json.loads(raw[20:20+jn]); mid=28+jn
    a=j["accessors"][j["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]]
    v=j["bufferViews"][a["bufferView"]]
    off=mid+v["byteOffset"]+a.get("byteOffset",0)
    return [struct.unpack_from("<3f",raw,off+i*v["byteStride"]) for i in range(a["count"])]


class Shade(Sheet):
    def __init__(self,raw,flat):
        super().__init__(raw,flat)
        ns=rgb_normals(raw)
        self.ns={id(t):[ns[i] for i in f] for t,f in zip(self.tris,self.geometry[1],strict=True)}

    @staticmethod
    def tri_hit(tri,o,d,lo=0.,hi=math.inf):
        p,u,v,n=tri; dd=cross(d,v); det=dot(u,dd)
        if abs(det)<1e-13: return None
        w=sub(o,p); x=dot(w,dd)/det; y=dot(d,cross(w,u))/det
        t=dot(v,cross(w,u))/det
        if min(x,y,1-x-y)<-1e-9 or not (t>1e-7 and lo-1e-8<=t<=hi+1e-8): return None
        return t,n,x,y,id(tri)

    def hit(self,eye,d):
        h=self.nearest(eye,d)
        if h is None: return None
        t,n,x,y,i=h
        a,b,c=self.ns[i]
        shade=unit(add(mul(a,1-x-y),add(mul(b,x),mul(c,y))))
        if min(-dot(d,n),-dot(d,shade),dot(n,SUN),dot(shade,SUN))<.035: return None
        reflected=sub(d,mul(shade,2*dot(d,shade)))
        if dot(reflected,n)<.025: return None
        return t,n,shade,reflected,x,y,i


def camera(eye,elev=8.9):
    horizontal=unit((SUN[0],0.,SUN[2]))
    heading=add(mul(horizontal,math.cos(math.radians(elev))),(0.,-math.sin(math.radians(elev)),0.))
    return {"eye":list(eye),"target":list(add(eye,mul(heading,30))),"fov_y_deg":10.8}


def geometry_guard(cam,wave):
    eye=cam["eye"]
    view=View(cam)
    corners=[view.ray(x,y) for x,y in ((0,0),(W,0),(0,H),(W,H))]
    assert max(d[1] for d in corners)<-.04 and math.degrees(math.asin(SUN[1]))-RAD>5.
    # Each ray in the convex camera cone crosses both bounding level planes
    # inside the XZ rectangle. Extrema of dx/dy and dz/dy occur at corners
    # since all dy have the same sign. Continuity of the heightfield between
    # these planes guarantees a finite hit for the entire viewport.
    highest=.72
    assert wave.y[1]<=highest and wave.y[0]>=-highest and eye[1]>highest
    sweep=[add(eye,mul(d,(y-eye[1])/d[1])) for d in corners for y in (-highest,highest)]
    assert all(wave.x[0]+3 < a[0] < wave.x[-1]-3 and wave.z[0]+3 < a[2] < wave.z[-1]-3 for a in sweep)
    return {"camera_ray_y_bounds":(min(d[1] for d in corners),max(d[1] for d in corners)),
            "swept_xz":[(min(a[k] for a in sweep),max(a[k] for a in sweep)) for k in (0,2)],
            "sun_disk_min_elevation_deg":math.degrees(math.asin(SUN[1]))-RAD}


def cone(x,y,sh,view):
    rays=[view.ray(x+u,y+v) for u,v in ((.5,.5),(0,0),(1,0),(0,1),(1,1))]
    hits=[sh.hit(view.eye,d) for d in rays]
    if any(h is None for h in hits) or len({h[-1] for h in hits})!=1: return None
    edge=min(min(h[-3],h[-2],1-h[-3]-h[-2]) for h in hits)
    if edge<.0002: return None
    # The four projected triangle corners bound the interpolated-normal cone.
    # Specular reflection perturbs by at most incident-angle delta + 2*normal-angle delta.
    ray_spread=max(angle_deg(rays[0],r) for r in rays[1:])
    norm_spread=max(angle_deg(hits[0][2],h[2]) for h in hits[1:])
    center=angle_deg(hits[0][3],SUN)
    delta=ray_spread+2*norm_spread
    return max(0.,center-delta),center+delta,edge


def disk():
    x=unit(cross(SUN,UP)); y=cross(SUN,x); a=math.radians(RAD)
    return [SUN]+[add(mul(SUN,math.cos(a)),mul(add(mul(x,math.cos(phi)),mul(y,math.sin(phi))),math.sin(a)))
                  for phi in (i*math.tau/16 for i in range(16))]


def clear(x,y,sh,view):
    ls=disk()
    for u,v in ((.5,.5),(0,0),(1,0),(0,1),(1,1),(.25,.25),(.75,.25),(.25,.75),(.75,.75)):
        d=view.ray(x+u,y+v)
        t,n,nn,r,*_=sh.hit(view.eye,d)
        at=add(add(view.eye,mul(d,t)),mul(n,2e-6))
        if dot(n,r)<.025 or any(dot(n,s)<.025 or dot(nn,s)<.025 for s in ls):return False
        if sh.nearest(at,r) is not None or any(sh.nearest(at,s) is not None for s in ls):return False
    return True



# Selected once on archived geometry only; no output image was read.
CAMERA=camera((-16.,5.5,-5.))
PIXELS={
    "wave_only":[(85,69),(88,68),(82,69),(90,66),(86,66),(80,67)],
    "flat_only":[(80,32),(77,32),(83,31),(74,31),(86,31),(75,34)],
    "both_off":[(2,93),(157,93),(157,90),(5,93),(154,93),(2,90)],
}


def accepted(models):
    wave,flat=models
    bounds=geometry_guard(CAMERA,wave)
    view=View(CAMERA)
    # The original published camera must fail the no-direct-disk guard;
    # only the explicitly labelled derivative is the opaque control.
    try:
        geometry_guard(ST["camera"],wave)
    except AssertionError:
        bounds["stock_camera_crop_rejected"]=True
    else:
        raise AssertionError("stock un-cropped camera unexpectedly accepted")
    tracks={}
    for label,points in PIXELS.items():
        ans=[]
        for x,y in points:
            w,f=(cone(x,y,m,view) for m in models)
            assert w is not None and f is not None,(label,x,y)
            assert (w[1]<ON if label=="wave_only" else w[0]>OFF)
            assert (f[1]<ON if label=="flat_only" else f[0]>OFF)
            assert all(clear(x,y,m,view) for m in models),(label,x,y,"self-hit")
            ans.append({"xy":[x,y],"wave_angle_deg":list(w[:2]),"flat_angle_deg":list(f[:2]),
                        "min_edge_margin_barycentric":min(w[2],f[2])})
        tracks[label]=ans
    return bounds,tracks
