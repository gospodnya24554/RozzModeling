#!/usr/bin/env python3
"""Emit one fixed native room with a real window, no images or emitters."""
import json
import math
import sys


PLASTER = [.69, .62, .51]
BACK = [.48, .57, .49]
RETURN = [.65, .60, .50]
CEILING = [.74, .70, .62]
FLOOR = [.49, .43, .342]
OAK = [.325, .157, .077]
DARK_OAK = [.185, .081, .033]
PAPER = [.75, .659, .51]
LINEN = [.27, .358, .386]
TERRACOTTA = [.48, .176, .087]


def vector(values):
    return tuple(round(x, 6) for x in values)


def material(color, roughness=.89):
    return dict(base_color=color, roughness=roughness, metallic=0)


def slab(name, lo, hi, color, roughness=.89):
    size = vector(b-a for a,b in zip(lo,hi))
    assert min(size)>0
    return dict(id=name, position=vector((a+b)*.5 for a,b in zip(lo,hi)),
                geometry=dict(kind="box",size=size),material=material(color,roughness))


def window_wall():
    # Coordinates are Y,Z. Outer and inner loops both wind toward +X.
    outer = ((-.04,-3.69),(3.23,-3.69),(3.23,3.69),(-.04,3.69))
    inner = ((.85,-1.45),(2.45,-1.45),(2.45,.45),(.85,.45))
    face = lambda x, profile: [vector((x,y,z)) for y,z in profile]
    out_near,out_far = face(.12,outer),face(-.12,outer)
    in_near,in_far = face(.12,inner),face(-.12,inner)
    positions,normals,indices=[],[],[]

    def quad(a,b,c,d):
        u=tuple(q-p for p,q in zip(a,b))
        v=tuple(q-p for p,q in zip(a,c))
        n=(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])
        n=vector(x/math.hypot(*n) for x in n)
        i=len(positions)
        positions.extend((a,b,c,d))
        normals.extend((n,)*4)
        indices.extend((i,i+1,i+2,i,i+2,i+3))

    for i in range(4):
        k=(i+1)%4
        quad(out_near[i],out_near[k],in_near[k],in_near[i])
        quad(out_far[k],out_far[i],in_far[i],in_far[k])
        quad(out_far[i],out_far[k],out_near[k],out_near[i])
        quad(in_far[i],in_near[i],in_near[k],in_far[k])
    # Deliberately split corners for four sharp plaster reveals. Exact-position
    # welding reconstructs one closed wall with one genuine passage through it.
    return dict(id="open-window-wall",position=[-3.12,0,0],
                geometry=dict(kind="mesh",positions=positions,indices=indices,normals=normals),
                material=material(PLASTER))


def bindery():
    objects=[
        slab("uniform-floor",(-3.24,-.18,-3.69),(3.24,0.,3.69),FLOOR,.94),
        slab("complete-ceiling",(-3.24,3.20,-3.69),(3.24,3.39,3.69),CEILING),
        slab("solid-right-wall",(3.,-.04,-3.69),(3.24,3.23,3.69),RETURN),
        slab("solid-back-wall",(-3.24,-.04,-3.69),(3.24,3.23,-3.45),BACK),
        slab("solid-front-wall",(-3.24,-.04,3.45),(3.24,3.23,3.69),RETURN),
        window_wall(),
        slab("oak-bindery-top",(.72,.83,-3.32),(2.44,.95,-2.76),OAK,.7),
    ]
    for i,x in enumerate((.86,2.30)):
        for j,z in enumerate((-3.26,-2.82)):
            objects.append(slab(f"bench-foot-{i}{j}",(x-.0575,-.004,z-.058),
                                (x+.0575,.837,z+.058),DARK_OAK,.79))
    objects.append(slab("stool-seat",(1.005,.445,-2.565),(1.555,.555,-2.135),OAK,.76))
    for i,x in enumerate((1.095,1.465)):
        for j,z in enumerate((-2.477,-2.223)):
            objects.append(slab(f"stool-foot-{i}{j}",(x-.041,-.005,z-.041),
                                (x+.041,.456,z+.041),DARK_OAK,.81))
    objects.extend([
        slab("folio-lower-cover",(1.02,.949,-3.19),(1.38,.96,-2.83),LINEN,.75),
        slab("folio-paper",(1.033,.959,-3.176),(1.367,.997,-2.848),PAPER,.86),
        slab("folio-upper-cover",(1.02,.996,-3.19),(1.38,1.01,-2.83),LINEN,.74),
        dict(id="clay-vessel",position=[2.1,.948,-3.17],
             geometry=dict(kind="lathe",segments=24,
                 profile=[[.08,0.],[.112,.024],[.138,.095],[.14,.16],[.112,.247],
                          [.063,.303],[.056,.322],[.066,.34]]),
             material=material(TERRACOTTA,.61)),
    ])
    # Frame the workshop furniture within the hero camera. None of
    # these objects is used as a source or a floor-light marker.
    for o in objects[6:]:
        x, y, z = o["position"]
        o["position"] = vector((x-.60, y, z))
    return dict(version=1,camera=dict(eye=[2.34,1.67,2.65],target=[-1.1,.86,-.75],fov_y_deg=58.),
                light=dict(direction=[-1.,.57,.24],color=[1.,.90,.77],intensity=4.2),objects=objects)


if __name__ == "__main__":
    scene=bindery()
    assert len(scene["objects"]) <= 24
    native=json.dumps(scene,separators=(",",":"),allow_nan=False)+"\n"
    assert len(native.encode()) <= 65_536
    sys.stdout.write(native)
