#!/usr/bin/env python3
"""Real composed MASK + raw MR + optional normal against physically cut geometry:
opaque/cut camera and shadow probes in offscreen and in the ordinary Surface.
Native check requires a fresh, authorized local X11 display."""
import argparse,base64,copy,ctypes as C,io,json,math,subprocess as sp,struct,tempfile,time
from pathlib import Path
from PIL import Image
from verify_editor_studio import native_test
from verify_studio_native_drop import Dnd
def png(w,h,pixels):
    b=io.BytesIO();im=Image.new("RGBA",(w,h));im.putdata(pixels);im.save(b,format="PNG");return base64.b64encode(b.getvalue()).decode()
def chart(kind="mask",normal=True,alternate=False):
    l,b,r,t=(-1,0,0,1) if kind=="cut" else (-1,-1,1,1)
    def quad(id,l,b,r,t,z,c):
        return {"id":id,"position":[0,0,0],"geometry":{"kind":"mesh","positions":[[l,b,z],[r,b,z],[r,t,z],[l,t,z]],
          "indices":[0,1,2,0,2,3],"normals":[[0,0,1]]*4},
          "material":{"base_color":c,"roughness":.68,"metallic":.68}}
    cast=quad("plaque",l,b,r,t,0,[.8,.29,.12])
    cast["geometry"]["uv"]=[[0,1],[1,1],[1,0],[0,0]]
    cast["base_color_texture"]={"image":0,"alpha_factor":.5}
    if kind=="mask":cast["base_color_texture"]["alpha_cutoff"]=.5
    cast["metallic_roughness_texture"]={"image":1}
    if normal:cast["normal_texture"]={"image":2,"scale":.8,"tangents_f32le":base64.b64encode(struct.pack('<16f',*([1,0,0,1]*4))).decode()}
    floor=quad("backplate",-4,-2.5,4,2.5,-.8,[.23,.24,.26]);floor["material"]["metallic"]=0
    return {"version":1,"objects":[cast,floor],"camera":{"eye":[0,0,6],"target":[0,0,0],"fov_y_deg":48},
      "light":{"direction":[2.5,0,1],"color":[1,1,1],"intensity":4},
      "images":[png(2,2,[(255,255,255,a) for a in [255,254,0,128]]),png(1,1,[(0,240,8,255) if alternate else (0,72,225,255)]),png(1,1,[(179,118,249,255)])]}
def probes(x0,y0,w,h):
    result=[]
    for z,pts in [(0,[(-.5,.5),(.5,.5),(-.5,-.5),(.5,-.5)]),(-.8,[(-2.5,.5),(-1.5,.5),(-2.5,-.5),(-1.5,-.5)])]:
        m=h/(2*(6-z)*math.tan(math.radians(24)))
        result.extend((round(x0+w/2+x*m-.5),round(y0+h/2-y*m-.5)) for x,y in pts)
    return result
def validate(rows):
    for normal in (False,True):
        mask,cut,solid,alternate=[rows[(k,normal)] for k in ["mask","cut","solid","different"]]
        # Changed tessellation can round the lit interior shading by one RGB8
        # unit; coverage through holes and shadows on the unchanged receiver
        # must nevertheless match exactly, not merely within that tolerance.
        assert mask[1:]==cut[1:] and max(abs(a-b) for a,b in zip(mask[0],cut[0]))<=1,(normal,"camera/shadow differs from physically cut geometry",mask,cut)
        assert any(p!=q for p,q in zip(mask[:4],solid[:4])) and any(p!=q for p,q in zip(mask[4:],solid[4:])),(normal,"unmasked control indistinguishable")
        assert alternate[0]!=mask[0] and alternate[1:]==mask[1:],(normal,"raw material map must change intact plaque only",alternate,mask)
    assert rows[("mask",True)][0]!=rows[("mask",False)][0],"authored normals must alter the lit plaque"
def all_inputs():
    for normal in (False,True):
        for kind in ("mask","cut","solid","different"):
            yield (kind,normal),chart("mask" if kind=="different" else kind,normal,kind=="different")
def main(binary,surface):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for angle in [0,4]:
            rows={}
            for (kind,normal),s in all_inputs():
                src=root/f'{kind}-{normal}.json';src.write_text(json.dumps(s));out=src.with_suffix('.png')
                p=sp.run([binary,'render','--backend','gpu','--shadow-angle',str(angle),'--width','161','--height','161','--scene',src,'--out',out],capture_output=True)
                assert p.returncode==0,p.stderr
                im=Image.open(out).convert('RGB');rows[(kind,normal)]=[im.getpixel(xy) for xy in probes(0,0,161,161)]
            validate(rows)
        print(json.dumps({"offscreen_camera_shadow_probes":128,"fixed_and_soft":True,"normal_and_mr_live":True}))
    if not surface:return
    def run(*,tap,click,wait,title,block,root,xid,x,display,**_):
        dnd=Dnd(x,display,xid)
        rows={}
        for i,((kind,normal),s) in enumerate(all_inputs()):
            tap('F2');wait('Studio / Agent')
            src=root/f'{kind}-{normal}.json';src.write_text(json.dumps(s));assert dnd.drop((src.as_uri()+'\r\n').encode())
            wait('Opened dropped JSON');tap('Escape');wait('Studio closed');time.sleep(.12)
            assert 'GPU Surface' in title(),title()
            def pixel(px,py):
                im=x.XGetImage(display,xid,px,py,1,1,~0,2);assert im
                try:v=int(x.XGetPixel(im,0,0))&0xffffff
                finally:x.XDestroyImage(im)
                return ((v>>16)&255,(v>>8)&255,v&255)
            rows[(kind,normal)]=[pixel(px,py) for px,py in probes(277,58,1003,670)]
        validate(rows)
        # Now reopen the actual unified CPU-trace scene, including all three
        # textures plus finite fog and SSS in the very same native window.
        native=Path(__file__).resolve().parents[1]/"examples/trace-composed-media.scene.json"
        tap('F2');wait('Studio / Agent');assert dnd.drop((native.as_uri()+'\r\n').encode());wait('Opened dropped JSON')
        tap('Escape');wait('Studio closed');assert "GPU Surface" in title() and "analytic medium" in title()
        print(json.dumps({"native_surface_camera_shadow_probes":64,"hardware":False,"canonical_mixed_surface":True}))
    native_test(binary,False,"gpu",extension=run)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('binary',type=Path);p.add_argument('--surface',action='store_true');a=p.parse_args();main(a.binary.resolve(),a.surface)
