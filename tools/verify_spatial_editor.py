"""Actual WASD camera crossing, area streaming and snapshot in one editor window.
Use a *new private* X11 display; this test refuses an occupied or remote display.
python tools/verify_spatial_editor.py /path/to/rozzmodeling /path/to/map.rzworld
"""
import argparse
import base64
import struct
import ctypes as C
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import tempfile
import time


def wait(f,why,timeout=22):
    stop=time.monotonic()+timeout
    while time.monotonic()<stop:
        v=f()
        if v:return v
        time.sleep(.08)
    raise RuntimeError("no "+why)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary",type=Path);parser.add_argument("world",type=Path)
    args=parser.parse_args();binary=args.binary.resolve(strict=True);world=args.world.resolve(strict=True)
    name=os.environ.get("DISPLAY","")
    if not re.fullmatch(r"(?:(?:127\.0\.0\.1|localhost|unix|\[::1\]))?:[0-9]+(?:\.[0-9]+)?",name):
        raise SystemExit("use a private local X11 display")
    tree=lambda:sp.check_output(["xwininfo","-root","-tree"],text=True)
    if not re.search(r"\b0 children\.",tree()) or re.search(r"0x[0-9a-fA-F]+",sp.check_output(["xprop","-root","_NET_SUPPORTING_WM_CHECK"],text=True)):
        raise SystemExit("refusing to inject into an occupied display")
    x=C.CDLL(ctypes.util.find_library("X11"));xt=C.CDLL(ctypes.util.find_library("Xtst"))
    dptr,ui,si,ul=C.c_void_p,C.c_uint,C.c_int,C.c_ulong
    def fn(lib,n,out,*args):
        f=getattr(lib,n);f.argtypes=args;f.restype=out;return f
    display=fn(x,"XOpenDisplay",dptr,C.c_char_p)(None);assert display
    sync=fn(x,"XSync",si,dptr,si);focus=fn(x,"XSetInputFocus",si,dptr,ul,si,ul)
    code=fn(x,"XKeysymToKeycode",C.c_ubyte,dptr,ul);sym=fn(x,"XStringToKeysym",ul,C.c_char_p)
    fake=fn(xt,"XTestFakeKeyEvent",si,dptr,ui,si,ul)
    def key(k,down):
        k=code(display,sym(k.encode()));assert k; fake(display,k,int(down),0);sync(display,0)
    def tap(k):
        key(k,True);time.sleep(.12);key(k,False)
    digest=hashlib.sha256(world.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="rozz-world-window-") as tmp:
        root=Path(tmp);p=sp.Popen([str(binary),"window","--scene",str(world)],cwd=root,stdout=sp.DEVNULL,stderr=sp.PIPE)
        try:
            def alive():
                if p.poll() is not None:raise AssertionError(p.stderr.read().decode())
            def target():
                alive();return re.search(r'(0x[0-9a-fA-F]+) "RozzModeling[^"]*"',tree())
            xid=int(wait(target,"editor window")[1],16)
            def title():
                alive();return sp.check_output(["xprop","-id",hex(xid),"WM_NAME"],text=True)
            pat=r"Spatial world: (\d+) visible chunks, focus (-?\d+),(-?\d+)"
            def current():
                m=re.search(pat,title());return tuple(map(int,m.groups())) if m else None
            first=wait(current,"initial spatial view");assert first[0]>1
            focus(display,xid,1,0);sync(display,0);time.sleep(.25)
            key("d",True)
            try:
                def moved():
                    v=current()
                    return v if v and v[0]>1 and v[1:]!=first[1:] else None
                second=wait(moved,"WASD chunk replacement")
            finally:key("d",False)
            time.sleep(.4);last=wait(current,"settled view")
            key("Control_L",True);tap("s");key("Control_L",False)
            grab=wait(lambda:next(iter(root.glob("*.json")),None),"world snapshot from the same window")
            saved=json.loads(grab.read_text());ids=[o["id"] for o in saved["objects"] if o["id"].startswith("land_")]
            assert len(ids)==last[0] and len(set(ids))>1
            assert hashlib.sha256(world.read_bytes()).hexdigest()==digest
            assert int(target()[1],16)==xid
            # Verify multiple real triangles were saved by the CPU/GPU document.
            triangles=0
            for obj in saved["objects"]:
                g=obj["geometry"];assert g["kind"]=="mesh_compact"
                enc,indices=g["indices"].split(":");assert enc=="u16le"
                raw=base64.b64decode(indices,validate=True)
                positions=base64.b64decode(g["positions"],validate=True)
                assert len(raw)>=6 and len(raw)%6==0 and len(positions)>=36
                assert max(i[0] for i in struct.iter_unpack("<H",raw))<len(positions)//12
                triangles+=len(raw)//6
            print(json.dumps({"same_window":True,"initial_chunks_and_focus":first,"moved_chunks_and_focus":second,
                "settled_chunks_and_focus":last,"snapshot_land_ids":ids,"snapshot_objects":len(saved["objects"]),"snapshot_triangles":triangles,"unchanged_pack":True}))
        finally:
            p.terminate()
            try:p.wait(timeout=4)
            except sp.TimeoutExpired:p.kill();p.wait()
            p.stderr.close()
    fn(x,"XCloseDisplay",si,dptr)(display)


if __name__=="__main__":
    main()
