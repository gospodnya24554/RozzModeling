#!/usr/bin/env python3
"""Exercise the actual window with XTest on a caller-supplied private Linux/X11 display.
Requires Xlib, XTest, xprop and xwininfo; no model or external endpoint.
Refuses a non-local display, an existing window manager, or an occupied display."""
import argparse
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

def until(check, timeout=14):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.06)
    raise AssertionError("timed out waiting for an observable native window change")

def native_test(binary, red, backend, *, extension=None, extra_env=None, initial_scene=None):
    display_name = os.environ.get("DISPLAY", "")
    if not re.fullmatch(r"(?:(?:127\.0\.0\.1|localhost|unix|\[::1\]))?:[0-9]+(?:\.[0-9]+)?", display_name):
        raise SystemExit("Use an isolated, local X11 display (e.g. private Xvfb).")
    tree = sp.check_output(["xwininfo", "-root", "-tree"], text=True)
    wm = sp.check_output(["xprop", "-root", "_NET_SUPPORTING_WM_CHECK"], text=True)
    if not re.search(r"\b0 children\.", tree) or re.search(r"0x[0-9a-fA-F]+", wm):
        raise SystemExit("Refusing to inject input into an occupied display; start private Xvfb.")
    x = C.CDLL(ctypes.util.find_library("X11"))
    t = C.CDLL(ctypes.util.find_library("Xtst"))
    dptr, win, ui, si = C.c_void_p, C.c_ulong, C.c_uint, C.c_int
    def fn(lib,name,rt,*args):
        f=getattr(lib,name);f.restype=rt;f.argtypes=args;return f
    display = fn(x,"XOpenDisplay",dptr,C.c_char_p)(None)
    assert display, "DISPLAY is not an authorized X11 test display"
    flush=fn(x,"XSync",si,dptr,si)
    setfocus=fn(x,"XSetInputFocus",si,dptr,win,si,C.c_ulong)
    keysym=fn(x,"XStringToKeysym",C.c_ulong,C.c_char_p)
    keycode=fn(x,"XKeysymToKeycode",C.c_ubyte,dptr,C.c_ulong)
    keylevel=fn(x,"XKeycodeToKeysym",C.c_ulong,dptr,C.c_ubyte,si)
    key=fn(t,"XTestFakeKeyEvent",si,dptr,ui,si,C.c_ulong)
    button=fn(t,"XTestFakeButtonEvent",si,dptr,ui,si,C.c_ulong)
    warp=fn(x,"XWarpPointer",si,dptr,win,win,si,si,ui,ui,si,si)
    image=fn(x,"XGetImage",dptr,dptr,win,si,si,ui,ui,C.c_ulong,si)
    pixel=fn(x,"XGetPixel",C.c_ulong,dptr,si,si)
    destroy=fn(x,"XDestroyImage",si,dptr)
    with tempfile.TemporaryDirectory(prefix="rozz-native-studio-") as directory:
        root=Path(directory); scene=root/"scene.json"
        obj={"id":"Cube","position":[0,.5,0],"geometry":{"kind":"box","size":[1,1,1]},"material":{"base_color":[.4,.4,.4],"roughness":.5,"metallic":0}}
        initial={"version":1,"objects":[obj],"camera":{"eye":[2,3,5],"target":[0,0,0],"fov_y_deg":49},"light":{"direction":[.4,1,.5],"color":[1,.95,.85],"intensity":1.1}}
        scene.write_text(json.dumps(initial if initial_scene is None else initial_scene),encoding="utf-8")
        p=sp.Popen([str(binary.resolve()),"window","--scene",str(scene)],cwd=root,stdout=sp.DEVNULL,stderr=sp.PIPE,env=os.environ | (extra_env or {}))
        try:
            def window():
                if p.poll() is not None: raise AssertionError(p.stderr.read().decode())
                return re.search(r'(0x[0-9a-fA-F]+) "RozzModeling[^"]*"',sp.check_output(["xwininfo","-root","-tree"],text=True))
            xid=int(until(window)[1],16)
            def title(): return sp.check_output(["xprop","-id",hex(xid),"WM_NAME"],text=True)
            until(lambda:"rozzmodeling" in title().lower() and "Ready" not in title() and "|" in title())
            def wait(s): return until(lambda:s in title())
            def sym(s): return ord(s) if len(s)==1 else keysym(s.encode())
            def tap(s,ctrl=False):
                k=sym(s); code=keycode(display,k); assert code,(s,k)
                mods=[]
                if keylevel(display,code,0)!=k and keylevel(display,code,1)==k: mods.append("Shift_L")
                if ctrl: mods.append("Control_L")
                for m in mods: key(display,keycode(display,sym(m)),1,0)
                key(display,code,1,0); key(display,code,0,0)
                for m in reversed(mods): key(display,keycode(display,sym(m)),0,0)
                flush(display,0)
            def move(pos):
                warp(display,0,xid,0,0,0,0,*pos);flush(display,0);time.sleep(.12)
            def mouse(down):
                button(display,1,down,0);flush(display,0);time.sleep(.18)
            def click(pos): move(pos);mouse(1);mouse(0)
            def block(x0=289,y0=102,w=440,h=248):
                im=image(display,xid,x0,y0,w,h,~0,2);assert im
                try:
                    return hashlib.sha256(b"".join(int(pixel(im,x,y)&0xffffff).to_bytes(3,"little") for y in range(1,h-1,4) for x in range(1,w-1,4))).hexdigest()
                finally: destroy(im)
            def viewport():
                # Interior only: no studio, footer, stats, placement badge or outline.
                return block(752,218,373,425)
            setfocus(display,xid,1,0);flush(display,0);time.sleep(.30)
            start=title(); before=block(); initial_view=viewport()
            if backend=="gpu": assert "wgpu" in start.lower() or "surface" in start.lower(),start
            if backend=="cpu": assert "wgpu" not in start.lower() and "surface" not in start.lower(),start
            if extension is not None:
                extension(xid=xid, display=display, x=x, title=title, wait=wait, click=click,
                          tap=tap, viewport=viewport, block=block, scene=scene, root=root, backend=backend)
                return
            tap("F2");time.sleep(.45)
            if red:
                assert "Studio / Agent" not in title() and block()==before,"Studio already opened on the intended red baseline"
                print(json.dumps({"f2_absent":True,"window":start.strip(),"initial_view":initial_view}));return
            wait("Studio / Agent");assert block()!=before,"visible console chrome did not change"
            cmd=lambda commands:json.dumps({"version":1,"commands":commands},separators=(",",":"))
            def enter(text):
                for i,ch in enumerate(text):
                    tap(ch)
                    if i%8==7: time.sleep(.045)
                time.sleep(.15);tap("Return")
            enter(cmd([{"op":"modify_object","id":"Cube","position":[2,.5,0]},{"op":"delete_object","id":"Missing"}]))
            wait("Command rejected");assert "RozzModeling *" not in title()
            tap("a",True);time.sleep(.1)
            enter(cmd([{"op":"modify_object","id":"Cube","position":[2,.5,0]},{"op":"set_light","light":{"direction":[0,1,0],"color":[1,1,1],"intensity":2}}]))
            wait("Command applied");tap("Escape");time.sleep(.1);tap("s",True);wait("Saved ")
            val=json.loads(scene.read_text());assert val["objects"][0]["position"]==[2,.5,0] and val["light"]["intensity"]==2
            edited_view=until(lambda:(view if (view:=viewport())!=initial_view else None))
            tap("z",True);wait("Undid");tap("s",True);wait("Saved ");until(lambda:viewport()==initial_view)
            val=json.loads(scene.read_text());assert val["objects"][0]["position"]==[0,.5,0] and abs(val["light"]["intensity"]-1.1)<1e-5
            tap("y",True);wait("Redid");tap("F2");wait("Studio / Agent")
            click((475,150));wait("Studio / Materials")
            move((406,298));mouse(1);move((684,298));mouse(0);wait("Material updated")
            click((620,150));wait("Studio / Library")
            move((355,252));mouse(1);move((25,250));mouse(0);wait("Drop cancelled")
            tap("Escape");time.sleep(.12);tap("s",True);wait("Saved ")
            assert len(json.loads(scene.read_text())["objects"])==1,"drop on inspector mutated scene"
            tap("F2");wait("Studio / Agent");click((620,150));wait("Studio / Library")
            move((355,252));mouse(1);move((1000,490));mouse(0);wait("Placed cone")
            tap("Escape");time.sleep(.1);tap("s",True);wait("Saved ")
            val=json.loads(scene.read_text());assert len(val["objects"])==2 and val["objects"][1]["geometry"]["kind"]=="cone" and val["objects"][1]["position"][1]==.75,val
            assert val["objects"][0]["material"]["metallic"]>.95,val
            assert not list(root.glob("*.png")),"typing p triggered a screenshot"
            print(json.dumps({"window":start.strip(),"same_xid":xid,"initial_view":initial_view,"edited_view":edited_view,"undo_view_exact":True,"invalid_atomic":True,"invalid_drop":True,"command_undo_redo":True,"material":val["objects"][0]["material"],"drop":val["objects"][1]["position"],"no_shortcut_leak":True}))
        finally:
            p.terminate()
            try:p.wait(timeout=3)
            except sp.TimeoutExpired:p.kill();p.wait()
            p.stderr.close()
    fn(x,"XCloseDisplay",si,dptr)(display)
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("binary",type=Path);ap.add_argument("--red",action="store_true");ap.add_argument("--backend",choices=("any","gpu","cpu"),default="any");args=ap.parse_args()
    native_test(args.binary,args.red,args.backend)
