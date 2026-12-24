#!/usr/bin/env python3
"""Real F2 mouse stamps/LOD/UV and undo on an empty, private, authorized local X11 display."""
import argparse
import ctypes as C
from ctypes.util import find_library
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import tempfile
import time

def run(binary, red=False):
    ref=Path(__file__).resolve().parents[1]/'examples/r148-sculpt.scene.json'
    if not re.fullmatch(r'(?:(?:127\.0\.0\.1|localhost|unix|\[::1\]))?:[0-9]+(?:\.[0-9]+)?',os.environ.get('DISPLAY','')):
        raise RuntimeError('Use a new private local X11 display')
    tree=lambda:sp.check_output(['xwininfo','-root','-tree'],text=True)
    if not re.search(r'\b0 children\.',tree()) or re.search(r'0x[0-9a-fA-F]+',sp.check_output(['xprop','-root','_NET_SUPPORTING_WM_CHECK'],text=True)):
        raise RuntimeError('Refusing to send input to an occupied display')
    X=C.CDLL(find_library('X11'));T=C.CDLL(find_library('Xtst'))
    d,k,u,win=C.c_void_p,C.c_int,C.c_uint,C.c_ulong
    def fn(lib,name,restype,*args):
        f=getattr(lib,name);f.restype=restype;f.argtypes=args;return f
    display=fn(X,'XOpenDisplay',d,C.c_char_p)(None);assert display
    sync=fn(X,'XSync',k,d,k);focus=fn(X,'XSetInputFocus',k,d,win,k,win)
    warp=fn(X,'XWarpPointer',k,d,win,win,k,k,u,u,k,k)
    key=fn(T,'XTestFakeKeyEvent',k,d,u,k,win);mouse=fn(T,'XTestFakeButtonEvent',k,d,u,k,win)
    sym=fn(X,'XStringToKeysym',win,C.c_char_p);code=fn(X,'XKeysymToKeycode',C.c_ubyte,d,win)
    def until(f,seconds=15):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            result=f()
            if result:return result
            time.sleep(.06)
        raise AssertionError('window state did not settle: '+str(f))
    def pulse():sync(display,0);time.sleep(.12)
    def tap(name,ctrl=False):
        mod=code(display,sym(b'Control_L'));c=code(display,sym(name.encode()));assert c
        if ctrl:key(display,mod,1,0)
        key(display,c,1,0);key(display,c,0,0)
        if ctrl:key(display,mod,0,0)
        pulse()
    binary=binary.resolve()
    with tempfile.TemporaryDirectory() as t:
        root=Path(t); scene=root/'clay.json';shutil.copyfile(ref,scene)
        p=sp.Popen([str(binary),'window','--scene',str(scene)],cwd=root,stdout=sp.DEVNULL,stderr=sp.PIPE)
        try:
            def alive():
                if p.poll() is not None:raise AssertionError(p.stderr.read().decode())
                return re.search(r'(0x[0-9a-fA-F]+) "RozzModeling[^"]*"',tree())
            xid=int(until(alive)[1],16)
            def title():return sp.check_output(['xprop','-id',hex(xid),'WM_NAME'],text=True)
            def wait(s):
                try:until(lambda:s in title())
                except AssertionError as e:raise AssertionError((s,title())) from e
            def move(pos):warp(display,0,xid,0,0,0,0,*pos);pulse()
            def button(down):mouse(display,1,down,0);pulse()
            def click(pos):move(pos);button(1);button(0)
            wait('|');focus(display,xid,1,0);pulse()
            def open_tab():
                tap('F2');wait('Studio / Agent');click((546,120))
                if not red:wait('Studio / Sculpt')
            initial=json.loads(ref.read_bytes());base=initial['objects'][0]['geometry']
            def save():tap('s',True);wait('Saved ');return json.loads(scene.read_bytes())
            def undo():
                tap('z',True);wait('Undid')
                actual=save()
                assert actual==initial,(actual,initial)
            if red:
                open_tab();time.sleep(.5);assert 'Studio / Sculpt' not in title()
                print('R147 does not expose a Sculpt tab');return
            got={}
            for name,keypos,expected in [('Smooth',(365,178),[0,0,.3]),('Inflate',(507,178),[0,0,.68]),('Grab',(649,178),[4*6./71.,0,.5])]:
                open_tab();click(keypos);wait('Sculpt / '+name)
                move((509,238));button(1)
                if name=='Grab':move((513,238))
                button(0);wait(name+' applied');tap('Escape')
                actual=save();g=actual['objects'][0]['geometry'];assert g['indices']==base['indices']
                assert all(abs(a-b)<1e-5 for a,b in zip(g['positions'][24],expected)),(name,g['positions'][24],expected)
                assert [g['positions'][j] for j in [0,6,42,48]]==[base['positions'][j] for j in [0,6,42,48]]
                got[name]=g['positions'][24];undo()
                tap('y',True);wait('Redid');assert save()==actual;undo()
            open_tab();click((554,297));wait('LOD applied');tap('Escape');lod=save()
            n=len(lod['objects'][0]['geometry']['indices'])//3;assert n==54,n;undo()
            open_tab();click((659,297));wait('UV atlas applied');tap('Escape');uv=save()['objects'][0]['geometry']
            assert len(uv['uv'])==len(uv['positions'])==49;assert uv['indices']==base['indices'];undo()
            print(json.dumps({'actual_window_mouse_brush_centers':got,'original_triangles':72,'lod_triangles':n,'uv_vertices':len(uv['uv']),'undo_all_exact':True,'redo_brushes_exact':True,'display':'private X11'},ensure_ascii=False))
        finally:
            p.terminate()
            try:p.wait(timeout=4)
            except sp.TimeoutExpired:p.kill();p.wait()
            p.stderr.close()
            fn(X,'XCloseDisplay',k,d)(display)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('binary',type=Path);p.add_argument('--red',action='store_true');a=p.parse_args();run(a.binary,a.red)
