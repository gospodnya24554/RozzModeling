#!/usr/bin/env python3
"""Exercise native Xdnd, hierarchy and isolated text-only SDK via XTest on a
private Linux X11 display. The ONLY endpoint is bound to ephemeral 127.0.0.1
using a synthetic credential and a fixed fixture; no real provider is used."""
import argparse, ctypes as C, hashlib, http.server, json, os, re, subprocess as sp, sys, threading, time
from pathlib import Path
from verify_editor_studio import native_test,until

class Client(C.Structure):
    _fields_=[('type',C.c_int),('serial',C.c_ulong),('send_event',C.c_int),('display',C.c_void_p),('window',C.c_ulong),('kind',C.c_ulong),('format',C.c_int),('data',C.c_long*5)]
class Request(C.Structure):
    _fields_=Client._fields_[:4]+[(k,C.c_ulong) for k in ('owner','requestor','selection','target','property','time')]
class Notify(C.Structure):
    _fields_=Client._fields_[:4]+[(k,C.c_ulong) for k in ('requestor','selection','target','property','time')]

class Dnd:
    def __init__(self,x,d,window):
        self.x=x;self.d=d;self.window=window; ul=C.c_ulong; dp=C.c_void_p
        def fn(n,r,*args):
            f=getattr(x,n);f.argtypes=list(args);f.restype=r;return f
        atom=fn('XInternAtom',ul,dp,C.c_char_p,C.c_int)
        self.at={k:atom(d,k.encode(),0) for k in ['XdndEnter','XdndPosition','XdndDrop','XdndStatus','XdndFinished','XdndSelection','XdndActionCopy','text/uri-list']}
        create=fn('XCreateSimpleWindow',ul,dp,ul,C.c_int,C.c_int,C.c_uint,C.c_uint,C.c_uint,ul,ul)
        self.source=create(d,window,0,0,1,1,0,0,0)
        self.put=fn('XSetSelectionOwner',C.c_int,dp,ul,ul,ul)
        self.send=fn('XSendEvent',C.c_int,dp,ul,C.c_int,C.c_long,dp)
        self.sync=fn('XSync',C.c_int,dp,C.c_int)
        self.check=fn('XCheckTypedWindowEvent',C.c_int,dp,ul,C.c_int,dp)
        self.change=fn('XChangeProperty',C.c_int,dp,ul,ul,ul,C.c_int,C.c_int,dp,C.c_int)
    def proxy(self):
        p=sp.check_output(['xprop','-id',hex(self.window),'XdndProxy'],text=True)
        return re.search(r'window id # (0x[\da-fA-F]+)',p)
    def client(self,to,kind,*words):
        msg=Client(33,0,1,self.d,self.window,self.at[kind],32,(C.c_long*5)(*words))
        self.send(self.d,to,0,0,C.byref(msg));self.sync(self.d,0)
    def event(self,kind,clazz):
        slot=(C.c_long*24)()
        def found():
            return clazz.from_buffer_copy(slot) if self.check(self.d,self.source,kind,C.byref(slot)) else None
        return until(found,7)
    def drop(self,body):
        proxy=int(until(self.proxy)[1],16)
        a=self.at
        self.put(self.d,a['XdndSelection'],self.source,0)
        self.client(proxy,'XdndEnter',self.source,5<<24,a['text/uri-list'],0,0)
        self.client(proxy,'XdndPosition',self.source,0,0,0,a['XdndActionCopy'])
        status=self.event(33,Client);assert status.kind==a['XdndStatus'] and status.data[1]&1
        self.client(proxy,'XdndDrop',self.source,0,0,0,0)
        req=self.event(30,Request);assert req.target==a['text/uri-list'] and req.selection==a['XdndSelection']
        self.change(self.d,req.requestor,req.property,req.target,8,0,C.c_char_p(body),len(body))
        m=Notify(31,0,1,self.d,req.requestor,req.selection,req.target,req.property,req.time)
        self.send(self.d,req.requestor,0,0,C.byref(m));self.sync(self.d,0)
        ended=self.event(33,Client);assert ended.kind==a['XdndFinished']
        return bool(ended.data[1]&1)

def verify(binary,backend):
    requests=[]
    class Mock(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            n=int(self.headers['content-length']);assert n<2048
            payload=json.loads(self.rfile.read(n));requests.append((self.path,self.headers.get('Authorization'),payload))
            reply={"choices":[{"message":{"content":'{"version":1,"commands":[{"op":"delete_object","id":"Cube"}]}'}}],"usage":{"prompt_tokens":12,"completion_tokens":12}}
            out=json.dumps(reply).encode();self.send_response(200);self.send_header('Content-Length',str(len(out)));self.end_headers();self.wfile.write(out)
        def log_message(self,*a):pass
    with http.server.ThreadingHTTPServer(('127.0.0.1',0),Mock) as srv:
        t=threading.Thread(target=srv.serve_forever,daemon=True);t.start()
        env={"ROZZ_STUDIO_PYTHON":sys.executable,"ROZZ_STUDIO_ENDPOINT":f'http://127.0.0.1:{srv.server_port}/v1',
             "ROZZ_STUDIO_MODEL":"fixture","ROZZ_STUDIO_MAX_TOKENS":"19","ROZZ_STUDIO_API_KEY":"synthetic-only","NO_PROXY":"127.0.0.1","no_proxy":"127.0.0.1"}
        def extend(*,xid,display,x,title,wait,click,tap,viewport,block,scene,root,backend):
            original=scene.read_bytes(); clear=viewport(); dnd=Dnd(x,display,xid)
            # Other tabs never claim native drops.
            assert not dnd.proxy()
            tap('F2');wait('Studio / Agent')
            click((354,117));wait('Studio / Scene');until(dnd.proxy)
            click((690,215));wait('Position updated')
            tap('Escape');wait('Studio closed');tap('s',True);wait('Saved ')
            assert json.loads(scene.read_bytes())['objects'][0]['position'][0]==.25
            tap('z',True);wait('Undid');tap('s',True);wait('Saved ')
            assert json.loads(scene.read_bytes())['objects'][0]['position'][0]==0
            initial=json.loads(scene.read_text())
            other=json.loads(json.dumps(initial));other['objects'][0]['id']='Imported';other['objects'][0]['position']=[1.5,.5,0]
            other['objects'][0]['material']['base_color']=[.05,.8,.2]
            imported=root/'Персонаж с пробелом.json';imported.write_text(json.dumps(other))
            glb=root/'Dropped two colors.glb'
            glbscene=json.loads(json.dumps(other)); red=json.loads(json.dumps(other['objects'][0]));red.update(id="Red",position=[-1.6,.5,0]);red['material']['base_color']=[.8,.05,.1];glbscene['objects'].append(red)
            source=root/'two.json';source.write_text(json.dumps(glbscene))
            sp.run([binary,'export','--scene',source,'--out',glb],check=True,capture_output=True)
            arrived=lambda path:(path.as_uri()+'\r\n').encode()
            tap('F2');wait('Studio / Agent');click((350,117));wait('Studio / Scene')
            assert not dnd.drop(b'file://not-local.example/secret.json\r\n');wait('Drop rejected')
            assert not dnd.drop(arrived(glb)+arrived(imported));wait('Drop rejected')
            prev=scene.read_bytes()
            junk=root/'bad.json';junk.write_text('broken')
            assert not dnd.drop(arrived(junk));wait('Drop rejected');assert scene.read_bytes()==prev
            f=root/'indirect.glb';f.symlink_to(glb);assert not dnd.drop(arrived(f));wait('Drop rejected')
            assert dnd.drop(arrived(glb));wait('Imported dropped GLB')
            assert not dnd.drop(arrived(imported));wait('save or undo');assert scene.read_bytes()==prev
            tap('Escape');wait('Studio closed');tap('s',True);wait('Saved ')
            saved=json.loads(scene.read_text());assert len(saved['objects'])==3
            colors=[ob['material']['base_color'] for ob in saved['objects']]
            assert any(c[0]>.7 and c[1]<.2 for c in colors) and any(c[1]>.7 and c[0]<.2 for c in colors),colors
            tap('z',True);wait('Undid');tap('s',True);wait('Saved ');assert len(json.loads(scene.read_text())['objects'])==1
            keep=scene.read_bytes()
            tap('F2');wait('Studio / Agent');click((350,117));wait('Studio / Scene')
            black=json.loads(json.dumps(initial));black['trace_media']={"fog":{"min":[-10,-10,-10],"max":[10,10,10],"extinction":8,"albedo":[0,0,0]}}
            fog=root/'volume room.json';fog.write_text(json.dumps(black));before_fog=fog.read_bytes()
            assert dnd.drop(arrived(fog));wait('Opened dropped JSON')
            if backend=='gpu': assert 'GPU Surface' in title() and viewport()!=clear,title()
            assert fog.read_bytes()==before_fog and scene.read_bytes()==keep
            click((445,117));wait('Studio / AI')
            for ch in 'hello':tap(ch);time.sleep(.05)
            tap('Return');time.sleep(.4);assert not requests
            before=viewport();click((348,238));wait('Text reply ready')
            assert viewport()==before,'model reply must not apply commands'
            assert len(requests)==1,requests
            path,key,payload=requests[0]
            assert path=='/v1/chat/completions' and key=='Bearer synthetic-only'
            assert payload['max_tokens']==19 and payload['model']=='fixture' and 'tools' not in payload
            assert payload['messages'][1]=={'role':'user','content':'hello'}
            assert 'Cube' not in json.dumps(payload) and 'scene.json' not in json.dumps(payload)
            assert scene.read_bytes()==keep and fog.read_bytes()==before_fog
            # Actual minimum admitted 286px Studio panel in a 310x400 non-sidebar client.
            resize=x.XResizeWindow;resize.argtypes=[C.c_void_p,C.c_ulong,C.c_uint,C.c_uint];resize.restype=C.c_int
            resize(display,xid,310,400);dnd.sync(display,0);time.sleep(.65)
            click((69,117));wait("Studio / Scene")
            click((120,117));wait("Studio / AI");assert len(requests)==1
            print(json.dumps({"minimum_client":"310x400","backend":backend,"native_xdnd_glb_materials":2,"native_json_new_document":True,"dirty_replacement_refused":True,
                              "reject_url_list_symlink_bad_json":True,"hierarchy_position_undo":True,"undo_glb":True,
                              "gpu_volume_changed":backend=='gpu',"typed_text_only_calls":len(requests),"max_tokens":19,"model_command_inert":True}))
        try:native_test(binary,False,backend,extension=extend,extra_env=env)
        finally:srv.shutdown();t.join(3)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('binary',type=Path);p.add_argument('--backend',choices=['cpu','gpu'],required=True)
    a=p.parse_args();verify(a.binary.resolve(),a.backend)
