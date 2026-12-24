#!/usr/bin/env python3
"""Exact rational midpoint oracle + actual R132 RED / candidate MCP stdio replay.
Uses only the Python standard library. The fixture launch paths belong to this
harness, not tool arguments. Requires a new evidence directory and a pinned ELF.
"""
import argparse
import base64
import copy
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import random
import select
import struct
import subprocess
import time

QUERY = 'scene_check_triangle_crossings'
RED_ELF = 'da4da466c7376f8712e191d0f90796e67c62ec14514ac6c02a0039936f9e8f60'
KNOWN_SHA = '58f1814bf673ade3b61767ea1fcd82cce4b643cff614dea558a8c43668e1f76f'
MODERN = '2026-07-28'
PROTOCOL = 'io.modelcontextprotocol/protocolVersion'
CLIENT_CAP = 'io.modelcontextprotocol/clientCapabilities'
AXIS_SINE2_LIMIT = F(1, 2**40)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def encoded(data):
    return (json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)+'\n').encode()


def float32(x):
    return F(struct.unpack('<f', struct.pack('<f', x))[0])


def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))


def mix(a,b,u):
    return tuple(x+(y-x)*u for x,y in zip(a,b))


def cross(a,b):
    ax,ay,az=a;bx,by,bz=b
    return ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def normal(a):
    return cross(sub(a[1],a[0]),sub(a[2],a[0]))


def bary(t,p):
    # Gram-system barycentric evaluation, not the production 1D overlap.
    a,b,c=t; x=sub(b,a); y=sub(c,a); v=sub(p,a)
    xx,xy,yy=dot(x,x),dot(x,y),dot(y,y)
    xv,yv=dot(x,v),dot(y,v); d=xx*yy-xy*xy
    assert d>0
    u=(xv*yy-yv*xy)/d; w=(yv*xx-xv*xy)/d
    return 1-u-w,u,w


def classify(a,b):
    if any(max(p[k] for p in a)<min(p[k] for p in b) or max(p[k] for p in b)<min(p[k] for p in a) for k in range(3)):
        return 'outside_boxes'
    na,nb=normal(a),normal(b)
    if not any(na) or not any(nb):
        return 'ambiguous'
    sa=[dot(nb,sub(p,b[0])) for p in a]; sb=[dot(na,sub(p,a[0])) for p in b]
    if not any(sa) and not any(sb):
        return 'coplanar'
    if min(sa)>=0 or max(sa)<=0 or min(sb)>=0 or max(sb)<=0:
        return 'no_hit'
    # Candidate points are only original edge/plane intersections that are
    # also in the other closed triangle. A strict midpoint then witnesses
    # both *relative* interiors. Fractions use the actual F32 words as input.
    events=set()
    for tri,other,signs in ((a,b,sa),(b,a,sb)):
        for i,j in ((0,1),(1,2),(2,0)):
            si,sj=signs[i],signs[j]
            for k,s in ((i,si),(j,sj)):
                if not s and min(bary(other,tri[k]))>=0:
                    events.add(tri[k])
            if si*sj<0:
                p=mix(tri[i],tri[j],si/(si-sj))
                if min(bary(other,p))>=0:
                    events.add(p)
    proper=any(min(bary(a,mix(p,q,F(1,2))))>0 and min(bary(b,mix(p,q,F(1,2))))>0
               for p,q in itertools.combinations(events,2))
    # Intentional product safety profile; separately pin mathematically real
    # crossings that are too close to parallel to certify in this scope.
    x=cross(na,nb)
    if dot(x,x)<=AXIS_SINE2_LIMIT*dot(na,na)*dot(nb,nb):
        return 'near_crossing' if proper else 'ambiguous'
    if len(events)==1:
        # Equality of rational, nonrepresentable section endpoints can leave
        # conservative f64 encodings unordered. Never admit a crossing here.
        return 'point_only'
    return 'proper' if proper else 'no_hit'


def oracle(positions, faces):
    points=[tuple(map(float32,p)) for p in positions]
    tris=[tuple(points[i] for i in ids) for ids in faces]
    pairs={'proper':[],'coplanar':[],'ambiguous':[],'near_crossing':[],'point_only':[]}
    candidate=0
    for i,j in itertools.combinations(range(len(tris)),2):
        tag=classify(tris[i],tris[j])
        candidate+=tag!='outside_boxes'
        if tag in pairs:
            pairs[tag].append([i,j])
    return expected(len(positions),len(faces),candidate,*[pairs[k] for k in ('proper','coplanar','ambiguous','near_crossing','point_only')])


def expected(vertices,faces,candidates,proper,coplanar,ambiguous,near,points):
    return {'position_count':vertices,'face_count':faces,'total_face_pairs':faces*(faces-1)//2,
            'aabb_candidate_pairs':candidates,'proper_crossing_pairs':len(proper),
            'examples':proper[:16],'examples_truncated':len(proper)>16,
            'coplanar_candidate_pairs':len(coplanar),'ambiguous_pairs':len(ambiguous)+len(near),
            'mathematically_proper_but_policy_near_parallel':near,
            'mathematically_point_only_with_possible_numeric_ambiguity':points}


def material(): return {'base_color':[1,1,1],'roughness':.8,'metallic':0}


def geometry(positions,faces,colored=False):
    inds=list(itertools.chain.from_iterable(faces))
    if not colored:
        return {'kind':'mesh','positions':positions,'indices':inds}
    flat=list(itertools.chain.from_iterable(positions))
    vals=lambda q,fmt:base64.b64encode(struct.pack('<'+fmt*len(q),*q)).decode('ascii')
    n=[0.,0.,1.]*len(positions)
    return {'kind':'mesh_compact_rgb','positions':vals(flat,'f'), 'indices':'u16le:'+vals(inds,'H'),
            'normals':vals(n,'f'),'rgb_f32le':vals([.25,.5,.75]*len(positions),'f')}


def scene(geom,translation=(0,0,0),cover=False):
    obj={'id':'specimen','position':list(translation),'geometry':geom,'material':material()}
    s={'version':1,'camera':{'eye':[1,1,5],'target':[0,0,0],'fov_y_deg':40},
       'light':{'direction':[.25,1,.75],'color':[1,1,1],'intensity':2},'objects':[obj]}
    if cover:
        s['camera']['eye']=[0,0,5]
        s['objects'].append({'id':'foreground','position':[0,0,1.9],
            'geometry':{'kind':'box','size':[.8,.8,.3]},'material':material()})
    return s


A=[[-1,-1,0],[1,-1,0],[0,1,0]]
B=[[0,-.5,-1],[0,-.5,1],[0,.5,0]]
FACES=[[0,1,2],[3,4,5]]


def corpus(out):
    cases={}
    def add(name,p,ix,known=None,**opts):
        s=scene(geometry(p,ix,opts.pop('colored',False)),**opts)
        predict=oracle(p,ix) if known is None else known
        f=out/(name+'.json'); f.write_bytes(encoded(s)); cases[name]=(f,predict)
        return predict
    assert add('known-crossing',A+B,FACES)['proper_crossing_pairs']==1
    assert sha(cases['known-crossing'][0])==KNOWN_SHA
    assert add('local-position-shift',A+B,FACES,translation=(151,31,-12))==cases['known-crossing'][1]
    pos=[[x+64,y-32,z+16] for x,y,z in A+B]
    assert add('translated-vertices',pos,FACES,translation=(-64,32,-16))==cases['known-crossing'][1]
    assert add('reverse-winding',A+B,[[2,1,0],[3,5,4]])==cases['known-crossing'][1]
    add('compact-vertex-color',A+B,FACES,colored=True)
    c=add('aabb-overlap-line-disjoint',[[-1,0,0],[1,.75,0],[0,1,0],[0,-1,-1],[0,-1,1],[0,.25,0]],FACES)
    assert c['aabb_candidate_pairs']==1 and c['proper_crossing_pairs']==0
    assert add('boxes-disjoint',A+[[x+2.5,y,z] for x,y,z in B],FACES)['aabb_candidate_pairs']==0
    p=[[0,0,0],[-1,1,0],[1,1,0],[0,1,-1],[0,1,1]]; pair=[[0,1,2],[0,3,4]]
    assert add('shared-vertex-proper',p,pair)['proper_crossing_pairs']==1
    q=p[:3]+[[0,-1,-1],[0,-1,1]]
    assert add('shared-vertex-only',q,pair)['proper_crossing_pairs']==0
    q=[[0,0,0],[1,0,0],[0,1,0],[0,0,1]]
    assert add('shared-edge',q,[[0,1,2],[0,1,3]])['proper_crossing_pairs']==0
    q=[[0,0,0],[1,0,0],[0,1,0],[.125,.125,0],[.625,.125,0],[.125,.125,1]]
    assert add('only-one-triangle-edge',q,FACES)['proper_crossing_pairs']==0
    assert add('coplanar',[*A,[-.5,-.5,0],[.5,-.5,0],[0,.5,0]],FACES)['coplanar_candidate_pairs']==1
    z=2**-23
    assert add('near-parallel',[*A,[-.75,-.75,-z],[.75,-.75,z],[0,.75,0]],FACES)['mathematically_proper_but_policy_near_parallel']==[[0,1]]
    add('history-and-pick',A+B,FACES,cover=True)
    positions=[]; faces=[]
    for i in range(20):
        positions.extend([x+3*i,y,z] for x,y,z in A+B)
        faces.extend([[6*i,6*i+1,6*i+2],[6*i+3,6*i+4,6*i+5]])
    counts=add('first-16-canonical-pairs',positions,faces)
    assert counts['proper_crossing_pairs']==20 and counts['examples']==[[2*i,2*i+1] for i in range(16)]
    positions=A*512; faces=[[3*i,3*i+1,3*i+2] for i in range(512)]
    # All triangles are the same finite surface, with disjoint vertex IDs.
    # Use a direct combinatorial proof rather than allocate a list of 130816 pairs.
    hard={'position_count':1536,'face_count':512,'total_face_pairs':130816,
        'aabb_candidate_pairs':130816,'proper_crossing_pairs':0,'examples':[],
        'examples_truncated':False,'coplanar_candidate_pairs':130816,'ambiguous_pairs':0,
        'mathematically_proper_but_policy_near_parallel':[],
        'mathematically_point_only_with_possible_numeric_ambiguity':[]}
    add('at-hard-cap',positions,faces,known=hard)
    # R132 already refuses any unreferenced native position. 1537 legal
    # referenced positions necessarily require at least 513 triangles.
    keep=positions+[A[0]]
    add('too-many-positions',keep,faces+[[1536,1,2]],known={'error':'triangle_crossing_budget'})
    add('too-many-faces',A,[[0,1,2]]*513,known={'error':'triangle_crossing_budget'})
    cases['unsupported-box']=(out/'unsupported-box.json', {'error':'triangle_crossing_scope'})
    cases['unsupported-box'][0].write_bytes(encoded(scene({'kind':'box','size':[1,1,1]})))
    # Fixed independent rational corpus: actual integer/half-integer source
    # words, reject degenerate faces before writing the scene.
    rng=random.Random(310395)
    for i in range(8):
        p=[]; faces=[]
        while len(faces)<8:
            a=[tuple(rng.randrange(-8,9)/2 for _ in range(3)) for _ in range(3)]
            if not any(normal(a)):continue
            j=len(p); p.extend(a); faces.append([j,j+1,j+2])
        add(f'fraction-ensemble-{i}',p,faces)
    # Predeclared exact singleton contacts in the fixed ensembles: neither
    # intersection contains any point in both relative interiors.
    for key,pair in [('fraction-ensemble-1',[0,6]),('fraction-ensemble-7',[3,7])]:
        assert cases[key][1]['mathematically_point_only_with_possible_numeric_ambiguity']==[pair]
    return cases


class Wire:
    def __init__(self,exe,src,out,version=MODERN):
        self.out=out;self.seq=0;self.modern=(version==MODERN);self.version=version
        self.p=subprocess.Popen([exe,'mcp','--scene',src],cwd=out,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if not self.modern:
            assert self.ask('initialize',{'protocolVersion':version,'capabilities':{},'clientInfo':{'name':'R134 oracle','version':'1'}})['result']['protocolVersion']==version
            self.notify('notifications/initialized',{})

    def send(self,data):
        self.p.stdin.write(json.dumps(data,separators=(',',':'),allow_nan=False).encode()+b'\n'); self.p.stdin.flush()

    def notify(self,m,p):
        self.send({'jsonrpc':'2.0','method':m,'params':p})

    def ask(self,m,p):
        self.seq+=1
        if self.modern: p=dict(p,**{'_meta':{PROTOCOL:MODERN,CLIENT_CAP:{}}})
        self.send({'jsonrpc':'2.0','id':self.seq,'method':m,'params':p})
        assert select.select([self.p.stdout],[],[],10)[0],f'no response for {m}'
        raw=self.p.stdout.readline()
        if not raw:
            self.p.wait(timeout=10)
            raise AssertionError(f'no stdio JSON for {m}: exit {self.p.returncode}; stderr {self.p.stderr.read().decode()}')
        response=json.loads(raw)
        assert response['id']==self.seq and response['jsonrpc']=='2.0'
        if 'result' in response and self.modern:assert response['result']['resultType']=='complete'
        return response

    def tool(self,n,p,error=None):
        r=self.ask('tools/call',{'name':n,'arguments':p})['result']
        assert r['isError']==(error is not None),r
        data=json.loads(r['content'][0]['text'])
        if self.version=='2024-11-05':assert 'structuredContent' not in r
        else: assert data==r['structuredContent']
        if error is not None:assert data['error']['code']==error and 'triangle_crossings' not in data,(error,data)
        if n==QUERY:assert len(r['content'])==1
        return data

    def opened(self):return self.tool('scene_open',{})['scene_id']

    def done(self):
        self.p.stdin.close(); assert self.p.wait(timeout=10)==0; assert not self.p.stdout.read(); assert not self.p.stderr.read()


def ask_cross(w,id,rev=0,name='specimen',error=None):
    return w.tool(QUERY,{'scene_id':id,'expected_revision':rev,'object_id':name},error)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=('oracle','red','green'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--engine',type=Path)
    ap.add_argument('--expected-engine-sha256')
    a=ap.parse_args(); out=a.out.resolve();out.mkdir()
    cases=corpus(out)
    report={'mode':a.mode,'oracle':'binary F32 converted to exact Fraction; enumerate edge/plane events in both closed triangles, strict barycentric midpoint in both interiors; near-parallel sine2 <=2^-40 is deliberately inconclusive',
        'fixtures':{n:{'source_sha256':sha(p),'oracle_expected':v} for n,(p,v) in cases.items()}}
    if a.mode!='oracle':
        assert a.engine and a.expected_engine_sha256; exe=a.engine.resolve(); report['actual_engine_sha256']=sha(exe); assert report['actual_engine_sha256']==a.expected_engine_sha256
        initial={p.name:sha(p) for p in out.iterdir()}
        p,_=cases['known-crossing']; w=Wire(exe,p,out)
        tools=w.ask('tools/list',{})['result']['tools']; named=[t for t in tools if t['name']==QUERY]; id=w.opened()
        if a.mode=='red':
            assert report['actual_engine_sha256']==RED_ELF and not named
            quality=w.tool('scene_validate',{'scene_id':id,'quality':True}); report['old_quality']=quality['assessment']
            assert quality['assessment']['status']=='clean' and quality['assessment']['rating']['passed_triangles']==2 and quality['geometry']['triangles']==2,quality
            bad=w.ask('tools/call',{'name':QUERY,'arguments':{'scene_id':id,'expected_revision':0,'object_id':'specimen'}})
            assert bad['error']['code']==-32602
            report['new_tool_absent_jsonrpc_error']=bad['error'];w.done()
        else:
            tool,=named; assert tool['annotations']['readOnlyHint'] and not tool['annotations']['openWorldHint']; assert sorted(tool['inputSchema']['required'])==['expected_revision','object_id','scene_id']; assert not tool['inputSchema']['additionalProperties']; w.done()
            report['observed']={}
            for name,(p,v) in cases.items():
                temp=Wire(exe,p,out); sid=temp.opened(); d=ask_cross(temp,sid,error=v.get('error'))
                if 'error' not in v:
                    r=d['triangle_crossings']; expected_counts={k:x for k,x in v.items() if not k.startswith('mathematically_') and k!='ambiguous_pairs'}
                    assert {k:r[k] for k in expected_counts}==expected_counts,(name,r,v)
                    amin=v['ambiguous_pairs']; amax=amin+len(v['mathematically_point_only_with_possible_numeric_ambiguity'])
                    assert amin<=r['ambiguous_pairs']<=amax,(name,r,v)
                    status=('proper_crossing_found' if r['proper_crossing_pairs'] else 'inconclusive' if r['coplanar_candidate_pairs'] or r['ambiguous_pairs'] else 'no_proper_crossing_detected')
                    assert r['status']==status and 'clean' not in str(r).lower() and r['scope']=='authored_object_local_triangles',(name,r,v)
                report['observed'][name]=d.get('triangle_crossings',d.get('error')); temp.done()
            for version in ('2024-11-05','2025-11-25'):
                legacy=Wire(exe,cases['known-crossing'][0],out,version); old_id=legacy.opened(); ret=ask_cross(legacy,old_id)
                assert ret['triangle_crossings']==report['observed']['known-crossing']; legacy.done()
                report['legacy_'+version+'_matches_modern']=True
            temp=Wire(exe,cases['history-and-pick'][0],out); s=temp.opened()
            temp.tool('scene_apply',{'scene_id':s,'expected_revision':0,'batch':{'version':1,'commands':[{'op':'modify_object','id':'specimen','position':[.125,0,0]}]}})
            temp.tool('scene_undo',{'scene_id':s,'expected_revision':1})
            before=temp.tool('scene_inspect',{'scene_id':s,'full':True}); assert before['revision']==2 and before['redo_depth']==1
            frame=temp.tool('scene_preview',{'scene_id':s,'width':96,'height':72,'pick_receipt':True}); pixel={'scene_id':s,'expected_revision':2,'preview_receipt':frame['preview_receipt'],'pixel':[47,35]}
            pick=temp.tool('scene_locate_static_bend_anchor',pixel); assert pick['hit']['object_id']=='foreground'
            ask_cross(temp,s,2); ask_cross(temp,s,1,error='revision_conflict'); ask_cross(temp,s,2,'missing',error='unknown_object')
            temp.tool(QUERY,{'scene_id':s,'expected_revision':2,'object_id':'specimen','path':'not-opened'},'invalid_arguments')
            after=temp.tool('scene_inspect',{'scene_id':s,'full':True}); assert encoded(before)==encoded(after)
            assert pick==temp.tool('scene_locate_static_bend_anchor',pixel); temp.done(); report['inspect_full_json_sha256_before_after']=digest(encoded(before));report['same_committed_pick_after_success_and_refusal']=True
            temp=Wire(exe,cases['known-crossing'][0],out); id=temp.opened(); rate=False
            for _ in range(32):
                r=temp.ask('tools/call',{'name':QUERY,'arguments':{'scene_id':id,'expected_revision':0,'object_id':'specimen'}})['result']
                if r['isError']:
                    assert r['structuredContent']['error']['code']=='rate_limited';rate=True;break
            assert rate; time.sleep(.65); assert ask_cross(temp,id)['triangle_crossings']['proper_crossing_pairs']==1; temp.done();report['rate_limit_then_read_only_retry']=True
        assert {p.name:sha(p) for p in out.iterdir()}==initial
        report['fixture_bytes_and_directory_unchanged_during_mcp']=True
    (out/'receipt.json').write_bytes(encoded(report))
    print(a.mode,len(cases),'frozen fixtures',sha(out/'receipt.json'))


if __name__=='__main__':main()
