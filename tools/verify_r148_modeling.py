#!/usr/bin/env python3
"""Public geometry, UV and typed-failure witnesses, independent of the Rust kernels."""
import argparse
import collections
import copy
import json
import subprocess
import tempfile
from pathlib import Path
from verify_planar_uv0 import scene as native_scene, decode_glb

def mesh_grid(n=7):
    points=[[x-3.,y-3.,.5 if x==3 and y==3 else 0.] for y in range(n) for x in range(n)]
    idx=[]
    for y in range(n-1):
        for x in range(n-1):
            a=n*y+x
            idx.extend([a,a+1,a+n+1,a,a+n+1,a+n])
    return points,idx

def check(exe,where):
    original='карта'
    def put(s,o):
        p=where/(s+'.json');p.write_text(json.dumps(o,ensure_ascii=False),encoding='utf-8');return p
    def call(*args,code=None):
        d=subprocess.run([exe,*map(str,args)],capture_output=True,timeout=60,check=False)
        if code:
            assert d.returncode and not d.stdout,(args,d.stdout,d.stderr)
            e=json.loads(d.stderr)['error'];assert e['code']==code,(args,e)
            return e
        assert d.returncode==0,(args,d.stdout,d.stderr)
        return json.loads(d.stdout)
    def apply(source,ops,label,expect=None):
        args=put(label+'-batch',{'version':1,'commands':ops}); p=where/(label+'.json')
        call('apply','--scene',source,'--commands',args,'--out',p,code=expect)
        assert p.exists()==(expect is None)
        return json.loads(p.read_bytes()) if expect is None else None
    def op(name,**kw): return dict(op=name,id=original,**kw)
    points,indices=mesh_grid()
    scene=native_scene(points,indices,origin=[.125,-.25,.25])
    src=put('original',scene); saved=src.read_bytes()
    center=[0,0,.5]
    got={}
    for brush,parameters,expect in [('smooth',{'strength':.5},[0,0,.25]),('inflate',{'amount':.2},[0,0,.7]),('grab',{'offset':[.12,.01,0]},[.12,.01,.5])]:
        cmd=op('sculpt_mesh',center=center,radius=.75,brush={'kind':brush,**parameters})
        out=apply(src,[cmd],brush)
        g=out['objects'][0]['geometry']
        assert g['indices']==indices and g['positions'][:24]+g['positions'][25:]==points[:24]+points[25:]
        assert all(abs(a-b)<1e-6 for a,b in zip(g['positions'][24],expect)),(brush,g['positions'][24])
        assert out['objects'][0]['material']==scene['objects'][0]['material'] and out['objects'][1:]==scene['objects'][1:]
        got[brush]=g['positions'][24]
    args=op('simplify_mesh',target_triangles=60)
    out=apply(src,[args],'lod'); geom=out['objects'][0]['geometry']
    assert len(geom['indices'])//3==60 and len(geom['positions'])<len(points)
    assert out==apply(src,[args],'lod-repeat')
    def edge_counts(faces):
        c=collections.Counter()
        for i in range(0,len(faces),3):
            a,b,c1=faces[i:i+3];c.update([(a,b),(b,c1),(c1,a)])
        for (u,v),n in c.items(): assert n==1 and c.get((v,u),0)<=1
        return {(u,v) for u,v in c if (v,u) not in c}
    def rim(p,i):return {(tuple(p[a]),tuple(p[b])) for a,b in edge_counts(i)}
    assert rim(points,indices)==rim(geom['positions'],geom['indices'])
    assert sorted(set(geom['indices']))==list(range(len(geom['positions'])))
    assert out['objects'][1:]==scene['objects'][1:] and out['objects'][0]['material']==scene['objects'][0]['material']
    glb=where/'lod.glb'; call('export','--scene',where/'lod.json','--out',glb)
    _,parts=decode_glb(glb); assert len(parts[0]['indices'])==180
    # A bent strip: first two triangles share a chart, next two are another chart.
    p=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[1,0,1],[1,1,1]]
    i=[0,1,2,0,2,3,1,4,5,1,5,2]; panel=put('panel',native_scene(p,i))
    atlas=where/'islands.json';receipt=call('auto-uv0','--scene',panel,'--object',original,'--out',atlas)
    assert (receipt['charts'],receipt['seam_duplicates'])==(2,2),receipt
    data=json.loads(atlas.read_bytes())['objects'][0]['geometry']
    uv=data['uv']; ii=data['indices']
    assert len(data['positions'])==8 and [data['positions'][k] for k in ii]==[p[k] for k in i]
    assert ii[0]==ii[3] and ii[2]==ii[4] and ii[6]==ii[9] and ii[8]==ii[10]
    assert ii[1]!=ii[6] and ii[2]!=ii[11]
    bounds=[]
    for span in (ii[:6],ii[6:]):
        q=[uv[k] for k in span]; bounds.append([min(x[0] for x in q),max(x[0] for x in q),min(x[1] for x in q),max(x[1] for x in q)])
        for a,b,c in (q[:3],q[3:]):
            assert (b[0]-a[0])*(c[1]-a[1])>(b[1]-a[1])*(c[0]-a[0])
    a,b=bounds
    assert a[1]<b[0] or b[1]<a[0] or a[3]<b[2] or b[3]<a[2]
    base_glb=where/'panel.glb';uv_glb=where/'atlas.glb'
    for f,d in [(panel,base_glb),(atlas,uv_glb)]:call('export','--scene',f,'--out',d)
    def corners(f):
        _,parts=decode_glb(f);g=parts[0];return [(g['positions'][k],g['normals'][k]) for k in g['indices']]
    assert corners(base_glb)==corners(uv_glb)
    grab=op('sculpt_mesh',center=center,radius=.75,brush={'kind':'grab','offset':[.2,0,0]})
    for label, source, cmd, reason in [
        ('bad-radius',src,{**grab,'radius':0},'sculpt_range'),
        ('too-far',src,{**grab,'center':[100,100,100]},'sculpt_no_change'),
        ('bad-strength',src,{**grab,'brush':{'kind':'smooth','strength':2}},'sculpt_range'),
        ('long-grab',src,{**grab,'brush':{'kind':'grab','offset':[3,0,0]}},'sculpt_range'),
        ('bad-target',src,{**args,'target_triangles':72},'lod_target'),
        ('locked',panel,{**args,'target_triangles':2},'lod_unreachable'),
        ('lod-atlas',atlas,args,'modeling_attributes'),
        ('sculpt-atlas',atlas,grab,'modeling_attributes'),
        ('box',src,{**grab,'id':'untouched'},'modeling_scope')]:
        apply(source,[cmd],label,reason)
    apply(src,[grab,{**args,'target_triangles':100}],'atomic','lod_target')
    # Native UV command shares the CLI kernel and remains atomic on a late failure.
    assert apply(panel,[op('unwrap_mesh')],'native-uv')==json.loads(atlas.read_bytes())
    apply(atlas,[op('unwrap_mesh')],'existing-uv','auto_uv_exists')
    apply(src,[grab]*9,'too-many-stamps','modeling_budget')
    apply(src,[args,args],'too-many-lods','modeling_budget')
    # Source normals/UVs must not be dropped even without textures.
    smooth_norm=copy.deepcopy(scene);smooth_norm['objects'][0]['geometry']['normals']=[[0,0,1] for _ in points]
    pnorm=put('authored-normals',smooth_norm)
    apply(pnorm,[grab],'normals-refused','modeling_attributes')
    # Preserved existing output when a second command in a batch fails.
    sentinel=where/'sentinel.json';sentinel.write_bytes(b'prior output\n')
    dangerous=put('bad-prefix',{'version':1,'commands':[grab,{**args,'target_triangles':72}]})
    call('apply','--scene',src,'--commands',dangerous,'--out',sentinel,code='lod_target')
    assert sentinel.read_bytes()==b'prior output\n'
    assert saved==src.read_bytes()
    return {'sculpt_center':got,'lod_before_after':[len(indices)//3,len(geom['indices'])//3],
            'fixed_boundary_edges':len(rim(points,indices)),'connected_uv_charts':receipt['charts'],'split_vertices':receipt['seam_duplicates'],'invalid_and_rollback':15}

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('engine',type=Path);args=a.parse_args()
    with tempfile.TemporaryDirectory() as d: print(json.dumps(check(str(args.engine.resolve()),Path(d)),ensure_ascii=False))
