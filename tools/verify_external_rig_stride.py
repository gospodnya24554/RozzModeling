#!/usr/bin/env python3
"""Independent GLB record-layout witness for the two-material ribbon/fin."""
import argparse
import base64
import json
from pathlib import Path
import struct
from verify_external_rig_materials import fields, independent_scene, source
from verify_external_rig_apng import apng
from verify_external_skin_pose import Builder, good, refused, run, sha, write_glb

ATTRS=('POSITION','NORMAL','JOINTS_0','WEIGHTS_0')
LAYOUTS=((64, {'WEIGHTS_0':0,'POSITION':20,'JOINTS_0':36,'NORMAL':44}, 34962),
         (52, {'NORMAL':0,'JOINTS_0':12,'WEIGHTS_0':20,'POSITION':40}, None))
WIDTH,HEIGHT,FPS=195,153,8


def contents(path):
    glb=path.read_bytes()
    tag,version,length,jlen,jtag=struct.unpack_from('<4sIII4s',glb)
    assert (tag,version,length,jtag)==(b'glTF',2,len(glb),b'JSON')
    blen,btag=struct.unpack_from('<I4s',glb,20+jlen)
    assert (blen,btag)==(len(glb)-28-jlen,b'BIN\0')
    return json.loads(glb[20:20+jlen]),glb[28+jlen:]


def rows(doc,binary,i):
    a=doc['accessors'][i]; v=doc['bufferViews'][a['bufferView']]
    lanes={'VEC3':3,'VEC4':4,'SCALAR':1,'MAT4':16}[a['type']]
    word={5121:1,5123:2,5125:4,5126:4}[a['componentType']]
    size=lanes*word; step=v.get('byteStride',size)
    start=v.get('byteOffset',0)+a.get('byteOffset',0)
    return [binary[start+i*step:start+i*step+size] for i in range(a['count'])]


def layouts(authored, out, *, stride_groups, terminal=False):
    """Independent layout packing only; skin/indices/time/material unchanged."""
    doc,original=contents(authored)
    build=Builder()
    claims={}
    for ordinal,p in enumerate(doc['meshes'][0]['primitives']):
        selected=p['attributes']
        per={role: rows(doc,original,selected[role]) for role in ATTRS}
        if ordinal==1:
            # Both split and interleaved controls use actual UNSIGNED_SHORT joints here.
            per['JOINTS_0']=[struct.pack('<4H',*row) for row in per['JOINTS_0']]
        if ordinal in stride_groups:
            stride,offsets,target=LAYOUTS[ordinal]
            if terminal and ordinal == 0:
                stride=252
            count=len(per['POSITION'])
            end=max(offsets[role]+len(per[role][0]) for role in ATTRS)
            # Test both the exact end of the last field and a longer view
            # with zero intra-record and terminal padding.
            length=count*stride+4 if terminal else (count-1)*stride+end
            new=bytearray(length)
            for i in range(count):
                for role in ATTRS:
                    start=i*stride+offsets[role]; value=per[role][i]
                    new[start:start+len(value)]=value
            view=build.store(new,target)
            build.views[view]['byteStride']=stride
        for role in ATTRS:
            if ordinal in stride_groups:
                off=offsets[role]
            else:
                view=build.store(b''.join(per[role]),34962)
                off=0
            claims[selected[role]]=(view,off,5123 if ordinal==1 and role=='JOINTS_0' else None)
    for i,accessor in enumerate(doc['accessors']):
        if i in claims:
            view,off,component=claims[i]
        else:
            view=build.store(b''.join(rows(doc,original,i)),doc['bufferViews'][accessor['bufferView']].get('target'))
            off=0; component=None
        accessor['bufferView']=view
        if off:
            accessor['byteOffset']=off
        else:
            accessor.pop('byteOffset',None)
        if component:
            accessor['componentType']=component
    build.accessors=doc['accessors']
    build.write(doc,out)


def same_data(a,b):
    d1,b1=contents(a); d2,b2=contents(b)
    count=len(d1['accessors']); assert count==len(d2['accessors'])
    for i in range(count):
        assert rows(d1,b1,i)==rows(d2,b2,i),i
    for doc in (d1,d2):
        del doc['bufferViews'],doc['buffers']
        for a in doc['accessors']:
            del a['bufferView']; a.pop('byteOffset',None)
    assert d1==d2


def make(root):
    root.mkdir(exist_ok=True,parents=True)
    original=root/'authored-base.glb'; source(original)
    control=root/'same-data-split.glb'; layouts(original,control,stride_groups=())
    together=root/'independent-interleaved.glb'; layouts(original,together,stride_groups=(0,1))
    mixed=root/'mixed-per-primitive.glb'; layouts(original,mixed,stride_groups=(0,))
    same_data(control,together); same_data(control,mixed)
    return control,together,mixed


def import_rig(engine, asset, out):
    return run(engine,'import-external-rig','--asset',asset,'--out',out)


def pose_rig(engine, path, flag, value, out):
    return run(engine,'sample-external-rig','--scene',path,flag,value,'--out',out)


def animation(engine, path, out):
    return run(engine,'play-external-rig','--scene',path,'--fps',FPS,'--width',WIDTH,'--height',HEIGHT,'--out',out)


def same_receipt(left,right,*variable):
    return {k:v for k,v in left.items() if k not in variable}=={k:v for k,v in right.items() if k not in variable}


def red(issued,root):
    control,together,mixed=make(root)
    package=root/'control.rig.scene.json'
    control_result=good(import_rig(issued,control,package))
    os=[]
    for flag,value,time in [('--key',1,.375),('--time',.625,.625)]:
        out=root/f'control-{value}.scene.json'
        pose=good(pose_rig(issued,package,flag,value,out))
        actual=json.loads(out.read_bytes()); expected=independent_scene(time)
        assert list(map(fields,actual['objects']))==list(map(fields,expected['objects']))
        os.append({'sha256':sha(out.read_bytes()),'interval':pose['interval'],'time':time})
    for asset in (together,mixed):
        out=root/(asset.stem+'.rig.scene.json')
        error=refused(import_rig(issued,asset,out),'unsupported_skeletal_snapshot','bufferViews.byteStride')
        assert not out.exists()
        (root/(asset.stem+'.red.json')).write_text(json.dumps(error,indent=2)+'\n')
    png=root/'control.png'
    report=good(animation(issued,package,png))
    return {'issued_sha256':sha(issued.read_bytes()),'assets':[{'file':p.name,'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())} for p in (control,together,mixed)],
            'frozen_red':error,'control':control_result,'independent_pose_checks':os,
            'apng':{'bytes':png.stat().st_size,'sha256':sha(png.read_bytes()),'times':report['times_seconds'],'rgb':apng(png,WIDTH,HEIGHT,FPS)}}


def original_package(raw):
    return {'version':1,'kind':'external_rig','glb_base64':base64.b64encode(raw).decode()}


def accepted(issued,engine,frozen,green,baseline):
    green.mkdir(exist_ok=True,parents=True)
    control,together,mixed=make(green)
    padded=green/'maximum-stride-terminal-zeroes.glb'
    layouts(green/'authored-base.glb',padded,stride_groups=(0,1),terminal=True)
    same_data(control,padded)
    rejected_input_root=green/'rejected-layout-inputs'; rejected_input_root.mkdir()
    for path in (together,padded):
        (rejected_input_root/path.name).write_bytes(path.read_bytes())
    reference=frozen/'control.rig.scene.json'
    peered=[]
    for asset in (control,together,mixed,padded):
        work=green/asset.stem; work.mkdir()
        moved=work/'elsewhere'; moved.mkdir()
        native=work/'actual.rig.scene.json'
        raw=asset.read_bytes()
        row=good(import_rig(engine,asset,native))
        assert same_receipt(row,baseline['control'],'out','embedded_bytes','output_bytes')
        assert row['embedded_bytes']==len(raw)
        assert json.loads(native.read_bytes())==original_package(raw)
        report={'input':asset.name,'glb_bytes':len(raw),'glb_sha256':sha(raw),'package_bytes':native.stat().st_size}
        if asset==control:
            assert native.read_bytes()==reference.read_bytes(), 'old envelope bytes changed'
        reopened=moved/native.name; native.rename(reopened)
        asset.unlink()
        extracted=moved/'original.glb'
        good(run(engine,'export-external-rig','--scene',reopened,'--out',extracted))
        assert extracted.read_bytes()==raw, 'embedded layout bytes changed on export'
        for flag,value,t in [('--key',1,.375),('--time',.625,.625)]:
            old=frozen/f'control-{value}.scene.json'
            fresh=moved/f'actual-{value}.scene.json'
            assert good(pose_rig(engine,reopened,flag,value,fresh))['interval']==([1,1] if flag=='--key' else [1,2])
            assert fresh.read_bytes()==old.read_bytes(), 'same native pose must be byte-exact'
            assert list(map(fields,json.loads(fresh.read_bytes())['objects']))==list(map(fields,independent_scene(t)['objects']))
        anim=moved/'actual.png'
        playback=good(animation(engine,reopened,anim))
        assert playback['times_seconds']==baseline['apng']['times']
        assert apng(anim,WIDTH,HEIGHT,FPS)==baseline['apng']['rgb']
        assert anim.read_bytes()==(frozen/'control.png').read_bytes(), 'same rendered APNG bytes changed'
        report['apng_sha256']=sha(anim.read_bytes()); peered.append(report)

    # Legacy direct snapshots still accept only the old dedicated single
    # primitive. Exercise a genuine single cohort after narrowing to one body.
    old_raw=green/'one-old.glb'; strided=green/'one-strided.glb'
    source(old_raw,'ribbon'); layouts(old_raw,strided,stride_groups=(0,))
    direct='import-skeletal-snapshot'
    old_native=green/'old-native.scene.json'; new_native=green/'new-native.scene.json'
    old=good(run(issued,direct,'--asset',old_raw,'--key',1,'--blend-two-weights','--out',old_native))
    new=good(run(engine,direct,'--asset',old_raw,'--key',1,'--blend-two-weights','--out',new_native))
    assert old_native.read_bytes()==new_native.read_bytes() and same_receipt(old,new,'out')
    legacy_error=refused(run(engine,direct,'--asset',strided,'--key',1,'--blend-two-weights','--out',green/'must-not-write.scene.json'),
                         'unsupported_skeletal_snapshot','bufferViews.byteStride')
    old_reject=refused(run(issued,direct,'--asset',strided,'--key',1,'--blend-two-weights','--out',green/'must-not-write.scene.json'),
                       'unsupported_skeletal_snapshot','bufferViews.byteStride')
    assert legacy_error==old_reject and not (green/'must-not-write.scene.json').exists()
    # The corresponding portable single-primitive layout is accepted.
    one=green/'one.rig.scene.json'; good(import_rig(engine,strided,one))
    one_native=green/'one-portable.scene.json'; good(pose_rig(engine,one,'--key',1,one_native))
    assert one_native.read_bytes()==old_native.read_bytes()
    return peered, rejected_input_root


def invalid_layouts(engine, root):
    raw=root/'independent-interleaved.glb'
    padded=root/'maximum-stride-terminal-zeroes.glb'
    def owner(d,ordinal=0):
        return d['meshes'][0]['primitives'][ordinal]
    def attr(d,name,ordinal=0):
        return d['accessors'][owner(d,ordinal)['attributes'][name]]
    def vertex(d,ordinal=0):
        return d['bufferViews'][attr(d,'POSITION',ordinal)['bufferView']]
    def nonvertex(d,accessor):
        return d['bufferViews'][d['accessors'][accessor]['bufferView']]
    def lose_last(d,b):
        v=vertex(d); v['byteLength']-=4
        end=v['byteOffset']+v['byteLength']
        # Preserve globally zero inter-view padding; fail the logical last
        # element extent, not the legacy separate padding check.
        b[end:end+4]=b'\0'*4
    def bad_gap(d,b):
        b[vertex(d)['byteOffset']+16]=0x71
    def bad_terminal(d,b):
        v=vertex(d); b[v['byteOffset']+v['byteLength']-1]=0x9b
    def bad_normal(d,b):
        v=vertex(d,1); struct.pack_into('<f',b,v['byteOffset']+3*v['byteStride'],float('nan'))
    def bad_joint(d,b):
        v=vertex(d,1); struct.pack_into('<H',b,v['byteOffset']+3*v['byteStride']+12+6,64)
    def over(d,b):
        for i in range(2): attr(d,'POSITION',i)['count']=20_000
    stride='bufferViews.byteStride'; bad='invalid_skeletal_glb'; unsupported='unsupported_skeletal_snapshot'
    defects=[
        ('bad-stride',raw,lambda d,b:vertex(d).update(byteStride=62),bad,stride),
        ('above-stride',raw,lambda d,b:vertex(d).update(byteStride=256),bad,stride),
        ('field-crosses-row',raw,lambda d,b:attr(d,'NORMAL').update(byteOffset=56),bad,'NORMAL'),
        ('misaligned-u8-joints',raw,lambda d,b:attr(d,'JOINTS_0').update(byteOffset=34),bad,'JOINTS_0'),
        ('misaligned-view',raw,lambda d,b:vertex(d).update(byteOffset=2),bad,'bufferViews'),
        ('overlap-distinct-fields',raw,lambda d,b:attr(d,'NORMAL').update(byteOffset=24),bad,stride),
        ('duplicate-accessor-role',raw,lambda d,b:owner(d)['attributes'].update(NORMAL=owner(d)['attributes']['POSITION']),bad,'NORMAL'),
        ('unequal-rows',raw,lambda d,b:attr(d,'WEIGHTS_0').update(count=9),bad,'WEIGHTS_0'),
        ('mixed-cohort',raw,lambda d,b:attr(d,'NORMAL').update(bufferView=attr(d,'NORMAL',1)['bufferView']),unsupported,stride),
        ('cross-primitive-reuse',raw,lambda d,b:owner(d,1).update(attributes=owner(d)['attributes']),bad,stride),
        ('wrong-view-target',raw,lambda d,b:vertex(d).update(target=34963),bad,'POSITION'),
        ('indexed-data-alias',raw,lambda d,b:d['accessors'][owner(d)['indices']].update(bufferView=attr(d,'POSITION')['bufferView']),unsupported,stride),
        ('non-vertex-stride',raw,lambda d,b:nonvertex(d,d['skins'][0]['inverseBindMatrices']).update(byteStride=64),unsupported,stride),
        ('partial-last-element',raw,lose_last,bad,'NORMAL'),
        ('nonzero-row-padding',raw,bad_gap,bad,stride),
        ('nonzero-terminal-padding',padded,bad_terminal,bad,stride),
        ('nonfinite-second-normal',raw,bad_normal,bad,'mesh attributes'),
        ('out-of-range-second-u16-joint',raw,bad_joint,bad,'JOINTS_0'),
        ('incorrect-pos-bounds',raw,lambda d,b:attr(d,'POSITION').update(max=[9.,9.,9.]),bad,'POSITION'),
        ('field-offset-overflow',raw,lambda d,b:attr(d,'WEIGHTS_0').update(byteOffset=2**64-4),bad,'WEIGHTS_0'),
        ('view-offset-overflow',raw,lambda d,b:vertex(d).update(byteOffset=2**64-4),bad,'bufferViews'),
        ('over-aggregate-declared-rows',raw,over,'external_rig_budget','meshes'),
    ]
    results=[]; guarded=b'do not replace this owner-controlled destination\n'
    kept=root/'existing.rig.scene.json'; kept.write_bytes(guarded)
    for name,template,inject,code,path in defects:
        doc,bin=contents(template); bin=bytearray(bin)
        inject(doc,bin)
        invalid=root/f'{name}.glb'; write_glb(invalid,doc,bin)
        prior=invalid.read_bytes(); out=root/f'{name}.rig.scene.json'
        results.append(refused(import_rig(engine,invalid,out),code,path))
        assert not out.exists() and invalid.read_bytes()==prior
        refused(import_rig(engine,invalid,kept),'output_conflict','--out')
        assert kept.read_bytes()==guarded
        if name=='nonzero-terminal-padding':
            # Reopen cannot bypass the validation even in a syntactically
            # canonical hand-authored package; sample, extraction and APNG
            # are all no-publish on the unchanged refusal.
            reopened=root/'forged.rig.scene.json'
            raw_package=json.dumps(original_package(prior),separators=(',',':')).encode()+b'\n'
            reopened.write_bytes(raw_package)
            pose=root/'must-not-sample.scene.json'; extract=root/'must-not-export.glb'; anim=root/'must-not-play.png'
            refused(pose_rig(engine,reopened,'--time',.625,pose),code,path)
            refused(run(engine,'export-external-rig','--scene',reopened,'--out',extract),code,path)
            refused(animation(engine,reopened,anim),code,path)
            assert reopened.read_bytes()==raw_package and not any(p.exists() for p in (pose,extract,anim))
    return dict(zip((name for name,*_ in defects),results,strict=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--issued',type=Path,required=True); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--engine',type=Path,help='candidate engine; omit for frozen R117 baseline evidence only')
    a=p.parse_args()
    frozen=a.work.resolve()/'frozen'
    baseline=red(a.issued.resolve(),frozen)
    result={'frozen':baseline}
    if a.engine:
        engine=a.engine.resolve()
        cases,invalid=accepted(a.issued.resolve(),engine,frozen,a.work.resolve()/'green',baseline)
        result.update(engine_sha256=sha(engine.read_bytes()),layouts=cases,refusals=invalid_layouts(engine,invalid))
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
