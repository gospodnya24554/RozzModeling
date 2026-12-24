#!/usr/bin/env python3
"""Actual candidate CLI replay against a portable issued-R129 proof directory."""
import argparse
import json
from pathlib import Path
import struct
import shutil

import numpy as np
from PIL import Image

from verify_external_actor_arm_red import ELF,BO_GLB,DIMS,ROUTE,VIEW,ACTOR,call,good,sha

CASES=(("Run",8,0x3e4ccccd),("Walk",24,0x3f1a40ed))
ANGLES=(("neutral",0.,0.),("parent",5.,0.),("child",0.,-7.),("both",5.,-7.))
V1=struct.Struct("<8sI3f")
V2=struct.Struct("<8sI3f3If")
V3=struct.Struct("<8sI3f3I2f")
UPPER="upperarm01.R"
LOWER="lowerarm01.R"


def pair(up,lo):
    return tuple(x for j,a in ((UPPER,up),(LOWER,lo)) if a is not None
                 for x in ("--joint-z",f"{j}={a}"))


def key(clip,index):
    return "--clip",clip,"--key",str(index)


def rgba(path):
    with Image.open(path) as im:
        assert im.size==(320,240)
        return np.asarray(im.convert("RGB"))


def wire(payload,clip,index,time_word,upper,lower,xyz=(0.,0.,0.)):
    if not (upper or lower):
        return V1.pack(b"RZACTR1\0",len(payload),*xyz)+payload
    if (clip,index,upper)==("Walk",12,0.):
        return V2.pack(b"RZACTR2\0",len(payload),*xyz,12,78,time_word,lower)+payload
    return V3.pack(b"RZACTR3\0",len(payload),*xyz,int(clip=="Run"),index,time_word,upper,lower)+payload


def verify(exe,bo,evidence,out,travel):
    assert sha(bo)==BO_GLB
    original=json.loads((evidence/'frozen-cli-final/red-cli.json').read_text())
    assert original['issued_elf_sha256']==ELF
    oracle=json.loads((evidence/'independent/oracle.json').read_text())
    baseline=json.loads((evidence/'frozen-exact-key.json').read_text())
    assert baseline['frozen_r129_elf_sha256']==ELF and oracle['base_elf_sha256']==ELF
    payload=bo.read_bytes()
    out.mkdir()
    prior=out/'unmoved'
    prior.mkdir()
    b=prior/'source.glb';shutil.copyfile(bo,b)
    p=prior/'neutral.rzactor'
    good(call(exe,'place-external-actor','--asset',b,'--translate','0,0,0','--out',p))
    root=out/'projects';root.mkdir()
    p=p.rename(root/'neutral.rzactor')
    b.unlink();prior.rmdir()
    assert sha(p)==original['neutral_sha256']

    result={"exe_sha256":sha(exe),"asset_sha256":BO_GLB,"source_removed":not prior.exists(),
            "views":{},"refusals":{},"ordinary_apng":{}}
    def reject(label,code,action,*argv,existing=False):
        target=out/(label+(".png" if action in (VIEW,'play-external-rig') else ".rzactor"))
        if existing: target.write_bytes(b"occupied exact sentinel")
        rc,fault=call(exe,action,*argv,"--out",target)
        assert rc and not fault["ok"] and fault["error"]["code"]==code,(label,fault)
        assert target.read_bytes()==b"occupied exact sentinel" if existing else not target.exists()
        result["refusals"][label]=fault["error"]

    def set_pose(src,dst,clip,n,up,lo,*extra):
        return good(call(exe,ROUTE,ACTOR,src,*key(clip,n),*pair(up,lo),*extra,'--out',dst))

    v={
        "legacy":root/'legacy.rzactor',
        "legacy-expand":root/'legacy-expanded.rzactor',
        "legacy-back":root/'legacy-restored.rzactor',
    }
    legacy=original["legacy_walk12_existing_edit"]
    good(call(exe,ROUTE,ACTOR,p,*key("Walk",12),'--joint',LOWER,'--local-z-deg','5','--out',v["legacy"]))
    assert sha(v["legacy"])==legacy["project_sha256"]
    assert v["legacy"].read_bytes()==wire(payload,"Walk",12,0x3e9a40ed,0.,5.)
    legacy_view=out/'legacy-preview.png'
    receipt=good(call(exe,VIEW,ACTOR,v['legacy'],*key('Walk',12),*DIMS,'--out',legacy_view))
    assert sha(legacy_view)==legacy["preview_sha256"]
    assert {k:v for k,v in receipt.items() if k!='out'}=={k:v for k,v in legacy["view_receipt"].items() if k!='out'}
    result["legacy_v2"]={"project_sha256":sha(v["legacy"]),"preview_sha256":sha(legacy_view)}
    set_pose(v['legacy'],v['legacy-expand'],'Walk',12,5,None)
    assert v['legacy-expand'].read_bytes()==wire(payload,"Walk",12,0x3e9a40ed,5.,5.)
    set_pose(v['legacy-expand'],v['legacy-back'],'Walk',12,0,None)
    assert v['legacy-back'].read_bytes()==v['legacy'].read_bytes()

    roots={}
    for clip,n,w in CASES:
        case=f"{clip}_{n}";folder=root/case;folder.mkdir()
        roots[case]=folder
        for variant,up,lo in ANGLES:
            dst=folder/(variant+'.rzactor')
            set_pose(p,dst,clip,n,up,lo)
            assert dst.read_bytes()==wire(payload,clip,n,w,up,lo)
        set_pose(folder/'parent.rzactor',folder/'with-child.rzactor',clip,n,None,-7)
        assert (folder/'with-child.rzactor').read_bytes()==(folder/'both.rzactor').read_bytes()
        good(call(exe,ROUTE,ACTOR,p,*key(clip,n),'--joint-z',f'{LOWER}=-7',
                  '--joint-z',f'{UPPER}=5','--out',folder/'reverse.rzactor'))
        assert (folder/'reverse.rzactor').read_bytes()==(folder/'both.rzactor').read_bytes()
        good(call(exe,ROUTE,ACTOR,folder/'both.rzactor','--clear','--out',folder/'clear.rzactor'))
        set_pose(folder/'both.rzactor',folder/'zero.rzactor',clip,n,0,-0.)
        for t in (folder/'clear.rzactor',folder/'zero.rzactor'):
            assert t.read_bytes()==p.read_bytes()
        expected=baseline['cases'][case]
        independent=oracle['controls'][case]
        frozen=evidence/'frozen-exact'/case/'frozen.png'
        assert sha(frozen)==expected['files']['frozen.png']
        result['views'][case]={}
        for tag in ('neutral','clear','zero','parent','child','both'):
            dst=out/f'{case}-{tag}.png'
            got=good(call(exe,VIEW,ACTOR,folder/(tag+'.rzactor'),*key(clip,n),*DIMS,'--out',dst))
            assert got['clip']==clip and got['key']==n and got['time_seconds']==expected['view']['time']
            assert got['camera']==expected['view']['camera'] and got['light']==expected['view']['light']
            note={"png_sha256":sha(dst),"project_sha256":sha(folder/(tag+'.rzactor'))}
            if tag in ('neutral','clear','zero'):
                assert dst.read_bytes()==frozen.read_bytes()
                note["frozen_neutral_exact"]=True
            else:
                ref=evidence/'independent'/case/tag/'draw.png'
                assert sha(ref)==independent['variants'][tag]['sha256']['draw.png']
                a=rgba(dst)
                count=int(np.count_nonzero(np.any(a!=rgba(frozen),axis=2)))
                delta=np.abs(a.astype('i2')-rgba(ref).astype('i2'))
                pixels=int(np.count_nonzero(delta.any(axis=2)))
                assert count>20 and pixels<=3 and int(delta.max())<=2,(case,tag,count,pixels)
                note.update(rgb_changed=count,independent_bad_pixels=pixels,independent_8bit_delta=int(delta.max()))
            result['views'][case][tag]=note

    both=roots['Run_8']/'both.rzactor'
    reject('different-key-explicit-required','actor_pose_scope',ROUTE,ACTOR,both,*key('Walk',24),*pair(None,-7))
    reject('wrong-selected-preview','actor_pose_scope',VIEW,ACTOR,both,*key('Run',9),*DIMS)
    selected=root/'replaced.rzactor'
    changed=set_pose(both,selected,'Walk',24,None,-7,'--replace-selection')
    assert changed['previous_selection_replaced']=={'clip':'Run','key':8,'old_offsets_discarded':True}
    assert selected.read_bytes()==(roots['Walk_24']/'child.rzactor').read_bytes()
    placed=root/'placed.rzactor'
    good(call(exe,'place-external-actor',ACTOR,both,'--translate','0.375,0,-0.125','--out',placed))
    assert placed.read_bytes()==wire(payload,'Run',8,0x3e4ccccd,5.,-7.,(.375,0.,-.125))
    quoted=out/'placed.png'
    view=good(call(exe,VIEW,ACTOR,placed,*key('Run',8),*DIMS,'--out',quoted))
    assert view['camera']==baseline['cases']['Run_8']['view']['camera']
    assert view['light']==baseline['cases']['Run_8']['view']['light']
    assert sha(quoted)!=result['views']['Run_8']['both']['png_sha256']
    extract=out/'extracted.glb'
    good(call(exe,'extract-external-actor',ACTOR,placed,'--out',extract))
    assert extract.read_bytes()==payload
    extract.unlink()
    result['glb_exact_after_extraction']=True

    for clip in ('Walk','Run'):
        outclip=out/f'ordinary-{clip}.png'
        got=good(call(exe,'play-external-rig',ACTOR,both,'--clip',clip,'--fps','24',*DIMS,'--out',outclip))
        expected=original['ordinary_apng'][clip]
        assert sha(outclip)==expected['png_sha256']
        assert all(got[k]==expected[k] for k in ('frames','times_seconds','intervals','camera','light'))
        result['ordinary_apng'][clip]={'frames':got['frames'],'sha256':sha(outclip)}

    for clip,key0,n in [('Walk',0,47),('Run',0,32)]:
        for i in [key0,n]:
            name=out/f'{clip}-edge-{i}.png'
            v=good(call(exe,VIEW,ACTOR,p,*key(clip,i),*DIMS,'--out',name))
            assert v['key']==i and not v['pose_saved']
    for label,clip,index in [('walk-too-high','Walk',48),('run-too-high','Run',33),
                             ('key-inexact','Run','8.0'),('wrong-clip','run',8)]:
        reject(label,'actor_pose_scope',VIEW,ACTOR,p,*key(clip,index),*DIMS)
    reject('unknown-joint','actor_pose_scope',ROUTE,ACTOR,p,*key('Run',8),'--joint-z','upperarm01.L=5')
    reject('duplicate-joint','actor_pose_scope',ROUTE,ACTOR,p,*key('Run',8),
           '--joint-z',f'{UPPER}=5','--joint-z',f'{UPPER}=-5')
    for label,arg in [('bad-nan','NaN'),('bad-inf','inf'),('outside-angle','10.00001'),('tiny-zero','1e-100')]:
        reject(label,'actor_pose_angle',ROUTE,ACTOR,p,*key('Run',8),*pair(arg,None))
    reject('known-sentinel','output_conflict',ROUTE,ACTOR,p,*key('Run',8),*pair(5,-7),existing=True)
    s=out/'symlink.rzactor';s.symlink_to(p)
    reject('source-symlink','input_file_type',VIEW,ACTOR,s,*key('Run',8),*DIMS)

    original_v3=both.read_bytes()
    for label,change in sorted({
        "malformed-clip":(24,2),"malformed-key":(28,33),"mismatched-time":(32,0x3e4cccce),
        "malformed-inf":(36,0x7f800000),"malformed-negative-zero":(40,0x80000000),
        "malformed-degrees":(36,0x41400000),
    }.items()):
        z,value=change
        src=out/(label+'-input.rzactor');src.write_bytes(original_v3[:z]+struct.pack('<I',value)+original_v3[z+4:])
        reject(label,'invalid_actor_project',VIEW,ACTOR,src,*key('Run',8),*DIMS)
    for label,blob in [('short-tail',original_v3[:-1]),('extra-tail',original_v3+b'x'),
                       ('neutral-v3',original_v3[:36]+bytes(8)+original_v3[44:])]:
        p1=out/(label+'-input.rzactor');p1.write_bytes(blob)
        reject(label,'invalid_actor_project',VIEW,ACTOR,p1,*key('Run',8),*DIMS)
    for tag,header in [(b'RZACTR1\0',24),(b'RZACTR2\0',40)]:
        label=f"limit-{header}"
        p1=out/(label+'-input.rzactor');p1.write_bytes(tag+bytes(2*1024*1024+header+1-len(tag)))
        reject(label,'input_too_large',VIEW,ACTOR,p1,*key('Run',8),*DIMS)

    late=evidence/'late-combined/neutral.rzactor'
    assert sha(late)==json.loads((evidence/'late-combined/late-oracle.json').read_text())['neutral_rzactor_sha256']
    for tag,u,l in [('late-parent-valid',5,None),('late-child-valid',None,-7)]:
        set_pose(late,out/(tag+'.rzactor'),'Run',8,u,l)
    reject('late-combined-degenerate','invalid_mesh',ROUTE,ACTOR,late,*key('Run',8),*pair(5,-7))
    invalid=out/'late-forged-combined.rzactor'
    invalid.write_bytes(wire(late.read_bytes()[V1.size:],'Run',8,0x3e4ccccd,5.,-7.))
    reject('late-degenerate-reopen','invalid_mesh',VIEW,ACTOR,invalid,*key('Run',8),*DIMS)

    # Real R129-shaped source with a different supported rotation owner on
    # one track. Lower-only remains valid; unavailable upper is rejected.
    jlen=struct.unpack_from('<I',payload,12)[0]
    doc=json.loads(payload[20:20+jlen])
    run=next(c for c in doc['animations'] if c['name']=='Run')
    [ch]=[c for c in run['channels'] if c['target']=={'node':76,'path':'rotation'}]
    ch['target']['node']=77
    j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
    content=payload[20+jlen:]
    delta=out/'wrong-track.glb'
    delta.write_bytes(struct.pack('<4sIII4s',b'glTF',2,20+len(j)+len(content),len(j),b'JSON')+j+content)
    track=out/'wrong-track-input.rzactor'
    good(call(exe,'place-external-actor','--asset',delta,'--translate','0,0,0','--out',track))
    set_pose(track,out/'same-source-lower-valid.rzactor','Run',8,None,-7)
    reject('source-track-absent','actor_pose_scope',ROUTE,ACTOR,track,*key('Run',8),*pair(5,None))
    if travel:
        z=out/'travel.rzactor'
        good(call(exe,'place-external-actor','--asset',travel,'--translate','0,0,0','--out',z))
        reject('travel-rig-outside-profile','actor_pose_scope',ROUTE,ACTOR,z,*key('Run',8),*pair(5,-7))
    assert sha(bo)==BO_GLB
    report=out/'green-cli.json';report.write_text(json.dumps(result,indent=2)+'\n')
    print(sha(report),report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('engine',type=Path);p.add_argument('bo',type=Path)
    p.add_argument('evidence',type=Path);p.add_argument('new_output_dir',type=Path)
    p.add_argument('--travel',type=Path)
    a=p.parse_args()
    verify(a.engine.resolve(strict=True),a.bo.resolve(strict=True),a.evidence.resolve(strict=True),
           a.new_output_dir.resolve(),a.travel.resolve(strict=True) if a.travel else None)
