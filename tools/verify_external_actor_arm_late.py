#!/usr/bin/env python3
"""Independent closed-profile late collapse only under the R130 combined pose."""
import argparse
import copy
import json
from pathlib import Path
import struct

import numpy as np

from verify_external_actor_arm_red import ELF, BO_GLB, call, good, sha
from verify_external_actor_arm_oracle import palette, LOWER
from verify_external_rig_direct import Oracle, topology


def build(bo,dest):
    source=Oracle(bo)
    doc=copy.deepcopy(source.d)
    blob=bytearray(source.bin)
    combined=palette(source,"Run",8,5.,-7.)
    fix=source.slots[source.root]
    arm=source.slots[LOWER]
    inv=np.linalg.inv(combined[fix])

    def span(index,kind,n):
        a=doc['accessors'][index]
        view=doc['bufferViews'][a['bufferView']]
        off=view.get('byteOffset',0)+a.get('byteOffset',0)
        return np.frombuffer(blob,dtype=kind,count=n*a['count'],offset=off).reshape(-1,n)

    head=doc['nodes'][source.root_order[0]]
    attrs=doc['meshes'][head['mesh']]['primitives'][0]['attributes']
    tag,p,_,_,_,indices,_=source.parts[0]
    a,b,c=map(int,indices[93])
    rng=np.random.default_rng(1308)
    for _ in range(10_000):
        pos0=(p[a]+rng.uniform(-0.02,0.02,3)).astype('<f4')
        projected=(combined[arm,:3,:3]@pos0+combined[arm,:3,3]).astype('<f4')
        pos1=(inv[:3,:3]@projected+inv[:3,3]).astype('<f4')
        other=(combined[fix,:3,:3]@pos1+combined[fix,:3,3]).astype('<f4')
        if np.array_equal(projected.view('<u4'),other.view('<u4')):
            break
    else:
        raise AssertionError('no independent collapsed geometry found')
    assert not np.array_equal(pos0,pos1)
    v=span(attrs['POSITION'],'<f4',3)
    v[[a,b]]=[pos0,pos1]
    j=span(attrs['JOINTS_0'],'<u2',4)
    j[[a,b]]=[[arm,0,0,0],[fix,0,0,0]]
    w=span(attrs['WEIGHTS_0'],'<f4',4)
    w[[a,b]]=[[1,0,0,0],[1,0,0,0]]
    for field,array in [('POSITION',v),('JOINTS_0',j),('WEIGHTS_0',w)]:
        acc=doc['accessors'][attrs[field]]
        if 'min' in acc: acc['min']=array.min(0).tolist()
        if 'max' in acc: acc['max']=array.max(0).tolist()
    j=json.dumps(doc,separators=(',',':')).encode()
    j+=b' '*(-len(j)%4)
    dest.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(blob),len(j),b'JSON')+
                     j+struct.pack('<I4s',len(blob),b'BIN\0')+blob)

    observed=Oracle(dest)
    tests={'Run0':palette(observed,'Run',0,0.,0.),
           'Walk0':palette(observed,'Walk',0,0.,0.),
           'Run8-neutral':palette(observed,'Run',8,0.,0.),
           'Run8-upper-alone':palette(observed,'Run',8,5.,0.),
           'Run8-lower-alone':palette(observed,'Run',8,0.,-7.),
           'Run8-combined':palette(observed,'Run',8,5.,-7.)}
    result={}
    for case,skin in tests.items():
        failures={}
        for mesh,verts,_,faces,_ in observed.pose(skin):
            bad,_,_,_=topology(verts,faces)
            if bad.size: failures[mesh]=bad.tolist()
        result[case]=failures
    assert all(not bad for case,bad in result.items() if case!="Run8-combined")
    assert 93 in result['Run8-combined'][tag]
    return {"glb_sha256":sha(dest),"mesh":tag,"triangle":93,"vertices":[a,b,c],
            "coincident_f32_positions":projected.tolist(),"source_pose_degeneracies":result}


def laboratory(issued,bo,root):
    assert sha(issued)==ELF and sha(bo)==BO_GLB
    root.mkdir()
    glb=root/'late-collapse.glb'
    record=build(bo,glb)
    p=root/'neutral.rzactor'
    good(call(issued,'place-external-actor','--asset',glb,'--translate','0,0,0','--out',p))
    for clip in ('Walk','Run'):
        out=root/(clip+'.png')
        got=good(call(issued,'play-external-rig','--actor-project',p,'--clip',clip,'--fps','24',
                      '--width','128','--height','112','--out',out))
        record[f'ordinary_{clip}']={"frames":got['frames'],"sha256":sha(out)}
    record["neutral_rzactor_sha256"]=sha(p)
    out=root/'late-oracle.json'
    out.write_text(json.dumps(record,indent=2)+'\n')
    print(sha(out),out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('issued',type=Path)
    parser.add_argument('bo',type=Path)
    parser.add_argument('new_output',type=Path)
    a=parser.parse_args()
    laboratory(a.issued.resolve(strict=True),a.bo.resolve(strict=True),a.new_output.resolve())
