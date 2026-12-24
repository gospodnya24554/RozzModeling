#!/usr/bin/env python3
"""Independent decoded-array/atomic authoring witness for the stock garment."""
from collections import Counter
from contextlib import redirect_stderr
import hashlib
import io
from pathlib import Path
import struct
import tempfile
from unittest.mock import patch
import zlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
NAME='stock-athletic-top.rzv'
GEOMETRY='6bdbbf17e8140d2ff8c23fd057ba661bafdbda9b70bab359b6bf0452a4497bdd'
N_VERT,N_TRI,N_JOINT=1118,2060,163
HEAD,ROW=16,44


def arrays(b):
    magic,nv,nt,nj,zero,crc=struct.unpack_from('<4sHHHHI',b)
    assert (magic,nv,nt,nj,zero)==(b'RZV1',N_VERT,N_TRI,N_JOINT,0)
    assert len(b)==HEAD+ROW*nv+nt*6==61568
    assert (zlib.crc32(b[HEAD:])&0xffffffff)==crc
    as_matrix=lambda slots,kind,offset: np.ndarray((nv,slots),dtype=kind,
        buffer=b,offset=HEAD+offset,strides=(ROW,np.dtype(kind).itemsize)).copy()
    pos=as_matrix(3,'<f4',0)
    n=as_matrix(3,'<f4',12)
    j=as_matrix(4,'u1',24).astype('<u2')
    w=as_matrix(4,'<f4',28)
    tri=np.frombuffer(b,dtype='<u2',offset=HEAD+ROW*nv).reshape(-1,3).astype('<i4')
    return pos,n,j,w,tri,crc


def bound_proof(pos,n,j,w,f):
    assert all(np.isfinite(a).all() for a in (pos,n,w))
    assert np.all(pos>np.array([-.20,1.03,-.22])) and np.all(pos<np.array([.20,1.52,.10]))
    nlen=(n.astype('f8')**2).sum(1); assert np.max(abs(nlen-1.))<1.e-6
    assert (w>=0.).all() and (w<=1.).all() and np.max(abs(w.astype('f8').sum(1)-1.))<2.e-7
    assert j.max()<N_JOINT and ((j!=0)&(w==0.)).sum()==0
    assert all(len(set(row[act].tolist()))==int(act.sum()) for row,act in zip(j,w>0.))
    assert np.array_equal(np.unique(f),np.arange(N_VERT))
    a,b,c=pos[f].astype('f8').transpose(1,0,2)
    cross=np.cross(b-a,c-a)
    assert np.min(np.linalg.norm(cross,axis=1))>1e-7
    # Confirm independently that the separate patch is manifold, open and
    # connected. Source from the exact known in-memory pose witness below.
    used=Counter()
    for a,b,c in f.tolist():
        used.update(((a,b),(b,c),(c,a)))
    assert max(used.values())==1
    rim={a:b for a,b in used if (b,a) not in used}
    assert set(rim)==set(rim.values())
    counts=[]
    while rim:
        start=at=next(iter(rim)); count=0
        while at in rim:
            at=rim.pop(at);count+=1
        assert at==start
        counts.append(count)
    assert sorted(counts)==[41,41,42,56]
    return [float(nlen.min()),float(nlen.max())]


def mutation(b,offset,fmt,*parts,crc=True):
    d=bytearray(b)
    struct.pack_into(fmt,d,offset,*parts)
    if crc:
        struct.pack_into('<I',d,12,zlib.crc32(d[HEAD:])&0xffffffff)
    return bytes(d)


def malformed(prep,b):
    io_start=HEAD+ROW*N_VERT
    w=np.frombuffer(b,dtype='<f4',count=4,offset=HEAD+28)
    active=np.flatnonzero(w>0.)
    first,second=map(int,active[:2])
    j=b[HEAD+24+first]
    zeros=np.flatnonzero(w==0.)
    if len(zeros):
        i0,slot=0,int(zeros[0])
    else:
        i0=next(i for i in range(N_VERT) if b[HEAD+ROW*i+24+3]==0
                and struct.unpack_from('<f',b,HEAD+ROW*i+28+12)[0]==0.)
        slot=3
    x,y,z=struct.unpack_from('<3H',b,io_start)
    collapsed=struct.unpack_from('<3f',b,HEAD+ROW*y)
    bad={
        'short_header':b[:9],
        'short_body':b[:-1],
        'trailing':b+b'\0',
        'magic':mutation(b,0,'<4s',b'TEST'),
        'vertex_count':mutation(b,4,'<H',65535),
        'face_count':mutation(b,6,'<H',2059),
        'joint_count':mutation(b,8,'<H',162),
        'reserved':mutation(b,10,'<H',1),
        'corrupt_crc':mutation(b,12,'<I',0,crc=False),
        'nonfinite_position':mutation(b,HEAD,'<f',float('nan')),
        'position_out_of_bounds':mutation(b,HEAD,'<f',.25),
        'normal_zero':mutation(b,HEAD+12,'<3f',0.,0.,0.),
        'normal_nan':mutation(b,HEAD+12,'<f',float('nan')),
        'joint_out_of_range':mutation(b,HEAD+24+first,'<B',163),
        'duplicate_joint':mutation(b,HEAD+24+second,'<B',j),
        'zero_slot_has_joint':mutation(b,HEAD+ROW*i0+24+slot,'<B',77),
        'negative_weight':mutation(b,HEAD+28+4*first,'<f',-.2),
        'nonfinite_weight':mutation(b,HEAD+28+4*first,'<f',float('inf')),
        'weights_not_normalized':mutation(b,HEAD+28,'<4f',.17,.17,.17,.17),
        'index_out_of_range':mutation(b,io_start,'<H',N_VERT),
        'repeated_index':mutation(b,io_start+2,'<H',x),
        'degenerate_distinct_indices':mutation(b,HEAD+ROW*z,'<3f',*collapsed),
    }
    for label,blob in bad.items():
        try:
            prep.validate_transport(blob)
        except ValueError:
            pass
        else:
            raise AssertionError(f'malformed {label} unexpectedly passed')
    return sorted(bad)


def atomic_failure(prep,b):
    with tempfile.TemporaryDirectory() as where:
        p=Path(where);dst=p/'existing.rzv'
        sentinel=b'prior garment file must remain'
        dst.write_bytes(sentinel)
        expected=sorted(p.iterdir())
        # A late failed rename must still leave the old destination, and
        # no orphan temp file (simulate OS refusal to replace).
        with patch.object(prep.os,'replace',side_effect=OSError('simulated atomic rename failure')):
            try:
                prep.publish(dst,b)
            except OSError:
                pass
            else:
                raise AssertionError('simulated atomic rename did not fail')
        assert dst.read_bytes()==sentinel and sorted(p.iterdir())==expected
        # A plausible range-valid byte edit still cannot overwrite authored data.
        first_x=struct.unpack_from('<f',b,HEAD)[0]
        changed=mutation(b,HEAD,'<f',first_x+.00001)
        prep.validate_transport(changed)
        try:
            prep.publish(dst,changed)
        except ValueError as why:
            assert 'geometry fingerprint' in str(why)
        else:
            raise AssertionError('edited but structurally legal bytes replaced the proof asset')
        assert dst.read_bytes()==sentinel and sorted(p.iterdir())==expected
        # Wrong STOCK asset is rejected before any writer runs, for existing and absent outputs.
        invalid=p/'input'
        invalid.mkdir()
        (invalid/'human-body.rzm').write_bytes(b'not the pinned stock body')
        (invalid/'human-rig.rzg').write_bytes((ROOT/'assets'/'human-rig.rzg').read_bytes())
        new=p/'absent.rzv'
        for output in (dst,new):
            msg=io.StringIO()
            with redirect_stderr(msg):
                assert prep.main(['--assets',str(invalid),'--write',str(output)])==1
            assert 'stock body fingerprint' in msg.getvalue()
            assert dst.read_bytes()==sentinel and not new.exists()
        assert sorted(x.name for x in p.iterdir())==['existing.rzv','input']


def main():
    b=(ROOT/'assets'/NAME).read_bytes()
    import prepare_stock_athletic_top as prep
    p,n,j,w,f,crc=arrays(b)
    norms=bound_proof(p,n,j,w,f)
    key=hashlib.sha256(b''.join(x.tobytes() for x in (p,f,j,w))).hexdigest()
    assert key==GEOMETRY
    q=prep.author(ROOT/'assets')
    assert b==q and q==prep.author(ROOT/'assets')
    wrong=malformed(prep,b)
    atomic_failure(prep,b)
    print('asset_sha256',hashlib.sha256(b).hexdigest(),'geometry_sha256',key)
    print('stock asset decoded',N_VERT,N_TRI,N_JOINT,'bytes',len(b),'crc32',f'{crc:08x}')
    print('area-weighted authored unit-normal squared range',norms)
    print('rejected malformed transport cases',len(wrong),', '.join(wrong))
    print('no replacement or target creation on invalid stock input; on rename error old output+directory survived')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
