"""Real shared-Tracer regressions beyond the pressure files: progressive + transport profiles."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

old,new,src,lab=map(lambda s:Path(s).resolve(),sys.argv[1:])
lab.mkdir(parents=True,exist_ok=False)
cpu=min(os.sched_getaffinity(0))
env={"LANG":"C","LC_ALL":"C","TZ":"UTC","MALLOC_ARENA_MAX":"1"}
blank=src/'examples/studio.scene.json'
painted=src/'tests/fixtures/progressive-opaque-studio.scene.json'
atlas=lab/'progressive'
atlas.mkdir()
sentinel=b'preserve issued image on refused render'
stages=(4,8,16,32)
size=['--width','137','--height','83','--seed','641']
def run(exe,args):
    return subprocess.run([exe,*map(str,args)],env=env,capture_output=True,timeout=240,
                          preexec_fn=lambda:os.sched_setaffinity(0,{cpu}))
def ok(exe,args):
    p=run(exe,args)
    assert p.returncode==0,(args,p.stderr.decode())
    r=json.loads(p.stdout)
    assert r['ok']
    return r
def sha(data):
    return hashlib.sha256(data).hexdigest()
dest=atlas/'last.png'
pre=atlas/'previews'
progress={}
for name,source,flags in [('untextured',blank,[]),('painted',painted,['--opaque-base-color'])]:
    records=[]
    for exe in (old,new):
        dest.write_bytes(sentinel)
        assert not pre.exists()
        r=ok(exe,['trace-progressive','--scene',source,*size,*flags,'--preview-dir',pre,'--out',dest])
        prefix=[pre/f'{s:04}.png' for s in stages[:-1]]
        whole=prefix+[dest]
        assert sorted(pre.iterdir())==prefix
        d={}
        for spp,file in zip(stages,whole):
            already=file.read_bytes()
            reference=atlas/'ordinary.png'
            report=ok(old,['trace','--scene',source,*size,'--samples',spp,'--out',reference])
            assert report['traced_samples']==137*83*spp
            if flags: assert report['tracer_bytes']==r['tracer_bytes']
            assert already==reference.read_bytes()
            d[str(spp)]=sha(already)
        assert r['stages']==[dict(samples=s,traced_samples=137*83*s) for s in stages]
        fields={k:v for k,v in r.items() if not k.endswith('_ms') and k!='rss_bytes'}
        records.append(dict(hashes=d,report=fields))
        for file in prefix:file.unlink()
        pre.rmdir()
    assert records[0]==records[1],(name,records)
    progress[name]=records[0]
failed={}
for name,source,flags,reuse_preview in [('missing-opt-in',painted,[],False),('existing-preview',blank,[],True)]:
    outputs=[]
    for exe in (old,new):
        dest.write_bytes(sentinel)
        if reuse_preview:
            pre.mkdir(exist_ok=True)
            (pre/'keep').write_bytes(sentinel)
        p=run(exe,['trace-progressive','--scene',source,*size,*flags,'--preview-dir',pre,'--out',dest])
        assert p.returncode and not p.stdout and dest.read_bytes()==sentinel
        if reuse_preview:
            assert sorted(pre.iterdir())==[pre/'keep'] and (pre/'keep').read_bytes()==sentinel
        else:
            assert not pre.exists()
        outputs.append(json.loads(p.stderr.decode().splitlines()[-1]))
    assert outputs[0]==outputs[1] and not outputs[0]['ok']
    failed[name]=outputs[0]['error']
# Exercise the non-default ordinary sampling dispatch profiles, in addition to
# the issued water/foam, binary MASK, mapped denoise and animated Walk replay.
transport={}
for name,flags in [('thin-lens',['--lens-radius','0.037','--focus-distance','4']), 
                   ('adaptive',['--samples','32','--adaptive-error','0.23'])]:
    receipts=[]
    for exe in (old,new):
        dest=lab/(name+'.hdr')
        r=ok(exe,['trace','--preset','studio','--width','47','--height','31','--seed','19',
              '--hdr','--out',dest,*flags])
        receipts.append(dict(sha256=sha(dest.read_bytes()),work=r['traced_samples'],tracer_bytes=r['tracer_bytes']))
    assert receipts[0]==receipts[1],(name,receipts)
    transport[name]=receipts[0]
assert not list(lab.rglob('.rozz-*.tmp'))
summary=dict(cpu=cpu,progressive=progress,typed_progressive_refusals=failed,alternate_ordinary_transport=transport)
print(json.dumps(summary,indent=2))
