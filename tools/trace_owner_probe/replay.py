"""Run real ordinary CLI parity on the same path; compare deterministic semantics, not timings/RSS."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
old,new,src,lab,mode=map(str,sys.argv[1:])
old,new,src,lab=(Path(x).resolve() for x in (old,new,src,lab))
fix=lab/'fixtures'
work=lab/'out'
work.mkdir(exist_ok=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def fixed(d):
 return {k:v for k,v in d.items() if k not in ('out','bvh_build_ms','rss_bytes','generation_ms','encode_ms','render_ms')}
def run(exe,args):
 cp=min(os.sched_getaffinity(0))
 return subprocess.run([exe,*map(str,args)], preexec_fn=lambda:os.sched_setaffinity(0,{cp}), capture_output=True,timeout=240)
cases=[
 ('terrain60','png',97,61,1,['--scene',fix/'terrain60.json','--denoise']),
 ('bindery24','exr',113,73,2,['--scene',fix/'bindery24.json','--denoise']),
 ('studio-hdr','hdr',83,49,2,['--preset','studio']),
 ('painted','png',73,41,4,['--scene',src/'tests/fixtures/progressive-opaque-studio.scene.json']),
 ('mapped-dual','exr',49,37,12,['--scene',fix/'mapped-denoise.json','--denoise']),
 ('masked','exr',69,43,3,['--scene',fix/'masked.json']),
 ('water','hdr',63,39,2,['--preset','island','--water-optics','ocean']),
 ('foam','png',63,39,3,['--preset','island','--water-optics','ocean','--shore-foam','island']),
 ('walk','exr',79,51,2,['--preset','human','--clip','walk','--time','0.27']),
]
def verify():
 success={}
 for tag,fmt,w,h,spp,args in cases:
  path=work/(tag+'.'+fmt)
  file_and_report=None
  indexed={}
  for k,exe in [('before',old),('after',new)]:
   path.write_bytes(b'old destination')
   a=['trace',*args,'--width',w,'--height',h,'--samples',spp,'--seed',17,*(['--'+fmt] if fmt!='png' else []),'--out',path]
   p=run(exe,a)
   assert p.returncode==0,(tag,k,p.stderr.decode())
   r=json.loads(p.stdout);assert r['ok'] and r['format']==fmt
   body=path.read_bytes();assert r['output_bytes']==len(body) and body!=b'old destination'
   exact=body,fixed(r)
   if file_and_report is not None:assert file_and_report==exact,(tag,file_and_report[1],exact[1])
   file_and_report=exact
   if mode=='probe':
    lines=[x.split() for x in p.stderr.decode().splitlines() if x.startswith('PHASE ')]
    assert [l[1] for l in lines]==['build','frame','encode'],(tag,lines)
    _,fr,en=lines
    assert fr[-2:]==(['true','true'] if k=='before' else ['false','true']),(tag,k,fr)
    assert en[-2:]==(['true','true'] if k=='before' else ['false','false']),(tag,k,en)
    indexed[k]=dict(zip(['build_entry','frame_entry','encoder_entry'],[int(l[2]) for l in lines]))
    indexed[k].update(build_phase_peak=int(fr[3]),frame_phase_peak=int(en[3]))
  if mode=='probe':
   assert indexed['after']['frame_phase_peak']<=indexed['before']['frame_phase_peak'], ('frame peak increased',tag,indexed)
   assert indexed['after']['build_phase_peak']<=indexed['before']['build_phase_peak'], ('build peak increased',tag,indexed)
  success[tag]=dict(format=fmt,width=w,height=h,samples=spp,sha256=digest(body),geometry=r['geometry'],tracer_bytes=r['tracer_bytes'],phases=indexed)
  print(tag,success[tag],flush=True)
 failures={}
 guards=[
 ('mask-dof',['--scene',fix/'masked.json','--lens-radius','0.1']),
 ('mask-samples',['--scene',fix/'masked.json','--samples','65']),
 ('mask-procedural',['--scene',fix/'masked_mixed.json']),
 ('no-certified-neighbors',['--scene',src/'tests/fixtures/progressive-opaque-studio.scene.json','--denoise']),
 ('mapped-denoise',['--scene',src/'tests/fixtures/progressive-opaque-studio.scene.json','--denoise','--lens-radius','0.1']),
 ('water-camera',['--scene',fix/'underwater.json','--water-optics','sheet']),
 ('wrong-format',['--preset','studio','--exr']),
 ]
 for tag,args in guards:
  out=work/'sentinel.png'
  val=None
  for k,exe in [('before',old),('after',new)]:
   out.write_bytes(b'previous image')
   p=run(exe,['trace','--width',21,'--height',17,*args,'--out',out])
   assert p.returncode and not p.stdout and out.read_bytes()==b'previous image',(tag,p.stderr,p.stdout)
   err=json.loads(p.stderr.decode().splitlines()[-1])
   assert not err['ok'] and err['error']['code'] and err['error']['path']
   if val is not None:assert val==err,(tag,val,err)
   val=err
  failures[tag]=err['error']
 result=dict(configuration=mode,cpu_affinity=sorted(os.sched_getaffinity(0))[:1],before_binary_sha256=digest(old.read_bytes()),after_binary_sha256=digest(new.read_bytes()),passes=success,refusals=failures)
 (lab/(mode+'-results.json')).write_text(json.dumps(result,indent=2)+'\n')
 print('positive pairs:',len(success),'negative pairs:',len(failures),flush=True)
if __name__=='__main__':verify()
