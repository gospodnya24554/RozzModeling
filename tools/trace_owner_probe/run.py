#!/usr/bin/env python3
"""Replay ordinary CLI lifetimes on two *existing, clean* source directories. Linux only."""
import argparse, os, shutil, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('baseline',type=Path)
p.add_argument('candidate',type=Path)
p.add_argument('proof_dir',type=Path,help='new directory for compact receipts and final rendered files')
p.add_argument('--offline',action='store_true',help='use Cargo cache without network')
p.add_argument('--release-pair',nargs=2,type=Path,metavar=('BASE_EXEC','NEW_EXEC'),help='also replay these uninstrumented Linux release binaries')
a=p.parse_args()
here=Path(__file__).resolve().parent
cwd=Path.cwd()
if not hasattr(os,'sched_setaffinity'):p.error('Linux CPU affinity required')
source=[a.baseline.resolve(),a.candidate.resolve()]
for d in source:
 if not (d/'Cargo.lock').is_file():p.error(f'no Cargo.lock: {d}')
lab=a.proof_dir.resolve()
if any(lab==d or d in lab.parents for d in source):p.error('proof_dir must be outside source trees')
lab.mkdir(parents=True,exist_ok=False)
def call(*cmd,cwd=cwd,env=None):
 subprocess.run(list(map(str,cmd)),cwd=cwd,env=env,check=True)
call(sys.executable,'-B',here/'fixtures.py',source[1],lab/'fixtures')
with TemporaryDirectory(prefix='rozz-ordinary-trace-') as tmp:
 tmp=Path(tmp); env=os.environ.copy();env['CARGO_TARGET_DIR']=str(tmp/'target')
 for tag,d in zip(['old','new'],source):
  dest=tmp/tag
  # The binary only needs tracked source/test/fixture/assets. Do not copy caches,
  # outputs, external links or .git from a caller's tree.
  dest.mkdir()
  for name in ['Cargo.toml','Cargo.lock']:shutil.copyfile(d/name,dest/name)
  for name in ['src','assets','tests','examples','schemas','sdk']:
   shutil.copytree(d/name,dest/name)
  call(sys.executable,'-B',here/'install.py',dest)
  base=['cargo','build','--locked','--no-default-features','-j','2']
  if a.offline:base.append('--offline')
  call(*base,cwd=dest,env=env)
  shutil.copyfile(tmp/'target/debug/rozzmodeling',tmp/(tag+'-cli'))
  (tmp/(tag+'-cli')).chmod(0o700)
 call(sys.executable,'-B',here/'replay.py',tmp/'old-cli',tmp/'new-cli',source[1],lab,'probe')
if a.release_pair:
 call(sys.executable,'-B',here/'replay.py',*[x.resolve() for x in a.release_pair],source[1],lab,'release')
