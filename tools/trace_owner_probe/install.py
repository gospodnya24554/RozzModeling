"""Install the observer in a private, disposable source copy; no shipped code changes."""
from pathlib import Path
import shutil,sys
src=Path(sys.argv[1])/'src'
if not src.is_dir():raise SystemExit('working copy missing')
target=src/'phase_probe.rs'
if target.exists():raise SystemExit('observer already installed')
shutil.copyfile(Path(__file__).with_name('phase.rs'),target)
def edit(file,old,new):
 p=src/file;s=p.read_text();assert s.count(old)==1,(file,old);p.write_text(s.replace(old,new))
edit('main.rs','mod character;','mod phase_probe;\nmod character;')
anchor='pub fn new(world: &Generated) -> Result<Self, TraceError> {'
edit('trace.rs',anchor,anchor+'\n        crate::phase_probe::build(world);')
anchor='let (view, count, parallel) = self.frame_setup(camera, o, workers)?;'
edit('trace.rs',anchor,'crate::phase_probe::frame(&self.normals);\n        '+anchor)
anchor='write_png_guarded(path, width, height, pixels, false, || Ok(()))'
edit('output.rs',anchor,'crate::phase_probe::encode();\n    '+anchor)
for f in ('trace_exr.rs','trace_hdr.rs'):
 anchor='let count = u64::from(width) * u64::from(height);'
 edit(f,anchor,'crate::phase_probe::encode();\n    '+anchor)
