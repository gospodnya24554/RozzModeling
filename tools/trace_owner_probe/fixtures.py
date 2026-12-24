"""Fresh pressure fixtures, generated from committed examples, not the lost old lab."""
import copy,json,sys
from pathlib import Path
src,out=map(Path,sys.argv[1:]); out.mkdir(parents=True,exist_ok=True)
def load(n):return json.loads((src/'examples'/f'{n}.scene.json').read_text())
def save(n,d): (out/f'{n}.json').write_text(json.dumps(d,separators=(',',':'))+'\n')
terrain=load('terrain')
terrain['objects'][0]['geometry'].update(chunks=[10,6], min_chunk=[-5,-3],resolution=64,lod_pixels=0)
save('terrain60',terrain)
room=load('daylight-bindery')
for i in range(24):
 room['objects'].append({'id':f'pressure_sphere_{i:02}','position':[0.4+0.12*(i%6),1.01,-3.23+0.12*(i//6)],'geometry':{'kind':'sphere','radius':0.045,'segments':128},'material':{'base_color':[0.74,0.44,0.24],'roughness':0.48,'metallic':0.12}})
save('bindery24',room)
painted=json.loads((src/'tests/fixtures/progressive-opaque-studio.scene.json').read_text())
masked=copy.deepcopy(painted)
for obj in masked['objects']:
 if 'base_color_texture' in obj:obj['base_color_texture']['alpha_cutoff']=0.5
save('masked_mixed',masked)
masked['objects']=[o for o in masked['objects'] if 'base_color_texture' in o]
save('masked',masked)
# Unchanged inputs exercise a late water-camera refusal and output guards.
water={"version":1,"camera":{"eye":[-2,-1.3,0],"target":[0,0,0],"fov_y_deg":9},"light":{"direction":[1,1,0],"color":[1,1,1],"intensity":0},"objects":[{"id":"sheet","position":[0,0,0],"geometry":{"kind":"water","size":7,"resolution":8,"amplitude":0},"material":{"base_color":[0.03,0.06,0.075],"roughness":0.82,"metallic":0}}]}
save('underwater',water)

from importlib.util import spec_from_file_location, module_from_spec
spec=spec_from_file_location('denoise_fixture',src/'tools/verify_trace_mapped_denoise.py'); mod=module_from_spec(spec);spec.loader.exec_module(mod)
save('mapped-denoise',mod.atlas()[0])
