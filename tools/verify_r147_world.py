#!/usr/bin/env python3
"""Exercise R147 authoring from the public CLI; optional --baseline checks real R146 refusals."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from verify_planar_uv0 import decode_glb, scene as mesh_scene

HUMAN = '''human "Portrait" { height:1.76 build:.12 shoulder_width:.16 age:38
  face { skull_width:.4 nose_length:.3 asymmetry:-.4 eye_size:.7 smile:.6 brow_raise:.4 }
  skin { color:[.41,.23,.15] roughness:.74 }
  hair { volume:.8 }
}'''
CREATURE = '''creature "Rainling" { family:dune_runner seed:7 length:1.6 build:0
  legs {count:5 span:1} eyes {count:3} tail {ratio:1}
  wings {enabled:true} horns {enabled:true}
}'''
ISLAND = '''island "Basin" { seed:921 size:12 height:2.5 palms:0
 terrain {resolution:40 hydraulic_erosion {iterations:12 rainfall:.65} biome {climate:alpine moisture:.72}}
}'''
OPTIONS = 'hydraulic_erosion {iterations:12 rainfall:.65}'
ISLAND_REF = ISLAND.replace(OPTIONS, '')
ISLAND_LEGACY = ISLAND_REF.replace('biome {climate:alpine moisture:.72}', '')


def cmd(exe, folder, *args, good=True):
    done = subprocess.run([str(exe), *map(str,args)], cwd=folder, stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=120)
    assert (done.returncode == 0) == good, (args, done.stdout, done.stderr)
    reply = json.loads(done.stdout if good else done.stderr)
    assert reply['ok'] == good, (args, reply)
    return reply


def script(exe, folder, name, text, good=True):
    src = folder / (name+'.rozz')
    src.write_text(text, encoding='utf-8')
    dest = folder / (name+'.json')
    result = cmd(exe, folder,'apply','--preset','empty','--script',src,'--out',dest,good=good)
    assert dest.exists() == good
    return dest if good else result['error']['code']


def cube(folder):
    # A nonplanar 4-vertex closed tetrahedron; both triangles and materials are ordered witnesses.
    points = [[0.,0.,0.],[1.5,0.,0.],[0.2,0.,1.4],[0.35,1.8,0.22]]
    data = mesh_scene(points, [0,1,2,0,3,1,1,3,2,2,3,0])
    source=folder/'mesh.json'
    source.write_text(json.dumps(data)); return source


def atlas(exe, folder, base=False):
    source=cube(folder)
    out=folder/'atlas.json'
    prior=source.read_bytes()
    args=['auto-uv0','--scene',source,'--object','карта','--out',out]
    response=cmd(exe,folder,*args,good=not base)
    if base:
        assert not out.exists()
        return response['error']['code']
    src=json.loads(prior)
    dst=json.loads(out.read_bytes())
    original=src['objects'][0]['geometry']
    current=dst['objects'][0]['geometry']
    assert dst['objects'][0]['material'] == src['objects'][0]['material']
    assert dst['objects'][1] == src['objects'][1]
    from verify_planar_uv0 import positive_orientation
    uv=current['uv']
    positive_orientation(dict(uv=uv,indices=current['indices']))
    assert len(current['indices'])==len(original['indices'])
    for j,k in zip(current['indices'],original['indices']):
        assert current['positions'][j]==original['positions'][k]
    corners = [uv[j] for j in current['indices']]
    for i in range(4):
        for u,v in corners[i*3:i*3+3]:
            assert i%2/2<u<(i%2+1)/2 and i//2/2<v<(i//2+1)/2
    meshes=[]
    for name,file in [('original',source),('atlas',out)]:
        asset=folder/(name+'.glb')
        cmd(exe,folder,'export','--scene',file,'--out',asset)
        _,parts=decode_glb(asset); p=parts[0]
        meshes.append([(p['positions'][k],p['normals'][k]) for k in p['indices']])
    assert meshes[0]==meshes[1], 'per-corner geometry or shading changed'
    # Consumption witness: painted, nonplanar native mesh now reaches CPU shading.
    from verify_planar_uv0 import png_bytes
    texture=folder/'texture.png'; texture.write_bytes(png_bytes())
    painted=folder/'mapped.json'
    cmd(exe,folder,'texture-base-color','--scene',out,'--object','карта','--png',texture,'--out',painted)
    texture.unlink()  # self-contained native copy; no later source texture read
    renders=[]
    for name,file in [('unpainted',out),('painted',painted)]:
        frame=folder/(name+'.png')
        cmd(exe,folder,'render','--backend','cpu','--scene',file,'--width','160','--height','120','--out',frame)
        renders.append(frame.read_bytes())
    assert renders[0]!=renders[1], 'UV0 does not affect a real textured CPU frame'
    assert source.read_bytes()==prior
    assert cmd(exe,folder,*args,good=False)['error']['code']=='output_conflict'
    args[2]=out; args[-1]=folder/'second.json'
    assert cmd(exe,folder,*args,good=False)['error']['code']=='auto_uv_exists'
    return len(corners)


def scene_mesh(exe, folder, scene_file):
    asset=scene_file.with_suffix('.glb')
    cmd(exe, folder, 'export', '--scene', scene_file,'--out',asset)
    _,parts=decode_glb(asset)
    return parts,hashlib.sha256(asset.read_bytes()).hexdigest()


def terrain(exe,folder):
    def get(label,txt):
        src=script(exe,folder,label,txt)
        parts,digest=scene_mesh(exe,folder,src)
        heights={}
        for p in parts:
            for x,y,z in p['positions']:
                old=heights.setdefault((x,z),y)
                assert y==old, 'crack across a material seam'
        assert len(heights)==41*41 and sum(len(q['indices']) for q in parts)==6*40*40
        return heights,[len(q['indices']) for q in parts],digest
    new,counts,h=get('island',ISLAND)
    orig,_,_=get('no-hydraulic',ISLAND_REF)
    legacy,_,_=get('legacy',ISLAND_LEGACY)
    arid,arid_counts,arid_h=get('arid',ISLAND.replace('alpine','arid'))
    assert orig==legacy and arid==new
    assert arid_counts!=counts and h!=arid_h, 'climate must change actual geometry material partitions'
    assert new.keys()==orig.keys()
    diffs=[v-orig[k] for k,v in new.items()]
    assert min(diffs)<-.0001 and max(diffs)>.0001 and abs(sum(diffs))<.0002
    for (x,z),v in orig.items():
        if v<=0 or abs(x)==6. or abs(z)==6.: assert v==new[(x,z)]
    assert h==get('again',ISLAND)[2]
    return sum(d!=0 for d in diffs)


def legacy_controls(exe, previous, folder):
    current=folder/'candidate'; current.mkdir()
    baseline=folder/'r146'; baseline.mkdir()
    def outputs(engine,work):
        files={}
        for name,options in [('old_plain',''),('old_thermal','thermal_erosion {iterations:4 talus_degrees:21}')]:
            desc = 'island "old" {seed:917 size:12 height:2.5 palms:3 resolution:32 '+options+'}'
            file=script(engine,work,name,desc)
            files[name+'.json']=file.read_bytes()
            for verb,ext,flags in [('render','.png',['--width','128','--height','96']),('export','.glb',[])]:
                dst=work/(name+ext)
                cmd(engine,work,verb,'--scene',file,*flags,'--out',dst)
                files[dst.name]=dst.read_bytes()
        src=work/'plane.json'
        src.write_text(json.dumps(mesh_scene([[-2.,-1.,0.],[2.,-1.,0.],[1.,1.,0.],[-1.5,1.,0.]])))
        dst=work/'projected.json'
        cmd(engine,work,'project-planar-uv0','--scene',src,'--object','карта','--out',dst)
        files[dst.name]=dst.read_bytes()
        return files
    old=outputs(previous,baseline); new=outputs(exe,current)
    assert old.keys()==new.keys()
    for name in old:
        assert old[name]==new[name], 'R146 control changed: '+name
    return len(old)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--compare', type=Path, help='independently compare old JSON, GLB and PNG controls to R146')
    a=parser.parse_args(); exe=a.binary.resolve()
    with tempfile.TemporaryDirectory() as temp:
        f=Path(temp)
        result={}
        if a.baseline:
            for key,source in [('human',HUMAN),('creature',CREATURE),('world',ISLAND)]:
                result[key]=script(exe,f,key,source,False)
            result['auto-uv0']=atlas(exe,f,True)
        else:
            human=json.loads(script(exe,f,'human',HUMAN).read_bytes())['objects'][0]
            assert human['material']['base_color']==[.41,.23,.15]
            assert human['geometry']['facial_form']['hair_volume']==.8
            creature=json.loads(script(exe,f,'creature',CREATURE).read_bytes())['objects'][0]['geometry']
            assert creature['legs']==5 and creature['eyes']==3 and creature['wings'] and creature['horns']
            for name in ['human','creature']:
                cmd(exe,f,'inspect','--scene',f/(name+'.json'))
            result['changed_grid_heights']=terrain(exe,f)
            result['atlas_corners']=atlas(exe,f)
            combined_source = Path(__file__).resolve().parents[1]/'examples'/'r147-living-highland.rozz'
            combo=script(exe,f,'complete_scene',combined_source.read_text(encoding='utf-8'))
            updated=f/'complete_scene_atlas.json'
            cmd(exe,f,'auto-uv0','--scene',combo,'--object','Survey_marker','--out',updated)
            cmd(exe,f,'inspect','--scene',updated)
            img=f/'complete.png'
            cmd(exe,f,'render','--scene',updated,'--width','192','--height','144','--out',img)
            assert img.read_bytes().startswith(b'\x89PNG')
            result['integrated_objects']=len(json.loads(updated.read_bytes())['objects'])
            result['integrated_png_sha256']=hashlib.sha256(img.read_bytes()).hexdigest()
            for i,source in enumerate([HUMAN.replace('hair { volume:.8 }','hair {density:2}'),
                                       HUMAN.replace('nose_length:.3','nose_length:.3 nose_length:.2'),
                                       CREATURE.replace('count:5','count:13'),
                                       CREATURE.replace('limb_span:1','limb_span:1.1')+'\ndelete "missing"',
                                       ISLAND.replace('rainfall:.65','rainfall:5')]):
                result['refusal'+str(i)]=script(exe,f,'bad'+str(i),source,False)
        if a.compare:
            result['unchanged_R146_outputs']=legacy_controls(exe,a.compare.resolve(),f)
        print(json.dumps(result,sort_keys=True))
if __name__=='__main__': main()
