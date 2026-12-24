#!/usr/bin/env python3
"""Independent actual RED/green gate for §10 nested records; no project imports."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import zipfile

ISSUED = '601be24fdf90b2b48b63ecc3a02583aae98f5bd2b53465de8018f864ec9321f8'
ARCHIVE = '682a9ebc5b642e05f5aa2b9ab2503cd962ad4b30d14897b5680041ba2df02653'
PDF = 'a7a631635994731ee341ff412ebdff6461653febd8ec853b9767874ea4de99e7'
W, H = 157, 111

NESTED = '''// Direct nested Island controls from §10, names preserved in UTF-8.
island "Парадиз" {
  seed: 48291
  size: 12m
  terrain {
    height: 265cm
    resolution: 132
    thermal_erosion { iterations: 8 talus_degrees: 32deg }
  }
  vegetation { palms: 18 }
  material { base_color: [.071,.245,.061] roughness: .84 metallic: 0 }
}
water "Кромка" {
  size: 32m resolution: 82 amplitude: 49mm
  material { base_color: [.012,.164,.221] roughness: .17 metallic: 0 }
}
camera { eye: [0,5.1,12] target: [0,.7,0] fov_y_deg: 34deg }
light { direction: [-.66,.82,.42] color: [1,.92,.79] intensity: 4.15 }
'''
TERRAIN = '''terrain {
    height: 265cm
    resolution: 132
    thermal_erosion { iterations: 8 talus_degrees: 32deg }
  }'''
FLAT = NESTED.replace(TERRAIN, 'height: 265cm resolution: 132 thermal_erosion { iterations: 8 talus_degrees: 32deg }').replace('vegetation { palms: 18 }','palms: 18')
CREATURES = '''creature "Дюнник" { family: dune_runner seed: 48291 length: 240cm build: 0 limb_span: 1 tail_ratio: 1 }
creature "Хребетник" { family: ridge_stalker seed: 0 length: 2m build: .3 limb_span: 1.1 tail_ratio: .9 position: [2m,0,0] }
'''
MATERIAL = {'base_color':[.43,.45,.49],'roughness':.54,'metallic':0.0}


def digest(x):
    if isinstance(x,Path):
        with x.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
    return hashlib.sha256(x).hexdigest()


def write(path, x):
    path.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')))


def call(elf, root, *args, error=None, path=None):
    result = subprocess.run([elf,*args],cwd=root,stdin=subprocess.DEVNULL,capture_output=True,timeout=45)
    if error is not None:
        assert result.returncode==1 and not result.stdout,(args,result.returncode,result.stdout,result.stderr)
        body=json.loads(result.stderr); assert body['ok'] is False and body['error']['code']==error,(args,body,error)
        if path is not None: assert body['error']['path'].startswith(path),(args,body,path)
        return body, result.stderr
    assert result.returncode==0 and not result.stderr,(args,result.returncode,result.stdout,result.stderr)
    body=json.loads(result.stdout); assert body['ok'] is True,(args,body)
    return body,result.stdout


def compile_script(elf, out, script, dest, **kwargs):
    return call(elf,out,'compile','--script',script,'--out',dest,**kwargs)


def apply_script(elf, out, script, dest, source=None, **kwargs):
    loc=('--scene',source) if source else ('--preset','empty')
    return call(elf,out,'apply',*loc,'--script',script,'--out',dest,**kwargs)


def apply_json(elf,out,commands,dest):
    return call(elf,out,'apply','--preset','empty','--commands',commands,'--out',dest)


def reference_batch():
    return {'version':1,'commands':[
        {'op':'create_object','object':{'id':'Парадиз','position':[0,0,0],
         'geometry':{'kind':'island','seed':48291,'size':12,'height':2.65,'resolution':132,'palms':18,
                     'thermal_erosion':{'iterations':8,'talus_degrees':32}},
         'material':{'base_color':[.071,.245,.061],'roughness':.84,'metallic':0}}},
        {'op':'create_object','object':{'id':'Кромка','position':[0,0,0],
         'geometry':{'kind':'water','size':32,'resolution':82,'amplitude':.049},
         'material':{'base_color':[.012,.164,.221],'roughness':.17,'metallic':0}}},
        {'op':'set_camera','camera':{'eye':[0,5.1,12],'target':[0,.7,0],'fov_y_deg':34}},
        {'op':'set_light','light':{'direction':[-.66,.82,.42],'color':[1,.92,.79],'intensity':4.15}}]}


def creature_batch():
    return {'version':1,'commands':[
        {'op':'create_object','object':{'id':'Дюнник','position':[0,0,0],'material':MATERIAL,
          'geometry':{'kind':'creature','family':'dune_runner','seed':48291,'length':2.4,'build':0,'limb_span':1,'tail_ratio':1}}},
        {'op':'create_object','object':{'id':'Хребетник','position':[2,0,0],'material':MATERIAL,
          'geometry':{'kind':'creature','family':'ridge_stalker','seed':0,'length':2,'build':.3,'limb_span':1.1,'tail_ratio':.9}}}]}


def glb_fingerprint(path):
    data=path.read_bytes()
    assert struct.unpack_from('<III',data)==(0x46546c67,2,len(data))
    js,n=struct.unpack_from('<II',data,12); assert n==0x4e4f534a
    j=json.loads(data[20:20+js]); at=20+js
    bn,tag=struct.unpack_from('<II',data,at); assert tag==0x004e4942
    raw=data[at+8:];assert len(raw)==bn
    roles={}
    for mesh in j['meshes']:
        for p in mesh['primitives']:
            for k,idx in dict(p.get('attributes',{}),INDICES=p['indices']).items():
                ac=j['accessors'][idx]; view=j['bufferViews'][ac['bufferView']]
                dims={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[ac['type']]
                size={5121:1,5123:2,5125:4,5126:4}[ac['componentType']]*dims
                start=view.get('byteOffset',0)+ac.get('byteOffset',0); stride=view.get('byteStride',size)
                content=b''.join(raw[start+i*stride:start+i*stride+size] for i in range(ac['count']))
                assert len(content)==ac['count']*size
                roles.setdefault(k,[]).append([ac['count'],digest(content)])
    return {'sha256':digest(data),'accessor_rows':roles,'material_sha256':digest(json.dumps(j.get('materials'),sort_keys=True).encode())}


def draw(elf, out, stem):
    opts=('--scene',f'{stem}.scene.json')
    call(elf,out,'export',*opts,'--out',f'{stem}.glb')
    call(elf,out,'render',*opts,'--backend','cpu','--width',str(W),'--height',str(H),'--out',f'{stem}.png')
    rgb=subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(out/f'{stem}.png'),'-frames:v','1','-threads','1',
                        '-pix_fmt','rgb24','-f','rawvideo','-'],capture_output=True,check=True,timeout=15).stdout
    assert len(rgb)==W*H*3
    return {'scene':digest(out/f'{stem}.scene.json'),'glb':glb_fingerprint(out/f'{stem}.glb'),
            'png':digest(out/f'{stem}.png'),'rgb':digest(rgb)},rgb


def prepare(out):
    for name,text in {'nested':NESTED,'flat':FLAT,'creatures':CREATURES,'rollback':NESTED+'\nedit "несуществующий" { position:[0,0,0] }\n',
                      'flat-rollback':FLAT+'\nedit "несуществующий" { position:[0,0,0] }\n'}.items():
        (out/f'{name}.rozz').write_text(text)
    batch=reference_batch()
    # Numeric native oracle checks values, not JSON integer-vs-float spelling.
    write(out/'oracle.commands.json',batch);write(out/'creature-oracle.commands.json',creature_batch())
    for name,value in [('height',3.65),('resolution',116),('palms',0),('thermal_erosion',None)]:
        variant=copy.deepcopy(batch)
        g=variant['commands'][0]['object']['geometry']
        if value is None: del g[name]
        else: g[name]=value
        write(out/f'{name}.commands.json',variant)
    bad={
      'unknown-terrain-key':NESTED.replace('resolution: 132','resolution: 132\n    mountains: 7'),
      'unknown-vegetation-key':NESTED.replace('palms: 18','palms: 18 density: .8'),
      'duplicate-flat-height':NESTED.replace('size: 12m','size: 12m height: 2.65m'),
      'duplicate-flat-palms':NESTED.replace('size: 12m','size: 12m palms: 18'),
      'duplicate-flat-thermal':NESTED.replace('size: 12m','size: 12m thermal_erosion {iterations: 8 talus_degrees: 32}'),
      'duplicate-inner':NESTED.replace('height: 265cm','height: 265cm height: 265cm'),
      'wrong-record-type':NESTED.replace(TERRAIN,'terrain: true'),
      'empty-record':NESTED.replace('vegetation { palms: 18 }','vegetation {}'),
      'unavailable-erosion-prop':NESTED.replace('talus_degrees: 32deg','talus_degrees: 32deg strength: 1'),
      'over-depth':NESTED.replace('height: 265cm','height: '+'['*27+'1'+']'*27),
      'over-count':'delete "x"\n'*65,
      'over-input':'#'*(256*1024+1),
      'over-output':'delete "'+'x'*(256*1024-12)+'"',
      'native-palm-cap':NESTED.replace('palms: 18','palms: 65'),
      'native-talus-cap':NESTED.replace('32deg','49deg'),
      'unsupported-pdf-beach':NESTED.replace('size: 12m','size: 12m beach { sand: white }'),
      'unknown-indented-pdf-face':'human "Face" {height: 1.82m build: .5 shoulder_width: .49 age: 28 face { expression: calm }}\n',
    }
    for name,text in bad.items(): (out/f'{name}.rozz').write_text(text)
    (out/'at-count.rozz').write_text('delete "x"\n'*64)
    return list(bad)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('issued','issued-source','pdf','proof-dir','candidate','issued-proof'): p.add_argument('--'+x,type=Path,required=x in ('issued','issued-source','pdf','proof-dir'))
    p.add_argument('--candidate-sha256');p.add_argument('--issued-proof-sha256');p.add_argument('--creatures',action='store_true')
    args=p.parse_args(); issued=args.issued.resolve(); out=args.proof_dir.resolve(); out.mkdir()
    assert digest(issued)==ISSUED and digest(args.issued_source)==ARCHIVE and digest(args.pdf)==PDF
    bad=prepare(out)
    with zipfile.ZipFile(args.issued_source) as z:
        for name in ('modeling','terrain'):
            (out/f'{name}.rozz').write_bytes(z.read(f'RozzModeling-recovery-134/examples/{name}.rozz'))
    old_nested,_=compile_script(issued,out,'nested.rozz','old-nested.commands.json')
    old_raw=json.loads((out/'old-nested.commands.json').read_bytes())
    assert 'terrain' in old_raw['commands'][0]['object']['geometry'] and 'vegetation' in old_raw['commands'][0]['object']['geometry']
    red,error=apply_script(issued,out,'nested.rozz','nested-not-saved.json',error='invalid_json')
    assert 'unknown field' in red['error']['message'] and not (out/'nested-not-saved.json').exists()
    creature_red,_=compile_script(issued,out,'creatures.rozz','not-creatures.json',error='invalid_script',path='script:1:')
    assert 'unknown operation' in creature_red['error']['message'] and not (out/'not-creatures.json').exists()
    compile_script(issued,out,'flat.rozz','flat.commands.json')
    assert json.loads((out/'flat.commands.json').read_bytes())==reference_batch()
    apply_script(issued,out,'flat.rozz','issued-flat.scene.json')
    apply_json(issued,out,'oracle.commands.json','issued-json.scene.json')
    flat,flat_rgb=draw(issued,out,'issued-flat');js,_=draw(issued,out,'issued-json');assert flat==js
    differences={}
    for ref in ('height','resolution','thermal_erosion','palms'):
        apply_json(issued,out,f'{ref}.commands.json',f'issued-{ref}.scene.json')
        stats,rgb=draw(issued,out,f'issued-{ref}')
        difference=sum(flat_rgb[i:i+3] != rgb[i:i+3] for i in range(0,len(rgb),3))
        assert difference>0 and stats['glb']['sha256']!=flat['glb']['sha256'], (ref,difference)
        differences[ref]={'changed_pixels':difference,'reference':stats}
    controls={}
    for name in ('modeling','terrain'):
        compile_script(issued,out,f'{name}.rozz',f'{name}-issued.commands.json')
        call(issued,out,'apply','--preset','island','--script',f'{name}.rozz','--out',f'{name}-issued.scene.json')
        controls[name]={'batch':digest(out/f'{name}-issued.commands.json'),'scene':digest(out/f'{name}-issued.scene.json')}
    legacy_fails={}
    for name in ('duplicate-inner','over-depth','over-count','over-input','over-output'):
        # The CLI enforces its file read cap before the script parser gets oversized input.
        expected='input_too_large' if name=='over-input' else 'invalid_script'
        e,wire=compile_script(issued,out,f'{name}.rozz','no-invalid-command.json',error=expected)
        legacy_fails[name]={'body':e,'wire_sha256':digest(wire)}
    compile_script(issued,out,'at-count.rozz','issued-at-count.commands.json')
    assert len(json.loads((out/'issued-at-count.commands.json').read_bytes())['commands'])==64
    (out/'issued-held.json').write_bytes((out/'issued-flat.scene.json').read_bytes())
    flat_error,_=apply_script(issued,out,'flat-rollback.rozz','rollback-nowhere.json',error='unknown_id',path='commands[4].')
    assert not (out/'rollback-nowhere.json').exists()
    receipt={'pdf_sha256':PDF,'pdf_section_terms':'§10 pp.8–9 actual effect, equivalent JSON, structured refusals; no loop syntax','issued_sha256':ISSUED,
       'source_sha256':ARCHIVE,'nested_compiles_but_is_not_validated':old_nested['ok'],'nested_issued_apply_red':red,'creature_issued_red':creature_red,
       'flat_r134_late_rollback':flat_error,'legacy_bytes':controls,'legacy_failures':legacy_fails,'active_native_flat':flat,
       'geometry_effect_controls':differences,'source_inventory_sha256':{f.name:digest(f) for f in sorted(out.iterdir())}}
    write(out/'R135-pdf-script-RED.json',receipt)
    if not args.candidate:
        print(digest(out/'R135-pdf-script-RED.json'),out/'R135-pdf-script-RED.json');return
    c=args.candidate.resolve(); assert digest(c)==args.candidate_sha256
    assert digest(args.issued_proof)==args.issued_proof_sha256 and args.issued_proof.read_bytes()==(out/'R135-pdf-script-RED.json').read_bytes()
    compile_script(c,out,'nested.rozz','actual.commands.json')
    assert (out/'actual.commands.json').read_bytes()==(out/'flat.commands.json').read_bytes()
    apply_script(c,out,'nested.rozz','actual.scene.json')
    apply_json(c,out,'actual.commands.json','actual-via-compiled.scene.json')
    assert (out/'actual.scene.json').read_bytes()==(out/'actual-via-compiled.scene.json').read_bytes()
    actual,actual_rgb=draw(c,out,'actual'); assert actual==flat and actual_rgb==flat_rgb
    actual_effects={}
    for field, a, b in [('height','height: 265cm','height: 365cm'),('resolution','resolution: 132','resolution: 116'),
                        ('palms','palms: 18','palms: 0'),('thermal_erosion','    thermal_erosion { iterations: 8 talus_degrees: 32deg }\n','')]:
        stem=f'grouped-effect-{field}'
        assert NESTED.count(a)==1
        (out/f'{stem}.rozz').write_text(NESTED.replace(a,b))
        compile_script(c,out,f'{stem}.rozz',f'{stem}.commands.json')
        assert json.loads((out/f'{stem}.commands.json').read_bytes())==json.loads((out/f'{field}.commands.json').read_bytes())
        apply_script(c,out,f'{stem}.rozz',f'{stem}.scene.json')
        effect, rgb=draw(c,out,stem)
        change=sum(actual_rgb[i:i+3]!=rgb[i:i+3] for i in range(0,len(rgb),3))
        assert {'changed_pixels':change,'reference':effect}==differences[field]
        actual_effects[field]={'changed_pixels':change,'nested_native_sha256':effect['scene']}
    for name,expected in controls.items():
        compile_script(c,out,f'{name}.rozz',f'{name}-candidate.commands.json')
        call(c,out,'apply','--preset','island','--script',f'{name}.rozz','--out',f'{name}-candidate.scene.json')
        assert digest(out/f'{name}-candidate.commands.json')==expected['batch'] and digest(out/f'{name}-candidate.scene.json')==expected['scene']
    for name,entry in legacy_fails.items():
        e,wire=compile_script(c,out,f'{name}.rozz','no-invalid-command.json',error=entry['body']['error']['code'])
        assert e==entry['body'] and digest(wire)==entry['wire_sha256']
    refused={}
    for name in bad:
        if name in legacy_fails: continue
        if name in ('native-palm-cap','native-talus-cap','unsupported-pdf-beach','unknown-indented-pdf-face'):
            code='invalid_json' if name in ('unsupported-pdf-beach','unknown-indented-pdf-face') else 'invalid_range'
            e,_=apply_script(c,out,f'{name}.rozz','no-native-output.json',error=code)
        else:
            e,_=compile_script(c,out,f'{name}.rozz','no-invalid-command.json',error='invalid_script',path='script:')
        refused[name]=e
    assert not (out/'no-native-output.json').exists() and not (out/'no-invalid-command.json').exists()
    after,_=apply_script(c,out,'rollback.rozz','rollback-nowhere.json',error='unknown_id',path='commands[4].')
    assert after==flat_error and not (out/'rollback-nowhere.json').exists()
    # Use an independently valid empty input in-place; the first four commands are legal and would otherwise save.
    (out/'empty-for-rollback.json').write_text(json.dumps({'version':1,'camera':reference_batch()['commands'][2]['camera'],
              'light':reference_batch()['commands'][3]['light'],'objects':[]}))
    before=digest(out/'empty-for-rollback.json')
    apply_script(c,out,'rollback.rozz','empty-for-rollback.json',source='empty-for-rollback.json',error='unknown_id',path='commands[4].')
    assert digest(out/'empty-for-rollback.json')==before
    held=digest(out/'issued-held.json')
    apply_script(c,out,'rollback.rozz','issued-held.json',error='unknown_id',path='commands[4].')
    assert digest(out/'issued-held.json')==held
    compile_script(c,out,'nested.rozz','nested.rozz',error='output_conflict')
    compile_script(c,out,'at-count.rozz','candidate-at-count.commands.json')
    assert (out/'candidate-at-count.commands.json').read_bytes()==(out/'issued-at-count.commands.json').read_bytes()
    # Tune root-wide availability independently, so Island can still ship if actor is deferred.
    creature_result=None
    if args.creatures:
        compile_script(c,out,'creatures.rozz','creature-candidate.commands.json')
        assert json.loads((out/'creature-candidate.commands.json').read_bytes())==creature_batch()
        apply_script(c,out,'creatures.rozz','creature-script.scene.json')
        apply_json(c,out,'creature-oracle.commands.json','creature-json.scene.json')
        cs,_=draw(c,out,'creature-script'); cj,_=draw(c,out,'creature-json'); assert cs==cj
        creature_result=cs
    assert all(digest(out/n)==h for n,h in receipt['source_inventory_sha256'].items())
    assert digest(c)==args.candidate_sha256
    final={'candidate_sha256':args.candidate_sha256,'issued_red_sha256':args.issued_proof_sha256,'exact_batch_scene_glb_rgb_and_png':actual,
      'old_script_controls':controls,'legacy_failures':legacy_fails,'new_typed_refusals':refused,
      'geometry_effect_controls':differences,'actual_control_effects':actual_effects,'late_apply_rollback':after,
      'same_and_held_output_unchanged':True,'creature_actual_if_enabled':creature_result}
    write(out/'R135-pdf-script-candidate.json',final)
    print(digest(out/'R135-pdf-script-candidate.json'),out/'R135-pdf-script-candidate.json')

if __name__=='__main__': main()
