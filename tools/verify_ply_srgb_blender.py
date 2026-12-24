#!/usr/bin/env python3
"""Read the actual PLY in Blender, deliberately configured for sRGB and identical axes."""
import json
from pathlib import Path
import struct
import sys

import bpy
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_ply_vertex_colors import chart, digest, expected_pni, precision_table, receipt, sha

asset,out=map(lambda p:Path(p).resolve(),sys.argv[sys.argv.index('--')+1:])
assert not out.exists()
fixture=chart()
expected_p,expected_n,expected_i=expected_pni(fixture)
p,n,rgb,faces=fixture
table=precision_table()
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
options={'forward_axis':'Y','up_axis':'Z','use_scene_unit':False,'global_scale':1.,
         'merge_verts':False,'import_colors':'SRGB','import_attributes':True}
bpy.ops.wm.ply_import(filepath=str(asset), **options)
[obj]=[u for u in bpy.context.scene.objects if u.type=='MESH']
m=obj.data
assert len(m.vertices)==len(p) and len(m.polygons)==len(faces)
pp=b''.join(struct.pack('<3f',*v.co) for v in m.vertices)
ip=b''.join(struct.pack('<3I',*q.vertices) for q in m.polygons)
assert pp==expected_p and ip==expected_i
[col]=m.color_attributes
assert col.domain=='POINT' and len(col.data)==len(p)
srgb=[tuple(x.color_srgb) for x in col.data]
lin=[tuple(x.color) for x in col.data]
assert all(a[3]==b[3]==1.0 and tuple(round(x*255) for x in a[:3])==c for a,b,c in zip(srgb,lin,rgb,strict=True))
expected_lin=[tuple(struct.unpack('<f',struct.pack('<I',table[x]))[0] for x in c) for c in rgb]
delta=max(abs(x-y) for row,wanted in zip(lin,expected_lin,strict=True) for x,y in zip(row[:3],wanted,strict=True))
assert delta<1e-6,delta
assert m.has_custom_normals and len(m.corner_normals)==len(m.loops)
normal_delta=0.
for d,l in zip(m.corner_normals,m.loops,strict=True):
    normal_delta=max(normal_delta,*(abs(x-y) for x,y in zip(d.vector,n[l.vertex_index],strict=True)))
assert normal_delta<2e-4, normal_delta
report={'tool':'Blender actual wm.ply_import','version':bpy.app.version_string,'explicit_import_options':options,
        'asset_sha256':digest(asset),'vertex_rows':len(p),'triangles':len(faces),'attribute_domain':col.domain,
        'attribute_type':col.data_type,'ordered_f32_P_exact_sha256':sha(pp),'ordered_indices_exact_sha256':sha(ip),
        'all_authored_srgb8_codes_recoverable_from_display_attribute':True,'all_alpha_values_opaque':True,
        'maximum_blender_linear_value_difference':delta,'maximum_blender_normal_component_difference':normal_delta,
        'scope':'Readback only. Blender internally rebuilds encoded corner normals; do not claim Blender normal bit parity, two-way app export, or external render parity.'}
receipt(out,report)
print(json.dumps(report,indent=2))
