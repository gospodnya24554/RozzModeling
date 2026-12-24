"""Inspect the candidate GLB using Blender, not Rozz; runs via --python.

Blender recomputes loop tangents here. This therefore checks canonical UV/chart
orientation and image role, not another renderer's handling of arbitrary authored
TANGENT bytes. Generated fixtures are local data-only GLB.
"""
from pathlib import Path
import sys
import json

import bpy

args=sys.argv[sys.argv.index('--')+1:]
assert len(args)==2,args

def inspect(path, expect_mirror):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    result=bpy.ops.import_scene.gltf(filepath=str(path),merge_vertices=False)
    assert result=={'FINISHED'},result
    meshes=[obj for obj in bpy.context.scene.objects if obj.type=='MESH']
    assert len(meshes)==1
    obj=meshes[0]
    mesh=obj.data
    assert len(mesh.vertices)==8 and len(mesh.polygons)==4
    assert mesh.uv_layers.active is not None
    assert len(mesh.materials)==1
    nodes=mesh.materials[0].node_tree.nodes
    normal_node=next(n for n in nodes if n.type=='NORMAL_MAP')
    assert normal_node.space=='TANGENT' and normal_node.inputs['Strength'].default_value==1.0
    n_image=normal_node.inputs['Color'].links[0].from_node.image
    bsdf=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
    b_image=bsdf.inputs['Base Color'].links[0].from_node.image
    assert n_image.colorspace_settings.is_data and not b_image.colorspace_settings.is_data
    assert set(n_image.size)=={2} and set(b_image.size)=={2}
    uv=mesh.uv_layers.active
    mesh.calc_tangents(uvmap=uv.name)
    uv=mesh.uv_layers.active  # Tangent allocation can invalidate Blender RNA handles.
    signs=[set(),set()]
    seam={}
    for poly in mesh.polygons:
        cx=sum(mesh.vertices[i].co.x for i in poly.vertices)/len(poly.vertices)
        panel=int(cx>0)
        for idx in poly.loop_indices:
            loop=mesh.loops[idx]
            signs[panel].add(round(loop.bitangent_sign))
            coord=mesh.vertices[loop.vertex_index].co
            if abs(coord.x)<1e-6:
                key=tuple(round(c,6) for c in coord)
                seam.setdefault(key,set()).add(round(uv.uv[idx].vector.y,6))
    # Blender's native V runs opposite glTF's image coordinate convention.
    assert signs==[{1},{-1}],signs
    assert len(seam)==2 and all(values=={0.,1.} for values in seam.values()),seam
    reflected=obj.matrix_world.to_3x3().determinant()<0.0
    assert reflected==expect_mirror
    return {'file':path.name,'vertices':len(mesh.vertices),'triangles':len(mesh.polygons),
            'normal_role':n_image.colorspace_settings.name,'color_role':b_image.colorspace_settings.name,
            'chart_bitangent_signs':[[*sorted(s)] for s in signs], 'split_seam_points':len(seam),
            'world_reflected':reflected}

checks=[inspect(Path(args[0]).resolve(),False),inspect(Path(args[1]).resolve(),True)]
print("BLENDER_NORMAL_WITNESS "+json.dumps({'blender':bpy.app.version_string,'checks':checks}))
