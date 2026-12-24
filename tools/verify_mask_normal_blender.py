"""Independent Blender importer proof of both preserved slots on one material."""
import hashlib
import math
from pathlib import Path
import sys

import bpy

sys.path.insert(0,str(Path(__file__).parent))
from verify_normal_map import unpack, image

def link(socket):
    assert len(socket.links)==1,(socket.name,socket.links)
    return socket.links[0]

for name in sys.argv[sys.argv.index('--')+1:]:
    path=Path(name).resolve()
    authored,raw=unpack(path.with_name('factor-mask-normal.glb'))
    mat=authored['materials'][0]
    original=image(authored,raw,mat['pbrMetallicRoughness']['baseColorTexture']['index'])
    direction=image(authored,raw,mat['normalTexture']['index'])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assert bpy.ops.import_scene.gltf(filepath=str(path))=={'FINISHED'}
    mesh,=[o for o in bpy.context.scene.objects if o.type=='MESH']
    assert (len(mesh.data.vertices),len(mesh.data.polygons))==(8,4)
    material,=mesh.data.materials
    shader,=[n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED']
    invert=link(shader.inputs['Alpha']).from_node
    assert invert.type=='MATH' and invert.operation=='SUBTRACT' and invert.inputs[0].default_value==1.
    cut=link(invert.inputs[1]).from_node
    assert cut.type=='MATH' and cut.operation=='LESS_THAN' and cut.inputs[1].default_value==.5
    factor=link(cut.inputs[0]).from_node
    assert factor.type=='MATH' and factor.operation=='MULTIPLY' and factor.inputs[1].default_value==.5
    a=link(factor.inputs[0]); color=a.from_node
    assert color.type=='TEX_IMAGE' and a.from_socket.name=='Alpha'
    n=link(shader.inputs['Normal']).from_node
    assert n.type=='NORMAL_MAP' and n.space=='TANGENT'
    assert math.isclose(n.inputs['Strength'].default_value,.65,abs_tol=1e-7)
    raw=link(n.inputs['Color']).from_node
    assert raw.type=='TEX_IMAGE'
    assert color.image.colorspace_settings.name=='sRGB'
    assert raw.image.colorspace_settings.name=='Non-Color'
    for node,png in ((color,original),(raw,direction)):
        assert node.interpolation=='Closest' and node.extension=='REPEAT'
        assert tuple(node.image.size)==(2,2) and node.image.packed_file.data==png
    print('BLENDER-MASK-NORMAL',bpy.app.version_string,path.suffix,'alpha × .5 ≥ .5, tangent map × .65, original byte SHA',hashlib.sha256(original).hexdigest(),hashlib.sha256(direction).hexdigest())
