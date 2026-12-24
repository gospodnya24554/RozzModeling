"""Read the GPU-independent MR material using Blender's own glTF importer."""
import hashlib
import math
from pathlib import Path
import struct
import sys

import bpy

sys.path.insert(0,str(Path(__file__).parent))
from verify_normal_map import unpack, image

def only(socket):
    assert len(socket.links)==1,(socket.name,socket.links)
    return socket.links[0]

def role(socket,factor,channel):
    link=only(socket)
    mult=link.from_node
    assert mult.type=='MATH' and mult.operation=='MULTIPLY',(socket.name,mult.type,mult.operation)
    terms=list(mult.inputs[:2])
    assert sum(x.is_linked for x in terms)==1,terms
    varying=next(x for x in terms if x.is_linked)
    constant=next(x.default_value for x in terms if not x.is_linked)
    assert math.isclose(constant,factor,abs_tol=1e-7),(socket.name,constant,factor)
    link=only(varying); separate=link.from_node
    assert separate.type in ('SEPARATE_COLOR','SEPRGB'),separate.type
    assert link.from_socket.name in (channel,channel[0]),link.from_socket.name
    texture_link=only(separate.inputs[0])
    assert texture_link.from_node.type=='TEX_IMAGE' and texture_link.from_socket.name=='Color'
    return texture_link.from_node

for name in sys.argv[sys.argv.index('--')+1:]:
    path=Path(name).resolve()
    src,blob=unpack(path.with_name('low-authored.glb'))
    original=image(src,blob,src['materials'][0]['pbrMetallicRoughness']['metallicRoughnessTexture']['index'])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assert bpy.ops.import_scene.gltf(filepath=str(path))=={'FINISHED'}
    mesh,=[o for o in bpy.context.scene.objects if o.type=='MESH']
    assert (len(mesh.data.vertices),len(mesh.data.polygons))==(4,2)
    material,=mesh.data.materials
    shader,=[n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED']
    rough=role(shader.inputs['Roughness'],.02,'Green')
    metal=role(shader.inputs['Metallic'],.73,'Blue')
    assert rough==metal
    assert rough.interpolation=='Closest' and rough.extension=='REPEAT'
    assert rough.image.colorspace_settings.name=='Non-Color'
    assert tuple(rough.image.size)==(3,2) and rough.image.packed_file.data==original
    print('BLENDER-MR',bpy.app.version_string,path.suffix,'G × .02, B × .73, raw PNG 3×2',hashlib.sha256(original).hexdigest())
