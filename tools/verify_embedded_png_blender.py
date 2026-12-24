"""Optional independent Blender check for the fixture written by verify_embedded_png.py --proof-dir."""
import bpy, hashlib, sys
from pathlib import Path
args=sys.argv[sys.argv.index("--")+1:]
asset=Path(args[0]).resolve()
authored=(Path(args[1]).resolve() if len(args)>1 else asset.with_name("authored.png")).read_bytes()
bpy.ops.wm.read_factory_settings(use_empty=True)
result=bpy.ops.import_scene.gltf(filepath=str(asset))
assert result=={"FINISHED"},result
objects=[o for o in bpy.context.scene.objects if o.type=="MESH"]
assert len(objects)==1
mesh=objects[0].data
assert len(mesh.polygons)==2 and len(mesh.uv_layers)==1
uv={tuple(round(v,5) for v in entry.uv) for entry in mesh.uv_layers[0].data}
assert uv=={(0.,0.),(0.,1.),(1.,0.),(1.,1.)}
mat=mesh.materials[0]
nodes=mat.node_tree.nodes
maps=[n for n in nodes if n.type=="TEX_IMAGE"]
assert len(maps)==1
tex=maps[0]
assert tex.interpolation=="Closest" and tex.extension=="REPEAT"
im=tex.image
assert tuple(im.size)==(4,4) and im.colorspace_settings.name=="sRGB"
assert im.packed_file and im.packed_file.data==authored
seen=set()
def reach(n):
    if n.name in seen:return
    seen.add(n.name)
    for out in n.outputs:
        for link in out.links:reach(link.to_node)
reach(tex)
assert any(n.name in seen and n.type=="BSDF_PRINCIPLED" for n in nodes)
assert any(n.name in seen and n.type=="OUTPUT_MATERIAL" for n in nodes)
print("BLENDER-CHECK",bpy.app.version_string,len(mesh.polygons),"triangles, UV0",sorted(uv),
      "material image -> principled -> output",tex.interpolation,tex.extension,
      im.colorspace_settings.name, *im.size,hashlib.sha256(im.packed_file.data).hexdigest())
