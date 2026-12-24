"""Independent Blender 4.3.x verification of the factor case's GLB MASK graph."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import bpy

asset = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
source = asset.with_name("factor.glb").read_bytes()
jlen, = struct.unpack_from("<I", source, 12)
doc = json.loads(source[20:20 + jlen])
view = doc["bufferViews"][doc["images"][0]["bufferView"]]
start = 28 + jlen + view["byteOffset"]
authored = source[start:start + view["byteLength"]]

bpy.ops.wm.read_factory_settings(use_empty=True)
assert bpy.ops.import_scene.gltf(filepath=str(asset)) == {"FINISHED"}
materials = [o.data.materials[0] for o in bpy.context.scene.objects if o.type == "MESH"]
materials = [m for m in materials if any(n.type == "TEX_IMAGE" for n in m.node_tree.nodes)]
assert len(materials) == 1
nodes = materials[0].node_tree.nodes
principled = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
def incoming(socket):
    assert len(socket.links) == 1
    return socket.links[0]
invert = incoming(principled.inputs["Alpha"]).from_node
assert invert.type == "MATH" and invert.operation == "SUBTRACT" and invert.inputs[0].default_value == 1.0
cut = incoming(invert.inputs[1]).from_node
assert cut.type == "MATH" and cut.operation == "LESS_THAN" and cut.inputs[1].default_value == 0.5
multiply = incoming(cut.inputs[0]).from_node
assert multiply.type == "MATH" and multiply.operation == "MULTIPLY" and multiply.inputs[1].default_value == 0.5
link = incoming(multiply.inputs[0])
tex = link.from_node
assert tex.type == "TEX_IMAGE" and link.from_socket.name == "Alpha"
assert tex.interpolation == "Closest" and tex.extension == "REPEAT"
assert tuple(tex.image.size) == (2, 2) and tex.image.packed_file.data == authored
assert tex.image.colorspace_settings.name == "sRGB"
print("BLENDER-MASK", bpy.app.version_string, "RGBA8 2×2 alpha × 0.5, keep at cutoff ≥ 0.5;",
      hashlib.sha256(tex.image.packed_file.data).hexdigest())
