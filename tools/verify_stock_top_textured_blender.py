"""Independent real Blender importer and evaluated motion receipt for a textured stock Top."""
import hashlib
import json
from pathlib import Path
import sys

import bpy

path, png, expected_clip = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
result = bpy.ops.import_scene.gltf(filepath=str(Path(path).resolve(strict=True)))
assert "FINISHED" in result, result
mesh_ob = [(obj, i, mat) for obj in bpy.context.scene.objects if obj.type == "MESH"
           for i, mat in enumerate(obj.data.materials) if mat and "Stock athletic top" in mat.name]
assert len(mesh_ob) == 1, [(ob.name, i, mat.name) for ob, i, mat in mesh_ob]
obj, idx, material = mesh_ob[0]
nodes = [node for node in material.node_tree.nodes if node.type == "TEX_IMAGE" and node.image]
assert len(nodes) == 1, [(n.name, n.type) for n in material.node_tree.nodes]
node = nodes[0]
expected = Path(png).read_bytes()
assert tuple(node.image.size) == (256, 256), tuple(node.image.size)
assert node.image.packed_file and hashlib.sha256(node.image.packed_file.data).digest() == hashlib.sha256(expected).digest()
assert node.interpolation == "Closest" and node.extension == "REPEAT"
links = [link for link in material.node_tree.links if link.from_node == node]
assert links, "embedded image is not used by material"
polygons = [p for p in obj.data.polygons if p.material_index == idx]
assert len(polygons) == 2060
assert obj.data.uv_layers.active and len({tuple(obj.data.uv_layers.active.data[i].uv)
    for face in polygons for i in face.loop_indices}) >= 1000
assert len([o for o in bpy.context.scene.objects if o.type == "ARMATURE"]) == 1
armature = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
assert len(armature.data.bones) == 163
assert any(m.type == "ARMATURE" and m.object == armature for m in obj.modifiers)
actions = [a for a in bpy.data.actions if expected_clip.lower() in a.name.lower()]
assert len(actions) == 1, [a.name for a in bpy.data.actions]
start, end = [float(t) for t in actions[0].frame_range]
assert end - start > 10
shaped = sorted({i for face in polygons for i in face.vertices})
assert len(shaped) >= 1118
def world_samples(frame):
    bpy.context.scene.frame_set(frame)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_ob = obj.evaluated_get(depsgraph)
    return [eval_ob.matrix_world @ eval_ob.data.vertices[i].co for i in shaped]
a = world_samples(round(start))
c = world_samples(round(start + (end - start) * .37))
max_delta = max((x-y).length for x,y in zip(a,c))
assert max_delta > .025, max_delta
print("ROZZ_BLENDER_RESULT " + json.dumps(dict(
    clip=expected_clip, renderer=bpy.app.version_string, joints=len(armature.data.bones),
    top_triangles=len(polygons), selected_top_vertices=len(shaped), max_pose_delta_m=max_delta,
    image_shape=list(node.image.size), image_sha256=hashlib.sha256(expected).hexdigest(),
    sampler=node.interpolation, animation_frames=[start,end],
)))
