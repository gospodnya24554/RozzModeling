"""Read only the independent known-positive GLB in a fresh Blender session."""
import json,sys
from pathlib import Path
import bpy
asset=Path(sys.argv[-2]).resolve(strict=True)
out=Path(sys.argv[-1]).resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.fps=24; scene.render.fps_base=1
assert bpy.ops.import_scene.gltf(filepath=str(asset),merge_vertices=False)=={'FINISHED'}
(meshob,)=[o for o in scene.objects if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers)]
(rig,)=[o for o in scene.objects if o.type=='ARMATURE']
action=rig.animation_data.action
assert action and len(rig.data.bones)==4
start,last=action.frame_range
assert (start,last) in ((6.,30.),(7.,31.)), (start,last)
rows=[]
back=lambda v:[float(v.x),float(v.z),float(-v.y)]
for i in range(5):
    frame=round(start)+i*6
    scene.frame_set(frame)
    dg=bpy.context.evaluated_depsgraph_get(); obj=meshob.evaluated_get(dg)
    mesh=obj.to_mesh()
    if hasattr(mesh,"calc_normals_split"): mesh.calc_normals_split()
    M=obj.matrix_world; normal=M.to_3x3().inverted().transposed()
    positions=[back(M@v.co) for v in mesh.vertices]
    normals=[None]*len(positions)
    indices=[]
    faces=[]
    for face in mesh.polygons:
        indices.extend(face.vertices)
        faces.append(back(normal@face.normal))
        for k in face.loop_indices:
            l=mesh.loops[k]
            if normals[l.vertex_index] is None: normals[l.vertex_index]=back(normal@(mesh.corner_normals[k].vector if hasattr(mesh,"corner_normals") else l.normal))
    obj.to_mesh_clear()
    rows.append(dict(frame=frame,positions=positions,normals=normals,indices=indices,geometric_face_normals=faces))
out.write_text(json.dumps(dict(blender=bpy.app.version_string,action=action.name,bones=len(rig.data.bones),samples=rows),indent=2)+'\n')
