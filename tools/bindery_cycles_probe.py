"""Blender-only independent pose, geometry and Cycles control from portable inputs."""
import hashlib
import json
import math
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("fixture verification requires Python assertions; omit -O")

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

manifest = Path(sys.argv[sys.argv.index("--")+1]).resolve()
work = manifest.parent
m = json.loads(manifest.read_bytes())
assert m["schema"]=="rozz-bindery-geometry-light-v1"
assert bpy.app.build_options.cycles and bpy.app.debug_value!=100
space=m["reference_space"]
assert (space["unit"],space["up"],space["handedness"])==("metre","+Y","right")
R=Matrix(space["native_to_blender_rows"])
# Blender 4.3.2 local glTF import: blender/imp/blender_gltf.py,
# set_convert_functions, glTF Y-Up to Blender Z-up, scale_length=1.
assert R==Matrix(((1,0,0),(0,0,-1),(0,1,0))) and abs(R.determinant()-1)<1e-8
width,height=m["film"]["width"],m["film"]["height"]
assert (width,height,m["film"]["pixel_aspect"],m["film"]["first_pixel"])==(320,200,1,"top-left")
c=m["camera"]
ctl=m["control"]
lite=m["lighting"]
assert c["projection"]=="pinhole-perspective" and c["native_up"]==[0,1,0]
assert lite["black_environment"] is True and lite["absolute_intensity_equated"] is False
assert ctl["samples"]==16 and ctl["seed"]==641


def poses(scene):
    eye,target=(R@Vector(c[k]) for k in ("eye","target"))
    f=(target-eye).normalized()
    r=f.cross(R@Vector(c["native_up"])).normalized()
    u=r.cross(f)
    orientation=Matrix((r,u,-f)).transposed()
    assert abs(orientation.determinant()-1)<1e-5
    d=bpy.data.cameras.new("Portable Bindery pinhole")
    d.type="PERSP"
    d.sensor_fit="VERTICAL"
    d.sensor_height=24.
    d.lens=d.sensor_height/(2*math.tan(math.radians(c["fov_y_deg"])*.5))
    d.shift_x=d.shift_y=0.
    d.clip_start,d.clip_end=.05,50.
    d.dof.use_dof=False
    camera=bpy.data.objects.new(d.name,d)
    scene.collection.objects.link(camera)
    t=orientation.to_4x4()
    t.translation=eye
    camera.matrix_world=t
    scene.camera=camera

    d=bpy.data.lights.new("Portable Bindery sun",type="SUN")
    assert "diameter" in d.bl_rna.properties["angle"].description.lower()
    d.angle=math.radians(2*lite["angular_radius_deg"])
    d.color=lite["sun_rgb_linear"]
    d.energy=lite["cycles_relative_energy"]
    sun=bpy.data.objects.new(d.name,d)
    scene.collection.objects.link(sun)
    toward=(R@Vector(lite["toward_sun_unit_native"])).normalized()
    sun.rotation_euler=(-toward).to_track_quat("-Z","Y").to_euler()
    bpy.context.view_layer.update()
    emitted=(sun.matrix_world.to_3x3()@Vector((0,0,-1))).normalized()
    assert (emitted+toward).length<1e-6
    return camera,sun,toward


def scene_setup():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene=bpy.context.scene
    scene.unit_settings.system="METRIC"
    scene.unit_settings.scale_length=1.
    scene.render.engine="CYCLES"
    scene.cycles.device="CPU"
    scene.cycles.use_adaptive_sampling=False
    scene.cycles.use_denoising=False
    scene.cycles.samples=ctl["samples"]
    scene.cycles.seed=ctl["seed"]
    scene.cycles.max_bounces=4
    scene.cycles.diffuse_bounces=4
    scene.render.threads_mode="FIXED"
    scene.render.threads=1
    scene.render.resolution_x=width
    scene.render.resolution_y=height
    scene.render.resolution_percentage=100
    scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1.
    scene.render.film_transparent=False
    scene.render.use_compositing=False
    scene.render.use_sequencer=False
    scene.render.image_settings.file_format="OPEN_EXR"
    scene.render.image_settings.color_mode="RGB"
    scene.render.image_settings.color_depth="32"
    scene.render.image_settings.exr_codec="ZIP"
    scene.view_settings.view_transform="Standard"
    scene.view_settings.look="None"
    scene.view_settings.exposure=0.
    scene.view_settings.gamma=1.
    world=bpy.data.worlds.new("Technical black environment")
    world.use_nodes=True
    nodes=world.node_tree.nodes
    nodes.clear()
    bg=nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value=(0,0,0,1)
    bg.inputs["Strength"].default_value=0.
    wo=nodes.new("ShaderNodeOutputWorld")
    world.node_tree.links.new(bg.outputs["Background"],wo.inputs["Surface"])
    scene.world=world
    return scene


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixel(scene,camera,p,check_clips=True):
    v=world_to_camera_view(scene,camera,p)
    if check_clips:
        assert camera.data.clip_start<v.z<camera.data.clip_end,tuple(v)
    return [v.x*width,(1-v.y)*height]


def project_and_reject(scene,camera,verts):
    checks=[]
    old_lens=camera.data.lens
    for example in c["landmarks"]:
        p=Vector(example["native_point_m"])
        q=R@p
        nearest=min(verts,key=lambda v:(q-v).length_squared)
        assert (q-nearest).length<2e-6,(q,nearest)
        xy=pixel(scene,camera,nearest)
        assert math.dist(xy,example["pixel_top_left"])<.002,(xy,example)
        wrong_axis=Vector((p.x,p.z,p.y))
        diff_wrong_axis=min((v-wrong_axis).length for v in verts)
        assert diff_wrong_axis>.02
        # Treating the native vertical FOV as horizontal narrows this lens
        # on a 16:10 frame. Use the real Blender camera projection for RED.
        camera.data.lens=old_lens*width/height
        wrong_xy=pixel(scene,camera,nearest)
        camera.data.lens=old_lens
        diff_wrong_fov=math.dist(xy,wrong_xy)
        assert diff_wrong_fov>20
        far=camera.data.clip_end
        camera.data.clip_end=.50
        try:
            pixel(scene,camera,nearest)
        except AssertionError:
            wrong_far_rejected=True
        else:
            wrong_far_rejected=False
        finally:
            camera.data.clip_end=far
        assert wrong_far_rejected
        checks.append({"object":example["object"],"observed_imported_point_world_m":list(nearest),
                       "pixel_top_left":xy,"projection_error_px":math.dist(xy,example["pixel_top_left"]),
                       "wrong_axes_nearest_vertex_separation_m":diff_wrong_axis,
                       "wrong_horizontal_fov_projection_error_px":diff_wrong_fov,
                       "wrong_far_clip_rejected":True})
    assert len(checks)==2
    return checks


def floor_visible(scene,camera,sun_direction,all_meshes,closed):
    def aabb(vertices):
        return tuple(xs for k in range(3) for xs in
                     (min(v[k] for v in vertices),max(v[k] for v in vertices)))
    floor_b=(-3.24,3.24,-3.69,3.69,-.18,0.)
    floor,=[o for o,vs in all_meshes if math.dist(aabb(vs),floor_b)<3e-6]
    deps=bpy.context.evaluated_depsgraph_get()
    projection=camera.calc_matrix_camera(deps,x=width,y=height,scale_x=1.,scale_y=1.)
    inverse=projection.inverted()
    origin=camera.matrix_world.translation
    result={}
    for name,(x,y) in sorted(ctl["roi_centers"].items()):
        ndc=Vector((2*(x+.5)/width-1,1-2*(y+.5)/height,-1,1))
        h=inverse@ndc
        ray=(camera.matrix_world.to_3x3()@(h.to_3d()/h.w)).normalized()
        visible,point,_,_,obj,_=scene.ray_cast(deps,origin,ray)
        assert visible and obj.name==floor.name and abs(point.z)<5e-6,(name,visible,obj,point)
        blocked,*_=scene.ray_cast(deps,point+Vector((0,0,1e-5)),sun_direction)
        assert blocked==(closed or name in ctl["occluded"]),(closed,name,blocked)
        result[name]={"visible_uniform_floor":True,"center_sun_ray_unoccluded":not blocked}
    return result


def run_case(name,entry):
    scene=scene_setup()
    src=work/entry["gltf_binary"]
    assert sha(src)==entry["gltf_binary_sha256"]
    status=bpy.ops.import_scene.gltf(filepath=str(src))
    assert status=={"FINISHED"},status
    mesh_objs=[o for o in scene.objects if o.type=="MESH"]
    assert len(mesh_objs)==len(scene.objects)==(20 if name=="open" else 21)
    assert all(len(p.vertices)==3 for o in mesh_objs for p in o.data.polygons)
    world_vertices=[(o,[o.matrix_world@v.co for v in o.data.vertices]) for o in mesh_objs]
    verts=[p for _,vs in world_vertices for p in vs]
    counts=(len(mesh_objs),len(verts),sum(len(o.data.polygons) for o in mesh_objs))
    assert counts==((20,738,632) if name=="open" else (21,762,644)),counts
    camera,sun,light=poses(scene)
    checks=project_and_reject(scene,camera,verts)
    # Restore any lens intervention before constructing actual camera rays.
    bpy.context.view_layer.update()
    visible=floor_visible(scene,camera,light,world_vertices,name=="shuttered")
    scene.render.filepath=str(work/("cycles-"+name+".exr"))
    bpy.ops.render.render(write_still=True)
    assert Path(scene.render.filepath).is_file()
    return {"counts":list(counts),"landmarks":checks,"roi_visibility":visible,
            "clip_m":[camera.data.clip_start,camera.data.clip_end],
            "full_sun_angular_diameter_deg":math.degrees(sun.data.angle),
            "toward_sun_blender_unit":list(light),"samples":scene.cycles.samples,
            "max_bounces":scene.cycles.max_bounces,"threads":scene.render.threads,
            "device":scene.cycles.device,"black_world":True}


r={"version":bpy.app.version_string,"glb_rotation_rows":space["native_to_blender_rows"],
   "cases":{n:run_case(n,m["geometry"]["files"][n]) for n in ("open","shuttered")}}
(work/"blender-geometry.json").write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
