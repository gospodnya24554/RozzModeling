"""Blender-only actual import/normal/projective check and opaque Cycles control."""
import hashlib
import json
import math
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("fixture verification requires Python assertions; omit -O")

import bpy
from mathutils import Matrix,Vector

manifest=Path(sys.argv[sys.argv.index("--")+1]).resolve()
work=manifest.parent
m=json.loads(manifest.read_bytes())
assert m["schema"]=="rozz-open-sea-opaque-specular-v1"
assert m["profile"]=="opaque_core_metallic_roughness_not_water"
assert bpy.app.build_options.cycles and bpy.app.debug_value!=100
assert m["unit"]=="metre" and m["native_up"]=="+Y"
R=Matrix(m["native_to_blender_rows"])
assert R==Matrix(((1,0,0),(0,0,-1),(0,1,0))) and abs(R.determinant()-1)<1e-8
film=m["film"]
w,h=film["pixels"]
assert (w,h,film["pixel_aspect"],film["first_pixel"])==(160,96,1,"top-left") and film["linear_rgb_exr"] is True
c=m["camera"]
light=m["light"]
assert light["world_is_black"] is True and light["absolute_units_not_equated"] is True
sun_dir=(R@Vector(light["toward_sun_native_unit"])).normalized()


def setup(src):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    s=bpy.context.scene
    s.unit_settings.system="METRIC"
    s.unit_settings.scale_length=1.
    result=bpy.ops.import_scene.gltf(filepath=str(src))
    assert result=={"FINISHED"}
    mesh,=s.objects
    assert mesh.type=="MESH"
    assert len(mesh.data.vertices)==6561 and len(mesh.data.polygons)==12800
    assert all(len(p.loop_indices)==3 for p in mesh.data.polygons)
    material,=mesh.data.materials
    surface,=[n for n in material.node_tree.nodes if n.bl_idname=="ShaderNodeBsdfPrincipled"]
    assert abs(surface.inputs["Metallic"].default_value-1.)<1e-6
    assert abs(surface.inputs["Roughness"].default_value-.09)<1e-6
    assert all(abs(a-b)<1e-6 for a,b in zip(surface.inputs["Base Color"].default_value,[.85,.85,.85,1.],strict=True))
    assert not any(surface.inputs[k].is_linked for k in ("Metallic","Roughness","Base Color","Normal"))
    assert surface.inputs["Transmission Weight"].default_value==0.

    s.render.engine="CYCLES"
    s.cycles.device="CPU"
    s.cycles.use_adaptive_sampling=s.cycles.use_denoising=False
    s.cycles.samples=m["samples"]
    s.cycles.seed=m["seed"]
    s.cycles.max_bounces=4
    s.render.threads_mode="FIXED"
    s.render.threads=1
    s.render.resolution_x=w
    s.render.resolution_y=h
    s.render.resolution_percentage=100
    s.render.pixel_aspect_x=s.render.pixel_aspect_y=1.
    s.render.film_transparent=False
    s.render.use_compositing=s.render.use_sequencer=False
    s.render.image_settings.file_format="OPEN_EXR"
    s.render.image_settings.color_mode="RGB"
    s.render.image_settings.color_depth="32"
    s.render.image_settings.exr_codec="ZIP"
    s.view_settings.view_transform="Standard"
    s.view_settings.look="None"
    s.view_settings.exposure=0.
    s.view_settings.gamma=1.
    world=bpy.data.worlds.new("Black world")
    world.use_nodes=True
    nodes=world.node_tree.nodes
    nodes.clear()
    bg=nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value=(0,0,0,1)
    bg.inputs["Strength"].default_value=0.
    out=nodes.new("ShaderNodeOutputWorld")
    world.node_tree.links.new(bg.outputs["Background"],out.inputs["Surface"])
    s.world=world

    eye,target=(R@Vector(c[k]) for k in ("eye","target"))
    f=(target-eye).normalized()
    r=f.cross(R@Vector((0,1,0))).normalized()
    up=r.cross(f)
    camera_data=bpy.data.cameras.new("Opaque control pinhole")
    camera_data.type="PERSP"
    camera_data.sensor_fit="VERTICAL"
    camera_data.sensor_height=24.
    camera_data.lens=24./(2*math.tan(math.radians(c["fov_y_deg"])*.5))
    camera_data.shift_x=camera_data.shift_y=0.
    camera_data.clip_start,camera_data.clip_end=.05,220.
    camera_data.dof.use_dof=False
    camera=bpy.data.objects.new(camera_data.name,camera_data)
    s.collection.objects.link(camera)
    pose=Matrix((r,up,-f)).transposed().to_4x4()
    pose.translation=eye
    camera.matrix_world=pose
    s.camera=camera

    sun_data=bpy.data.lights.new("Finite sun",type="SUN")
    assert "diameter" in sun_data.bl_rna.properties["angle"].description.lower()
    sun_data.angle=math.radians(2*light["angular_radius_deg"])
    sun_data.energy=light["cycles_energy"]
    sun_data.color=light["linear_color"]
    sun=bpy.data.objects.new(sun_data.name,sun_data)
    s.collection.objects.link(sun)
    sun.rotation_euler=(-sun_dir).to_track_quat("-Z","Y").to_euler()
    bpy.context.view_layer.update()
    emitted=(sun.matrix_world.to_3x3()@Vector((0,0,-1))).normalized()
    assert (emitted+sun_dir).length<1e-6
    return s,mesh,camera,sun


def weights(at,points):
    a,b,c=points
    u,v,w=b-a,c-a,at-a
    uu,uv,vv,wu,wv=u.dot(u),u.dot(v),v.dot(v),w.dot(u),w.dot(v)
    inv=1./(uu*vv-uv*uv)
    x=(vv*wu-uv*wv)*inv
    y=(uu*wv-uv*wu)*inv
    assert min(1-x-y,x,y)>-1e-5
    return 1-x-y,x,y


def actual_optic_centre(scene,mesh,camera,tag,limit):
    graph=bpy.context.evaluated_depsgraph_get()
    proj=camera.calc_matrix_camera(graph,x=w,y=h,scale_x=1,scale_y=1)
    inverse=proj.inverted()
    origin=camera.matrix_world.translation
    def ray(x,y):
        ndc=Vector((2*x/w-1,1-2*y/h,-1,1))
        p=inverse@ndc
        return (camera.matrix_world.to_3x3()@(p.to_3d()/p.w)).normalized()
    corners=[ray(x,y) for x,y in ((0,0),(w,0),(0,h),(w,h))]
    y_spans=(min(v.z for v in corners),max(v.z for v in corners))
    assert all(abs(a-b)<1e-5 for a,b in zip(y_spans,m["bounds"]["camera_ray_y_bounds"],strict=True))
    assert max(v.z for v in corners)<-.04 and sun_dir.z>.1

    def inspect(x,y):
        d=ray(x+.5,y+.5)
        hit,at,_,index,obj,_=scene.ray_cast(graph,origin,d)
        assert hit and obj.name==mesh.name and index>=0
        face=mesh.data.polygons[index]
        points=[mesh.matrix_world@mesh.data.vertices[i].co for i in face.vertices]
        geo=(points[1]-points[0]).cross(points[2]-points[0]).normalized()
        weights_here=weights(at,points)
        matrix=mesh.matrix_world.to_3x3().inverted().transposed()
        vals=[matrix@mesh.data.corner_normals[i].vector for i in face.loop_indices]
        n=sum((q*v for q,v in zip(weights_here,vals,strict=True)),Vector()).normalized()
        assert min(-d.dot(geo),-d.dot(n),n.dot(sun_dir),geo.dot(sun_dir))>.035
        reflect=(d-2*d.dot(n)*n).normalized()
        assert reflect.dot(geo)>.025
        for outgoing in (reflect,sun_dir):
            blocked,*_=scene.ray_cast(graph,at+geo*2e-5,outgoing)
            assert not blocked
        return math.degrees(math.atan2(reflect.cross(sun_dir).length,reflect.dot(sun_dir)))

    result={}
    for label,tests in sorted(limit.items()):
        values=[]
        for p in tests:
            a=inspect(*p["xy"])
            lo,hi=p[tag+"_angle_deg"]
            assert lo-.002<a<hi+.002,(tag,label,p["xy"],a,lo,hi)
            assert (a<1. if label==tag+"_only" else a>4.),(tag,label,a)
            values.append(a)
        result[label]=values
    return {"centre_angle_deg":result,"corner_world_up_spans":y_spans}


def execute(tag,case):
    src=work/case["binary"]
    assert hashlib.sha256(src.read_bytes()).hexdigest()==case["binary_sha256"]
    s,mesh,cam,sun=setup(src)
    check=actual_optic_centre(s,mesh,cam,tag,m["controls"])
    check.update({"blender":bpy.app.version_string,"vertices":len(mesh.data.vertices),
                  "triangles":len(mesh.data.polygons),"device":s.cycles.device,
                  "threads":s.render.threads,"samples":s.cycles.samples,
                  "sun_full_diameter_deg":math.degrees(sun.data.angle)})
    s.render.filepath=str(work/f"cycles-{tag}.exr")
    bpy.ops.render.render(write_still=True)
    assert Path(s.render.filepath).is_file()
    return check


proof={k:execute(k,m["cases"][k]) for k in ("wave","flat")}
(work/"blender-geometry.json").write_text(json.dumps(proof,sort_keys=True,indent=2)+"\n")
