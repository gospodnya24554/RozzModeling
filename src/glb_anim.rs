//! GLB 2.0 skeletal animation: the bind mesh is stored once and deformed by
//! target-joint translation/rotation channels, not baked into per-frame meshes.
use crate::scene::{Mesh, Vertex, MAX_TRIANGLES, MAX_VERTICES};
use crate::stock_garment::{self, Garment, TexturedTop};
use glam::{Mat4, Quat, Vec3};
use serde_json::{json, Value};
use std::io::{self, BufWriter, Write};

const MAX_JOINTS: usize = 256;
const MAX_KEYS: usize = 4096;
const VERTEX_STRIDE: u32 = 48;
const MAX_BIN_BYTES: u32 = 64 * 1024 * 1024;
const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;
const FLOAT: u32 = 5126;
const UNSIGNED_BYTE: u32 = 5121;
const UNSIGNED_SHORT: u32 = 5123;
const UNSIGNED_INT: u32 = 5125;

#[derive(Clone, Copy, Debug)]
/// Joint indices reference the order of `SkeletonExport::joints`.
/// Nonzero weights must use distinct in-range joints. Weights are normalized
/// on export; indices in zero-weight slots are canonicalized to zero.
pub struct SkinVertex {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct Key {
    pub translation: Vec3,
    pub rotation: Quat,
}

/// A node in the bind skeleton. The transform is relative to the parent;
/// root transforms and the bind mesh use the same world coordinate system.
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub translation: Vec3,
    pub rotation: Quat,
    pub inverse_bind: Mat4,
    pub keys: Vec<Key>,
}

/// One indexed bind mesh with one clip. Keyframes use a shared uniform time
/// base in seconds. Geometry and joint data already use glTF's Y-up metres.
pub struct SkeletonExport<'a> {
    pub mesh: &'a Mesh,
    /// Applied above the rig; keep bind data and keys in actor-local space.
    pub origin: Vec3,
    pub skin: &'a [SkinVertex],
    pub joints: &'a [Joint],
    pub times: &'a [f32],
    pub clip_name: &'a str,
}

/// Neutral bind accompanies these two dense additive targets; weights are NOT
/// baked into that bind. Standard viewers can edit either weight independently.
pub(crate) struct FaceTargets {
    pub(crate) weights: Vec<f32>,
    pub(crate) deltas: Vec<Vec<Vertex>>,
}
fn invalid(why: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

fn oversized() -> io::Error {
    invalid("animated GLB exceeds geometry, keyframe or 32-bit container limits")
}

fn pad(n: u32) -> u32 {
    (4 - n % 4) % 4
}

fn normalized_quat(q: Quat) -> io::Result<Quat> {
    if !q.is_finite() || (q.length_squared() - 1.).abs() > 2e-4 {
        return Err(invalid("joint rotations must be finite unit quaternions"));
    }
    Ok(q.normalize())
}

fn normalized_vertex(s: SkinVertex, count: usize) -> io::Result<SkinVertex> {
    let mut joints = [0; 4];
    let mut exact_weights = [0.; 4];
    for (i, (w, joint)) in s.weights.into_iter().zip(s.joints).enumerate() {
        if !w.is_finite() || w < 0. {
            return Err(invalid("joint weights must be finite and nonnegative"));
        }
        if w > 0. {
            if usize::from(joint) >= count
                || (0..i).any(|p| exact_weights[p] > 0. && joints[p] == joint)
            {
                return Err(invalid(
                    "active skin joint is duplicated or outside the skeleton",
                ));
            }
            joints[i] = joint;
            exact_weights[i] = f64::from(w);
        }
    }
    let sum: f64 = exact_weights.iter().sum();
    if sum == 0. {
        return Err(invalid("each vertex needs a positive skin weight"));
    }
    let weights = exact_weights.map(|w| (w / sum) as f32);
    for (i, w) in weights.iter().enumerate() {
        if *w == 0. {
            joints[i] = 0;
        }
    }
    Ok(SkinVertex { joints, weights })
}

fn affine_inverse_bind(matrix: Mat4) -> io::Result<Mat4> {
    let mut data = matrix.to_cols_array();
    if !matrix.is_finite()
        || data[3].abs() > 1e-5
        || data[7].abs() > 1e-5
        || data[11].abs() > 1e-5
        || (data[15] - 1.).abs() > 1e-5
    {
        return Err(invalid(
            "inverse bind matrices must be finite affine matrices",
        ));
    }
    data[3] = 0.;
    data[7] = 0.;
    data[11] = 0.;
    data[15] = 1.;
    Ok(Mat4::from_cols_array(&data))
}

#[derive(Clone, Copy)]
struct Tracks {
    translation: bool,
    rotation: bool,
}

struct Tree {
    root: usize,
    tracks: Vec<Tracks>,
    children: Vec<Vec<usize>>,
    inverse_bind: Vec<Mat4>,
}

#[derive(Clone, Copy, PartialEq)]
enum Schedule {
    Uniform,
    Authored,
}
fn skeleton(data: &SkeletonExport<'_>, schedule: Schedule) -> io::Result<Tree> {
    let n = data.joints.len();
    let frames = data.times.len();
    if n == 0 || n > MAX_JOINTS || !(2..=MAX_KEYS).contains(&frames) {
        return Err(oversized());
    }
    if !data.origin.is_finite() {
        return Err(invalid("nonfinite character placement"));
    }
    if data.clip_name.is_empty() || data.clip_name.len() > 255 {
        return Err(invalid("expected a named animation clip, up to 255 bytes"));
    }
    let first = f64::from(data.times[0]);
    let last = f64::from(data.times[frames - 1]);
    let step = (last - first) / (frames - 1) as f64;
    if !first.is_finite() || !last.is_finite() || first < 0. || step <= 0. {
        return Err(invalid(
            "animation times must increase from a finite nonnegative value",
        ));
    }
    for (i, ts) in data.times.iter().copied().enumerate() {
        let expected = first + i as f64 * step;
        let tolerance = (expected.abs() * 3. * f64::from(f32::EPSILON)).max(step * 1e-5);
        if !ts.is_finite()
            || (i != 0 && ts <= data.times[i - 1])
            || (schedule == Schedule::Uniform && (f64::from(ts) - expected).abs() > tolerance)
        {
            return Err(invalid(match schedule {
                Schedule::Uniform => "animation timestamps must be finite, increasing and uniform",
                Schedule::Authored => {
                    "authored animation timestamps must be finite and strictly increasing"
                }
            }));
        }
    }
    let mut children = vec![Vec::new(); n];
    let mut root = None;
    let mut rotations = Vec::with_capacity(n);
    let mut tracks = Vec::with_capacity(n);
    let mut inverse_bind = Vec::with_capacity(n);
    for (i, joint) in data.joints.iter().enumerate() {
        match joint.parent {
            Some(parent) if parent < n && parent != i => children[parent].push(i),
            Some(_) => {
                return Err(invalid(
                    "joint parent is outside the skeleton or references itself",
                ))
            }
            None if root.is_none() => root = Some(i),
            None => return Err(invalid("skin skeleton must have exactly one root")),
        }
        if joint.name.is_empty() || joint.name.len() > 255 || !joint.translation.is_finite() {
            return Err(invalid("joint name or bind translation is invalid"));
        }
        if joint.keys.len() != frames {
            return Err(invalid(
                "joint key count must match the shared animation time accessor",
            ));
        }
        rotations.push(normalized_quat(joint.rotation)?);
        inverse_bind.push(affine_inverse_bind(joint.inverse_bind)?);
        // A channel is redundant only if *every* key equals the node's
        // bind transform. A constant non-bind offset still needs a track.
        let mut animated = Tracks {
            translation: false,
            rotation: false,
        };
        for key in &joint.keys {
            if !key.translation.is_finite() {
                return Err(invalid("animation translations must be finite"));
            }
            normalized_quat(key.rotation)?;
            animated.translation |= key.translation != joint.translation;
            animated.rotation |= key.rotation != joint.rotation && key.rotation != -joint.rotation;
        }
        tracks.push(animated);
    }
    let root = root.ok_or_else(|| invalid("skin skeleton has no root"))?;
    // glTF requires at least one channel, even in a static hold clip.
    if !tracks.iter().any(|t| t.translation || t.rotation) {
        tracks[root].translation = true;
    }
    let identity = Mat4::IDENTITY.to_cols_array();
    let mut stack = vec![(root, Mat4::IDENTITY)];
    let mut visited = 0;
    while let Some((i, parent)) = stack.pop() {
        let joint = &data.joints[i];
        let world = parent * Mat4::from_rotation_translation(rotations[i], joint.translation);
        let rebound = (world * inverse_bind[i]).to_cols_array();
        let translation_tolerance =
            3e-4 + world.w_axis.truncate().abs().max_element() * (16. * f32::EPSILON);
        if !world.is_finite()
            || rebound
                .into_iter()
                .zip(identity)
                .enumerate()
                .any(|(k, (a, b))| {
                    !a.is_finite()
                        || (a - b).abs()
                            > if (12..15).contains(&k) {
                                translation_tolerance
                            } else {
                                3e-4
                            }
                })
        {
            return Err(invalid(
                "inverse bind matrix does not undo its global bind pose",
            ));
        }
        visited += 1;
        stack.extend(children[i].iter().map(|&child| (child, world)));
    }
    if visited != n {
        return Err(invalid(
            "joint hierarchy is cyclic or detached from its root",
        ));
    }
    Ok(Tree {
        root,
        tracks,
        children,
        inverse_bind,
    })
}

struct Geometry {
    lower: Vec3,
    upper: Vec3,
    short_indices: bool,
}

fn geometry(data: &SkeletonExport<'_>) -> io::Result<Geometry> {
    let mesh = data.mesh;
    let nv = mesh.vertices.len();
    let ni = mesh.indices.len();
    if nv > MAX_VERTICES || ni / 3 > MAX_TRIANGLES {
        return Err(oversized());
    }
    if nv < 3 || ni == 0 || !ni.is_multiple_of(3) || data.skin.len() != nv {
        return Err(invalid(
            "expected complete indexed triangles and one skin record per vertex",
        ));
    }
    let mat = &mesh.material;
    if !mat
        .base_color
        .to_array()
        .into_iter()
        .chain([mat.roughness, mat.metallic])
        .all(|v| (0.0..=1.0).contains(&v))
    {
        return Err(invalid("PBR factors must be finite and in [0, 1]"));
    }
    let mut lower = Vec3::splat(f32::INFINITY);
    let mut upper = Vec3::splat(f32::NEG_INFINITY);
    for (v, &skin) in mesh.vertices.iter().zip(data.skin) {
        if !v.position.is_finite() || !v.normal.is_normalized() {
            return Err(invalid("expected finite positions and unit normals"));
        }
        lower = lower.min(v.position);
        upper = upper.max(v.position);
        normalized_vertex(skin, data.joints.len())?;
    }
    let mut max = 0;
    for f in mesh.indices.as_chunks::<3>().0 {
        max = max.max(f[0]).max(f[1]).max(f[2]);
        if max as usize >= nv {
            return Err(invalid("triangle index outside vertex array"));
        }
        let [a, b, c] = f.map(|i| mesh.vertices[i as usize].position);
        let face = (b - a).cross(c - a);
        if !face.is_finite() || face == Vec3::ZERO {
            return Err(invalid("degenerate or invalid triangle"));
        }
    }
    Ok(Geometry {
        lower,
        upper,
        short_indices: max < u32::from(u16::MAX),
    })
}

#[derive(Default)]
struct Layout {
    bytes: u32,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Layout {
    fn view(
        &mut self,
        count: usize,
        byte_width: u32,
        target: Option<u32>,
        stride: bool,
    ) -> io::Result<usize> {
        let length = u32::try_from(count)
            .ok()
            .and_then(|v| v.checked_mul(byte_width))
            .ok_or_else(oversized)?;
        let mut view = json!({"buffer":0, "byteOffset":self.bytes, "byteLength":length});
        let end = self.bytes.checked_add(length).ok_or_else(oversized)?;
        self.bytes = end
            .checked_add(pad(end))
            .filter(|&v| v <= MAX_BIN_BYTES)
            .ok_or_else(oversized)?;
        if let Some(target) = target {
            view["target"] = json!(target);
        }
        if stride {
            view["byteStride"] = json!(byte_width);
        }
        let id = self.views.len();
        self.views.push(view);
        Ok(id)
    }

    fn accessor(
        &mut self,
        view: usize,
        offset: usize,
        count: usize,
        component: u32,
        ty: &str,
    ) -> usize {
        let mut acc =
            json!({"bufferView":view, "componentType":component, "count":count, "type":ty});
        if offset != 0 {
            acc["byteOffset"] = json!(offset);
        }
        let id = self.accessors.len();
        self.accessors.push(acc);
        id
    }
}

struct StockTop<'a> {
    canonical: Garment<'static>,
    texture: Option<TexturedTop<'a>>,
}

impl StockTop<'_> {
    fn vertex_count(&self) -> usize {
        if self.texture.is_some() {
            stock_garment::TEXTURED_VERTICES
        } else {
            stock_garment::VERTICES
        }
    }
}

fn document(
    data: &SkeletonExport<'_>,
    tree: &Tree,
    geo: &Geometry,
    top: Option<&StockTop<'_>>,
    face: Option<&FaceTargets>,
) -> io::Result<(Vec<u8>, u32)> {
    let mut layout = Layout::default();
    let mesh = data.mesh;
    let nv = mesh.vertices.len();
    let ni = mesh.indices.len();
    let nj = data.joints.len();
    let frames = data.times.len();
    let vertex_view = layout.view(nv, VERTEX_STRIDE, Some(ARRAY_BUFFER), true)?;
    let pos = layout.accessor(vertex_view, 0, nv, FLOAT, "VEC3");
    layout.accessors[pos]["min"] = json!(geo.lower.to_array());
    layout.accessors[pos]["max"] = json!(geo.upper.to_array());
    let nor = layout.accessor(vertex_view, 12, nv, FLOAT, "VEC3");
    let jid = layout.accessor(vertex_view, 24, nv, UNSIGNED_SHORT, "VEC4");
    let weights = layout.accessor(vertex_view, 32, nv, FLOAT, "VEC4");
    let iwidth = if geo.short_indices { 2 } else { 4 };
    let iview = layout.view(ni, iwidth, Some(ELEMENT_ARRAY_BUFFER), false)?;
    let index = layout.accessor(
        iview,
        0,
        ni,
        if geo.short_indices {
            UNSIGNED_SHORT
        } else {
            UNSIGNED_INT
        },
        "SCALAR",
    );
    let bind_view = layout.view(nj, 64, None, false)?;
    let bind = layout.accessor(bind_view, 0, nj, FLOAT, "MAT4");
    let time_view = layout.view(frames, 4, None, false)?;
    let time = layout.accessor(time_view, 0, frames, FLOAT, "SCALAR");
    layout.accessors[time]["min"] = json!([data.times[0]]);
    layout.accessors[time]["max"] = json!([data.times[frames - 1]]);

    let mut samplers = Vec::with_capacity(2 * nj);
    let mut channels = Vec::with_capacity(2 * nj);
    let mut nodes = vec![json!({"mesh":0,"skin":0,"name":"Character"})];
    for (i, joint) in data.joints.iter().enumerate() {
        let mut node = json!({
            "name":joint.name,
            "translation":joint.translation.to_array(),
            "rotation":joint.rotation.normalize().to_array()
        });
        if !tree.children[i].is_empty() {
            node["children"] = json!(tree.children[i]
                .iter()
                .map(|&child| child + 1)
                .collect::<Vec<_>>());
        }
        nodes.push(node);

        let tracks = tree.tracks[i];
        for (enabled, width, shape, path) in [
            (tracks.translation, 12, "VEC3", "translation"),
            (tracks.rotation, 16, "VEC4", "rotation"),
        ] {
            if !enabled {
                continue;
            }
            let view = layout.view(frames, width, None, false)?;
            let output = layout.accessor(view, 0, frames, FLOAT, shape);
            let sampler = samplers.len();
            samplers.push(json!({"input":time,"output":output,"interpolation":"LINEAR"}));
            channels.push(json!({"sampler":sampler,"target":{"node":i+1,"path":path}}));
        }
    }
    // A world translation must not be baked into high-resolution vertices:
    // large offsets can collapse neighbouring points to the same f32.
    let skeleton_root = if data.origin == Vec3::ZERO {
        tree.root + 1
    } else {
        let id = nodes.len();
        nodes.push(
            json!({"name":"Character placement","translation":data.origin.to_array(),
            "rotation":Quat::IDENTITY.to_array(),"children":[tree.root+1]}),
        );
        id
    };
    // Append *after* the legacy views/accessors; all old byte offsets and
    // channel IDs remain exactly where the ordinary writer put them.
    let top_primitive = top.map(|top| top_primitive(&mut layout, top)).transpose()?;
    let mut target_attrs = Vec::new();
    let mut colors = None;
    if let Some(rgb) = &mesh.vertex_rgb {
        if rgb.len() != nv || rgb.iter().any(|&v| !crate::scene::packed_rgb::valid(v)) {
            return Err(invalid("invalid bind RGB"));
        }
        let view = layout.view(nv, 12, Some(ARRAY_BUFFER), false)?;
        colors = Some(layout.accessor(view, 0, nv, FLOAT, "VEC3"));
    }
    if let Some(face) = face {
        if !matches!(face.weights.len(), 2 | 4) || face.deltas.len() != face.weights.len() {
            return Err(invalid("invalid number of expression targets"));
        }
        for (weight, rows) in face.weights.iter().zip(&face.deltas) {
            if !(0. ..=1.).contains(weight) || rows.len() != nv {
                return Err(invalid("invalid facial target weights or vertex count"));
            }
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for row in rows {
                if !row.position.is_finite() || !row.normal.is_finite() {
                    return Err(invalid("nonfinite facial target delta"));
                }
                min = min.min(row.position);
                max = max.max(row.position);
            }
            let view = layout.view(nv, 24, Some(ARRAY_BUFFER), true)?;
            let pos = layout.accessor(view, 0, nv, FLOAT, "VEC3");
            layout.accessors[pos]["min"] = json!(min.to_array());
            layout.accessors[pos]["max"] = json!(max.to_array());
            let norm = layout.accessor(view, 12, nv, FLOAT, "VEC3");
            target_attrs.push(json!({"POSITION":pos,"NORMAL":norm}));
        }
    }
    let material = &mesh.material;
    let mut doc = json!({
        "asset":{"version":"2.0","generator":"RozzModeling"},
        "scene":0,
        "scenes":[{"nodes":[0,skeleton_root]}],
        "nodes":nodes,
        "skins":[{"name":"Character skin","skeleton":skeleton_root,"joints":(1..=nj).collect::<Vec<_>>(),"inverseBindMatrices":bind}],
        "animations":[{"name":data.clip_name,"samplers":samplers,"channels":channels}],
        "meshes":[{"name":"Character bind mesh","primitives":[{"mode":4,"material":0,"indices":index,
            "attributes":{"POSITION":pos,"NORMAL":nor,"JOINTS_0":jid,"WEIGHTS_0":weights}}]}],
        "materials":[{"pbrMetallicRoughness":{
            "baseColorFactor":material.base_color.extend(1.).to_array(),
            "metallicFactor":material.metallic, "roughnessFactor":material.roughness
        }}],
        "accessors":layout.accessors,
        "bufferViews":layout.views,
        "buffers":[{"byteLength":layout.bytes}]
    });
    if let Some(face) = face {
        let mesh = &mut doc["meshes"][0];
        mesh["extras"] =
            json!({"targetNames":&["Smile","BrowRaise","Frown","Squint"][..face.weights.len()]});
        mesh["weights"] = json!(face.weights);
        mesh["primitives"][0]["targets"] = json!(target_attrs);
    }
    if let Some(color) = colors {
        doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = json!(color);
    }
    if let Some((primitive, texture)) = top_primitive {
        doc["meshes"][0]["primitives"]
            .as_array_mut()
            .ok_or_else(|| invalid("expected character primitives"))?
            .push(primitive);
        let mut material = json!({
            "name":"Stock athletic top",
            "alphaMode":"OPAQUE",
            "pbrMetallicRoughness":{
                "baseColorFactor":[0.055,0.19,0.26,1.0],
                "metallicFactor":0.0,
                "roughnessFactor":0.88
            }
        });
        if let Some(TopImage { view, tint }) = texture {
            material["pbrMetallicRoughness"]["baseColorFactor"] = json!(tint.extend(1.).to_array());
            material["pbrMetallicRoughness"]["baseColorTexture"] = json!({"index":0,"texCoord":0});
            doc["images"] = json!([{"bufferView":view,"mimeType":"image/png"}]);
            doc["samplers"] =
                json!([{"minFilter":9728,"magFilter":9728,"wrapS":10497,"wrapT":10497}]);
            doc["textures"] = json!([{"source":0,"sampler":0}]);
        }
        doc["materials"]
            .as_array_mut()
            .ok_or_else(|| invalid("expected character material"))?
            .push(material);
    }
    let bytes = serde_json::to_vec(&doc)?;
    Ok((bytes, layout.bytes))
}

struct TopImage {
    view: usize,
    tint: Vec3,
}

fn top_primitive(layout: &mut Layout, top: &StockTop<'_>) -> io::Result<(Value, Option<TopImage>)> {
    let nv = top.vertex_count();
    let ni = stock_garment::TRIANGLES * 3;
    let view = layout.view(
        nv,
        stock_garment::VERTEX_STRIDE as u32,
        Some(ARRAY_BUFFER),
        true,
    )?;
    let pos = layout.accessor(view, 0, nv, FLOAT, "VEC3");
    let bounds = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    let extend = |(lo, hi): (Vec3, Vec3), v: stock_garment::GarmentVertex| {
        let p = Vec3::from_array(v.position);
        (lo.min(p), hi.max(p))
    };
    let (lo, hi) = if let Some(texture) = &top.texture {
        texture.vertices().fold(bounds, extend)
    } else {
        top.canonical.vertices().fold(bounds, extend)
    };
    layout.accessors[pos]["min"] = json!(lo.to_array());
    layout.accessors[pos]["max"] = json!(hi.to_array());
    let normal = layout.accessor(view, 12, nv, FLOAT, "VEC3");
    let joint = layout.accessor(view, 24, nv, UNSIGNED_BYTE, "VEC4");
    let weight = layout.accessor(view, 28, nv, FLOAT, "VEC4");
    let index_view = layout.view(ni, 2, Some(ELEMENT_ARRAY_BUFFER), false)?;
    let index = layout.accessor(index_view, 0, ni, UNSIGNED_SHORT, "SCALAR");
    let mut primitive = json!({"mode":4,"material":1,"indices":index,"attributes":{
        "POSITION":pos,"NORMAL":normal,"JOINTS_0":joint,"WEIGHTS_0":weight
    }});
    let image = if let Some(texture) = &top.texture {
        let uv_view = layout.view(nv, 8, Some(ARRAY_BUFFER), false)?;
        let uv = layout.accessor(uv_view, 0, nv, FLOAT, "VEC2");
        primitive["attributes"]["TEXCOORD_0"] = json!(uv);
        Some(TopImage {
            view: layout.view(texture.png().len(), 1, None, false)?,
            tint: texture.tint(),
        })
    } else {
        None
    };
    Ok((primitive, image))
}

fn floats<const N: usize>(out: &mut impl Write, data: [f32; N]) -> io::Result<()> {
    for v in data {
        out.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

struct Packed<'a> {
    tree: Tree,
    short_indices: bool,
    json: Vec<u8>,
    json_padded: u32,
    total: u32,
    bin_len: u32,
    top: Option<StockTop<'a>>,
    face: Option<&'a FaceTargets>,
}

/// Writes the indexed bind pose, vertex influences and skeletal clip to a
/// non-seekable or file stream. Validate first; never clone the geometry.
pub fn write_glb(data: &SkeletonExport<'_>, out: impl Write) -> io::Result<()> {
    stream(data, prepare(data, None)?, out)
}

pub(crate) fn write_face_glb(
    data: &SkeletonExport<'_>,
    targets: Option<&FaceTargets>,
    authored_keys: bool,
    out: impl Write,
) -> io::Result<()> {
    if authored_keys {
        return stream(
            data,
            prepare_extended(data, None, targets, Schedule::Authored)?,
            out,
        );
    }
    match targets {
        Some(face) => stream(
            data,
            prepare_extended(data, None, Some(face), Schedule::Uniform)?,
            out,
        ),
        None => write_glb(data, out),
    }
}
fn prepare<'a>(data: &SkeletonExport<'_>, top: Option<StockTop<'a>>) -> io::Result<Packed<'a>> {
    prepare_extended(data, top, None, Schedule::Uniform)
}
fn prepare_extended<'a>(
    data: &SkeletonExport<'_>,
    top: Option<StockTop<'a>>,
    face: Option<&'a FaceTargets>,
    schedule: Schedule,
) -> io::Result<Packed<'a>> {
    if data.mesh.paint.is_some()
        || data.mesh.normal_paint.is_some()
        || data.mesh.metallic_roughness.is_some()
    {
        return Err(invalid("textured skeletal export is unsupported"));
    }
    if let Some(top) = &top {
        if data.joints.len() != stock_garment::JOINTS || data.origin != Vec3::ZERO {
            return Err(invalid("stock top requires the original skin and origin"));
        }
        if data
            .mesh
            .vertices
            .len()
            .checked_add(top.vertex_count())
            .is_none_or(|v| v > MAX_VERTICES)
            || (data.mesh.indices.len() / 3)
                .checked_add(stock_garment::TRIANGLES)
                .is_none_or(|n| n > MAX_TRIANGLES)
        {
            return Err(oversized());
        }
    }
    let tree = skeleton(data, schedule)?;
    let geo = geometry(data)?;
    let (json, bin_len) = document(data, &tree, &geo, top.as_ref(), face)?;
    let json_len = u32::try_from(json.len()).map_err(|_| oversized())?;
    let json_padded = json_len.checked_add(pad(json_len)).ok_or_else(oversized)?;
    let total = json_padded
        .checked_add(bin_len)
        .and_then(|n| n.checked_add(28))
        .ok_or_else(oversized)?;
    Ok(Packed {
        tree,
        short_indices: geo.short_indices,
        json,
        json_padded,
        total,
        bin_len,
        top,
        face,
    })
}

fn stream(data: &SkeletonExport<'_>, packed: Packed<'_>, out: impl Write) -> io::Result<()> {
    let Packed {
        tree,
        short_indices,
        json,
        json_padded,
        total,
        bin_len,
        top,
        face,
    } = packed;
    let mut out = BufWriter::new(out);
    out.write_all(b"glTF")?;
    out.write_all(&2u32.to_le_bytes())?;
    out.write_all(&total.to_le_bytes())?;
    out.write_all(&json_padded.to_le_bytes())?;
    out.write_all(b"JSON")?;
    out.write_all(&json)?;
    out.write_all(&b"   "[..json_padded as usize - json.len()])?;
    out.write_all(&bin_len.to_le_bytes())?;
    out.write_all(b"BIN\0")?;
    for (vertex, &skin) in data.mesh.vertices.iter().zip(data.skin) {
        let skin = normalized_vertex(skin, data.joints.len())?;
        floats(&mut out, vertex.position.to_array())?;
        floats(&mut out, vertex.normal.to_array())?;
        for i in skin.joints {
            out.write_all(&i.to_le_bytes())?;
        }
        floats(&mut out, skin.weights)?;
    }
    if short_indices {
        for &index in &data.mesh.indices {
            out.write_all(&(index as u16).to_le_bytes())?;
        }
        out.write_all(&[0; 3][..pad(data.mesh.indices.len() as u32 * 2) as usize])?;
    } else {
        for &index in &data.mesh.indices {
            out.write_all(&index.to_le_bytes())?;
        }
    }
    for matrix in tree.inverse_bind {
        floats(&mut out, matrix.to_cols_array())?;
    }
    for &time in data.times {
        out.write_all(&time.to_le_bytes())?;
    }
    for (joint, tracks) in data.joints.iter().zip(tree.tracks) {
        if tracks.translation {
            for key in &joint.keys {
                floats(&mut out, key.translation.to_array())?;
            }
        }
        if !tracks.rotation {
            continue;
        }
        let mut previous = joint.rotation.normalize();
        for key in &joint.keys {
            let mut q = key.rotation.normalize();
            if previous.dot(q) < 0. {
                q = -q;
            }
            floats(&mut out, q.to_array())?;
            previous = q;
        }
    }
    if let Some(top) = top {
        if let Some(texture) = top.texture {
            // Write the canonical rows and their exact seam repeats without
            // rebuilding any vertices or copying the borrowed authored PNG.
            for row in texture.vertex_rows() {
                out.write_all(row)?;
            }
            out.write_all(texture.triangle_bytes())?;
            out.write_all(texture.uv_bytes())?;
            let png = texture.png();
            out.write_all(png)?;
            out.write_all(&[0; 3][..pad(png.len() as u32) as usize])?;
        } else {
            // Preserve all raw influence bits; no body f64 normalization.
            out.write_all(top.canonical.vertex_bytes_le())?;
            out.write_all(top.canonical.triangle_bytes_le())?;
        }
    }
    if let Some(rgb) = &data.mesh.vertex_rgb {
        for row in rgb.iter() {
            floats(&mut out, row.to_array())?;
        }
    }
    if let Some(face) = face {
        for rows in &face.deltas {
            for row in rows {
                floats(&mut out, row.position.to_array())?;
                floats(&mut out, row.normal.to_array())?;
            }
        }
    }
    out.flush()
}

const _: () = assert!(
    (stock_garment::VERTICES * stock_garment::VERTEX_STRIDE).is_multiple_of(4)
        && (stock_garment::TEXTURED_VERTICES * stock_garment::VERTEX_STRIDE).is_multiple_of(4)
        && stock_garment::TEXTURED_VERTICES < u16::MAX as usize
        && (stock_garment::TRIANGLES * 6).is_multiple_of(4)
);

/// A stock garment document with its complete verified layout. It owns the
/// ordinary sampled arrays and borrows the immutable body and optional PNG.
pub(crate) struct PreparedStockTop<'a> {
    mesh: &'a Mesh,
    skin: Vec<SkinVertex>,
    joints: Vec<Joint>,
    times: Vec<f32>,
    clip_name: &'static str,
    packed: Packed<'a>,
}

impl<'a> PreparedStockTop<'a> {
    pub(crate) fn new(
        mesh: &'a Mesh,
        skin: Vec<SkinVertex>,
        joints: Vec<Joint>,
        times: Vec<f32>,
        clip_name: &'static str,
        top: Garment<'static>,
    ) -> io::Result<Self> {
        Self::with_top(
            mesh,
            skin,
            joints,
            times,
            clip_name,
            StockTop {
                canonical: top,
                texture: None,
            },
        )
    }

    pub(crate) fn new_textured(
        mesh: &'a Mesh,
        skin: Vec<SkinVertex>,
        joints: Vec<Joint>,
        times: Vec<f32>,
        clip_name: &'static str,
        top: Garment<'static>,
        texture: TexturedTop<'a>,
    ) -> io::Result<Self> {
        Self::with_top(
            mesh,
            skin,
            joints,
            times,
            clip_name,
            StockTop {
                canonical: top,
                texture: Some(texture),
            },
        )
    }

    fn with_top(
        mesh: &'a Mesh,
        skin: Vec<SkinVertex>,
        joints: Vec<Joint>,
        times: Vec<f32>,
        clip_name: &'static str,
        top: StockTop<'a>,
    ) -> io::Result<Self> {
        let expected = match clip_name {
            "Walk" => (70, 1.14),
            "Run" => (47, 0.76),
            _ => return Err(invalid("stock top is limited to Walk or Run")),
        };
        if times.len() != expected.0
            || times.last() != Some(&expected.1)
            || times.first() != Some(&0.)
        {
            return Err(invalid(
                "stock top requires the authored 60 fps sample schedule",
            ));
        }
        let packed = prepare(
            &SkeletonExport {
                mesh,
                origin: Vec3::ZERO,
                skin: &skin,
                joints: &joints,
                times: &times,
                clip_name,
            },
            Some(top),
        )?;
        Ok(Self {
            mesh,
            skin,
            joints,
            times,
            clip_name,
            packed,
        })
    }

    pub(crate) fn write(self, out: impl Write) -> io::Result<()> {
        let Self {
            mesh,
            skin,
            joints,
            times,
            clip_name,
            packed,
        } = self;
        stream(
            &SkeletonExport {
                mesh,
                origin: Vec3::ZERO,
                skin: &skin,
                joints: &joints,
                times: &times,
                clip_name,
            },
            packed,
            out,
        )
    }
}

#[cfg(test)]
#[path = "glb_anim_tests.rs"]
mod tests;
