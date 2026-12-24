//! Test-only R128 exact-key oracle. No new editor, render route, or runtime flag.
use super::super::super::{playback::first_view, profile::playback_cache::PreparedClip};
use super::*;
use crate::{render::Renderer, scene::Generated};
use serde_json::json;
use std::io::{BufWriter, Write};

const DIMS: (u32, u32) = (320, 240);

fn words(path: &Path, values: impl Iterator<Item = u32>) {
    let mut stream = BufWriter::new(fs::File::create_new(path).unwrap());
    for word in values {
        stream.write_all(&word.to_le_bytes()).unwrap();
    }
    stream.flush().unwrap();
}

#[test]
#[ignore = "uses the separately archived Bo R2 and a fresh exact-key proof directory"]
fn laboratory_r129_frozen_actor_key12() {
    let source =
        PathBuf::from(std::env::var_os("ROZZ_R129_FROZEN_ACTOR").expect("R128 actor project"));
    let dest = PathBuf::from(std::env::var_os("ROZZ_R129_FROZEN_OUT").expect("fresh directory"));
    fs::create_dir(&dest).unwrap();
    let bytes = fs::read(&source).unwrap();
    let parsed = split(&bytes).unwrap();
    assert!(parsed.pose.is_none());
    let (b, translation) = (parsed.asset, parsed.translation);
    let (clip, layout) = PreparedClip::from_glb(b, "Walk").unwrap();
    assert_eq!(clip.keys(), 48);
    assert_eq!(clip.time(12), 0.3012765944004059);
    assert_eq!(clip.joints(), 163);
    assert_eq!((clip.vertices(), clip.triangles()), (25_381, 48_789));
    assert_eq!(layout.mesh_root_order.len(), 40);
    let mut scratch = clip.scratch();
    let unplaced_first = clip.pose(clip.time(0), &mut scratch).unwrap();
    let (camera, light) = first_view(&clip, &unplaced_first);
    drop(unplaced_first);
    let mut pose = clip.pose(clip.time(12), &mut scratch).unwrap();
    assert_eq!(pose.interval, [12, 12]);
    translation.apply(&mut pose.meshes).unwrap();
    let world = Generated {
        meshes: pose.meshes,
        camera,
        light,
    };
    let mut raster = Renderer::new();
    raster.enable_replay_phases();
    let colors = raster.render(&world, &camera, DIMS.0, DIMS.1).unwrap();
    let rgb = colors
        .iter()
        .flat_map(|x| {
            let [_, r, g, b] = x.to_be_bytes();
            [r, g, b]
        })
        .collect::<Vec<_>>();
    fs::write(dest.join("rgb8"), rgb).unwrap();
    crate::output::write_png(&dest.join("key12.png"), DIMS.0, DIMS.1, colors).unwrap();
    let depth = raster.replay_frame().1;
    let coverage = depth.iter().filter(|d| d.is_finite() && **d > 0.).count();
    assert!(coverage > 1000);
    words(&dest.join("depth.f32le"), depth.iter().map(|d| d.to_bits()));
    words(
        &dest.join("positions.f32le"),
        world
            .meshes
            .iter()
            .flat_map(|m| m.vertices.iter())
            .flat_map(|v| v.position.to_array().map(f32::to_bits)),
    );
    words(
        &dest.join("normals.f32le"),
        world
            .meshes
            .iter()
            .flat_map(|m| m.vertices.iter())
            .flat_map(|v| v.normal.to_array().map(f32::to_bits)),
    );
    words(
        &dest.join("indices.u32le"),
        world.meshes.iter().flat_map(|m| m.indices.iter().copied()),
    );
    let mut palette = BufWriter::new(fs::File::create_new(dest.join("palette.f64le")).unwrap());
    for word in scratch.joint_palette().flatten() {
        palette.write_all(&word.to_le_bytes()).unwrap();
    }
    palette.flush().unwrap();
    fs::write(dest.join("camera-light-key.json"), serde_json::to_string_pretty(&json!({
        "resolution":[DIMS.0,DIMS.1],"clip":"Walk","key":12,"time":clip.time(12),
        "covered_depth_pixels":coverage,"interval": pose.interval, "camera":camera,"light":light,
        "parts":world.meshes.iter().map(|m| json!({"verts":m.vertices.len(),"indices":m.indices.len(),
            "material":m.material,"double_sided":m.double_sided})).collect::<Vec<_>>(),
        "mesh_root_order":layout.mesh_root_order,"material_order":layout.material_order,
    })).unwrap()).unwrap();
    eprintln!("Frozen R128 source key 12: 25,381 P/N rows, 48,789 triangles, 40 parts, {coverage} covered f32 depth pixels");
}
