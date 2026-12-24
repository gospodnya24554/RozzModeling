//! Frozen R129 observer: an exact authored key, not an approximating APNG tick.
use super::super::super::{playback::first_view, profile::playback_cache::PreparedClip};
use super::*;
use crate::{render::Renderer, scene::Generated};
use std::io::{BufWriter, Write};

fn words(dest: &Path, values: impl Iterator<Item = u32>) {
    let mut f = BufWriter::new(fs::File::create_new(dest).unwrap());
    for w in values {
        f.write_all(&w.to_le_bytes()).unwrap();
    }
    f.flush().unwrap();
}

#[test]
#[ignore = "requires the separately archived Bo R2 and a fresh proof directory"]
fn laboratory_r130_frozen_exact_authored_arm_frames() {
    let source =
        PathBuf::from(std::env::var_os("ROZZ_R130_FROZEN_ACTOR").expect("R129 actor project"));
    let dest = PathBuf::from(std::env::var_os("ROZZ_R130_FROZEN_OUT").expect("fresh directory"));
    fs::create_dir(&dest).unwrap();
    let b = fs::read(source).unwrap();
    let actor = split(&b).unwrap();
    for (name, index, word) in [("Run", 8, 0x3e4ccccd), ("Walk", 24, 0x3f1a40ed)] {
        let sub = dest.join(format!("{name}_{index}"));
        fs::create_dir(&sub).unwrap();
        let (clip, layout) = PreparedClip::from_glb(actor.asset, name).unwrap();
        assert_eq!(
            (clip.vertices(), clip.triangles(), clip.joints()),
            (25_381, 48_789, 163)
        );
        assert_eq!(layout.mesh_root_order.len(), 40);
        let mut scratch = clip.scratch();
        let initial = clip.pose(clip.time(0), &mut scratch).unwrap();
        let (camera, light) = first_view(&clip, &initial);
        drop(initial);
        let time = clip.time(index);
        assert_eq!((time as f32).to_bits(), word);
        let pose = clip.pose(time, &mut scratch).unwrap();
        assert_eq!(pose.interval, [index; 2]);
        let world = Generated {
            meshes: pose.meshes,
            camera,
            light,
        };
        let mut render = Renderer::new();
        render.enable_replay_phases();
        let png = render.render(&world, &camera, 320, 240).unwrap();
        let rgb: Vec<u8> = png
            .iter()
            .flat_map(|x| {
                let [_, r, g, b] = x.to_be_bytes();
                [r, g, b]
            })
            .collect();
        fs::write(sub.join("rgb8"), &rgb).unwrap();
        crate::output::write_png(&sub.join("frozen.png"), 320, 240, png).unwrap();
        let depth = render.replay_frame().1;
        let covered = depth.iter().filter(|z| z.is_finite() && **z > 0.).count();
        assert!(covered > 1000);
        words(&sub.join("depth.f32le"), depth.iter().map(|z| z.to_bits()));
        words(
            &sub.join("positions.f32le"),
            world
                .meshes
                .iter()
                .flat_map(|m| m.vertices.iter())
                .flat_map(|v| v.position.to_array().map(f32::to_bits)),
        );
        words(
            &sub.join("normals.f32le"),
            world
                .meshes
                .iter()
                .flat_map(|m| m.vertices.iter())
                .flat_map(|v| v.normal.to_array().map(f32::to_bits)),
        );
        words(
            &sub.join("indices.u32le"),
            world.meshes.iter().flat_map(|m| m.indices.iter().copied()),
        );
        let mut palette = BufWriter::new(fs::File::create_new(sub.join("palette.f64le")).unwrap());
        for v in scratch.joint_palette().flatten() {
            palette.write_all(&v.to_le_bytes()).unwrap();
        }
        palette.flush().unwrap();
        fs::write(sub.join("view.json"),serde_json::to_string_pretty(&json!({
            "clip":name,"key":index,"interval":pose.interval,"time":time,"covered_depth":covered,
            "camera":camera,"light":light,"parts":world.meshes.len(),
        })).unwrap()).unwrap();
        println!("{name} [{index},{index}] time {time:.17}, {covered} covered raw depth pixels");
    }
}
