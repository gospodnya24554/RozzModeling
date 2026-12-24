use super::*;
use crate::scene::Scene;
use std::io::{BufWriter, Write};

fn supports(joint: usize) -> Vec<bool> {
    let rig = asset();
    let mut subtree = [false; CAP];
    for (i, b) in rig.bones.iter().enumerate() {
        subtree[i] = i == joint || (b.parent != NONE && subtree[usize::from(b.parent)]);
    }
    rig.weights
        .iter()
        .map(|w| {
            w.ids
                .iter()
                .zip(w.weights)
                .any(|(&i, w)| w > 0. && subtree[usize::from(i)])
        })
        .collect()
}

#[test]
fn wave_profiles_have_distinct_weighted_axes_and_preserve_centres_and_other_vertices() {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    let actor = &mut scene.objects[0];
    actor.position = Vec3::new(1.25, 0.375, -0.625);
    let forearm = WaveArm::new(actor, WaveArmMode::Forearm).unwrap();
    let wrist = WaveArm::new(actor, WaveArmMode::Wrist).unwrap();
    let support_f = supports(forearm.joint);
    let support_w = supports(wrist.joint);
    assert_eq!(support_f.iter().filter(|&&x| x).count(), 1769);
    assert_eq!(support_w.iter().filter(|&&x| x).count(), 1685);
    assert_eq!(
        support_f
            .iter()
            .zip(&support_w)
            .filter(|&(f, w)| *f && !*w)
            .count(),
        84
    );
    let times = animation_times(Clip::Wave, 60).unwrap();
    assert_eq!(times.len(), 157);
    assert_eq!(WaveArm::offset_deg(0.), 0.);
    assert_eq!(WaveArm::offset_deg(Clip::Wave.duration()), 0.);
    // The offset's finite-difference slope tends to zero on both sides of the seam.
    assert!(WaveArm::offset_deg(0.002).abs() / 0.002 < 0.001);
    assert!(WaveArm::offset_deg(Clip::Wave.duration() - 0.002).abs() / 0.002 < 0.001);
    assert!((WaveArm::offset_deg(times[52]) - 10.).abs() < 1e-5);
    assert!((WaveArm::offset_deg(times[104]) + 10.).abs() < 1e-5);
    let mut dump = std::env::var_os("ROZZ_TEST_WAVE_ARM_CPU").map(|path| {
        // Deliberate, test-only witness for the independent GLB reader.
        BufWriter::new(std::fs::File::create_new(path).unwrap())
    });
    for (case, support) in [(forearm, &support_f), (wrist, &support_w)] {
        for k in [0, 39, 52, 78, 104, 117, 156] {
            let (stock_local, stock_world) = case.animator.motion(Clip::Wave, times[k]);
            let (local, world) = case.motion(times[k]);
            for i in [
                asset().right_arm.hinge,
                usize::from(asset().bones[case.wrist].parent),
                case.wrist,
            ] {
                assert_eq!(world[i].p, stock_world[i].p, "pivot {i} frame {k}");
            }
            assert!(
                (world[case.joint].q * case.axis).distance(stock_world[case.joint].q * case.axis)
                    < 1e-6
            );
            for (i, transform) in local.iter().enumerate() {
                assert_eq!(transform.p, stock_local[i].p);
                if i != case.joint {
                    assert_eq!(
                        transform.q, stock_local[i].q,
                        "unrelated local key {i}, frame {k}"
                    );
                }
            }
            let plain = case.animator.mesh_at(Clip::Wave, times[k]);
            let posed = case.preview(times[k]);
            assert_eq!(plain.indices, posed.indices);
            let mut regional_delta = 0.0_f32;
            for (i, v) in posed.vertices.iter().enumerate() {
                if !support[i] || k == 0 || k == 156 {
                    assert_eq!(v, &plain.vertices[i], "unaffected vertex {i}, frame {k}");
                }
                if support_f[i] && !support_w[i] {
                    regional_delta =
                        regional_delta.max(v.position.distance(plain.vertices[i].position));
                }
                if let Some(out) = &mut dump {
                    for x in v.position.to_array().into_iter().chain(v.normal.to_array()) {
                        out.write_all(&x.to_le_bytes()).unwrap();
                    }
                }
            }
            if k == 52 || k == 104 {
                if case.mode == WaveArmMode::Forearm {
                    assert!(regional_delta > 0.0027, "{regional_delta}");
                } else {
                    assert_eq!(regional_delta, 0.);
                }
            }
        }
    }
    if let Some(mut out) = dump {
        out.flush().unwrap();
    }
}

#[test]
fn the_stock_shape_gate_is_strict_and_rejects_nonfinite_values() {
    let scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    for value in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(STOCK_HUMAN_SHAPE[0].to_bits() + 1),
    ] {
        let mut actor = scene.objects[0].clone();
        let Geometry::Human { height, .. } = &mut actor.geometry else {
            unreachable!();
        };
        *height = value;
        assert_eq!(
            WaveArm::new(&actor, WaveArmMode::Forearm)
                .err()
                .unwrap()
                .code,
            "unsupported_wave_arm_actor"
        );
    }
}
