use super::*;
use crate::{scene::Scene, trace::studio_scene};

#[test]
fn cap_area_state_reserves_at_most_six_mib_and_packed_frame_stays_lazy() {
    let world = studio_scene().generate().unwrap();
    let prepared = PreparedTracer::new(&world, Profile::Untextured).unwrap();
    let opts = TraceOptions {
        width: 512,
        height: 512,
        samples: FINAL,
        seed: u64::MAX,
        ..TraceOptions::default()
    };
    let session = Progressive::new(&prepared, &world.camera, opts, 1).unwrap();
    assert_eq!(session.workspace().state_bytes, 6 * 1024 * 1024);
    assert_eq!(session.workspace().packed_frame_bytes, 0);
    assert_eq!(session.traced_samples(), 0);
}

#[test]
fn actual_fixed_sample_prefix_matches_linear_cpu_and_never_retraces() {
    let world = studio_scene().generate().unwrap();
    let prepared = PreparedTracer::new(&world, Profile::Untextured).unwrap();
    let options = TraceOptions {
        width: 137,
        height: 83,
        samples: FINAL,
        seed: 641,
        ..TraceOptions::default()
    };
    let mut serial = Progressive::new(&prepared, &world.camera, options, 1).unwrap();
    let mut parallel = Progressive::new(&prepared, &world.camera, options, 6).unwrap();
    let area = u64::from(options.width) * u64::from(options.height);
    assert_eq!(serial.workspace().state_bytes, area * 24);
    assert_eq!(serial.workspace().packed_frame_bytes, 0);
    for n in STAGES {
        assert_eq!(serial.advance(&|| false), Some(n));
        assert_eq!(parallel.advance(&|| false), Some(n));
        assert_eq!(serial.traced, area * u64::from(n));
        assert_eq!(parallel.traced, serial.traced);
        let legacy = prepared
            .tracer
            .render_hdr(
                &world.camera,
                TraceOptions {
                    samples: n,
                    ..options
                },
            )
            .unwrap();
        for ((a, b), prior) in serial
            .pixels
            .iter()
            .zip(&parallel.pixels)
            .zip(legacy.pixels)
        {
            let bits = |v| {
                Vec3::from(Vec3A::from_array(v) / n as f32)
                    .to_array()
                    .map(f32::to_bits)
            };
            assert_eq!(bits(a.sum), prior.to_array().map(f32::to_bits));
            assert_eq!(bits(a.sum), bits(b.sum));
        }
    }
    assert_eq!(serial.image().unwrap().len() as u64, area);
    assert_eq!(serial.workspace().packed_frame_bytes, area * 4);
    assert_eq!(serial.advance(&|| panic!("finished shot restarted")), None);
}

#[test]
fn partial_stage_is_poisoned_instead_of_becoming_a_false_prefix() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let world = studio_scene().generate().unwrap();
    let prepared = PreparedTracer::new(&world, Profile::Untextured).unwrap();
    let options = TraceOptions {
        width: 5,
        height: 4,
        seed: 641,
        samples: FINAL,
        ..TraceOptions::default()
    };
    let mut session = Progressive::new(&prepared, &world.camera, options, 1).unwrap();
    let polls = AtomicUsize::new(0);
    let before_cancel = session.traced;
    assert_eq!(
        session.advance(&|| polls.fetch_add(1, Ordering::Relaxed) >= 2),
        None
    );
    assert!(session.traced > before_cancel && session.traced < 5 * 4 * 4);
    assert!(session.image().is_err());
    assert_eq!(session.advance(&|| false), None);
}

#[test]
fn painted_prefix_reuses_opaque_chart_and_accelerator_and_matches_linear_bits() {
    use std::ptr;

    let scene = Scene::parse(include_str!(
        "../tests/fixtures/progressive-opaque-studio.scene.json"
    ))
    .unwrap();
    let world = scene.generate().unwrap();
    let prepared = PreparedTracer::new(&world, Profile::OpaqueBaseColor).unwrap();
    assert!(matches!(
        PreparedTracer::new(&world, Profile::Untextured),
        Err(TraceError::Texture)
    ));
    let ordinary = Tracer::new(&world).unwrap();
    let maps = prepared.tracer.paint.as_ref().unwrap();
    assert_eq!((maps.images.len(), maps.uv.len()), (1, 8));
    assert!(maps.images[0].same_storage(&scene.images[0]));
    assert_eq!(world.meshes.iter().filter(|m| m.paint.is_some()).count(), 2);
    assert!(world
        .meshes
        .iter()
        .filter_map(|m| m.paint.as_ref())
        .all(|p| p.image.same_storage(&maps.images[0]) && p.alpha_cutoff.is_none()));
    assert_eq!(prepared.memory_bytes(), ordinary.memory_bytes());
    let decoded = maps.images[0].pixels().unwrap();
    let first_triangle = prepared.tracer.accel.triangle(0);
    let opts = TraceOptions {
        width: 53,
        height: 29,
        seed: 641,
        samples: FINAL,
        ..TraceOptions::default()
    };
    let area = u64::from(opts.width) * u64::from(opts.height);
    let mut serial = Progressive::new(&prepared, &world.camera, opts, 1).unwrap();
    let mut parallel = Progressive::new(&prepared, &world.camera, opts, 6).unwrap();
    assert_eq!(serial.workers, 1);
    assert!(parallel.workers > 1);
    for n in STAGES {
        assert_eq!(serial.advance(&|| false), Some(n));
        assert_eq!(parallel.advance(&|| false), Some(n));
        let frame = ordinary
            .render_hdr(&world.camera, TraceOptions { samples: n, ..opts })
            .unwrap();
        assert_eq!(frame.traced_samples, area * u64::from(n));
        assert_eq!(serial.traced_samples(), frame.traced_samples);
        assert_eq!(parallel.traced_samples(), frame.traced_samples);
        assert!(frame.mask_bvh_visits.is_none());
        let words = |v| {
            Vec3::from(Vec3A::from_array(v) / n as f32)
                .to_array()
                .map(f32::to_bits)
        };
        for ((a, b), expected) in serial.pixels.iter().zip(&parallel.pixels).zip(frame.pixels) {
            assert_eq!(words(a.sum), expected.to_array().map(f32::to_bits));
            assert_eq!(words(b.sum), words(a.sum));
        }
        assert!(ptr::eq(serial.tracer.accel.triangle(0), first_triangle));
        assert!(ptr::eq(parallel.tracer.accel.triangle(0), first_triangle));
        assert!(ptr::eq(
            serial.tracer.paint.as_ref().unwrap().images[0]
                .pixels()
                .unwrap(),
            decoded
        ));
        assert!(ptr::eq(
            parallel.tracer.paint.as_ref().unwrap().images[0]
                .pixels()
                .unwrap(),
            decoded
        ));
        assert_eq!(serial.image().unwrap(), parallel.image().unwrap());
    }
}
