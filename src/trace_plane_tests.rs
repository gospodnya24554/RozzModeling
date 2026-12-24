//! Observe live typed frame-plane capacities, not allocator totals or RSS.
use super::*;
use std::cell::Cell;

const MAPPED: &str = include_str!("trace_plane_mapped_fixture.json");
const BINDERY: &str = include_str!("../examples/daylight-bindery.scene.json");
const SEED: u64 = 0xBC39_41C2_DE57_8972;

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Scratch,
    Resolve,
}

// Bytes for returned frame, sample plane 1, sample plane 2, and guide plane.
type Planes = [usize; 4];

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Probe {
    output_allocations: usize,
    output_bytes: usize,
    scratch: Option<Planes>,
    resolve: Option<Planes>,
}

impl Probe {
    fn peak(self) -> usize {
        [
            self.output_bytes,
            self.scratch.unwrap_or_default().into_iter().sum(),
            self.resolve.unwrap_or_default().into_iter().sum(),
        ]
        .into_iter()
        .max()
        .unwrap()
    }
}

thread_local! {
    static OBSERVED: Cell<Option<Probe>> = const { Cell::new(None) };
}

fn record(update: impl FnOnce(&mut Probe)) {
    OBSERVED.with(|cell| {
        if let Some(mut probe) = cell.get() {
            update(&mut probe);
            cell.set(Some(probe));
        }
    });
}

fn bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

pub(super) fn output_allocated<T>(out: &Vec<T>) {
    record(|probe| {
        probe.output_allocations += 1;
        probe.output_bytes = bytes(out);
    });
}

pub(super) fn denoise_phase<T>(
    phase: Phase,
    out: Option<&Vec<T>>,
    samples: &[&Vec<Sample>],
    guides: Option<&Vec<Guide>>,
) {
    record(|probe| {
        let mut live = [out.map_or(0, bytes), 0, 0, guides.map_or(0, bytes)];
        for (dst, sample) in live[1..3].iter_mut().zip(samples) {
            *dst = bytes(sample);
        }
        let slot = match phase {
            Phase::Scratch => &mut probe.scratch,
            Phase::Resolve => &mut probe.resolve,
        };
        assert!(slot.replace(live).is_none());
    });
}

fn measure<T>(render: impl FnOnce() -> T) -> (T, Probe) {
    assert!(OBSERVED
        .with(|cell| cell.replace(Some(Probe::default())))
        .is_none());
    let output = render();
    let probe = OBSERVED.with(|cell| cell.take().unwrap());
    (output, probe)
}

fn tracer(src: &str) -> (Tracer, Camera) {
    let world = Scene::parse(src).unwrap().generate().unwrap();
    (Tracer::new(&world).unwrap(), world.camera)
}

fn bindery_options(width: u32, height: u32) -> TraceOptions {
    TraceOptions {
        width,
        height,
        samples: 8,
        seed: 641,
        denoise: true,
        sun_angle_deg: 0.35,
        sky_strength: 1.15,
        exposure_ev: 1.05,
        ..TraceOptions::default()
    }
}

fn mapped_options() -> TraceOptions {
    TraceOptions {
        width: 49,
        height: 37,
        samples: 12,
        seed: SEED,
        denoise: true,
        ..TraceOptions::default()
    }
}

fn area(o: TraceOptions) -> usize {
    (o.width * o.height) as usize
}

fn check_frame<T: PartialEq>(frame: &TraceFrame<T>, o: TraceOptions) {
    assert_eq!(frame.pixels.len(), area(o));
    assert_eq!(
        frame.traced_samples,
        (area(o) as u64) * u64::from(o.samples)
    );
    assert!(frame.pixels.windows(2).any(|p| p[0] != p[1]));
}

fn assert_denoise_memory(probe: Probe, pixels: usize, output_stride: usize) {
    let peak = 52 * pixels;
    assert_eq!(probe.peak(), peak, "denoise frame plane overlap: {probe:?}");
    assert_eq!(
        probe.scratch,
        Some([0, 16 * pixels, 16 * pixels, 20 * pixels])
    );
    assert_eq!(
        probe.resolve,
        Some([output_stride * pixels, 16 * pixels, 0, 0])
    );
    assert_eq!(
        (probe.output_allocations, probe.output_bytes),
        (1, output_stride * pixels)
    );
}

#[test]
fn denoise_output_does_not_overlap_the_three_filter_planes() {
    let (t, camera) = tracer(BINDERY);
    let o = bindery_options(37, 23);
    let (sdr, sdr_plane) = measure(|| t.render_with(&camera, o).unwrap());
    let (linear, linear_plane) = measure(|| t.render_hdr(&camera, o).unwrap());
    check_frame(&sdr, o);
    check_frame(&linear, o);
    assert_eq!(sdr.mask_bvh_visits, None);
    assert_eq!(linear.mask_bvh_visits, None);
    eprintln!("SDR {sdr_plane:?}; linear {linear_plane:?}");
    assert_denoise_memory(sdr_plane, area(o), 4);
    assert_denoise_memory(linear_plane, area(o), 12);
}

#[test]
fn mapped_resolve_without_certified_taps_keeps_raw_and_respects_plane_limits() {
    let (t, camera) = tracer(MAPPED);
    let o = mapped_options();
    let (filtered, probe) = measure(|| t.render_hdr(&camera, o).unwrap());
    let (raw, raw_probe) = measure(|| {
        t.render_hdr(
            &camera,
            TraceOptions {
                denoise: false,
                ..o
            },
        )
        .unwrap()
    });
    check_frame(&filtered, o);
    check_frame(&raw, o);
    assert_ne!(filtered.pixels, raw.pixels);
    assert_denoise_memory(probe, area(o), 12);
    assert_eq!(
        raw_probe,
        Probe {
            output_allocations: 1,
            output_bytes: 12 * area(o),
            ..Probe::default()
        }
    );

    let (none, empty_probe) = measure(|| {
        t.render_hdr(
            &camera,
            TraceOptions {
                sky_strength: 0.0,
                ..o
            },
        )
    });
    let dark = t
        .render_hdr(
            &camera,
            TraceOptions {
                sky_strength: 0.0,
                denoise: false,
                ..o
            },
        )
        .unwrap();
    assert_eq!(none.unwrap().pixels, dark.pixels);
    assert_denoise_memory(empty_probe, area(o), 12);

    let (large, large_probe) = measure(|| {
        t.render_hdr(
            &camera,
            TraceOptions {
                width: 1921,
                height: 1080,
                ..o
            },
        )
    });
    assert_eq!(large.unwrap_err(), TraceError::DenoiseArea);
    assert_eq!(large_probe, Probe::default());
}

#[test]
fn mask_keeps_its_raw_budget_and_counts_all_denoise_probes() {
    let mut scene = Scene::parse(MAPPED).unwrap();
    let item = &mut scene.objects[0];
    item.metallic_roughness_texture = None;
    let p = item.base_color_texture.as_mut().unwrap();
    p.alpha_factor = 1.0;
    p.alpha_cutoff = Some(0.5);
    let world = scene.generate().unwrap();
    let t = Tracer::new(&world).unwrap();
    let o = mapped_options();
    let (raw, raw_probe) = measure(|| {
        t.render_with(
            &world.camera,
            TraceOptions {
                denoise: false,
                ..o
            },
        )
        .unwrap()
    });
    check_frame(&raw, o);
    assert!(raw
        .mask_bvh_visits
        .is_some_and(|n| n > 0 && n <= masked::MAX_VISITS));
    assert_eq!(
        raw_probe,
        Probe {
            output_allocations: 1,
            output_bytes: 4 * area(o),
            ..Probe::default()
        }
    );
    let (denoise, denoise_probe) = measure(|| t.render_with(&world.camera, o).unwrap());
    check_frame(&denoise, o);
    assert!(denoise.mask_bvh_visits.unwrap() > raw.mask_bvh_visits.unwrap());
    assert_denoise_memory(denoise_probe, area(o), 4);
}

#[test]
#[ignore = "R123 typed live frame planes on real CPU trace fixtures; run pinned once per build"]
fn laboratory_real_trace_plane_capacities() {
    let (bindery, bindery_camera) = tracer(BINDERY);
    let (mapped, mapped_camera) = tracer(MAPPED);
    for (name, t, camera, opts, linear) in [
        (
            "bindery-sdr",
            &bindery,
            &bindery_camera,
            bindery_options(640, 400),
            false,
        ),
        (
            "bindery-f32",
            &bindery,
            &bindery_camera,
            bindery_options(640, 400),
            true,
        ),
        (
            "mapped-sdr",
            &mapped,
            &mapped_camera,
            TraceOptions {
                width: 640,
                height: 400,
                ..mapped_options()
            },
            false,
        ),
        (
            "mapped-f32",
            &mapped,
            &mapped_camera,
            TraceOptions {
                width: 640,
                height: 400,
                ..mapped_options()
            },
            true,
        ),
        (
            "mapped-cap-f32",
            &mapped,
            &mapped_camera,
            TraceOptions {
                width: 1920,
                height: 1080,
                samples: 8,
                ..mapped_options()
            },
            true,
        ),
    ] {
        let (actual_output, traced_samples, probe) = if linear {
            let (rgb, probe) = measure(|| t.render_hdr(camera, opts).unwrap());
            check_frame(&rgb, opts);
            (bytes(&rgb.pixels), rgb.traced_samples, probe)
        } else {
            let (rgb, probe) = measure(|| t.render_with(camera, opts).unwrap());
            check_frame(&rgb, opts);
            (bytes(&rgb.pixels), rgb.traced_samples, probe)
        };
        assert_eq!(actual_output, probe.output_bytes);
        let report = serde_json::json!({
            "fixture": name, "width": opts.width, "height": opts.height, "spp": opts.samples,
            "traced_samples": traced_samples, "tracer_capacity_bytes": t.memory_bytes(),
            "live_typed_peak_bytes": probe.peak(), "output_capacity_bytes": probe.output_bytes,
            "output_allocations": probe.output_allocations, "scratch_phase": probe.scratch,
            "resolve_phase": probe.resolve,
        });
        eprintln!("R123_TRACE_PLANES {report}");
    }
}
