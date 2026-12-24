//! Measure the simultaneous logical Vec capacities of BVH construction only.
use super::super::{TraceOptions, Tracer};
use super::*;
use crate::scene::Scene;
use std::{
    cell::Cell,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

// Bytes for Triangle, Node and transient Primitive Vecs, respectively. Their
// capacities are monotonic: they coexist at the last in-place permutation.
#[derive(Clone, Copy, Debug)]
struct Live([usize; 3]);

thread_local! {
    static LIVE: Cell<Option<Option<Live>>> = const { Cell::new(None) };
}

pub(super) fn observe(nodes: &Vec<Node>, triangles: &Vec<Triangle>, prims: &Vec<Primitive>) {
    LIVE.with(|state| {
        if let Some(previous) = state.get() {
            assert!(previous.is_none());
            state.set(Some(Some(Live([
                triangles.capacity() * size_of::<Triangle>(),
                nodes.capacity() * size_of::<Node>(),
                prims.capacity() * size_of::<Primitive>(),
            ]))));
        }
    });
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, Option<Live>) {
    assert!(LIVE.with(|p| p.replace(Some(None))).is_none());
    let value = f();
    (value, LIVE.with(|p| p.take().unwrap()))
}

// Congruent (centroid-tied) triangles labelled with distinct normal/material
// numbers, so lost/swapped original ordinals are observable in actual hits.
fn layered(count: usize) -> Vec<Triangle> {
    (0..count)
        .map(|i| {
            let negative_zero = if i & 1 == 0 { -0.0 } else { 0.0 };
            Triangle::new(
                [Vec3A::new(negative_zero, 0., 0.), Vec3A::X, Vec3A::Y],
                [i as u32, 3 * i as u32, i as u32 + 1],
                i as u32,
            )
        })
        .collect()
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn trace_bvh_builder_limits_transient_primitive_capacity() {
    let count = 4_097;
    let (bvh, live) = measure(|| Bvh::new(layered(count)).unwrap());
    let [triangle, node, transient] = live.unwrap().0;
    assert_eq!(triangle, 262_208);
    assert!(node > 0);
    assert_eq!(bvh.memory_bytes(), triangle + node);
    let ray = Ray::new(Vec3A::new(0.25, 0.25, 1.0), -Vec3A::Z);
    let hit = bvh.nearest(&ray).unwrap();
    assert_eq!(hit.t.to_bits(), 1.0f32.to_bits());
    assert!(bvh.blocked(&ray));
    let selected = bvh.triangle(hit.triangle);
    let i = selected.material;
    assert!(i < count as u32);
    assert_eq!(selected.normals, [i, 3 * i, i + 1]);
    println!(
        "trace_bvh actual layered count={count} live={:?}",
        [triangle, node, transient]
    );
    assert!(
        transient <= 131_104,
        "transient BVH backing is {transient} B for {count} triangles; expected at most 131104 B"
    );
}

#[test]
fn empty_trace_accelerator_does_not_allocate_builder_arrays() {
    let (bvh, live) = measure(|| Bvh::new(Vec::new()).unwrap());
    assert!(live.is_none());
    assert_eq!(bvh.memory_bytes(), 0);
    let ray = Ray::new(Vec3A::Z, -Vec3A::Z);
    assert!(bvh.nearest(&ray).is_none());
    assert!(!bvh.blocked(&ray));
}

// Platform-independent test artifact (explicit ordered semantic fields, never
// Rust padding bytes). A frozen and candidate build can be compared bytewise.
fn dump(out: &Path, label: &str, tree: &Bvh) {
    let mut f = BufWriter::new(File::create_new(out.join(format!("{label}.tree"))).unwrap());
    let count = |x: usize| u32::try_from(x).unwrap().to_le_bytes();
    f.write_all(b"RZBVH-TEST\x01").unwrap();
    f.write_all(&count(tree.nodes.len())).unwrap();
    f.write_all(&count(tree.triangles.len())).unwrap();
    let words = |f: &mut BufWriter<File>, bytes: &[u32]| {
        for word in bytes {
            f.write_all(&word.to_le_bytes()).unwrap();
        }
    };
    for node in &tree.nodes {
        words(&mut f, &node.bounds.lo.to_array().map(f32::to_bits));
        words(&mut f, &node.bounds.hi.to_array().map(f32::to_bits));
        words(&mut f, &[node.index, node.count]);
    }
    for tri in &tree.triangles {
        words(&mut f, &tri.a.to_array().map(f32::to_bits));
        words(&mut f, &tri.e1.to_array().map(f32::to_bits));
        words(&mut f, &tri.e2.to_array().map(f32::to_bits));
        words(&mut f, &tri.normals);
        words(&mut f, &[tri.material]);
    }
    f.flush().unwrap();
}

#[test]
#[ignore = "manual laboratory: real native trace scene inputs and optional tree dump"]
fn laboratory_real_trace_bvh_build_layout() {
    let inputs = PathBuf::from(std::env::var_os("ROZZ_R126_BVH_CASES").unwrap());
    let output = std::env::var_os("ROZZ_R126_BVH_TREES").map(PathBuf::from);
    if let Some(out) = &output {
        fs::create_dir(out).unwrap();
    }
    for (name, vertices, faces, world_bytes) in [
        ("terrain", 253_500, 491_520, 12_177_216),
        ("interior", 203_898, 394_028, 9_630_384),
    ] {
        let source = fs::read_to_string(inputs.join(format!("{name}.scene.json"))).unwrap();
        let world = Scene::parse(&source).unwrap().generate().unwrap();
        assert_eq!(
            world.meshes.iter().map(|m| m.vertices.len()).sum::<usize>(),
            vertices
        );
        assert_eq!(
            world
                .meshes
                .iter()
                .map(|m| m.indices.len() / 3)
                .sum::<usize>(),
            faces
        );
        assert_eq!(world.memory_bytes(), world_bytes);
        let (tracer, live) = measure(|| Tracer::new(&world).unwrap());
        let fields = live.unwrap().0;
        assert_eq!(fields[0] + fields[1], tracer.accel.memory_bytes());
        let opts = TraceOptions {
            width: 144,
            height: 96,
            samples: 6,
            seed: 641,
            ..TraceOptions::default()
        };
        let sdr = tracer.render_with(&world.camera, opts).unwrap();
        let linear = tracer.render_hdr(&world.camera, opts).unwrap();
        let expected = 144 * 96 * 6;
        assert_eq!(sdr.traced_samples, expected);
        assert_eq!(linear.traced_samples, expected);
        assert!(sdr.pixels.windows(2).any(|p| p[0] != p[1]));
        assert!(linear.pixels.windows(2).any(|p| p[0] != p[1]));
        let mut sdr_crc = crc32fast::Hasher::new();
        let mut linear_crc = crc32fast::Hasher::new();
        for pixel in sdr.pixels {
            sdr_crc.update(&pixel.to_le_bytes());
        }
        for pixel in linear.pixels {
            for v in pixel.to_array() {
                linear_crc.update(&v.to_bits().to_le_bytes());
            }
        }
        println!(
            "trace_bvh actual {name} faces={faces} bvh_live={fields:?} total={} retained_tracer={} generated_world={world_bytes} sdr_crc={} linear_crc={} rays={expected}",
            fields.iter().sum::<usize>(), tracer.memory_bytes(), sdr_crc.finalize(), linear_crc.finalize()
        );
        if let Some(out) = &output {
            dump(out, name, &tracer.accel);
        }
    }
    // Force large all-centroid-tied median splits on the full existing triangle
    // cap, plus boundary lengths around the small/pivot selection cutovers.
    for count in [
        0,
        1,
        8,
        9,
        15,
        16,
        17,
        63,
        64,
        65,
        4097,
        crate::scene::MAX_TRIANGLES,
    ] {
        let (tree, live) = measure(|| Bvh::new(layered(count)).unwrap());
        if let Some(fields) = live {
            println!("trace_bvh median faces={count} live={:?}", fields.0);
        }
        if let Some(out) = &output {
            dump(out, &format!("median-{count}"), &tree);
        }
    }
}
