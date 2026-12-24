//! These tests address only the private RZU1 fixture and its read-only alias
//! staging. Nothing here attaches a texture or splits a live viewport mesh.
use super::*;
use crate::{
    rig::{Animator, HeldStockTop, HeldStockTopPose},
    scene::{Material, Mesh, Scene},
};
use glam::Vec3;

fn test_asset() -> Garment<'static> {
    super::super::stock().unwrap()
}

fn posed_pair() -> (HeldStockTop, Mesh, Mesh) {
    let scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    let actor = &scene.objects[0];
    let asset = test_asset();
    let body = Animator::new(actor).unwrap().bind_mesh();
    let top = Mesh {
        double_sided: false,
        vertex_rgb: None,
        paint: None,
        normal_paint: None,
        metallic_roughness: None,
        uv: Vec::new(),
        vertices: asset
            .vertices()
            .map(|v| Vertex {
                position: Vec3::from_array(v.position),
                normal: Vec3::from_array(v.normal),
            })
            .collect(),
        indices: asset.triangles().flatten().map(u32::from).collect(),
        material: Material {
            base_color: Vec3::new(0.055, 0.19, 0.26),
            metallic: 0.,
            roughness: 0.88,
        },
    };
    (HeldStockTop::new(actor, asset).unwrap(), body, top)
}

fn vertex_bits(v: Vertex) -> [u32; 6] {
    let [x, y, z] = v.position.to_array();
    let [nx, ny, nz] = v.normal.to_array();
    [x, y, z, nx, ny, nz].map(f32::to_bits)
}

#[test]
fn official_uv_view_resolves_every_original_corner_and_raw_skin_row() {
    use super::super::VERTEX_STRIDE;

    let asset = test_asset();
    let atlas = stock_atlas(asset).unwrap();
    assert_eq!(BYTES.len(), 21_728);
    assert_eq!(atlas.view_triangles().len(), 2060);
    let mut distinct_aliases = [false; VERTICES];
    for i in 0..VIEW_VERTICES {
        let view = i as u16;
        let canonical = atlas.canonical_source(view).unwrap();
        assert!(atlas.uv(view).is_some());
        if i < VERTICES {
            assert_eq!(usize::from(canonical), i);
        } else {
            assert_ne!(atlas.uv(view), atlas.uv(canonical));
            let seen = &mut distinct_aliases[usize::from(canonical)];
            assert!(
                !*seen,
                "each duplicated source is shared by only two charts"
            );
            *seen = true;
        }
    }
    assert_eq!(distinct_aliases.iter().filter(|&&seen| seen).count(), 40);
    assert!(atlas.uv(VIEW_VERTICES as u16).is_none());
    assert!(atlas.canonical_source(VIEW_VERTICES as u16).is_none());

    let raw = asset.vertex_bytes_le();
    for (fixed, mapped) in asset.triangles().zip(atlas.view_triangles()) {
        assert_eq!(mapped.map(|i| atlas.canonical_source(i).unwrap()), fixed);
        for (i, j) in fixed.into_iter().zip(mapped) {
            let s = usize::from(atlas.canonical_source(j).unwrap()) * VERTEX_STRIDE;
            let k = usize::from(i) * VERTEX_STRIDE;
            // Includes exact bind P/N f32, JOINTS U8 and unnormalized raw
            // authored WEIGHTS f32 word sequence. Do not regenerate a row.
            assert_eq!(&raw[s..s + VERTEX_STRIDE], &raw[k..k + VERTEX_STRIDE]);
        }
    }
}

#[test]
fn atlas_gutters_winding_and_directional_probes_are_fixed() {
    let atlas = stock_atlas(test_asset()).unwrap();
    let domains: [([usize; 2], [usize; 4]); 6] = [
        ([0, 960], [3, 28, 3, 40]),
        ([960, 1920], [35, 60, 3, 40]),
        ([1920, 1960], [3, 13, 47, 60]),
        ([1960, 2000], [18, 28, 47, 60]),
        ([2000, 2030], [34, 44, 47, 60]),
        ([2030, 2060], [49, 59, 47, 60]),
    ];
    let mut gutter = [false; 4096];
    let triangles: Vec<_> = atlas.view_triangles().collect();
    for ([first, end], [x0, x1, y0, y1]) in domains {
        for y in (y0 - 2)..=(y1 + 2) {
            for x in (x0 - 2)..=(x1 + 2) {
                assert!(x < 64 && y < 64);
                let cell = &mut gutter[y * 64 + x];
                assert!(!*cell, "two protected chart gutters meet");
                *cell = true;
            }
        }
        let mut area = 0.0;
        for f in &triangles[first..end] {
            let p = f.map(|i| {
                let [x, y] = atlas.uv(i).unwrap().map(|x| f64::from(x) * 64.);
                assert!((x0 as f64 + 0.5..=x1 as f64 + 0.5).contains(&x));
                assert!((y0 as f64 + 0.5..=y1 as f64 + 0.5).contains(&y));
                [x, y]
            });
            let det = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
                - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
            assert!(det < -1.90);
            area -= det / 2.;
        }
        assert!((area - ((x1 - x0) * (y1 - y0)) as f64).abs() < 1e-4);
    }
    // +U and -V on both outward panel views; rear uses the authored reversed
    // triangle order. Never use a seam or UV texel tie for the witness.
    for (f, bary, wanted) in [
        (448, [0.625, 0.125, 0.25], [12, 23]),
        (464, [0.625, 0.125, 0.25], [20, 23]),
        (832, [0.625, 0.125, 0.25], [12, 8]),
        (1422, [0.25, 0.375, 0.375], [44, 23]),
        (1406, [0.25, 0.375, 0.375], [52, 23]),
        (1806, [0.25, 0.375, 0.375], [44, 8]),
    ] {
        let uv = triangles[f].map(|i| atlas.uv(i).unwrap());
        let pos: [f64; 2] = std::array::from_fn(|d| {
            uv.iter()
                .zip(bary)
                .map(|(p, w)| f64::from(p[d]) * w * 64.)
                .sum()
        });
        assert_eq!(pos.map(|x| x.floor() as usize), wanted);
        assert!(pos.into_iter().all(|p| (p - p.round()).abs() > 0.15));
    }
}

#[test]
fn actual_bind_walk40_and_run45_stage_exact_copy_only() {
    let asset = test_asset();
    let atlas = stock_atlas(asset).unwrap();
    let (mut held, mut body, mut top) = posed_pair();
    let original = top.vertices.clone();
    for pose in [
        HeldStockTopPose::Bind,
        HeldStockTopPose::Walk40,
        HeldStockTopPose::Run45,
    ] {
        held.apply(pose, &mut body, &mut top).unwrap();
        let prior = (body.clone(), top.clone());
        let result = atlas.stage_alias_vertices(&top.vertices).unwrap();
        for (i, &v) in result.iter().enumerate() {
            let view = (VERTICES + i) as u16;
            let source = atlas.canonical_source(view).unwrap();
            assert_eq!(
                vertex_bits(v),
                vertex_bits(top.vertices[usize::from(source)])
            );
        }
        assert_eq!(
            (&body, &top),
            (&prior.0, &prior.1),
            "staging must not change active meshes"
        );
        if pose != HeldStockTopPose::Bind {
            assert!(top
                .vertices
                .iter()
                .zip(&original)
                .any(|(a, b)| a.position.distance(b.position) > 0.005));
        }
        let mut noisy = top.vertices.clone();
        for (i, v) in noisy.iter_mut().enumerate() {
            v.position.x += ((i % 3) as f32 - 1.) * 1e-6;
        }
        let result = atlas.stage_alias_vertices(&noisy).unwrap();
        for (i, &v) in result.iter().enumerate() {
            let source = atlas.canonical_source((VERTICES + i) as u16).unwrap();
            assert_eq!(vertex_bits(v), vertex_bits(noisy[usize::from(source)]));
        }
        noisy[0].normal.x = f32::NAN; // source 0 is a side-alias endpoint
        assert_eq!(atlas.stage_alias_vertices(&noisy), Err(AtlasFault::Pose));
        assert_eq!(
            atlas.stage_alias_vertices(&top.vertices[..VERTICES - 1]),
            Err(AtlasFault::Pose)
        );
        assert_eq!((&body, &top), (&prior.0, &prior.1));
    }
}

fn resign(b: &mut [u8]) {
    let crc = super::super::crc32(&b[HEADER..]);
    b[20..24].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn malformed_even_valid_crc_atlases_do_not_change_a_posed_pair() {
    let asset = test_asset();
    let (mut held, mut body, mut top) = posed_pair();
    held.apply(HeldStockTopPose::Run45, &mut body, &mut top)
        .unwrap();
    let prior = (body.clone(), top.clone());
    assert_eq!(
        Atlas::decode(asset, &BYTES[..BYTES.len() - 1]).err(),
        Some(AtlasFault::Length)
    );
    for (offset, val, fault, should_resign) in [
        (4, 65u32, AtlasFault::Header, false),
        (16, 0, AtlasFault::Canonical, false),
        (HEADER, f32::NAN.to_bits(), AtlasFault::Checksum, false),
        (HEADER, f32::NAN.to_bits(), AtlasFault::Uv, true),
        (HEADER, 0.5f32.to_bits(), AtlasFault::Uv, true),
    ] {
        let mut b = BYTES.to_vec();
        b[offset..offset + 4].copy_from_slice(&val.to_le_bytes());
        if should_resign {
            resign(&mut b);
        }
        assert_eq!(Atlas::decode(asset, &b).err(), Some(fault));
        assert_eq!((&body, &top), (&prior.0, &prior.1));
    }
    for (offset, val, fault) in [
        (ALIAS_START, 25u16, AtlasFault::Alias), // in-range but wrong
        (ALIAS_START, u16::MAX, AtlasFault::Alias),
        // Wrong chart UV, even though it resolves to the original source ID 0.
        (INDEX_START, VERTICES as u16, AtlasFault::Topology),
        (INDEX_START, u16::MAX, AtlasFault::Topology),
    ] {
        let mut b = BYTES.to_vec();
        b[offset..offset + 2].copy_from_slice(&val.to_le_bytes());
        resign(&mut b);
        assert_eq!(Atlas::decode(asset, &b).err(), Some(fault));
        assert_eq!((&body, &top), (&prior.0, &prior.1));
    }
}
