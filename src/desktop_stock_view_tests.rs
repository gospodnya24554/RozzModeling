//! Actual Document + CPU renderer checks for the one stock-top color view.
use super::*;
use crate::{
    desktop::model::Document,
    render::Renderer,
    scene::{StockTopTexture, Vertex},
};
use glam::{DVec2, DVec3, Vec3};

const BODY: usize = 1;
const TOP: usize = 2;
const CANON: usize = 1118;
const FACE_COUNT: usize = 2060;
const ALIASES: usize = 40;
const SIZE: (u32, u32) = (288, 288);
const RZU: &[u8; 21728] = include_bytes!("../assets/stock-athletic-top.rzu");

fn pattern(x: usize, y: usize) -> [u8; 3] {
    [
        (32 + x * 2) as u8,
        (48 + y * 2) as u8,
        (110 + (x % 7) * 9) as u8,
    ]
}

fn fixture(white: bool) -> StockTopTexture {
    let mut raw = Vec::new();
    {
        let mut p = png::Encoder::new(&mut raw, 64, 64);
        p.set_depth(png::BitDepth::Eight);
        p.set_color(png::ColorType::Rgb);
        p.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut w = p.write_header().unwrap();
        let pixels: Vec<_> = (0..64)
            .flat_map(|y| (0..64).flat_map(move |x| if white { [255; 3] } else { pattern(x, y) }))
            .collect();
        w.write_image_data(&pixels).unwrap();
        w.finish().unwrap();
    }
    StockTopTexture::from_png(raw).unwrap()
}

fn document(texture: Option<StockTopTexture>) -> Document {
    let mut scene = Scene::parse(include_str!("../examples/human-stock-top.scene.json")).unwrap();
    if let Some(texture) = texture {
        scene.attach_stock_top_texture(texture).unwrap();
    }
    Document::new(scene, None).unwrap()
}

fn u16_at(at: usize) -> usize {
    usize::from(u16::from_le_bytes([RZU[at], RZU[at + 1]]))
}

fn source(i: usize) -> usize {
    if i < CANON {
        i
    } else {
        u16_at(9288 + (i - CANON) * 2)
    }
}

fn bits(v: Vertex) -> [u32; 6] {
    let [x, y, z] = v.position.to_array();
    let [nx, ny, nz] = v.normal.to_array();
    [x, y, z, nx, ny, nz].map(f32::to_bits)
}

fn same_geometry(plain: &Document, painted: &Document) {
    let (a, b) = (&plain.world.meshes, &painted.world.meshes);
    assert_eq!(a.len(), b.len());
    assert_eq!(&a[..TOP], &b[..TOP]);
    assert_eq!(b[TOP].vertices.len(), CANON + ALIASES);
    assert_eq!(b[TOP].uv.len(), CANON + ALIASES);
    for (i, uv) in b[TOP].uv.iter().enumerate() {
        let at = 24 + i * 8;
        let from_binary =
            |offset| u32::from_le_bytes(RZU[at + offset..at + offset + 4].try_into().unwrap());
        assert_eq!(
            uv.to_array().map(f32::to_bits),
            [from_binary(0), from_binary(4)]
        );
    }
    assert_eq!(a[TOP].indices.len(), 3 * FACE_COUNT);
    assert_eq!(b[TOP].indices.len(), 3 * FACE_COUNT);
    assert!(b[TOP].indices.iter().enumerate().all(|(corner, &i)| {
        i as usize == u16_at(9368 + 2 * corner)
            && source(i as usize) == a[TOP].indices[corner] as usize
    }));
    for (i, &p) in b[TOP].vertices.iter().enumerate() {
        assert_eq!(bits(p), bits(a[TOP].vertices[source(i)]), "{i}");
    }
}

fn apply(doc: &mut Document, pose: HeldStockTopPose) {
    let shown = doc.preview.stock_top_view().unwrap();
    doc.hold_stock_top(0, shown, pose).unwrap();
}

fn camera(i: usize) -> Camera {
    Camera {
        eye: Vec3::new(0., 1.32, if i == 0 { 2.8 } else { -2.8 }),
        target: Vec3::new(0., 1.27, -0.07),
        fov_y_deg: 34.,
    }
}

type Pixel = (usize, usize);
type Probe = (usize, usize, DVec3, f64, [f64; 3]);
type Points = (Pixel, Pixel);
type Encoded = [u8; 3];

fn probe(r: &Renderer, scene: &Generated, cam: &Camera, point: Pixel) -> Probe {
    let found = r.probe_triangle(scene, cam, SIZE, point).unwrap().unwrap();
    let mesh = &scene.meshes[found.mesh_index];
    let corner = found.triangle_index * 3;
    let p: DVec3 = (0..3)
        .map(|i| {
            mesh.vertices[mesh.indices[corner + i] as usize]
                .position
                .as_dvec3()
                * found.barycentric[i]
        })
        .sum();
    let axis = (cam.target - cam.eye).as_dvec3().normalize();
    let depth = axis.dot(p - cam.eye.as_dvec3());
    (
        found.mesh_index,
        found.triangle_index,
        p,
        depth,
        found.barycentric,
    )
}

fn srgb(code: u8) -> f32 {
    let a = f64::from(code) / 255.;
    if a <= 0.04045 {
        (a / 12.92) as f32
    } else {
        ((a + 0.055) / 1.055).powf(2.4) as f32
    }
}

fn close_codes(a: u32, b: u32) -> bool {
    [0, 8, 16]
        .into_iter()
        .all(|shift| ((a >> shift) as u8).abs_diff((b >> shift) as u8) <= 1)
}

fn read_pixel(r: &Renderer, point: Pixel) -> u32 {
    r.pixels()[point.1 * SIZE.0 as usize + point.0]
}

#[test]
fn textured_view_real_cpu_color_depth_and_canonical_geometry_in_two_views() {
    // Fixed before renderer test, from the pinned stock geometry reads.
    let phases: [(HeldStockTopPose, [Points; 2]); 3] = [
        (
            HeldStockTopPose::Bind,
            [((122, 115), (122, 167)), ((122, 128), (122, 115))],
        ),
        (
            HeldStockTopPose::Walk40,
            [((122, 141), (122, 128)), ((122, 128), (122, 180))],
        ),
        (
            HeldStockTopPose::Run45,
            [((122, 154), (122, 115)), ((122, 128), (122, 180))],
        ),
    ];
    let mut plain = document(None);
    let mut white = document(Some(fixture(true)));
    let mut painted = document(Some(fixture(false)));
    let mut base = Renderer::new();
    let mut neutral = Renderer::new();
    let mut mapped = Renderer::new();
    let mut solid = Renderer::new();
    for (pose, pairs) in phases {
        for doc in [&mut plain, &mut white, &mut painted] {
            apply(doc, pose);
        }
        same_geometry(&plain, &white);
        same_geometry(&plain, &painted);
        for (i, (body_px, top_px)) in pairs.into_iter().enumerate() {
            let cam = camera(i);
            base.render(&plain.world, &cam, SIZE.0, SIZE.1).unwrap();
            neutral.render(&white.world, &cam, SIZE.0, SIZE.1).unwrap();
            mapped.render(&painted.world, &cam, SIZE.0, SIZE.1).unwrap();
            assert_eq!(base.pixels().len(), neutral.pixels().len(),);
            assert_eq!(
                base.pixels()
                    .iter()
                    .zip(neutral.pixels())
                    .position(|(a, b)| a != b),
                None,
                "white atlas equals old flat RGB {pose:?}/{i}"
            );
            for (owner, pixel) in [(BODY, body_px), (TOP, top_px)] {
                let want = probe(&base, &plain.world, &cam, pixel);
                let actual = probe(&mapped, &painted.world, &cam, pixel);
                assert_eq!(actual.0, owner);
                assert_eq!(
                    actual, want,
                    "same renderer depth certificate {pose:?}/{i}/{pixel:?}"
                );
            }
            assert_eq!(read_pixel(&mapped, body_px), read_pixel(&base, body_px));
            assert_eq!(read_pixel(&mapped, (0, 0)), read_pixel(&base, (0, 0)));
            assert_ne!(read_pixel(&mapped, top_px), read_pixel(&base, top_px));
            let (_, face, _, _, bary) = probe(&mapped, &painted.world, &cam, top_px);
            let top_mesh = &painted.world.meshes[TOP];
            let uv: DVec2 = (0..3)
                .map(|k| top_mesh.uv[top_mesh.indices[face * 3 + k] as usize].as_dvec2() * bary[k])
                .sum();
            let edge = uv * 64.;
            let expected: Encoded = pattern(edge.x.floor() as usize, edge.y.floor() as usize);
            let pixels = top_mesh.paint.as_ref().unwrap().image.pixels().unwrap();
            let texel = pixels.texel(uv);
            assert_eq!(pixels.raw_rgb8(texel), expected);
            let curve = Vec3::from_array(expected.map(srgb));
            let tint = top_mesh.material.base_color;
            let expected_linear = curve * tint;
            assert!(
                (pixels.linear_rgb(texel) * tint - expected_linear)
                    .abs()
                    .max_element()
                    < 2e-7
            );
            let mut painted_as_solid = plain.world.clone();
            painted_as_solid.meshes[TOP].material.base_color = expected_linear;
            solid
                .render(&painted_as_solid, &cam, SIZE.0, SIZE.1)
                .unwrap();
            assert!(
                close_codes(read_pixel(&mapped, top_px), read_pixel(&solid, top_px)),
                "actual mapped pixel vs independently sampled linear tint {pose:?}/{i}: {uv:?}"
            );
            println!("atlas_readback {pose:?}/{} face={face} texel=({}, {}) raw={expected:?} material={:06x} independent={:06x}",
                if i == 0 { "front" } else { "back" }, edge.x.floor() as usize,
                edge.y.floor() as usize, read_pixel(&mapped, top_px), read_pixel(&solid, top_px));
        }
    }
}

#[test]
fn same_image_and_buffers_survive_tint_held_and_loop_rollback() {
    let texture = fixture(false);
    assert_eq!(texture.decode_entries(), 0);
    let witness = texture.clone();
    let mut doc = document(Some(texture));
    let bin = doc.world.meshes[TOP].clone();
    let image = witness.image().unwrap();
    let pixels = image.pixels().unwrap();
    assert_eq!(pixels.extent(), [64, 64]);
    assert_eq!(doc.world.meshes[TOP].vertices.capacity(), CANON + ALIASES);
    assert_eq!(doc.world.meshes[TOP].uv.capacity(), CANON + ALIASES);
    let vertex_pointer = doc.world.meshes[TOP].vertices.as_ptr();
    let index_pointer = doc.world.meshes[TOP].indices.as_ptr();
    let uv_pointer = doc.world.meshes[TOP].uv.as_ptr();
    let world_allocation = doc.world.memory_bytes();

    let check = |doc: &Document| {
        let m = &doc.world.meshes[TOP];
        let p = m.paint.as_ref().unwrap();
        assert!(p.image.same_storage(image));
        assert!(std::ptr::eq(p.image.pixels().unwrap(), pixels));
        assert_eq!(m.vertices.as_ptr(), vertex_pointer);
        assert_eq!(m.indices.as_ptr(), index_pointer);
        assert_eq!(m.uv.as_ptr(), uv_pointer);
        assert_eq!(doc.world.memory_bytes(), world_allocation);
        assert_eq!(witness.decode_entries(), 1);
    };
    check(&doc);
    apply(&mut doc, HeldStockTopPose::Walk40);
    let held = doc.world.meshes.clone();
    check(&doc);
    assert!(doc
        .edit_stock_top_color(0, Vec3::new(0.23, 0.25, 0.27))
        .unwrap());
    assert_eq!(doc.world.meshes[TOP].vertices, held[TOP].vertices);
    check(&doc);
    assert!(doc.undo().unwrap());
    assert_eq!(doc.world.meshes, held);
    check(&doc);

    let now = Instant::now();
    let transport = doc.preview.stock_top_state().unwrap();
    assert!(doc
        .stock_transport(
            0,
            transport,
            StockTransportAction::Play(StockTopLoop::Run),
            now
        )
        .unwrap());
    let pending = doc.tick_stock(0, now).unwrap().unwrap();
    assert_ne!(doc.world.meshes[TOP].vertices, held[TOP].vertices);
    check(&doc);
    doc.rollback_stock(pending).unwrap();
    assert_eq!(doc.world.meshes, held);
    assert!(!doc.preview.stock_playing());
    check(&doc);
    apply(&mut doc, HeldStockTopPose::Bind);
    assert_eq!(doc.world.meshes[TOP], bin);
    check(&doc);
}

#[test]
fn invalid_painted_role_or_cold_replacement_never_commit_partial_sample() {
    let texture = fixture(false);
    let mut doc = document(Some(texture));
    apply(&mut doc, HeldStockTopPose::Walk40);
    let shown = doc.preview.stock_top_view().unwrap();
    let before = doc.world.meshes.clone();
    let fresh = fixture(false);
    assert_eq!(fresh.decode_entries(), 0);
    let attachment = doc.scene.stock_athletic_top.as_mut().unwrap();
    let old = attachment.texture.replace(fresh.clone()).unwrap();
    assert!(doc
        .hold_stock_top(0, shown, HeldStockTopPose::Run45)
        .is_err());
    assert_eq!(fresh.decode_entries(), 0);
    assert_eq!(doc.preview.stock_top_view(), Some(shown));
    assert_eq!(doc.world.meshes, before);
    doc.scene.stock_athletic_top.as_mut().unwrap().texture = Some(old);
    for n in 0..3 {
        // Mutations are on real retained slots and must leave the last body,
        // pose token and image unchanged; no fallback to unpainted rendering.
        match n {
            0 => doc.world.meshes[TOP].paint.as_mut().unwrap().alpha_cutoff = Some(0.5),
            1 => doc.world.meshes[TOP].uv[0].x += 0.001,
            _ => {
                let corner = 1920 * 3;
                let painted = &mut doc.world.meshes[TOP];
                painted.indices[corner] = source(painted.indices[corner] as usize) as u32;
            }
        }
        let invalid = doc.world.meshes.clone();
        assert!(doc
            .hold_stock_top(0, shown, HeldStockTopPose::Run45)
            .is_err());
        assert_eq!(doc.preview.stock_top_view(), Some(shown));
        assert_eq!(doc.world.meshes, invalid);
        // Repair only the fault in-place and keep the same retained pair.
        match n {
            0 => doc.world.meshes[TOP].paint.as_mut().unwrap().alpha_cutoff = None,
            1 => doc.world.meshes[TOP].uv[0] = before[TOP].uv[0],
            _ => doc.world.meshes[TOP].indices[1920 * 3] = before[TOP].indices[1920 * 3],
        }
        assert_eq!(doc.world.meshes, before);
    }
    assert!(doc
        .hold_stock_top(0, shown, HeldStockTopPose::Run45)
        .unwrap());
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
fn verify_cli_snapshot_relocation(pattern: &[u8], edge: usize) {
    use std::{fs, path::PathBuf, time::SystemTime};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let scratch = std::env::temp_dir().join(format!(
        "rozz-top-cli-view-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    fs::create_dir(&scratch).unwrap();
    let scratch = Cleanup(scratch);
    let source = scratch.0.join("original.scene.json");
    let png = scratch.0.join("imported.png");
    let output = scratch.0.join("with-top.scene.json");
    let moved_dir = scratch.0.join("portable");
    fs::create_dir(&moved_dir).unwrap();
    let original = include_bytes!("../examples/human-stock-top.scene.json");
    fs::write(&source, original).unwrap();
    fs::write(&png, pattern).unwrap();

    let args = [
        "--scene",
        source.to_str().unwrap(),
        "--png",
        png.to_str().unwrap(),
        "--out",
        output.to_str().unwrap(),
    ]
    .map(str::to_owned);
    crate::stock_top_texture_command::run(&args).unwrap();
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(fs::read(&png).unwrap(), pattern);
    let moved = moved_dir.join("only.scene.json");
    fs::rename(output, &moved).unwrap();
    fs::remove_file(png).unwrap();

    let open = ["window", "--scene", moved.to_str().unwrap()].map(str::to_owned);
    let mut actual = Document::from_window_input(
        crate::window_input(&crate::Options::parse(&open).unwrap()).unwrap(),
    )
    .unwrap();
    let mut expected = document(Some(StockTopTexture::from_png(pattern.to_vec()).unwrap()));
    let mut plain = document(None);
    let mut editor = Renderer::new();
    let mut control = Renderer::new();
    let mut untextured = Renderer::new();
    for pose in [
        HeldStockTopPose::Bind,
        HeldStockTopPose::Walk40,
        HeldStockTopPose::Run45,
    ] {
        for doc in [&mut actual, &mut expected, &mut plain] {
            apply(doc, pose);
        }
        same_geometry(&plain, &actual);
        let paint = actual.world.meshes[TOP].paint.as_ref().unwrap();
        assert_eq!(paint.image.bytes(), pattern);
        assert_eq!(paint.image.pixels().unwrap().extent(), [edge, edge]);
        for i in 0..2 {
            let cam = camera(i);
            editor.render(&actual.world, &cam, SIZE.0, SIZE.1).unwrap();
            control
                .render(&expected.world, &cam, SIZE.0, SIZE.1)
                .unwrap();
            untextured
                .render(&plain.world, &cam, SIZE.0, SIZE.1)
                .unwrap();
            assert_eq!(editor.pixels(), control.pixels(), "{pose:?}/{i}");
            assert_ne!(editor.pixels(), untextured.pixels(), "{pose:?}/{i}");
        }
    }
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[test]
fn cli_snapshot_relocated_without_png_renders_native_held_poses() {
    verify_cli_snapshot_relocation(include_bytes!("../examples/stock-top-pattern-64.png"), 64);
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[test]
fn larger_atlas_snapshot_relocated_without_png_renders_native_held_poses() {
    verify_cli_snapshot_relocation(include_bytes!("../examples/stock-top-detail-256.png"), 256);
}

#[test]
#[ignore = "quality witness: close-up and full-body moving textured poses"]
fn authored_detail_motion_and_close_quality_witness() {
    // All screen-space error here is an offscreen control using linearized
    // displayed RGB, not the original material or an instrumented monitor.
    let high_texture =
        StockTopTexture::from_png(include_bytes!("../examples/stock-top-detail-256.png").to_vec())
            .unwrap();
    let low_texture =
        StockTopTexture::from_png(include_bytes!("../examples/stock-top-detail-64.png").to_vec())
            .unwrap();
    let mut white = document(Some(fixture(true)));
    let low_start = Instant::now();
    let mut low = document(Some(low_texture.clone()));
    let low_open = low_start.elapsed();
    let high_start = Instant::now();
    let mut high = document(Some(high_texture.clone()));
    let high_open = high_start.elapsed();
    for doc in [&mut high, &mut low, &mut white] {
        assert!(doc.edit_stock_top_color(0, Vec3::ONE).unwrap());
    }
    let image = high_texture.image().unwrap();
    let pixels = image.pixels().unwrap();
    assert_eq!(pixels.extent(), [256, 256]);
    assert_eq!(high_texture.decode_entries(), 1);
    let small = low_texture.image().unwrap();
    println!(
        "detail_payload retained_64={} retained_256={} doc_open_64_us={} doc_open_256_us={}",
        small.retained_bytes(),
        image.retained_bytes(),
        low_open.as_micros(),
        high_open.as_micros(),
    );
    let extent = SIZE;
    let (w, h) = extent;
    const GRID: u32 = 3;
    let close = Camera {
        eye: Vec3::new(0., 1.33, 1.9),
        target: Vec3::new(0., 1.33, 0.),
        fov_y_deg: 15.,
    };
    let full = Camera {
        eye: Vec3::new(0.0, 1.11, 3.40),
        target: Vec3::new(0.0, 0.89, 0.0),
        fov_y_deg: 37.0,
    };
    let mut hi = Renderer::new();
    let mut lo = Renderer::new();
    let mut flat = Renderer::new();
    let mut reference = Renderer::new();
    for r in [&mut hi, &mut lo] {
        r.enable_replay_phases();
    }
    let channels =
        |p: u32| -> [f64; 3] { [0, 8, 16].map(|shift| f64::from(srgb((p >> shift) as u8))) };
    let mut check = |label: &str,
                     cam: &Camera,
                     (high, low, white): (&Document, &Document, &Document),
                     bytes: Option<(&str, usize)>| {
        let mask_texture = high.world.meshes[TOP].paint.as_ref().unwrap();
        assert!(mask_texture.image.same_storage(image));
        assert!(std::ptr::eq(mask_texture.image.pixels().unwrap(), pixels));
        assert_eq!(high_texture.decode_entries(), 1);
        hi.render(&high.world, cam, w, h).unwrap();
        lo.render(&low.world, cam, w, h).unwrap();
        flat.render(&white.world, cam, w, h).unwrap();
        reference
            .render(&high.world, cam, w * GRID, h * GRID)
            .unwrap();
        assert!(hi.replay_frame().1.iter().map(|&v| v.to_bits()).eq(lo
            .replay_frame()
            .1
            .iter()
            .map(|&v| v.to_bits())));
        let width = w as usize;
        let height = h as usize;
        let mut high_mae = 0.0;
        let mut low_mae = 0.0;
        let mut compared = 0usize;
        let mut different = 0usize;
        let mut residual = vec![None; width * height];
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let idx = y * width + x;
                // Both inputs differ from white, and its 8-neighborhood does
                // too: don't score a geometric edge as texture aliasing.
                if ![-1isize, 0, 1].into_iter().all(|oy| {
                    [-1isize, 0, 1].into_iter().all(|ox| {
                        let j = ((y as isize + oy) as usize) * width + (x as isize + ox) as usize;
                        hi.pixels()[j] != flat.pixels()[j] && lo.pixels()[j] != flat.pixels()[j]
                    })
                }) {
                    continue;
                }
                let mut average = [0.; 3];
                let grid = GRID as usize;
                for sy in 0..grid {
                    for sx in 0..grid {
                        let px = (grid * y + sy) * grid * width + grid * x + sx;
                        for (value, sample) in
                            average.iter_mut().zip(channels(reference.pixels()[px]))
                        {
                            *value += sample / f64::from(GRID * GRID);
                        }
                    }
                }
                let high_rgb = channels(hi.pixels()[idx]);
                let low_rgb = channels(lo.pixels()[idx]);
                let hi_res: [f64; 3] = std::array::from_fn(|i| high_rgb[i] - average[i]);
                let lo_res: [f64; 3] = std::array::from_fn(|i| low_rgb[i] - average[i]);
                high_mae += hi_res.into_iter().map(f64::abs).sum::<f64>();
                low_mae += lo_res.into_iter().map(f64::abs).sum::<f64>();
                residual[idx] = Some([hi_res, lo_res]);
                different += usize::from(hi.pixels()[idx] != lo.pixels()[idx]);
                compared += 1;
            }
        }
        assert!(compared > 400, "{label}: {compared}");
        // Optional scratch captures for visual checks; never needed by users.
        if let Some((dir, index)) = bytes {
            let filename = std::path::Path::new(dir).join(format!("{index:02}.ppm"));
            let mut out = format!("P6\n{} {}\n255\n", 2 * w, h).into_bytes();
            for y in 0..height {
                for frame in [lo.pixels(), hi.pixels()] {
                    for &p in &frame[y * width..(y + 1) * width] {
                        out.extend([16, 8, 0].map(|shift| (p >> shift) as u8));
                    }
                }
            }
            std::fs::write(filename, out).unwrap();
        }
        let hi_score = high_mae / (3 * compared) as f64;
        let lo_score = low_mae / (3 * compared) as f64;
        println!("detail {label} compared={compared} different={different} high_mae={hi_score:.8} low_mae={lo_score:.8}");
        (hi_score, lo_score, different, residual)
    };
    let dump = std::env::var("RM_STOCK_DETAIL_DUMP").ok();
    let (hi_score, lo_score, different, _) = check(
        "close",
        &close,
        (&high, &low, &white),
        dump.as_deref().map(|d| (d, 0)),
    );
    assert!(different > 400 && hi_score < lo_score, "close-up reference");

    // Fixed time stamps select actual stock-loop authored frames.
    let mut scores = [0.0; 2];
    let mut temporal = [0.0; 2];
    let mut temporal_samples = 0usize;
    let mut frames = 0;
    for (n, (kind, tag)) in [(StockTopLoop::Walk, "walk"), (StockTopLoop::Run, "run")]
        .into_iter()
        .enumerate()
    {
        let origin = Instant::now();
        for doc in [&mut high, &mut low, &mut white] {
            let state = doc.preview.stock_top_state().unwrap();
            assert!(doc
                .stock_transport(0, state, StockTransportAction::Play(kind), origin)
                .unwrap());
        }
        let mut previous_residual: Option<Vec<_>> = None;
        for i in 0..6 {
            for doc in [&mut high, &mut low, &mut white] {
                assert!(doc
                    .tick_stock(0, origin + std::time::Duration::from_millis(34 * i))
                    .unwrap()
                    .is_some());
            }
            let name = format!("{tag}/{i}");
            let (hi_score, lo_score, _, residual) = check(
                &name,
                &full,
                (&high, &low, &white),
                dump.as_deref().map(|d| (d, 1 + n * 6 + i as usize)),
            );
            scores[0] += hi_score;
            scores[1] += lo_score;
            frames += 1;
            if let Some(previous) = previous_residual.replace(residual) {
                for (old, new) in previous
                    .into_iter()
                    .zip(previous_residual.as_ref().unwrap())
                {
                    if let (Some(a), Some(b)) = (old, new) {
                        temporal_samples += 3;
                        for ((old, new), ret) in a.into_iter().zip(b).zip(&mut temporal) {
                            *ret += old
                                .into_iter()
                                .zip(new)
                                .map(|(x, y)| (x - y).powi(2))
                                .sum::<f64>();
                        }
                    }
                }
            }
        }
    }
    println!(
        "full_body frames={frames} mean_high_mae={:.8} mean_low_mae={:.8}",
        scores[0] / f64::from(frames),
        scores[1] / f64::from(frames)
    );
    assert!(scores[0] < scores[1] && temporal_samples > 1000 && temporal[0] < temporal[1]);
    println!("full_body temporal_samples={temporal_samples} high_residual_rms={:.8} low_residual_rms={:.8}",
        (temporal[0] / temporal_samples as f64).sqrt(),
        (temporal[1] / temporal_samples as f64).sqrt(),
    );
}

fn swap_image(doc: &Document) -> &crate::texture::Image {
    &doc.world.meshes[TOP].paint.as_ref().unwrap().image
}

fn swap_mesh_buffers(doc: &Document) -> [(*const Vertex, *const u32, *const glam::Vec2); 2] {
    [BODY, TOP].map(|i| {
        let mesh = &doc.world.meshes[i];
        (
            mesh.vertices.as_ptr(),
            mesh.indices.as_ptr(),
            mesh.uv.as_ptr(),
        )
    })
}

fn swap_raster_color_only(before: &Document, after: &Document) {
    let mut r = Renderer::new();
    r.enable_replay_phases();
    let depth_bits =
        |r: &Renderer| -> Vec<u32> { r.replay_frame().1.iter().map(|d| d.to_bits()).collect() };
    let mut no_top = before.world.clone();
    assert_eq!(no_top.meshes.len(), TOP + 1);
    no_top.meshes.pop().unwrap();
    for i in 0..2 {
        let cam = camera(i);
        r.render(&before.world, &cam, SIZE.0, SIZE.1).unwrap();
        let rgb = r.pixels().to_vec();
        let old_depth = depth_bits(&r);
        r.render(&no_top, &cam, SIZE.0, SIZE.1).unwrap();
        let naked_depth = depth_bits(&r);
        r.render(&after.world, &cam, SIZE.0, SIZE.1).unwrap();
        assert_eq!(depth_bits(&r), old_depth);
        // Both views draw OPAQUE top last. It cannot own equal-depth ties,
        // so removing it identifies garment coverage without RGB guesses.
        let mut changed = 0;
        for (index, (now, old)) in r.pixels().iter().zip(&rgb).enumerate() {
            if now != old {
                assert_ne!(
                    old_depth[index], naked_depth[index],
                    "view {i}, pixel {index}"
                );
                changed += 1;
            }
        }
        assert!(changed >= 8, "swap did not visibly recolor view {i}");
    }
}

#[test]
fn live_texture_swap_keeps_run_clock_and_repaints_only_the_opaque_top() {
    verify_live_texture_swap(StockTopLoop::Run);
}

#[test]
fn live_texture_swap_keeps_walk_clock_and_repaints_only_the_opaque_top() {
    verify_live_texture_swap(StockTopLoop::Walk);
}

fn verify_live_texture_swap(clip: StockTopLoop) {
    use std::time::Duration;

    let old_texture = fixture(false);
    let fresh =
        StockTopTexture::from_png(include_bytes!("../examples/stock-top-detail-256.png").to_vec())
            .unwrap();
    let mut doc = document(Some(old_texture.clone()));
    let mut control = document(Some(old_texture.clone()));
    let start = Instant::now();
    for d in [&mut doc, &mut control] {
        let state = d.preview.stock_top_state().unwrap();
        assert!(d
            .stock_transport(0, state, StockTransportAction::Play(clip), start)
            .unwrap());
        assert!(d.tick_stock(0, start).unwrap().is_some());
        assert!(d
            .tick_stock(0, start + Duration::from_millis(600))
            .unwrap()
            .is_some());
    }
    let shown = doc.preview.stock_top_state().unwrap();
    let revision = doc.view_revision();
    let buffers = swap_mesh_buffers(&doc);
    assert_eq!(fresh.decode_entries(), 0);
    assert!(doc.edit_stock_top_texture(0, fresh.clone()).unwrap());
    assert!(doc.dirty() && doc.can_undo() && !doc.can_redo());
    assert_ne!(doc.view_revision(), revision);
    let edited = doc.preview.stock_top_state().unwrap();
    assert_eq!(edited.raster.sample, shown.raster.sample);
    assert_eq!(edited.transport, shown.transport);
    assert_eq!(edited.lifetime, shown.lifetime);
    assert!(doc.preview.stock_playing());
    assert_eq!(swap_mesh_buffers(&doc), buffers);
    assert_eq!(&doc.world.meshes[..TOP], &control.world.meshes[..TOP]);
    let a = &doc.world.meshes[TOP];
    let b = &control.world.meshes[TOP];
    assert!(a
        .vertices
        .iter()
        .copied()
        .map(bits)
        .eq(b.vertices.iter().copied().map(bits)));
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.uv, b.uv);
    assert_eq!(a.material, b.material);
    assert!(swap_image(&doc).same_storage(fresh.image().unwrap()));
    assert_eq!(swap_image(&doc).pixels().unwrap().extent(), [256, 256]);
    assert_eq!(fresh.decode_entries(), 1);
    swap_raster_color_only(&control, &doc);

    let next = start + Duration::from_millis(691);
    for d in [&mut doc, &mut control] {
        assert!(d.tick_stock(0, next).unwrap().is_some());
    }
    let later = doc.preview.stock_top_state().unwrap();
    assert_eq!(
        later.raster.sample,
        control.preview.stock_top_view().unwrap().sample
    );
    assert_ne!(later.raster.sample, shown.raster.sample);
    assert_eq!(later.transport, shown.transport);
    let new_meshes = doc.world.meshes.clone();
    assert!(doc.undo().unwrap());
    assert_eq!(doc.view_revision(), revision);
    assert!(!doc.dirty() && !doc.can_undo() && doc.can_redo());
    assert_eq!(doc.world.meshes, control.world.meshes);
    assert!(swap_image(&doc).same_storage(old_texture.image().unwrap()));
    assert!(doc.redo().unwrap());
    assert_eq!(doc.world.meshes, new_meshes);
    assert!(swap_image(&doc).same_storage(fresh.image().unwrap()));
    assert_eq!(fresh.decode_entries(), 1);
    assert_eq!(swap_mesh_buffers(&doc), buffers);
    let after_history = doc.preview.stock_top_state().unwrap();
    assert_eq!(after_history.raster.sample, later.raster.sample);
    assert_eq!(after_history.lifetime, later.lifetime);
    assert_eq!(after_history.transport, later.transport);
}

#[test]
fn paused_texture_swap_with_late_alpha_error_or_identical_bytes_is_atomic() {
    let source = fixture(false);
    let mut doc = document(Some(source.clone()));
    apply(&mut doc, HeldStockTopPose::Run45);
    // Leave a real redo branch: a rejected or no-op texture edit must not
    // erase it, add an undo entry, or mark the project dirty.
    assert!(doc.edit_stock_top_color(0, Vec3::splat(0.5)).unwrap());
    assert!(doc.undo().unwrap());
    let revision = doc.view_revision();
    let view = doc.preview.stock_top_state().unwrap();
    let meshes = doc.world.meshes.clone();
    let scene = serde_json::to_vec(&doc.scene).unwrap();
    let pointers = swap_mesh_buffers(&doc);
    let mut r = Renderer::new();
    r.enable_replay_phases();
    let cam = camera(0);
    r.render(&doc.world, &cam, SIZE.0, SIZE.1).unwrap();
    let rgb = r.pixels().to_vec();
    let depth = r.replay_frame().1.to_vec();

    let mut png = Vec::new();
    {
        let mut pixels = vec![255; 128 * 128 * 4];
        *pixels.last_mut().unwrap() = 254;
        let mut encoder = png::Encoder::new(&mut png, 128, 128);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&pixels).unwrap();
        writer.finish().unwrap();
    }
    let bad = StockTopTexture::from_png(png).expect("valid metadata, bad decoded alpha");
    assert_eq!(bad.decode_entries(), 0);
    assert!(doc.edit_stock_top_texture(1, bad.clone()).is_err());
    assert_eq!(bad.decode_entries(), 0, "wrong owner must not inflate");
    assert!(doc.edit_stock_top_texture(0, bad.clone()).is_err());
    assert_eq!(bad.decode_entries(), 1, "fail on actual opacity validation");

    let equal = StockTopTexture::from_png(source.image().unwrap().bytes().to_vec()).unwrap();
    assert!(!doc.edit_stock_top_texture(0, equal.clone()).unwrap());
    assert_eq!(
        equal.decode_entries(),
        0,
        "identical bytes are a true no-op"
    );
    assert_eq!(doc.view_revision(), revision);
    assert_eq!(doc.preview.stock_top_state(), Some(view));
    assert!(!doc.preview.stock_playing());
    assert!(!doc.dirty() && !doc.can_undo() && doc.can_redo());
    assert_eq!(doc.world.meshes, meshes);
    assert_eq!(swap_mesh_buffers(&doc), pointers);
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), scene);
    assert!(swap_image(&doc).same_storage(source.image().unwrap()));
    r.render(&doc.world, &cam, SIZE.0, SIZE.1).unwrap();
    assert_eq!(r.pixels(), rgb);
    assert!(r
        .replay_frame()
        .1
        .iter()
        .map(|d| d.to_bits())
        .eq(depth.iter().map(|d| d.to_bits())));
}

#[test]
fn saved_texture_swap_reopens_in_bind_and_exports_the_replacement_png_without_sidecars() {
    use std::{
        fs,
        path::{Path, PathBuf},
        time::SystemTime,
    };

    struct Room(PathBuf);
    impl Drop for Room {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let scratch = Room(std::env::temp_dir().join(format!(
        "rozz-top-swap-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    )));
    fs::create_dir(&scratch.0).unwrap();
    let project = scratch.0.join("project.scene.json");
    let loose = scratch.0.join("loose.png");
    let png = include_bytes!("../examples/stock-top-detail-256.png");
    fs::write(&loose, png).unwrap();
    let original_doc = document(Some(fixture(false)));
    let original = serde_json::to_vec(&original_doc.scene).unwrap();
    fs::write(&project, &original).unwrap();
    let open = |path: &Path| {
        let opts = ["window", "--scene", path.to_str().unwrap()].map(str::to_owned);
        Document::from_window_input(
            crate::window_input(&crate::Options::parse(&opts).unwrap()).unwrap(),
        )
        .unwrap()
    };
    let mut doc = open(&project);
    apply(&mut doc, HeldStockTopPose::Walk40);
    let state = doc.preview.stock_top_state().unwrap();
    let replacement = StockTopTexture::from_png(fs::read(&loose).unwrap()).unwrap();
    assert!(doc.edit_stock_top_texture(0, replacement.clone()).unwrap());
    assert_eq!(fs::read(&project).unwrap(), original);
    assert_eq!(fs::read(&loose).unwrap(), png);
    assert_eq!(doc.save().unwrap(), project);
    let now = doc.preview.stock_top_state().unwrap();
    assert_eq!(now.raster.sample, state.raster.sample);
    assert_eq!(now.transport, state.transport);
    assert!(!doc.dirty() && !doc.preview.stock_playing());
    let mut expected = original_doc.scene.clone();
    expected.stock_athletic_top.as_mut().unwrap().texture = Some(replacement);
    assert_eq!(
        Scene::parse(&fs::read_to_string(&project).unwrap()).unwrap(),
        expected
    );

    let portable = scratch.0.join("portable");
    fs::create_dir(&portable).unwrap();
    let moved = portable.join("moved.scene.json");
    fs::copy(&project, &moved).unwrap();
    fs::remove_file(loose).unwrap();
    let disk = fs::read(&moved).unwrap();
    let reopened = open(&moved);
    assert_eq!(reopened.scene, expected);
    assert_eq!(
        reopened.preview.stock_top_view().unwrap().sample.held(),
        Some(HeldStockTopPose::Bind)
    );
    assert!(!reopened.preview.stock_playing() && !reopened.can_undo() && !reopened.dirty());
    assert_eq!(swap_image(&reopened).bytes(), png);
    assert_eq!(reopened.world.meshes[BODY], original_doc.world.meshes[BODY]);
    assert_eq!(
        reopened.world.meshes[TOP].vertices,
        original_doc.world.meshes[TOP].vertices
    );

    let assert_export = |scene: &Path, output: &Path, png: &[u8], edge: usize| {
        let export = [
            "export-animation",
            "--scene",
            scene.to_str().unwrap(),
            "--actor",
            "adult_manikin",
            "--clip",
            "walk",
            "--fps",
            "60",
            "--stock-top-textured",
            "--out",
            output.to_str().unwrap(),
        ]
        .map(str::to_owned);
        let opts = crate::Options::parse(&export).unwrap();
        let reply: serde_json::Value =
            serde_json::from_str(&crate::execute(&opts).unwrap()).unwrap();
        assert_eq!(reply["garment"]["texture"]["width"], edge);
        assert_eq!(reply["garment"]["texture"]["height"], edge);
        assert_eq!(reply["garment"]["texture"]["embedded_bytes"], png.len());
        let glb = fs::read(output).unwrap();
        let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        assert_eq!(&glb[..4], b"glTF");
        assert_eq!(&glb[16..20], b"JSON");
        assert_eq!(&glb[24 + len..28 + len], b"BIN\0");
        let d: serde_json::Value = serde_json::from_slice(&glb[20..20 + len]).unwrap();
        let image = &d["images"][0];
        assert!(image.get("uri").is_none());
        let view = &d["bufferViews"][image["bufferView"].as_u64().unwrap() as usize];
        let start = 28 + len + view["byteOffset"].as_u64().unwrap() as usize;
        let size = view["byteLength"].as_u64().unwrap() as usize;
        assert_eq!(&glb[start..start + size], png);
    };
    assert_export(&moved, &portable.join("walk.glb"), png, 256);

    assert!(doc.undo().unwrap());
    assert!(doc.dirty() && doc.can_redo());
    assert_eq!(
        doc.preview.stock_top_state().unwrap().raster.sample,
        state.raster.sample
    );
    assert_eq!(doc.save().unwrap(), project);
    assert_eq!(
        Scene::parse(&fs::read_to_string(&project).unwrap()).unwrap(),
        original_doc.scene
    );
    assert_export(
        &project,
        &scratch.0.join("undone.glb"),
        swap_image(&original_doc).bytes(),
        64,
    );
    assert_eq!(fs::read(&moved).unwrap(), disk);
    assert_eq!(fs::read_dir(portable).unwrap().count(), 2);
}

#[test]
fn texture_swap_charges_final_scene_budget_before_inflating_and_keeps_generic_images() {
    fn solid(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, width, height);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_image_data(&vec![111; width as usize * height as usize * 3])
                .unwrap();
            writer.finish().unwrap();
        }
        bytes
    }
    let solid_fast = |width: u32, height: u32| {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, width, height);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_compression(png::Compression::Fast);
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_image_data(&vec![111; width as usize * height as usize * 3])
                .unwrap();
            writer.finish().unwrap();
        }
        bytes
    };
    let old = fixture(false);
    let mut scene = document(Some(old.clone())).scene;
    scene.images = [4096, 4096, 4096, 4094]
        .map(|height| crate::texture::Image::new(solid_fast(8192, height)).unwrap())
        .into();
    let generic = scene.images.clone();
    let mut doc = Document::new(scene, None).unwrap();
    let too_large = StockTopTexture::from_png(solid(256, 256)).unwrap();
    let at_limit = StockTopTexture::from_png(solid(128, 128)).unwrap();
    let revision = doc.view_revision();
    let state = doc.preview.stock_top_state();
    let buffers = swap_mesh_buffers(&doc);
    let result = doc
        .edit_stock_top_texture(0, too_large.clone())
        .unwrap_err();
    assert!(result.to_string().contains("texture_budget"), "{result}");
    assert_eq!(too_large.decode_entries(), 0);
    assert_eq!(doc.view_revision(), revision);
    assert_eq!(doc.preview.stock_top_state(), state);
    assert!(!doc.dirty() && !doc.can_undo() && !doc.can_redo());
    assert!(swap_image(&doc).same_storage(old.image().unwrap()));
    // The four generic images plus 128² exactly reach the scene texel cap.
    assert!(doc.edit_stock_top_texture(0, at_limit.clone()).unwrap());
    assert_eq!(at_limit.decode_entries(), 1);
    assert!(swap_image(&doc).same_storage(at_limit.image().unwrap()));
    assert_eq!(doc.preview.stock_top_state(), state);
    assert_eq!(swap_mesh_buffers(&doc), buffers);
    assert_eq!(doc.scene.images.len(), 4);
    assert!(doc
        .scene
        .images
        .iter()
        .zip(generic)
        .all(|(a, b)| a.same_storage(&b)));
}

#[test]
fn background_texture_reload_preserves_old_paint_until_it_can_commit_to_the_latest_run_key() {
    use crate::desktop::stock_top_loader::StockTopLoader;
    use std::{
        sync::{mpsc::sync_channel, Mutex},
        time::Duration,
    };

    let old = fixture(false);
    let next =
        StockTopTexture::from_png(include_bytes!("../examples/stock-top-detail-256.png").to_vec())
            .unwrap();
    let observed = next.clone();
    let mut doc = document(Some(old.clone()));
    let mut control = document(Some(old.clone()));
    let start = Instant::now();
    for d in [&mut doc, &mut control] {
        let state = d.preview.stock_top_state().unwrap();
        assert!(d
            .stock_transport(
                0,
                state,
                StockTransportAction::Play(StockTopLoop::Run),
                start
            )
            .unwrap());
        assert!(d.tick_stock(0, start).unwrap().is_some());
        assert!(d
            .tick_stock(0, start + Duration::from_millis(330))
            .unwrap()
            .is_some());
    }
    let issued = doc.preview.stock_top_state().unwrap();
    let revision = doc.view_revision();
    let first_vertices = doc.world.meshes[TOP].vertices.clone();
    let (lease, work) = doc.begin_stock_top_reload(0, issued.raster).unwrap();
    let (ready, ready_rx) = sync_channel(0);
    let (release, release_rx) = sync_channel(0);
    let gate = Mutex::new(release_rx);
    let mut loader = StockTopLoader::with_reader("test atlas.png", move |path| {
        assert_eq!(path, "test atlas.png");
        ready.send(()).unwrap();
        gate.lock().unwrap().recv().unwrap();
        Ok(next.clone())
    });
    let token = loader.start(work).unwrap().unwrap();
    ready_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let (_, duplicate) = control
        .begin_stock_top_reload(0, control.preview.stock_top_view().unwrap())
        .unwrap();
    assert!(loader.start(duplicate).unwrap().is_none());
    assert!(loader.is_busy() && loader.poll().is_none());

    // Worker cannot enter the decoder until after the model advances and
    // presents the old paint at a different exact stock animation key.
    assert_eq!(observed.decode_entries(), 0);
    let now = start + Duration::from_millis(600);
    for d in [&mut doc, &mut control] {
        assert!(d.tick_stock(0, now).unwrap().is_some());
    }
    let current = doc.preview.stock_top_state().unwrap();
    let buffers = swap_mesh_buffers(&doc);
    assert_ne!(current.raster.sample, issued.raster.sample);
    assert_ne!(doc.world.meshes[TOP].vertices, first_vertices);
    assert_eq!(current.transport, issued.transport);
    assert_eq!(current.lifetime, issued.lifetime);
    assert_eq!(doc.view_revision(), revision);
    assert_eq!(doc.world.meshes, control.world.meshes);
    assert!(swap_image(&doc).same_storage(old.image().unwrap()));
    assert!(!doc.dirty() && !doc.can_undo());
    release.send(()).unwrap();
    let event = loader.wait_event(Duration::from_secs(10)).unwrap();
    assert_eq!(event.token, token);
    assert!(!loader.is_busy() && loader.poll().is_none());
    let prepared = event.result.unwrap();
    assert_eq!(observed.decode_entries(), 1);
    assert!(swap_image(&doc).same_storage(old.image().unwrap()));
    assert_eq!(doc.preview.stock_top_state(), Some(current));

    assert!(doc
        .finish_stock_top_reload(0, current.raster, lease, prepared)
        .unwrap());
    assert_eq!(doc.preview.stock_top_state(), Some(current));
    assert_eq!(swap_mesh_buffers(&doc), buffers);
    assert_eq!(&doc.world.meshes[..TOP], &control.world.meshes[..TOP]);
    let a = &doc.world.meshes[TOP];
    let b = &control.world.meshes[TOP];
    assert!(a
        .vertices
        .iter()
        .copied()
        .map(bits)
        .eq(b.vertices.iter().copied().map(bits)));
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.uv, b.uv);
    assert_eq!(a.material, b.material);
    assert!(swap_image(&doc).same_storage(observed.image().unwrap()));
    assert!(doc.dirty() && doc.can_undo() && !doc.can_redo());
    swap_raster_color_only(&control, &doc);
    assert!(doc.undo().unwrap());
    assert!(!doc.can_undo() && doc.can_redo() && !doc.dirty());
    assert_eq!(doc.world.meshes, control.world.meshes);
    assert!(doc.redo().unwrap());
    assert_eq!(doc.preview.stock_top_state(), Some(current));
    assert_eq!(swap_mesh_buffers(&doc), buffers);
    assert_eq!(observed.decode_entries(), 1);
}

#[test]
fn background_reload_rejects_mismatched_results_and_stale_document_edits() {
    let old = fixture(false);
    let mut doc = document(Some(old.clone()));
    apply(&mut doc, HeldStockTopPose::Walk40);
    let shown = doc.preview.stock_top_view().unwrap();
    let pixels = include_bytes!("../examples/stock-top-detail-256.png");
    let start_scene = serde_json::to_vec(&doc.scene).unwrap();
    let start_revision = doc.view_revision();
    let mesh = doc.world.meshes.clone();
    let (a, work_a) = doc.begin_stock_top_reload(0, shown).unwrap();
    let (b, work_b) = doc.begin_stock_top_reload(0, shown).unwrap();
    let prepared_a = work_a
        .decode(StockTopTexture::from_png(pixels.to_vec()).unwrap())
        .unwrap();
    let prepared_b = work_b
        .decode(StockTopTexture::from_png(pixels.to_vec()).unwrap())
        .unwrap();
    assert!(doc
        .finish_stock_top_reload(0, shown, b, prepared_a)
        .is_err());
    assert!(doc
        .finish_stock_top_reload(0, shown, a, prepared_b)
        .is_err());
    assert_eq!(doc.view_revision(), start_revision);
    assert_eq!(doc.world.meshes, mesh);
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), start_scene);
    assert!(!doc.can_undo() && !doc.dirty());

    let (lease, work) = doc.begin_stock_top_reload(0, shown).unwrap();
    let ready = work
        .decode(StockTopTexture::from_png(pixels.to_vec()).unwrap())
        .unwrap();
    assert!(doc.edit_stock_top_color(0, Vec3::splat(0.375)).unwrap());
    let edited = doc.world.meshes.clone();
    let revision = doc.view_revision();
    assert!(doc.finish_stock_top_reload(0, shown, lease, ready).is_err());
    assert_eq!(doc.preview.stock_top_view(), Some(shown));
    assert_eq!(doc.view_revision(), revision);
    assert_eq!(doc.world.meshes, edited);
    assert!(swap_image(&doc).same_storage(old.image().unwrap()));
    assert!(doc.undo().unwrap());
    assert!(!doc.can_undo() && !doc.dirty());

    // Undo then Redo returns the exact same public revision, sample, and
    // image identity, but a pending job from before that trip is still stale.
    assert!(doc.redo().unwrap());
    let revisited = doc.view_revision();
    assert_eq!(revisited, revision);
    let (aba, work) = doc.begin_stock_top_reload(0, shown).unwrap();
    let ready = work
        .decode(StockTopTexture::from_png(pixels.to_vec()).unwrap())
        .unwrap();
    assert!(doc.undo().unwrap());
    assert_eq!(doc.view_revision(), start_revision);
    assert!(doc.redo().unwrap());
    assert_eq!(doc.view_revision(), revisited);
    assert_eq!(doc.preview.stock_top_view(), Some(shown));
    assert_eq!(doc.world.meshes, edited);
    assert!(doc.finish_stock_top_reload(0, shown, aba, ready).is_err());
    assert_eq!(doc.world.meshes, edited);
    assert!(swap_image(&doc).same_storage(old.image().unwrap()));
    assert!(doc.undo().unwrap());
    assert!(!doc.can_undo() && doc.can_redo() && !doc.dirty());
}

#[test]
fn background_reload_rejects_aggregate_and_project_size_before_any_decode() {
    use crate::scene::{Geometry, MAX_SCENE_BYTES};

    let old = fixture(false);
    let candidate =
        StockTopTexture::from_png(include_bytes!("../examples/stock-top-detail-256.png").to_vec())
            .unwrap();
    let base = document(Some(old.clone())).scene;
    let mut images_full = base.clone();
    let solid = |height| {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, 8192, height);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_compression(png::Compression::Fast);
            let mut out = encoder.write_header().unwrap();
            out.write_image_data(&vec![111; 8192 * height as usize * 3])
                .unwrap();
            out.finish().unwrap();
        }
        crate::texture::Image::new(bytes).unwrap()
    };
    images_full.images = [4096, 4096, 4096, 4094].map(solid).into();

    // Fill most of the real 48 MiB compact save limit with an ancillary PNG
    // chunk plus an ordinary valid packed mesh within MAX_TRIANGLES.
    let mut save_full = base;
    let pad_bytes = {
        let seed = {
            let mut bytes = Vec::new();
            let mut encoder = png::Encoder::new(&mut bytes, 1, 1);
            encoder.set_color(png::ColorType::Rgb);
            let mut out = encoder.write_header().unwrap();
            out.write_image_data(&[111, 111, 111]).unwrap();
            out.finish().unwrap();
            bytes
        };
        let exact = 35 * 1024 * 1024;
        let ins = seed.len() - 12;
        let chunk_bytes = exact - seed.len() - 12;
        let mut out = Vec::with_capacity(exact);
        out.extend_from_slice(&seed[..ins]);
        out.extend_from_slice(&(chunk_bytes as u32).to_be_bytes());
        let crc_at = out.len();
        out.extend_from_slice(b"tEXtComment\0");
        out.resize(crc_at + 4 + chunk_bytes, b'x');
        let crc = crc32fast::hash(&out[crc_at..]);
        out.extend_from_slice(&crc.to_be_bytes());
        out.extend_from_slice(&seed[ins..]);
        out
    };
    save_full.images = vec![crate::texture::Image::new(pad_bytes).unwrap()];
    let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
    const SEED_TRIANGLES: usize = 10_000;
    save_full.objects[1].geometry = Geometry::MeshPacked {
        positions: triangle.repeat(SEED_TRIANGLES),
        indices: (0..3 * SEED_TRIANGLES as u32).collect(),
        normals: Vec::new(),
        uv: Vec::new(),
    };
    let seed_size = serde_json::to_vec(&save_full).unwrap().len();
    let more = (MAX_SCENE_BYTES - 2048 - seed_size) / 66;
    let Geometry::MeshPacked {
        positions, indices, ..
    } = &mut save_full.objects[1].geometry
    else {
        unreachable!()
    };
    positions.extend(triangle.repeat(more));
    indices.extend(3 * SEED_TRIANGLES as u32..positions.len() as u32);
    let final_size = serde_json::to_vec(&save_full).unwrap().len();
    assert!((MAX_SCENE_BYTES - 4096..=MAX_SCENE_BYTES).contains(&final_size));
    let mut expected_too_large = save_full.clone();
    expected_too_large
        .stock_athletic_top
        .as_mut()
        .unwrap()
        .texture = Some(candidate.clone());
    assert_eq!(
        expected_too_large.check_save_size().unwrap_err().code,
        "budget_exceeded"
    );

    for (scene, code) in [
        (images_full, "texture_budget"),
        (save_full, "budget_exceeded"),
    ] {
        let doc = Document::new(scene, None).unwrap();
        let displayed = doc.preview.stock_top_view().unwrap();
        let revision = doc.view_revision();
        let before = serde_json::to_vec(&doc.scene).unwrap();
        let (_, work) = doc.begin_stock_top_reload(0, displayed).unwrap();
        let error = work
            .decode(candidate.clone())
            .expect_err("over-budget candidate");
        assert_eq!(error.code, code);
        assert_eq!(candidate.decode_entries(), 0);
        assert_eq!(doc.view_revision(), revision);
        assert_eq!(doc.preview.stock_top_view(), Some(displayed));
        assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), before);
        assert!(!doc.can_undo() && !doc.dirty());
        assert!(swap_image(&doc).same_storage(old.image().unwrap()));
    }
}

#[test]
fn background_reloaded_atlas_follows_a_moved_save_copy_into_textured_glb() {
    use std::{fs, path::PathBuf, time::SystemTime};

    struct Room(PathBuf);
    impl Drop for Room {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    struct AutoRemove(PathBuf);
    impl Drop for AutoRemove {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let room = Room(std::env::temp_dir().join(format!(
        "rozz-background-copy-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    )));
    fs::create_dir(&room.0).unwrap();
    let mut doc = document(Some(fixture(false)));
    apply(&mut doc, HeldStockTopPose::Walk40);
    let displayed = doc.preview.stock_top_view().unwrap();
    let pixels = include_bytes!("../examples/stock-top-detail-256.png");
    let (lease, work) = doc.begin_stock_top_reload(0, displayed).unwrap();
    let ready = work
        .decode(StockTopTexture::from_png(pixels.to_vec()).unwrap())
        .unwrap();
    assert!(doc
        .finish_stock_top_reload(0, displayed, lease, ready)
        .unwrap());
    let saved = AutoRemove(doc.save_copy().unwrap());
    assert_eq!(doc.preview.stock_top_view(), Some(displayed));
    assert!(!doc.dirty());
    let moved = room.0.join("only project.scene.json");
    // Save Copy creates a unique file in the process directory. Copy and
    // remove that file so this works even when /tmp is on another volume.
    fs::copy(&saved.0, &moved).unwrap();
    fs::remove_file(&saved.0).unwrap();
    let opts = ["window", "--scene", moved.to_str().unwrap()].map(str::to_owned);
    let reopened = Document::from_window_input(
        crate::window_input(&crate::Options::parse(&opts).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        reopened.preview.stock_top_view().unwrap().sample.held(),
        Some(HeldStockTopPose::Bind)
    );
    assert_eq!(swap_image(&reopened).bytes(), pixels);
    let glb = room.0.join("run.glb");
    let args = [
        "export-animation",
        "--scene",
        moved.to_str().unwrap(),
        "--actor",
        "adult_manikin",
        "--clip",
        "run",
        "--fps",
        "60",
        "--stock-top-textured",
        "--out",
        glb.to_str().unwrap(),
    ]
    .map(str::to_owned);
    let export = crate::Options::parse(&args).unwrap();
    let reply: serde_json::Value = serde_json::from_str(&crate::execute(&export).unwrap()).unwrap();
    assert_eq!(reply["keys"], 47);
    assert_eq!(reply["garment"]["texture"]["embedded_bytes"], pixels.len());
    let bytes = fs::read(glb).unwrap();
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(&bytes[16..20], b"JSON");
    assert_eq!(&bytes[24 + len..28 + len], b"BIN\0");
    let meta: serde_json::Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    let image = &meta["images"][0];
    assert!(image.get("uri").is_none());
    let view = &meta["bufferViews"][image["bufferView"].as_u64().unwrap() as usize];
    let begin = 28 + len + view["byteOffset"].as_u64().unwrap() as usize;
    let count = view["byteLength"].as_u64().unwrap() as usize;
    assert_eq!(&bytes[begin..begin + count], pixels);
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 2);
}

#[test]
fn background_loader_cancels_a_held_reader_drains_and_recovers_after_raw_png_error() {
    use crate::{
        desktop::stock_top_loader::StockTopLoader, stock_top_texture_command::RELOAD_PNG_FLAG,
        texture::Fault,
    };
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc::sync_channel,
            Arc, Mutex,
        },
        time::Duration,
    };

    let old = fixture(false);
    let mut doc = document(Some(old.clone()));
    let displayed = doc.preview.stock_top_view().unwrap();
    let pixels = include_bytes!("../examples/stock-top-detail-256.png");
    let aborted = StockTopTexture::from_png(pixels.to_vec()).unwrap();
    let accepted = StockTopTexture::from_png(pixels.to_vec()).unwrap();
    let aborted_reader = aborted.clone();
    let accepted_reader = accepted.clone();
    let attempts = Arc::new(AtomicUsize::new(0));
    let reader_count = Arc::clone(&attempts);
    let (entered, entered_rx) = sync_channel(0);
    let (release, release_rx) = sync_channel(0);
    let gate = Mutex::new(release_rx);
    let mut corrupt = pixels.to_vec();
    *corrupt.last_mut().unwrap() ^= 1; // bad IEND CRC, before any inflate
    let mut loader = StockTopLoader::with_reader("same source.png", move |path| {
        assert_eq!(path, "same source.png");
        match reader_count.fetch_add(1, Ordering::SeqCst) {
            0 => {
                entered.send(()).unwrap();
                gate.lock().unwrap().recv().unwrap();
                Ok(aborted_reader.clone())
            }
            1 => StockTopTexture::from_png(corrupt.clone())
                .map_err(|Fault(code, why)| crate::error(code, RELOAD_PNG_FLAG, why)),
            2 => Ok(accepted_reader.clone()),
            n => panic!("unexpected loader start {n}"),
        }
    });
    let timeout = Duration::from_secs(10);
    let (_, work) = doc.begin_stock_top_reload(0, displayed).unwrap();
    let cancelled = loader.start(work).unwrap().unwrap();
    entered_rx.recv_timeout(timeout).unwrap();
    assert!(loader.cancel(cancelled));
    assert!(!loader.cancel(cancelled));
    let (_, blocked) = doc.begin_stock_top_reload(0, displayed).unwrap();
    assert!(loader.start(blocked).unwrap().is_none());
    assert!(loader.poll().is_none() && loader.is_busy());
    assert_eq!(attempts.load(Ordering::SeqCst), 1);
    release.send(()).unwrap();
    assert!(loader.wait_event(timeout).is_none());
    assert!(!loader.is_busy(), "cancellation must drain its terminal");
    assert_eq!(aborted.decode_entries(), 0);
    assert!(swap_image(&doc).same_storage(old.image().unwrap()));
    assert!(!doc.dirty() && !doc.can_undo());

    let (_, work) = doc.begin_stock_top_reload(0, displayed).unwrap();
    let bad = loader.start(work).unwrap().unwrap();
    assert_ne!(bad, cancelled);
    assert!(!loader.cancel(cancelled));
    let rejected = loader.wait_event(timeout).unwrap();
    assert_eq!(rejected.token, bad);
    let error = rejected.result.unwrap_err();
    assert_eq!(error.code, "invalid_stock_top_texture");
    assert_eq!(error.path, RELOAD_PNG_FLAG);
    assert!(!loader.is_busy());
    assert!(swap_image(&doc).same_storage(old.image().unwrap()));
    assert!(!doc.dirty() && !doc.can_undo());

    let (lease, work) = doc.begin_stock_top_reload(0, displayed).unwrap();
    let ready = loader.start(work).unwrap().unwrap();
    assert_ne!(ready, cancelled);
    assert_ne!(ready, bad);
    assert!(!loader.cancel(cancelled));
    assert!(!loader.cancel(bad));
    let event = loader.wait_event(timeout).unwrap();
    assert_eq!(event.token, ready);
    assert!(loader.poll().is_none() && !loader.is_busy());
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
    assert_eq!(accepted.decode_entries(), 1);
    assert_eq!(aborted.decode_entries(), 0);
    assert!(swap_image(&doc).same_storage(old.image().unwrap()));
    assert!(doc
        .finish_stock_top_reload(0, displayed, lease, event.result.unwrap())
        .unwrap());
    assert!(swap_image(&doc).same_storage(accepted.image().unwrap()));
    assert_eq!(accepted.decode_entries(), 1);
    assert!(doc.undo().unwrap());
    assert!(!doc.can_undo() && !doc.dirty());
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[test]
fn textured_glb_restore_native_reopen_preserves_actual_stock_loop_rgb_and_depth() {
    use crate::{execute, stock_top_texture_command, window_input, Options};
    use std::{fs, path::PathBuf, time::SystemTime};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = Cleanup(std::env::temp_dir().join(format!(
        "rozz-stock-textured-restore-{}-{nonce}",
        std::process::id()
    )));
    fs::create_dir(&scratch.0).unwrap();
    let open = |p: &std::path::Path| {
        let args = ["window", "--scene", p.to_str().unwrap()].map(str::to_owned);
        Document::from_window_input(window_input(&Options::parse(&args).unwrap()).unwrap()).unwrap()
    };

    for (name, kind, pixels, edge, tint) in [
        (
            "walk",
            StockTopLoop::Walk,
            include_bytes!("../examples/stock-top-pattern-64.png").as_slice(),
            64,
            Vec3::new(0.125, 0.875, 0.375),
        ),
        (
            "run",
            StockTopLoop::Run,
            include_bytes!("../examples/stock-top-detail-256.png").as_slice(),
            256,
            Vec3::new(0.75, 0.25, 0.5),
        ),
    ] {
        let originals = scratch.0.join(format!("{name} originals"));
        let portable = scratch.0.join(format!("{name} portable"));
        fs::create_dir(&originals).unwrap();
        fs::create_dir(&portable).unwrap();
        let seed = originals.join("seed.scene.json");
        let png = originals.join("atlas.png");
        let source = originals.join("painted.scene.json");
        let glb = originals.join("sampled.glb");
        let mut scene =
            Scene::parse(include_str!("../examples/human-stock-top.scene.json")).unwrap();
        scene.objects.truncate(1);
        scene.stock_athletic_top.as_mut().unwrap().base_color = tint;
        let seed_bytes = serde_json::to_vec(&scene).unwrap();
        fs::write(&seed, &seed_bytes).unwrap();
        fs::write(&png, pixels).unwrap();
        let args = [
            "--scene",
            seed.to_str().unwrap(),
            "--png",
            png.to_str().unwrap(),
            "--out",
            source.to_str().unwrap(),
        ]
        .map(str::to_owned);
        stock_top_texture_command::run(&args).unwrap();
        let export = [
            "export-animation",
            "--scene",
            source.to_str().unwrap(),
            "--actor",
            "adult_manikin",
            "--clip",
            name,
            "--fps",
            "60",
            "--stock-top-textured",
            "--out",
            glb.to_str().unwrap(),
        ]
        .map(str::to_owned);
        execute(&Options::parse(&export).unwrap()).unwrap();
        let glb_bytes = fs::read(&glb).unwrap();
        let mut control = open(&source);

        let pending = scratch.0.join(format!("{name} restored.scene.json"));
        let args = [
            "--asset",
            glb.to_str().unwrap(),
            "--out",
            pending.to_str().unwrap(),
            "--stock-top-textured",
        ]
        .map(str::to_owned);
        stock_top_texture_command::run_stock_animation(&args).unwrap();
        assert_eq!(fs::read(&glb).unwrap(), glb_bytes);
        assert_eq!(fs::read(&seed).unwrap(), seed_bytes);
        assert_eq!(fs::read(&png).unwrap(), pixels);

        let relocated = portable.join("only.scene.json");
        fs::rename(pending, &relocated).unwrap();
        fs::remove_dir_all(&originals).unwrap();
        assert_eq!(fs::read_dir(&portable).unwrap().count(), 1);
        let mut actual = open(&relocated);
        assert_eq!(control.scene.objects, actual.scene.objects);
        assert_eq!(control.scene.camera, actual.scene.camera);
        assert_eq!(control.scene.light, actual.scene.light);
        for doc in [&control, &actual] {
            assert_eq!(doc.stock_top_controls(), Some((0, tint)));
            assert_eq!(
                doc.preview.stock_top_view().unwrap().sample.held(),
                Some(HeldStockTopPose::Bind)
            );
            assert!(!doc.preview.stock_playing() && !doc.dirty());
            let top = doc.preview.stock_top_mesh(&doc.world, 0).unwrap();
            let image = &doc.world.meshes[top].paint.as_ref().unwrap().image;
            assert_eq!(image.bytes(), pixels);
            assert_eq!(image.pixels().unwrap().extent(), [edge, edge]);
        }

        let mut a = Renderer::new();
        let mut b = Renderer::new();
        a.enable_replay_phases();
        b.enable_replay_phases();
        let now = Instant::now();
        let camera = control.scene.camera;
        let mut first: Option<(Vec<u32>, Vec<u32>)> = None;
        for phase in [None, Some((0, 0)), Some((150, 9)), Some((317, 19))] {
            if let Some((millis, expected_key)) = phase {
                for doc in [&mut control, &mut actual] {
                    if millis == 0 {
                        let shown = doc.preview.stock_top_state().unwrap();
                        assert!(doc
                            .stock_transport(0, shown, StockTransportAction::Play(kind), now)
                            .unwrap());
                    }
                    assert!(doc
                        .tick_stock(0, now + Duration::from_millis(millis))
                        .unwrap()
                        .is_some());
                    let StockTopSample::Key(key) = doc.preview.stock_top_view().unwrap().sample
                    else {
                        panic!("explicit stock playback did not display a key");
                    };
                    assert_eq!((key.loop_kind(), key.index()), (kind, expected_key));
                    assert!(!doc.dirty());
                }
            }
            assert_eq!(control.world.meshes.len(), 2);
            assert_eq!(control.world.meshes.len(), actual.world.meshes.len());
            for (want, got) in control.world.meshes.iter().zip(&actual.world.meshes) {
                assert!(want.vertices.iter().copied().map(bits).eq(got
                    .vertices
                    .iter()
                    .copied()
                    .map(bits)));
                assert_eq!(want.indices, got.indices);
                assert!(want
                    .uv
                    .iter()
                    .map(|uv| uv.to_array().map(f32::to_bits))
                    .eq(got.uv.iter().map(|uv| uv.to_array().map(f32::to_bits))));
            }
            a.render(&control.world, &camera, 177, 157).unwrap();
            b.render(&actual.world, &camera, 177, 157).unwrap();
            assert_eq!(a.pixels(), b.pixels(), "{name} {phase:?} RGB");
            let want: Vec<_> = a.replay_frame().1.iter().map(|d| d.to_bits()).collect();
            let got: Vec<_> = b.replay_frame().1.iter().map(|d| d.to_bits()).collect();
            assert_eq!(want, got, "{name} {phase:?} f32 depth");
            assert!(want
                .iter()
                .any(|&d| f32::from_bits(d).is_finite() && f32::from_bits(d) > 0.0));
            if let Some((317, _)) = phase {
                let (bind_rgb, bind_depth) = first.as_ref().unwrap();
                assert_ne!(a.pixels(), bind_rgb.as_slice(), "{name} did not move");
                assert_ne!(&want, bind_depth, "{name} depth did not move");
            } else if phase.is_none() {
                first = Some((a.pixels().to_vec(), want));
            }
        }
        let mut plain = actual.world.clone();
        let slot = actual.preview.stock_top_mesh(&actual.world, 0).unwrap();
        plain.meshes[slot].paint = None;
        b.render(&plain, &camera, 177, 157).unwrap();
        assert_ne!(a.pixels(), b.pixels(), "{name} atlas had no visible effect");
        assert!(a.replay_frame().1.iter().map(|d| d.to_bits()).eq(b
            .replay_frame()
            .1
            .iter()
            .map(|d| d.to_bits())));
        assert_eq!(fs::read_dir(&portable).unwrap().count(), 1);
    }
}
