use super::*;
use crate::{height_atlas::linux::read_probe, scene::Mesh};

const SAMPLE: &str = include_str!("../../../../../examples/finite-landmarks.scene.json");

fn mixed(n: u32) -> (Fixture, PathBuf, PathBuf) {
    let f = Fixture::new(n);
    let (sp, ap) = f.paths();
    let mut scene: serde_json::Value = serde_json::from_str(SAMPLE).unwrap();
    scene["objects"][1]["geometry"]["resolution"] = json!(n);
    fs::write(&sp, serde_json::to_vec(&scene).unwrap()).unwrap();
    (f, sp, ap)
}

fn backings(v: &Viewport<'_>) -> Vec<(usize, usize, usize)> {
    v.landmark_meshes
        .iter()
        .map(|m| {
            (
                m.vertices.as_ptr() as usize,
                m.indices.as_ptr() as usize,
                m.uv.as_ptr() as usize,
            )
        })
        .collect()
}

fn words(meshes: &[Mesh]) -> Vec<u8> {
    let world = Generated {
        meshes: meshes.to_vec(),
        camera: Camera {
            eye: Vec3::ZERO,
            target: Vec3::Z,
            fov_y_deg: 40.,
        },
        light: Light {
            direction: Vec3::Y,
            color: Vec3::ONE,
            intensity: 1.,
        },
    };
    read_probe::world_words(&world)
}

fn record_slots(reads: &[read_probe::Read]) -> (usize, Vec<u64>) {
    let mut header = 0;
    let mut slots = Vec::new();
    for read in reads {
        if read.at == 0 && read.bytes == 64 {
            header += 64;
        } else {
            assert_eq!(read.bytes, 260);
            assert!(read.at >= 64 && (read.at - 64).is_multiple_of(260));
            slots.push((read.at - 64) / 260);
        }
    }
    (header, slots)
}

fn fresh(sp: &Path, ap: &Path, camera: Camera, packet: Packet) -> (Generated, Generated) {
    let text = fs::read_to_string(sp).unwrap();
    let mixed = Scene::parse(&text).unwrap();
    let static_rows = mixed.generate_excluding(&["authored"]).unwrap();
    let mut t = mixed;
    t.camera = camera;
    t.objects.retain(|o| o.id == "authored");
    let Geometry::Terrain(terrain) = &mut t.objects[0].geometry else {
        unreachable!()
    };
    terrain.min_chunk = packet.min;
    terrain.chunks = packet.chunks;
    let (mut combined, _) =
        crate::height_atlas::render_world(&t, ap, &ap.with_extension("unused.png")).unwrap();
    let terrain_only = combined.clone();
    combined.meshes.extend(static_rows.meshes);
    (combined, terrain_only)
}

#[test]
fn tiny_named_context_matches_fresh_native_geometry_and_planes_without_rebuilding_resident_arrays()
{
    for n in [8, 16] {
        let (_f, sp, ap) = mixed(n);
        let mut v = Viewport::open(&sp, &ap).unwrap();
        assert_eq!(v.landmark_ids(), ["red-threshold", "blue-cairn"]);
        assert_eq!(v.scene.objects.len(), 1);
        assert!(matches!(v.scene.objects[0].geometry, Geometry::Terrain(_)));
        let retained = backings(&v);
        let resident = words(&v.landmark_meshes);
        let mut previous_packet: Option<Packet> = None;
        let mut previous_slots = Vec::<u64>::new();
        let mut previous_rgb = None;

        for (i, [x, z]) in [[-1.45, -0.75], [-1.20, -0.75], [-0.95, -0.25]]
            .into_iter()
            .enumerate()
        {
            let camera = translated(v.home, x, z);
            let (stage, obs) = read_probe::capture(&ap, || v.stage(camera));
            stage.unwrap();
            assert_eq!(backings(&v), retained);
            assert_eq!(words(&v.landmark_meshes), resident);
            let packet = v.staged.as_ref().unwrap().packet;
            let (g, _) = fresh(&sp, &ap, camera, packet);
            assert_eq!(g.meshes.len(), 6);
            assert_eq!(obs.pni.unwrap(), read_probe::world_words(&g));

            let mut r = Renderer::new();
            r.enable_replay_phases();
            r.render(&g, &camera, WIDTH, HEIGHT).unwrap();
            let (header, reads) = record_slots(&obs.reads);
            assert_eq!(header, 64);
            assert_eq!(
                reads.len(),
                if n == 8 {
                    [19, 0, 8][i]
                } else {
                    [70, 0, 32][i]
                }
            );
            assert!(reads.iter().all(|slot| !previous_slots.contains(slot)));
            if i == 0 {
                previous_slots = reads;
            }
            if i == 1 {
                assert_eq!(previous_packet, Some(packet));
            }
            if i == 2 {
                assert_ne!(previous_packet, Some(packet));
            }
            previous_packet = Some(packet);

            v.present(|_| Ok(())).unwrap();
            let front = v.current.as_ref().unwrap();
            assert_eq!(front.camera, camera);
            assert_eq!(front.rgb, r.pixels());
            assert!(front.depth.iter().map(|d| d.to_bits()).eq(r
                .replay_frame()
                .1
                .iter()
                .map(|d| d.to_bits())));
            if let Some(rgb) = &previous_rgb {
                assert_ne!(&front.rgb, rgb);
            }
            previous_rgb = Some(front.rgb.clone());
        }
    }
}

#[test]
fn rejects_broad_roles_and_oversized_context_before_opening_atlas() {
    let (f, sp, ap) = mixed(16);
    let nonexistent = f.0.join("not-present.rzhf");
    let src: serde_json::Value = serde_json::from_slice(&fs::read(&sp).unwrap()).unwrap();
    let check = |doc: &serde_json::Value, code: &str| {
        let bytes = serde_json::to_vec(doc).unwrap();
        assert!(bytes.len() <= MAX_DESCRIPTOR as usize);
        fs::write(&sp, &bytes).unwrap();
        assert_eq!(Viewport::open(&sp, &nonexistent).err().unwrap().code, code);
    };
    let mut malformed = src.clone();
    malformed["objects"][0]["double_sided"] = json!(true);
    check(&malformed, "atlas_view_scope");
    let mut malformed = src.clone();
    malformed["objects"][2]["base_color_texture"] = json!({"image":0,"alpha_factor":1.0});
    check(&malformed, "atlas_view_scope");
    let mut packed: Scene = serde_json::from_value(src.clone()).unwrap();
    let Geometry::Mesh {
        positions,
        indices,
        normals,
        uv,
    } = packed.objects[2].geometry.clone()
    else {
        unreachable!("direct demo cairn")
    };
    packed.objects[2].geometry = Geometry::MeshPacked {
        positions,
        indices,
        normals,
        uv,
    };
    check(&serde_json::to_value(packed).unwrap(), "atlas_view_scope");
    let mut malformed = src.clone();
    malformed["objects"][0]["geometry"] = json!({"kind":"sphere","radius":0.4,"segments":16});
    check(&malformed, "atlas_view_scope");
    let mut malformed = src.clone();
    malformed["objects"][0]["geometry"] = src["objects"][1]["geometry"].clone();
    check(&malformed, "atlas_view_scope");
    let mut malformed = src.clone();
    malformed["objects"][0]["geometry"] = json!({"kind":"mesh",
        "positions":vec![[0,0,0];2049],"indices":[0,1,2]});
    check(&malformed, "atlas_view_budget");
    let mut malformed = src.clone();
    malformed["objects"][0]["geometry"] = json!({"kind":"mesh",
        "positions":[[0,0,0],[1,0,0],[0,1,0]],"indices":vec![0;4097*3]});
    check(&malformed, "atlas_view_budget");

    let new_box = |i| {
        let mut shape = src["objects"][0].clone();
        shape["id"] = json!(format!("post-{i}"));
        shape["position"] = json!([-1.0, 0.5, -0.3]);
        shape
    };
    let eight_boxes = (0..8).map(new_box).collect::<Vec<_>>();
    let mut full = src.clone();
    let mut rows = vec![src["objects"][1].clone()];
    rows.extend(eight_boxes);
    full["objects"] = json!(rows);
    fs::write(&sp, serde_json::to_vec(&full).unwrap()).unwrap();
    assert_eq!(Viewport::open(&sp, &ap).unwrap().landmark_ids().len(), 8);
    full["objects"].as_array_mut().unwrap().push(new_box(8));
    check(&full, "atlas_view_budget");
    let mut malformed = src.clone();
    malformed["objects"][2]["id"] = src["objects"][0]["id"].clone();
    check(&malformed, "duplicate_id");
}

#[test]
fn failed_demand_and_submit_keep_previous_context_cache_and_view() {
    for victim in ["atlas", "scene"] {
        let (f, sp, ap) = mixed(16);
        let mut v = Viewport::open(&sp, &ap).unwrap();
        let a = v.home;
        let c = translated(a, -0.95, -0.25);
        v.stage(a).unwrap();
        v.present(|_| Ok(())).unwrap();
        let keep = signature(&v);
        let records = v.current.as_ref().unwrap().records.snapshot();
        let back = backings(&v);
        let stable = words(&v.landmark_meshes);
        let unchanged = |v: &Viewport<'_>| {
            assert_eq!(signature(v), keep);
            assert_eq!(v.current.as_ref().unwrap().records.snapshot(), records);
            assert_eq!(backings(v), back);
            assert_eq!(words(&v.landmark_meshes), stable);
        };

        // Force a real raster validation refusal, not a bypass of the render.
        let old_index = v.landmark_meshes[0].indices[0];
        v.landmark_meshes[0].indices[0] = u32::MAX;
        assert_eq!(v.stage(c).unwrap_err().code, "atlas_view_render");
        assert_eq!(backings(&v), back);
        v.landmark_meshes[0].indices[0] = old_index;
        unchanged(&v);

        v.stage(c).unwrap();
        assert_eq!(
            v.stage(translated(a, 8191., 8191.)).unwrap_err().code,
            "atlas_view_bounds"
        );
        assert_eq!(
            v.present(|_| panic!("out of bounds cannot submit"))
                .unwrap_err()
                .code,
            "atlas_view_no_frame"
        );
        unchanged(&v);

        v.stage(c).unwrap();
        assert_eq!(
            v.present(|_| Err(error("desktop", "window", "refused")))
                .unwrap_err()
                .code,
            "desktop"
        );
        unchanged(&v);

        let b = translated(a, -1.2, -0.75);
        let (stage, observed) = read_probe::capture(&ap, || v.stage(b));
        stage.unwrap();
        assert_eq!(record_slots(&observed.reads), (64, vec![]));
        let path = if victim == "atlas" { &ap } else { &sp };
        let replacement = f.0.join("replacement.bin");
        fs::copy(path, &replacement).unwrap();
        let why = v
            .present(|_| {
                fs::rename(&replacement, path).unwrap();
                Ok(())
            })
            .unwrap_err();
        assert_eq!(
            why.code,
            if victim == "atlas" {
                "atlas_changed"
            } else {
                "atlas_view_changed"
            }
        );
        unchanged(&v);
    }
}

#[test]
fn late_uncached_record_crc_keeps_landmark_and_terrain_pair_atomic() {
    let (_f, sp, ap) = mixed(16);
    // Initial demand positions rows 32..=66; C needs rows through 82.
    // Corrupt a never-yet demanded record before opening the pinned source.
    let mut bytes = fs::read(&ap).unwrap();
    bytes[64 + 80 * 4 * 260 + 260 + 5] ^= 1;
    fs::write(&ap, bytes).unwrap();
    let mut v = Viewport::open(&sp, &ap).unwrap();
    v.stage(v.home).unwrap();
    v.present(|_| Ok(())).unwrap();
    let keep = signature(&v);
    let records = v.current.as_ref().unwrap().records.snapshot();
    let back = backings(&v);
    let static_words = words(&v.landmark_meshes);
    let far = translated(v.home, -0.95, -0.25);
    for _ in 0..2 {
        assert_eq!(v.stage(far).unwrap_err().code, "atlas_checksum");
        assert!(v.present(|_| panic!("late bad CRC cannot submit")).is_err());
        assert_eq!(signature(&v), keep);
        assert_eq!(v.current.as_ref().unwrap().records.snapshot(), records);
        assert_eq!(backings(&v), back);
        assert_eq!(words(&v.landmark_meshes), static_words);
    }
}

#[test]
fn one_two_and_four_terrain_tiles_keep_the_same_landmarks() {
    let (_f, sp, ap) = mixed(16);
    let mut v = Viewport::open(&sp, &ap).unwrap();
    let b = backings(&v);
    for (at, extent, expected_meshes) in [
        ([-1.45, -0.75], [2, 2], 6u32),
        ([1.35, 0.1], [1, 2], 4),
        ([1.35, 1.1], [1, 1], 3),
    ] {
        let c = translated(v.home, at[0], at[1]);
        let (staged, observed) = read_probe::capture(&ap, || v.stage(c));
        staged.unwrap();
        assert_eq!(v.staged.as_ref().unwrap().packet.chunks, extent);
        let pni = observed.pni.unwrap();
        assert_eq!(
            u32::from_le_bytes(pni[..4].try_into().unwrap()),
            expected_meshes
        );
        v.present(|_| Ok(())).unwrap();
        assert_eq!(backings(&v), b);
        assert_eq!(v.landmark_ids(), ["red-threshold", "blue-cairn"]);
    }
}
