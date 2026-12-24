use super::*;

#[test]
fn ordinary_trace_reports_the_shared_texture_after_first_decode() {
    // CLI parsing normally validates the fixture's maps up front. Start the
    // generated world cold to exercise the other valid Tracer::new boundary.
    let mut world = Scene::parse(include_str!(
        "../tests/fixtures/progressive-opaque-studio.scene.json"
    ))
    .unwrap()
    .generate()
    .unwrap();
    let mut paints = world.meshes.iter_mut().filter_map(|m| m.paint.as_mut());
    let first = paints.next().unwrap();
    let cold = texture::Image::new(first.image.bytes().to_vec()).unwrap();
    first.image = cold.clone();
    let second = paints.next().unwrap();
    assert_eq!(second.image.bytes(), cold.bytes());
    second.image = cold.clone();
    assert!(paints.next().is_none());
    assert_eq!(cold.retained_bytes(), cold.bytes().len());
    let before = world.memory_bytes();

    let dir = env::temp_dir().join(format!("rozz-trace-cold-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let out = dir.join("cold.png");
    let args = [
        "trace",
        "--width",
        "7",
        "--height",
        "5",
        "--samples",
        "1",
        "--out",
    ]
    .map(str::to_owned)
    .into_iter()
    .chain([out.to_str().unwrap().to_owned()])
    .collect::<Vec<_>>();
    let opts = Options::parse(&args).unwrap();
    let (render, geometry) = trace_image(&opts, world, None, None, None).unwrap();
    fs::remove_dir_all(dir).unwrap();

    // The fixture uses one 7x4 RGBA8 image on two UV-mapped objects.
    assert_eq!(cold.retained_bytes(), cold.bytes().len() + 7 * 4 * 4);
    assert_eq!(geometry.buffer_bytes, before + 7 * 4 * 4);
    assert_eq!(render["traced_samples"], 35);
}
