use super::*;
#[test]
fn roundtrip_and_no_clobber() {
    let path = std::env::temp_dir().join(format!("rozz-{}-dense.ply", std::process::id()));
    let p = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let n = [Vec3::Z; 3];
    let i = [0, 1, 2];
    save(&path, &p, &n, &i).unwrap();
    assert!(save(&path, &p, &n, &i).is_err());
    let m = read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(m.0, p);
    assert_eq!(m.1, i);
}
#[test]
fn negative_obj_and_invalid_references() {
    let (p, i) = obj::decode(&mut &b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n"[..]).unwrap();
    assert_eq!(i, [0, 1, 2]);
    validate(&p, &i).unwrap();
    assert!(obj::decode(&mut &b"v 0 0 0\nf 0 1 2\n"[..]).is_err());
    assert!(obj::decode(&mut &b"v NaN 0 0\n"[..]).is_err());
}
#[test]
fn ply_ascii_requires_triangles() {
    let header="ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n";
    for (suffix, ok) in [
        ("3 0 1 2\n", true),
        ("4 0 1 2 3\n", false),
        ("3 0 1", false),
    ] {
        let text = format!("{header}{suffix}");
        assert_eq!(
            ply::decode(&mut text.as_bytes(), text.len() as u64).is_ok(),
            ok
        );
    }
}
