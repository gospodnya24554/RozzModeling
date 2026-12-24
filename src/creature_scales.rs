//! Deterministic procedural skin/scale micro-relief generator for creatures (§8).
//! Produces overlapping hexagonal/diamond ridge displacement along outward
//! normals without changing mesh topology or requiring texture maps.
use crate::scene::Mesh;
use glam::Vec3;

pub(crate) fn apply_scale_relief(mesh: &mut Mesh, seed: u32, frequency: f32, amplitude: f32) {
    if amplitude <= 0.0 || frequency <= 0.0 || mesh.vertices.is_empty() {
        return;
    }
    let phase = (seed.wrapping_mul(2_654_435_761) & 0xFFFF) as f32 * 0.001;
    for v in &mut mesh.vertices {
        let p = v.position * frequency + Vec3::splat(phase);
        // Soft rounded diamond reptile scales via smooth offset cosine ridges.
        let a = (p.x + p.z).cos();
        let b = (p.x - p.z).cos();
        let c = (p.y * 1.4 + p.x * 0.5).cos();
        let ridge = (a * b * 0.7 + c * 0.3).abs().powf(0.68);
        let h = ridge * amplitude;
        v.position += v.normal.normalize_or(Vec3::Y) * h;
    }
    let mut normals = vec![Vec3::ZERO; mesh.vertices.len()];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let [i0, i1, i2] = tri.map(|i| i as usize);
        let n = (mesh.vertices[i1].position - mesh.vertices[i0].position)
            .cross(mesh.vertices[i2].position - mesh.vertices[i0].position);
        normals[i0] += n;
        normals[i1] += n;
        normals[i2] += n;
    }
    for (v, n) in mesh.vertices.iter_mut().zip(&normals) {
        v.normal = n.normalize_or(v.normal);
    }
    // One gentle adjacency normal-smoothing pass removes low-poly faceting while
    // keeping silhouette vertices and scale relief positions completely intact.
    if mesh.indices.len() >= 6 {
        let mut smooth_n = vec![Vec3::ZERO; mesh.vertices.len()];
        let mut count = vec![0u32; mesh.vertices.len()];
        for tri in mesh.indices.as_chunks::<3>().0 {
            let [i0, i1, i2] = tri.map(|i| i as usize);
            let avg =
                mesh.vertices[i0].normal + mesh.vertices[i1].normal + mesh.vertices[i2].normal;
            for i in [i0, i1, i2] {
                smooth_n[i] += avg;
                count[i] += 3;
            }
        }
        for ((v, sum), c) in mesh.vertices.iter_mut().zip(smooth_n).zip(count) {
            if c > 0 {
                let target = (sum / c as f32).normalize_or(v.normal);
                v.normal = v.normal.lerp(target, 0.55).normalize_or(v.normal);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Material, Vertex};

    #[test]
    fn scale_relief_displaces_deterministically_with_unit_normals() {
        let make = || Mesh {
            material: Material {
                base_color: Vec3::splat(0.5),
                roughness: 0.5,
                metallic: 0.0,
            },
            double_sided: false,
            vertex_rgb: None,
            paint: None,
            normal_paint: None,
            metallic_roughness: None,
            uv: Vec::new(),
            vertices: vec![
                Vertex {
                    position: Vec3::new(0.0, 0.0, 0.0),
                    normal: Vec3::Y,
                },
                Vertex {
                    position: Vec3::new(1.0, 0.0, 0.0),
                    normal: Vec3::Y,
                },
                Vertex {
                    position: Vec3::new(0.0, 0.0, 1.0),
                    normal: Vec3::Y,
                },
            ],
            indices: vec![0, 2, 1],
        };
        let mut a = make();
        let mut b = make();
        apply_scale_relief(&mut a, 7, 12.0, 0.02);
        apply_scale_relief(&mut b, 7, 12.0, 0.02);
        assert_eq!(a.vertices[0].position, b.vertices[0].position);
        assert!(a.vertices.iter().any(|v| v.position.y > 0.0));
        assert!(a
            .vertices
            .iter()
            .all(|v| (v.normal.length() - 1.0).abs() < 1e-3));
    }
}
