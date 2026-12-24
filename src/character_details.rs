//! Anatomical micro-details for characters (§7): upper/lower curved enamel
//! tooth arches and keratin nail material specification. Deterministic, scalar
//! PBR, zero extra textures.
use crate::scene::{Material, Mesh, Vertex};
use glam::Vec3;
use std::f32::consts::PI;

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn teeth_material() -> Material {
    Material {
        base_color: Vec3::new(0.88, 0.85, 0.78),
        roughness: 0.14,
        metallic: 0.0,
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn nail_material() -> Material {
    Material {
        base_color: Vec3::new(0.82, 0.71, 0.67),
        roughness: 0.22,
        metallic: 0.0,
    }
}

/// Build a lightweight curved enamel dental arch (upper + lower ribbons)
/// anchored at `mouth_center` with half-width `half_w`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_teeth_arch(mouth_center: Vec3, half_w: f32, open_amount: f32) -> Mesh {
    let segs = 12usize;
    let gap = open_amount.clamp(0.0, 1.0) * 0.008;
    let height = 0.0065;
    let depth = half_w * 0.42;
    let mut vertices = Vec::with_capacity((segs + 1) * 4);
    let mut indices = Vec::with_capacity(segs * 12);

    for (sign_y, y_bias) in [(1.0f32, gap * 0.5), (-1.0f32, -gap * 0.5)] {
        let base = vertices.len() as u32;
        for i in 0..=segs {
            let t = i as f32 / segs as f32;
            let angle = (t - 0.5) * PI * 0.82;
            let x = angle.sin() * half_w;
            let z = angle.cos() * depth - depth;
            let n = Vec3::new(angle.sin(), 0.0, angle.cos()).normalize_or(Vec3::Z);
            let y0 = y_bias;
            let y1 = y_bias + sign_y * height;
            let (yb, yt) = if y0 < y1 { (y0, y1) } else { (y1, y0) };
            vertices.push(Vertex {
                position: mouth_center + Vec3::new(x, yb, z),
                normal: n,
            });
            vertices.push(Vertex {
                position: mouth_center + Vec3::new(x, yt, z),
                normal: n,
            });
        }
        for i in 0..segs as u32 {
            let a = base + i * 2;
            indices.extend_from_slice(&[a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }
    Mesh {
        material: teeth_material(),
        double_sided: true,
        vertex_rgb: None,
        paint: None,
        normal_paint: None,
        metallic_roughness: None,
        uv: Vec::new(),
        vertices,
        indices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teeth_arch_and_nail_material_are_valid_pbr_geometry() {
        let mesh = build_teeth_arch(Vec3::new(0.0, 1.56, 0.08), 0.026, 0.4);
        assert_eq!(mesh.vertices.len(), 52);
        assert_eq!(mesh.indices.len() / 3, 48);
        assert!(mesh
            .vertices
            .iter()
            .all(|v| v.position.is_finite() && (v.normal.length() - 1.0).abs() < 1e-3));
        assert!(nail_material().roughness > 0.0 && nail_material().roughness < 1.0);
        assert!(teeth_material().roughness < nail_material().roughness);
    }
}
