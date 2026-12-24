//! Indexed surfaces of revolution with explicit caps and genuine pole vertices.
use super::{count, error, range, Checked, Geometry, Mesh, Placement};
use glam::{Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub(super) fn budget(o: &Placement, g: &Geometry, path: &str) -> Checked<(usize, usize)> {
    match g {
        Geometry::Cylinder {
            radius,
            height,
            segments,
        }
        | Geometry::Cone {
            radius,
            height,
            segments,
        } => {
            let n = count(*segments, 8, 128, &format!("{path}.segments"))?;
            range(*radius, 0.01, 8192., &format!("{path}.radius"))?;
            range(*height, 0.02, 8192., &format!("{path}.height"))?;
            angular_precision(o, *radius, *height * 0.5, *height, n, path)?;
            if matches!(g, Geometry::Cone { .. }) {
                Ok((2 * n + 2, 2 * n))
            } else {
                Ok((4 * n + 2, 4 * n))
            }
        }
        Geometry::Capsule {
            radius,
            height,
            segments,
        } => {
            let n = count(*segments, 8, 128, &format!("{path}.segments"))?;
            range(*radius, 0.01, 4096., &format!("{path}.radius"))?;
            range(*height, 2. * radius, 8192., &format!("{path}.height"))?;
            let r = *radius * (FRAC_PI_2 / (n / 4) as f32).sin();
            angular_precision(o, r, *height * 0.5, *radius / (n / 4) as f32, n, path)?;
            let straight = *height - 2. * radius;
            // A very short straight section needs distinguishable equator rings.
            if straight > 0. {
                o.check_precision(*height * 0.5, straight, path)?;
            }
            let rings = 2 * (n / 4) - usize::from(straight == 0.);
            Ok((n * rings + 2, 2 * n * rings))
        }
        Geometry::Torus {
            major_radius,
            minor_radius,
            segments,
            tube_segments,
        } => {
            let n = count(*segments, 8, 128, &format!("{path}.segments"))?;
            let m = count(*tube_segments, 6, 64, &format!("{path}.tube_segments"))?;
            range(*major_radius, 0.02, 8192., &format!("{path}.major_radius"))?;
            range(
                *minor_radius,
                0.01,
                *major_radius - 0.01,
                &format!("{path}.minor_radius"),
            )?;
            let feature = (2. * minor_radius * (PI / m as f32).sin())
                .min(2. * (major_radius - minor_radius) * (PI / n as f32).sin());
            o.check_precision(major_radius + minor_radius, feature, path)?;
            Ok((n * m, 2 * n * m))
        }
        Geometry::Lathe { profile, segments } => {
            let n = count(*segments, 8, 128, &format!("{path}.segments"))?;
            if !(2..=64).contains(&profile.len()) {
                return Err(error(
                    "invalid_count",
                    &format!("{path}.profile"),
                    "expected 2..=64 [radius, height] pairs",
                ));
            }
            let mut radius = f32::INFINITY;
            let mut extent: f32 = 0.;
            let mut spacing = f32::INFINITY;
            let mut rings = 0;
            for (i, &[r, y]) in profile.iter().enumerate() {
                let p = format!("{path}.profile[{i}]");
                range(y, -4096., 4096., &format!("{p}[1]"))?;
                if r == 0. && (i == 0 || i == profile.len() - 1) {
                } else {
                    range(r, 0.01, 8192., &format!("{p}[0]"))?;
                    radius = radius.min(r);
                    rings += 1;
                }
                extent = extent.max(r).max(y.abs());
                if i > 0 {
                    let dy = y - profile[i - 1][1];
                    range(dy, 0.001, 8192., &format!("{p}[1]"))?;
                    spacing = spacing.min(dy);
                }
            }
            if rings == 0 {
                return Err(error(
                    "invalid_lathe",
                    &format!("{path}.profile"),
                    "at least one radius must be positive",
                ));
            }
            angular_precision(o, radius, extent, spacing, n, path)?;
            let caps =
                usize::from(profile[0][0] > 0.) + usize::from(profile[profile.len() - 1][0] > 0.);
            Ok((n * (rings + caps) + 2, 2 * n * rings))
        }
        _ => unreachable!("non-radial descriptor"),
    }
}

fn angular_precision(
    o: &Placement,
    small_radius: f32,
    extent: f32,
    spacing: f32,
    n: usize,
    path: &str,
) -> Checked<()> {
    let chord = 2. * small_radius * (PI / n as f32).sin();
    o.check_precision(extent.max(small_radius), chord.min(spacing), path)
}

pub(super) fn generate(o: &Placement, g: &Geometry) -> Mesh {
    match g {
        Geometry::Cylinder {
            radius,
            height,
            segments,
        } => lathe(
            o,
            &[[*radius, -0.5 * height], [*radius, 0.5 * height]],
            *segments,
        ),
        Geometry::Cone {
            radius,
            height,
            segments,
        } => lathe(
            o,
            &[[*radius, -0.5 * height], [0., 0.5 * height]],
            *segments,
        ),
        Geometry::Capsule {
            radius,
            height,
            segments,
        } => {
            let straight = 0.5 * height - radius;
            let steps = *segments / 4;
            let mut profile = Vec::with_capacity(2 * steps as usize + 2);
            profile.push([0., -0.5 * height]);
            for i in 1..steps {
                let (r, y) = (FRAC_PI_2 * i as f32 / steps as f32).sin_cos();
                profile.push([radius * r, -straight - radius * y]);
            }
            profile.push([*radius, -straight]);
            if straight > 0. {
                profile.push([*radius, straight]);
            }
            for i in (1..steps).rev() {
                let (r, y) = (FRAC_PI_2 * i as f32 / steps as f32).sin_cos();
                profile.push([radius * r, straight + radius * y]);
            }
            profile.push([0., 0.5 * height]);
            lathe(o, &profile, *segments)
        }
        Geometry::Torus {
            major_radius,
            minor_radius,
            segments,
            tube_segments,
        } => torus(o, *major_radius, *minor_radius, *segments, *tube_segments),
        Geometry::Lathe { profile, segments } => lathe(o, profile, *segments),
        _ => unreachable!("non-radial descriptor"),
    }
}

fn arc(n: u32) -> Vec<Vec3> {
    (0..n)
        .map(|i| {
            let (s, c) = (TAU * i as f32 / n as f32).sin_cos();
            Vec3::new(c, 0., s)
        })
        .collect()
}

fn lathe(o: &Placement, profile: &[[f32; 2]], n: u32) -> Mesh {
    let circle = arc(n);
    let mut mesh = Mesh::with_capacity(
        o.material,
        (profile.len() + 2) * n as usize + 2,
        2 * profile.len() * n as usize,
    );
    let mut rings = Vec::with_capacity(profile.len());
    let segment_normal = |i: usize| {
        let [a, b] = profile[i];
        let [c, d] = profile[i + 1];
        Vec2::new(d - b, a - c).normalize()
    };
    for (i, &[r, y]) in profile.iter().enumerate() {
        let start = mesh.vertices.len() as u32;
        let center = o.position + Vec3::Y * y;
        let top = i == profile.len() - 1;
        if r == 0. {
            mesh.push(center, if top { Vec3::Y } else { -Vec3::Y });
        } else {
            let slope = if i == 0 {
                segment_normal(0)
            } else if top {
                segment_normal(i - 1)
            } else {
                (segment_normal(i - 1) + segment_normal(i)).normalize()
            };
            for &p in &circle {
                mesh.push(center + p * r, p * slope.x + Vec3::Y * slope.y);
            }
        }
        rings.push(start);
    }
    for (i, window) in rings.windows(2).enumerate() {
        let (lower, upper) = (window[0], window[1]);
        let (bottom_tip, top_tip) = (profile[i][0] == 0., profile[i + 1][0] == 0.);
        for j in 0..n {
            let k = (j + 1) % n;
            if bottom_tip {
                mesh.indices
                    .extend_from_slice(&[lower, upper + j, upper + k]);
            } else if top_tip {
                mesh.indices
                    .extend_from_slice(&[upper, lower + k, lower + j]);
            } else {
                mesh.quad(lower + j, upper + j, upper + k, lower + k);
            }
        }
    }
    for top in [false, true] {
        let i = if top { profile.len() - 1 } else { 0 };
        if profile[i][0] == 0. {
            continue;
        }
        let ring = rings[i] as usize;
        let normal = if top { Vec3::Y } else { -Vec3::Y };
        let center = mesh.push(o.position + Vec3::Y * profile[i][1], normal);
        let cap = mesh.vertices.len() as u32;
        for j in 0..n {
            mesh.push(mesh.vertices[ring + j as usize].position, normal);
        }
        for j in 0..n {
            let (a, b) = (cap + j, cap + (j + 1) % n);
            let face = if top { [center, b, a] } else { [center, a, b] };
            mesh.indices.extend_from_slice(&face);
        }
    }
    mesh
}

fn torus(o: &Placement, major: f32, minor: f32, n: u32, m: u32) -> Mesh {
    let mut mesh = Mesh::with_capacity(o.material, (n * m) as usize, (2 * n * m) as usize);
    let tube: Vec<_> = (0..m)
        .map(|j| (TAU * j as f32 / m as f32).sin_cos())
        .collect();
    for (i, d) in arc(n).into_iter().enumerate() {
        let i = i as u32;
        let next = (i + 1) % n;
        for (j, &(s, c)) in tube.iter().enumerate() {
            let j = j as u32;
            let k = (j + 1) % m;
            let normal = d * c + Vec3::Y * s;
            mesh.push(o.position + d * major + normal * minor, normal);
            mesh.quad(i * m + j, i * m + k, next * m + k, next * m + j);
        }
    }
    mesh
}
