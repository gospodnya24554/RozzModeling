//! A conservative contour-contact proxy on the two actual triangle lattices.
use super::{error, grid_axis, relief, smooth, Checked, Geometry, Mesh, Scene, MAX_VERTICES};
use glam::{Vec2, Vec3};
use std::{f32::consts::FRAC_1_SQRT_2, mem::size_of};

const MIN_DEPTH: f32 = 0.006;
const MAX_DEPTH: f32 = 0.120;
const RADIUS: f32 = 0.40;
const DRY_MARGIN: f32 = 0.010;
const D: f32 = FRAC_1_SQRT_2;
const DIRECTIONS: [Vec2; 8] = [
    Vec2::X,
    Vec2::new(D, D),
    Vec2::Y,
    Vec2::new(-D, D),
    Vec2::NEG_X,
    Vec2::new(-D, -D),
    Vec2::NEG_Y,
    Vec2::new(D, -D),
];

struct Grid {
    x: Vec<f32>,
    z: Vec<f32>,
    y: Vec<f32>,
}

pub(crate) struct ShoreFoam {
    island: Grid,
    water: Grid,
}

fn room(count: usize) -> Checked<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| {
        error(
            "allocation",
            "--shore-foam",
            "could not reserve height samples",
        )
    })?;
    Ok(v)
}

impl Grid {
    fn new(
        side: usize,
        x: impl Fn(usize) -> f32,
        z: impl Fn(usize) -> f32,
        y: impl Fn(usize, usize) -> f32,
    ) -> Checked<Self> {
        let total = side
            .checked_mul(side)
            .filter(|&n| side >= 2 && n <= MAX_VERTICES)
            .ok_or_else(|| {
                error(
                    "budget_exceeded",
                    "--shore-foam",
                    "height grid exceeds scene limits",
                )
            })?;
        let mut grid = Self {
            x: room(side)?,
            z: room(side)?,
            y: room(total)?,
        };
        grid.x.extend((0..side).map(x));
        grid.z.extend((0..side).map(z));
        if [grid.x.as_slice(), grid.z.as_slice()]
            .into_iter()
            .any(|axis| {
                axis.windows(2)
                    .any(|w| !(w[0].is_finite() && w[1].is_finite() && w[0] < w[1]))
            })
        {
            return Err(error(
                "unsupported_shore_foam",
                "--shore-foam",
                "grid must be a finite regular heightfield",
            ));
        }
        for k in 0..side {
            for i in 0..side {
                let sample = y(i, k);
                if !sample.is_finite() {
                    return Err(error(
                        "unsupported_shore_foam",
                        "--shore-foam",
                        "grid heights must be finite",
                    ));
                }
                grid.y.push(sample);
            }
        }
        Ok(grid)
    }

    fn locate(axis: &[f32], p: f32) -> Option<(usize, f32)> {
        if !(axis[0]..=axis[axis.len() - 1]).contains(&p) {
            return None;
        }
        let i = (axis.partition_point(|v| *v <= p) - 1).min(axis.len() - 2);
        Some((i, (p - axis[i]) / (axis[i + 1] - axis[i])))
    }

    fn contains(&self, q: Vec2) -> bool {
        (self.x[0]..=self.x[self.x.len() - 1]).contains(&q.x)
            && (self.z[0]..=self.z[self.z.len() - 1]).contains(&q.y)
    }

    fn height(&self, q: Vec2) -> Option<f32> {
        let (i, s) = Self::locate(&self.x, q.x)?;
        let (k, t) = Self::locate(&self.z, q.y)?;
        let n = self.x.len();
        let a = k * n + i;
        let y = &self.y;
        Some(if s + t <= 1.0 {
            (1.0 - s - t) * y[a] + s * y[a + 1] + t * y[a + n]
        } else {
            (s + t - 1.0) * y[a + n + 1] + (1.0 - t) * y[a + 1] + (1.0 - s) * y[a + n]
        })
    }

    fn bytes(&self) -> usize {
        (self.x.capacity() + self.y.capacity() + self.z.capacity()) * size_of::<f32>()
    }
}

impl ShoreFoam {
    pub(crate) fn from_scene(
        scene: &Scene,
        water_id: &str,
        island_id: &str,
        water_mesh: &Mesh,
    ) -> Checked<Self> {
        let site = scene
            .objects
            .iter()
            .find(|o| o.id == island_id)
            .ok_or_else(|| {
                error(
                    "unsupported_shore_foam",
                    "--shore-foam",
                    "select the exact ID of a direct island object",
                )
            })?;
        if matches!(
            site.geometry,
            Geometry::Island {
                thermal_erosion: Some(_),
                hydraulic_erosion: None,
                ..
            }
        ) {
            return Err(error(
                "unsupported_shore_foam",
                "--shore-foam",
                "shore foam does not support thermal erosion",
            ));
        }
        let Geometry::Island {
            seed,
            size,
            height,
            resolution,
            ..
        } = site.geometry
        else {
            return Err(error(
                "unsupported_shore_foam",
                "--shore-foam",
                "shore contact supports a direct island, not a transformed or imported mesh",
            ));
        };
        let res = scene
            .objects
            .iter()
            .find_map(|o| match o.geometry {
                Geometry::Water { resolution, .. } if o.id == water_id => Some(resolution),
                _ => None,
            })
            .ok_or_else(|| {
                error(
                    "unsupported_water_optics",
                    "--water-optics",
                    "missing direct water object",
                )
            })?;
        let side = res as usize + 1;
        if side.checked_mul(side) != Some(water_mesh.vertices.len()) {
            return Err(error(
                "unsupported_shore_foam",
                "--shore-foam",
                "water is not its validated grid",
            ));
        }
        let verts = &water_mesh.vertices;
        let water = Grid::new(
            side,
            |i| verts[i].position.x,
            |k| verts[k * side].position.z,
            |i, k| verts[k * side + i].position.y,
        )?;
        // Recover only the source ground heights before palette partition,
        // with the same expression/order as island() and grid().
        let o = site.position;
        let updated = super::island_world::heights(o, &site.geometry, "--shore-foam")?;
        let island = Grid::new(
            resolution as usize + 1,
            |i| o.x + grid_axis(i as u32, resolution) * size * 0.5,
            |k| o.z + grid_axis(k as u32, resolution) * size * 0.5,
            |i, k| {
                if let Some(bed) = &updated {
                    return o.y + bed[k * (resolution as usize + 1) + i] as f32;
                }
                o.y + height
                    * relief(
                        seed,
                        grid_axis(i as u32, resolution),
                        grid_axis(k as u32, resolution),
                    )
            },
        )?;
        Ok(Self { island, water })
    }

    pub(crate) fn bytes(&self) -> usize {
        size_of::<Self>() + self.island.bytes() + self.water.bytes()
    }

    pub(crate) fn coverage(&self, p: Vec3) -> f32 {
        let q = Vec2::new(p.x, p.z);
        if !self.water.contains(q) {
            return 0.;
        }
        let Some(ground) = self.island.height(q) else {
            return 0.;
        };
        let depth = p.y - ground;
        // The point is an actual water-triangle hit. Never read neighbors
        // for dry, deep or out-of-domain hits, and never clamp extrapolations.
        if !(depth > MIN_DEPTH && depth < MAX_DEPTH) {
            return 0.;
        }
        let near_shore = DIRECTIONS.into_iter().any(|dir| {
            let probe = q + dir * RADIUS;
            self.island.height(probe).is_some_and(|ground| {
                self.water
                    .height(probe)
                    .is_some_and(|water| ground - water > DRY_MARGIN)
            })
        });
        if !near_shore {
            return 0.;
        }
        // Finite support, smoothly tapered across the shallow depth range.
        0.82 * smooth((depth - MIN_DEPTH) / (0.022 - MIN_DEPTH))
            * (1.0 - smooth((depth - 0.025) / (MAX_DEPTH - 0.025)))
    }
}

#[cfg(test)]
#[path = "scene_shore_foam_tests.rs"]
mod tests;
