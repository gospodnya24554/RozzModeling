//! Connected, seam-aware box-projection charts plus deterministic shelf packing.
//! Original IDs (not coincident coordinates) determine adjacency. Packed f32
//! triangles must remain oriented and have disjoint interiors within each chart.
use super::{
    error,
    topology::{area, complete, key, Fans},
    triangle_chart, Result,
};
use glam::{DVec2, Vec2, Vec3};
use std::collections::{btree_map::Entry, BTreeMap};

pub struct Atlas {
    pub charts: usize,
    /// Source row for every output vertex, including split seam rows.
    pub source: Vec<u32>,
    pub indices: Vec<u32>,
    pub uv: Vec<Vec2>,
}
#[derive(Clone, Copy)]
struct SignAxis {
    axis: usize,
    sign: f64,
}
impl SignAxis {
    fn new(n: glam::DVec3) -> Self {
        let mut axis = 0;
        for a in 1..3 {
            if n[a].abs() > n[axis].abs() {
                axis = a;
            }
        }
        Self {
            axis,
            sign: n[axis].signum(),
        }
    }
    fn project(self, p: Vec3) -> DVec2 {
        DVec2::new(
            f64::from(p[(self.axis + 1) % 3]),
            self.sign * f64::from(p[(self.axis + 2) % 3]),
        )
    }
}
struct Chart {
    faces: Vec<usize>,
    low: DVec2,
    high: DVec2,
}
fn pack(charts: &[Chart]) -> Vec<(DVec2, f64)> {
    // One texel-density scale for all islands; sort tallest first and never rotate
    // independently. Binary search the largest shelf scale that fits the unit page.
    let mut order = (0..charts.len()).collect::<Vec<_>>();
    let size = |c: usize| charts[c].high - charts[c].low;
    order.sort_unstable_by(|&a, &b| {
        size(b)
            .y
            .total_cmp(&size(a).y)
            .then(size(b).x.total_cmp(&size(a).x))
            .then(a.cmp(&b))
    });
    let pad = 1. / (32. * (charts.len() as f64).sqrt().ceil());
    let fit = |scale: f64, places: &mut [(DVec2, f64)]| {
        let (mut x, mut y, mut h) = (0., 0., 0.0_f64);
        for &c in &order {
            let dims = size(c) * scale + DVec2::splat(2. * pad);
            if dims.x > 1. || dims.y > 1. {
                return false;
            }
            if x + dims.x > 1. {
                x = 0.;
                y += h;
                h = 0.;
            }
            if y + dims.y > 1. {
                return false;
            }
            places[c] = (DVec2::new(x + pad, y + pad), scale);
            x += dims.x;
            h = h.max(dims.y);
        }
        true
    };
    let max = order
        .iter()
        .map(|&c| size(c).max_element())
        .fold(0., f64::max);
    let mut low = 0.;
    let mut high = 1. / max;
    let mut pos = vec![(DVec2::ZERO, 0.); charts.len()];
    for _ in 0..48 {
        let mid = (low + high) * 0.5;
        if fit(mid, &mut pos) {
            low = mid;
        } else {
            high = mid;
        }
    }
    fit(low, &mut pos);
    pos
}
type GridPoint = [i64; 2];

/// The minimum page gutter follows from 1/(32*ceil(sqrt(16384))) = 2^-12.
/// The whole admitted interval therefore lies on an exact 2^-35 lattice:
/// binary32 normal exponent e=-12..=0, 24-bit significand * 2^(e-23).
fn grid_word(v: f32) -> Option<i64> {
    let bits = v.to_bits();
    let exponent = (bits >> 23) & 255;
    if bits >> 31 != 0 || !(115..=127).contains(&exponent) {
        return None;
    }
    let significand = (bits & 0x7f_ffff) | (1 << 23);
    let fixed = i64::from(significand).checked_shl(exponent - 115)?;
    const UNIT: i64 = 1_i64 << 35;
    const GUTTER: i64 = 1_i64 << 23;
    (GUTTER..=UNIT - GUTTER).contains(&fixed).then_some(fixed)
}
fn grid_point(v: Vec2) -> Option<GridPoint> {
    Some([grid_word(v.x)?, grid_word(v.y)?])
}
fn orient(a: GridPoint, b: GridPoint, c: GridPoint) -> i128 {
    // Each delta fits in 35 bits, so subtraction of two products fits in 71 bits.
    i128::from(b[0] - a[0]) * i128::from(c[1] - a[1])
        - i128::from(b[1] - a[1]) * i128::from(c[0] - a[0])
}
fn validate_chart(faces: &[usize], mapped: &[[Vec2; 3]], work: &mut usize) -> Result<()> {
    let bad = |why| error("auto_uv_precision", "geometry", why);
    let mut sorted = Vec::with_capacity(faces.len());
    for &f in faces {
        let [Some(a), Some(b), Some(c)] = mapped[f].map(grid_point) else {
            return Err(bad("saved UV is outside the guaranteed packing gutter"));
        };
        if orient(a, b, c) <= 0 {
            return Err(bad(
                "triangle collapses or reverses at saved f32 UV precision",
            ));
        }
        let lo = [a[0].min(b[0]).min(c[0]), a[1].min(b[1]).min(c[1])];
        let hi = [a[0].max(b[0]).max(c[0]), a[1].max(b[1]).max(c[1])];
        sorted.push((lo, hi, [a, b, c]));
    }
    sorted.sort_unstable_by_key(|row| row.0[0]);
    let separated = |p: [GridPoint; 3], q: [GridPoint; 3]| {
        (0..3).any(|i| q.iter().all(|&x| orient(p[i], p[(i + 1) % 3], x) <= 0))
    };
    for (i, (lo, hi, p)) in sorted.iter().enumerate() {
        for (min, max, q) in &sorted[i + 1..] {
            if min[0] >= hi[0] {
                break;
            }
            *work += 1;
            if *work > 8_000_000 {
                return Err(error(
                    "auto_uv_budget",
                    "geometry",
                    "projected-overlap proof exceeded 8000000 pair visits",
                ));
            }
            if min[1] >= hi[1] || lo[1] >= max[1] {
                continue;
            }
            if !separated(*p, *q) && !separated(*q, *p) {
                return Err(error(
                    "auto_uv_overlap",
                    "geometry",
                    "connected chart overlaps at saved f32 UV precision",
                ));
            }
        }
    }
    Ok(())
}
pub fn atlas(positions: &[Vec3], indices: &[u32]) -> Result<Atlas> {
    complete(positions, indices).map_err(|why| {
        error(
            if why.code == "modeling_budget" {
                "auto_uv_budget"
            } else {
                "auto_uv_precision"
            },
            "geometry",
            why.message,
        )
    })?;
    let faces = indices.as_chunks::<3>().0;
    let mut axes = Vec::with_capacity(faces.len());
    let mut normals = Vec::with_capacity(faces.len());
    let mut edges = BTreeMap::new();
    for (i, face) in faces.iter().enumerate() {
        let n = area(face.map(|a| positions[a as usize]))
            .try_normalize()
            .ok_or_else(|| error("auto_uv_precision", "geometry", "degenerate local face"))?;
        axes.push(SignAxis::new(n));
        normals.push(n);
        for k in 0..3 {
            let a = face[k];
            let b = face[(k + 1) % 3];
            edges
                .entry(key(a, b))
                .or_insert_with(Vec::new)
                .push((i, a < b));
        }
    }
    let compatible = |uses: &[(usize, bool)]| match *uses {
        [(f, fd), (g, gd)]
            if fd != gd
                && axes[f].axis == axes[g].axis
                && axes[f].sign == axes[g].sign
                && normals[f].dot(normals[g]) > 0.5 =>
        {
            Some((f, g))
        }
        _ => None,
    };
    let connect = |isolated: &[bool]| {
        let mut groups = Fans::new(faces.len());
        for uses in edges.values() {
            if let Some((f, g)) = compatible(uses) {
                if !isolated[f] && !isolated[g] {
                    groups.join(f, g);
                }
            }
        }
        groups
    };
    let mut isolated = vec![false; faces.len()];
    let mut groups = connect(&isolated);
    // A cut must survive even if a ring of other, smooth edges reconnects
    // both sides. Isolate those incident faces and regroup. Removing joins
    // cannot create a new path through any formerly distinct components.
    for uses in edges
        .values()
        .filter(|v| v.len() > 1 && compatible(v).is_none())
    {
        let mut roots = std::collections::BTreeSet::new();
        if uses.iter().any(|&(f, _)| !roots.insert(groups.root(f))) {
            for &(f, _) in uses {
                isolated[f] = true;
            }
        }
    }
    if isolated.contains(&true) {
        groups = connect(&isolated);
    }
    let mut by_root = BTreeMap::new();
    let mut charts = Vec::<Chart>::new();
    let mut chart_id = Vec::with_capacity(faces.len());
    for (i, face) in faces.iter().enumerate() {
        let c = *by_root.entry(groups.root(i)).or_insert_with(|| {
            charts.push(Chart {
                faces: Vec::new(),
                low: DVec2::splat(f64::INFINITY),
                high: DVec2::splat(f64::NEG_INFINITY),
            });
            charts.len() - 1
        });
        let chart = &mut charts[c];
        chart.faces.push(i);
        chart_id.push(c);
        for &v in face {
            let q = axes[i].project(positions[v as usize]);
            chart.low = chart.low.min(q);
            chart.high = chart.high.max(q);
        }
    }
    let mut mapped = vec![[Vec2::ZERO; 3]; faces.len()];
    if charts.len() == faces.len() {
        // All edges already seams: keep exact R147 isometric, face-ordered slots.
        for (f, face) in faces.iter().enumerate() {
            let local = face.map(|id| positions[id as usize].as_dvec3().to_array());
            mapped[f] = triangle_chart(local, f, faces.len())
                .map_err(|why| error("auto_uv_precision", "geometry", why))?
                .map(Vec2::from_array);
        }
    } else {
        let placement = pack(&charts);
        let mut work = 0;
        for (c, chart) in charts.iter().enumerate() {
            let (pos, scale) = placement[c];
            for &f in &chart.faces {
                mapped[f] = faces[f].map(|id| {
                    (pos + (axes[f].project(positions[id as usize]) - chart.low) * scale).as_vec2()
                });
            }
            validate_chart(&chart.faces, &mapped, &mut work)?;
        }
    }
    let mut source = (0..positions.len() as u32).collect::<Vec<_>>();
    let mut used = vec![false; positions.len()];
    let mut uv = vec![Vec2::ZERO; positions.len()];
    let mut new_ix = Vec::with_capacity(indices.len());
    let mut rows = BTreeMap::new();
    for (f, face) in faces.iter().enumerate() {
        for (k, &v) in face.iter().enumerate() {
            let id = match rows.entry((chart_id[f], v)) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => {
                    let j = if used[v as usize] {
                        let j = source.len() as u32;
                        source.push(v);
                        uv.push(mapped[f][k]);
                        j
                    } else {
                        used[v as usize] = true;
                        uv[v as usize] = mapped[f][k];
                        v
                    };
                    *e.insert(j)
                }
            };
            new_ix.push(id);
        }
    }
    if used.contains(&false) {
        return Err(error(
            "auto_uv_precision",
            "geometry",
            "unreferenced vertex cannot receive a UV",
        ));
    }
    Ok(Atlas {
        charts: charts.len(),
        source,
        indices: new_ix,
        uv,
    })
}

#[cfg(test)]
mod exact_overlap {
    use super::*;
    #[test]
    fn one_lattice_unit_of_positive_interior_must_not_pass_as_touching() {
        let p = Vec2::new(f32::from_bits((1.0_f32 / 4096.).to_bits() + 1), 1. / 4096.);
        let q = Vec2::splat(f32::from_bits(0.5_f32.to_bits() + 1));
        let r = Vec2::splat(0.5);
        let faces = [
            [p, q, Vec2::new(0.25, 0.75)],
            [r, Vec2::new(0.125, 0.1), Vec2::new(0.4, 0.3)],
        ];
        // Exact determinant of (p,q,r) is +2^-59, even though ordinary f64
        // cross products rounded independently subtract to zero on this input.
        assert_eq!(
            orient(
                grid_point(p).unwrap(),
                grid_point(q).unwrap(),
                grid_point(r).unwrap()
            ),
            2048
        );
        assert!(matches!(validate_chart(&[0,1],&faces,&mut 0),Err(e) if e.code=="auto_uv_overlap"));
        assert!(validate_chart(&[0], &[[p, q, r]], &mut 0).is_ok());
    }

    #[test]
    fn exact_word_proves_the_gutter_exponent_and_range() {
        let low = 1.0_f32 / 4096.;
        let high = 1. - low;
        for x in [low, f32::from_bits(low.to_bits() + 1), 0.125, 0.5, high] {
            let i = grid_word(x).unwrap();
            assert_eq!(i as f64 / ((1u64 << 35) as f64), f64::from(x));
        }
        for e in 115..=126 {
            for m in [0, 1, 1 << 22, (1 << 23) - 1] {
                let x = f32::from_bits((e << 23) | m);
                if x <= high {
                    assert_eq!(
                        grid_word(x).unwrap() as f64,
                        f64::from(x) * ((1u64 << 35) as f64)
                    );
                }
            }
        }
        for x in [
            0.,
            -low,
            f32::NAN,
            f32::INFINITY,
            1.,
            f32::from_bits(low.to_bits() - 1),
            f32::from_bits(high.to_bits() + 1),
        ] {
            assert!(grid_word(x).is_none());
        }
    }
}
