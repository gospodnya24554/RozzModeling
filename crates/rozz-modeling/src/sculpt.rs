//! One local, synchronous stroke; no partial mesh is returned on failures.
use super::{
    error,
    topology::{area, Topology},
    Result,
};
use glam::{DVec3, Vec3};

#[derive(Copy, Clone)]
pub enum Brush {
    Smooth { strength: f32 },
    Inflate { amount: f32 },
    Grab { offset: Vec3 },
}

pub fn sculpt(
    p: &[Vec3],
    ix: &[u32],
    center: Vec3,
    radius: f32,
    brush: Brush,
) -> Result<Vec<Vec3>> {
    let bad = |msg| error("sculpt_range", "brush", msg);
    if !center.is_finite()
        || center.abs().max_element() > 8192.
        || !radius.is_finite()
        || radius <= 0.
        || radius > 256.
    {
        return Err(bad("center in local ±8192; radius in (0,256] metres"));
    }
    let r = f64::from(radius);
    let c = center.as_dvec3();
    match brush {
        Brush::Smooth { strength } if !strength.is_finite() || !(0.0..=1.0).contains(&strength) => {
            return Err(bad("smooth strength must be 0..1"))
        }
        Brush::Inflate { amount } if !amount.is_finite() || amount.abs() > radius => {
            return Err(bad("inflate amount exceeds radius"))
        }
        Brush::Grab { offset } if !offset.is_finite() || offset.as_dvec3().length() > r => {
            return Err(bad("grab offset exceeds radius"))
        }
        _ => {}
    }
    let t = Topology::new(p, ix)?;
    let mut next = p.to_vec();
    let mut any = false;
    for (i, &v) in p.iter().enumerate() {
        let x = v.as_dvec3();
        let d2 = (x - c).length_squared();
        if d2 >= r * r {
            continue;
        }
        let w = (1.0 - d2 / (r * r)).powi(2);
        let dv = match brush {
            Brush::Smooth { strength } => {
                let near = &t.near[i];
                let avg = near
                    .iter()
                    .map(|&j| p[j as usize].as_dvec3())
                    .sum::<DVec3>()
                    / (near.len() as f64);
                (avg - x).clamp_length_max(r) * f64::from(strength)
            }
            Brush::Inflate { amount } => {
                let n = t.incident[i].iter().map(|&f| t.area[f]).sum::<DVec3>();
                n.try_normalize()
                    .ok_or_else(|| bad("undefined incident area normal"))?
                    * f64::from(amount)
            }
            Brush::Grab { offset } => offset.as_dvec3(),
        };
        let q = (x + w * dv).as_vec3();
        if !q.is_finite() || q.abs().max_element() > 8192. {
            return Err(bad("stroke exceeds native coordinate range"));
        }
        if q != v {
            next[i] = q;
            any = true;
        }
    }
    if !any {
        return Err(error(
            "sculpt_no_change",
            "brush",
            "stroke does not move any saved vertex",
        ));
    }
    for (f, tri) in t.faces.iter().enumerate() {
        let n = area(tri.map(|i| next[i as usize]));
        if n.length_squared() < 1e-24 || n.dot(t.area[f]) <= 0. {
            return Err(error(
                "sculpt_fold",
                "brush",
                "stroke would collapse or turn a triangle past 90 degrees",
            ));
        }
    }
    Ok(next)
}
