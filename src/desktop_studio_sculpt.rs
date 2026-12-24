//! Orthographic control-point view of the selected object, not a ray pick
//! through the scene. The displayed dots and picking use the exact same map.
use super::{Editor, Effects, Layout, Rect, Sample};
use crate::scene::{Geometry, Object};
use glam::{DVec2, Vec3};
use serde_json::json;

pub(crate) const NAMES: [&str; 3] = ["Smooth", "Inflate", "Grab"];
pub(crate) const AXES: [&str; 3] = ["XY", "YZ", "ZX"];
const FRACTIONS: [f64; 3] = [0.25, 0.125, 0.5];

pub(crate) fn geometry(o: &Object) -> Option<(&[Vec3], usize)> {
    if o.base_color_texture.is_some()
        || o.normal_texture.is_some()
        || o.metallic_roughness_texture.is_some()
    {
        return None;
    }
    match &o.geometry {
        Geometry::Mesh {
            positions,
            indices,
            uv,
            normals,
        }
        | Geometry::MeshPacked {
            positions,
            indices,
            uv,
            normals,
        }
        | Geometry::MeshCompact {
            positions,
            indices,
            uv,
            normals,
        } if uv.is_empty()
            && normals.is_empty()
            && positions.len() <= 4096
            && indices.len() <= 3 * 8192 =>
        {
            Some((positions, indices.len() / 3))
        }
        _ => None,
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Map {
    rect: Rect,
    middle: DVec2,
    scale: f64,
    axis: usize,
    extent: f64,
}
impl Map {
    pub(crate) fn new(p: &[Vec3], rect: Rect, axis: usize) -> Option<Self> {
        if p.is_empty() || rect.w < 16 || rect.h < 16 || axis >= 3 {
            return None;
        }
        let mut min = glam::DVec3::splat(f64::INFINITY);
        let mut max = -min;
        for v in p {
            min = min.min(v.as_dvec3());
            max = max.max(v.as_dvec3());
        }
        let ext = max - min;
        let mid = (min + max) * 0.5;
        let u = axis;
        let v = (axis + 1) % 3;
        let scale = ((rect.w - 12) as f64 / ext[u]).min((rect.h - 12) as f64 / ext[v]);
        if !scale.is_finite() || scale <= 0. {
            return None;
        }
        Some(Self {
            rect,
            middle: DVec2::new(mid[u], mid[v]),
            scale,
            axis,
            extent: ext.max_element(),
        })
    }
    pub(crate) fn pixel(self, p: Vec3) -> (usize, usize) {
        let q = (DVec2::new(f64::from(p[self.axis]), f64::from(p[(self.axis + 1) % 3]))
            - self.middle)
            * self.scale;
        let (x, y) = (self.rect.x + self.rect.w / 2, self.rect.y + self.rect.h / 2);
        (
            (x as f64 + q.x).round() as usize,
            (y as f64 - q.y).round() as usize,
        )
    }
    fn nearest(self, points: &[Vec3], pos: (usize, usize)) -> Option<Vec3> {
        let mut best = None::<(usize, f32, Vec3)>;
        for &v in points {
            let (x, y) = self.pixel(v);
            let dd = x.abs_diff(pos.0).pow(2) + y.abs_diff(pos.1).pow(2);
            let z = v[(self.axis + 2) % 3];
            if dd <= 64
                && best
                    .as_ref()
                    .is_none_or(|(d, h, _)| dd < *d || dd == *d && z > *h)
            {
                best = Some((dd, z, v));
            }
        }
        best.map(|p| p.2)
    }
    fn offset(self, begin: (usize, usize), end: (usize, usize)) -> Vec3 {
        let mut v = Vec3::ZERO;
        v[self.axis] = ((end.0 as f64 - begin.0 as f64) / self.scale) as f32;
        v[(self.axis + 1) % 3] = ((begin.1 as f64 - end.1 as f64) / self.scale) as f32;
        v
    }
}
#[derive(Clone, Copy)]
struct Pending {
    selected: usize,
    stamp: (u64, u64),
    start: (usize, usize),
    center: Vec3,
    map: Map,
    radius: f32,
    brush: usize,
}
#[derive(Default)]
pub(crate) struct Controls {
    pub(crate) brush: usize,
    pub(crate) axis: usize,
    size: usize,
    pending: Option<Pending>,
}
impl Controls {
    pub(crate) fn cancel(&mut self) -> bool {
        self.pending.take().is_some()
    }
    pub(crate) fn radius_label(&self) -> &'static str {
        ["R 25%", "R 12.5%", "R 50%"][self.size]
    }
    pub(crate) fn active_point(&self) -> Option<(usize, usize)> {
        self.pending.map(|g| g.map.pixel(g.center))
    }
}
fn apply(e: &mut Editor, cmd: serde_json::Value, label: &str, fx: &mut Effects) {
    let batch = json!({"version":1,"commands":[cmd]}).to_string();
    match e.doc.apply_live_commands(&batch) {
        Ok(true) => {
            fx.world = true;
            e.status(
                format!("{label} applied. Ctrl+Z outside Studio to undo."),
                false,
            );
        }
        Ok(false) => e.status("No mesh change.", false),
        Err(why) => e.status(format!("Modeling rejected: {}", why.message), true),
    }
    fx.chrome = true;
}
pub(super) fn dispatch(c: &mut Controls, e: &mut Editor, l: &Layout, s: Sample, fx: &mut Effects) {
    let Some(panel) = l.studio_panel() else {
        return;
    };
    let rect = panel.sculpt_pad();
    if let Some(at) = s.press {
        // Any second press before a release interrupts the old stroke.
        c.cancel();
        if let Some(i) = (0..3).find(|&i| panel.sculpt_brush(i).has(at)) {
            c.brush = i;
            e.status(
                format!("Sculpt / {}. Choose a dot on the selected mesh.", NAMES[i]),
                false,
            );
            fx.chrome = true;
            return;
        }
        if let Some(i) = (0..4).find(|&i| panel.sculpt_action(i).has(at)) {
            match i {
                0 => {
                    c.axis = (c.axis + 1) % 3;
                    e.status(format!("Sculpt view / {}", AXES[c.axis]), false);
                }
                1 => {
                    c.size = (c.size + 1) % 3;
                    e.status(format!("Sculpt radius / {}", c.radius_label()), false);
                }
                _ => {
                    let Some(o) = e.doc.scene.objects.get(e.state.selected) else {
                        e.status("Select a mesh first.", true);
                        return;
                    };
                    let Some((_, count)) = geometry(o) else {
                        e.status(
                            "This control needs a plain mesh with at most 4096 vertices.",
                            true,
                        );
                        return;
                    };
                    let cmd = if i == 2 {
                        json!({"op":"simplify_mesh","id":o.id,"target_triangles":(3*count/4).max(1)})
                    } else {
                        json!({"op":"unwrap_mesh","id":o.id})
                    };
                    apply(e, cmd, if i == 2 { "LOD" } else { "UV atlas" }, fx);
                }
            }
            fx.chrome = true;
            return;
        }
        if rect.has(at) {
            let hit = e
                .doc
                .scene
                .objects
                .get(e.state.selected)
                .and_then(geometry)
                .and_then(|(p, _)| {
                    let m = Map::new(p, rect, c.axis)?;
                    let center = m.nearest(p, at)?;
                    Some((m, center, (m.extent * FRACTIONS[c.size]).min(256.) as f32))
                });
            if let Some((map, center, radius)) = hit {
                c.pending = Some(Pending {
                    selected: e.state.selected,
                    stamp: e.doc.authored_stamp(),
                    start: at,
                    center,
                    map,
                    radius,
                    brush: c.brush,
                });
            } else {
                e.status("Choose a visible dot on a plain selected mesh.", true);
            }
            fx.chrome = true;
        }
    }
    if let Some(g) = c.pending {
        if e.doc.authored_stamp() != g.stamp || e.state.selected != g.selected || rect != g.map.rect
        {
            c.cancel();
            e.status("Stroke cancelled: selection or view changed.", true);
            fx.chrome = true;
            return;
        }
        if !s.left {
            c.cancel();
            fx.chrome = true;
            let Some(end) = s.cursor.filter(|&p| rect.has(p)) else {
                e.status("Stroke cancelled outside the point view.", false);
                return;
            };
            let brush = match g.brush {
                0 => json!({"kind":"smooth","strength":0.4}),
                1 => json!({"kind":"inflate","amount":g.radius*0.12}),
                _ => {
                    let offset = g.map.offset(g.start, end);
                    if offset.length_squared() == 0. {
                        e.status("Drag a dot to grab it.", false);
                        return;
                    }
                    json!({"kind":"grab","offset":offset})
                }
            };
            let id = &e.doc.scene.objects[g.selected].id;
            apply(
                e,
                json!({"op":"sculpt_mesh","id":id,"center":g.center,"radius":g.radius,"brush":brush}),
                NAMES[g.brush],
                fx,
            );
        }
    }
}
