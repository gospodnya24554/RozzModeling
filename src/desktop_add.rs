//! Detached parameters for a first static bend. No scene access or defaults.
use crate::scene::PointBend;
use glam::Vec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DraftAxis {
    X,
    Y,
    Z,
}
impl DraftAxis {
    pub(super) const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }

    fn vector(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DraftField {
    Radius,
    Angle,
}
impl DraftField {
    pub(super) const ALL: [Self; 2] = [Self::Radius, Self::Angle];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Radius => "Radius (m)",
            Self::Angle => "Signed angle (deg)",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Radius => 0,
            Self::Angle => 1,
        }
    }
}

pub(super) struct AddDraft {
    pub(super) owner: String,
    pub(super) anchor: Vec3,
    pub(super) axis: Option<DraftAxis>,
    pub(super) focus: Option<DraftField>,
    pub(super) epoch: u64,
    text: [String; 2],
}

impl AddDraft {
    pub(super) fn new(owner: String, anchor: Vec3) -> Self {
        Self {
            owner,
            anchor,
            axis: None,
            focus: None,
            epoch: 0,
            text: Default::default(),
        }
    }

    pub(super) fn text(&self, field: DraftField) -> &str {
        &self.text[field.index()]
    }

    pub(super) fn select_axis(&mut self, axis: DraftAxis) {
        self.axis = Some(axis);
        self.focus = None;
        self.epoch = self.epoch.wrapping_add(1);
    }

    pub(super) fn focus(&mut self, field: DraftField) {
        self.focus = Some(field);
        self.epoch = self.epoch.wrapping_add(1);
    }

    pub(super) fn edit_text(&mut self, backspace: bool, bytes: &[u8]) -> bool {
        let Some(field) = self.focus else {
            return false;
        };
        let text = &mut self.text[field.index()];
        let mut changed = backspace && text.pop().is_some();
        for &ch in bytes {
            if text.len() < 24 && matches!(ch, b'0'..=b'9' | b'.' | b'-' | b'+' | b'e' | b'E') {
                text.push(ch as char);
                changed = true;
            }
        }
        if changed {
            self.epoch = self.epoch.wrapping_add(1);
        }
        changed
    }

    fn values(&self) -> Option<(Vec3, f32, f32)> {
        let radius = self.text(DraftField::Radius).parse::<f32>().ok()?;
        let angle = self.text(DraftField::Angle).parse::<f32>().ok()?;
        let (min, max) = PointBend::ANGLE_RANGE_DEG;
        if !(0.001..=2.35).contains(&radius) || !(min..=max).contains(&angle) || angle == 0. {
            return None;
        }
        Some((self.axis?.vector(), radius, angle))
    }

    pub(super) fn complete(&self) -> bool {
        self.values().is_some()
    }

    pub(super) fn controller(&self) -> Option<PointBend> {
        let (axis, radius, angle) = self.values()?;
        Some(PointBend::initial_static(self.anchor, axis, radius, angle))
    }
}
