//! Compact, clickable tool strip. Reuses the editor's eight-bit packed glyph
//! atlas. Only the strip is uploaded, and only when its labels change.
use super::{Action, Tool};
use glam::Vec2;
use minifb::Key;

pub(super) const HEIGHT: u32 = 76;
const GLYPHS: &[u8] = include_bytes!("../desktop_glyphs.bin");
const PANEL: [u8; 4] = [22, 30, 42, 255];
const INK: [u8; 4] = [14, 23, 35, 255];
const BUTTON: [u8; 4] = [42, 54, 71, 255];
const TEXT: [u8; 4] = [235, 241, 249, 255];
const MUTED: [u8; 4] = [170, 188, 211, 255];
const ACCENT: [u8; 4] = [118, 227, 202, 255];
const WARN: [u8; 4] = [255, 202, 122, 255];

const ACTIONS: [(Key, Action, &str, usize); 7] = [
    (Key::Key1, Action::Tool(0), "1  Raise", 76),
    (Key::Key2, Action::Tool(1), "2  Lower", 78),
    (Key::Key3, Action::Tool(2), "3  Smooth", 90),
    (Key::Key4, Action::Tool(3), "4  Flatten", 84),
    (Key::Z, Action::Undo, "Z  Undo", 74),
    (Key::Y, Action::Redo, "Y  Redo", 74),
    (Key::S, Action::Save, "S  Save", 74),
];

pub(super) fn keyboard(k: Key) -> Option<Action> {
    ACTIONS.iter().find(|row| row.0 == k).map(|row| row.1)
}

pub(super) struct Toolbar {
    pub pixels: Vec<[u8; 4]>,
    pub height: u32,
    pub dirty: bool,
    width: usize,
    hits: Vec<(usize, usize, Action)>,
    previous: String,
}

impl Toolbar {
    pub fn new([w, h]: [u32; 2]) -> Self {
        Self {
            pixels: vec![PANEL; (w * HEIGHT) as usize],
            height: if h >= 160 { HEIGHT } else { 0 },
            dirty: true,
            width: w as usize,
            hits: Vec::new(),
            previous: String::new(),
        }
    }

    pub fn click(&self, p: Vec2) -> Option<Action> {
        if self.height == 0 || !(9.0..39.0).contains(&p.y) {
            return None;
        }
        self.hits
            .iter()
            .find(|(start, end, _)| (*start..*end).contains(&(p.x as usize)))
            .map(|row| row.2)
    }

    pub fn sculpt(&mut self, tool: &Tool, summary: &str, state: &str, unsaved: bool) {
        let detail = format!(
            "[ ]   Size  {:.0} px      - +   Strength  {:.0}%",
            tool.radius,
            tool.strength * 100.
        );
        if !self.reset(format!(
            "{} {detail} {summary} {state} {unsaved}",
            tool.index
        )) {
            return;
        }
        let mut x = 14;
        for (_, action, title, width) in ACTIONS {
            if x + width > self.width {
                break;
            }
            let selected = matches!(action,Action::Tool(id) if id==tool.index);
            let save = matches!(action, Action::Save) && unsaved;
            let bg = if selected {
                ACCENT
            } else if save {
                WARN
            } else {
                BUTTON
            };
            for row in self.pixels.chunks_exact_mut(self.width).take(39).skip(9) {
                row[x..x + width].fill(bg);
            }
            self.hits.push((x, x + width, action));
            self.text(
                x + 11,
                15,
                title,
                if selected || save { INK } else { TEXT },
                false,
            );
            x += width + 6;
        }
        let end = if self.width >= 950 {
            self.text(x + 13, 15, &detail, TEXT, false)
        } else {
            x
        };
        if self.width >= 1100 {
            self.text(end + 28, 15, summary, MUTED, false);
        }
        let advance = self.text(15, 48, state, if unsaved { WARN } else { ACCENT }, false);
        if self.width < 950 {
            self.text(advance + 18, 48, &detail, TEXT, false);
        } else {
            self.text(advance+24,48,"Drag  Sculpt      Right  Orbit      Middle  Pan      Wheel  Zoom      F  Focus      Home  Reset      Shift  Smooth      Ctrl  Invert",MUTED,false);
        }
    }

    pub fn paging(&mut self, info: String) {
        if !self.reset(info.clone()) {
            return;
        }
        let x = self.text(14, 14, "Virtual geometry", ACCENT, true);
        self.text(x + 24, 15, &info, TEXT, false);
        self.text(14,47,"Right drag  Orbit      Middle drag  Pan      Wheel  Zoom      Arrows  Turn      Home  Reset      Esc  Close",MUTED,false);
    }

    fn reset(&mut self, stamp: String) -> bool {
        if self.previous == stamp {
            return false;
        }
        self.previous = stamp;
        self.dirty = true;
        self.hits.clear();
        self.pixels.fill(PANEL);
        self.pixels[(HEIGHT as usize - 1) * self.width..].fill(BUTTON);
        true
    }

    fn text(&mut self, mut x: usize, y: usize, label: &str, color: [u8; 4], bold: bool) -> usize {
        for c in label.chars() {
            let code = match c as u32 {
                32..=126 => c as usize - 32,
                0x400..=0x45f => c as usize - 0x400 + 95,
                _ => 31,
            };
            let start = (code + 191 * usize::from(bold)) * 181;
            let advance = GLYPHS[start] as usize;
            if x + advance > self.width {
                break;
            }
            for row in 0..20 {
                for col in 0..18.min(advance + 2).min(self.width - x) {
                    let i = row * 18 + col;
                    let pair = GLYPHS[start + 1 + i / 2];
                    let a = u16::from(if i % 2 == 0 { pair >> 4 } else { pair & 15 });
                    if a == 0 {
                        continue;
                    }
                    let pixel = &mut self.pixels[(y + row) * self.width + x + col];
                    for j in 0..3 {
                        pixel[j] = ((u16::from(pixel[j]) * (15 - a) + u16::from(color[j]) * a + 7)
                            / 15) as u8;
                    }
                }
            }
            x += advance;
        }
        x
    }
}
