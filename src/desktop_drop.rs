//! An OS notification supplies one explicitly dropped local path. It is not
//! a command, editable project path, resource search root or provider input.
use super::{
    editor::{Editor, Effects},
    model::Document,
    studio::Tab,
};
use crate::{
    import,
    scene::{Scene, MAX_SCENE_BYTES},
    stock_top_texture_command::asset_io,
};
use std::{
    io::Read,
    path::{Path, PathBuf},
};

#[cfg(target_os = "linux")]
#[path = "desktop_drop_x11.rs"]
mod host;
#[cfg(windows)]
#[path = "desktop_drop_win.rs"]
mod host;
#[cfg(not(any(windows, target_os = "linux")))]
mod host {
    pub(in super::super) struct Receiver;
    impl Receiver {
        pub(in super::super) fn new(_: &minifb::Window) -> Result<Self, String> {
            Err("Native file drop is unavailable on this window".into())
        }
        pub(in super::super) fn deadline(&self) -> Option<std::time::Instant> {
            None
        }
        pub(in super::super) fn complete(&mut self, _ok: bool) {}
        pub(in super::super) fn take(&mut self) -> Option<super::DropResult> {
            None
        }
    }
}
pub(super) use host::Receiver;
type DropResult = Result<PathBuf, &'static str>;

// Freedesktop text/uri-list. Reject host authorities, query/fragment, naked
// paths, multiple selections, control bytes and invalid percent encodings.
#[cfg(any(test, target_os = "linux"))]
fn uri_list(data: &[u8]) -> DropResult {
    const BAD: &str = "Drop one local file (file:///...), not a URL or list.";
    if data.len() > 16384 {
        return Err(BAD);
    }
    let mut list = std::str::from_utf8(data)
        .map_err(|_| BAD)?
        .lines()
        .filter(|s| !s.is_empty() && !s.starts_with('#'));
    let leaf = list
        .next()
        .and_then(|s| s.strip_prefix("file://"))
        .filter(|s| s.starts_with('/') && !s.starts_with("//") && !s.contains(['?', '#']))
        .ok_or(BAD)?;
    if list.next().is_some() {
        return Err(BAD);
    }
    let mut bytes = Vec::with_capacity(leaf.len());
    let mut chars = leaf.bytes();
    while let Some(b) = chars.next() {
        let c = if b == b'%' {
            let digit = |b: Option<u8>| b.and_then(|c| char::from(c).to_digit(16)).ok_or(BAD);
            (16 * digit(chars.next())? + digit(chars.next())?) as u8
        } else {
            b
        };
        if c < 32 || c == 127 {
            return Err(BAD);
        }
        bytes.push(c);
    }
    let raw = String::from_utf8(bytes).map_err(|_| BAD)?;
    if raw.starts_with("//")
        || raw.contains('\\')
        || raw.split('/').any(|p| matches!(p, "." | ".."))
    {
        return Err(BAD);
    }
    Ok(PathBuf::from(raw))
}

pub(super) fn wanted(editor: &Editor) -> bool {
    editor.state.studio.as_ref().is_some_and(|s| {
        (s.passive() || matches!(s.tab, Tab::Scene | Tab::Library)) && !s.dragging_asset()
    })
}

enum Prepared {
    Open(Box<Document>),
    Append(Box<super::model::DroppedAsset>),
}
fn read(path: &Path, doc: &Document) -> crate::Result<Prepared> {
    let bad = |msg| crate::error("studio_drop", "drop", msg);
    if !path.is_absolute() || path.as_os_str().len() > 16384 {
        return Err(bad("expected one local absolute path"));
    }
    let glb = path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("glb"));
    let json = path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("json"));
    if !(glb || json) {
        return Err(bad("only local .glb and native .json files are admitted"));
    }
    if json && doc.dirty() {
        return Err(bad(
            "save or undo your current changes before opening a dropped project",
        ));
    }
    let cap = if glb {
        import::MAX_IMPORT_BYTES
    } else {
        MAX_SCENE_BYTES
    };
    let (file, proof) = asset_io::input(path, "drop", cap as u64)?;
    let mut bytes = Vec::new();
    file.take(cap as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| bad("cannot read file"))?;
    if bytes.len() > cap {
        return Err(bad("file exceeded the input budget"));
    }
    let result = if glb {
        doc.scene.require_no_stock_top()?;
        let mut candidate = doc.scene.clone();
        let report = import::into_scene(&bytes, import::ImportKind::Glb, &mut candidate)
            .map_err(|why| crate::error(why.code, why.path, why.message))?;
        crate::check_window_asset_warnings(path, &report)?;
        let ready = doc.prepare_dropped_asset(candidate)?;
        Prepared::Append(Box::new(ready))
    } else {
        let text =
            std::str::from_utf8(&bytes).map_err(|_| bad("expected native UTF-8 scene JSON"))?;
        let scene = Scene::parse(text.strip_prefix('\u{feff}').unwrap_or(text))?;
        scene.require_no_authored_rig_pose()?;
        scene.require_no_facial_form_for_desktop()?;
        // Never grant write authority to the dropped path (even on later Save).
        Prepared::Open(Box::new(
            Document::new(scene, None).map_err(|e| crate::error("studio_drop", "scene", e))?,
        ))
    };
    proof.check()?;
    Ok(result)
}
pub(super) fn deliver(e: &mut Editor, path: DropResult, fx: &mut Effects) -> bool {
    if !wanted(e) {
        return false;
    }
    fx.chrome = true;
    match path
        .map_err(str::to_string)
        .and_then(|path| read(&path, &e.doc).map_err(|e| e.to_string()))
    {
        Ok(Prepared::Open(doc)) => {
            e.doc = *doc;
            e.set_selected(0);
            e.state.offset = 0;
            if let Some(studio) = e.state.studio.as_mut() {
                studio.tree_start = 0;
            }
            fx.reset = true;
            fx.world = true;
            e.status(
                "Opened dropped JSON as a new document. Source unchanged.",
                false,
            );
            true
        }
        Ok(Prepared::Append(ready)) => {
            let select = e.doc.scene.objects.len();
            e.doc.commit_dropped_asset(*ready);
            e.set_selected(select);
            if let Some(studio) = e.state.studio.as_mut() {
                studio.tree_start = select / 4 * 4;
            }
            fx.world = true;
            e.status(
                "Imported dropped GLB. Ctrl+Z outside Studio to undo.",
                false,
            );
            true
        }
        Err(msg) => {
            e.status(
                format!(
                    "Drop rejected: {}",
                    msg.chars().take(180).collect::<String>()
                ),
                true,
            );
            false
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unicode_uri_scope() {
        assert_eq!(
            uri_list(b"# drop\r\nfile:///tmp/%D0%90%20B.json\r\n").unwrap(),
            Path::new("/tmp/А B.json")
        );
        for bad in [
            "https://example.net/f.glb",
            "file://example.com/tmp/x.glb",
            "file:////server/f.glb",
            "file:///tmp/a.json\nfile:///tmp/b.glb",
            "file:///tmp/%",
            "file:///%2Fserver",
            "file:///tmp/%2e%2e/f.json",
            "file:///tmp/%00.json",
            "file:///a.json?x",
        ] {
            assert!(uri_list(bad.as_bytes()).is_err(), "{bad}");
        }
    }
}
