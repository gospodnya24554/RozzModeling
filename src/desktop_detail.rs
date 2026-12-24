//! One independent snapshot window at a time. No mutable document or native
//! handle crosses threads. Closing the main editor cannot discard a sculpture.
use super::{Editor, Key, Keys};
use crate::{scene::Camera, Result};
use std::thread::{Builder, JoinHandle};

#[derive(Default)]
pub(super) struct Panel(Option<JoinHandle<Result<String>>>);
impl Panel {
    pub fn poll(&mut self, editor: &mut Editor) -> bool {
        if !self.0.as_ref().is_some_and(|job| job.is_finished()) {
            return false;
        }
        match self.0.take().unwrap().join() {
            Ok(Ok(message)) => editor.status(message, false),
            Ok(Err(e)) => editor.status(e.message, true),
            Err(_) => editor.status("Detail window stopped", true),
        }
        true
    }
    pub fn open(&mut self, keys: Keys, editor: &mut Editor, camera: Camera) -> bool {
        let alone = |k: Key| {
            let bit = 1u128 << k as usize;
            keys.edges == bit && keys.held & !bit == 0
        };
        let sculpt = alone(Key::F11);
        if !sculpt && !alone(Key::F7) {
            return false;
        }
        if self.0.is_some() {
            editor.status("Close the current GI or Sculpt window first.", true);
            return true;
        }
        let worker = Builder::new()
            .name("rozz-detail".into())
            .stack_size(8 << 20);
        let job = if sculpt {
            let s = editor.doc.scene.clone();
            let index = editor.state.selected;
            editor.status(
                "Sculpting a copy of the selected object. S saves a separate PLY.",
                false,
            );
            worker.spawn(move || crate::detail_cli::edit_selection(&s, index))
        } else {
            let mut world = editor.doc.preview.visible_world(&editor.doc.world).clone();
            world.camera = camera;
            editor.status("Opening a GI preview of this frame...", false);
            worker.spawn(move || {
                let info = crate::radiance::run(
                    &world,
                    crate::radiance::Request {
                        extent: [640, 360],
                        mode: "auto",
                        samples: 128,
                        output: None,
                        interactive: true,
                        frames: None,
                        indirect: true,
                        reflections: true,
                    },
                )?;
                Ok(format!(
                    "GI closed ({})",
                    info["adapter"]["traversal"].as_str().unwrap_or("GPU")
                ))
            })
        };
        match job {
            Ok(handle) => self.0 = Some(handle),
            Err(e) => editor.status(e.to_string(), true),
        }
        true
    }
}
impl Drop for Panel {
    fn drop(&mut self) {
        if let Some(job) = self.0.take() {
            let _ = job.join();
        }
    }
}
