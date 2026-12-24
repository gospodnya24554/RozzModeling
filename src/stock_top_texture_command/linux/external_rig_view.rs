//! Read-only local GLB review. No editor, export encoder, or frame queue.
use super::{
    clip_value, direct_path, has_literal_suffix,
    playback::first_view,
    profile::{
        playback_cache::{DirectViewRig, Pose, PoseScratch, ViewClipSlot, ViewTimeline},
        DIRECT_MAX_INPUT,
    },
    usage, DescriptorFiles, LocalLeaf, PinnedInput,
};
use crate::{
    desktop::{AuthoredClipInput as Input, AuthoredClipSurface},
    error,
    render::Renderer,
    scene::{Camera, Generated, Light},
    stock_top_texture_command::RIG_VIEW_ASSET_FLAG,
    Result, SceneError,
};
use serde_json::json;
use std::{
    path::Path,
    time::{Duration, Instant},
};

const DIMS: (u32, u32) = (320, 240);
const PIXELS: usize = DIMS.0 as usize * DIMS.1 as usize;
const HZ: u128 = 24;
const SECOND: u128 = 1_000_000_000;
const VIEW_SECONDS: f64 = 30.0;

struct Args<'a> {
    asset: &'a Path,
    clip: &'a str,
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let expected = || usage("window", "expected --rig-asset FILE.glb --clip NAME only");
        if args.len() != 4 {
            return Err(expected());
        }
        let (mut asset, mut clip) = (None, None);
        for [option, value] in args.as_chunks::<2>().0 {
            match option.as_str() {
                RIG_VIEW_ASSET_FLAG if asset.is_none() => {
                    let path = direct_path(value, RIG_VIEW_ASSET_FLAG)?;
                    if value.starts_with("--") || !has_literal_suffix(path, value, ".glb") {
                        return Err(usage(
                            RIG_VIEW_ASSET_FLAG,
                            "expected a direct local .glb path",
                        ));
                    }
                    asset = Some(path);
                }
                "--clip" => clip_value(&mut clip, value)?,
                _ => return Err(expected()),
            }
        }
        Ok(Self {
            asset: asset.ok_or_else(expected)?,
            clip: clip.ok_or_else(expected)?,
        })
    }
}

/// Anchor once, never accumulate repeated float timestamps. Due late ticks
/// skip obsolete frames, while the exact authored terminal key is always due.
#[derive(Clone, Copy)]
struct Clock {
    wall: Duration,
    time: f64,
}

impl Clock {
    fn until_end(self, end: f64) -> Duration {
        Duration::from_nanos(((end - self.time) * SECOND as f64).ceil() as u64)
    }

    fn elapsed(self, now: Duration) -> Duration {
        now.saturating_sub(self.wall)
    }

    fn sample(self, end: f64, now: Duration) -> f64 {
        let elapsed = self.elapsed(now);
        if elapsed >= self.until_end(end) {
            return end;
        }
        let frame = elapsed.as_nanos() * HZ / SECOND;
        (self.time + frame as f64 / HZ as f64).min(end)
    }

    fn next(self, end: f64, now: Duration) -> Duration {
        let frame = self.elapsed(now).as_nanos() * HZ / SECOND + 1;
        let ns = (frame * SECOND).div_ceil(HZ);
        self.wall
            + self
                .until_end(end)
                .min(Duration::from_nanos(ns.min(u64::MAX as u128) as u64))
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Ticket {
    serial: u128,
    slot: ViewClipSlot,
    time: f64,
    interval: [usize; 2],
}

enum Submission {
    Accepted,
    LostFocus,
}

struct Viewer<'a> {
    rig: DirectViewRig<'a>,
    active: ViewClipSlot,
    switch_to: Option<ViewClipSlot>,
    switch_error: Option<SceneError>,
    scratch: PoseScratch,
    renderer: Renderer,
    camera: Camera,
    light: Light,
    pinned: &'a dyn Fn() -> Result<()>,
    front: Vec<u32>,
    #[cfg(test)]
    last_drawn_world: Option<Generated>,
    displayed: Option<Ticket>,
    staged: Option<Ticket>,
    seek: Option<f64>,
    playing: Option<Clock>,
    stopped: Option<SceneError>,
    closed: bool,
    serial: u128,
    rendered: u64,
    presented: u64,
}

fn view_extent(clip: &ViewTimeline<'_>) -> Result<(f64, f64)> {
    let (start, end) = clip.extent();
    if clip.keys() < 2 || !(0.0 < end - start && end - start <= VIEW_SECONDS) {
        return Err(error(
            "external_rig_view_budget",
            "--clip",
            "viewer needs at least two authored keys over at most 30 seconds",
        ));
    }
    Ok((start, end))
}

impl<'a> Viewer<'a> {
    fn open(rig: DirectViewRig<'a>, pinned: &'a dyn Fn() -> Result<()>) -> Result<Self> {
        let active = ViewClipSlot::Initial;
        let (start, _) = view_extent(&rig.timeline(active).expect("initial clip"))?;
        let mut scratch = rig.base().scratch();
        let pose = rig.pose(active, start, &mut scratch)?;
        let (camera, light) = first_view(rig.base(), &pose);
        let mut reader = Self {
            rig,
            active,
            switch_to: None,
            switch_error: None,
            scratch,
            renderer: Renderer::new(),
            camera,
            light,
            pinned,
            front: vec![0; PIXELS],
            #[cfg(test)]
            last_drawn_world: None,
            displayed: None,
            staged: None,
            seek: Some(start),
            playing: None,
            stopped: None,
            closed: false,
            serial: 0,
            rendered: 0,
            presented: 0,
        };
        reader.stage_pose(active, start, pose)?;
        Ok(reader)
    }

    fn timeline(&self) -> ViewTimeline<'_> {
        self.rig.timeline(self.active).expect("committed clip")
    }

    fn can_switch(&self) -> bool {
        self.rig.timeline(ViewClipSlot::Other).is_some()
    }

    fn valid(&self) -> bool {
        !self.closed && self.stopped.is_none()
    }

    fn staged(&self) -> Option<Ticket> {
        self.staged
    }

    fn stop(&mut self, why: SceneError) {
        self.staged = None;
        self.playing = None;
        self.seek = None;
        self.switch_to = None;
        self.stopped = Some(why);
    }

    fn event(&mut self, input: Input, now: Duration) {
        if input == Input::Close {
            self.closed = true;
            self.staged = None;
            self.playing = None;
            self.seek = None;
            self.switch_to = None;
            return;
        }
        if !self.valid() || input == Input::None {
            return;
        }
        if input == Input::Switch {
            if self.displayed.is_some() && self.can_switch() {
                let other = match self.active {
                    ViewClipSlot::Initial => ViewClipSlot::Other,
                    ViewClipSlot::Other => ViewClipSlot::Initial,
                };
                // A recognized second switch edge supersedes the pending
                // request without committing it; there is never a backlog.
                self.switch_to = if self.switch_to.is_some() {
                    None
                } else {
                    Some(other)
                };
                self.switch_error = None;
                self.playing = None;
                self.staged = None;
                self.seek = None;
            }
            return;
        }
        let (start, end) = self.timeline().extent();
        let displayed = self.displayed.map_or(start, |p| p.time);
        match input {
            Input::Toggle => {
                self.staged = None;
                self.seek = None;
                self.switch_to = None;
                self.switch_error = None;
                if self.playing.take().is_none() {
                    let time = if self.displayed.is_none() || displayed == end {
                        // An explicit restart is a real visit to authored
                        // key zero, even if the first draw is itself delayed.
                        self.seek = Some(start);
                        start
                    } else {
                        displayed
                    };
                    self.playing = Some(Clock { wall: now, time });
                }
            }
            Input::Blurred => {
                // Initial paused display is allowed even if X11 focus is
                // elsewhere, but focus loss never advances a playing clip.
                let switching = self.switch_to.take().is_some();
                if self.playing.take().is_some()
                    || switching
                    || self.displayed.is_some() && self.staged.is_some()
                {
                    self.staged = None;
                    self.seek = None;
                }
            }
            Input::Previous | Input::Next | Input::First | Input::Last => {
                // Several committed input edges may supersede a staged
                // key. Space always starts from the actually shown frame.
                let at = self.seek.unwrap_or(displayed);
                let clip = self.timeline();
                let key = match input {
                    Input::First => 0,
                    Input::Last => clip.keys() - 1,
                    Input::Previous => (0..clip.keys()).rfind(|&k| clip.time(k) < at).unwrap_or(0),
                    Input::Next => (0..clip.keys())
                        .find(|&k| clip.time(k) > at)
                        .unwrap_or(clip.keys() - 1),
                    _ => unreachable!(),
                };
                let time = clip.time(key);
                self.playing = None;
                self.staged = None;
                self.seek = Some(time);
                self.switch_to = None;
                self.switch_error = None;
            }
            Input::None | Input::Switch | Input::Close => unreachable!(),
        }
    }

    fn stage_pose(&mut self, slot: ViewClipSlot, time: f64, pose: Pose) -> Result<()> {
        let world = Generated {
            meshes: pose.meshes,
            camera: self.camera,
            light: self.light,
        };
        self.renderer
            .render(&world, &self.camera, DIMS.0, DIMS.1)
            .map_err(|why| error("render", "window", why))?;
        #[cfg(test)]
        {
            // The test observes the exact vertices consumed by the raster,
            // not a pose obtained from a second evaluation of the clip.
            self.last_drawn_world = Some(world);
        }
        self.serial += 1;
        self.rendered = self.rendered.saturating_add(1);
        self.staged = Some(Ticket {
            serial: self.serial,
            slot,
            time,
            interval: pose.interval,
        });
        Ok(())
    }

    fn stage_time(&mut self, slot: ViewClipSlot, time: f64) -> Result<()> {
        let pose = self.rig.pose(slot, time, &mut self.scratch)?;
        self.stage_pose(slot, time, pose)
    }

    fn stage(&mut self, now: Duration) {
        if !self.valid() || self.staged.is_some() {
            return;
        }
        if let Some(slot) = self.switch_to {
            // Validate and render exactly the destination's authored first
            // key without changing the displayed clip, camera or clock.
            let target = self.rig.timeline(slot).expect("requested clip");
            let result = view_extent(&target).and_then(|(start, _)| self.stage_time(slot, start));
            if let Err(why) = result {
                self.switch_to = None;
                self.switch_error = Some(why);
            }
            return;
        }
        let end = self.timeline().extent().1;
        let target = self
            .seek
            .or_else(|| self.playing.map(|clock| clock.sample(end, now)));
        let Some(time) = target else {
            return;
        };
        if self.displayed.is_some_and(|p| p.time == time) {
            self.seek = None;
            if time == end {
                self.playing = None;
            }
            return;
        }
        if let Err(why) = self.stage_time(self.active, time) {
            self.stop(why);
        }
    }

    fn deadline(&self, now: Duration) -> Option<Duration> {
        self.playing
            .map(|clock| clock.next(self.timeline().extent().1, now))
    }

    fn present(
        &mut self,
        ticket: Ticket,
        callback: impl FnOnce(&[u32]) -> Result<Submission>,
    ) -> bool {
        if !self.valid() || self.staged != Some(ticket) {
            return false;
        }
        // Verify the exact same initially pinned source immediately before
        // the synchronous submission. Neither failed validation nor an
        // unacknowledged submit may replace the retained displayed pixels.
        match (self.pinned)().and_then(|()| callback(self.renderer.pixels())) {
            Ok(Submission::Accepted) => {}
            Ok(Submission::LostFocus) => {
                self.event(Input::Blurred, Duration::ZERO);
                return false;
            }
            Err(why) => {
                self.stop(why);
                return false;
            }
        }
        self.front.copy_from_slice(self.renderer.pixels());
        self.staged = None;
        self.seek = None;
        self.active = ticket.slot;
        self.switch_to = None;
        self.displayed = Some(ticket);
        self.presented = self.presented.saturating_add(1);
        if ticket.time == self.timeline().extent().1 {
            self.playing = None;
        }
        true
    }

    fn status(&self) -> &'static str {
        if self.stopped.is_some() {
            "Stopped"
        } else if self.playing.is_some() {
            "Playing"
        } else if self
            .displayed
            .is_some_and(|p| p.time == self.timeline().extent().1)
        {
            "Finished"
        } else {
            "Paused"
        }
    }

    fn title(&self) -> String {
        let clip = self.timeline();
        let about = self.displayed.map_or_else(
            || "No frame".into(),
            |mark| {
                let [a, b] = mark.interval.map(|i| i + 1);
                let key = if a == b {
                    a.to_string()
                } else {
                    format!("{a}-{b}")
                };
                format!("{:.3}s key {key}/{}", mark.time, clip.keys())
            },
        );
        let keys = if self.can_switch() {
            "Space play/pause | Left/Right keys | C switch clip | Esc"
        } else {
            "Space play/pause | Left/Right keys | Esc"
        };
        let info = self
            .stopped
            .as_ref()
            .or(self.switch_error.as_ref())
            .map_or(keys, |why| why.code);
        format!("{} | {} | {} | {info}", clip.name, self.status(), about)
    }

    fn report(&self, n: usize) -> String {
        let rig = self.rig.base();
        let clip = self.timeline();
        json!({
            "ok": true, "command":"window", "scope":"external_rig_clip_view", "backend":"software",
            "animation":clip.name, "keys":clip.keys(), "joints":rig.joints(),
            "vertices":rig.vertices(), "triangles":rig.triangles(),
            "width":DIMS.0, "height":DIMS.1, "rendered_frames":self.rendered,
            "presented_frames":self.presented, "stopped":self.stopped,
            "work":{"source_reads":1,"source_bytes":n,"base64_decodes":0,"profile_parses":1,"renderers":1},
        }).to_string()
    }
}

fn with_view<T>(
    args: Args<'_>,
    use_view: impl FnOnce(&mut Viewer<'_>, usize) -> Result<T>,
) -> Result<T> {
    let source = LocalLeaf::pin(args.asset, RIG_VIEW_ASSET_FLAG)?;
    let descriptors = DescriptorFiles::open()
        .map_err(|why| error("external_rig_descriptor_support", "window", why))?;
    let PinnedInput { bytes, file, stamp } = source.read_pinned(&descriptors, DIRECT_MAX_INPUT)?;
    let n = bytes.len();
    let pinned = || {
        source
            .verify_snapshot(&file, stamp, n)
            .map_err(|_| source.changed())
    };
    let rig = DirectViewRig::from_glb(&bytes, args.clip)?;
    let mut viewer = Viewer::open(rig, &pinned)?;
    use_view(&mut viewer, n)
}

pub(in super::super) fn run(args: &[String]) -> Result<String> {
    let args = Args::parse(args)?;
    with_view(args, |view, n| {
        let origin = Instant::now();
        let mut screen = AuthoredClipSurface::open(DIMS)?;
        screen.title(&view.title());
        loop {
            view.event(screen.input(), origin.elapsed());
            if view.closed {
                break;
            }
            view.stage(origin.elapsed());
            if let Some(ticket) = view.staged() {
                if screen.pending()? {
                    // Drain already queued input against the last committed
                    // canvas, not the candidate. A new accepted action
                    // invalidates this ticket before a native submission.
                    screen.draw(&view.front)?;
                    view.event(screen.input(), origin.elapsed());
                }
                let switching = ticket.slot != view.active;
                let mut restore = false;
                if view.present(ticket, |pixels| {
                    if switching && !screen.has_focus() {
                        return Ok(Submission::LostFocus);
                    }
                    // minifb may observe a focus change while it pumps
                    // submission events. Do not commit the new clip then;
                    // a surviving window is redrawn from the retained RGB.
                    restore = switching;
                    screen.draw(pixels)?;
                    if screen.is_open() {
                        Ok(if switching && !screen.has_focus() {
                            Submission::LostFocus
                        } else {
                            Submission::Accepted
                        })
                    } else {
                        Err(error(
                            "external_rig_view_closed",
                            "window",
                            "window closed before presentation acknowledgement",
                        ))
                    }
                }) {
                    screen.title(&view.title());
                    // The submit pump may have captured the next input.
                    continue;
                }
                screen.title(&view.title());
                view.event(screen.input(), origin.elapsed());
                if !view.closed {
                    if restore || view.stopped.is_some() {
                        screen.draw(&view.front)?;
                    }
                    // Process a superseding seek or a surviving error
                    // presentation's input before waiting.
                    continue;
                }
            }
            if view.closed {
                break;
            }
            screen.title(&view.title());
            screen.wait(view.deadline(origin.elapsed()).map(|at| origin + at))?;
            if screen.pending()? {
                screen.draw(&view.front)?;
            }
        }
        Ok(view.report(n))
    })
}

#[cfg(test)]
#[path = "external_rig_view_tests.rs"]
mod tests;
