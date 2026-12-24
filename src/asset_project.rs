//! Bounded native working sets backed by one external, content-deduplicated store.
//! No catalog entry names a filesystem resource. Legacy native Scene JSON keeps
//! its original limits, syntax and save representation.
#[path = "asset_world.rs"]
pub(crate) mod world;
use crate::{
    error, output,
    scene::{Scene, MAX_SCENE_BYTES},
    stock_top_texture_command::asset_io,
    texture::{Budget, Image},
    Result, SceneError,
};
use rozzmodeling_assets::{
    PackReader, PackWriter, Page, ReadStats, Stats, MAX_IMAGES_PER_PAGE, MAX_IMAGE_BYTES,
    MAX_PACK_BYTES, MAX_PAGES, MAX_PAGE_IMAGE_BYTES,
};
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
};

fn ext(path: &Path, name: &str) -> bool {
    path.extension()
        .is_some_and(|s| s.eq_ignore_ascii_case(name))
}
pub(crate) fn is_store(path: &Path) -> bool {
    ext(path, "rzassets") || world::path(path)
}
pub(crate) fn is_world(path: &Path) -> bool {
    world::path(path)
}
fn format(e: std::io::Error) -> SceneError {
    error("asset_format", "--store", e)
}
fn usage() -> SceneError {
    error("usage","asset-project","pack --out NEW.rzassets --scene PAGE.json [--png RAW.png ...] [--scene ...]; info --store FILE.rzassets; probe|extract|body|image|replace --store FILE.rzassets --page N (see docs/asset-project.md)")
}
fn out_io(e: impl std::fmt::Display) -> SceneError {
    error("output_io", "--out", e)
}
fn need_ext(p: &Path, e: &str) -> Result<()> {
    if ext(p, e) {
        Ok(())
    } else {
        Err(error(
            "asset_path",
            p.display(),
            format!("expected a direct .{e} file"),
        ))
    }
}
/// Normal render outputs can never name an existing store, its alias, or an
/// occupied/symlink destination. The renderer additionally publishes new-only.
pub(crate) fn guard_out(store: &Path, out: &Path) -> Result<()> {
    if is_store(out) || out == store {
        return Err(error(
            "output_conflict",
            out.display(),
            "never overwrite an asset store",
        ));
    }
    asset_io::new_output(out)
}
struct PinnedReader {
    reader: PackReader<File>,
    proof: asset_io::Proof,
}
impl PinnedReader {
    fn open(path: &Path) -> Result<Self> {
        need_ext(path, "rzassets")?;
        Self::open_handle(path)
    }
    fn open_world(path: &Path) -> Result<Self> {
        need_ext(path, "rzworld")?;
        Self::open_handle(path)
    }
    fn open_handle(path: &Path) -> Result<Self> {
        let (file, proof) = asset_io::input(path, "--store", MAX_PACK_BYTES)?;
        let reader = PackReader::open(file).map_err(format)?;
        proof.check()?;
        Ok(Self { reader, proof })
    }
    fn page(&mut self, index: usize) -> Result<Page> {
        self.proof.check()?;
        if index >= self.reader.stats().pages {
            return Err(error(
                "asset_page",
                "--page",
                "index is outside this project (page numbering starts at zero)",
            ));
        }
        let p = self.reader.page(index).map_err(format)?;
        self.proof.check()?;
        Ok(p)
    }
}
/// A catalog and a pinned source, not a resident copy of the project. The editor
/// keeps its own selected index and commits a new document only on success.
#[cfg(feature = "desktop")]
pub(crate) struct Pager {
    store: PinnedReader,
    spatial: Option<Box<world::Working>>,
}
#[cfg(feature = "desktop")]
impl Pager {
    pub(crate) fn open(path: &Path, index: usize) -> Result<(Self, Scene)> {
        if is_world(path) {
            if index != 0 {
                return Err(world::bad_page());
            }
            let mut store = PinnedReader::open_world(path)?;
            let mut spatial = world::Working::open(&mut store)?;
            let c = spatial.meta.home();
            let ids = spatial.meta.visible(&c, world::default_aspect());
            let scene = spatial.scene(&mut store, &ids, c)?;
            return Ok((
                Self {
                    store,
                    spatial: Some(Box::new(spatial)),
                },
                scene,
            ));
        }
        let mut me = Self {
            store: PinnedReader::open(path)?,
            spatial: None,
        };
        let scene = me.select(index)?;
        Ok((me, scene))
    }
    pub(crate) fn spatial(&self) -> Option<&world::Meta> {
        self.spatial.as_ref().map(|s| &s.meta)
    }
    pub(crate) fn spatial_scene(
        &mut self,
        ids: &[usize],
        camera: crate::scene::Camera,
    ) -> Result<Scene> {
        self.spatial
            .as_mut()
            .ok_or_else(world::bad_page)?
            .scene(&mut self.store, ids, camera)
    }
    pub(crate) fn check(&self) -> Result<()> {
        self.store.proof.check()
    }
    pub(crate) fn len(&self) -> usize {
        self.store.reader.stats().pages
    }
    pub(crate) fn select(&mut self, index: usize) -> Result<Scene> {
        let (scene, _) = materialize(self.store.page(index)?)?;
        self.store.proof.check()?;
        Ok(scene)
    }
}
pub(crate) fn load_scene(path: &Path, page: usize, aspect: f32) -> Result<Scene> {
    if is_world(path) {
        return world::load(path, page, aspect);
    }
    let mut r = PinnedReader::open(path)?;
    let (s, _) = materialize(r.page(page)?)?;
    r.proof.check()?;
    Ok(s)
}

fn local_read(path: &Path, flag: &'static str, limit: usize) -> Result<Vec<u8>> {
    local_read_pinned(path, flag, limit).map(|p| p.0)
}
fn local_read_pinned(
    path: &Path,
    flag: &'static str,
    limit: usize,
) -> Result<(Vec<u8>, asset_io::Proof)> {
    let (f, proof) = asset_io::input(path, flag, limit as u64)?;
    let len = f.metadata().map_err(|e| error("asset_io", flag, e))?.len();
    let mut b = Vec::with_capacity(len as usize);
    f.take(limit as u64 + 1)
        .read_to_end(&mut b)
        .map_err(|e| error("asset_io", flag, e))?;
    if b.len() > limit {
        return Err(error(
            "asset_limit",
            flag,
            "input exceeds the bounded working set",
        ));
    }
    proof.check()?;
    Ok((b, proof))
}
fn descriptor(b: &[u8]) -> Result<Scene> {
    let d = b.strip_prefix(b"\xef\xbb\xbf").unwrap_or(b);
    if d.len() > MAX_SCENE_BYTES || d.iter().find(|c| !c.is_ascii_whitespace()) != Some(&b'{') {
        return Err(error(
            "asset_descriptor",
            "page",
            "expected bounded native scene object",
        ));
    }
    let s: Scene = serde_json::from_slice(d).map_err(|e| error("asset_descriptor", "page", e))?;
    if !s.images.is_empty() {
        return Err(error(
            "asset_descriptor",
            "images",
            "external descriptor cannot carry embedded image bytes",
        ));
    }
    s.require_no_stock_top()?;
    Ok(s)
}
fn attach(scene: &mut Scene, images: Vec<Vec<u8>>, slots: &[usize], body_len: usize) -> Result<()> {
    // Strict inline-eligible working sets can still be exported and edited as
    // ordinary native JSON. A larger table can only serialize through this pack.
    let mut inline = Budget::default();
    let all = slots.iter().map(|&i| images[i].as_slice());
    let eligible = all.clone().all(|b| inline.charge(b).is_ok())
        && all.fold(body_len + 16, |n, b| {
            n.saturating_add(b.len().div_ceil(3) * 4 + 3)
        }) <= MAX_SCENE_BYTES;
    let unique = images
        .into_iter()
        .map(|b| Image::from_store(b, !eligible).map_err(|e| error(e.0, "images", e.1)))
        .collect::<Result<Vec<_>>>()?;
    scene.images = slots.iter().map(|&i| unique[i].clone()).collect();
    // Native validator first totals all encoded bytes and dimensions, then
    // decodes the chosen page only and validates every actual material binding.
    scene.validate()
}
fn materialize(p: Page) -> Result<(Scene, Vec<u8>)> {
    let mut scene = descriptor(&p.descriptor)?;
    if scene.objects.len() != p.objects {
        return Err(error(
            "asset_descriptor",
            "objects",
            "catalog disagrees with native object count",
        ));
    }
    attach(&mut scene, p.images, &p.image_slots, p.descriptor.len())?;
    Ok((scene, p.descriptor))
}

struct Input<'a> {
    scene: &'a Path,
    png: Vec<&'a Path>,
}
fn read_input(spec: &Input<'_>) -> Result<(Scene, Vec<u8>)> {
    need_ext(spec.scene, "json")?;
    let bytes = local_read(spec.scene, "--scene", MAX_SCENE_BYTES)?;
    let mut scene = if spec.png.is_empty() {
        let raw = std::str::from_utf8(&bytes).map_err(|e| error("input_encoding", "--scene", e))?;
        Scene::parse(raw.trim_start_matches('\u{feff}'))?
    } else {
        let mut s = descriptor(&bytes)?;
        let mut images = Vec::with_capacity(spec.png.len());
        let mut used = 0;
        for path in &spec.png {
            need_ext(path, "png")?;
            let b = local_read(
                path,
                "--png",
                MAX_IMAGE_BYTES.min(MAX_PAGE_IMAGE_BYTES - used),
            )?;
            used += b.len();
            images.push(b);
        }
        let slots = (0..images.len()).collect::<Vec<_>>();
        attach(&mut s, images, &slots, bytes.len())?;
        s
    };
    scene.require_no_stock_top()?;
    let images = std::mem::take(&mut scene.images);
    let body = serde_json::to_vec(&scene).map_err(|e| error("asset_descriptor", "page", e))?;
    scene.images = images;
    Ok((scene, body))
}
fn write_page(w: &mut PackWriter<'_, File>, s: &Scene, body: &[u8]) -> Result<()> {
    let refs = s.images.iter().map(Image::bytes).collect::<Vec<_>>();
    w.add_page(body, s.objects.len(), &refs)
        .map_err(|e| error("asset_pack", "page", e))
}
fn stats_json(s: Stats) -> Value {
    json!({"ok":true,"format":"RZASSET1","pages":s.pages,"objects":s.objects,"image_refs":s.image_refs,"unique_images":s.unique_images,"file_bytes":s.file_bytes})
}
fn report(r: &PinnedReader) -> Value {
    let mut v = stats_json(r.reader.stats());
    let ReadStats {
        reads,
        catalog_bytes,
        payload_bytes,
    } = r.reader.io();
    v["logical_reads"] = json!(reads);
    v["catalog_bytes_read"] = json!(catalog_bytes);
    v["payload_bytes_read"] = json!(payload_bytes);
    v["process_rss_bytes_at_report"] = json!(crate::output::rss_bytes());
    v
}
struct Opts<'a> {
    op: &'a str,
    store: Option<&'a Path>,
    out: Option<&'a Path>,
    page: Option<usize>,
    slot: Option<usize>,
    input: Vec<Input<'a>>,
}
impl<'a> Opts<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let mut a = args.iter().map(String::as_str);
        let mut o = Self {
            op: a.next().ok_or_else(usage)?,
            store: None,
            out: None,
            page: None,
            slot: None,
            input: Vec::new(),
        };
        while let Some(k) = a.next() {
            let v = a
                .next()
                .filter(|v| !v.is_empty() && !v.starts_with("--"))
                .ok_or_else(usage)?;
            match k {
                "--store" if o.store.is_none() => o.store = Some(Path::new(v)),
                "--out" if o.out.is_none() => o.out = Some(Path::new(v)),
                "--page" if o.page.is_none() => {
                    o.page = Some(v.parse::<usize>().map_err(|_| usage())?)
                }
                "--slot" if o.slot.is_none() => {
                    o.slot = Some(v.parse::<usize>().map_err(|_| usage())?)
                }
                "--scene" if o.input.len() < MAX_PAGES => o.input.push(Input {
                    scene: Path::new(v),
                    png: Vec::new(),
                }),
                "--png" => {
                    let i = o
                        .input
                        .last_mut()
                        .filter(|i| i.png.len() < MAX_IMAGES_PER_PAGE)
                        .ok_or_else(usage)?;
                    i.png.push(Path::new(v));
                }
                _ => return Err(usage()),
            }
        }
        let valid = match o.op {
            "pack" => {
                o.store.is_none()
                    && o.out.is_some()
                    && o.page.is_none()
                    && o.slot.is_none()
                    && !o.input.is_empty()
            }
            "replace" => {
                o.store.is_some()
                    && o.out.is_some()
                    && o.page.is_some()
                    && o.slot.is_none()
                    && o.input.len() == 1
            }
            "info" => {
                o.store.is_some()
                    && o.out.is_none()
                    && o.page.is_none()
                    && o.slot.is_none()
                    && o.input.is_empty()
            }
            "probe" => {
                o.store.is_some()
                    && o.out.is_none()
                    && o.page.is_some()
                    && o.slot.is_none()
                    && o.input.is_empty()
            }
            "extract" | "body" | "image" => {
                o.store.is_some()
                    && o.out.is_some()
                    && o.page.is_some()
                    && (o.op == "image") == o.slot.is_some()
                    && o.input.is_empty()
            }
            _ => false,
        };
        if !valid {
            return Err(usage());
        }
        Ok(o)
    }
}
pub(crate) fn run(args: &[String]) -> Result<String> {
    if args
        .first()
        .is_some_and(|s| s == "build-world" || s == "stream-world")
    {
        return world::run(args);
    }
    let o = Opts::parse(args)?;
    if o.op == "pack" || o.op == "replace" {
        let dst = o.out.unwrap();
        need_ext(dst, "rzassets")?;
        asset_io::new_output(dst)?;
        let mut previous = o.store.map(PinnedReader::open).transpose()?;
        let (mut raw, proof) = match previous.as_mut() {
            Some(r) => (Some(&mut r.reader), Some(&r.proof)),
            None => (None, None),
        };
        let mut result = None;
        // Independent input pages are snapshotted as they are packed, never held collectively.
        asset_io::publish(
            dst,
            |f| {
                let mut writer = PackWriter::new(f).map_err(out_io)?;
                if let Some(reader) = raw.as_mut() {
                    let replace = o.page.unwrap();
                    if replace >= reader.stats().pages {
                        return Err(error(
                            "asset_page",
                            "--page",
                            "replacement index outside project",
                        ));
                    }
                    for i in 0..reader.stats().pages {
                        let (s, body) = if i == replace {
                            read_input(&o.input[0])?
                        } else {
                            materialize(reader.page(i).map_err(format)?)?
                        };
                        write_page(&mut writer, &s, &body)?;
                    }
                } else {
                    for input in &o.input {
                        let (s, body) = read_input(input)?;
                        write_page(&mut writer, &s, &body)?;
                    }
                }
                let stats = writer.finish().map_err(out_io)?;
                result = Some(stats);
                usize::try_from(stats.file_bytes).map_err(out_io)
            },
            || proof.map_or(Ok(()), asset_io::Proof::check),
        )?;
        return Ok(stats_json(result.expect("successful private publication")).to_string());
    }
    let mut r = PinnedReader::open(o.store.unwrap())?;
    if o.op == "info" {
        return Ok(report(&r).to_string());
    }
    let (scene, body) = materialize(r.page(o.page.unwrap())?)?;
    if o.op == "probe" {
        r.proof.check()?;
        let mut v = report(&r);
        v["active_objects"] = json!(scene.objects.len());
        v["active_images"] = json!(scene.images.len());
        v["active_image_storage_bytes"] = json!(scene
            .images
            .iter()
            .map(Image::retained_bytes)
            .sum::<usize>());
        v["process_rss_bytes_after_page_load"] = json!(output::rss_bytes());
        return Ok(v.to_string());
    }
    let dst = o.out.unwrap();
    if o.op == "extract" && ext(dst, "rzassets") {
        asset_io::publish(
            dst,
            |f| {
                let mut w = PackWriter::new(f).map_err(out_io)?;
                write_page(&mut w, &scene, &body)?;
                usize::try_from(w.finish().map_err(out_io)?.file_bytes).map_err(out_io)
            },
            || r.proof.check(),
        )?;
        return Ok(report(&r).to_string());
    }
    guard_out(o.store.unwrap(), dst)?;
    let inline;
    let data = match o.op {
        "body" => {
            need_ext(dst, "json")?;
            &body[..]
        }
        "image" => {
            need_ext(dst, "png")?;
            scene
                .images
                .get(o.slot.unwrap())
                .ok_or_else(|| error("asset_slot", "--slot", "image slot outside this page"))?
                .bytes()
        }
        "extract" => {
            need_ext(dst, "json")?;
            scene.check_save_size().map_err(|_| {
                error(
                    "asset_inline_limit",
                    "--out",
                    "page is too large for legacy JSON; extract to .rzassets or use body/image",
                )
            })?;
            inline = serde_json::to_vec(&scene).map_err(out_io)?;
            &inline[..]
        }
        _ => return Err(usage()),
    };
    asset_io::publish(
        dst,
        |f| {
            f.write_all(data).map_err(out_io)?;
            Ok(data.len())
        },
        || r.proof.check(),
    )?;
    Ok(report(&r).to_string())
}
