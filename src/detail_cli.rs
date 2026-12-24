//! Keep high-density data outside the bounded procedural JSON document.
//! The regular Scene API, editor and offline CPU trace keep their old limits.
use crate::{
    dense_io,
    dense_sculpt::{self, Brush, Sculpt},
    error, virtual_geo, Result, Scene,
};
use glam::{Mat4, Vec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

struct Args<'a>(BTreeMap<&'a str, &'a str>);
impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let mut map = BTreeMap::new();
        let mut it = args.iter();
        while let Some(k) = it.next() {
            let v = it
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| error("usage", k, "missing value"))?;
            if !k.starts_with("--") || map.insert(k.as_str(), v.as_str()).is_some() {
                return Err(error("usage", k, "invalid or duplicate option"));
            }
        }
        Ok(Self(map))
    }
    fn take(&mut self, k: &str) -> Option<&'a str> {
        self.0.remove(k)
    }
    fn path(&mut self, k: &str) -> Result<&'a Path> {
        self.take(k)
            .map(Path::new)
            .ok_or_else(|| error("usage", k, "missing path"))
    }
    fn num<T: std::str::FromStr + PartialOrd + Copy + std::fmt::Display>(
        &mut self,
        k: &str,
        default: T,
        min: T,
        max: T,
    ) -> Result<T> {
        match self.take(k) {
            Some(s) => s
                .parse::<T>()
                .ok()
                .filter(|n| *n >= min && *n <= max)
                .ok_or_else(|| error("usage", k, format!("expected {min}..{max}"))),
            None => Ok(default),
        }
    }
    fn size(&mut self, [w, h]: [u32; 2]) -> Result<[u32; 2]> {
        let size = [
            self.num("--width", w, 1, 4096)?,
            self.num("--height", h, 1, 4096)?,
        ];
        if size[0] * size[1] > 4096 * 2160 {
            return Err(error("usage", "size", "pixel budget exceeded"));
        }
        Ok(size)
    }
    fn frames(&mut self) -> Result<Option<u32>> {
        if self.0.contains_key("--frames") {
            Ok(Some(self.num("--frames", 1, 1, 100000)?))
        } else {
            Ok(None)
        }
    }
    fn finish(&self) -> Result<()> {
        match self.0.keys().next() {
            Some(k) => Err(error("usage", k, "unsupported option for this command")),
            None => Ok(()),
        }
    }
}
fn load_scene(path: &str) -> Result<Scene> {
    let s = Scene::parse(&crate::read_json(Path::new(path), crate::MAX_SCENE_BYTES)?)?;
    s.require_no_stock_top()?;
    Ok(s)
}
fn mesh(a: &mut Args<'_>) -> Result<(Vec<Vec3>, Vec<u32>)> {
    let depth = a.num("--subdiv", 0u32, 0, 8)?;
    let (p, ix) = if let Some(path) = a.take("--mesh") {
        a.finish()?;
        dense_io::read(Path::new(path))?
    } else if let Some(path) = a.take("--scene") {
        let object = a.take("--object");
        a.finish()?;
        scene_mesh(&load_scene(path)?, object)?
    } else {
        let res = a.num("--sphere", 1024, 8, 2048)?;
        a.finish()?;
        dense_sculpt::sphere_mesh(res).map_err(|e| error("dense_mesh", "--sphere", e))?
    };
    refine(p, ix, depth)
}

fn scene_mesh(s: &Scene, object: Option<&str>) -> Result<(Vec<Vec3>, Vec<u32>)> {
    let (world, owners) = s.generate_for_system_trace()?;
    let mut p = Vec::new();
    let mut ix = Vec::new();
    for (m, owner) in world.meshes.iter().zip(owners) {
        if object.is_some_and(|id| id != s.objects[owner].id) {
            continue;
        }
        let base = p.len() as u32;
        p.extend(m.vertices.iter().map(|v| v.position));
        ix.extend(m.indices.iter().map(|i| i + base));
    }
    if ix.is_empty() {
        return Err(error("empty_geometry", "--object", "no selected triangles"));
    }
    Ok((p, ix))
}

// Indexed midpoint subdivision adds brush samples without rounding sharp edges
// or moving any original vertex. Never weld independent objects by position.
fn refine(mut p: Vec<Vec3>, mut ix: Vec<u32>, depth: u32) -> Result<(Vec<Vec3>, Vec<u32>)> {
    let limit = || {
        error(
            "dense_limit",
            "--subdiv",
            "subdivision exceeds the dense mesh budget",
        )
    };
    if ix.len() / 3 > dense_sculpt::MAX_TRIANGLES / 4usize.pow(depth) {
        return Err(limit());
    }
    for _ in 0..depth {
        let mut edges = std::collections::HashMap::<(u32, u32), u32>::new();
        let mut mid = |a: u32, b: u32| -> Result<u32> {
            let pair = (a.min(b), a.max(b));
            if let Some(&v) = edges.get(&pair) {
                return Ok(v);
            }
            if p.len() >= dense_sculpt::MAX_VERTICES {
                return Err(limit());
            }
            let i = p.len() as u32;
            p.push((p[a as usize] + p[b as usize]) * 0.5);
            edges.insert(pair, i);
            Ok(i)
        };
        let mut next = Vec::with_capacity(ix.len() * 4);
        for &[a, b, c] in ix.as_chunks::<3>().0 {
            let (x, y, z) = (mid(a, b)?, mid(b, c)?, mid(c, a)?);
            next.extend_from_slice(&[a, x, z, x, b, y, z, y, c, x, y, z]);
        }
        ix = next;
    }
    Ok((p, ix))
}
fn save(path: &Path, m: &Sculpt) -> Result<()> {
    dense_io::save(path, m.positions(), m.normals(), m.indices())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Stroke {
    brush: String,
    radius: f32,
    strength: f32,
    rays: Vec<[Vec3; 2]>,
}
fn replay(m: &mut Sculpt, path: &Path) -> Result<Value> {
    let strokes: Vec<Stroke> = serde_json::from_str(&crate::read_json(path, 1 << 20)?)
        .map_err(|e| error("invalid_strokes", path.display(), e))?;
    let count = strokes.iter().map(|s| s.rays.len()).sum::<usize>();
    if !(1..=4096).contains(&count) || strokes.len() > 256 {
        return Err(error(
            "invalid_strokes",
            "rays",
            "expected 1..4096 rays and up to 256 strokes",
        ));
    }
    let mut edits = 0;
    let mut times = Vec::new();
    let mut dirty = 0;
    for (i, s) in strokes.iter().enumerate() {
        let bad = |msg| error("invalid_strokes", i, msg);
        let b = match s.brush.as_str() {
            "raise" => Brush::Raise,
            "lower" => Brush::Lower,
            "smooth" => Brush::Smooth,
            "flatten" => Brush::Flatten,
            _ => return Err(bad("unknown brush")),
        };
        if s.rays.is_empty()
            || !(0.000001..=8192.).contains(&s.radius)
            || !(0.000001..=1.).contains(&s.strength)
        {
            return Err(bad("invalid radius, strength or empty stroke"));
        }
        for &[o, d] in &s.rays {
            let now = Instant::now();
            let hit = m.pick(o, d).ok_or_else(|| bad("ray missed the mesh"))?;
            edits += m.dab(hit, s.radius, s.strength, b);
            dirty += m.take_dirty().len();
            times.push(now.elapsed().as_secs_f64() * 1000.);
        }
        m.end_stroke();
    }
    if edits == 0 {
        return Err(error("empty_stroke", "rays", "no vertices affected"));
    }
    times.sort_by(f64::total_cmp);
    Ok(
        json!({"strokes":strokes.len(),"dabs":count,"vertex_edits":edits,"dirty_vertices":dirty,"dab_median_ms":times[count/2],"dab_p95_ms":times[(count*95).div_ceil(100)-1]}),
    )
}
fn numbered(p: &Path, n: usize) -> PathBuf {
    if n == 0 {
        p.to_owned()
    } else {
        p.with_file_name(format!(
            "{}-{n:03}.ply",
            p.file_stem().unwrap_or_default().to_string_lossy()
        ))
    }
}
fn sculpt(mut a: Args<'_>, interactive: bool) -> Result<Value> {
    let out = a.path("--out")?;
    if !out
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("ply"))
    {
        return Err(error("usage", "--out", "expected .ply"));
    }
    let script = a.take("--strokes");
    let size = if interactive {
        a.size([1152, 720])?
    } else {
        [0, 0]
    };
    let frames = if interactive { a.frames()? } else { None };
    let now = Instant::now();
    let (p, ix) = mesh(&mut a)?;
    let mut m = Sculpt::new(p, ix).map_err(|e| error("dense_mesh", "sculpt", e))?;
    let mut report = json!({"ok":true,"vertices":m.positions().len(),"triangles":m.indices().len()/3,"prepare_ms":now.elapsed().as_secs_f64()*1000.,"geometry_only":true});
    if let Some(script) = script {
        report["replay"] = replay(&mut m, Path::new(script))?;
    }
    if !interactive {
        save(out, &m)?;
        report["output"] = json!(out);
    } else {
        #[cfg(all(
            feature = "desktop",
            feature = "gpu",
            any(windows, target_os = "linux")
        ))]
        {
            let (window, files) = edit(&mut m, size, frames, script.is_some(), out)?;
            report["window"] = window;
            report["snapshots"] = json!(files);
        }
        #[cfg(not(all(
            feature = "desktop",
            feature = "gpu",
            any(windows, target_os = "linux")
        )))]
        {
            let _ = (size, frames, numbered);
            return Err(error(
                "gpu_surface_disabled",
                "sculpt",
                "requires desktop + gpu on Windows or Linux X11",
            ));
        }
    }
    Ok(report)
}
fn virtual_view(mut a: Args<'_>, interactive: bool) -> Result<Value> {
    let path = a.path("--store")?;
    let budget = a.num("--cache-mib", 64usize, 1, 256)? << 20;
    let err = a.num("--error-px", 2f32, 0., 1e6)?;
    let [w, h] = a.size([1152, 720])?;
    let frames = if interactive { a.frames()? } else { None };
    let distance = if !interactive {
        a.num("--distance", 3.0f32, 0.01, 10000.)?
    } else {
        3.
    };
    a.finish()?;
    let bad = |e| error("virtual_geometry", path.display(), e);
    let mut pager = virtual_geo::Pager::open(path, budget).map_err(bad)?;
    if interactive {
        #[cfg(all(
            feature = "desktop",
            feature = "gpu",
            any(windows, target_os = "linux")
        ))]
        {
            return crate::dense_window::view(&mut pager, [w, h], frames, err);
        }
        #[cfg(not(all(
            feature = "desktop",
            feature = "gpu",
            any(windows, target_os = "linux")
        )))]
        {
            let _ = frames;
            return Err(error(
                "gpu_surface_disabled",
                "window-virtual",
                "requires desktop + gpu on Windows or Linux X11",
            ));
        }
    }
    let (center, r) = pager.bounds();
    let eye = center + Vec3::Z * r * distance;
    let fov = 45f32.to_radians();
    let vp = Mat4::perspective_rh(fov, w as f32 / h as f32, 0.0001 * r, (distance + 3.) * r)
        * Mat4::look_at_rh(eye, center, Vec3::Y);
    let mut reports = Vec::new();
    for _ in 0..2 {
        let f = pager
            .frame(vp, eye, 0.5 * h as f32 / (0.5 * fov).tan(), err)
            .map_err(bad)?;
        let total = f.pages.iter().map(|p| p.indices.len() / 3).sum::<usize>();
        debug_assert_eq!(total, f.stats.triangles);
        reports.push(f.stats);
    }
    Ok(
        json!({"ok":true,"size":[w,h],"distance_radii":distance,"budget_bytes":budget,"error_px":err,"visits":reports}),
    )
}
#[cfg(feature = "gpu")]
fn gi(mut a: Args<'_>, interactive: bool) -> Result<Value> {
    let frames = if interactive { a.frames()? } else { None };
    let extent = a.size([640, 360])?;
    let output = a.take("--out").map(Path::new);
    if (!interactive && output.is_none())
        || output.is_some_and(|p| !p.extension().is_some_and(|x| x.eq_ignore_ascii_case("png")))
    {
        return Err(error("usage", "--out", "expected a new .png"));
    }
    let mode = a.take("--backend").unwrap_or("auto");
    let samples = a.num("--samples", if interactive { 128 } else { 16 }, 1, 4096)?;
    let indirect = a.num("--indirect", 1, 0, 1)? != 0;
    let reflections = a.num("--reflections", 1, 0, 1)? != 0;
    let scene = if let Some(path) = a.take("--scene") {
        load_scene(path)?
    } else {
        match a.take("--preset").unwrap_or("studio") {
            "studio" => crate::trace::studio_scene(),
            "island" => Scene::demo(),
            "human" => crate::character_scene(),
            _ => return Err(error("usage", "--preset", "studio, island or human")),
        }
    };
    a.finish()?;
    crate::radiance::run(
        &scene.generate()?,
        crate::radiance::Request {
            extent,
            mode,
            samples,
            output,
            interactive,
            frames,
            indirect,
            reflections,
        },
    )
}
pub fn dispatch(args: &[String]) -> Option<Result<String>> {
    let cmd = args.first()?.as_str();
    if !matches!(
        cmd,
        "rt-info"
            | "trace-gi"
            | "window-gi"
            | "sculpt"
            | "sculpt-batch"
            | "bake-sculpt"
            | "mega-geo"
            | "mega-gpu-cull"
            | "gi-cascade"
            | "gen-hdri"
            | "inspect-hdri"
            | "render-detail"
            | "pack-virtual"
            | "inspect-virtual"
            | "window-virtual"
    ) {
        return None;
    }
    Some((|| {
        let mut a = Args::parse(&args[1..])?;
        let report = match cmd {
            "sculpt" | "sculpt-batch" => sculpt(a, cmd == "sculpt")?,
            "bake-sculpt" => {
                use crate::sculpt_bake::{bake, BakeOptions, Projection};
                let out_dir = a.path("--out-dir")?.to_path_buf();
                let size = a.num("--size", 256u32, 32, 1024)?;
                let projection = match a.take("--projection") {
                    Some(s) => Projection::parse(s)?,
                    None => Projection::Sphere,
                };
                let ao_samples = a.num("--ao-samples", 16u32, 0, 64)?;
                let ao_radius = a
                    .take("--ao-radius")
                    .map(|s| {
                        s.parse::<f32>()
                            .ok()
                            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1000.0)
                            .ok_or_else(|| {
                                error("usage", "--ao-radius", "expected positive finite float")
                            })
                    })
                    .transpose()?;
                let roughness = a.num("--roughness", 0.58f32, 0.0, 1.0)?;
                let metallic = a.num("--metallic", 0.0f32, 0.0, 1.0)?;
                let normal_scale = a.num("--normal-scale", 1.25f32, 0.0, 4.0)?;
                let prefix = a.take("--prefix").unwrap_or("sculpt").to_owned();
                let low_out = a.take("--low-out").map(PathBuf::from);
                let (p, ix) = mesh(&mut a)?;
                let opts = BakeOptions {
                    size,
                    projection,
                    ao_samples,
                    ao_radius,
                    roughness,
                    metallic,
                    albedo: [212, 200, 184],
                    normal_scale,
                    low_out,
                    prefix,
                };
                bake(p, ix, &out_dir, &opts)?
            }
            "mega-geo" => {
                use rozz_mega_geo::{CameraView, ClusterDag};
                let error_px = a.num("--error-px", 2.0f32, 0.0, 64.0)?;
                let tri_budget = a.num("--budget", 0usize, 0, 10_000_000)?;
                let height_px = a.num("--height", 540u32, 64, 4320)?;
                let width_px = a.num("--width", 960u32, 64, 7680)?;
                let fov_y_deg = a.num("--fov", 42.0f32, 5.0, 140.0)?;
                let parse_vec3 =
                    |flag: &str, raw: Option<&str>, def: [f32; 3]| -> Result<[f32; 3]> {
                        let Some(s) = raw else {
                            return Ok(def);
                        };
                        let parts: Vec<f32> = s
                            .split(',')
                            .map(|t| t.trim().parse::<f32>())
                            .collect::<std::result::Result<_, _>>()
                            .map_err(|_| error("usage", flag, "expected x,y,z floats"))?;
                        if parts.len() != 3 || !parts.iter().all(|v| v.is_finite()) {
                            return Err(error("usage", flag, "expected 3 finite floats"));
                        }
                        Ok([parts[0], parts[1], parts[2]])
                    };
                let eye = parse_vec3("--eye", a.take("--eye"), [0.0, 1.5, 4.0])?;
                let target = parse_vec3("--target", a.take("--target"), [0.0, 0.0, 0.0])?;
                let (p, ix) = mesh(&mut a)?;
                let pos: Vec<[f32; 3]> = p.iter().map(Vec3::to_array).collect();
                let dag =
                    ClusterDag::build(&pos, &ix).map_err(|e| error("mega_geo", "build", e))?;
                let view = CameraView {
                    eye,
                    target,
                    up: [0.0, 1.0, 0.0],
                    fov_y_deg,
                    aspect: width_px as f32 / height_px as f32,
                    height_px,
                    near: 0.05,
                    far: 500.0,
                };
                let stats = dag.select_cut(&view, error_px, tri_budget);
                json!({
                    "ok": true,
                    "command": "mega-geo",
                    "backend": "cluster_dag_portable",
                    "hardware_clas": stats.hardware_clas,
                    "levels": dag.levels,
                    "build_ms": (dag.build_ms * 100.0).round() / 100.0,
                    "select_ms": (stats.select_ms * 1000.0).round() / 1000.0,
                    "total_clusters": stats.total_clusters,
                    "active_clusters": stats.active_clusters,
                    "culled_frustum": stats.culled_frustum,
                    "culled_backface": stats.culled_backface,
                    "lod_collapsed": stats.lod_collapsed,
                    "source_triangles": stats.source_triangles,
                    "active_triangles": stats.active_triangles,
                    "reduction_ratio": stats.reduction_ratio,
                    "blas_unique": stats.blas_unique,
                    "blas_reused_shared": stats.blas_reused_shared,
                    "clas_bytes": stats.clas_bytes,
                    "active_clas_bytes": stats.active_clas_bytes,
                    "flat_bvh_bytes": stats.flat_bvh_bytes,
                    "memory_saved_pct": stats.memory_saved_pct,
                    "error_px": stats.error_px,
                    "tri_budget": stats.tri_budget,
                })
            }
            "mega-gpu-cull" => {
                #[cfg(feature = "gpu")]
                {
                    use rozz_mega_geo::{CameraView, ClusterDag};
                    let error_px = a.num("--error-px", 2.0f32, 0.0, 64.0)?;
                    let height_px = a.num("--height", 540u32, 64, 4320)?;
                    let width_px = a.num("--width", 960u32, 64, 7680)?;
                    let fov_y_deg = a.num("--fov", 42.0f32, 5.0, 140.0)?;
                    let parse_vec3 =
                        |flag: &str, raw: Option<&str>, def: [f32; 3]| -> Result<[f32; 3]> {
                            let Some(s) = raw else {
                                return Ok(def);
                            };
                            let parts: Vec<f32> = s
                                .split(',')
                                .map(|t| t.trim().parse::<f32>())
                                .collect::<std::result::Result<_, _>>()
                                .map_err(|_| error("usage", flag, "expected x,y,z floats"))?;
                            if parts.len() != 3 || !parts.iter().all(|v| v.is_finite()) {
                                return Err(error("usage", flag, "expected 3 finite floats"));
                            }
                            Ok([parts[0], parts[1], parts[2]])
                        };
                    let eye = parse_vec3("--eye", a.take("--eye"), [0.0, 0.4, 3.8])?;
                    let target = parse_vec3("--target", a.take("--target"), [0.0, 0.0, 0.0])?;
                    let render_out = a.take("--render-out").map(PathBuf::from);
                    let (p, ix) = mesh(&mut a)?;
                    let pos: Vec<[f32; 3]> = p.iter().map(Vec3::to_array).collect();
                    let dag =
                        ClusterDag::build(&pos, &ix).map_err(|e| error("mega_geo", "build", e))?;
                    let view = CameraView {
                        eye,
                        target,
                        up: [0.0, 1.0, 0.0],
                        fov_y_deg,
                        aspect: width_px as f32 / height_px as f32,
                        height_px,
                        near: 0.05,
                        far: 500.0,
                    };
                    crate::gpu_mega_cull::run_gpu_cull(
                        &dag,
                        &pos,
                        &ix,
                        &view,
                        error_px,
                        render_out.as_deref(),
                    )?
                }
                #[cfg(not(feature = "gpu"))]
                {
                    return Err(error("gpu_disabled", cmd, "build with --features gpu"));
                }
            }
            "gi-cascade" => {
                let grid_dim = a.num("--grid", 24usize, 8, 48)?;
                let levels = a.num("--levels", 3usize, 1, 4)?;
                let base_rays = a.num("--rays", 16usize, 4, 64)?;
                let (p, ix) = mesh(&mut a)?;
                let pos: Vec<[f32; 3]> = p.iter().map(Vec3::to_array).collect();
                let colors = vec![[0.68f32, 0.64, 0.58]; ix.len() / 3];
                let cfg = rozz_gi_cascade::CascadeConfig {
                    grid_dim,
                    levels,
                    base_rays,
                    ..Default::default()
                };
                let field = rozz_gi_cascade::solve_cascades(&pos, &ix, &colors, &cfg)
                    .map_err(|e| error("gi_cascade", "solve", e))?;
                let r = field.report;
                json!({
                    "ok": true,
                    "command": "gi-cascade",
                    "backend": "radiance_cascades_3d_voxel",
                    "requires_rt_cores": false,
                    "grid_dim": r.grid_dim,
                    "levels": r.levels,
                    "voxels_total": r.voxels_total,
                    "voxels_occupied": r.voxels_occupied,
                    "probes_total": r.probes_total,
                    "rays_traced": r.rays_traced,
                    "voxelize_ms": r.voxelize_ms,
                    "trace_ms": r.trace_ms,
                    "merge_ms": r.merge_ms,
                    "total_ms": r.total_ms,
                    "mean_bounce_luma": r.mean_bounce_luma,
                    "max_bounce_luma": r.max_bounce_luma,
                    "memory_bytes": r.memory_bytes,
                })
            }
            "gen-hdri" => {
                let preset = a.take("--preset").unwrap_or("studio");
                let width = a.num("--width", 256u32, 16, 1024)?;
                let height = a.num("--height", 128u32, 8, 512)?;
                let out = a.path("--out")?;
                a.finish()?;
                let hdri = crate::env_hdri::Hdri::procedural(preset, width, height)?;
                let bytes = hdri.save(out)?;
                let info = hdri.analyze();
                json!({
                    "ok": true,
                    "command": "gen-hdri",
                    "preset": preset,
                    "out": out,
                    "bytes": bytes,
                    "analysis": info,
                })
            }
            "inspect-hdri" => {
                let input = a.path("--in")?;
                a.finish()?;
                let hdri = crate::env_hdri::Hdri::load(input)?;
                json!({
                    "ok": true,
                    "command": "inspect-hdri",
                    "in": input,
                    "analysis": hdri.analyze(),
                })
            }
            #[cfg(all(
                feature = "desktop",
                feature = "gpu",
                any(windows, target_os = "linux")
            ))]
            "render-detail" => {
                use crate::dense_window::{render, Subject};
                let out = a.path("--out")?;
                if !out
                    .extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("png"))
                {
                    return Err(error("usage", "--out", "expected a new .png"));
                }
                let extent = a.size([960, 600])?;
                let distance = a.num("--distance", 3.0f32, 0.01, 10000.)?;
                if let Some(path) = a.take("--store") {
                    let budget = a.num("--cache-mib", 64usize, 1, 256)? << 20;
                    let err = a.num("--error-px", 2f32, 0., 1e6)?;
                    a.finish()?;
                    let mut pager = virtual_geo::Pager::open(Path::new(path), budget)
                        .map_err(|e| error("virtual_geometry", path, e))?;
                    render(Subject::Virtual(&mut pager, err), extent, distance, out)?
                } else {
                    let (p, ix) = mesh(&mut a)?;
                    let mut m =
                        Sculpt::new(p, ix).map_err(|e| error("dense_mesh", "render-detail", e))?;
                    render(Subject::Sculpt(&mut m), extent, distance, out)?
                }
            }
            #[cfg(not(all(
                feature = "desktop",
                feature = "gpu",
                any(windows, target_os = "linux")
            )))]
            "render-detail" => {
                return Err(error(
                    "gpu_disabled",
                    cmd,
                    "requires desktop + gpu on Windows or Linux X11",
                ))
            }
            "pack-virtual" => {
                let out = a.path("--out")?;
                let (p, ix) = mesh(&mut a)?;
                let stats = virtual_geo::pack(out, &p, &ix)
                    .map_err(|e| error("virtual_geometry", out.display(), e))?;
                json!({"ok":true,"output":out,"geometry_only":true,"stats":stats})
            }
            "inspect-virtual" | "window-virtual" => virtual_view(a, cmd == "window-virtual")?,
            #[cfg(feature = "gpu")]
            "rt-info" => {
                a.finish()?;
                json!({"ok":true,"adapters":crate::rt_driver::adapters()})
            }
            #[cfg(feature = "gpu")]
            _ => gi(a, cmd == "window-gi")?,
            #[cfg(not(feature = "gpu"))]
            _ => return Err(error("gpu_disabled", cmd, "build with --features gpu")),
        };
        Ok(report.to_string())
    })())
}

#[cfg(all(
    feature = "desktop",
    feature = "gpu",
    any(windows, target_os = "linux")
))]
fn edit(
    m: &mut Sculpt,
    size: [u32; 2],
    frames: Option<u32>,
    unsaved: bool,
    out: &Path,
) -> Result<(Value, Vec<PathBuf>)> {
    let mut n = 0;
    let mut files = Vec::new();
    let window = crate::dense_window::run(m, size, frames, unsaved, |model| {
        while n < 10000
            && numbered(out, n)
                .try_exists()
                .map_err(|e| error("output_io", out.display(), e))?
        {
            n += 1;
        }
        if n >= 10000 {
            return Err(error("output_io", out.display(), "snapshot limit"));
        }
        let target = numbered(out, n);
        save(&target, model)?;
        n += 1;
        let label = target
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        files.push(target);
        Ok(label)
    })?;
    Ok((window, files))
}
#[cfg(all(
    feature = "desktop",
    feature = "gpu",
    any(windows, target_os = "linux")
))]
pub(crate) fn edit_selection(s: &Scene, index: usize) -> Result<String> {
    let object = s
        .objects
        .get(index)
        .ok_or_else(|| error("empty_geometry", "sculpt", "Select an object first"))?;
    let (p, ix) = scene_mesh(s, Some(&object.id))?;
    let mut depth = 0;
    while ix.len() / 3 * 4usize.pow(depth) < 60000 && depth < 6 {
        depth += 1;
    }
    let (p, ix) = refine(p, ix, depth)?;
    let mut m = Sculpt::new(p, ix).map_err(|e| error("dense_mesh", "sculpt", e))?;
    let (_, files) = edit(&mut m, [1152, 720], None, false, Path::new("Sculpt.ply"))?;
    Ok(files.last().map_or_else(
        || "Sculpt closed without saving".into(),
        |path| format!("Sculpt saved separately to {}", path.display()),
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn midpoint_subdivision_preserves_shared_edge() {
        let (p, ix) = refine(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X + Vec3::Y],
            vec![0, 1, 2, 2, 1, 3],
            1,
        )
        .unwrap();
        assert_eq!((p.len(), ix.len()), (9, 24));
        assert_eq!(
            p.iter().filter(|v| **v == Vec3::new(0.5, 0.5, 0.)).count(),
            1
        );
        assert!(Sculpt::new(p, ix).is_ok());
    }
    #[test]
    fn outsize_and_conflicting_sources_fail() {
        let (p, i) = dense_sculpt::sphere_mesh(24).unwrap();
        assert!(refine(p, i, 8).is_err());
        let args = [
            "pack-virtual",
            "--scene",
            "missing",
            "--sphere",
            "12",
            "--out",
            "no.rzvg",
        ]
        .map(str::to_string);
        assert_eq!(dispatch(&args).unwrap().unwrap_err().code, "usage");
    }
}
