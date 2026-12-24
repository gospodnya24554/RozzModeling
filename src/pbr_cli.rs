//! CLI bridge for `rozzmodeling gen-pbr`: writes seamless procedural PBR
//! texture sets (`albedo`, `normal`, `orm`) as PNG (and optional ZLIB KTX 2.0).
use crate::scene::SceneError;
use rozz_pbr::{generate, PbrPreset, PRESETS};
use serde_json::json;
use std::{fs, io::BufWriter, path::Path};

fn err(code: &'static str, path: &str, message: impl ToString) -> SceneError {
    SceneError {
        code,
        path: path.to_owned(),
        message: message.to_string(),
    }
}

fn write_png(path: &Path, size: u32, rgba: &[u8]) -> Result<(), SceneError> {
    let f = fs::File::create(path)
        .map_err(|e| err("output_io", path.display().to_string().as_str(), e))?;
    let w = BufWriter::new(f);
    let mut encoder = png::Encoder::new(w, size, size);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| err("encoding", path.display().to_string().as_str(), e))?;
    writer
        .write_image_data(rgba)
        .map_err(|e| err("encoding", path.display().to_string().as_str(), e))
}

pub fn run_cli(args: &[String]) -> Option<Result<String, SceneError>> {
    if args.first()?.as_str() != "gen-pbr" {
        return None;
    }
    let mut preset_name: Option<&str> = None;
    let mut size: u32 = 256;
    let mut seed: u32 = 1;
    let mut out_dir: Option<&str> = None;
    let mut emit_ktx2 = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset_name = Some(&args[i + 1]);
                i += 2;
            }
            "--size" if i + 1 < args.len() => match args[i + 1].parse::<u32>() {
                Ok(v) if (64..=1024).contains(&v) => {
                    size = v;
                    i += 2;
                }
                _ => {
                    return Some(Err(err(
                        "usage",
                        "--size",
                        "expected an integer in 64..=1024",
                    )));
                }
            },
            "--seed" if i + 1 < args.len() => match args[i + 1].parse::<u32>() {
                Ok(v) => {
                    seed = v;
                    i += 2;
                }
                Err(_) => return Some(Err(err("usage", "--seed", "expected u32 seed"))),
            },
            "--out-dir" if i + 1 < args.len() => {
                out_dir = Some(&args[i + 1]);
                i += 2;
            }
            "--ktx2" => {
                emit_ktx2 = true;
                i += 1;
            }
            other => {
                return Some(Err(err(
                    "usage",
                    other,
                    format!(
                        "expected --preset {{{}}} [--size 64..=1024] [--seed N] [--ktx2] --out-dir DIR",
                        PRESETS.join("|")
                    ),
                )));
            }
        }
    }
    let (Some(preset_name), Some(out_dir)) = (preset_name, out_dir) else {
        return Some(Err(err(
            "usage",
            "gen-pbr",
            "--preset and --out-dir are required",
        )));
    };
    let Some(preset) = PbrPreset::parse(preset_name) else {
        return Some(Err(err(
            "invalid_preset",
            preset_name,
            format!("unknown PBR preset; expected {}", PRESETS.join(", ")),
        )));
    };
    Some(execute(preset, size, seed, emit_ktx2, Path::new(out_dir)))
}

fn execute(
    preset: PbrPreset,
    size: u32,
    seed: u32,
    emit_ktx2: bool,
    dir: &Path,
) -> Result<String, SceneError> {
    fs::create_dir_all(dir).map_err(|e| err("output_io", dir.display().to_string().as_str(), e))?;
    let set = generate(preset, size, seed).map_err(|m| err("invalid_pbr", "gen-pbr", m))?;
    let name = preset.name();
    let albedo_p = dir.join(format!("{name}_albedo.png"));
    let normal_p = dir.join(format!("{name}_normal.png"));
    let orm_p = dir.join(format!("{name}_orm.png"));
    write_png(&albedo_p, set.size, &set.albedo_srgb)?;
    write_png(&normal_p, set.size, &set.normal_rgb)?;
    write_png(&orm_p, set.size, &set.orm_rgb)?;
    let mut files = vec![
        albedo_p.display().to_string(),
        normal_p.display().to_string(),
        orm_p.display().to_string(),
    ];
    if emit_ktx2 {
        for (suffix, data, srgb) in [
            ("albedo", &set.albedo_srgb, true),
            ("normal", &set.normal_rgb, false),
            ("orm", &set.orm_rgb, false),
        ] {
            let ktx = crate::ktx2::write_rgba8_zlib(set.size, set.size, data, srgb)?;
            let kp = dir.join(format!("{name}_{suffix}.ktx2"));
            fs::write(&kp, ktx)
                .map_err(|e| err("output_io", kp.display().to_string().as_str(), e))?;
            files.push(kp.display().to_string());
        }
    }
    Ok(json!({
        "ok": true,
        "command": "gen-pbr",
        "preset": name,
        "size": set.size,
        "seed": seed,
        "files": files
    })
    .to_string())
}
