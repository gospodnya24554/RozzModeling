//! Explicit local-file lossless texture commands. No scene or GPU work.
use crate::{error, ktx2_embedded as ktx2, output, read_bytes, texture_png, Result};
use serde_json::json;
use std::path::Path;

pub(super) fn run(args: &[String]) -> Result<String> {
    let mut asset = None;
    let mut out = None;
    let mut requested = None;
    let mut args = args.iter().map(String::as_str);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .filter(|v| !v.is_empty() && !v.starts_with("--"))
            .ok_or_else(|| error("usage", flag, "expected a value"))?;
        match flag {
            "--asset" if asset.is_none() => asset = Some(Path::new(value)),
            "--out" if out.is_none() => out = Some(Path::new(value)),
            "--mip" if requested.is_none() => {
                requested = Some(
                    value
                        .parse::<u32>()
                        .ok()
                        .filter(|_| value.bytes().all(|b| b.is_ascii_digit()))
                        .ok_or_else(|| {
                            error("usage", flag, "expected a nonnegative integer mip index")
                        })?,
                );
            }
            "--asset" | "--out" | "--mip" => return Err(error("usage", flag, "duplicate option")),
            _ => {
                return Err(error(
                    "usage",
                    flag,
                    "invalid texture-convert option; see --help",
                ))
            }
        }
    }
    let asset = asset.ok_or_else(|| error("usage", "--asset", "expected a .ktx2 or .png input"))?;
    let out = out.ok_or_else(|| error("usage", "--out", "expected a .png or .ktx2 output"))?;
    if asset == out
        || output::same_file(asset, out).map_err(|why| error("output_io", out.display(), why))?
    {
        return Err(error(
            "output_conflict",
            out.display(),
            "output would replace an input",
        ));
    }
    let has_suffix = |p: &Path, suffix: &str| {
        p.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(suffix))
    };
    if has_suffix(asset, "ktx2") {
        if !has_suffix(out, "png") {
            return Err(error(
                "output_format",
                "--out",
                "KTX2 input requires a .png output",
            ));
        }
        ktx_to_png(asset, out, requested)
    } else if has_suffix(asset, "png") {
        if !has_suffix(out, "ktx2") {
            return Err(error(
                "output_format",
                "--out",
                "PNG input requires a .ktx2 output",
            ));
        }
        if requested.is_some() {
            return Err(error(
                "usage",
                "--mip",
                "--mip selects an existing KTX2 level; PNG input encodes one base level",
            ));
        }
        png_to_ktx(asset, out)
    } else {
        Err(error(
            "input_format",
            "--asset",
            "expected a .ktx2 or .png input",
        ))
    }
}

fn ktx_to_png(asset: &Path, out: &Path, requested: Option<u32>) -> Result<String> {
    let blob = read_bytes(asset, ktx2::MAX_FILE)?;
    let texture = ktx2::parse(&blob).map_err(|e| {
        let (code, detail) = match e {
            ktx2::Error::Invalid(item) => ("ktx2_invalid", item),
            ktx2::Error::Unsupported(item) => ("ktx2_unsupported", item),
            ktx2::Error::Limit(item) => ("input_too_large", item),
        };
        error(code, asset.display(), detail)
    })?;
    let mips = texture.mips();
    let index = requested.unwrap_or(0);
    let mip = mips.get(index as usize).ok_or_else(|| {
        error(
            "mip_out_of_range",
            "--mip",
            format!(
                "requested {index}; file contains levels 0..{}",
                mips.len() - 1
            ),
        )
    })?;
    output::write_rgba_png(out, mip.width, mip.height, mip.rgba)
        .map_err(|e| error("output_io", out.display(), e))?;
    let authored: Vec<_> = mips
        .iter()
        .enumerate()
        .map(|(level, m)| json!({"level":level,"width":m.width,"height":m.height}))
        .collect();
    Ok(json!({
        "ok":true, "command":"texture-convert", "source_format":"VK_FORMAT_R8G8B8A8_SRGB",
        "output_format":"sRGB RGBA8 PNG", "alpha":"straight", "source_orientation":texture.explicit_rd.then_some("rd"),
        "source_metadata_bytes":texture.metadata.len(), "copies_ktx_metadata_to_png":false,
        "authored_mips":authored, "selected_mip":index,"width":mip.width,"height":mip.height
    }).to_string())
}

fn png_to_ktx(asset: &Path, out: &Path) -> Result<String> {
    let blob = read_bytes(asset, ktx2::MAX_FILE)?;
    let decoded = texture_png::decode(&blob).map_err(|e| match e {
        texture_png::Error::Invalid(item) => error("png_invalid", asset.display(), item),
        texture_png::Error::Unsupported(item) => error("png_unsupported", asset.display(), item),
        texture_png::Error::Limit(item) => error("input_too_large", asset.display(), item),
        texture_png::Error::Decode(item) => error("png_invalid", asset.display(), item),
    })?;
    drop(blob);
    let (width, height) = (decoded.width, decoded.height);
    output::write_atomic(out, |dst| {
        ktx2::write_single_rgba8(dst, width, height, &decoded.rgba)?;
        Ok(())
    })
    .map_err(|e| error("output_io", out.display(), e))?;
    let source_format = if decoded.channels == 4 {
        "sRGB RGBA8 PNG"
    } else {
        "sRGB RGB8 PNG"
    };
    Ok(json!({
        "ok": true, "command": "texture-convert",
        "source_format": source_format, "output_format": "VK_FORMAT_R8G8B8A8_SRGB KTX2",
        "source_orientation": "rd", "source_rendering_intent": decoded.srgb_intent,
        "copies_png_metadata_to_ktx2": false, "alpha": "straight",
        "authored_mips": [{"level": 0, "width": width, "height": height}],
        "selected_mip": 0, "width": width, "height": height
    })
    .to_string())
}
