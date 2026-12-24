//! Deterministic diverse human scene generator (`rozzmodeling random-human`).
//! Produces genuinely distinct silhouettes, skulls, faces, proportions, hair,
//! eyes, skin tones, and expressions from integer seeds without relying on a
//! single repeated template. Every field remains independently editable in JSON,
//! RozzModeling Script, and MCP.
use crate::scene::SceneError;
use rozz_script_presets::{
    named_eye_color, named_hair_color, named_skin_color, BODY_TYPE_LIST, EXPRESSION_LIST,
    EYE_COLOR_LIST, FACE_SHAPE_LIST, HAIR_COLOR_LIST, HAIR_STYLE_LIST, SKIN_COLOR_LIST,
};
use serde_json::{json, Value};
use std::{fs::OpenOptions, io::Write, path::Path};

fn mix(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

fn unit(seed: u32, lane: u32) -> f32 {
    (mix(seed ^ lane.wrapping_mul(0x9e37_79b9)) >> 8) as f32 / 16_777_216.0
}

fn signed(seed: u32, lane: u32, span: f32) -> f32 {
    ((2.0 * unit(seed, lane) - 1.0) * span * 1000.0).round() / 1000.0
}

fn range(seed: u32, lane: u32, lo: f32, hi: f32) -> f32 {
    ((lo + (hi - lo) * unit(seed, lane)) * 1000.0).round() / 1000.0
}

fn pick<'a>(list: &'a [&'a str], seed: u32, lane: u32) -> &'a str {
    list[(mix(seed ^ lane.wrapping_mul(0x632b_e59b)) as usize) % list.len()]
}

fn err(code: &'static str, path: &str, message: impl ToString) -> SceneError {
    SceneError {
        code,
        path: path.to_owned(),
        message: message.to_string(),
    }
}

pub fn generate_human_object(id: &str, seed: u32, position: [f32; 3]) -> Value {
    let body = pick(BODY_TYPE_LIST, seed, 1);
    let face = pick(FACE_SHAPE_LIST, seed, 2);
    let hair_style = pick(HAIR_STYLE_LIST, seed, 3);
    let hair_color_name = pick(HAIR_COLOR_LIST, seed, 4);
    let eye_color_name = pick(EYE_COLOR_LIST, seed, 5);
    let skin_name = pick(SKIN_COLOR_LIST, seed, 6);
    let expression = pick(EXPRESSION_LIST, seed, 7);

    let hair_rgb = named_hair_color(hair_color_name).unwrap_or([0.08, 0.04, 0.02]);
    let eye_rgb = named_eye_color(eye_color_name).unwrap_or([0.12, 0.24, 0.36]);
    let skin_rgb = named_skin_color(skin_name).unwrap_or([0.62, 0.44, 0.34]);

    let height = range(seed, 10, 1.56, 1.94);
    let build = signed(seed, 11, 0.72);
    let shoulder_width = signed(seed, 12, 0.65);
    let age = (20.0 + unit(seed, 13) * 46.0).round();

    json!({
        "id": id,
        "position": position,
        "material": {
            "base_color": skin_rgb,
            "roughness": range(seed, 14, 0.56, 0.76),
            "metallic": 0.0
        },
        "geometry": {
            "kind": "human",
            "height": height,
            "build": build,
            "shoulder_width": shoulder_width,
            "age": age,
            "facial_form": {
                "jaw_width": signed(seed, 20, 0.85),
                "cheek_depth": signed(seed, 21, 0.80),
                "skull_width": signed(seed, 22, 0.75),
                "nose_length": signed(seed, 23, 0.80),
                "asymmetry": signed(seed, 24, 0.45),
                "eye_size": range(seed, 25, 0.45, 0.90),
                "hair_volume": range(seed, 26, 0.40, 0.85),
                "hair_length": range(seed, 27, 0.20, 0.95),
                "hair_style": hair_style,
                "hair_color": hair_rgb,
                "eye_color": eye_rgb,
                "expression": expression,
                "identity": {
                    "seed": seed,
                    "body": body,
                    "face": face,
                    "leg_length": signed(seed, 30, 0.85),
                    "hip_width": signed(seed, 31, 0.85),
                    "torso_width": signed(seed, 32, 0.85),
                    "neck_length": signed(seed, 33, 0.75),
                    "eye_spacing": signed(seed, 34, 0.80),
                    "chin_width": signed(seed, 35, 0.85),
                    "forehead_height": signed(seed, 36, 0.80),
                    "brow_depth": signed(seed, 37, 0.80),
                    "nose_bridge": signed(seed, 38, 0.85)
                }
            }
        }
    })
}

pub fn run_cli(args: &[String]) -> Option<Result<String, SceneError>> {
    if args.first()?.as_str() != "random-human" {
        return None;
    }
    let mut seed: u32 = 1;
    let mut count: usize = 1;
    let mut prefix = "person";
    let mut out_path: Option<&str> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" if i + 1 < args.len() => match args[i + 1].parse::<u32>() {
                Ok(v) => {
                    seed = v;
                    i += 2;
                }
                Err(_) => return Some(Err(err("usage", "--seed", "expected a u32 seed"))),
            },
            "--count" if i + 1 < args.len() => match args[i + 1].parse::<usize>() {
                Ok(v) if (1..=8).contains(&v) => {
                    count = v;
                    i += 2;
                }
                _ => return Some(Err(err("usage", "--count", "expected an integer in 1..=8"))),
            },
            "--id" if i + 1 < args.len() => {
                prefix = &args[i + 1];
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = Some(&args[i + 1]);
                i += 2;
            }
            other => {
                return Some(Err(err(
                    "usage",
                    other,
                    "expected [--seed N] [--count 1..=8] [--id PREFIX] --out NEW.scene.json",
                )));
            }
        }
    }
    let Some(out_path) = out_path else {
        return Some(Err(err("usage", "random-human", "--out FILE is required")));
    };
    Some(execute(seed, count, prefix, Path::new(out_path)))
}

fn execute(seed: u32, count: usize, prefix: &str, out_path: &Path) -> Result<String, SceneError> {
    let spacing = 1.18_f32;
    let half = (count.saturating_sub(1) as f32) * spacing * 0.5;
    let mut objects = Vec::with_capacity(count);
    let mut summaries = Vec::with_capacity(count);
    for idx in 0..count {
        let s = mix(seed.wrapping_add((idx as u32).wrapping_mul(0x9e37_79b9)));
        let id = if count == 1 {
            prefix.to_owned()
        } else {
            format!("{prefix}_{}", idx + 1)
        };
        let x = idx as f32 * spacing - half;
        let obj = generate_human_object(&id, s, [x, 0.0, 0.0]);
        let ff = &obj["geometry"]["facial_form"];
        summaries.push(json!({
            "id": id,
            "seed": s,
            "body": ff["identity"]["body"],
            "face": ff["identity"]["face"],
            "height": obj["geometry"]["height"],
            "hair_style": ff["hair_style"],
            "expression": ff["expression"]
        }));
        objects.push(obj);
    }
    let cam_dist = if count == 1 {
        2.35
    } else {
        1.75 + count as f32 * 1.12
    };
    let doc = json!({
        "version": 1,
        "camera": {
            "eye": [0.0, 1.38, cam_dist],
            "target": [0.0, 1.05, 0.0],
            "fov_y_deg": 38.0
        },
        "light": {
            "direction": [-0.48, 0.72, 0.52],
            "color": [1.0, 0.96, 0.91],
            "intensity": 3.0
        },
        "objects": objects
    });
    let encoded = serde_json::to_string_pretty(&doc)
        .map_err(|e| err("encoding", out_path.display().to_string().as_str(), e))?;
    // Validate through the strict native parser before writing output.
    crate::scene::Scene::parse(&encoded)?;
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out_path)
        .map_err(|e| {
            err(
                "output_conflict",
                out_path.display().to_string().as_str(),
                e,
            )
        })?;
    f.write_all(encoded.as_bytes())
        .map_err(|e| err("output_io", out_path.display().to_string().as_str(), e))?;
    Ok(json!({
        "ok": true,
        "command": "random-human",
        "out": out_path.display().to_string(),
        "count": count,
        "people": summaries
    })
    .to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_seeds_generate_distinct_valid_humans() {
        let a = generate_human_object("p1", 101, [-0.4, 0.0, 0.0]);
        let b = generate_human_object("p2", 202, [0.4, 0.0, 0.0]);
        assert_ne!(
            a["geometry"]["facial_form"]["identity"],
            b["geometry"]["facial_form"]["identity"]
        );
        let doc = json!({
            "version": 1,
            "camera": {"eye":[0,1.4,3.0],"target":[0,1.0,0],"fov_y_deg":38.0},
            "light": {"direction":[-0.5,0.7,0.5],"color":[1,0.96,0.91],"intensity":3.0},
            "objects": [a, b]
        });
        let parsed = crate::scene::Scene::parse(&doc.to_string()).unwrap();
        assert_eq!(parsed.objects.len(), 2);
    }
}
