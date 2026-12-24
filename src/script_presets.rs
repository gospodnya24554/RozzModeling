//! Normalizes named PBR material presets, cinematic lighting moods, and
//! primitive defaults using the shared `rozz-script-presets` catalog crate.
use super::{json, Map, Parser, Result, Value};
pub(super) use rozz_script_presets::{
    named_light_mood, named_material, MATERIAL_LIST, MATERIAL_NAMES, MOOD_LIST, MOOD_NAMES,
};

pub(super) fn apply_primitive_defaults(kind: &str, geometry: &mut Map<String, Value>) {
    match kind {
        "sphere" => {
            geometry
                .entry("segments".to_owned())
                .or_insert_with(|| json!(32));
        }
        "cylinder" | "cone" | "capsule" | "lathe" => {
            geometry
                .entry("segments".to_owned())
                .or_insert_with(|| json!(24));
        }
        "torus" => {
            geometry
                .entry("segments".to_owned())
                .or_insert_with(|| json!(32));
            geometry
                .entry("tube_segments".to_owned())
                .or_insert_with(|| json!(16));
        }
        _ => {}
    }
}

impl Parser<'_> {
    pub(super) fn normalize_material(&self, fields: &mut Map<String, Value>) -> Result<()> {
        let Some(mat) = fields.get_mut("material") else {
            return Ok(());
        };
        if let Some(word) = mat.as_str() {
            let (base, rough, metal) = named_material(word).ok_or_else(|| {
                self.error(format!(
                    "unknown material preset {word:?}; expected {MATERIAL_NAMES}"
                ))
            })?;
            *mat = json!({
                "base_color": base,
                "roughness": rough,
                "metallic": metal,
            });
            return Ok(());
        }
        if let Some(obj) = mat.as_object_mut() {
            if let Some(preset_val) = obj.remove("preset") {
                let word = preset_val
                    .as_str()
                    .ok_or_else(|| self.error("material.preset must be a preset name"))?;
                let (base, rough, metal) = named_material(word).ok_or_else(|| {
                    self.error(format!(
                        "unknown material preset {word:?}; expected {MATERIAL_NAMES}"
                    ))
                })?;
                obj.entry("base_color").or_insert_with(|| json!(base));
                obj.entry("roughness").or_insert_with(|| json!(rough));
                obj.entry("metallic").or_insert_with(|| json!(metal));
            }
        }
        Ok(())
    }

    pub(super) fn normalize_light(&self, mut fields: Map<String, Value>) -> Result<Value> {
        if let Some(mood_val) = fields.remove("mood") {
            let word = mood_val
                .as_str()
                .ok_or_else(|| self.error("light.mood must be a mood name"))?;
            let (direction, color, intensity) = named_light_mood(word).ok_or_else(|| {
                self.error(format!(
                    "unknown light.mood {word:?}; expected {MOOD_NAMES}"
                ))
            })?;
            fields
                .entry("direction")
                .or_insert_with(|| json!(direction));
            fields.entry("color").or_insert_with(|| json!(color));
            fields
                .entry("intensity")
                .or_insert_with(|| json!(intensity));
        }
        Ok(Value::Object(fields))
    }
}

#[cfg(test)]
mod tests {
    use crate::scene::Scene;
    use crate::script::compile;
    use serde_json::Value;

    #[test]
    fn named_materials_and_light_moods_compile_and_apply_to_scene() {
        let src = r#"
            box "Floor" { size: [6, 0.2, 6] position: [0, -0.1, 0] material: concrete }
            sphere "GoldBall" { radius: 0.55 position: [-0.8, 0.55, 0] material: gold }
            sphere "ChromeBall" { radius: 0.45 position: [0.65, 0.45, 0.25] material { preset: chrome roughness: 0.10 } }
            sphere "CeramicBall" { radius: 0.30 position: [0.0, 0.30, 0.9] material: ceramic }
            edit "GoldBall" { material: copper }
            light { mood: golden_hour }
            camera { eye: [2.2, 1.8, 3.6] target: [0, 0.45, 0.2] fov_y_deg: 36deg }
        "#;
        let cmd = compile(src).unwrap();
        let parsed: Value = serde_json::from_str(&cmd).unwrap();
        assert_eq!(parsed["commands"][0]["object"]["material"]["metallic"], 0.0);
        assert_eq!(parsed["commands"][1]["object"]["material"]["metallic"], 1.0);
        let mut scene = Scene::empty();
        scene.apply_json(&cmd).unwrap();
        assert_eq!(scene.objects.len(), 4);
        assert!(scene.generate().is_ok());
    }

    #[test]
    fn rejects_unknown_material_and_light_mood_with_helpful_lists() {
        let err = compile(r#"box "b" { size:[1,1,1] material: kryptonite }"#).unwrap_err();
        assert_eq!(err.code, "invalid_script");
        assert!(err.message.contains("gold, silver, chrome"), "{err}");
        let err = compile(r#"light { mood: disco }"#).unwrap_err();
        assert_eq!(err.code, "invalid_script");
        assert!(err.message.contains("daylight, golden_hour"), "{err}");
    }
}
