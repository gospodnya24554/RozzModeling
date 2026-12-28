//! Lower only named, closed records. The native command validator owns value
//! ranges, geometry budgets, and whole-batch atomicity.
use super::{json, Map, Parser, Result, Value};
pub(super) use rozz_script_presets::{
    named_build, named_eye_color, named_hair_color, named_skin_color, BODY_TYPE_LIST,
    BODY_TYPE_NAMES, BUILD_LIST, EXPRESSION_LIST, EXPRESSION_NAMES, EYE_COLOR_LIST,
    FACE_SHAPE_LIST, FACE_SHAPE_NAMES, HAIR_COLOR_LIST, HAIR_STYLE_LIST, HAIR_STYLE_NAMES,
    SKIN_COLOR_LIST,
};
use std::collections::BTreeMap;

impl Parser<'_> {
    fn record(
        &self,
        group: &str,
        data: Value,
        allowed: &[&str],
        at: usize,
    ) -> Result<Map<String, Value>> {
        let Value::Object(record) = data else {
            return Err(self.error_at(at, format!("{group} must be a property record")));
        };
        if record.is_empty() {
            return Err(self.error_at(at, format!("{group} requires at least one property")));
        }
        if let Some(key) = record.keys().find(|k| !allowed.contains(&k.as_str())) {
            return Err(self.error_at(at, format!("unsupported property {group}.{key}")));
        }
        Ok(record)
    }

    pub(super) fn human_records(
        &self,
        g: &mut Map<String, Value>,
        marks: &BTreeMap<String, usize>,
    ) -> Result<()> {
        let at = |key: &str| marks.get(key).copied().unwrap_or(self.at);
        if let Some(build_word) = g.get("build").and_then(Value::as_str) {
            let val = named_build(build_word).ok_or_else(|| {
                self.error_at(
                    at("build"),
                    format!("unknown human.build {build_word:?}; expected slim, average, athletic, muscular, or heavy"),
                )
            })?;
            g.insert("build".into(), json!(val));
        }
        g.entry("height".to_owned()).or_insert_with(|| json!(1.75));
        g.entry("build".to_owned()).or_insert_with(|| json!(0.0));
        g.entry("age".to_owned()).or_insert_with(|| json!(28.0));
        g.entry("shoulder_width".to_owned())
            .or_insert_with(|| json!(0.0));
        if g.contains_key("face")
            || g.contains_key("hair")
            || g.contains_key("identity")
            || g.contains_key("outfit")
        {
            if g.contains_key("facial_form") {
                return Err(self.error_at(
                    at("facial_form"),
                    "use either native facial_form or grouped face/hair/identity, not both",
                ));
            }
            let mut native = Map::new();
            for key in ["jaw_width", "cheek_depth"] {
                native.insert(key.to_owned(), json!(0));
            }
            if let Some(face) = g.remove("face") {
                let allowed = [
                    "jaw_width",
                    "cheek_depth",
                    "skull_width",
                    "nose_length",
                    "asymmetry",
                    "smile",
                    "brow_raise",
                    "frown",
                    "squint",
                    "expression",
                    "eye_size",
                    "eye_color",
                    "lip_color",
                    "facial_hair",
                    "beard",
                ];
                for (key, value) in self.record("human.face", face, &allowed, at("face"))? {
                    if key == "facial_hair" || key == "beard" {
                        let Some(word) = value.as_str() else {
                            return Err(self.error_at(
                                at("face"),
                                "invalid human.face.beard; expected none, stubble, mustache, goatee, or full",
                            ));
                        };
                        let lowered = word.to_ascii_lowercase();
                        if !["none", "stubble", "mustache", "goatee", "full"]
                            .contains(&lowered.as_str())
                        {
                            return Err(self.error_at(
                                at("face"),
                                format!("unknown beard style {word:?}; expected none, stubble, mustache, goatee, or full"),
                            ));
                        }
                        native.insert("facial_hair".into(), json!(lowered));
                        continue;
                    }
                    if key == "lip_color" {
                        if !value
                            .as_array()
                            .is_some_and(|a| a.len() == 3 && a.iter().all(Value::is_number))
                        {
                            return Err(self.error_at(
                                at("face"),
                                "human.face.lip_color must be a [r,g,b] linear array",
                            ));
                        }
                        native.insert(key, value);
                        continue;
                    }
                    if key == "expression" {
                        let Some(word) = value.as_str() else {
                            return Err(self.error_at(
                                at("face"),
                                format!(
                                    "invalid human.face.expression; expected {EXPRESSION_NAMES}"
                                ),
                            ));
                        };
                        let lowered = word.to_ascii_lowercase();
                        if !EXPRESSION_LIST.contains(&lowered.as_str()) {
                            return Err(self.error_at(
                                at("face"),
                                format!("unknown expression {word:?}; expected {EXPRESSION_NAMES}"),
                            ));
                        }
                        native.insert(key, json!(lowered));
                        continue;
                    }
                    if key == "eye_color" {
                        if let Some(word) = value.as_str() {
                            let rgb = named_eye_color(word).ok_or_else(|| {
                                self.error_at(
                                    at("face"),
                                    format!("unknown eye_color {word:?}; expected dark_brown, brown, hazel, amber, green, blue, gray, or violet"),
                                )
                            })?;
                            native.insert(key, json!(rgb));
                            continue;
                        }
                        if !value
                            .as_array()
                            .is_some_and(|a| a.len() == 3 && a.iter().all(Value::is_number))
                        {
                            return Err(self.error_at(
                                at("face"),
                                "human.face.eye_color must be a [r,g,b] array or named color",
                            ));
                        }
                    } else if !value.is_number() {
                        return Err(
                            self.error_at(at("face"), format!("human.face.{key} must be numeric"))
                        );
                    }
                    native.insert(key, value);
                }
            }
            if let Some(identity) = g.remove("identity") {
                let allowed = [
                    "seed",
                    "body",
                    "face",
                    "leg_length",
                    "hip_width",
                    "torso_width",
                    "neck_length",
                    "eye_spacing",
                    "chin_width",
                    "forehead_height",
                    "brow_depth",
                    "nose_bridge",
                ];
                let mut id_obj = Map::new();
                for (key, v) in self.record("human.identity", identity, &allowed, at("identity"))? {
                    match key.as_str() {
                        "seed" if v.as_u64().is_some() => {
                            id_obj.insert(key, v);
                        }
                        "body" => {
                            let word = v
                                .as_str()
                                .map(str::to_ascii_lowercase)
                                .filter(|s| BODY_TYPE_LIST.contains(&s.as_str()));
                            let Some(word) = word else {
                                return Err(self.error_at(
                                    at("identity"),
                                    format!(
                                        "unknown human.identity.body; expected {BODY_TYPE_NAMES}"
                                    ),
                                ));
                            };
                            id_obj.insert(key, json!(word));
                        }
                        "face" => {
                            let word = v
                                .as_str()
                                .map(str::to_ascii_lowercase)
                                .filter(|s| FACE_SHAPE_LIST.contains(&s.as_str()));
                            let Some(word) = word else {
                                return Err(self.error_at(
                                    at("identity"),
                                    format!(
                                        "unknown human.identity.face; expected {FACE_SHAPE_NAMES}"
                                    ),
                                ));
                            };
                            id_obj.insert(key, json!(word));
                        }
                        _ if v.is_number() => {
                            id_obj.insert(key, v);
                        }
                        _ => {
                            return Err(self.error_at(
                                at("identity"),
                                format!("invalid human.identity.{key}"),
                            ));
                        }
                    }
                }
                id_obj.entry("seed".to_owned()).or_insert_with(|| json!(1));
                native.insert("identity".into(), Value::Object(id_obj));
            }
            if let Some(hair) = g.remove("hair") {
                for (key, v) in self.record(
                    "human.hair",
                    hair,
                    &[
                        "volume",
                        "length",
                        "style",
                        "color",
                        "hair_color",
                        "beard",
                        "facial_hair",
                    ],
                    at("hair"),
                )? {
                    match key.as_str() {
                        "beard" | "facial_hair" => {
                            let Some(word) = v.as_str() else {
                                return Err(self.error_at(
                                    at("hair"),
                                    "invalid human.hair.beard; expected none, stubble, mustache, goatee, or full",
                                ));
                            };
                            let lowered = word.to_ascii_lowercase();
                            if !["none", "stubble", "mustache", "goatee", "full"]
                                .contains(&lowered.as_str())
                            {
                                return Err(self.error_at(
                                    at("hair"),
                                    format!("unknown beard style {word:?}; expected none, stubble, mustache, goatee, or full"),
                                ));
                            }
                            native.insert("facial_hair".into(), json!(lowered));
                        }
                        "volume" if v.is_number() => {
                            native.insert("hair_volume".into(), v);
                        }
                        "length" if v.is_number() => {
                            native.insert("hair_length".into(), v);
                        }
                        "style" => {
                            let Some(word) = v.as_str() else {
                                return Err(self.error_at(
                                    at("hair"),
                                    format!(
                                        "invalid human.hair.style; expected {HAIR_STYLE_NAMES}"
                                    ),
                                ));
                            };
                            let lowered = word.to_ascii_lowercase();
                            if !HAIR_STYLE_LIST.contains(&lowered.as_str()) {
                                return Err(self.error_at(
                                    at("hair"),
                                    format!(
                                        "unknown hair style {word:?}; expected {HAIR_STYLE_NAMES}"
                                    ),
                                ));
                            }
                            native.insert("hair_style".into(), json!(lowered));
                        }
                        "color" | "hair_color" => {
                            if let Some(word) = v.as_str() {
                                let rgb = named_hair_color(word).ok_or_else(|| {
                                    self.error_at(
                                        at("hair"),
                                        format!("unknown hair color {word:?}; expected black, dark_brown, brown, chestnut, auburn, red, blonde, gray, silver, or white"),
                                    )
                                })?;
                                native.insert("hair_color".into(), json!(rgb));
                            } else if v
                                .as_array()
                                .is_some_and(|a| a.len() == 3 && a.iter().all(Value::is_number))
                            {
                                native.insert("hair_color".into(), v);
                            } else {
                                return Err(self.error_at(
                                    at("hair"),
                                    format!(
                                        "invalid human.hair.{key}; expected [r,g,b] or named color"
                                    ),
                                ));
                            }
                        }
                        _ => {
                            return Err(
                                self.error_at(at("hair"), format!("invalid human.hair.{key}"))
                            );
                        }
                    }
                }
            }
            if let Some(outfit) = g.remove("outfit") {
                let allowed = [
                    "top",
                    "top_color",
                    "bottom",
                    "bottom_color",
                    "shoes",
                    "shoes_color",
                ];
                let named_fabric = |w: &str| -> Option<[f32; 3]> {
                    match w.to_ascii_lowercase().as_str() {
                        "black" => Some([0.03, 0.03, 0.035]),
                        "charcoal" => Some([0.09, 0.095, 0.11]),
                        "gray" | "grey" => Some([0.32, 0.33, 0.35]),
                        "white" => Some([0.82, 0.81, 0.78]),
                        "cream" => Some([0.78, 0.72, 0.60]),
                        "navy" => Some([0.05, 0.08, 0.18]),
                        "denim" => Some([0.11, 0.20, 0.34]),
                        "slate" => Some([0.16, 0.22, 0.26]),
                        "teal" => Some([0.07, 0.28, 0.29]),
                        "olive" => Some([0.19, 0.22, 0.11]),
                        "khaki" => Some([0.44, 0.37, 0.25]),
                        "tan" => Some([0.52, 0.38, 0.24]),
                        "brown" => Some([0.22, 0.12, 0.07]),
                        "dark_brown" | "espresso" => Some([0.09, 0.055, 0.035]),
                        "burgundy" => Some([0.28, 0.05, 0.08]),
                        "crimson" => Some([0.44, 0.06, 0.07]),
                        "terracotta" => Some([0.48, 0.20, 0.12]),
                        "forest" => Some([0.07, 0.18, 0.10]),
                        _ => None,
                    }
                };
                let mut o = Map::new();
                for (key, v) in self.record("human.outfit", outfit, &allowed, at("outfit"))? {
                    match key.as_str() {
                        "top" => {
                            let w = v.as_str().map(str::to_ascii_lowercase).filter(|s| {
                                ["none", "t_shirt", "shirt", "jacket"].contains(&s.as_str())
                            });
                            let Some(w) = w else {
                                return Err(self.error_at(
                                    at("outfit"),
                                    "invalid human.outfit.top; expected none, t_shirt, shirt, or jacket",
                                ));
                            };
                            o.insert(key, json!(w));
                        }
                        "bottom" => {
                            let w = v
                                .as_str()
                                .map(str::to_ascii_lowercase)
                                .filter(|s| ["none", "shorts", "pants"].contains(&s.as_str()));
                            let Some(w) = w else {
                                return Err(self.error_at(
                                    at("outfit"),
                                    "invalid human.outfit.bottom; expected none, shorts, or pants",
                                ));
                            };
                            o.insert(key, json!(w));
                        }
                        "shoes" => {
                            let Some(b) = v.as_bool() else {
                                return Err(self.error_at(
                                    at("outfit"),
                                    "invalid human.outfit.shoes; expected true or false",
                                ));
                            };
                            o.insert(key, json!(b));
                        }
                        "top_color" | "bottom_color" | "shoes_color" => {
                            if let Some(word) = v.as_str() {
                                let rgb = named_fabric(word).ok_or_else(|| {
                                    self.error_at(
                                        at("outfit"),
                                        format!("unknown outfit color {word:?}"),
                                    )
                                })?;
                                o.insert(key, json!(rgb));
                            } else if v
                                .as_array()
                                .is_some_and(|a| a.len() == 3 && a.iter().all(Value::is_number))
                            {
                                o.insert(key, v);
                            } else {
                                return Err(self.error_at(
                                    at("outfit"),
                                    format!("invalid human.outfit.{key}; expected [r,g,b] or named color"),
                                ));
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                native.insert("outfit".into(), Value::Object(o));
            }
            g.insert("facial_form".into(), Value::Object(native));
        }
        if let Some(skin) = g.remove("skin") {
            if g.contains_key("material") {
                return Err(
                    self.error_at(at("skin"), "use either material or human.skin, not both")
                );
            }
            let record = self.record(
                "human.skin",
                skin,
                &["color", "base_color", "roughness", "metallic"],
                at("skin"),
            )?;
            if record.contains_key("color") && record.contains_key("base_color") {
                return Err(self.error_at(at("skin"), "duplicate human.skin color/base_color"));
            }
            let mut material = super::default_material();
            for (key, v) in record {
                match key.as_str() {
                    "color" | "base_color" => {
                        if let Some(word) = v.as_str() {
                            let rgb = named_skin_color(word).ok_or_else(|| {
                                self.error_at(
                                    at("skin"),
                                    format!("unknown skin color {word:?}; expected porcelain, ivory, fair, warm, olive, tan, bronze, or deep"),
                                )
                            })?;
                            material["base_color"] = json!(rgb);
                        } else if v
                            .as_array()
                            .is_some_and(|a| a.len() == 3 && a.iter().all(Value::is_number))
                        {
                            material["base_color"] = v;
                        } else {
                            return Err(self.error_at(
                                at("skin"),
                                format!("invalid human.skin.{key}; expected [r,g,b] or named tone"),
                            ));
                        }
                    }
                    "roughness" | "metallic" if v.is_number() => material[key] = v,
                    _ => return Err(self.error_at(at("skin"), format!("invalid human.skin.{key}"))),
                }
            }
            g.insert("material".into(), material);
        }
        Ok(())
    }

    pub(super) fn creature_records(
        &self,
        g: &mut Map<String, Value>,
        marks: &BTreeMap<String, usize>,
    ) -> Result<()> {
        for (group, fields) in [
            ("legs", &[("count", "legs"), ("span", "limb_span")][..]),
            ("eyes", &[("count", "eyes")][..]),
            ("tail", &[("ratio", "tail_ratio")][..]),
            ("wings", &[("enabled", "wings")][..]),
            ("horns", &[("enabled", "horns")][..]),
        ] {
            let at = marks.get(group).copied().unwrap_or(self.at);
            // Existing native scalar spelling remains valid. 'tail' has no native scalar spelling.
            if !g
                .get(group)
                .is_some_and(|v| group == "tail" || v.is_object())
            {
                continue;
            }
            let value = g.remove(group).expect("present record");
            let path = format!("creature.{group}");
            let record = self.record(
                &path,
                value,
                &fields.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
                at,
            )?;
            for &(key, dest) in fields {
                let Some(v) = record.get(key) else {
                    continue;
                };
                let valid = match key {
                    "enabled" => v.is_boolean(),
                    "count" => v.as_u64().is_some(),
                    _ => v.is_number(),
                };
                if !valid {
                    return Err(self.error_at(at, format!("invalid {path}.{key}")));
                }
                if g.insert(dest.into(), v.clone()).is_some() {
                    return Err(self.error_at(
                        at,
                        format!("duplicate creature property {dest}: also supplied through {path}"),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::script::compile;
    use serde_json::{json, Value};

    #[test]
    fn grouped_human_and_creature_project_to_native_material_and_geometry() {
        let script = r#"human "Portrait" {height:1.76 build:.12 shoulder_width:.16 age:38
           face {skull_width:.5 asymmetry:-.3 smile:.4} hair {volume:.6}
           skin {color:[.4,.2,.1] roughness:.74}}
           creature "Rainling" {family:dune_runner seed:7 length:1.6 build:0
               legs {count:5 span:1} eyes {count:3} tail {ratio:1}
               wings {enabled:true} horns {enabled:false}}"#;
        let output: Value = serde_json::from_str(&compile(script).unwrap()).unwrap();
        let objects = &output["commands"];
        assert_eq!(
            objects[0]["object"]["geometry"]["facial_form"],
            json!({
                "jaw_width":0,"cheek_depth":0,"skull_width":0.5,"asymmetry":-0.3,"smile":0.4,"hair_volume":0.6
            })
        );
        assert_eq!(
            objects[0]["object"]["material"],
            json!({"base_color":[0.4,0.2,0.1],"roughness":0.74,"metallic":0.0})
        );
        assert_eq!(
            objects[1]["object"]["geometry"],
            json!({
                "kind":"creature","family":"dune_runner","seed":7,"length":1.6,"build":0,
                "legs":5,"limb_span":1,"eyes":3,"tail_ratio":1,"wings":true,"horns":false
            })
        );
    }

    #[test]
    fn refuses_ambiguous_malformed_or_unknown_actor_records() {
        for (actor, value) in [
            ("human", "skin {color:[1,1,1] base_color:[1,1,1]}"),
            ("human", "skin {color:[.1,.2]}"),
            ("human", "hair {volume:true}"),
            (
                "human",
                "face {jaw_width:0} facial_form {jaw_width:0 cheek_depth:0}",
            ),
            ("human", "skin {roughness:.7} material {roughness:.2}"),
            ("human", "face {nose_length:unknown}"),
            ("human", "face {}"),
            ("creature", "legs {count:3.1}"),
            ("creature", "wings {color:red}"),
            ("creature", "tail {ratio:1} tail_ratio:1"),
            ("creature", "legs {span:1} limb_span:1"),
            ("creature", "horns {enabled:1}"),
        ] {
            let path = format!("{actor} \"x\" {{\n {value}\n}}");
            let err = compile(&path).unwrap_err();
            assert_eq!(err.code, "invalid_script");
            assert!(err.path.starts_with("script:2:"), "{err}");
        }
    }

    #[test]
    fn island_hydraulic_and_biome_compile_exactly_like_native_records() {
        let grouped = r#"island "I" {seed:3 size:14 terrain {height:2 resolution:24 hydraulic_erosion {iterations:6 rainfall:.4} biome {climate:alpine moisture:.7}}}"#;
        let flat = r#"island "I" {seed:3 size:14 height:2 resolution:24 hydraulic_erosion {iterations:6 rainfall:.4} biome {climate:alpine moisture:.7}}"#;
        assert_eq!(compile(grouped).unwrap(), compile(flat).unwrap());
        for body in [
            "hydraulic_erosion {iterations:6}",
            "hydraulic_erosion {iterations:true rainfall:.4}",
            "biome {climate:alpine moisture:.5 extra:0}",
            "biome {climate:0 moisture:.5}",
        ] {
            assert_eq!(
                compile(&format!("island \"x\" {{terrain {{{body}}}}}"))
                    .unwrap_err()
                    .code,
                "invalid_script"
            );
        }
    }

    #[test]
    fn semantic_human_colors_and_build_lower_cleanly_and_reject_unknown_words() {
        let script = r#"human "Alexander" {
            age: 28
            height: 182cm
            build: athletic
            face { eye_size: 0.72 eye_color: blue smile: 0.25 }
            hair { color: chestnut style: swept volume: 0.65 length: 0.60 }
            skin { color: warm roughness: 0.62 }
        }"#;
        let out: Value = serde_json::from_str(&compile(script).unwrap()).unwrap();
        let geom = &out["commands"][0]["object"]["geometry"];
        assert_eq!(geom["shoulder_width"], json!(0.0));
        assert!((geom["build"].as_f64().unwrap() - 0.35).abs() < 1e-5);
        assert_eq!(geom["height"], json!(1.82));
        assert!(geom["facial_form"]["eye_color"].is_array());
        assert!(geom["facial_form"]["hair_color"].is_array());
        assert_eq!(geom["facial_form"]["hair_style"], json!("swept"));
        assert_eq!(geom["facial_form"]["hair_length"], json!(0.6));
        assert!(out["commands"][0]["object"]["material"]["base_color"].is_array());

        for (snippet, expected) in [
            ("build: cosmic", "slim, average, athletic"),
            ("face { eye_color: neon }", "dark_brown, brown"),
            ("hair { color: neon }", "black, dark_brown"),
            (
                "hair { style: mohawk }",
                "classic, swept, short, long, parted, or bob",
            ),
            ("skin { color: neon }", "porcelain, ivory"),
        ] {
            let err = compile(&format!("human \"x\" {{ {snippet} }}")).unwrap_err();
            assert_eq!(err.code, "invalid_script");
            assert!(err.message.contains(expected), "{err}");
        }
    }

    #[test]
    fn identity_and_expression_compile_and_validate() {
        let src = r#"human "Alex" {
            height: 1.82 build: athletic shoulder_width: 0.25 age: 31
            identity { seed: 42 body: lanky face: square torso_width: -0.3 neck_length: 0.4 chin_width: 0.5 forehead_height: 0.2 brow_depth: 0.3 nose_bridge: 0.6 leg_length: 0.4 hip_width: -0.2 eye_spacing: 0.1 }
            face { jaw_width: 0.3 cheek_depth: -0.1 expression: focus frown: 0.2 squint: 0.15 }
            hair { style: parted volume: 0.6 length: 0.5 color: chestnut }
            skin { color: olive }
        }"#;
        let out: Value = serde_json::from_str(&compile(src).unwrap()).unwrap();
        let ff = &out["commands"][0]["object"]["geometry"]["facial_form"];
        assert_eq!(ff["identity"]["body"], "lanky");
        assert_eq!(ff["identity"]["face"], "square");
        assert_eq!(ff["identity"]["nose_bridge"], 0.6);
        assert_eq!(ff["expression"], "focus");
        assert!(compile(r#"human "Bad" { identity { body: alien } }"#).is_err());
        assert!(compile(r#"human "Bad" { face { expression: angry } }"#).is_err());
    }
}
