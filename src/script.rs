//! A small bounded scene construction language. Compilation never opens files.
use crate::scene::{SceneError, MAX_COMMAND_BYTES};
use serde_json::{json, Map, Number, Value};

const MAX_OPERATIONS: usize = 64;

pub fn compile(text: &str) -> Result<String> {
    let mut script = Parser { text, at: 0 };
    if text.len() > MAX_COMMAND_BYTES {
        return Err(script.error("script exceeds 256 KiB"));
    }
    let mut commands = Vec::new();
    while script.peek().is_some() {
        if commands.len() == MAX_OPERATIONS {
            return Err(script.error("script exceeds 64 operations"));
        }
        let at = script.at;
        let (command, ocean) = script.command()?;
        if commands.len() + 1 + usize::from(ocean.is_some()) > MAX_OPERATIONS {
            return Err(script.error_at(at, "script exceeds 64 operations"));
        }
        commands.push(command);
        commands.extend(ocean);
        script.eat(';');
    }
    if commands.is_empty() {
        return Err(script.error("expected at least one operation"));
    }
    let result = json!({"version": 1, "commands": commands}).to_string();
    if result.len() > MAX_COMMAND_BYTES {
        return Err(script.error("compiled command batch exceeds 256 KiB"));
    }
    Ok(result)
}

type Result<T> = std::result::Result<T, SceneError>;

#[path = "script_character_world.rs"]
mod character_world;
#[path = "script_presets.rs"]
mod presets;

/// Structured catalog of AI-friendly named presets accepted by `compile()`.
pub fn preset_catalog() -> Value {
    json!({
        "materials": presets::MATERIAL_LIST,
        "light_moods": presets::MOOD_LIST,
        "human": {
            "builds": character_world::BUILD_LIST,
            "body_types": character_world::BODY_TYPE_LIST,
            "face_shapes": character_world::FACE_SHAPE_LIST,
            "expressions": character_world::EXPRESSION_LIST,
            "eye_colors": character_world::EYE_COLOR_LIST,
            "hair_colors": character_world::HAIR_COLOR_LIST,
            "hair_styles": character_world::HAIR_STYLE_LIST,
            "skin_colors": character_world::SKIN_COLOR_LIST,
            "identity_controls": [
                "seed", "body", "face", "leg_length", "hip_width", "torso_width",
                "neck_length", "eye_spacing", "chin_width", "forehead_height",
                "brow_depth", "nose_bridge"
            ],
            "defaults": {
                "height": 1.75,
                "build": 0.0,
                "shoulder_width": 0.0,
                "age": 28.0
            }
        },
        "primitive_defaults": {
            "sphere": { "segments": 32 },
            "cylinder": { "segments": 24 },
            "cone": { "segments": 24 },
            "capsule": { "segments": 24 },
            "lathe": { "segments": 24 },
            "torus": { "segments": 32, "tube_segments": 16 }
        }
    })
}

fn default_material() -> Value {
    json!({"base_color":[0.43,0.45,0.49],"roughness":0.54,"metallic":0.0})
}

fn create_object(kind: String, id: String, mut geometry: Map<String, Value>) -> Value {
    let position = geometry
        .remove("position")
        .unwrap_or_else(|| json!([0, 0, 0]));
    let material = geometry.remove("material").unwrap_or_else(default_material);
    geometry.insert("kind".into(), Value::String(kind));
    json!({"op":"create_object","object":{
        "id":id,"position":position,"material":material,"geometry":geometry
    }})
}

struct Parser<'a> {
    text: &'a str,
    at: usize,
}

impl Parser<'_> {
    fn error(&self, message: impl Into<String>) -> SceneError {
        self.error_at(self.at, message)
    }

    fn error_at(&self, at: usize, message: impl Into<String>) -> SceneError {
        let prior = &self.text[..at];
        let line = prior.bytes().filter(|&b| b == b'\n').count() + 1;
        let column = prior.rsplit('\n').next().unwrap_or("").chars().count() + 1;
        SceneError {
            code: "invalid_script",
            path: format!("script:{line}:{column}"),
            message: message.into(),
        }
    }

    fn skip(&mut self) {
        loop {
            let rest = &self.text[self.at..];
            let nonspace = rest.trim_start_matches(char::is_whitespace);
            self.at += rest.len() - nonspace.len();
            if nonspace.starts_with('#') || nonspace.starts_with("//") {
                self.at += nonspace.find('\n').unwrap_or(nonspace.len());
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<char> {
        self.skip();
        self.text[self.at..].chars().next()
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.at += c.len_utf8();
            true
        } else {
            false
        }
    }

    fn require(&mut self, c: char) -> Result<()> {
        if self.eat(c) {
            Ok(())
        } else {
            Err(self.error(format!("expected {c:?}")))
        }
    }

    fn word(&mut self) -> Result<&str> {
        self.skip();
        let start = self.at;
        let first = self.text.as_bytes().get(self.at).copied();
        if !first.is_some_and(|b| b.is_ascii_alphabetic() || b == b'_') {
            return Err(self.error("expected a property or operation name"));
        }
        while self
            .text
            .as_bytes()
            .get(self.at)
            .is_some_and(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            self.at += 1;
        }
        Ok(&self.text[start..self.at])
    }

    fn string(&mut self) -> Result<String> {
        self.skip();
        let start = self.at;
        if !self.eat('"') {
            return Err(self.error("expected a quoted name or string"));
        }
        let mut escape = false;
        while let Some(c) = self.text[self.at..].chars().next() {
            self.at += c.len_utf8();
            if escape {
                escape = false;
            } else if c == '\\' {
                escape = true;
            } else if c == '"' {
                return serde_json::from_str(&self.text[start..self.at])
                    .map_err(|e| self.error(e.to_string()));
            } else if c.is_control() {
                return Err(self.error("unescaped control character in a string"));
            }
        }
        Err(self.error("unterminated string"))
    }

    fn number(&mut self) -> Result<Value> {
        self.skip();
        let start = self.at;
        while self
            .text
            .as_bytes()
            .get(self.at)
            .is_some_and(|c| c.is_ascii_digit() || matches!(c, b'+' | b'-' | b'.' | b'e' | b'E'))
        {
            self.at += 1;
        }
        let token = &self.text[start..self.at];
        let unit_start = self.at;
        while self
            .text
            .as_bytes()
            .get(self.at)
            .is_some_and(u8::is_ascii_alphabetic)
        {
            self.at += 1;
        }
        let unit = &self.text[unit_start..self.at];
        if unit.is_empty() {
            if let Ok(n) = serde_json::from_str::<Number>(token) {
                return Ok(Value::Number(n));
            }
        }
        let scale = match unit {
            "" | "m" | "deg" => 1.0,
            "cm" => 0.01,
            "mm" => 0.001,
            _ => return Err(self.error(format!("unsupported unit {unit:?}"))),
        };
        let float = token
            .parse::<f64>()
            .ok()
            .and_then(|n| Number::from_f64(n * scale))
            .ok_or_else(|| self.error("expected a finite number"))?;
        Ok(Value::Number(float))
    }

    fn value(&mut self, depth: usize) -> Result<Value> {
        if depth >= 24 {
            return Err(self.error("script nesting exceeds 24 levels"));
        }
        match self.peek() {
            Some('"') => Ok(Value::String(self.string()?)),
            Some('{') => Ok(Value::Object(self.block(depth + 1)?)),
            Some('[') => {
                self.require('[')?;
                let mut items = Vec::new();
                if !self.eat(']') {
                    loop {
                        items.push(self.value(depth + 1)?);
                        if self.eat(']') {
                            break;
                        }
                        self.require(',')?;
                        if self.eat(']') {
                            break;
                        }
                    }
                }
                Ok(Value::Array(items))
            }
            Some('0'..='9' | '-' | '+' | '.') => self.number(),
            Some(_) => match self.word()? {
                "true" => Ok(Value::Bool(true)),
                "false" => Ok(Value::Bool(false)),
                name => Ok(Value::String(name.to_owned())),
            },
            None => Err(self.error("expected a value")),
        }
    }

    fn block(&mut self, depth: usize) -> Result<Map<String, Value>> {
        self.block_marked(depth, |_, _| {})
    }

    fn block_marked(
        &mut self,
        depth: usize,
        mut mark: impl FnMut(&str, usize),
    ) -> Result<Map<String, Value>> {
        self.require('{')?;
        let mut keys = Map::new();
        while !self.eat('}') {
            let at = self.at;
            let key = self.word()?.to_owned();
            if keys.contains_key(&key) {
                return Err(self.error(format!("duplicate property {key:?}")));
            }
            mark(&key, at);
            if self.peek() != Some('{') {
                self.require(':')?;
            }
            keys.insert(key, self.value(depth)?);
            if !self.eat(',') {
                self.eat(';');
            }
        }
        Ok(keys)
    }

    /// Normalize only supported declarative records. The existing native
    /// command still owns numeric ranges, geometry and transaction semantics.
    fn island_records(
        &self,
        geometry: &mut Map<String, Value>,
        marks: [Option<usize>; 2],
    ) -> Result<()> {
        let terrain = [
            "height",
            "resolution",
            "thermal_erosion",
            "hydraulic_erosion",
            "biome",
        ];
        let vegetation = ["palms"];
        for ((group, fields), at) in [
            ("terrain", terrain.as_slice()),
            ("vegetation", vegetation.as_slice()),
        ]
        .into_iter()
        .zip(marks)
        {
            let Some(record) = geometry.remove(group) else {
                continue;
            };
            let at = at.unwrap_or(self.at);
            let Value::Object(record) = record else {
                return Err(self.error_at(at, format!("island.{group} must be a property record")));
            };
            if record.is_empty() {
                return Err(self.error_at(
                    at,
                    format!("island.{group} must contain a supported property"),
                ));
            }
            for (key, value) in record {
                if !fields.contains(&key.as_str()) {
                    return Err(
                        self.error_at(at, format!("unsupported Island property {group}.{key}"))
                    );
                }
                if geometry.contains_key(&key) {
                    return Err(self.error_at(at, format!("duplicate Island property {key:?}: supplied at the top level and in {group}")));
                }
                if key == "thermal_erosion" {
                    let Some(thermal) = value.as_object() else {
                        return Err(self.error_at(
                            at,
                            "island.terrain.thermal_erosion must be a property record",
                        ));
                    };
                    if let Some(key) = thermal
                        .keys()
                        .find(|k| !matches!(k.as_str(), "iterations" | "talus_degrees"))
                    {
                        return Err(self.error_at(
                            at,
                            format!("unsupported Island property terrain.thermal_erosion.{key}"),
                        ));
                    }
                    if !["iterations", "talus_degrees"]
                        .iter()
                        .all(|&key| thermal.get(key).is_some_and(Value::is_number))
                    {
                        return Err(self.error_at(at, "island.terrain.thermal_erosion requires numeric iterations and talus_degrees"));
                    }
                } else if key == "hydraulic_erosion" || key == "biome" {
                    let allowed = if key == "biome" {
                        ["climate", "moisture"]
                    } else {
                        ["iterations", "rainfall"]
                    };
                    let record = value.as_object().ok_or_else(|| {
                        self.error_at(
                            at,
                            format!("island.terrain.{key} must be a property record"),
                        )
                    })?;
                    if record.len() != allowed.len()
                        || !allowed.iter().all(|&field| {
                            record.get(field).is_some_and(|v| {
                                if field == "climate" {
                                    v.is_string()
                                } else if field == "iterations" {
                                    v.as_u64().is_some()
                                } else {
                                    v.is_number()
                                }
                            })
                        })
                    {
                        return Err(self.error_at(
                            at,
                            format!(
                                "island.terrain.{key} requires exactly {} and {}",
                                allowed[0], allowed[1]
                            ),
                        ));
                    }
                } else if !value.is_number() {
                    return Err(self.error_at(at, format!("island.{group}.{key} must be numeric")));
                }
                geometry.insert(key, value);
            }
        }
        Ok(())
    }

    /// An ocean is a separate native Water, not a geometry property of Island.
    fn island_ocean(
        &self,
        geometry: &mut Map<String, Value>,
        at: Option<usize>,
    ) -> Result<Option<Value>> {
        let Some(record) = geometry.remove("ocean") else {
            return Ok(None);
        };
        let at = at.unwrap_or(self.at);
        let Value::Object(mut water) = record else {
            return Err(self.error_at(at, "island.ocean must be a property record"));
        };
        if let Some(key) = water.keys().find(|k| {
            !matches!(
                k.as_str(),
                "id" | "size" | "resolution" | "amplitude" | "position" | "material"
            )
        }) {
            return Err(self.error_at(at, format!("unsupported Island property ocean.{key}")));
        }
        let Some(Value::String(id)) = water.remove("id") else {
            return Err(self.error_at(at, "island.ocean requires an explicit string id"));
        };
        for field in ["size", "resolution", "amplitude"] {
            if !water.get(field).is_some_and(Value::is_number) {
                return Err(self.error_at(at, format!("island.ocean.{field} must be numeric")));
            }
        }
        Ok(Some(create_object("water".into(), id, water)))
    }

    fn command(&mut self) -> Result<(Value, Option<Value>)> {
        let command = self.word()?.to_owned();
        let known_geometry = matches!(
            command.as_str(),
            "box"
                | "sphere"
                | "island"
                | "water"
                | "mesh"
                | "cylinder"
                | "cone"
                | "capsule"
                | "torus"
                | "lathe"
                | "modified"
                | "csg"
                | "sdf"
                | "terrain"
                | "human"
                | "creature"
        );
        if known_geometry {
            let id = self.string()?;
            let mut marks = [None; 2];
            let mut ocean_at = None;
            let mut actor_marks = std::collections::BTreeMap::new();
            let mut geometry = if command == "human" || command == "creature" {
                self.block_marked(1, |key, at| {
                    if matches!(
                        key,
                        "face"
                            | "hair"
                            | "skin"
                            | "outfit"
                            | "facial_form"
                            | "legs"
                            | "eyes"
                            | "tail"
                            | "wings"
                            | "horns"
                    ) {
                        actor_marks.insert(key.to_owned(), at);
                    }
                })?
            } else if command == "island" {
                self.block_marked(1, |key, at| match key {
                    "terrain" => marks[0] = Some(at),
                    "vegetation" => marks[1] = Some(at),
                    "ocean" => ocean_at = Some(at),
                    _ => {}
                })?
            } else {
                self.block(1)?
            };
            if geometry.contains_key("kind") {
                return Err(self.error("kind is set by the operation name"));
            }
            if command == "human" {
                self.human_records(&mut geometry, &actor_marks)?;
            }
            if command == "creature" {
                self.creature_records(&mut geometry, &actor_marks)?;
            }
            let ocean = if command == "island" {
                self.island_records(&mut geometry, marks)?;
                self.island_ocean(&mut geometry, ocean_at)?
            } else {
                None
            };
            self.normalize_material(&mut geometry)?;
            presets::apply_primitive_defaults(&command, &mut geometry);
            return Ok((create_object(command, id, geometry), ocean));
        }
        let command = match command.as_str() {
            "edit" | "duplicate" => {
                let id = self.string()?;
                let mut fields = self.block(1)?;
                if fields.contains_key("id") || fields.contains_key("op") {
                    return Err(self.error("id and op are set by the operation"));
                }
                self.normalize_material(&mut fields)?;
                fields.insert("id".into(), Value::String(id));
                fields.insert(
                    "op".into(),
                    Value::String(
                        if command == "edit" {
                            "modify_object"
                        } else {
                            "duplicate_object"
                        }
                        .into(),
                    ),
                );
                Value::Object(fields)
            }
            "delete" => json!({"op":"delete_object","id":self.string()?}),
            "camera" => json!({"op":"set_camera","camera":self.block(1)?}),
            "light" => {
                let fields = self.block(1)?;
                json!({"op":"set_light","light":self.normalize_light(fields)?})
            }
            _ => return Err(self.error(format!("unknown operation {command:?}"))),
        };
        Ok((command, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Scene;

    #[test]
    fn compiles_units_comments_and_unicode_and_applies_in_order() {
        let command = compile(
            r#"
            // Start with demo scene.
            box "Стол" { size: [150cm, 1m, 780mm] position: [0,1,0]
                material { base_color: [.2,.4,.6] roughness: 0.7 metallic: 0 } }
            duplicate "Стол" { new_id:"Копия", position:[0,0,1] }
            edit "Стол" { position: [0,12cm,0] };
            delete "Копия"
            camera { eye: [3,4,8] target: [0,0.5,0] fov_y_deg: 33deg }
        "#,
        )
        .unwrap();
        let mut world = Scene::demo();
        world.apply_json(&command).unwrap();
        let object = world.objects.iter().find(|o| o.id == "Стол").unwrap();
        assert!((object.position.y - 0.12).abs() < 1e-6);
        assert_eq!(world.camera.fov_y_deg, 33.0);
        assert!(!world.objects.iter().any(|o| o.id == "Копия"));
        assert!(world.generate().is_ok());
    }

    #[test]
    fn rejects_duplicate_malformed_unbounded_and_unrecognized_input() {
        for src in [
            "box \"x\" { size: [1,1,1] size: [2,2,2] }",
            "box \"x\" { size: [1,2,] ",
            "box \"x\" { size: [1km,1,1] }",
            "spawn \"x\" { shell: arbitrary }",
            "edit \"x\" { id: \"bad\" }",
            "delete \"x",
        ] {
            let e = compile(src).unwrap_err();
            assert_eq!(e.code, "invalid_script");
            assert!(e.path.starts_with("script:1:"));
        }
        let depth = format!(
            "box \"a\" {{ value: {}0{} }}",
            "[".repeat(30),
            "]".repeat(30)
        );
        assert!(compile(&depth).is_err());
        assert!(compile(&"delete \"x\"\n".repeat(65)).is_err());
        assert!(compile(&"#".repeat(MAX_COMMAND_BYTES + 1)).is_err());
    }

    #[test]
    fn rejects_unsupported_properties_through_the_same_scene_validator() {
        let cmd = compile("box \"new\" { size:[1,1,1] made_up:true }").unwrap();
        let mut s = Scene::demo();
        let prev = s.clone();
        assert!(s.apply_json(&cmd).is_err());
        assert_eq!(s, prev);
    }

    #[test]
    fn nested_island_compiles_byte_exactly_and_applies_as_one_batch() {
        let grouped = r#"island "Берег" { seed:48291 size:12m
            terrain { height:265cm resolution:132 thermal_erosion { iterations:8 talus_degrees:32deg } }
            vegetation { palms:18 }
        }"#;
        let flat = r#"island "Берег" { seed:48291 size:12m height:265cm resolution:132 palms:18
            thermal_erosion { iterations:8 talus_degrees:32deg }
        }"#;
        let cmd = compile(grouped).unwrap();
        assert_eq!(cmd, compile(flat).unwrap());
        let original = Scene::demo();
        let mut scene = original.clone();
        let error = scene
            .apply_json(&compile(&format!("{grouped}\ndelete \"missing\"")).unwrap())
            .unwrap_err();
        assert_eq!(
            (error.code, error.path.as_str()),
            ("unknown_id", "commands[1].id")
        );
        assert_eq!(scene, original);
        scene.apply_json(&cmd).unwrap();
        assert_eq!(scene.objects.len(), original.objects.len() + 1);
        assert!(scene.generate().is_ok());
    }

    #[test]
    fn nested_island_is_closed_and_never_chooses_between_conflicting_values() {
        for (input, message) in [
            ("terrain { mountains:7 }", "terrain.mountains"),
            ("vegetation { density:.8 }", "vegetation.density"),
            (
                "terrain { height:2m } height:2m",
                "duplicate Island property",
            ),
            (
                "terrain { thermal_erosion { iterations:8 strength:.2 } }",
                "terrain.thermal_erosion.strength",
            ),
            ("vegetation: true", "must be a property record"),
            ("vegetation {}", "must contain a supported property"),
        ] {
            let script = format!("island \"x\" {{\n  {input}\n}}");
            let error = compile(&script).unwrap_err();
            assert_eq!(error.code, "invalid_script");
            assert_eq!(error.path, "script:2:3");
            assert!(error.message.contains(message), "{}", error.message);
        }
    }

    const ISLAND_OCEAN: &str = r#"island "Берег" {seed:7 size:12m position:[1,2,3]
        terrain {height:2m resolution:24}
        ocean {id:"Море" size:2800cm resolution:26 amplitude:120mm}
    }"#;

    #[test]
    fn island_ocean_lowers_to_standalone_water_with_its_own_defaults() {
        let flat = r#"island "Берег" {seed:7 size:12m position:[1,2,3] height:2m resolution:24}
            water "Море" {size:2800cm resolution:26 amplitude:120mm}"#;
        let batch = compile(ISLAND_OCEAN).unwrap();
        assert_eq!(batch, compile(flat).unwrap());
        let raw: Value = serde_json::from_str(&batch).unwrap();
        assert_eq!(raw["version"], 1);
        assert_eq!(raw["commands"].as_array().unwrap().len(), 2);
        assert_eq!(
            raw["commands"][1],
            json!({"op":"create_object","object":{
                "id":"Море", "position":[0,0,0],
                "geometry":{"kind":"water","size":28.0,"resolution":26,"amplitude":0.12},
                "material":{"base_color":[0.43,0.45,0.49],"roughness":0.54,"metallic":0.0}
            }})
        );
    }

    #[test]
    fn island_ocean_counts_expanded_native_operations() {
        let at_limit = format!("{}{}", "delete \"x\"\n".repeat(62), ISLAND_OCEAN);
        let raw: Value = serde_json::from_str(&compile(&at_limit).unwrap()).unwrap();
        let commands = raw["commands"].as_array().unwrap();
        assert_eq!(commands.len(), 64);
        assert_eq!(commands[62]["object"]["geometry"]["kind"], "island");
        assert_eq!(commands[63]["object"]["geometry"]["kind"], "water");
        let error = compile(&format!("delete \"x\"\n{at_limit}")).unwrap_err();
        assert_eq!(
            (error.code, error.path.as_str()),
            ("invalid_script", "script:64:1")
        );
        assert!(error.message.contains("64 operations"));
    }

    #[test]
    fn island_ocean_schema_is_closed_and_uses_native_atomic_apply() {
        for (fields, detail) in [
            ("ocean: false", "property record"),
            (
                "ocean {size:3 resolution:2 amplitude:.08}",
                "explicit string id",
            ),
            (
                "ocean {id:sea size:3 amplitude:.08}",
                "island.ocean.resolution",
            ),
            (
                "ocean {id:sea size:3 resolution:2 waves:natural}",
                "ocean.waves",
            ),
            (
                "ocean {id:sea size:3 resolution:2 transparency:.9}",
                "ocean.transparency",
            ),
        ] {
            let failed = compile(&format!("island \"x\" {{\n  {fields}\n}}")).unwrap_err();
            assert_eq!(
                (failed.code, failed.path.as_str()),
                ("invalid_script", "script:2:3")
            );
            assert!(failed.message.contains(detail), "{}", failed.message);
        }
        let initial = Scene::empty();
        let mut scene = initial.clone();
        let same_id = compile(&ISLAND_OCEAN.replace("id:\"Море\"", "id:\"Берег\"")).unwrap();
        let error = scene.apply_json(&same_id).unwrap_err();
        assert_eq!(
            (error.code, error.path.as_str()),
            ("duplicate_id", "commands[1].objects[1].id")
        );
        assert_eq!(scene, initial);
        let late = compile(&format!("{ISLAND_OCEAN}\ndelete \"absent\"")).unwrap();
        let error = scene.apply_json(&late).unwrap_err();
        assert_eq!(
            (error.code, error.path.as_str()),
            ("unknown_id", "commands[2].id")
        );
        assert_eq!(scene, initial);
        let edit = compile(&format!(
            "{ISLAND_OCEAN}\nedit \"Море\" {{position:[0,1,0]}}"
        ))
        .unwrap();
        scene.apply_json(&edit).unwrap();
        assert_eq!(scene.objects.len(), 2);
        assert_eq!(scene.objects[1].position.y, 1.0);
        assert!(scene.generate().is_ok());
    }
}
