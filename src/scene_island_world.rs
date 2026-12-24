//! Native Island options for the bounded authoring kernels. This is shared by
//! normal tessellation and shore contact; neither can silently see stale heights.
use super::{count, error, grid_axis, island_erosion, noise, range, relief, Checked, Geometry};
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HydraulicErosion {
    iterations: u32,
    rainfall: f32,
}
impl HydraulicErosion {
    pub(super) fn validate(self, resolution: u32, path: &str) -> Checked<()> {
        count(
            self.iterations,
            1,
            32,
            &format!("{path}.hydraulic_erosion.iterations"),
        )?;
        range(
            self.rainfall,
            0.01,
            1.,
            &format!("{path}.hydraulic_erosion.rainfall"),
        )?;
        if resolution > island_erosion::MAX_RESOLUTION {
            return Err(error(
                "budget_exceeded",
                &format!("{path}.resolution"),
                "hydraulic erosion supports up to 160 Island intervals per axis",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Climate {
    Temperate,
    Arid,
    Alpine,
}
impl From<Climate> for rozz_world::Climate {
    fn from(c: Climate) -> Self {
        match c {
            Climate::Temperate => Self::Temperate,
            Climate::Arid => Self::Arid,
            Climate::Alpine => Self::Alpine,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Biome {
    climate: Climate,
    moisture: f32,
}
impl Biome {
    pub(super) fn validate(self, path: &str) -> Checked<()> {
        range(self.moisture, 0., 1., &format!("{path}.biome.moisture"))?;
        Ok(())
    }
    pub(super) fn palette(self, base: Vec3) -> [Vec3; 4] {
        rozz_world::biome_palette(self.climate.into())
            .map(|rgb| base.lerp(Vec3::from_array(rgb), 0.84))
    }
    pub(super) fn zone(
        self,
        elevation: f32,
        up: f32,
        seed: u32,
        centroid: Vec3,
        size: f32,
    ) -> usize {
        let local = (noise(
            seed ^ 0x98ac_17d3,
            4. * centroid.x / size,
            4. * centroid.z / size,
        ) + 1.)
            * 0.5;
        rozz_world::biome_zone(self.climate.into(), self.moisture, elevation, up, local)
    }
}

/// None retains the original no-allocation unmodified height path.
pub(super) fn heights(origin: Vec3, geometry: &Geometry, path: &str) -> Checked<Option<Vec<f64>>> {
    let Geometry::Island {
        seed,
        size,
        height,
        resolution: n,
        thermal_erosion,
        hydraulic_erosion,
        ..
    } = *geometry
    else {
        return Err(error(
            "invalid_geometry",
            path,
            "expected an Island heightfield",
        ));
    };
    if let Some(hydraulic) = hydraulic_erosion {
        // Checked even for non-scene callers, before allocating the sample grid.
        hydraulic.validate(n, path)?;
    }
    let sample = |x, z| height * relief(seed, x, z);
    let mut bed = if let Some(thermal) = thermal_erosion {
        island_erosion::heights(origin, size, n, thermal, sample, path)?
    } else if hydraulic_erosion.is_some() {
        let side = n as usize + 1;
        let mut values = Vec::with_capacity(side * side);
        for z in 0..=n {
            for x in 0..=n {
                values.push(f64::from(sample(grid_axis(x, n), grid_axis(z, n))));
            }
        }
        values
    } else {
        return Ok(None);
    };
    if let Some(hydraulic) = hydraulic_erosion {
        let cell = f64::from(size) / f64::from(n);
        // Rainfall is serialized as f32: promote its decimal lower boundary
        // consistently, instead of treating accepted 0.01_f32 as out of range.
        rozz_world::hydraulic(
            &mut bed,
            n as usize + 1,
            cell,
            hydraulic.iterations,
            f64::from(hydraulic.rainfall).max(0.01),
        )
        .map_err(|why| {
            error(
                "hydraulic_geometry",
                &format!("{path}.hydraulic_erosion"),
                why,
            )
        })?;
    }
    Ok(Some(bed))
}

/// World build samples exactly the native height recipe (including both
/// erosions) at its authored intervals. No filesystem or editor state here.
pub(crate) fn spatial_samples(object: &super::Object) -> Checked<Vec<f32>> {
    let Geometry::Island {
        seed,
        height,
        resolution: n,
        ..
    } = object.geometry
    else {
        return Err(error("world_profile", "geometry", "expected an Island"));
    };
    let samples = heights(object.position, &object.geometry, "geometry")?;
    let side = n as usize + 1;
    Ok((0..side * side)
        .map(|p| {
            let local = samples.as_ref().map_or_else(
                || {
                    height
                        * relief(
                            seed,
                            grid_axis((p % side) as u32, n),
                            grid_axis((p / side) as u32, n),
                        )
                },
                |h| h[p] as f32,
            );
            object.position.y + local
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Scene;
    use serde_json::{json, Value};

    fn sample() -> Value {
        let mut v = serde_json::to_value(Scene::demo()).unwrap();
        v["objects"].as_array_mut().unwrap().truncate(1);
        let g = &mut v["objects"][0]["geometry"];
        g["resolution"] = json!(32);
        g["palms"] = json!(0);
        g["hydraulic_erosion"] = json!({"iterations":6,"rainfall":0.5});
        g["biome"] = json!({"climate":"alpine","moisture":0.55});
        v
    }

    #[test]
    fn options_are_named_closed_and_shared_with_native_validation() {
        let input = sample();
        assert!(Scene::parse(&input.to_string()).is_ok());
        for (field, val) in [
            ("hydraulic_erosion", json!([4, 0.5])),
            ("hydraulic_erosion", Value::Null),
            ("hydraulic_erosion", json!({"iterations":0,"rainfall":0.5})),
            ("hydraulic_erosion", json!({"iterations":6,"rainfall":0})),
            ("biome", json!({"climate":"void","moisture":0.5})),
            ("biome", json!({"climate":"arid","moisture":1.1})),
            ("biome", json!({"climate":"alpine","moisture":1,"unused":2})),
            ("resolution", json!(161)),
        ] {
            let mut bad = input.clone();
            bad["objects"][0]["geometry"][field] = val;
            assert!(Scene::parse(&bad.to_string()).is_err());
        }
    }

    #[test]
    fn water_and_thermal_share_one_heightfield_on_all_supported_edges() {
        let mut input = sample();
        let g = &mut input["objects"][0]["geometry"];
        g["thermal_erosion"] = json!({"iterations":4,"talus_degrees":15});
        g["hydraulic_erosion"]["rainfall"] = json!(0.01);
        let s = Scene::parse(&input.to_string()).unwrap();
        let g = &s.objects[0].geometry;
        let original = heights(Vec3::ZERO, g, "test").unwrap().unwrap();
        assert!(s.generate().is_ok());
        let mut thermal = input.clone();
        thermal["objects"][0]["geometry"]
            .as_object_mut()
            .unwrap()
            .remove("hydraulic_erosion");
        let s = Scene::parse(&thermal.to_string()).unwrap();
        let t = heights(Vec3::ZERO, &s.objects[0].geometry, "test")
            .unwrap()
            .unwrap();
        assert_ne!(original, t);
        assert!(original
            .iter()
            .zip(&t)
            .filter(|(_, y)| **y <= 0.)
            .all(|(x, y)| x.to_bits() == y.to_bits()));
    }
}
