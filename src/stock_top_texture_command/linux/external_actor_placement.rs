//! World translation for an embedded actor. Never changes the source rig.
use crate::{error, scene::Mesh, Result};

#[derive(Clone, Copy, Default)]
pub(super) struct Translation([f32; 3]);

impl Translation {
    pub(super) fn from_words(mut xyz: [f32; 3]) -> Result<Self> {
        if xyz.iter().any(|v| !v.is_finite() || v.abs() > 32.) {
            return Err(error(
                "invalid_actor_project",
                "--actor-project",
                "XYZ outside finite +/-32 m",
            ));
        }
        // Every newly written actor has one canonical spelling of zero.
        for value in &mut xyz {
            if *value == 0. {
                *value = 0.;
            }
        }
        Ok(Self(xyz))
    }

    pub(super) fn parse(text: &str) -> Result<Self> {
        let invalid = || {
            error(
                "actor_translation",
                "--translate",
                "expected three finite f32 coordinates in -32..=32 m",
            )
        };
        // Test the user range before narrowing (e.g. 32.0000001 is outside).
        // Also refuse nonzero decimal values that would silently become zero.
        let mut parts = text.split(',');
        let mut xyz = [0.; 3];
        for value in &mut xyz {
            let part = parts.next().ok_or_else(invalid)?;
            let n = part.parse::<f64>().map_err(|_| invalid())?;
            if !n.is_finite() || n.abs() > 32. {
                return Err(invalid());
            }
            *value = n as f32;
            if *value == 0. {
                if part
                    .split(['e', 'E'])
                    .next()
                    .unwrap_or("")
                    .bytes()
                    .any(|b| (b'1'..=b'9').contains(&b))
                {
                    return Err(invalid());
                }
                *value = 0.;
            }
        }
        if parts.next().is_some() {
            return Err(invalid());
        }
        Ok(Self(xyz))
    }

    pub(super) fn words(self) -> [f32; 3] {
        self.0
    }

    /// The caller supplies only complete, validated direct-source meshes.
    /// On any failure these private rows must not be presented/published.
    pub(super) fn apply(self, meshes: &mut [Mesh]) -> Result<()> {
        if self.0 == [0.; 3] {
            return Ok(()); // no additions, including to signed zeros
        }
        let precision = || {
            error(
                "actor_placement_precision",
                "--translate",
                "world translation is not representable for this posed mesh",
            )
        };
        for mesh in meshes {
            for vertex in &mut mesh.vertices {
                for (axis, delta) in self.0.iter().copied().enumerate() {
                    if delta != 0. {
                        let p = vertex.position[axis];
                        let shifted = p + delta;
                        if shifted == p || !shifted.is_finite() || shifted.abs() > 8192. {
                            return Err(precision());
                        }
                        vertex.position[axis] = shifted;
                    }
                }
            }
            // Small but valid source edges can collapse after f32 translation.
            // Normals, winding, indices, color and material stay authored.
            for tri in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| mesh.vertices[i as usize].position);
                let area = (b - a).cross(c - a).length_squared();
                if !area.is_finite() || area < 1e-24 {
                    return Err(precision());
                }
            }
        }
        Ok(())
    }
}
