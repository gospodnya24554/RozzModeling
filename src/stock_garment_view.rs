//! One immutable stock-top view: canonical skin prefix plus exact seam aliases.
//! The scene owns PNG validation and the Preview owns the actual mesh slot.
use super::{
    uv::{stock_atlas, Atlas, ALIASES, VIEW_VERTICES},
    Garment, VERTICES,
};
#[cfg(feature = "desktop")]
use crate::texture::Image;
use crate::{
    scene::{Material, Mesh, StockTopTexture, Vertex},
    texture::{Fault, ImageIdentity, Paint},
};
use glam::{Vec2, Vec3};

const BAD_ATLAS: Fault = Fault(
    "stock_top_atlas",
    "the compiled stock top atlas does not match its canonical geometry",
);

struct Painted {
    atlas: Atlas<'static>,
    // Certification is of the exact validated, shared Image. A descriptor
    // replacing it with equal bytes cannot trigger an inflate during a tick.
    image: ImageIdentity,
}

pub(crate) struct StockTopMeshLayout {
    painted: Option<Painted>,
}

/// A checked pair in the same live mesh. The replacement only changes the
/// image handle and its matching layout certificate.
#[cfg(feature = "desktop")]
pub(crate) struct StockTopImageSlot<'a> {
    identity: &'a mut ImageIdentity,
    image: &'a mut Image,
}

#[cfg(feature = "desktop")]
impl StockTopImageSlot<'_> {
    pub(crate) fn install(self, image: Image) {
        *self.identity = image.identity();
        *self.image = image;
    }
}

impl StockTopMeshLayout {
    pub(crate) const PLAIN: Self = Self { painted: None };

    pub(crate) fn is_painted(&self) -> bool {
        self.painted.is_some()
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn matches_texture(&self, texture: Option<&StockTopTexture>) -> bool {
        match (&self.painted, texture) {
            (None, None) => true,
            (Some(map), Some(source)) => source.matches_image_identity(&map.image),
            _ => false,
        }
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn image_slot<'a>(
        &'a mut self,
        asset: Garment<'static>,
        mesh: &'a mut Mesh,
        expected: &StockTopTexture,
    ) -> Option<StockTopImageSlot<'a>> {
        if !self.matches_texture(Some(expected)) || !self.check_mesh(asset, mesh) {
            return None;
        }
        let (canonical, tail) = mesh.vertices.split_at(VERTICES);
        let aliases = self.stage_aliases(canonical).ok().flatten()?;
        let bits = |v: Vertex| {
            (
                v.position.to_array().map(f32::to_bits),
                v.normal.to_array().map(f32::to_bits),
            )
        };
        if !tail
            .iter()
            .copied()
            .zip(aliases)
            .all(|(a, b)| bits(a) == bits(b))
        {
            return None;
        }
        Some(StockTopImageSlot {
            identity: &mut self.painted.as_mut()?.image,
            image: &mut mesh.paint.as_mut()?.image,
        })
    }

    // Same ordered corners, chart words and opaque color role. Length and
    // exact index checks ensure the caller can split at VERTICES to commit.
    pub(crate) fn check_mesh(&self, asset: Garment<'static>, mesh: &Mesh) -> bool {
        if mesh.normal_paint.is_some() || mesh.metallic_roughness.is_some() {
            return false;
        }
        if let Some(map) = &self.painted {
            mesh.vertices.len() == VIEW_VERTICES
                && mesh.paint.as_ref().is_some_and(|paint| {
                    paint.alpha_factor == 1.
                        && paint.alpha_cutoff.is_none()
                        && map.image.matches(&paint.image)
                })
                && mesh.uv.len() == VIEW_VERTICES
                && mesh.uv.iter().enumerate().all(|(i, uv)| {
                    map.atlas.uv(i as u16).map(|p| p.map(f32::to_bits))
                        == Some(uv.to_array().map(f32::to_bits))
                })
                && mesh.indices.iter().copied().eq(map
                    .atlas
                    .view_triangles()
                    .flatten()
                    .map(u32::from))
        } else {
            mesh.vertices.len() == VERTICES
                && mesh.paint.is_none()
                && mesh.uv.is_empty()
                && mesh
                    .indices
                    .iter()
                    .copied()
                    .eq(asset.triangles().flatten().map(u32::from))
        }
    }

    pub(crate) fn stage_aliases(
        &self,
        canonical: &[Vertex],
    ) -> Result<Option<[Vertex; ALIASES]>, Fault> {
        self.painted
            .as_ref()
            .map(|map| {
                map.atlas
                    .stage_alias_vertices(canonical)
                    .map_err(|_| BAD_ATLAS)
            })
            .transpose()
    }
}

/// Called only while constructing a checked Preview. No caller can pass
/// arbitrary UVs, a raw generic Image, normals, or a different atlas.
pub(crate) fn build_stock_top_view(
    asset: Garment<'static>,
    tint: Vec3,
    texture: Option<&StockTopTexture>,
) -> Result<(Mesh, StockTopMeshLayout), Fault> {
    let bind = || {
        asset.vertices().map(|v| Vertex {
            position: Vec3::from_array(v.position),
            normal: Vec3::from_array(v.normal),
        })
    };
    let material = Material {
        base_color: tint,
        metallic: 0.,
        roughness: 0.88,
    };
    let Some(source) = texture else {
        return Ok((
            Mesh {
                vertices: bind().collect(),
                indices: asset.triangles().flatten().map(u32::from).collect(),
                uv: Vec::new(),
                double_sided: false,
                vertex_rgb: None,
                paint: None,
                normal_paint: None,
                metallic_roughness: None,
                material,
            },
            StockTopMeshLayout::PLAIN,
        ));
    };
    // The owning scene has already charged texture/mesh budgets. Reuse the
    // strict opaque/sRGB/cache-validated source handle, never a second copy.
    let image = source.image()?;
    let atlas = stock_atlas(asset).map_err(|_| BAD_ATLAS)?;
    let mut vertices = Vec::with_capacity(VIEW_VERTICES);
    vertices.extend(bind());
    let aliases = atlas
        .stage_alias_vertices(&vertices)
        .map_err(|_| BAD_ATLAS)?;
    vertices.extend(aliases);
    let mut uv = Vec::with_capacity(VIEW_VERTICES);
    for i in 0..VIEW_VERTICES as u16 {
        uv.push(Vec2::from_array(atlas.uv(i).ok_or(BAD_ATLAS)?));
    }
    let indices = atlas.view_triangles().flatten().map(u32::from).collect();
    Ok((
        Mesh {
            vertices,
            indices,
            uv,
            paint: Some(Paint {
                filter: crate::texture::BaseColorFilter::Nearest,
                image: image.clone(),
                alpha_factor: 1.,
                alpha_cutoff: None,
            }),
            double_sided: false,
            vertex_rgb: None,
            normal_paint: None,
            metallic_roughness: None,
            material,
        },
        StockTopMeshLayout {
            painted: Some(Painted {
                atlas,
                image: image.identity(),
            }),
        },
    ))
}
