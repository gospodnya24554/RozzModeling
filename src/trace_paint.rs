//! Joint texture bindings. MASK affects visibility; color, data and the
//! authored frame affect shading only after the same candidate is accepted.
use super::{
    bvh::CandidateFilter, masked::Loan, paint_guide::Cell, reserved, Hit, Material, Surface,
    TraceError, Triangle,
};
use crate::scene::{Generated, Mesh};
use crate::texture::{self, Image};
use glam::{DVec2, Vec2};
use std::mem::size_of;

// Images remain shared by identity. The bounded image slot uses only the
// low bits; keep the filter on the binding without growing the legacy UV
// table or adding a second table for generated meshes that lack paint.
#[derive(Clone, Copy)]
struct ColorRef(u8);
const LINEAR_BIT: u8 = 0x80;
const _: () = assert!(texture::MAX_IMAGES <= LINEAR_BIT as usize);
impl ColorRef {
    fn new(image: u8, filter: texture::BaseColorFilter) -> Self {
        debug_assert!(usize::from(image) < texture::MAX_IMAGES);
        Self(image | if filter.is_nearest() { 0 } else { LINEAR_BIT })
    }
    #[inline]
    fn image(self) -> u8 {
        self.0 & !LINEAR_BIT
    }
    #[inline]
    fn linear(self) -> bool {
        self.0 & LINEAR_BIT != 0
    }
}

#[derive(Clone, Copy)]
struct Binding {
    source_vertex: u32,
    uv_start: u32,
    base_color: Option<ColorRef>,
    metallic_roughness: Option<u8>,
    normal: Option<u8>,
    material: Material,
}

pub(super) struct Paints {
    pub(super) uv: Vec<Vec2>,
    pub(super) images: Vec<Image>,
    bindings: Vec<Option<Binding>>,
    has_linear: bool,
    has_normals: bool,
    // One u16 per mesh only in the MASK profile. 0 keeps any byte, 256
    // hides all. This is material state, never state of a shared image.
    thresholds: Vec<u16>,
}

fn roles(mesh: &Mesh) -> [Option<&Image>; 3] {
    [
        mesh.paint.as_ref().map(|p| &p.image),
        mesh.metallic_roughness.as_ref(),
        mesh.normal_paint.as_ref().map(|n| &n.image),
    ]
}

impl Paints {
    /// Geometry, counts and role scope have already been checked by Tracer.
    /// Charge complete unique inputs before any decoder or side allocation.
    pub(super) fn new(world: &Generated, for_masks: bool) -> Result<Self, TraceError> {
        let mut assets = [None::<&Image>; texture::MAX_IMAGES];
        let mut unique = 0;
        let mut masked = [false; texture::MAX_IMAGES];
        let mut uv_count = 0;
        let mut has_linear = false;
        let mut has_normals = false;
        let mut budget = texture::Budget::default();
        for mesh in &world.meshes {
            has_linear |= mesh.paint.as_ref().is_some_and(|p| !p.filter.is_nearest());
            if mesh
                .paint
                .as_ref()
                .is_some_and(|p| !p.filter.is_nearest() && p.alpha_cutoff.is_some())
            {
                return Err(TraceError::LinearBaseColor);
            }
            let maps = roles(mesh);
            if maps.iter().all(Option::is_none) {
                continue;
            }
            if mesh.uv.len() != mesh.vertices.len()
                || mesh.uv.iter().any(|p| !p.is_finite())
                || mesh
                    .paint
                    .as_ref()
                    .is_some_and(|p| !texture::valid_alpha(p.alpha_factor, p.alpha_cutoff))
            {
                return Err(TraceError::TextureInvalid);
            }
            for image in maps.into_iter().flatten() {
                let slot = if let Some(i) = assets[..unique]
                    .iter()
                    .flatten()
                    .position(|a| a.same_storage(image))
                {
                    i
                } else {
                    budget
                        .charge_image(image)
                        .map_err(|_| TraceError::TextureBudget)?;
                    let i = unique;
                    assets[i] = Some(image);
                    unique += 1;
                    i
                };
                if for_masks
                    && mesh
                        .paint
                        .as_ref()
                        .is_some_and(|p| p.alpha_cutoff.is_some() && p.image.same_storage(image))
                {
                    masked[slot] = true;
                }
            }
            uv_count += mesh.uv.len();
        }
        let mut images = reserved(unique)?;
        for (i, image) in assets[..unique].iter().copied().flatten().enumerate() {
            image
                .validate_role(masked[i])
                .map_err(|_| TraceError::TextureInvalid)?;
            images.push(Image::clone(image));
        }
        let mut bindings = reserved(world.meshes.len())?;
        let mut thresholds = if for_masks {
            reserved(world.meshes.len())?
        } else {
            Vec::new()
        };
        let mut uv = reserved(uv_count)?;
        let mut source_vertex = 0u32;
        for mesh in &world.meshes {
            let [base_color, metallic_roughness, normal] = roles(mesh).map(|image| {
                image.map(|image| {
                    images
                        .iter()
                        .position(|a| a.same_storage(image))
                        .expect("texture was charged") as u8
                })
            });
            let normal = normal.filter(|_| {
                mesh.normal_paint
                    .as_ref()
                    .is_some_and(|p| p.scale.value() != 0.)
            });
            has_normals |= normal.is_some();
            let binding =
                if base_color.is_some() || metallic_roughness.is_some() || normal.is_some() {
                    let uv_start = uv.len() as u32;
                    uv.extend_from_slice(&mesh.uv);
                    Some(Binding {
                        source_vertex,
                        uv_start,
                        base_color: base_color.map(|image| {
                            ColorRef::new(
                                image,
                                mesh.paint.as_ref().expect("base color binding").filter,
                            )
                        }),
                        metallic_roughness,
                        normal,
                        material: mesh.material,
                    })
                } else {
                    None
                };
            bindings.push(binding);
            if for_masks {
                thresholds.push(
                    mesh.paint
                        .as_ref()
                        .and_then(texture::Paint::mask)
                        .map_or(0, texture::Mask::first_visible_byte),
                );
            }
            source_vertex += mesh.vertices.len() as u32;
        }
        Ok(Self {
            uv,
            images,
            bindings,
            has_linear,
            has_normals,
            thresholds,
        })
    }

    pub(super) fn has_masks(&self) -> bool {
        !self.thresholds.is_empty()
    }

    pub(super) fn composite_guides(&self) -> bool {
        self.has_masks() || self.has_linear || self.has_normals
    }

    pub(super) fn has_bindings(&self) -> bool {
        self.bindings.iter().any(Option::is_some)
    }

    pub(super) fn is_bound(&self, tri: &Triangle) -> bool {
        self.bindings[tri.material as usize].is_some()
    }

    #[inline]
    pub(super) fn keeps(&self, tri: &Triangle, hit: &Hit) -> bool {
        match self.thresholds[tri.material as usize] {
            0 => true,
            256 => false,
            cutoff => {
                let bind = self.bindings[tri.material as usize].expect("validated MASK binding");
                let uv = Self::uv(self.chart(tri, bind), hit);
                let image = bind.base_color.expect("MASK has a color image");
                debug_assert!(!image.linear(), "MASK remains nearest only");
                let (pixels, texel) = self.texel(image.image(), uv);
                u16::from(pixels.alpha(texel)) >= cutoff
            }
        }
    }

    #[inline]
    fn pixels(&self, image: u8) -> &texture::Pixels {
        self.images[image as usize]
            .pixels()
            .expect("validated opaque PNG")
    }

    #[inline]
    fn texel(&self, image: u8, uv: DVec2) -> (&texture::Pixels, usize) {
        let pixels = self.pixels(image);
        (pixels, pixels.texel(uv))
    }

    #[inline]
    fn chart(&self, tri: &Triangle, bind: Binding) -> [DVec2; 3] {
        // The BVH permutes whole triangles. The normal indices remain the
        // original global vertex IDs, unlike Hit::triangle's leaf ordinal.
        tri.normals
            .map(|id| self.uv[(bind.uv_start + id - bind.source_vertex) as usize].as_dvec2())
    }

    #[inline]
    fn uv([a, b, c]: [DVec2; 3], hit: &Hit) -> DVec2 {
        let (u, v) = (f64::from(hit.u), f64::from(hit.v));
        a * (1. - u - v) + b * u + c * v
    }

    #[inline]
    pub(super) fn surface(&self, tri: &Triangle, hit: &Hit) -> Option<Surface> {
        self.sample::<false>(tri, hit, |_| {})
    }

    #[inline]
    pub(super) fn observed_surface(
        &self,
        tri: &Triangle,
        hit: &Hit,
    ) -> Option<(Surface, Option<Cell>)> {
        let mut cell = None;
        let surface = self.sample::<true>(tri, hit, |value| cell = value)?;
        Some((surface, cell))
    }

    // No color evaluation or extra map lookup on the five coverage rays.
    pub(super) fn cell_at(&self, tri: &Triangle, hit: &Hit) -> Option<Cell> {
        let bind = self.bindings[tri.material as usize]?;
        let chart = self.chart(tri, bind);
        let uv = Self::uv(chart, hit);
        self.certified_cell(bind, hit, uv, chart)
    }

    fn certified_cell(
        &self,
        bind: Binding,
        hit: &Hit,
        uv: DVec2,
        chart: [DVec2; 3],
    ) -> Option<Cell> {
        // A bilinear footprint can change continuously within a texel. Until
        // that gradient is certified, leave those pixels raw instead of
        // crossing either it or any other active role's texel boundary.
        if bind.base_color.is_some_and(ColorRef::linear) {
            return None;
        }
        Cell::refined(
            hit,
            uv,
            chart,
            [
                bind.base_color.map(ColorRef::image),
                bind.metallic_roughness,
                bind.normal,
            ]
            .map(|image| image.map(|id| self.texel(id, uv))),
        )
    }

    #[inline]
    fn sample<const CELL: bool>(
        &self,
        tri: &Triangle,
        hit: &Hit,
        mut capture: impl FnMut(Option<Cell>),
    ) -> Option<Surface> {
        let bind = self.bindings[tri.material as usize]?;
        let chart = self.chart(tri, bind);
        let uv = Self::uv(chart, hit);
        let mut material = bind.material;
        let color = match bind.base_color {
            Some(binding) if binding.linear() => {
                // Same bounded four-tap implementation as CPU raster, but
                // at the actual f64 barycentric hit UV. OPAQUE never uses alpha.
                material.base_color *= self.pixels(binding.image()).linear_repeat(uv);
                None
            }
            Some(binding) => Some(self.texel(binding.image(), uv)),
            None => None,
        };
        if let Some((pixels, texel)) = color {
            material.base_color *= pixels.linear_rgb(texel);
        }
        if let Some(image) = bind.metallic_roughness {
            let (pixels, texel) = color
                .filter(|_| bind.base_color.map(ColorRef::image) == Some(image))
                .unwrap_or_else(|| self.texel(image, uv));
            // Data bytes, not sRGB. Alpha never changes an OPAQUE hit.
            let [_, g, b] = pixels.raw_rgb8(texel);
            material.roughness *= f32::from(g) / 255.;
            material.metallic *= f32::from(b) / 255.;
        }
        if CELL {
            capture(self.certified_cell(bind, hit, uv, chart));
        }
        Some(Surface::from(material))
    }

    pub(super) fn memory_bytes(&self) -> usize {
        // Shared decoded/encoded storage is accounted once on Generated.
        self.uv.capacity() * size_of::<Vec2>()
            + self.images.capacity() * size_of::<Image>()
            + self.bindings.capacity() * size_of::<Option<Binding>>()
            + self.thresholds.capacity() * size_of::<u16>()
    }
}

pub(super) struct MaskTraversal<'a> {
    pub(super) paint: &'a Paints,
    pub(super) loan: Loan<'a>,
}
impl CandidateFilter for MaskTraversal<'_> {
    const FILTERED: bool = true;
    type Error = TraceError;

    #[inline]
    fn charge(&mut self) -> Result<(), Self::Error> {
        self.loan.charge()
    }
    #[inline]
    fn keeps(&self, triangle: &Triangle, hit: &Hit) -> bool {
        self.paint.keeps(triangle, hit)
    }
}
