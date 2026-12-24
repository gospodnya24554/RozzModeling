//! Borrowed bind payload for the single verified UV chart.
use super::{
    uv::{stock_atlas, Atlas, VIEW_VERTICES},
    vertex, Garment, GarmentVertex, VERTEX_STRIDE,
};
use glam::Vec3;
use std::io;

pub(crate) const TEXTURED_VERTICES: usize = VIEW_VERTICES;

#[derive(Clone, Copy)]
pub(crate) struct TexturedTop<'a> {
    top: Garment<'static>,
    atlas: Atlas<'static>,
    png: &'a [u8],
    tint: Vec3,
}

impl<'a> TexturedTop<'a> {
    /// The route must strictly validate the embedded PNG before handing over
    /// its source bytes. Check the tint and the frozen UV-to-garment mapping.
    pub(crate) fn new(top: Garment<'static>, png: &'a [u8], tint: Vec3) -> io::Result<Self> {
        if !tint
            .to_array()
            .into_iter()
            .all(|c| (0.0..=1.0).contains(&c))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected a finite linear stock-top tint in 0..=1",
            ));
        }
        let atlas = stock_atlas(top).map_err(|fault| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid frozen stock-top UV atlas: {fault:?}"),
            )
        })?;
        Ok(Self {
            top,
            atlas,
            png,
            tint,
        })
    }

    fn rows(&self) -> impl ExactSizeIterator<Item = &'static [u8; VERTEX_STRIDE]> + '_ {
        let canonical = self.top.vertex_bytes_le().as_chunks::<VERTEX_STRIDE>().0;
        (0..TEXTURED_VERTICES as u16).map(move |view| {
            let source = self
                .atlas
                .canonical_source(view)
                .expect("validated frozen atlas covers each view ordinal");
            &canonical[usize::from(source)]
        })
    }

    pub(crate) fn vertices(&self) -> impl ExactSizeIterator<Item = GarmentVertex> + '_ {
        self.rows().map(vertex)
    }

    pub(crate) fn vertex_rows(&self) -> impl ExactSizeIterator<Item = &[u8]> + '_ {
        self.rows().map(|row| row.as_slice())
    }

    pub(crate) fn uv_bytes(&self) -> &[u8] {
        self.atlas.uv_bytes()
    }

    pub(crate) fn triangle_bytes(&self) -> &[u8] {
        self.atlas.triangle_bytes()
    }

    pub(crate) fn png(&self) -> &'a [u8] {
        self.png
    }

    pub(crate) fn tint(&self) -> Vec3 {
        self.tint
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stock_garment::{stock, TRIANGLES};

    fn words<const N: usize>(row: &[u8], offset: usize) -> [u32; N] {
        std::array::from_fn(|j| {
            let at = offset + j * 4;
            u32::from_le_bytes(row[at..at + 4].try_into().unwrap())
        })
    }

    #[test]
    fn textured_rows_borrow_canonical_vertices_at_every_view_ordinal() {
        let asset = stock().unwrap();
        let png: &[u8] = include_bytes!("../examples/stock-top-detail-256.png");
        let tint = Vec3::new(0.25, 0.5, 0.75);
        let top = TexturedTop::new(asset, png, tint).unwrap();
        let rzu = include_bytes!("../assets/stock-athletic-top.rzu");
        let alias_start = 24 + 1158 * 8;
        let index_start = alias_start + 40 * 2;
        assert_eq!(top.uv_bytes(), &rzu[24..alias_start]);
        assert_eq!(top.triangle_bytes(), &rzu[index_start..]);
        assert_eq!(top.triangle_bytes().len(), TRIANGLES * 6);
        assert!(std::ptr::eq(top.png(), png));
        assert_eq!(top.tint(), tint);
        assert_eq!(top.vertex_rows().len(), 1158);
        assert_eq!(top.vertices().len(), 1158);

        let canonical = asset.vertex_bytes_le().as_chunks::<VERTEX_STRIDE>().0;
        for (i, (row, decoded)) in top.vertex_rows().zip(top.vertices()).enumerate() {
            let source = if i < canonical.len() {
                i
            } else {
                let at = alias_start + 2 * (i - canonical.len());
                usize::from(u16::from_le_bytes([rzu[at], rzu[at + 1]]))
            };
            let raw = &canonical[source];
            assert!(std::ptr::eq(row, raw.as_slice()));
            assert_eq!(decoded.position.map(f32::to_bits), words::<3>(raw, 0));
            assert_eq!(decoded.normal.map(f32::to_bits), words::<3>(raw, 12));
            assert_eq!(decoded.joints.as_slice(), &raw[24..28]);
            assert_eq!(decoded.weights.map(f32::to_bits), words::<4>(raw, 28));
        }
    }
}
