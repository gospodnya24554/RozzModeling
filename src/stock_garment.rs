//! Private stock-athletic-top RZV1 asset reader. Not an import format.
//! No runtime assets outside the compiled project and no geometry copies.
use std::fmt;

static BYTES: &[u8; LEN] = include_bytes!("../assets/stock-athletic-top.rzv");
pub(crate) const VERTICES: usize = 1118;
pub(crate) const TRIANGLES: usize = 2060;
pub(crate) const JOINTS: usize = 163;
pub(crate) const FPS: u32 = 60;
pub(crate) const VERTEX_STRIDE: usize = 44;
const HEADER: usize = 16;
const INDEX_START: usize = HEADER + VERTICES * VERTEX_STRIDE;
const LEN: usize = INDEX_START + TRIANGLES * 6;
const PAYLOAD_CRC: u32 = 0xd314_c911;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum InvalidGarment {
    Length,
    Header,
    Position,
    Normal,
    Weight,
    Index,
    DegenerateTriangle,
    Checksum,
}

impl fmt::Display for InvalidGarment {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            Self::Length => "stock garment byte length differs from RZV1",
            Self::Header => "stock garment header or counts differ from RZV1",
            Self::Position => "stock garment contains a nonfinite or out-of-bounds position",
            Self::Normal => "stock garment contains a nonunit normal",
            Self::Weight => "stock garment contains an invalid joint influence",
            Self::Index => "stock garment contains an out-of-bounds or repeated index",
            Self::DegenerateTriangle => "stock garment contains a degenerate triangle",
            Self::Checksum => "stock garment payload differs from the frozen asset",
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GarmentVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub joints: [u8; 4],
    pub weights: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Garment<'a> {
    vertices: &'a [u8],
    triangles: &'a [u8],
}

fn u16_at(bytes: &[u8], n: usize) -> u16 {
    u16::from_le_bytes([bytes[n], bytes[n + 1]])
}

fn u32_at(bytes: &[u8], n: usize) -> u32 {
    u32::from_le_bytes([bytes[n], bytes[n + 1], bytes[n + 2], bytes[n + 3]])
}

fn vector<const N: usize>(bytes: &[u8], n: usize) -> [f32; N] {
    std::array::from_fn(|i| f32::from_bits(u32_at(bytes, n + 4 * i)))
}

fn vertex(bytes: &[u8; VERTEX_STRIDE]) -> GarmentVertex {
    GarmentVertex {
        position: vector(bytes, 0),
        normal: vector(bytes, 12),
        joints: [bytes[24], bytes[25], bytes[26], bytes[27]],
        weights: vector(bytes, 28),
    }
}

fn triangle(bytes: &[u8; 6]) -> [u16; 3] {
    [u16_at(bytes, 0), u16_at(bytes, 2), u16_at(bytes, 4)]
}

const fn crc_table() -> [u32; 256] {
    let mut lookup = [0; 256];
    let mut i = 0;
    while i < lookup.len() {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = (c >> 1) ^ if c & 1 == 0 { 0 } else { 0xedb8_8320 };
            j += 1;
        }
        lookup[i] = c;
        i += 1;
    }
    lookup
}
const CRC_TABLE: [u32; 256] = crc_table();

fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0, |crc, b| {
        (crc >> 8) ^ CRC_TABLE[usize::from((crc as u8) ^ *b)]
    })
}

impl<'a> Garment<'a> {
    fn decode(data: &'a [u8]) -> Result<Self, InvalidGarment> {
        if data.len() != LEN {
            return Err(InvalidGarment::Length);
        }
        if &data[..4] != b"RZV1"
            || usize::from(u16_at(data, 4)) != VERTICES
            || usize::from(u16_at(data, 6)) != TRIANGLES
            || usize::from(u16_at(data, 8)) != JOINTS
            || u16_at(data, 10) != 0
        {
            return Err(InvalidGarment::Header);
        }
        let g = Self {
            vertices: &data[HEADER..INDEX_START],
            triangles: &data[INDEX_START..],
        };
        g.validate_geometry()?;
        if u32_at(data, 12) != PAYLOAD_CRC || crc32(&data[HEADER..]) != PAYLOAD_CRC {
            return Err(InvalidGarment::Checksum);
        }
        Ok(g)
    }

    pub(crate) fn vertices(&self) -> impl ExactSizeIterator<Item = GarmentVertex> + '_ {
        self.vertices
            .as_chunks::<VERTEX_STRIDE>()
            .0
            .iter()
            .map(vertex)
    }

    pub(crate) fn triangles(&self) -> impl ExactSizeIterator<Item = [u16; 3]> + '_ {
        self.triangles.as_chunks::<6>().0.iter().map(triangle)
    }

    /// The GLB authoring phase can stream this exact 44-byte vertex stride
    /// with POSITION/NORMAL/FLOAT/UBYTE/WEIGHTS rather than renormalizing.
    pub(crate) fn vertex_bytes_le(&self) -> &'a [u8] {
        self.vertices
    }

    pub(crate) fn triangle_bytes_le(&self) -> &'a [u8] {
        self.triangles
    }

    fn at(&self, index: u16) -> GarmentVertex {
        vertex(&self.vertices.as_chunks::<VERTEX_STRIDE>().0[usize::from(index)])
    }

    fn validate_geometry(&self) -> Result<(), InvalidGarment> {
        let min = [-0.20, 1.03, -0.22];
        let max = [0.20, 1.52, 0.10];
        for v in self.vertices() {
            if v.position
                .iter()
                .enumerate()
                .any(|(i, &x)| !(min[i]..=max[i]).contains(&x))
            {
                return Err(InvalidGarment::Position);
            }
            let norm2: f64 = v.normal.into_iter().map(|x| f64::from(x).powi(2)).sum();
            if !norm2.is_finite() || (norm2 - 1.).abs() > 1e-4 {
                return Err(InvalidGarment::Normal);
            }
            let mut sum = 0.0;
            for (slot, (&joint, &weight)) in v.joints.iter().zip(&v.weights).enumerate() {
                if usize::from(joint) >= JOINTS
                    || !(0.0..=1.0).contains(&weight)
                    || (weight == 0.0 && joint != 0)
                    || (weight > 0.0
                        && (0..slot).any(|i| v.weights[i] > 0.0 && v.joints[i] == joint))
                {
                    return Err(InvalidGarment::Weight);
                }
                sum += f64::from(weight);
            }
            if (sum - 1.0).abs() > 2e-7 {
                return Err(InvalidGarment::Weight);
            }
        }
        for [a, b, c] in self.triangles() {
            if [a, b, c].iter().any(|&i| usize::from(i) >= VERTICES) || a == b || b == c || c == a {
                return Err(InvalidGarment::Index);
            }
            let [a, b, c] = [a, b, c].map(|i| self.at(i).position.map(f64::from));
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            if cross.into_iter().map(|x| x * x).sum::<f64>() <= 1e-14 {
                return Err(InvalidGarment::DegenerateTriangle);
            }
        }
        Ok(())
    }
}

/// Open only the checked-in asset. Do not add a user-file input to this helper.
pub(crate) fn stock() -> Result<Garment<'static>, InvalidGarment> {
    Garment::decode(BYTES)
}

#[cfg(test)]
pub(crate) fn invalid_stock_probe() -> Result<Garment<'static>, InvalidGarment> {
    Garment::decode(&BYTES[..BYTES.len() - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_asset_has_bounded_and_borrowed_exact_streams() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        let g = stock().expect("checked-in stock garment");
        assert_eq!(g.vertices().len(), VERTICES);
        assert_eq!(g.triangles().len(), TRIANGLES);
        assert_eq!(g.vertex_bytes_le().as_ptr(), BYTES[HEADER..].as_ptr());
        assert_eq!(
            g.triangle_bytes_le().as_ptr(),
            BYTES[INDEX_START..].as_ptr()
        );
        assert_eq!(g.vertex_bytes_le().len(), 49_192);
        assert_eq!(g.triangle_bytes_le().len(), 12_360);
    }

    fn changed<const N: usize>(offset: usize, data: [u8; N]) -> Vec<u8> {
        let mut out = BYTES.to_vec();
        out[offset..offset + N].copy_from_slice(&data);
        out
    }

    #[test]
    fn corrupt_lengths_counts_crc_and_attributes_fail_closed() {
        assert_eq!(
            Garment::decode(&BYTES[..15]).unwrap_err(),
            InvalidGarment::Length
        );
        assert_eq!(
            Garment::decode(&changed(4, u16::MAX.to_le_bytes())).unwrap_err(),
            InvalidGarment::Header
        );
        assert_eq!(
            Garment::decode(&changed(10, [1, 0])).unwrap_err(),
            InvalidGarment::Header
        );
        assert_eq!(
            Garment::decode(&changed(12, 0u32.to_le_bytes())).unwrap_err(),
            InvalidGarment::Checksum
        );
        assert_eq!(
            Garment::decode(&changed(HEADER, f32::NAN.to_le_bytes())).unwrap_err(),
            InvalidGarment::Position
        );
        assert_eq!(
            Garment::decode(&changed(HEADER + 12, [0; 12])).unwrap_err(),
            InvalidGarment::Normal
        );
        assert_eq!(
            Garment::decode(&changed(HEADER + 28, f32::INFINITY.to_le_bytes())).unwrap_err(),
            InvalidGarment::Weight
        );
        assert_eq!(
            Garment::decode(&changed(INDEX_START, u16::MAX.to_le_bytes())).unwrap_err(),
            InvalidGarment::Index
        );
    }

    #[test]
    fn duplicate_active_joint_is_rejected_even_with_good_counts() {
        let v = stock().unwrap().vertices().next().unwrap();
        let mut active = (0..4).filter(|&i| v.weights[i] > 0.);
        let first = active.next().unwrap();
        let second = active.next().unwrap();
        assert_eq!(
            Garment::decode(&changed(HEADER + 24 + second, [v.joints[first]])).unwrap_err(),
            InvalidGarment::Weight
        );
    }
}

// A view can remap only the separately authenticated canonical stock rows.
#[path = "stock_garment_export.rs"]
mod export;
#[path = "stock_garment_uv.rs"]
mod uv;
pub(crate) use export::{TexturedTop, TEXTURED_VERTICES};
#[cfg(any(feature = "desktop", test))]
#[path = "stock_garment_view.rs"]
mod view;
#[cfg(any(feature = "desktop", test))]
pub(crate) use view::{build_stock_top_view, StockTopMeshLayout};
