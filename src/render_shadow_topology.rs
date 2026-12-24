//! Exact shadow topology snapshots; rasterization still uses the source mesh.
use super::{reserve, RenderError};
use crate::scene::{Generated, Mesh};
use std::mem::size_of;

pub(super) enum ShadowTopology {
    Narrow(Vec<u16>),
    Wide(Vec<u32>),
}

impl Default for ShadowTopology {
    fn default() -> Self {
        Self::Narrow(Vec::new())
    }
}

fn counts(nv: usize, ni: usize) -> [u32; 2] {
    [nv as u32, ni as u32]
}

fn narrow_counts(nv: usize, ni: usize) -> [u16; 4] {
    let [v, i] = counts(nv, ni);
    [v as u16, (v >> 16) as u16, i as u16, (i >> 16) as u16]
}

impl ShadowTopology {
    pub(super) fn can_narrow(scene: &Generated) -> bool {
        scene.meshes.iter().all(|m| {
            // In a validated scene, the local vertex count normally proves
            // the bound. A larger table can still use only narrow indices.
            m.vertices.len() <= usize::from(u16::MAX) + 1
                || m.indices.iter().all(|&i| i <= u32::from(u16::MAX))
        })
    }

    pub(super) fn is_narrow(&self) -> bool {
        matches!(self, Self::Narrow(_))
    }

    pub(super) fn with_width(narrow: bool) -> Self {
        if narrow {
            Self::Narrow(Vec::new())
        } else {
            Self::Wide(Vec::new())
        }
    }

    pub(super) fn memory_bytes(&self) -> usize {
        match self {
            Self::Narrow(words) => words.capacity() * size_of::<u16>(),
            Self::Wide(words) => words.capacity() * size_of::<u32>(),
        }
    }

    pub(super) fn matches_length(&self, wide_words: usize, meshes: usize) -> bool {
        match self {
            Self::Narrow(words) => words.len() == wide_words + 2 * meshes,
            Self::Wide(words) => words.len() == wide_words,
        }
    }

    pub(super) fn reserve(&mut self, wide_words: usize, meshes: usize) -> Result<(), RenderError> {
        match self {
            Self::Narrow(words) => reserve(words, wide_words + 2 * meshes),
            Self::Wide(words) => reserve(words, wide_words),
        }
    }

    pub(super) fn clear(&mut self) {
        match self {
            Self::Narrow(words) => words.clear(),
            Self::Wide(words) => words.clear(),
        }
    }

    pub(super) fn push(&mut self, mesh: &Mesh) {
        let (nv, ni) = (mesh.vertices.len(), mesh.indices.len());
        match self {
            Self::Narrow(words) => {
                // Both counts stay full-width even in a narrow index list.
                words.extend(narrow_counts(nv, ni));
                words.extend(mesh.indices.iter().map(|&i| {
                    debug_assert!(u16::try_from(i).is_ok());
                    i as u16
                }));
            }
            Self::Wide(words) => {
                words.extend(counts(nv, ni));
                words.extend_from_slice(&mesh.indices);
            }
        }
    }

    pub(super) fn cursor(&self) -> TopologyCursor<'_> {
        match self {
            Self::Narrow(words) => TopologyCursor::Narrow(words),
            Self::Wide(words) => TopologyCursor::Wide(words),
        }
    }
}

pub(super) enum TopologyCursor<'a> {
    Narrow(&'a [u16]),
    Wide(&'a [u32]),
}

fn take<'a, T>(words: &mut &'a [T], n: usize) -> Option<&'a [T]> {
    let (a, b) = words.split_at_checked(n)?;
    *words = b;
    Some(a)
}

impl TopologyCursor<'_> {
    pub(super) fn next_matches(&mut self, nv: usize, source: &[u32]) -> bool {
        match self {
            Self::Narrow(words) => {
                take(words, 4).is_some_and(|header| header == narrow_counts(nv, source.len()))
                    && take(words, source.len()).is_some_and(|saved| {
                        // Full-width difference for every ordered index. OR
                        // is zero iff all pairs are equal; this isn't a hash.
                        // No temporary u32 conversion buffer in the warm pass.
                        saved
                            .iter()
                            .zip(source)
                            .fold(0, |diff, (&a, &b)| diff | (u32::from(a) ^ b))
                            == 0
                    })
            }
            Self::Wide(words) => {
                take(words, 2).is_some_and(|header| header == counts(nv, source.len()))
                    && take(words, source.len()).is_some_and(|saved| saved == source)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_preserves_counts_order_and_the_full_source_index() {
        // First mesh has 65,537 vertices; the low count word alone is 1.
        let narrow = [1, 1, 3, 0, 65_535, 0, 2, 3, 0, 3, 0, 2, 0, 1];
        let mut cursor = TopologyCursor::Narrow(&narrow);
        assert!(cursor.next_matches(65_537, &[65_535, 0, 2]));
        assert!(cursor.next_matches(3, &[2, 0, 1]));
        assert!(!TopologyCursor::Narrow(&narrow).next_matches(1, &[65_535, 0, 2]));
        assert!(!TopologyCursor::Narrow(&narrow).next_matches(65_537, &[2, 0, 65_535]));
        assert!(!TopologyCursor::Narrow(&narrow).next_matches(65_537, &[65_535, 65_536, 2]));

        let wide = [65_537, 3, 65_535, 65_536, 2];
        assert!(TopologyCursor::Wide(&wide).next_matches(65_537, &[65_535, 65_536, 2]));
        assert!(!TopologyCursor::Wide(&wide).next_matches(65_537, &[65_535, 0, 2]));
    }
}
