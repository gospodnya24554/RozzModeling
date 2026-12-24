//! Test-only observation of the exact positioned atlas reads and emitted geometry.
use crate::scene::Generated;
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub(super) struct Read {
    pub(super) at: u64,
    pub(super) bytes: usize,
}

#[derive(Default)]
pub(super) struct Observation {
    atlas: Option<PathBuf>,
    pub(super) reads: Vec<Read>,
    pub(super) pni: Option<Vec<u8>>,
}

thread_local! {
    static TRACE: RefCell<Option<Observation>> = const { RefCell::new(None) };
}

pub(in super::super) fn observe(path: &Path, at: u64, bytes: usize) {
    TRACE.with_borrow_mut(|maybe| {
        if let Some(trace) = maybe
            .as_mut()
            .filter(|t| t.atlas.as_deref().is_none_or(|atlas| atlas == path))
        {
            trace.reads.push(Read { at, bytes });
        }
    });
}

pub(super) fn geometry(world: &Generated) {
    TRACE.with_borrow_mut(|maybe| {
        if let Some(trace) = maybe {
            assert!(trace.pni.replace(world_words(world)).is_none());
        }
    });
}

/// Exact little-endian words, independent of Rust padding and mesh allocations.
/// Mesh count, then vertex/indices counts and scalar material per mesh;
/// then every native position/normal word and index in renderer order.
pub(super) fn world_words(world: &Generated) -> Vec<u8> {
    let count = |n: usize| {
        u32::try_from(n)
            .expect("bounded native geometry")
            .to_le_bytes()
    };
    let mut bytes = Vec::new();
    bytes.extend(count(world.meshes.len()));
    for mesh in &world.meshes {
        bytes.extend(count(mesh.vertices.len()));
        bytes.extend(count(mesh.indices.len()));
        for value in mesh
            .material
            .base_color
            .to_array()
            .into_iter()
            .chain([mesh.material.roughness, mesh.material.metallic])
        {
            bytes.extend(value.to_le_bytes());
        }
        for v in &mesh.vertices {
            for number in v.position.to_array().into_iter().chain(v.normal.to_array()) {
                bytes.extend(number.to_le_bytes());
            }
        }
        for &i in &mesh.indices {
            bytes.extend(i.to_le_bytes());
        }
    }
    bytes
}

pub(super) fn capture<R>(atlas: &Path, operation: impl FnOnce() -> R) -> (R, Observation) {
    capture_matching(Some(atlas), operation)
}

pub(super) fn capture_all<R>(operation: impl FnOnce() -> R) -> (R, Observation) {
    capture_matching(None, operation)
}

fn capture_matching<R>(atlas: Option<&Path>, operation: impl FnOnce() -> R) -> (R, Observation) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            TRACE.with_borrow_mut(|t| *t = None);
        }
    }
    TRACE.with_borrow_mut(|t| {
        assert!(t.is_none());
        *t = Some(Observation {
            atlas: atlas.map(Path::to_path_buf),
            ..Observation::default()
        });
    });
    let _clear = Clear;
    let result = operation();
    let trace = TRACE
        .with_borrow_mut(Option::take)
        .expect("armed observation");
    (result, trace)
}
