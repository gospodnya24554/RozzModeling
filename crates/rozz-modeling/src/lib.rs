//! Portable, bounded mesh kernels. No renderer, scene parser, desktop, platform or file I/O.
mod triangle;
pub use triangle::triangle_chart;
mod planar;
pub use planar::{project, Projection};
mod sculpt;
mod topology;
pub use sculpt::{sculpt, Brush};
mod lod;
pub use lod::{simplify, Lod};
mod atlas;
pub use atlas::{atlas, Atlas};
pub mod retopo;
pub use retopo::{remesh_smooth, smooth_normals, taubin_smooth};
pub mod sdf;
pub use sdf::{eval_sdf, sdf_mesh, SdfMesh, SdfOp, SdfPrimitive, SdfStep};
pub mod subdiv;
pub use subdiv::{subdivide, SubdivMesh};

#[derive(Debug)]
pub struct Error {
    pub code: &'static str,
    pub path: &'static str,
    pub message: String,
}
fn error(code: &'static str, path: &'static str, message: impl ToString) -> Error {
    Error {
        code,
        path,
        message: message.to_string(),
    }
}
type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests;
