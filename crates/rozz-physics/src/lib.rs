//! Deterministic physics engine for RozzModeling:
//! - Rigid bodies (Sphere, Box, Capsule) with gravity, restitution, friction, angular spin & sleep
//! - Broadphase AABB + narrowphase impulses (Sphere-Sphere, Sphere-Box, Box-Box, Plane, Capsule)
//! - XPBD soft-body / cloth grids & pinned hair/rope strand chains with wind & capsule colliders
pub mod cloth;
pub mod collision;
pub mod joints;
pub mod rigid;

pub use cloth::{ClothGrid, HairStrand, SphereCollider, WindField};
pub use joints::{build_ragdoll, solve_joints, Joint};
pub use rigid::{BodyShape, PhysicsWorld, RigidBody};
