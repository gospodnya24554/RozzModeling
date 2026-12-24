//! Native-only authored normal regression for mixed MASK/normal depth and
//! previous-resident scene survival on invalid input.
use super::*;
use crate::{
    tangent_normal::Scale,
    texture::{self, make_test_image, NormalPaint},
};

#[test]
#[ignore = "requires native adapter with real blocker readback; Mesa llvmpipe GL is sufficient"]
fn gpu_live_normal_edit_changes_only_shading_and_keeps_real_blockers() -> Result<()> {
    let mut gpu = GpuRenderer::new()?;
    let mut world = mask_tests::world(true);
    gpu.set_shadow_angle_degrees(4.)?;
    gpu.upload(&world)?;
    let prior = mask_tests::draw(&mut gpu, &world)?;
    let blockers = mask_tests::blocker_probes(&mut gpu, &world)?;
    assert_ne!(
        blockers[0], blockers[1],
        "covered caster and its hole backed by the receiver have distinct linear depths"
    );
    let bytes = gpu.allocated_bytes();
    world.meshes[1].normal_paint = Some(Box::new(NormalPaint {
        image: make_test_image(1, 1, 4, &[255, 128, 210, 0]),
        scale: Scale::new(1.).unwrap(),
        tangents: vec![Vec3::X.extend(1.0); 4].into(),
    }));
    gpu.upload(&world)?;
    let changed = mask_tests::draw(&mut gpu, &world)?;
    // A lit receiver pixel is away from both the foreground and its true holes.
    let i = 4 * (80 * 161 + 10);
    assert_ne!(&changed[i..i + 4], &prior[i..i + 4]);
    assert_eq!(mask_tests::blocker_probes(&mut gpu, &world)?, blockers);
    assert_eq!(
        gpu.allocated_bytes() - bytes,
        4 * 16 + 4 + 4,
        "only four f32 tangents, one raw texel and a white sRGB texel"
    );
    assert_eq!(mask_tests::draw(&mut gpu, &world)?, changed);
    gpu.invalidate_shadows();
    assert_eq!(mask_tests::draw(&mut gpu, &world)?, changed);
    let mut rejected = world.clone();
    rejected.meshes[1].normal_paint.as_mut().unwrap().tangents =
        vec![Vec3::X.extend(0.0); 4].into();
    assert_eq!(
        gpu.upload(&rejected).unwrap_err(),
        texture::NORMAL_PROFILE.1
    );
    assert_eq!(mask_tests::draw(&mut gpu, &world)?, changed);
    gpu.set_shadow_angle_degrees(0.)?;
    let fixed = mask_tests::draw(&mut gpu, &world)?;
    gpu.invalidate_shadows();
    assert_eq!(mask_tests::draw(&mut gpu, &world)?, fixed);
    Ok(())
}
