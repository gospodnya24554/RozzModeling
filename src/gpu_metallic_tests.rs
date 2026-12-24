//! True native run: both shadow filters, actual soft blockers and alias allocation.
use super::*;
use crate::{
    tangent_normal::Scale,
    texture::{make_test_image, NormalPaint, Paint},
};

#[test]
#[ignore = "requires native adapter with real blockers; Mesa llvmpipe GL is sufficient"]
fn gpu_live_metallic_keeps_both_receiver_shadows_and_raw_blockers() -> Result<()> {
    let mut gpu = GpuRenderer::new()?;
    let mut opaque = mask_tests::world(true);
    opaque.meshes[0].paint = None;
    opaque.meshes[0].material.metallic = 0.73;

    for degrees in [0., 4.] {
        gpu.set_shadow_angle_degrees(degrees)?;
        gpu.upload(&opaque)?;
        let original = mask_tests::draw(&mut gpu, &opaque)?;
        let original_shadows = mask_tests::receiver_pixels(&original);
        let blockers = if degrees > 0. {
            Some(mask_tests::blocker_probes(&mut gpu, &opaque)?)
        } else {
            None
        };
        let mut open = opaque.clone();
        open.meshes.remove(0);
        gpu.upload(&open)?;
        let unblocked = mask_tests::receiver_pixels(&mask_tests::draw(&mut gpu, &open)?);
        assert!(original_shadows
            .iter()
            .zip(unblocked)
            .all(|(a, b)| a[0].abs_diff(b[0]) > 20));
        let mut coated = opaque.clone();
        coated.meshes[0].metallic_roughness =
            Some(make_test_image(2, 1, 4, &[71, 25, 0, 0, 255, 203, 255, 0]));
        gpu.upload(&coated)?;
        let actual = mask_tests::draw(&mut gpu, &coated)?;
        assert_ne!(actual, original);
        assert_eq!(mask_tests::receiver_pixels(&actual), original_shadows);
        if let Some(depth) = blockers {
            assert_eq!(mask_tests::blocker_probes(&mut gpu, &coated)?, depth);
            assert!(depth.iter().all(|&v| v != [255; 4]));
        }
        gpu.invalidate_shadows();
        assert_eq!(mask_tests::draw(&mut gpu, &coated)?, actual);
        let mut rejected = coated.clone();
        rejected.meshes[0].uv[0].x = 129.;
        assert!(gpu.upload(&rejected).unwrap_err().contains("UV0"));
        assert_eq!(mask_tests::draw(&mut gpu, &coated)?, actual);
    }
    Ok(())
}

#[test]
#[ignore = "requires native GPU logical allocation witness; Mesa llvmpipe GL is sufficient"]
fn gpu_live_three_role_png_keeps_one_shared_raw_texture_and_separate_mask() -> Result<()> {
    let mut gpu = GpuRenderer::new()?;
    gpu.set_shadow_angle_degrees(4.)?;
    // Keep the actual MASK caster. The receiver starts with both sRGB base
    // and raw normal roles sharing one formatted source.
    let mut scene = mask_tests::world(true);
    let data = make_test_image(1, 1, 4, &[187, 104, 249, 0]);
    let receiver = &mut scene.meshes[1];
    receiver.paint = Some(Paint {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: data.clone(),
        alpha_factor: 1.,
        alpha_cutoff: None,
    });
    receiver.normal_paint = Some(Box::new(NormalPaint {
        image: data.clone(),
        scale: Scale::new(0.65).unwrap(),
        tangents: vec![Vec3::X.extend(1.); 4].into(),
    }));
    gpu.upload(&scene)?;
    let before = mask_tests::draw(&mut gpu, &scene)?;
    let bytes = gpu.allocated_bytes();
    let raw = mask_tests::blocker_probes(&mut gpu, &scene)?;
    assert_ne!(raw[0], raw[1], "MASK caster vs receiver depths must differ");
    scene.meshes[1].metallic_roughness = Some(data);
    gpu.upload(&scene)?;
    let after = mask_tests::draw(&mut gpu, &scene)?;
    assert_ne!(before, after);
    assert_eq!(
        gpu.allocated_bytes(),
        bytes,
        "raw normal and MR image must alias"
    );
    assert_eq!(mask_tests::blocker_probes(&mut gpu, &scene)?, raw);
    Ok(())
}
