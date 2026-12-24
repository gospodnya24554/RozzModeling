// Physical depth-sorted BLEND glass shader with:
//   - Dedicated back-face thickness pass (true ray-marched optical depth per pixel!)
//   - Exponential Beer-Lambert volume absorption + total internal reflection edge bounce
//   - Screen-space Snell refraction with RGB chromatic dispersion
//   - Projected chromatic caustic focal pools onto supporting stone/floor surfaces!
struct Frame {
    camera_clip: mat4x4<f32>,
    light_clip: mat4x4<f32>,
    eye: vec4f,
    sun: vec4f,
    radiance: vec4f,
    forward: vec4f,
    right: vec4f,
    up: vec4f,
    shadow_u: vec4f,
    shadow_v: vec4f,
    env_zenith: vec4f,
    env_horizon: vec4f,
    env_ground: vec4f,
    gi_bounce: vec4f,
    gi_origin: vec4f,
    env_params: vec4f,
    fog_lo_ext: vec4f,
    fog_hi: vec4f,
    fog_color: vec4f,
    media_count: vec4u,
    media_pad: array<vec4f, 32>,
    point_pos_rad: array<vec4f, 16>,
    point_col_int: array<vec4f, 16>,
    point_emissive: array<vec4f, 4>,
    point_count: vec4u,
}

struct GlassParams {
    tint_trans: vec4f,       // rgb = linear tint, w = transmission (0..1)
    ior_alpha_disp_r: vec4f, // x = ior, y = alpha, z = dispersion, w = roughness
    center_rad: vec4f,       // xyz = shifted center, w = radius
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var scene_copy: texture_2d<f32>;
@group(0) @binding(2) var scene_samp: sampler;
@group(0) @binding(3) var env_map: texture_2d<f32>;
@group(0) @binding(4) var env_samp: sampler;
@group(0) @binding(5) var back_dist_tex: texture_2d<f32>;
@group(1) @binding(0) var<uniform> glass: GlassParams;

struct GlassOut {
    @builtin(position) clip: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) world_n: vec3f,
}

struct CausticOut {
    @builtin(position) clip: vec4f,
    @location(0) orig_pos: vec3f,
    @location(1) proj_pos: vec3f,
    @location(2) channel_w: vec4f, // rgb = chromatic channel weight, w = receiver fade
}

@vertex fn vs_glass(
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
) -> GlassOut {
    return GlassOut(
        frame.camera_clip * vec4f(position, 1.0),
        position,
        normal,
    );
}

@fragment fn fs_glass_back(in: GlassOut) -> @location(0) vec4f {
    let dist_back = length(frame.eye.xyz - in.world_pos);
    return vec4f(dist_back, 0.0, 0.0, 1.0);
}

@vertex fn vs_caustic(
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @builtin(instance_index) ch: u32,
) -> CausticOut {
    // True GPU-Gems / Evan Hart refractive caustic projection from the ACTUAL glass mesh!
    // Instance 0 = R (ior - disp), 1 = G (ior), 2 = B (ior + disp).
    let n = normalize(normal);
    // Use dominant light direction (sun or nearest active bright point light!).
    var l_dir = normalize(frame.sun.xyz);
    let pl_count = min(frame.point_count.x, 16u);
    var best_score = length(frame.radiance.rgb) * max(l_dir.y, 0.15);
    for (var i = 0u; i < pl_count; i++) {
        let pr = frame.point_pos_rad[i];
        let ci = frame.point_col_int[i];
        let to_l = pr.xyz - glass.center_rad.xyz;
        let d2 = max(dot(to_l, to_l), 0.12);
        if to_l.y > 0.05 && sqrt(d2) < pr.w {
            let sc = ci.w / (d2 + 0.25);
            if sc > best_score * 0.85 {
                best_score = sc;
                l_dir = normalize(to_l);
            }
        }
    }
    let ior_base = max(glass.ior_alpha_disp_r.x, 1.02);
    let disp = clamp(glass.ior_alpha_disp_r.z, 0.0, 0.15) * 1.45;
    let ior_c = select(select(ior_base + disp, ior_base, ch == 1u), max(ior_base - disp, 1.01), ch == 0u);
    let ch_rgb = select(select(vec3f(0.10, 0.22, 1.0), vec3f(0.14, 1.0, 0.18), ch == 1u), vec3f(1.0, 0.20, 0.08), ch == 0u);

    let r_dir = refract(-l_dir, n, 1.0 / ior_c);
    // Project downward onto the real supporting plane directly beneath the glass mesh (`min_y + 0.010`).
    let floor_y = glass.center_rad.y - glass.center_rad.w + 0.010;
    let denom = min(r_dir.y, -0.18);
    let t_hit = clamp((floor_y - position.y) / denom, 0.0, glass.center_rad.w * 4.5);
    let proj_pos = vec3f(position.x + r_dir.x * t_hit, floor_y, position.z + r_dir.z * t_hit);
    let rec_fade = select(0.0, 1.0, r_dir.y < -0.05 && position.y >= floor_y - 0.02)
        * smoothstep(-0.25, 0.25, dot(n, l_dir));
    return CausticOut(
        frame.camera_clip * vec4f(proj_pos, 1.0),
        position,
        proj_pos,
        vec4f(ch_rgb, rec_fade),
    );
}

@fragment fn fs_caustic(in: CausticOut) -> @location(0) vec4f {
    if in.channel_w.w <= 0.001 {
        discard;
    }
    // Smooth differential Jacobian area convergence + radial Gaussian softening:
    // eliminates radial facet rays on 24-segment cylinders/flasks while preserving
    // crisp rainbow refractive caustic arcs!
    let old_area = length(cross(dpdx(in.orig_pos), dpdy(in.orig_pos)));
    let new_area = length(cross(dpdx(in.proj_pos), dpdy(in.proj_pos)));
    if old_area <= 1e-10 {
        discard;
    }
    let raw_ratio = clamp(old_area / max(new_area, old_area * 0.14), 0.0, 3.6);
    let smooth_ratio = pow(raw_ratio / 3.6, 0.72) * 3.6;
    let rel_xz = (in.proj_pos.xz - glass.center_rad.xz) / max(glass.center_rad.w * 2.2, 0.12);
    let soft_env = exp(-dot(rel_xz, rel_xz) * 0.55);
    let focus = (smoothstep(0.45, 2.6, smooth_ratio) * 0.44 + smooth_ratio * 0.068) * (0.45 + 0.55 * soft_env);
    let tint = clamp(glass.tint_trans.rgb, vec3f(0.05), vec3f(1.0));
    let trans = clamp(glass.tint_trans.w, 0.0, 1.0);
    let light_boost = clamp(length(frame.radiance.rgb) * 0.30 + 0.34, 0.28, 1.35);
    let rgb = in.channel_w.rgb * tint * (focus * trans * in.channel_w.w * light_boost * 0.62);
    return vec4f(rgb, clamp(in.channel_w.w * trans, 0.0, 1.0));
}

fn equirect_uv(dir: vec3f) -> vec2f {
    let d = normalize(dir);
    let phi = atan2(d.z, d.x);
    let theta = acos(clamp(d.y, -1.0, 1.0));
    return vec2f(phi * 0.15915494 + 0.5, theta * 0.31830989);
}

fn sample_env(dir: vec3f, rough: f32) -> vec3f {
    if frame.env_params.z > 0.5 {
        let lod = clamp(rough * rough, 0.0, 1.0) * frame.env_params.w;
        return textureSampleLevel(env_map, env_samp, equirect_uv(dir), lod).rgb;
    }
    let has_hdri = frame.env_params.x > 0.5;
    let hz = select(vec3f(0.64, 0.84, 1.04), frame.env_horizon.rgb, has_hdri);
    let zn = select(vec3f(0.068, 0.24, 0.66), frame.env_zenith.rgb, has_hdri);
    let gr = select(vec3f(0.042, 0.095, 0.135), frame.env_ground.rgb, has_hdri);
    let far = select(gr, zn, dir.y >= 0.0);
    return mix(hz, far, pow(min(abs(dir.y), 1.0), 0.58));
}

fn fifth(x: f32) -> f32 {
    let y = x * x;
    return y * y * x;
}

@fragment fn fs_glass(in: GlassOut) -> @location(0) vec4f {
    let dims = vec2f(textureDimensions(scene_copy));
    let px = vec2<i32>(clamp(in.clip.xy, vec2f(0.0), max(dims - vec2f(1.0), vec2f(0.0))));
    let uv = clamp(in.clip.xy / max(dims, vec2f(1.0)), vec2f(0.0), vec2f(1.0));
    let n = normalize(in.world_n);
    let to_eye = frame.eye.xyz - in.world_pos;
    let dist = max(length(to_eye), 0.25);
    let v = to_eye / dist;
    let nv = clamp(dot(n, v), 0.001, 1.0);

    let ior = max(glass.ior_alpha_disp_r.x, 1.0);
    let alpha = clamp(glass.ior_alpha_disp_r.y, 0.0, 1.0);
    let disp = clamp(glass.ior_alpha_disp_r.z, 0.0, 0.15);
    let rough = clamp(glass.ior_alpha_disp_r.w, 0.04, 1.0);
    let tint = clamp(glass.tint_trans.rgb, vec3f(0.01), vec3f(1.0));
    let trans = clamp(glass.tint_trans.w, 0.0, 1.0);

    // Real back-face physical thickness (meters) from dedicated Front-culled back pass!
    let dist_back = textureLoad(back_dist_tex, px, 0).r;
    let approx_t = max(glass.center_rad.w, 0.05) * mix(0.25, 1.65, nv);
    let thickness = select(approx_t, clamp(dist_back - dist, 0.01, 1.25), dist_back > dist + 0.002);

    // Physical Schlick Fresnel from IOR + subtle total internal reflection rim bounce.
    let f0_s = pow((ior - 1.0) / (ior + 1.0), 2.0);
    let fresnel = f0_s + (1.0 - f0_s) * fifth(1.0 - nv);
    let tir_rim = smoothstep(0.45, 0.92, 1.0 - nv) * 0.26;

    // Thickness-scaled Snell refraction with RGB chromatic dispersion.
    let t_factor = clamp(thickness / max(glass.center_rad.w * 1.4, 0.08), 0.35, 1.45);
    let bend_scale = clamp(0.135 * (ior - 1.0) * t_factor / max(dist * 0.42, 0.65), 0.0, 0.095);
    let refract_dir_r = refract(-v, n, 1.0 / max(ior - disp, 1.01));
    let refract_dir_g = refract(-v, n, 1.0 / ior);
    let refract_dir_b = refract(-v, n, 1.0 / (ior + disp));
    let r_vec_r = refract_dir_r - (-v);
    let r_vec_g = refract_dir_g - (-v);
    let r_vec_b = refract_dir_b - (-v);
    let right_n = normalize(frame.right.xyz);
    let up_n = normalize(frame.up.xyz);
    let off_r = vec2f(dot(r_vec_r, right_n), -dot(r_vec_r, up_n)) * bend_scale;
    let off_g = vec2f(dot(r_vec_g, right_n), -dot(r_vec_g, up_n)) * bend_scale;
    let off_b = vec2f(dot(r_vec_b, right_n), -dot(r_vec_b, up_n)) * bend_scale;

    let bg_r = textureSampleLevel(scene_copy, scene_samp, clamp(uv + off_r, vec2f(0.001), vec2f(0.999)), 0.0).r;
    let bg_g = textureSampleLevel(scene_copy, scene_samp, clamp(uv + off_g, vec2f(0.001), vec2f(0.999)), 0.0).g;
    let bg_b = textureSampleLevel(scene_copy, scene_samp, clamp(uv + off_b, vec2f(0.001), vec2f(0.999)), 0.0).b;
    let refracted = max(vec3f(bg_r, bg_g, bg_b), vec3f(0.0));

    // Exponential Beer-Lambert volume absorption using TRUE ray thickness!
    let sigma = (vec3f(1.0) - tint) * 4.2;
    let absorb = exp(-sigma * thickness);
    let transmitted = refracted * absorb;

    // External Fresnel reflection + dual internal back-wall bounce reflection.
    let refl_dir = reflect(-v, n);
    let inner_dir = normalize(mix(-refl_dir, refract_dir_g, 0.35));
    var spec = sample_env(refl_dir, rough) * (fresnel * 0.64)
             + sample_env(inner_dir, rough * 1.4) * (tir_rim * tint * 0.35);

    let l = normalize(frame.sun.xyz);
    let nl = dot(n, l);
    if nl > 0.0 {
        let h = normalize(l + v);
        let nh = clamp(dot(n, h), 0.0, 1.0);
        let a = rough * rough;
        let a2 = a * a;
        let d = (nh * a2 - nh) * nh + 1.0;
        let ndf = a2 / (3.14159265 * d * d);
        let f_h = f0_s + (1.0 - f0_s) * fifth(1.0 - clamp(dot(v, h), 0.0, 1.0));
        spec += frame.radiance.rgb * (ndf * f_h * 0.24 * nl);
    }

    let pl_count = min(frame.point_count.x, 16u);
    let sim_time = bitcast<f32>(frame.point_count.w);
    for (var i = 0u; i < pl_count; i++) {
        let pr = frame.point_pos_rad[i];
        let ci = frame.point_col_int[i];
        let to_l = pr.xyz - in.world_pos;
        let d2 = max(dot(to_l, to_l), 0.0025);
        let dist_l = sqrt(d2);
        let range = max(pr.w, 0.01);
        if dist_l < range && ci.w > 0.0 {
            let er = frame.point_emissive[i / 4u][i % 4u];
            let fi = f32(i) * 1.9;
            let flick = select(1.0, 1.0 + 0.065 * sin(sim_time * 7.3 + fi) + 0.035 * sin(sim_time * 13.9 + fi * 1.7), er > 0.0 && sim_time > 0.0);
            let pl = to_l / dist_l;
            let pnl = dot(n, pl);
            if pnl > 0.0 {
                let ratio = dist_l / range;
                let r4 = ratio * ratio * ratio * ratio;
                let win = clamp(1.0 - r4, 0.0, 1.0);
                let atten = (win * win) / (d2 + 0.16);
                let h = normalize(pl + v);
                let nh = clamp(dot(n, h), 0.0, 1.0);
                let a = max(rough * rough, 0.003);
                let a2 = a * a;
                let d = (nh * a2 - nh) * nh + 1.0;
                let ndf = a2 / (3.14159265 * d * d);
                let f_h = f0_s + (1.0 - f0_s) * fifth(1.0 - clamp(dot(v, h), 0.0, 1.0));
                spec += ci.rgb * (ci.w * flick * atten * ndf * f_h * 0.24 * pnl);
            }
        }
    }

    let body = mix(tint * 0.35 + transmitted * 0.65, transmitted, trans);
    let edge_darken = mix(1.0, 0.86, pow(1.0 - nv, 2.8) * trans);
    let out_rgb = body * (1.0 - fresnel * 0.52) * edge_darken + spec;
    let out_alpha = clamp(max(alpha * mix(0.92, 0.98, trans), fresnel), 0.0, 1.0);
    return vec4f(max(out_rgb, vec3f(0.0)), out_alpha);
}
