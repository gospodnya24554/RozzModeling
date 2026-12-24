// Hardware GPU Instancing shader for RozzModeling.
// Renders up to 4096 instances of any procedural or textured/MASK GLB mesh in 1 draw call,
// with full PBR shading: tangent-space normal maps, metallic-roughness maps, 4K shadows,
// HDRI IBL, 3D GI bounce, and 16 local point lights.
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

struct InstMat {
    albedo_rough: vec4f,   // rgb = linear base color, w = roughness
    metal_mask_pad: vec4f, // x = metallic, y = alpha_cutoff (>0 => MASK), z = has_tex, w = has_normal
    extra: vec4f,          // x = has_mr, y = normal_scale
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var shadow: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var env_map: texture_2d<f32>;
@group(0) @binding(4) var env_sampler: sampler;
@group(0) @binding(5) var gi_volume: texture_3d<f32>;
@group(1) @binding(0) var base_tex: texture_2d<f32>;
@group(1) @binding(1) var base_samp: sampler;
@group(1) @binding(2) var<uniform> mat: InstMat;
@group(1) @binding(3) var normal_tex: texture_2d<f32>;
@group(1) @binding(4) var mr_tex: texture_2d<f32>;

struct InstOut {
    @builtin(position) clip: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) world_n: vec3f,
    @location(2) uv: vec2f,
    @location(3) tint: vec3f,
    @location(4) world_t: vec4f,
}

fn rotate_y(p: vec3f, yaw_rad: f32) -> vec3f {
    let c = cos(yaw_rad);
    let s = sin(yaw_rad);
    return vec3f(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
}

@vertex fn vs_inst(
    @location(0) pos: vec3f,
    @location(1) nrm: vec3f,
    @location(2) uv: vec2f,
    @location(3) tangent: vec4f,
    @location(4) pos_scale: vec4f,
    @location(5) yaw_tint: vec4f,
) -> InstOut {
    let wp = rotate_y(pos * pos_scale.w, yaw_tint.x) + pos_scale.xyz;
    let wn = normalize(rotate_y(nrm, yaw_tint.x));
    let wt = normalize(rotate_y(tangent.xyz, yaw_tint.x));
    return InstOut(
        frame.camera_clip * vec4f(wp, 1.0),
        wp,
        wn,
        uv,
        yaw_tint.yzw,
        vec4f(wt, tangent.w),
    );
}

@vertex fn vs_shadow_inst(
    @location(0) pos: vec3f,
    @location(1) nrm: vec3f,
    @location(2) uv: vec2f,
    @location(3) tangent: vec4f,
    @location(4) pos_scale: vec4f,
    @location(5) yaw_tint: vec4f,
) -> @builtin(position) vec4f {
    let wp = rotate_y(pos * pos_scale.w, yaw_tint.x) + pos_scale.xyz;
    return frame.light_clip * vec4f(wp, 1.0);
}

@fragment fn fs_shadow_blocker(@builtin(position) clip: vec4f) -> @location(0) vec4f {
    return vec4f(clip.z, 0.0, 0.0, 1.0);
}

fn equirect_uv(dir: vec3f) -> vec2f {
    let d = normalize(dir);
    let phi = atan2(d.z, d.x);
    let theta = acos(clamp(d.y, -1.0, 1.0));
    return vec2f(phi * 0.15915494 + 0.5, theta * 0.31830989);
}

fn fifth(x: f32) -> f32 {
    let y = x * x;
    return y * y * x;
}

fn shadow_vis(wp: vec3f, n: vec3f, nl: f32) -> f32 {
    let biased = wp + n * (frame.sun.w * (1.25 - nl * 0.5));
    let sp = frame.light_clip * vec4f(biased, 1.0);
    let ndc = sp.xyz / max(sp.w, 1e-6);
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(uv < vec2f(0.001)) || any(uv > vec2f(0.999)) || ndc.z <= 0.0 || ndc.z >= 1.0 {
        return 1.0;
    }
    let texel = 1.0 / 4096.0;
    var vis = 0.0;
    vis += textureSampleCompareLevel(shadow, shadow_sampler, uv + vec2f(-texel, -texel), ndc.z);
    vis += textureSampleCompareLevel(shadow, shadow_sampler, uv + vec2f( texel, -texel), ndc.z);
    vis += textureSampleCompareLevel(shadow, shadow_sampler, uv + vec2f(-texel,  texel), ndc.z);
    vis += textureSampleCompareLevel(shadow, shadow_sampler, uv + vec2f( texel,  texel), ndc.z);
    return vis * 0.25;
}

@fragment fn fs_inst(in: InstOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    var base = mat.albedo_rough.rgb * in.tint;
    if mat.metal_mask_pad.z > 0.5 {
        let px = textureSample(base_tex, base_samp, in.uv);
        if mat.metal_mask_pad.y > 0.0 && px.a < mat.metal_mask_pad.y {
            discard;
        }
        base *= px.rgb;
    }
    var rough = clamp(mat.albedo_rough.w, 0.045, 1.0);
    var metal = clamp(mat.metal_mask_pad.x, 0.0, 1.0);
    if mat.extra.x > 0.5 {
        let mr = textureSample(mr_tex, base_samp, in.uv);
        rough = clamp(rough * mr.g, 0.045, 1.0);
        metal = clamp(metal * mr.b, 0.0, 1.0);
    }

    let n_geo = normalize(in.world_n);
    var n = select(-n_geo, n_geo, front);
    if mat.metal_mask_pad.w > 0.5 {
        let nm = textureSample(normal_tex, base_samp, in.uv).rgb * 2.0 - 1.0;
        let t_raw = in.world_t.xyz;
        let t_orth = t_raw - n_geo * dot(n_geo, t_raw);
        let t_len = length(t_orth);
        if t_len > 1e-4 {
            let t = t_orth / t_len;
            let b = cross(n_geo, t) * sign(in.world_t.w);
            let scale = mat.extra.y;
            let n_map = normalize(t * (nm.x * scale) + b * (nm.y * scale) + n_geo * max(nm.z, 0.05));
            n = select(-n_map, n_map, front);
        }
    }

    let v = normalize(frame.eye.xyz - in.world_pos);
    let nv = clamp(dot(n, v), 0.001, 1.0);
    let f0 = mix(vec3f(0.04), base, metal);
    let diffuse = base * (1.0 - metal);

    let has_hdri = frame.env_params.x > 0.5;
    let sky_base = select(vec3f(0.16, 0.27, 0.46), frame.env_zenith.rgb * 0.52 + frame.env_horizon.rgb * 0.22, has_hdri);
    let ground = select(vec3f(0.105, 0.078, 0.056), frame.env_ground.rgb * 0.78, has_hdri);
    var hemi = mix(ground, sky_base, smoothstep(-0.25, 0.85, n.y));
    if frame.env_params.y > 0.5 {
        let uvw = clamp((in.world_pos + n * frame.gi_bounce.w * 0.72 - frame.gi_origin.xyz) * frame.gi_origin.w, vec3f(0.02), vec3f(0.98));
        hemi = mix(hemi, textureSampleLevel(gi_volume, env_sampler, uvw, 0.0).rgb, 0.55);
    }
    let has_local = frame.point_count.x > 0u;
    let hemi_contrast = select(1.0, 0.44, has_local);
    var color = diffuse * hemi * hemi_contrast;

    let refl = reflect(-v, n);
    if frame.env_params.z > 0.5 {
        let lod = clamp(rough * rough, 0.0, 1.0) * frame.env_params.w;
        let f_env = f0 + (max(vec3f(1.0 - rough), f0) - f0) * fifth(1.0 - nv);
        color += textureSampleLevel(env_map, env_sampler, equirect_uv(refl), lod).rgb * f_env * 0.55;
    }

    let l = normalize(frame.sun.xyz);
    let nl = dot(n, l);
    if nl > 0.0 {
        let lit = shadow_vis(in.world_pos, n, nl);
        let h = normalize(l + v);
        let nh = clamp(dot(n, h), 0.0, 1.0);
        let a = rough * rough;
        let a2 = a * a;
        let d = (nh * a2 - nh) * nh + 1.0;
        let ndf = a2 / (3.14159265 * d * d);
        let f = f0 + (1.0 - f0) * fifth(1.0 - clamp(dot(v, h), 0.0, 1.0));
        let lv = nl * sqrt((nv - nv * a2) * nv + a2);
        let ll = nv * sqrt((nl - nl * a2) * nl + a2);
        let smith = 0.5 / max(lv + ll, 0.00001);
        color += ((1.0 - f) * diffuse * 0.318309886 + f * ndf * smith) * frame.radiance.rgb * (nl * lit);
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
            let pl = to_l / dist_l;
            let pnl = dot(n, pl);
            if pnl > 0.0 {
                let er = frame.point_emissive[i / 4u][i % 4u];
                let fi = f32(i) * 1.9;
                let flick = select(1.0, 1.0 + 0.065 * sin(sim_time * 7.3 + fi) + 0.035 * sin(sim_time * 13.9 + fi * 1.7), er > 0.0 && sim_time > 0.0);
                let ratio = dist_l / range;
                let r4 = ratio * ratio * ratio * ratio;
                let win = clamp(1.0 - r4, 0.0, 1.0);
                let atten = (win * win) / (d2 + 0.16);
                let rad_i = ci.rgb * (ci.w * flick * atten);
                color += diffuse * 0.318309886 * rad_i * pnl;
            }
        }
    }
    return vec4f(max(color, vec3f(0.0)), 1.0);
}
