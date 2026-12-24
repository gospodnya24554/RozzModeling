// Single-pass TRUE HDR cinematic GPU post-process shared by offscreen PNG and
// live native Surface viewports:
//   1. View-space normal reconstruction (min-delta, halo-free) + XeGTAO-inspired
//      horizon-based ambient occlusion with Jimenez multi-bounce saturation.
//   2. HDR depth-gated crevice micro-contrast & SSGI-lite indirect color bounce.
//   3. HDR 12-tap Golden-Angle Bokeh Depth of Field (portraits only, firefly-safe).
//   4. Height-layered distance aerial perspective haze & twilight portrait mist.
//   5. True HDR volumetric sunlight shafts & HDR soft-knee highlight bloom (> 1.0).
//   6. Blender 4.0 AgX Punchy filmic tone mapping (executed ONCE in HDR!).
//   7. Subtle cinematic split-toning, optical CA, and gentle lens vignette.
// Input color texture is linear HDR Rgba16Float; output attachment is Rgba8UnormSrgb.
struct PostParams {
    // xy = projected sun UV, z = shaft visibility [0..1], w = reserved
    sun_info: vec4f,
    // rgb = peak-normalized sun tint, w = haze density
    sun_tint: vec4f,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;
@group(0) @binding(2) var depth_tex: /*DEPTH_TYPE*/;
@group(0) @binding(3) var<uniform> params: PostParams;
@group(0) @binding(4) var bloom_tight: texture_2d<f32>;
@group(0) @binding(5) var bloom_wide: texture_2d<f32>;

struct PostPoint {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex fn vs_post(@builtin(vertex_index) index: u32) -> PostPoint {
    let p = vec2f(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - 1.0;
    let uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return PostPoint(vec4f(p, 0.0, 1.0), uv);
}

fn luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn load_depth_raw(coord: vec2<i32>, dims_i: vec2<i32>) -> f32 {
    let c = clamp(coord, vec2<i32>(0), dims_i - vec2<i32>(1));
    return textureLoad(depth_tex, c, 0);
}

fn linear_depth(coord: vec2<i32>, dims_i: vec2<i32>) -> f32 {
    let d = load_depth_raw(coord, dims_i);
    if d <= 1e-6 {
        return -1.0;
    }
    return 0.02 / d;
}

// Reconstruct approximate view-space position (right-handed, camera looking -Z).
fn view_pos(px: vec2<i32>, dims: vec2f, dims_i: vec2<i32>, z: f32) -> vec3f {
    let uv = (vec2f(px) + 0.5) / max(dims, vec2f(1.0));
    let aspect = dims.x / max(dims.y, 1.0);
    let tan_half_fov = 0.48;
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    return vec3f(ndc_x * aspect * tan_half_fov * z, ndc_y * tan_half_fov * z, -z);
}

// Halo-free view-space surface normal via minimum-depth-delta finite differences.
fn reconstruct_normal(px: vec2<i32>, dims: vec2f, dims_i: vec2<i32>, z0: f32) -> vec3f {
    let p0 = view_pos(px, dims, dims_i, z0);
    let zl = linear_depth(px + vec2<i32>(-1, 0), dims_i);
    let zr = linear_depth(px + vec2<i32>( 1, 0), dims_i);
    let zu = linear_depth(px + vec2<i32>(0, -1), dims_i);
    let zd = linear_depth(px + vec2<i32>(0,  1), dims_i);

    let dx_l = select(1e9, abs(z0 - zl), zl > 0.0);
    let dx_r = select(1e9, abs(z0 - zr), zr > 0.0);
    let dpdx = select(
        view_pos(px + vec2<i32>(1, 0), dims, dims_i, zr) - p0,
        p0 - view_pos(px + vec2<i32>(-1, 0), dims, dims_i, zl),
        dx_l < dx_r,
    );

    let dy_u = select(1e9, abs(z0 - zu), zu > 0.0);
    let dy_d = select(1e9, abs(z0 - zd), zd > 0.0);
    let dpdy = select(
        p0 - view_pos(px + vec2<i32>(0, 1), dims, dims_i, zd),
        view_pos(px + vec2<i32>(0, -1), dims, dims_i, zu) - p0,
        dy_u < dy_d,
    );

    let raw_n = cross(dpdx, dpdy);
    let len2 = dot(raw_n, raw_n);
    if len2 < 1e-18 {
        return vec3f(0.0, 0.0, 1.0);
    }
    var n = raw_n * inverseSqrt(len2);
    if n.z < 0.0 {
        n = -n;
    }
    return n;
}

const GTAO_DIRS = array<vec2f, 8>(
    vec2f( 1.000,  0.000),
    vec2f( 0.707,  0.707),
    vec2f( 0.000,  1.000),
    vec2f(-0.707,  0.707),
    vec2f(-1.000,  0.000),
    vec2f(-0.707, -0.707),
    vec2f( 0.000, -1.000),
    vec2f( 0.707, -0.707),
);

// Jorge Jimenez (CoD: AW) Interleaved Gradient Noise: spatially optimal
// high-frequency blue-noise-like pattern that eliminates banding in AO/DOF/bloom.
fn ign(px: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
}

fn rot2(v: vec2f, angle: f32) -> vec2f {
    let s = sin(angle);
    let c = cos(angle);
    return vec2f(v.x * c - v.y * s, v.x * s + v.y * c);
}

// XeGTAO-inspired horizon-based ambient occlusion: integrates cosine-weighted
// hemisphere visibility against the reconstructed view-space surface normal,
// rotated per-pixel with IGN for smooth banding-free contact & crevice shading.
fn gtao_visibility(px: vec2<i32>, dims: vec2f, dims_i: vec2<i32>, z0: f32) -> f32 {
    if z0 < 0.0 || z0 >= 86.0 {
        return 1.0;
    }
    let p0 = view_pos(px, dims, dims_i, z0);
    let n = reconstruct_normal(px, dims, dims_i, z0);
    let world_radius = clamp(z0 * 0.16, 0.048, 0.85);
    let res_scale = clamp(dims.y * (1.0 / 720.0), 0.5, 6.0);
    let radius_px = clamp(28.0 / max(z0, 0.35), 5.0, 26.0) * res_scale;
    let jitter = ign(vec2f(px)) * 0.78539816; // pi/4 sector rotation
    let bias_cos = 0.045;
    var occ = 0.0;
    var tight_occ = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let dir = rot2(GTAO_DIRS[i], jitter);
        var max_h = 0.0;
        var near_h = 0.0;
        for (var s = 1u; s <= 3u; s++) {
            let frac = select(select(0.18, 0.50, s == 2u), 1.0, s == 3u);
            let ofs = vec2<i32>(round(dir * (radius_px * frac)));
            let spx = px + ofs;
            let zs = linear_depth(spx, dims_i);
            if zs > 0.0 {
                let ps = view_pos(spx, dims, dims_i, zs);
                let delta = ps - p0;
                let dist = length(delta);
                if dist > 1e-4 && dist < world_radius * 2.2 {
                    let horizon = dot(delta / dist, n) - bias_cos;
                    let falloff = 1.0 - smoothstep(world_radius * 0.60, world_radius * 2.2, dist);
                    let h = clamp(horizon, 0.0, 1.0) * falloff;
                    max_h = max(max_h, h);
                    if s == 1u {
                        near_h = h;
                    }
                }
            }
        }
        occ += max_h;
        tight_occ += near_h;
    }
    let dist_fade = 1.0 - smoothstep(30.0, 86.0, z0);
    let wide_vis = 1.0 - (occ * (1.0 / 8.0)) * (1.62 * dist_fade);
    // Rich micro-contact occlusion locks boots, plinths, lanterns, ferns, and boulders to stone.
    let contact_vis = 1.0 - (tight_occ * (1.0 / 8.0)) * (1.52 * dist_fade);
    return clamp(min(wide_vis, wide_vis * contact_vis + 0.02), 0.10, 1.0);
}

// Crisp short-range screen-space contact shadow (8 micro-steps toward the key light).
fn contact_shadow(uv: vec2f, px: vec2<i32>, dims: vec2f, dims_i: vec2<i32>, z0: f32) -> f32 {
    if z0 <= 0.0 || z0 > 24.0 || params.sun_info.z <= 0.001 {
        return 1.0;
    }
    let to_sun = params.sun_info.xy - uv;
    let d_len = length(to_sun);
    if d_len < 0.01 {
        return 1.0;
    }
    let dir = to_sun / d_len;
    let texel = 1.0 / max(dims, vec2f(1.0));
    let thickness = clamp(z0 * 0.045, 0.018, 0.22);
    var shadow = 0.0;
    let res_scale = clamp(dims.y * (1.0 / 720.0), 0.5, 6.0);
    for (var i = 1u; i <= 6u; i++) {
        let step_px = f32(i) * 1.9 * res_scale;
        let suv = uv + dir * (texel * step_px);
        if suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0 {
            break;
        }
        let spx = vec2<i32>(suv * dims);
        let zs = linear_depth(spx, dims_i);
        if zs > 0.0 {
            let dz = z0 - zs;
            if dz > 0.004 && dz < thickness {
                shadow = max(shadow, (1.0 - f32(i) / 7.0) * smoothstep(0.004, 0.016, dz));
            }
        }
    }
    let fade = 1.0 - smoothstep(10.0, 24.0, z0);
    return 1.0 - clamp(shadow * 0.42 * fade, 0.0, 0.42);
}

// Lightweight 16-tap IGN-jittered screen-space radial scattering toward the projected sun.
fn sun_shafts(uv: vec2f, dims: vec2f, dims_i: vec2<i32>, jitter: f32) -> vec3f {
    let vis = params.sun_info.z;
    if vis <= 0.001 {
        return vec3f(0.0);
    }
    let sun_uv = params.sun_info.xy;
    let to_sun = sun_uv - uv;
    let dist = length(to_sun);
    let angular = exp(-dist * 2.05);
    if angular < 0.01 {
        return vec3f(0.0);
    }
    let step_uv = (to_sun / 16.0) * min(0.88, 0.48 / max(dist, 0.45));
    var cur = uv + step_uv * jitter;
    var accum = 0.0;
    var decay = 1.0;
    for (var i = 0u; i < 16u; i++) {
        cur += step_uv;
        if cur.x >= 0.0 && cur.x <= 1.0 && cur.y >= 0.0 && cur.y <= 1.0 {
            let c = vec2<i32>(cur * dims);
            let is_sky = select(0.0, 1.0, load_depth_raw(c, dims_i) <= 1e-6);
            accum += is_sky * decay;
        }
        decay *= 0.90;
    }
    let energy = (accum / 9.2) * angular * vis * 0.28;
    return params.sun_tint.rgb * energy;
}

// True HDR soft-knee bloom prefilter threshold.
fn bloom_tap(c: vec3f) -> vec3f {
    let clamped = min(c, vec3f(6.0));
    let y = luma(clamped);
    let threshold = 1.04;
    let knee = 0.42;
    let soft = clamp((y - threshold + knee) / (2.0 * knee), 0.0, 1.0);
    let contrib = max(y - threshold, 0.0) + soft * soft * knee * 0.5;
    return clamped * (contrib / max(y, 0.0001));
}

const GI_DIRS = array<vec2f, 6>(
    vec2f( 1.000,  0.000),
    vec2f(-1.000,  0.000),
    vec2f( 0.000,  1.000),
    vec2f( 0.000, -1.000),
    vec2f( 0.707,  0.707),
    vec2f(-0.707, -0.707),
);

// Lightweight screen-space indirect color bounce (SSGI-lite) in true linear HDR.
// Clamps sample radiance to diffuse bounce range (<= 1.15) and tightens depth
// gate so bright specular metal rims NEVER stamp ghost outlines onto walls/tables!
fn ssgi_bounce(uv: vec2f, px: vec2<i32>, dims: vec2f, dims_i: vec2<i32>, z0: f32) -> vec3f {
    if z0 <= 0.0 || z0 > 32.0 {
        return vec3f(0.0);
    }
    let res_scale = clamp(dims.y * (1.0 / 720.0), 0.5, 6.0);
    let rad_px = clamp(24.0 / max(z0, 0.8), 6.0, 20.0) * res_scale;
    let max_dz = clamp(z0 * 0.14, 0.08, 0.26);
    var acc = vec3f(0.0);
    var wsum = 0.0;
    for (var i = 0u; i < 6u; i++) {
        let ofs_px = GI_DIRS[i] * rad_px;
        let sample_uv = clamp(uv + ofs_px / dims, vec2f(0.0), vec2f(1.0));
        let zs = linear_depth(px + vec2<i32>(round(ofs_px)), dims_i);
        if zs > 0.0 {
            let dz = abs(z0 - zs);
            let w = 1.0 - smoothstep(max_dz * 0.25, max_dz, dz);
            if w > 0.01 {
                let raw = textureSampleLevel(src_tex, src_samp, sample_uv, 0.0).rgb;
                let c = min(raw, vec3f(1.15));
                acc += c * w;
                wsum += w;
            }
        }
    }
    if wsum <= 0.01 {
        return vec3f(0.0);
    }
    return (acc / wsum) * (1.0 - smoothstep(14.0, 32.0, z0)) * 0.065;
}

// Jimenez et al. (XeGTAO) multi-bounce AO approximation: keeps shadowed crevices
// warmly saturated in the surface albedo instead of crushing them to dirty gray.
fn gtao_multi_bounce(ao: f32, albedo: vec3f) -> vec3f {
    let a = 2.0404 * albedo - 0.3324;
    let b = -4.7951 * albedo + 0.6417;
    let c = 2.7552 * albedo + 0.6903;
    return max(vec3f(ao), ((vec3f(ao) * a + b) * vec3f(ao) + c) * vec3f(ao));
}

// Blender 4.0 AgX Punchy filmic tone mapper executed ONCE in linear HDR.
fn agx_curve(x: vec3f) -> vec3f {
    let x2 = x * x;
    let x4 = x2 * x2;
    return clamp(
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232,
        vec3f(0.0),
        vec3f(1.0),
    );
}

fn agx_punchy(x: vec3f) -> vec3f {
    let agx_in = mat3x3<f32>(
        vec3f(0.84247906, 0.04232824, 0.04237565),
        vec3f(0.07843360, 0.87846865, 0.07843360),
        vec3f(0.07922375, 0.07916613, 0.87914297),
    );
    let agx_out = mat3x3<f32>(
        vec3f(1.19687901, -0.05289685, -0.05297164),
        vec3f(-0.09802088, 1.15190313, -0.09804345),
        vec3f(-0.09902974, -0.09903056, 1.15193582),
    );
    let worked = max(agx_in * max(x * 0.80, vec3f(0.0)), vec3f(1e-6));
    let logged = clamp((log2(worked) - (-12.47393)) / (4.026069 - (-12.47393)), vec3f(0.0), vec3f(1.0));
    var mapped = agx_out * agx_curve(logged);
    // Cinema AgX Punchy look: velvety rich shadows, creamy highlight rolloff, vibrant warm/cool contrast.
    mapped = pow(max(mapped, vec3f(0.0)), vec3f(1.64));
    let y = luma(mapped);
    mapped = max(vec3f(y) + (mapped - vec3f(y)) * 1.42, vec3f(0.0));
    return saturate(mapped);
}

@fragment fn fs_post(in: PostPoint) -> @location(0) vec4f {
    let dims_u = textureDimensions(src_tex);
    let dims = vec2f(dims_u);
    let dims_i = vec2<i32>(dims_u);
    let px = vec2<i32>(in.clip.xy);
    let texel = 1.0 / max(dims, vec2f(1.0));
    var center = max(textureSampleLevel(src_tex, src_samp, in.uv, 0.0).rgb, vec3f(0.0));

    // Edge-only sharpness-preserving FXAA-lite in linear HDR (eliminates jagged
    // hair bangs, thin brass wires & distant stone edges at 1080p/4K/8K with 0 blur on flats!).
    let cn = max(textureSampleLevel(src_tex, src_samp, clamp(in.uv + vec2f(0.0, -texel.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let cs_aa = max(textureSampleLevel(src_tex, src_samp, clamp(in.uv + vec2f(0.0,  texel.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let cw = max(textureSampleLevel(src_tex, src_samp, clamp(in.uv + vec2f(-texel.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let ce = max(textureSampleLevel(src_tex, src_samp, clamp(in.uv + vec2f( texel.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let lc = luma(center);
    let ln = luma(cn); let ls = luma(cs_aa); let lw = luma(cw); let le = luma(ce);
    let lmax = max(lc, max(max(ln, ls), max(lw, le)));
    let lmin = min(lc, min(min(ln, ls), min(lw, le)));
    let lrange = lmax - lmin;
    if lrange > max(0.055, lmax * 0.14) {
        let dir_h = abs((ln + ls) - 2.0 * lc);
        let dir_v = abs((lw + le) - 2.0 * lc);
        let edge_avg = select((cn + cs_aa) * 0.5, (cw + ce) * 0.5, dir_h > dir_v);
        let edge_blend = clamp((lrange - 0.055) / max(lmax, 0.15), 0.0, 0.52) * 0.65;
        center = mix(center, edge_avg, edge_blend);
    } else {
        // FidelityFX CAS-lite (Contrast Adaptive Sharpening) on non-edge detail:
        // crisp masonry pores, hair strands, eyelashes & brass filigree with zero ringing!
        let mn = min(center, min(min(cn, cs_aa), min(cw, ce)));
        let mx = max(center, max(max(cn, cs_aa), max(cw, ce)));
        let amp = sqrt(clamp(min(mn, vec3f(2.0) - mx) / max(mx, vec3f(1e-4)), vec3f(0.0), vec3f(1.0)));
        let w_cas = amp * (-0.115);
        let num = (cn + cs_aa + cw + ce) * w_cas + center;
        let den = max(vec3f(1.0) + 4.0 * w_cas, vec3f(1e-4));
        center = max(num / den, vec3f(0.0));
    }

    let noise = ign(vec2f(px));
    let z0 = linear_depth(px, dims_i);
    var color = center;

    // 1. Film-grade 16-tap Vogel Spiral Golden-Angle Bokeh DOF (IGN-rotated,
    //    Karis anti-firefly weighted) for close-up portraits & studio lookdev.
    let z_focus = linear_depth(dims_i / 2, dims_i);
    var coc = 0.0;
    if z_focus > 0.30 && z_focus < 2.35 {
        let dz = select(4.5, abs(z0 - z_focus), z0 > 0.0);
        let blur_range = select(0.42, 1.15, z0 > z_focus || z0 <= 0.0);
        coc = clamp((dz - 0.32) / blur_range, 0.0, 1.0);
        if z0 > 0.0 && z0 < z_focus + 0.32 {
            coc *= smoothstep(0.18, 0.45, abs(z0 - z_focus));
        }
        if coc > 0.03 {
            let res_scale = clamp(dims.y * (1.0 / 720.0), 0.5, 6.0);
            let dof_r = texel * (coc * 9.0 * res_scale);
            let spin = noise * 6.2831853;
            let c_clamped = min(center, vec3f(6.0));
            let c_w = 1.0 / (1.0 + luma(c_clamped) * 0.35);
            var b_acc = c_clamped * c_w;
            var b_w = c_w;
            for (var i = 0u; i < 16u; i++) {
                let rad = sqrt((f32(i) + 0.5) * (1.0 / 16.0));
                let ang = f32(i) * 2.3999632 + spin;
                let offset = vec2f(cos(ang), sin(ang)) * rad;
                let s_uv = clamp(in.uv + offset * dof_r, vec2f(0.0), vec2f(1.0));
                let s_px = vec2<i32>(s_uv * dims);
                let zs = linear_depth(s_px, dims_i);
                // Keep silhouettes razor-sharp: never bleed sky into solid geometry
                // or foreground sharp subjects into distant background pixels.
                let is_sky_tap = (z0 <= 0.0) && (zs <= 0.0);
                let is_bg_tap = (z0 > z_focus) && (zs > z_focus + 0.28);
                let is_fg_tap = (z0 > 0.0 && z0 < z_focus) && (zs > 0.0 && zs < z_focus - 0.25);
                if is_sky_tap || is_bg_tap || is_fg_tap {
                    let sc = min(textureSampleLevel(src_tex, src_samp, s_uv, 0.0).rgb, vec3f(6.0));
                    let kw = 1.0 / (1.0 + luma(sc) * 0.35);
                    b_acc += sc * kw;
                    b_w += kw;
                }
            }
            color = b_acc / max(b_w, 1e-4);
        }
    }

    // 2. Seamless Multi-scale XeGTAO + Contact Shadows + Micro-contrast + SSGI-lite.
    //    Uses smooth fade across DOF transition — zero hard horizontal bands on tables/floors!
    if z0 > 0.0 {
        let ao_w = 1.0 - smoothstep(0.18, 0.85, coc);
        if ao_w > 0.002 {
            let ao = gtao_visibility(px, dims, dims_i, z0);
            let cs = contact_shadow(in.uv, px, dims, dims_i, z0);
            let zn = linear_depth(px + vec2<i32>(0, -1), dims_i);
            let zs = linear_depth(px + vec2<i32>(0,  1), dims_i);
            let zw = linear_depth(px + vec2<i32>(-1, 0), dims_i);
            let ze = linear_depth(px + vec2<i32>( 1, 0), dims_i);
            var detail_weight = 0.0;
            if zn > 0.0 && zs > 0.0 && zw > 0.0 && ze > 0.0 {
                let max_dz = max(max(abs(z0 - zn), abs(z0 - zs)), max(abs(z0 - zw), abs(z0 - ze)));
                detail_weight = (1.0 - smoothstep(z0 * 0.015, z0 * 0.045, max_dz)) * ao_w;
            }
            var shaded = color;
            if detail_weight > 0.001 {
                let n = textureSampleLevel(src_tex, src_samp, in.uv + vec2f(0.0, -texel.y), 0.0).rgb;
                let s = textureSampleLevel(src_tex, src_samp, in.uv + vec2f(0.0,  texel.y), 0.0).rgb;
                let w = textureSampleLevel(src_tex, src_samp, in.uv + vec2f(-texel.x, 0.0), 0.0).rgb;
                let e = textureSampleLevel(src_tex, src_samp, in.uv + vec2f( texel.x, 0.0), 0.0).rgb;
                let local_avg = (n + s + w + e) * 0.25;
                let detail = clamp(center - local_avg, vec3f(-0.08), vec3f(0.08));
                shaded = max(shaded + detail * (0.36 * detail_weight), vec3f(0.0));
            }
            let albedo_est = clamp(center / (vec3f(1.0) + center), vec3f(0.04), vec3f(0.95));
            let ao_col = gtao_multi_bounce(ao, albedo_est) * cs;
            let ao_shaded = shaded * mix(vec3f(1.0), ao_col, ao_w) + ssgi_bounce(in.uv, px, dims, dims_i, z0) * ao_w;
            color = ao_shaded;
        }
    }

    // 3. Height-layered distance aerial perspective haze & twilight portrait mist.
    if z0 > 1.8 && z_focus > 0.30 && z_focus < 2.35 {
        let mist = clamp(smoothstep(2.0, 4.2, z0) * 0.34, 0.0, 0.38);
        let mist_col = mix(vec3f(0.14, 0.17, 0.24), params.sun_tint.rgb * 0.38, clamp(0.18 + 0.22 * params.sun_info.z, 0.0, 0.42));
        color = mix(color, mist_col, mist);
    } else if z0 > 18.0 {
        let height_bias = mix(1.0, 0.52, smoothstep(0.18, 0.72, 1.0 - in.uv.y));
        let haze_amt = (1.0 - exp(-(z0 - 18.0) * params.sun_tint.w)) * 0.40 * height_bias;
        let haze_col = mix(vec3f(0.42, 0.56, 0.74), params.sun_tint.rgb * 0.72, clamp(0.28 + 0.34 * params.sun_info.z, 0.0, 0.65));
        color = mix(color, haze_col, clamp(haze_amt, 0.0, 0.44));
    }

    // 4. True 2-level separable Gaussian HDR bloom + silky Kodak filmic halation.
    //    Zero discrete rings, zero duplicate ghost silhouettes, zero IGN stipple!
    let bt = textureSampleLevel(bloom_tight, src_samp, in.uv, 0.0).rgb;
    let bw = textureSampleLevel(bloom_wide, src_samp, in.uv, 0.0).rgb;
    let halation = min(bw * vec3f(1.0, 0.42, 0.18) * 0.22, vec3f(0.14));
    color += bt * 0.24 + bw * 0.16 + halation;

    // 5. True HDR screen-space volumetric sun shafts (16-tap IGN-jittered god rays).
    color += sun_shafts(in.uv, dims, dims_i, noise);

    // 6. Subtle optical lens lateral chromatic dispersion near frame corners (~0.28 px).
    let centered = in.uv * 2.0 - 1.0;
    let r2 = dot(centered, centered);
    if r2 > 0.28 {
        let ca_dir = centered * (texel * 0.28 * (r2 - 0.28));
        let cr = textureSampleLevel(src_tex, src_samp, clamp(in.uv + ca_dir, vec2f(0.0), vec2f(1.0)), 0.0).r;
        let cb = textureSampleLevel(src_tex, src_samp, clamp(in.uv - ca_dir, vec2f(0.0), vec2f(1.0)), 0.0).b;
        let ca_w = clamp((r2 - 0.28) * 0.10, 0.0, 0.10);
        color = vec3f(mix(color.r, cr, ca_w), color.g, mix(color.b, cb, ca_w));
    }

    // 7. Single Blender 4.0 AgX Punchy filmic tone map from linear HDR -> display linear
    //    with photographic EV exposure multiplier (params.sun_info.w, default 1.0).
    let exposure = select(params.sun_info.w, 1.0, params.sun_info.w <= 0.0);
    color = agx_punchy(color * exposure);

    // 8. Photographic cool-shadow / warm-highlight split tone, vignette, and 35mm anti-banding dither.
    let y_post = luma(color);
    let shadow_mask = 1.0 - smoothstep(0.06, 0.42, y_post);
    let high_mask = smoothstep(0.48, 0.90, y_post);
    let graded = color * mix(vec3f(1.0), vec3f(0.955, 0.985, 1.045), shadow_mask)
        * mix(vec3f(1.0), vec3f(1.036, 1.008, 0.962), high_mask);
    color = mix(color, graded, 0.86);
    color *= 1.0 - 0.14 * clamp(r2 * 0.5, 0.0, 1.0);
    // Ultra-subtle film grain (eliminates 8-bit sky/studio gradient banding).
    color += vec3f((noise - 0.5) * 0.008);

    return vec4f(clamp(color, vec3f(0.0), vec3f(1.0)), 1.0);
}
