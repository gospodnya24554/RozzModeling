// Real-time depth-reprojected ping-pong TAA with 3x3 YCoCg variance clamp
// (Karis / Playdead / UE5 style) for smooth jitter-free interactive window frames.
struct TaaParams {
    inv_curr_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    // x = has_history (0/1), y = base_alpha (e.g. 0.14), z = inv_w, w = inv_h
    info: vec4f,
}

@group(0) @binding(0) var curr_hdr: texture_2d<f32>;
@group(0) @binding(1) var prev_hdr: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var<uniform> params: TaaParams;

struct TaaOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex fn vs_taa(@builtin(vertex_index) index: u32) -> TaaOut {
    let p = vec2f(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - 1.0;
    let uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return TaaOut(vec4f(p, 0.0, 1.0), uv);
}

fn rgb_to_ycocg(c: vec3f) -> vec3f {
    let y = dot(c, vec3f(0.25, 0.50, 0.25));
    let co = dot(c, vec3f(0.50, 0.00, -0.50));
    let cg = dot(c, vec3f(-0.25, 0.50, -0.25));
    return vec3f(y, co, cg);
}

fn ycocg_to_rgb(c: vec3f) -> vec3f {
    let t = c.x - c.z;
    return max(vec3f(t + c.y, c.x + c.z, t - c.y), vec3f(0.0));
}

@fragment fn fs_taa(in: TaaOut) -> @location(0) vec4f {
    let dims = vec2<i32>(textureDimensions(curr_hdr));
    let px = vec2<i32>(clamp(in.clip.xy, vec2f(0.0), vec2f(dims) - vec2f(1.0)));
    let curr = max(textureLoad(curr_hdr, px, 0).rgb, vec3f(0.0));

    if params.info.x < 0.5 {
        return vec4f(curr, 1.0);
    }

    // Reconstruct world point from reversed-Z hardware depth & reproject into previous frame
    let d = textureLoad(depth_tex, px, 0);
    let ndc = vec2f(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let w_h = params.inv_curr_vp * vec4f(ndc, d, 1.0);
    let world_p = w_h.xyz / max(abs(w_h.w), 1e-6);
    let prev_c = params.prev_vp * vec4f(world_p, 1.0);
    let prev_ndc = prev_c.xy / max(prev_c.w, 1e-6);
    let prev_uv = vec2f(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);

    if prev_c.w <= 0.0 || prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 {
        return vec4f(curr, 1.0);
    }

    // 3x3 YCoCg variance AABB clamp prevents ghosting/smearing on moving hair & camera!
    var m1 = vec3f(0.0);
    var m2 = vec3f(0.0);
    for (var oy = -1; oy <= 1; oy++) {
        for (var ox = -1; ox <= 1; ox++) {
            let np = clamp(px + vec2<i32>(ox, oy), vec2<i32>(0), dims - vec2<i32>(1));
            let s = rgb_to_ycocg(max(textureLoad(curr_hdr, np, 0).rgb, vec3f(0.0)));
            m1 += s;
            m2 += s * s;
        }
    }
    let mean = m1 / 9.0;
    let stddev = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));
    let box_lo = mean - stddev * 1.15;
    let box_hi = mean + stddev * 1.15;

    let hist_raw = max(textureSampleLevel(prev_hdr, lin_samp, prev_uv, 0.0).rgb, vec3f(0.0));
    let hist_clamped = ycocg_to_rgb(clamp(rgb_to_ycocg(hist_raw), box_lo, box_hi));

    // Reduce history weight cleanly under fast camera motion
    let vel_px = length((prev_uv - in.uv) / max(params.info.zw, vec2f(1e-6)));
    let alpha = clamp(params.info.y + vel_px * 0.035, params.info.y, 0.65);
    let blended = mix(hist_clamped, curr, alpha);
    return vec4f(blended, 1.0);
}
