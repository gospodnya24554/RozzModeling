// World and lighting calculations are linear. The sRGB color attachment performs
// the final transfer function once, after tone mapping.
struct MediumBinding {
    lo_ext: vec4f,
    hi_radius: vec4f,
    color_weight: vec4f,
    vertices: vec4u,
}
struct Media {
    fog_lo_ext: vec4f,
    fog_hi: vec4f,
    fog_color: vec4f,
    count: vec4u,
    bindings: array<MediumBinding,8>,
}
struct Frame {
    camera_clip: mat4x4<f32>,
    light_clip: mat4x4<f32>,
    eye: vec4f,
    sun: vec4f,       // xyz points towards the light; w = shadow texel in world units
    radiance: vec4f,
    forward: vec4f,
    right: vec4f,     // scaled by half the near-plane span at unit distance
    up: vec4f,
    shadow_u: vec4f,  // xyz = light-space right texel; w = depth range in meters
    shadow_v: vec4f,  // xyz = light-space down texel; w = tan(emitter half-angle)
    env_zenith: vec4f,
    env_horizon: vec4f,
    env_ground: vec4f,
    gi_bounce: vec4f,
    gi_origin: vec4f,  // xyz = min - batch.center, w = 1.0 / max_span
    env_params: vec4f, // x = has_env_hdri, y = gi_mode (0/1/2), z = has_env_tex, w = env_max_mip
    media: Media,
    point_pos_rad: array<vec4f, 16>,
    point_col_int: array<vec4f, 16>,
    point_emissive: array<vec4f, 4>,
    point_count: vec4u,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var shadow: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var blocker_depth: texture_2d<f32>;
@group(0) @binding(4) var env_map: texture_2d<f32>;
@group(0) @binding(5) var env_sampler: sampler;
@group(0) @binding(6) var gi_volume: texture_3d<f32>;
@group(0) @binding(7) var gi_surface_cache: texture_3d<f32>;
// Mapped camera pipelines and alpha-mask sunlight pipelines share this
// exact nearest/repeat image view. Only MASK reads the per-draw byte cutoff.
@group(1) @binding(0) var base_color_map: texture_2d<f32>;
@group(1) @binding(1) var base_color_sampler: sampler;
@group(2) @binding(0) var<uniform> mask_cutoff: vec4u;

fn keeps_alpha(alpha: f32) -> bool {
    return u32(round(saturate(alpha) * 255.0)) >= mask_cutoff.x;
}

const horizon = vec3f(0.64, 0.84, 1.04);

// Fast 2-octave value noise for crisp sky clouds & organic horizon variation (0 VRAM).
fn sky_hash2(p: vec2f) -> f32 {
    var q = fract(p * vec2f(0.1031, 0.1030));
    q += dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}

fn sky_noise2(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = sky_hash2(i);
    let b = sky_hash2(i + vec2f(1.0, 0.0));
    let c = sky_hash2(i + vec2f(0.0, 1.0));
    let d = sky_hash2(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn sky_clouds(ray: vec3f, sun_tint: vec3f, mu: f32) -> vec3f {
    let elev = ray.y;
    if elev <= 0.03 {
        return vec3f(0.0);
    }
    let uv = (ray.xz / (elev + 0.18)) * 1.15 + vec2f(0.35, -0.22);
    let n0 = sky_noise2(uv);
    let n1 = sky_noise2(uv * 2.15 + vec2f(4.7, 9.2));
    let n2 = sky_noise2(uv * 4.60 + vec2f(-3.1, 6.4));
    let density = smoothstep(0.46, 0.80, n0 * 0.56 + n1 * 0.30 + n2 * 0.14);
    let horizon_fade = smoothstep(0.03, 0.24, elev) * (1.0 - smoothstep(0.88, 1.0, elev) * 0.25);
    // Silver lining near sun + cool sky ambient on shadow undersides.
    let silver = pow(mu, 8.0) * 0.55 + pow(mu, 32.0) * 0.85;
    let lit_col = mix(vec3f(0.92, 0.94, 0.98), sun_tint * 1.25, clamp(0.35 + silver * 0.45, 0.0, 1.0));
    let shade_col = vec3f(0.44, 0.56, 0.74);
    let cloud_col = mix(shade_col, lit_col, clamp(0.58 + (n0 - 0.5) * 0.35 + silver * 0.4, 0.0, 1.0));
    return cloud_col * (density * horizon_fade * 0.62);
}

fn equirect_uv(dir: vec3f) -> vec2f {
    let d = normalize(dir);
    let phi = atan2(d.z, d.x);
    let theta = acos(clamp(d.y, -1.0, 1.0));
    return vec2f(phi * 0.15915494 + 0.5, theta * 0.31830989);
}

fn sample_env_hdri(dir: vec3f, rough: f32) -> vec3f {
    let lod = clamp(rough * rough, 0.0, 1.0) * frame.env_params.w;
    return textureSampleLevel(env_map, env_sampler, equirect_uv(dir), lod).rgb;
}

fn sky(ray: vec3f) -> vec3f {
    if (frame.env_params.z > 0.5) {
        return sample_env_hdri(ray, 0.0);
    }
    let has_hdri = frame.env_params.x > 0.5;
    let active_horizon = select(horizon, frame.env_horizon.rgb, has_hdri);
    let active_zenith = select(vec3f(0.068, 0.24, 0.66), frame.env_zenith.rgb, has_hdri);
    let active_ground = select(vec3f(0.042, 0.095, 0.135), frame.env_ground.rgb, has_hdri);
    let far_color = select(active_ground, active_zenith, ray.y >= 0.0);
    let grad = mix(active_horizon, far_color, pow(min(abs(ray.y), 1.0), 0.58));
    // Multi-lobe outdoor/studio HDR IBL: Mie solar corona, cool opposing sky
    // softbox, warm horizon scatter band, and soft cloud reflection bounce (0 VRAM).
    let mu = max(dot(ray, frame.sun.xyz), 0.0);
    let mie = pow(mu, 10.0) * 0.26 + pow(mu, 128.0) * 0.90 + pow(mu, 512.0) * 1.45;
    let rim_dir = normalize(vec3f(-frame.sun.x, 0.38, -frame.sun.z));
    let rim_softbox = pow(max(dot(ray, rim_dir), 0.0), 8.0) * 0.34;
    let horizon_band = exp(-abs(ray.y - 0.04) * 11.0) * 0.24;
    let sun_tint = frame.radiance.rgb / max(max(frame.radiance.r, frame.radiance.g), max(frame.radiance.b, 0.001));
    let above = smoothstep(-0.08, 0.06, ray.y);
    let ground_bounce = select(vec3f(0.16, 0.12, 0.085), frame.env_ground.rgb * 1.25, has_hdri) * smoothstep(0.06, -0.35, ray.y);
    return grad
        + sun_tint * (mie * above)
        + vec3f(0.70, 0.84, 1.02) * (rim_softbox * above)
        + mix(active_horizon, vec3f(0.70, 0.86, 1.02), 0.32) * horizon_band
        + ground_bounce;
}

fn sky_background(ray: vec3f) -> vec3f {
    // Softly blend slightly downward sky rays past finite floor/ground edges into
    // smooth atmospheric horizon mist instead of clamping one equirectangular row
    // into stretched vertical stripes.
    let base = sky(ray);
    let mist_w = 1.0 - smoothstep(-0.04, 0.08, ray.y);
    let horizon_col = select(horizon, frame.env_horizon.rgb, frame.env_params.x > 0.5);
    let blended = mix(base, horizon_col * 0.92, mist_w * 0.94);
    let bg_ray = normalize(vec3f(ray.x, max(ray.y, 0.001), ray.z));
    let mu = max(dot(bg_ray, frame.sun.xyz), 0.0);
    let angular = max(frame.shadow_v.w, 0.006);
    let disc = smoothstep(cos(angular * 1.4), cos(angular * 0.6), dot(bg_ray, frame.sun.xyz));
    let sun_tint = frame.radiance.rgb / max(max(frame.radiance.r, frame.radiance.g), max(frame.radiance.b, 0.001));
    let above = smoothstep(-0.04, 0.04, ray.y);
    let clouds = sky_clouds(bg_ray, sun_tint, mu);
    // Keep crisp sun disc gently glowing through wispy clouds over both HDRI and analytical skies.
    let cloud_mix = select(0.72, 0.50, frame.env_params.z > 0.5);
    return mix(blended, blended * 0.55 + clouds, clamp(length(clouds) * 0.90, 0.0, cloud_mix) * above)
        + sun_tint * (disc * select(2.6, 1.4, frame.env_params.z > 0.5) * above);
}

// Karis / UE4 analytical split-sum BRDF lookup (scale A, bias B for F0*A + B).
fn env_brdf_approx(rough: f32, nv: f32) -> vec2f {
    let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return vec2f(-1.04, 1.04) * a004 + r.zw;
}

// Warm sun-side sky bounce vs cool shadow-side fill and richer ground bounce,
// optionally driven by a loaded Radiance `.hdr` environment and 3D Radiance Cascades GI.
fn sample_gi_3d(pos: vec3f, n: vec3f) -> vec3f {
    let step_off = n * (frame.gi_bounce.w * 0.72);
    let uvw = clamp((pos + step_off - frame.gi_origin.xyz) * frame.gi_origin.w, vec3f(0.02), vec3f(0.98));
    return textureSampleLevel(gi_volume, env_sampler, uvw, 0.0).rgb;
}

// UE5 Lumen-lite 3D Surface Cache reflection ray-march (works off-screen, 0 RT cores):
// marches along `refl` through the hardware-trilinear `gi_surface_cache` voxel volume
// so glossy metals, ceramics, and wet surfaces reflect actual colored walls & nearby geometry.
fn trace_lumen_reflection(pos: vec3f, n: vec3f, refl: vec3f, rough: f32, fallback: vec3f) -> vec3f {
    let step_m = frame.gi_bounce.w * 0.78;
    // Offset comfortably beyond the hero's own voxel shell so curved marble/metal
    // scans never self-intersect into hard grey-vs-HDRI blotches.
    let origin = pos + n * (frame.gi_bounce.w * 2.15);
    var accum = vec3f(0.0);
    var alpha = 0.0;
    for (var i = 2u; i <= 24u; i++) {
        let p = origin + refl * (f32(i) * step_m);
        let uvw = (p - frame.gi_origin.xyz) * frame.gi_origin.w;
        if (any(uvw < vec3f(0.01)) || any(uvw > vec3f(0.99))) {
            break;
        }
        let s = textureSampleLevel(gi_surface_cache, env_sampler, uvw, 0.0);
        if (s.a > 0.08) {
            // Un-premultiply trilinear alpha with a smooth density ramp (zero hard voxel steps).
            let surf_col = s.rgb / max(s.a, 0.10);
            let hit_w = smoothstep(0.08, 0.48, s.a) * (1.0 - alpha);
            accum += surf_col * hit_w;
            alpha += hit_w;
            if (alpha > 0.94) {
                break;
            }
        }
    }
    let trace_col = accum + fallback * (1.0 - alpha);
    let indirect_col = mix(fallback, sample_gi_3d(origin + refl * (frame.gi_bounce.w * 2.6), refl) * 1.12, 0.50);
    // Smooth metals/ceramics see solid Lumen surface-cache reflections; satin/rough soften smoothly to 3D GI.
    return mix(trace_col, indirect_col, smoothstep(0.16, 0.58, rough));
}

// True 3D voxel-ray-marched local shadow for point lights using the already-resident
// `gi_surface_cache` volume (0 extra shadow passes, 0 extra VRAM!). Prevents lanterns
// and lamps from bleeding light straight through stone walls, plinths, and columns.
fn trace_point_shadow(pos: vec3f, n: vec3f, light_pos: vec3f) -> f32 {
    let voxel = frame.gi_bounce.w;
    if (frame.env_params.y <= 1.5 || voxel <= 1e-4) {
        return 1.0;
    }
    let to_light = light_pos - pos;
    let total_dist = length(to_light);
    if (total_dist < voxel * 3.0) {
        return 1.0;
    }
    let dir = to_light / total_dist;
    let start_p = pos + n * (voxel * 1.45);
    let max_march = max(total_dist - voxel * 2.2, 0.0);
    let steps = 10u;
    let step_len = max_march / f32(steps);
    var trans = 1.0;
    for (var s = 1u; s <= steps; s++) {
        let p = start_p + dir * (f32(s) * step_len);
        let uvw = (p - frame.gi_origin.xyz) * frame.gi_origin.w;
        if (any(uvw < vec3f(0.01)) || any(uvw > vec3f(0.99))) {
            break;
        }
        let occ = textureSampleLevel(gi_surface_cache, env_sampler, uvw, 0.0).a;
        if (occ > 0.22) {
            trans *= 1.0 - smoothstep(0.22, 0.72, occ) * 0.58;
            if (trans < 0.08) {
                return 0.08;
            }
        }
    }
    return clamp(trans, 0.08, 1.0);
}

fn hemi_irradiance(n: vec3f) -> vec3f {
    let sun_factor = 0.5 + 0.5 * dot(n, frame.sun.xyz);
    let has_hdri = frame.env_params.x > 0.5;
    let sky_base = select(vec3f(0.16, 0.27, 0.46), frame.env_zenith.rgb * 0.52 + frame.env_horizon.rgb * 0.22, has_hdri);
    let sky_warm = sky_base + vec3f(0.10, 0.065, 0.018) * sun_factor;
    let ground = select(vec3f(0.105, 0.078, 0.056), frame.env_ground.rgb * 0.78, has_hdri);
    var hemi = mix(ground, sky_warm, smoothstep(-0.25, 0.85, n.y));
    if (frame.env_params.z > 0.5) {
        // Fade equirectangular diffuse sampling to the pole-free hemisphere average near zenith/nadir
        // so flat horizontal floors and pedestals never exhibit atan2 pole-spin speckles.
        let eq_weight = 0.68 * (1.0 - smoothstep(0.62, 0.94, abs(n.y)));
        if (eq_weight > 0.001) {
            let env_diff = sample_env_hdri(n, 1.0) * 0.85;
            hemi = mix(hemi, env_diff, eq_weight);
        }
    }
    if (frame.env_params.y > 0.5 && frame.env_params.y <= 1.5) {
        hemi += frame.gi_bounce.rgb * (0.28 + 0.18 * (0.5 - 0.5 * n.y));
    }
    return hemi;
}

fn hemi_irradiance_at(n: vec3f, pos: vec3f) -> vec3f {
    var hemi = hemi_irradiance(n);
    if (frame.env_params.y > 1.5) {
        // Real spatially-varying 3D Radiance Cascades GI (Lumen-lite color bleed).
        let local_gi = sample_gi_3d(pos, n);
        hemi = mix(hemi * 0.48, local_gi * 1.18, 0.72);
    }
    return hemi;
}

// Finite world-space intervals. Handle an exactly parallel ray without
// reciprocal infinity or NaN on a boundary. Empty and tangent spans have zero mass.
fn box_segment(o: vec3f, d: vec3f, limit: f32, lo: vec3f, hi: vec3f) -> vec2f {
    var a = 0.0;
    var b = limit;
    for (var i = 0u; i < 3u; i++) {
        if (d[i] == 0.0) {
            if (o[i] < lo[i] || o[i] > hi[i]) { return vec2f(0.0); }
        } else {
            let t0 = (lo[i]-o[i])/d[i];
            let t1 = (hi[i]-o[i])/d[i];
            a = max(a,min(t0,t1));
            b = min(b,max(t0,t1));
        }
    }
    return select(vec2f(0.0), vec2f(a,b), b>a);
}

fn fog_span(o: vec3f, d: vec3f, limit: f32) -> vec2f {
    return box_segment(o,d,limit,frame.media.fog_lo_ext.xyz,frame.media.fog_hi.xyz);
}

fn fog_color(linear: vec3f, ray: vec3f, limit: f32) -> vec3f {
    let sigma = frame.media.fog_lo_ext.w;
    if (sigma == 0.0) { return linear; }
    let span = fog_span(frame.eye.xyz,ray,limit);
    let tau = sigma * (span.y - span.x);
    if (tau <= 0.0) { return linear; }
    // One deterministic midpoint incident estimate, not the path tracer's
    // shadowed stochastic sun/sky. The camera transmittance is analytic.
    let p = frame.eye.xyz + ray * (0.5 * (span.x + span.y));
    let sun_span = fog_span(p,frame.sun.xyz,1e20);
    let incident = vec3f(0.27,0.34,0.43) +
        frame.radiance.rgb * (0.07957747*exp(-sigma*(sun_span.y-sun_span.x)));
    return mix(incident*frame.media.fog_color.rgb, linear, exp(-tau));
}

fn sss_slot(vertex: u32) -> u32 {
    for(var i=0u;i<frame.media.count.x;i++) {
        let span=frame.media.bindings[i].vertices.xy;
        if(vertex>=span.x && vertex<span.y){ return i+1u; }
    }
    return 0u;
}

fn exit_length(b:MediumBinding, p:vec3f, d:vec3f) -> f32 {
    if (b.hi_radius.w > 0.0) {
        let q = p-b.lo_ext.xyz;
        let v = dot(q,d);
        return max(0.0, -v + sqrt(max(0.0,v*v + b.hi_radius.w*b.hi_radius.w - dot(q,q))));
    }
    let span=box_segment(p,d,1e20,b.lo_ext.xyz,b.hi_radius.xyz);
    return max(0.0,span.y-span.x);
}

// Lightweight analytical AgX-inspired Punchy tonemapper (0 LUT VRAM):
// preserves highlight hues without harsh orange/yellow clipping, then adds
// a subtle photographic punch so shadows stay deep and colors stay lively.
fn agx_curve(x: vec3f) -> vec3f {
    let x2 = x * x;
    let x4 = x2 * x2;
    return clamp(
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232,
        vec3f(0.0),
        vec3f(1.0),
    );
}

fn display(x: vec3f) -> vec4f {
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
    let worked = max(agx_in * max(x * 0.88, vec3f(0.0)), vec3f(1e-6));
    let logged = clamp((log2(worked) - (-12.47393)) / (4.026069 - (-12.47393)), vec3f(0.0), vec3f(1.0));
    var mapped = agx_out * agx_curve(logged);
    // True Blender 4.0 AgX "Medium High Contrast / Punchy" look: rich blacks,
    // vivid natural saturation, and filmic highlight rolloff without washing out.
    mapped = pow(max(mapped, vec3f(0.0)), vec3f(1.52));
    let luma = dot(mapped, vec3f(0.2126, 0.7152, 0.0722));
    mapped = max(vec3f(luma) + (mapped - vec3f(luma)) * 1.38, vec3f(0.0));
    return vec4f(saturate(mapped), 1.0);
}

struct SkyPoint {
    @builtin(position) clip: vec4f,
    @location(0) ray: vec3f,
}

// One full-screen triangle at the far end of reversed Z. Draw last to skip
// sky shading where opaque geometry has already written depth.
@vertex fn vs_sky(@builtin(vertex_index) index: u32) -> SkyPoint {
    let p = vec2f(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - 1.0;
    let ray = frame.forward.xyz + frame.right.xyz * p.x + frame.up.xyz * p.y;
    return SkyPoint(vec4f(p, 0.0, 1.0), ray);
}

@fragment fn fs_sky(point: SkyPoint) -> @location(0) vec4f {
    let ray = normalize(point.ray);
    return vec4f(fog_color(sky_background(ray), ray, 1e20), 1.0);
}

@vertex fn vs_shadow(@location(0) position: vec3f) -> @builtin(position) vec4f {
    return frame.light_clip * vec4f(position, 1.0);
}

fn encode_blocker(depth: f32) -> vec4f {
    // Encode 24-bit linear depth in a portable renderable format. Avoid
    // requiring float color render targets in older OpenGL implementations.
    let d = u32(round(saturate(depth) * 16777215.0));
    let bytes = vec3u((d >> 16u) & 255u, (d >> 8u) & 255u, d & 255u);
    return vec4f(vec3f(bytes) / 255.0, 1.0);
}

@fragment fn fs_blocker_depth(@builtin(position) p: vec4f) -> @location(0) vec4f {
    return encode_blocker(p.z);
}

struct MaskShadowPoint {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex fn vs_shadow_masked(
    @location(0) position: vec3f, @location(3) uv: vec2f,
) -> MaskShadowPoint {
    // The sunlight projection is orthographic, so interpolation is affine.
    return MaskShadowPoint(frame.light_clip * vec4f(position, 1.0), uv);
}

fn require_shadow_coverage(uv: vec2f) {
    let alpha = textureSampleLevel(base_color_map, base_color_sampler, uv, 0.0).a;
    if !keeps_alpha(alpha) {
        discard;
    }
}

@fragment fn fs_shadow_masked(input: MaskShadowPoint) {
    // Depth-only fixed PCF: no color attachment is present.
    require_shadow_coverage(input.uv);
}

@fragment fn fs_blocker_masked(input: MaskShadowPoint) -> @location(0) vec4f {
    // A rejected fragment writes neither depth nor the soft blocker mirror.
    require_shadow_coverage(input.uv);
    return encode_blocker(input.clip.z);
}

struct Surface {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(perspective, centroid) position: vec3f,
    @location(1) @interpolate(perspective, centroid) normal: vec3f,
    @location(2) @interpolate(flat) albedo_metal: vec4f,
    @location(3) @interpolate(flat) roughness: f32,
    @location(4) @interpolate(flat) medium_slot: u32,
}

@vertex fn vs_surface(
    @builtin(vertex_index) vertex: u32,
    @location(0) position: vec3f,
    @location(1) normal_rough: vec4f,
    @location(2) albedo_metal: vec4f,
) -> Surface {
    return Surface(
        frame.camera_clip * vec4f(position, 1.0),
        position, normal_rough.xyz, albedo_metal, normal_rough.w, sss_slot(vertex),
    );
}

struct MappedSurface {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(perspective, centroid) position: vec3f,
    @location(1) @interpolate(perspective, centroid) normal: vec3f,
    @location(2) @interpolate(flat) albedo_metal: vec4f,
    @location(3) @interpolate(flat) roughness: f32,
    @location(4) @interpolate(perspective, centroid) uv: vec2f,
}

@vertex fn vs_surface_mapped(
    @location(0) position: vec3f,
    @location(1) normal_rough: vec4f,
    @location(2) albedo_metal: vec4f,
    @location(3) uv: vec2f,
) -> MappedSurface {
    return MappedSurface(
        frame.camera_clip * vec4f(position, 1.0),
        position, normal_rough.xyz, albedo_metal, normal_rough.w, uv,
    );
}

fn unmapped(m: MappedSurface) -> Surface {
    return Surface(m.clip, m.position, m.normal, m.albedo_metal, m.roughness, 0u);
}

fn mapped_color(m: MappedSurface) -> vec3f {
    // The sRGB texture view decodes RGB at the sample. The linear material
    // multiplier is applied once; opaque coverage ignores the alpha channel.
    return m.albedo_metal.rgb * textureSampleLevel(base_color_map, base_color_sampler, m.uv, 0.0).rgb;
}

fn mapped_color_pbr(m: MappedSurface) -> vec3f {
    return m.albedo_metal.rgb * textureSample(base_color_map, base_color_sampler, m.uv).rgb;
}

// Four bilinear PCF lookups integrate the neighboring depth comparisons.
// The normal offset scales with actual shadow coverage, not camera distance.
fn shadow_position(position: vec3f, n: vec3f, nl: f32) -> vec3f {
    let bias = frame.sun.w * (0.28 + 1.55 * (1.0 - nl));
    let p = (frame.light_clip * vec4f(position + n * bias, 1.0)).xyz;
    return vec3f(p.xy * vec2f(0.5, -0.5) + 0.5, p.z);
}

fn visibility(p: vec3f) -> f32 {
    let uv = p.xy;
    let texel = 1.0 / vec2f(textureDimensions(shadow));
    // Smooth 12-tap golden-angle Poisson disk PCF eliminates jagged cheek/sphere shadow edges.
    var lit = 0.0;
    for (var i = 0u; i < 12u; i++) {
        lit += textureSampleCompareLevel(shadow, shadow_sampler, uv + disk[i] * (texel * 2.65), p.z);
    }
    return lit * 0.08333333;
}

// A stable golden-angle disk. No per-frame random noise or camera-dependent
// rotation: the contact penumbra remains attached to the caster.
const disk = array<vec2f, 16>(
    vec2f( 0.17678,  0.00000), vec2f(-0.22577,  0.20683),
    vec2f( 0.03456, -0.39377), vec2f( 0.28457,  0.37117),
    vec2f(-0.52222, -0.09237), vec2f( 0.49470, -0.31468),
    vec2f(-0.16547,  0.61553), vec2f(-0.31556, -0.60759),
    vec2f( 0.68464,  0.25003), vec2f(-0.71226,  0.29401),
    vec2f( 0.34335, -0.73373), vec2f( 0.25373,  0.80893),
    vec2f(-0.76475, -0.44319), vec2f( 0.89713, -0.19723),
    vec2f(-0.54751,  0.77877), vec2f(-0.12649, -0.97609),
);

fn contact_visibility(p: vec3f, n: vec3f, nl: f32) -> f32 {
    let dims = vec2i(textureDimensions(blocker_depth));
    let texel = 1.0 / vec2f(dims);
    let world_texel = max(vec2f(length(frame.shadow_u.xyz), length(frame.shadow_v.xyz)), vec2f(0.000001));
    let depth_range = frame.shadow_u.w;
    let angular = frame.shadow_v.w;
    // Compare at the depth of the tangent plane at each sample, rather than
    // mistaking a sloped receiver for its own blocker across a wide kernel.
    let slope = vec2f(dot(n, frame.shadow_u.xyz), dot(n, frame.shadow_v.xyz))
        / (max(nl, 0.08) * depth_range);
    let search = clamp((max(p.z, 0.0) * depth_range * angular) / world_texel, vec2f(1.0), vec2f(64.0));
    let gap_floor = 0.15 * frame.sun.w / depth_range;
    var gap = 0.0;
    var found = 0.0;
    // The center catches thin casters that the eight surrounding taps miss.
    for (var i = 0u; i < 9u; i++) {
        let offset = select(disk[min(i * 2u, 15u)] * search, vec2f(0.0), i == 8u);
        let uv = p.xy + offset * texel;
        let xy = vec2i(floor(uv * vec2f(dims)));
        if all(xy >= vec2i(0)) && all(xy < dims) {
            let at_center = vec2f(xy) + 0.5 - p.xy * vec2f(dims);
            let receiver = p.z + dot(slope, at_center);
            let packed = round(textureLoad(blocker_depth, xy, 0).rgb * 255.0);
            let depth = dot(packed, vec3f(65536.0, 256.0, 1.0)) / 16777215.0;
            let dz = receiver - depth;
            if dz > gap_floor {
                gap += dz;
                found += 1.0;
            }
        }
    }
    if found == 0.0 {
        return visibility(p);
    }
    // The directional emitter's angular spread grows its footprint in
    // proportion to the metric distance from the blocker to the receiver.
    let radius = (gap / found * depth_range * angular) / world_texel;
    if max(radius.x, radius.y) <= 1.25 {
        return visibility(p);
    }
    let radius_px = clamp(radius, vec2f(0.65), vec2f(64.0));
    var lit = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let offset = disk[i] * radius_px;
        lit += textureSampleCompareLevel(shadow, shadow_sampler, p.xy + offset * texel, p.z + dot(slope, offset));
    }
    return lit * 0.0625;
}

fn fifth(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

struct Angles {
    to_eye: vec3f,
    v: vec3f,
    n: vec3f,
    nv: f32,
    nl: f32,
}

fn surface_angles(surface: Surface) -> Angles {
    let to_eye = frame.eye.xyz - surface.position;
    let v = normalize(to_eye);
    let normal = normalize(surface.normal);
    let n = select(-normal, normal, dot(normal, v) >= 0.0);
    return Angles(to_eye, v, n, max(dot(n, v), 0.0001), dot(n, frame.sun.xyz));
}

// Lightweight 3D world-space hash value noise for procedural micro-detail
// on matte dielectrics (0 bytes VRAM, 0 texture bindings).
fn hash3(p: vec3f) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn value_noise3(p_in: vec3f) -> f32 {
    // Non-integer offset prevents floor() hash-flicker across axis-aligned flat planes (e.g. y == 0.0).
    let p = p_in + vec3f(13.37, 7.19, 23.41);
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash3(i + vec3f(0.0, 0.0, 0.0));
    let n100 = hash3(i + vec3f(1.0, 0.0, 0.0));
    let n010 = hash3(i + vec3f(0.0, 1.0, 0.0));
    let n110 = hash3(i + vec3f(1.0, 1.0, 0.0));
    let n001 = hash3(i + vec3f(0.0, 0.0, 1.0));
    let n101 = hash3(i + vec3f(1.0, 0.0, 1.0));
    let n011 = hash3(i + vec3f(0.0, 1.0, 1.0));
    let n111 = hash3(i + vec3f(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

// Compact 3D Voronoi cell distance for organic reptilian diamond scales (0 VRAM).
fn voronoi3(p: vec3f) -> vec2f {
    let i = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let g = vec3f(f32(x), f32(y), f32(z));
                let o = vec3f(
                    hash3(i + g),
                    hash3(i + g + vec3f(17.3, 41.7, 9.2)),
                    hash3(i + g + vec3f(33.1, 7.4, 53.8)),
                );
                let r = g + o * 0.72 - f;
                let d = dot(r, r);
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                } else if d < d2 {
                    d2 = d;
                }
            }
        }
    }
    return vec2f(sqrt(d1), sqrt(d2));
}

fn shade(surface: Surface, a: Angles, lit: f32, base: vec3f) -> vec4f {
    return shade_ex(surface, a, lit, base, false, false);
}

fn shade_ex(surface: Surface, a: Angles, lit: f32, base: vec3f, procedural: bool, masked: bool) -> vec4f {
    let v = a.v;
    let cam_dist = length(a.to_eye);
    var n = a.n;
    let l = frame.sun.xyz;
    var nv = a.nv;
    var nl = a.nl;
    let metal = surface.albedo_metal.w;
    var rough = max(surface.roughness, 0.045);
    var mat_base = base;
    // Detect ocean water surfaces for crisp capillary ripples, Beer-Lambert depth tint & foam.
    let is_water = procedural && metal == 0.0 && rough <= 0.18 && base.b > base.r * 2.1 && base.b > base.g * 1.12 && n.y > 0.70;
    // Detect organic reptilian creature dielectrics (low sheen metallic 0.02..0.08, mid-rough).
    let is_scales = procedural && metal >= 0.02 && metal <= 0.08 && rough >= 0.50 && rough <= 0.66;
    // Detect organic skin-toned dielectrics on BOTH procedural AND textured (.glb/scan)
    // characters for warm hemoglobin wrap-SSS & backlit translucency.
    // No upper red ceiling (keeps bright pale skin continuous with zero blotches), and
    // stricter r/g warmth so neutral/cream marble statues never trigger skin shading.
    let skin_chroma = base.r > base.g * 1.14 && base.g > base.b * 1.06 && base.r > 0.14 && (base.r - base.b) > 0.08;
    let is_skin = !is_scales && !is_water && !masked && metal < 0.04 && rough >= 0.44 && rough <= 0.78 && skin_chroma;
    // Detect hair dome dielectrics (procedural roughness 0.40..0.48) AND layered
    // alpha-MASK hair cards / MPFB2 hairstyles (strictly restricted to `masked`
    // non-foliage draws so opaque skin or marble can NEVER be shaded as hair).
    let is_green_foliage = base.g > base.r * 1.12 && base.g > base.b * 1.12;
    let is_hair_dome = procedural && !is_skin && !is_scales && metal < 0.05 && rough >= 0.40 && rough <= 0.48;
    let is_hair_card = masked && !is_green_foliage && !is_skin && metal < 0.01 && rough >= 0.48 && rough <= 0.68;
    let is_hair = is_hair_dome || is_hair_card;
    let world_y = surface.position.y + frame.radiance.w;
    // Detect lush grass/foliage and sloped cliff rock (excludes flat studio floors/walls).
    let is_sand = procedural && !is_skin && !is_scales && metal < 0.05 && rough >= 0.72 && base.r > 0.42 && base.g > 0.34 && base.r >= base.b * 1.38 && n.y > 0.55;
    let is_grass = procedural && metal < 0.05 && rough >= 0.65 && base.g > base.r * 1.10 && base.g > base.b * 1.15;
    let is_rock = procedural && !is_sand && !is_grass && !is_skin && !is_scales && metal < 0.05 && rough >= 0.72 && abs(base.r - base.g) < 0.12 && n.y >= 0.12 && n.y <= 0.90 && world_y > 0.65;
    // Detect matte woven cloth/velvet/wool dielectrics for UE5-style Charlie microfiber Sheen BRDF.
    let is_cloth = !is_skin && !is_scales && !is_sand && !is_grass && !is_rock && !is_water && !is_hair && metal < 0.05 && rough >= 0.80;
    // Detect glossy dielectric clearcoat (wet eyes, moist satin lips, varnished surfaces).
    let is_coat = !is_water && !is_hair && metal < 0.15 && rough <= 0.36;
    // Seamless 3D anisotropic hair-strand fibers (only on procedural inner dome;
    // textured hair cards carry their own 256×128 wispy fiber albedo + alpha-MASK).
    if (is_hair_dome && cam_dist < 24.0) {
        let fade_h = 1.0 - smoothstep(4.0, 24.0, cam_dist);
        let close_h = 1.0 - smoothstep(1.2, 4.5, cam_dist);
        let flow_coarse = vec3f(surface.position.x * 64.0, surface.position.y * 8.5, surface.position.z * 64.0);
        let flow_fine = vec3f(surface.position.x * 148.0, surface.position.y * 15.0, surface.position.z * 148.0);
        let s0 = value_noise3(flow_coarse);
        let s1 = value_noise3(flow_fine + vec3f(5.1, 1.7, 9.3));
        let s2 = value_noise3(flow_coarse * 0.45 + vec3f(-3.4, 2.1, 7.8));
        let strand_mix = clamp(s0 * 0.48 + s1 * 0.34 * close_h + s2 * 0.28, 0.0, 1.0);
        // Subtle root-to-tip depth: richer darker undertone near crown/parting.
        let root_ao = mix(0.82, 1.06, smoothstep(0.95, 0.15, n.y));
        let detail = mix(0.74, 1.15, strand_mix) * root_ao;
        mat_base = clamp(mat_base * mix(1.0, detail, 0.72 * fade_h), vec3f(0.0), vec3f(1.0));
        let eps = 0.08;
        let hx = value_noise3(flow_coarse + vec3f(eps, 0.0, 0.0)) - s0;
        let hz = value_noise3(flow_coarse + vec3f(0.0, 0.0, eps)) - s0;
        let hn = normalize(n - vec3f(hx, 0.0, hz) * (0.34 * fade_h));
        if (dot(hn, v) > 0.02) {
            n = hn;
            nv = max(dot(n, v), 0.0001);
            nl = dot(n, l);
        }
        rough = clamp(mix(0.42, 0.62, 1.0 - strand_mix), 0.40, 0.64);
    }
    // Sleek procedural 3D Voronoi reptilian scales + bronze dorsal/ventral countershading.
    if (is_scales && cam_dist < 18.0) {
        let fade_s = 1.0 - smoothstep(4.0, 18.0, cam_dist);
        let sp = surface.position * 42.0;
        let cell = voronoi3(sp);
        let edge = smoothstep(0.015, 0.22, cell.y - cell.x);
        let dome = 1.0 - smoothstep(0.0, 0.62, cell.x);
        let dorsal = smoothstep(-0.35, 0.72, n.y);
        let horn_tip = smoothstep(0.66, 0.98, world_y);
        let shade_col = mix(mat_base * 1.24, mat_base * 0.70, dorsal);
        let scale_ao = mix(0.78, 1.08, edge);
        let tinted = mix(shade_col, vec3f(0.20, 0.15, 0.11), horn_tip * 0.62) * scale_ao;
        mat_base = clamp(mix(mat_base, tinted, fade_s), vec3f(0.0), vec3f(1.0));
        let eps = 0.08;
        let vx = voronoi3(sp + vec3f(eps, 0.0, 0.0)).x - cell.x;
        let vy = voronoi3(sp + vec3f(0.0, eps, 0.0)).x - cell.x;
        let vz = voronoi3(sp + vec3f(0.0, 0.0, eps)).x - cell.x;
        let sn = normalize(n - vec3f(vx, vy, vz) * (0.58 * fade_s * (1.0 - horn_tip * 0.5)));
        if (dot(sn, v) > 0.02) {
            n = sn;
            nv = max(dot(n, v), 0.0001);
            nl = dot(n, l);
        }
        rough = clamp(mix(0.68, 0.36, dome * edge), 0.34, 0.74);
    }
    // Realistic isotropic 4-octave directional Gerstner-style ocean waves (0 VRAM, proper world gradients).
    if (is_water && cam_dist < 110.0) {
        let fade_swell = 1.0 - smoothstep(28.0, 110.0, cam_dist);
        let fade_mid   = 1.0 - smoothstep(14.0, 58.0, cam_dist);
        let fade_chop  = 1.0 - smoothstep(6.0, 28.0, cam_dist);
        let wp = surface.position.xz;
        let noise_j = value_noise3(vec3f(wp * 0.42, 3.1));
        var dgx = 0.0;
        var dgz = 0.0;
        // Wave 0: primary broad ocean swell (animated by u_time when > 0)
        let wt = bitcast<f32>(frame.point_count.w);
        let d0 = vec2f(0.92, 0.39);
        let ph0 = dot(wp, d0) * 1.45 + noise_j * 1.6 + wt * 1.35;
        let s0w = cos(ph0) * (0.075 * fade_swell);
        dgx += d0.x * s0w; dgz += d0.y * s0w;
        // Wave 1: cross-swell breaking up linear stripes
        let d1 = vec2f(-0.44, 0.90);
        let ph1 = dot(wp, d1) * 2.55 - noise_j * 1.4;
        let s1w = cos(ph1) * (0.055 * fade_mid);
        dgx += d1.x * s1w; dgz += d1.y * s1w;
        // Wave 2: crisp wind ripples
        let d2 = vec2f(0.68, -0.73);
        let ph2 = dot(wp, d2) * 5.6 + value_noise3(vec3f(wp * 1.3, 7.4)) * 2.2;
        let s2w = cos(ph2) * (0.036 * fade_chop);
        dgx += d2.x * s2w; dgz += d2.y * s2w;
        // Wave 3: fine isotropic micro-glint chop
        let d3 = vec2f(-0.83, -0.56);
        let ph3 = dot(wp, d3) * 10.8 + value_noise3(vec3f(wp * 3.1, 1.9)) * 2.8;
        let s3w = cos(ph3) * (0.022 * fade_chop);
        dgx += d3.x * s3w; dgz += d3.y * s3w;
        let wn = normalize(vec3f(-dgx, 1.0, -dgz));
        if (dot(wn, v) > 0.02) {
            n = wn;
            nv = max(dot(n, v), 0.0001);
            nl = dot(n, l);
        }
        let chop_v = clamp((sin(ph2) * 0.5 + 0.5) * fade_chop, 0.0, 1.0);
        rough = clamp(mix(0.055, 0.028, chop_v) + (1.0 - fade_mid) * 0.04, 0.026, 0.14);
    }
    // Procedural biome micro-PBR: glistening wet coastal sand, organic meadow grass & triplanar cliffs.
    if (is_sand && cam_dist < 64.0) {
        let fade_sd = 1.0 - smoothstep(14.0, 64.0, cam_dist);
        let is_shore = select(0.0, 1.0, rough < 0.87);
        let wetness = (1.0 - smoothstep(0.00, 0.34, world_y)) * fade_sd * is_shore;
        let dune = value_noise3(surface.position * 0.65);
        let dune2 = value_noise3(surface.position * 2.4 + vec3f(3.7, 1.2, 8.5));
        let grain = value_noise3(surface.position * 24.0) - 0.5;
        let tide_foam = smoothstep(0.02, 0.09, world_y) * (1.0 - smoothstep(0.09, 0.16, world_y)) * smoothstep(0.45, 0.78, value_noise3(surface.position * 7.5)) * is_shore;
        mat_base = clamp(mat_base * (0.90 + dune * 0.12 + dune2 * 0.06 + grain * 0.075 * fade_sd), vec3f(0.0), vec3f(1.0));
        mat_base = mix(mat_base, mat_base * 0.52, wetness * 0.94);
        mat_base = mix(mat_base, vec3f(0.86, 0.90, 0.93), tide_foam * 0.38);
        rough = clamp(mix(rough, 0.16, wetness * 0.94), 0.14, 0.96);
        let sx = (value_noise3(surface.position * 14.0 + vec3f(0.1, 0.0, 0.0)) - value_noise3(surface.position * 14.0)) * 10.0;
        let sz = (value_noise3(surface.position * 14.0 + vec3f(0.0, 0.0, 0.1)) - value_noise3(surface.position * 14.0)) * 10.0;
        let rn = normalize(n - vec3f(sx, 0.0, sz) * (0.055 * fade_sd * (1.0 - wetness * 0.60)));
        if (dot(rn, v) > 0.02) { n = rn; nv = max(dot(n, v), 0.0001); nl = dot(n, l); }
    } else if (is_grass && cam_dist < 64.0) {
        let fade_g = 1.0 - smoothstep(14.0, 64.0, cam_dist);
        let patch0 = value_noise3(surface.position * 0.72);
        let patch1 = value_noise3(surface.position * 3.4 + vec3f(7.1, 2.3, 13.5));
        let clump = value_noise3(surface.position * 14.0) - 0.5;
        let blade = value_noise3(surface.position * 32.0 + vec3f(2.4, 9.1, 4.7)) - 0.5;
        // Blend exposed cliff rock organically on steep grass slopes (> ~42 deg).
        let steep = smoothstep(0.60, 0.80, 1.0 - n.y);
        let warm_grass = mat_base * vec3f(1.24, 1.12, 0.64);
        let deep_grass = mat_base * vec3f(0.44, 0.68, 0.52);
        let varied = mix(deep_grass, warm_grass, clamp(patch0 * 0.60 + patch1 * 0.40, 0.0, 1.0));
        let meadow = varied * (1.0 + clump * 0.22 + blade * 0.12 * fade_g);
        let cliff_strata = sin(world_y * 7.5 + value_noise3(surface.position * 1.6) * 4.2) * 0.5 + 0.5;
        let cliff_col = vec3f(0.28, 0.26, 0.23) * mix(0.65, 1.25, cliff_strata) * (0.82 + patch1 * 0.35);
        mat_base = clamp(mix(mat_base, mix(meadow, cliff_col, steep * 0.88), 0.92 * fade_g), vec3f(0.0), vec3f(1.0));
        let gx = (value_noise3(surface.position * 9.5 + vec3f(0.11, 0.0, 0.0)) - value_noise3(surface.position * 9.5)) * 9.1;
        let gz = (value_noise3(surface.position * 9.5 + vec3f(0.0, 0.0, 0.11)) - value_noise3(surface.position * 9.5)) * 9.1;
        let gn = normalize(n - vec3f(gx, cliff_strata * steep * 0.45, gz) * (0.30 * fade_g));
        if (dot(gn, v) > 0.02) { n = gn; nv = max(dot(n, v), 0.0001); nl = dot(n, l); }
        rough = clamp(mix(mix(0.74, 0.94, patch1), 0.68, steep * 0.6), 0.58, 0.96);
    } else if (is_rock && cam_dist < 64.0) {
        let fade_r = 1.0 - smoothstep(14.0, 64.0, cam_dist);
        // True triplanar granite rock strata + moss cap on upward-facing ledges.
        let tri_w = pow(abs(n), vec3f(4.0));
        let tw = tri_w / max(tri_w.x + tri_w.y + tri_w.z, 0.001);
        let p_tri = surface.position;
        let nx_s = value_noise3(vec3f(p_tri.yz * 4.6, 1.7));
        let ny_s = value_noise3(vec3f(p_tri.xz * 4.6, 5.2));
        let nz_s = value_noise3(vec3f(p_tri.xy * 4.6, 9.4));
        let crag = nx_s * tw.x + ny_s * tw.y + nz_s * tw.z;
        let strata = sin(world_y * 9.5 + crag * 4.4);
        let speck = value_noise3(surface.position * 18.0) - 0.5;
        let moss = smoothstep(0.58, 0.84, n.y) * smoothstep(0.35, 0.72, value_noise3(p_tri * 2.6 + vec3f(4.1, 0.0, 2.7)));
        let strata_col = mat_base * mix(0.56, 1.24, strata * 0.5 + 0.5) * (0.74 + crag * 0.42 + speck * 0.12);
        let mossy = mix(strata_col, vec3f(0.18, 0.28, 0.14), moss * 0.62);
        mat_base = clamp(mix(mat_base, mossy, 0.90 * fade_r), vec3f(0.0), vec3f(1.0));
        let rx = (value_noise3(p_tri * 7.5 + vec3f(0.10, 0.0, 0.0)) - value_noise3(p_tri * 7.5)) * 10.0;
        let ry = strata * 0.28;
        let rz = (value_noise3(p_tri * 7.5 + vec3f(0.0, 0.0, 0.10)) - value_noise3(p_tri * 7.5)) * 10.0;
        let rkn = normalize(n - vec3f(rx, ry, rz) * (0.28 * fade_r));
        if (dot(rkn, v) > 0.02) { n = rkn; nv = max(dot(n, v), 0.0001); nl = dot(n, l); }
        rough = clamp(mix(0.58, 0.94, crag), 0.52, 0.96);
    }
    // Ultra-fine close-up dermal pore relief + T-zone micro-roughness breakup on ALL
    // human skin (procedural AND imported MPFB2 / scanned .glb characters, 0 extra VRAM).
    if (is_skin && cam_dist < 4.5) {
        let pf = 1.0 - smoothstep(0.9, 4.5, cam_dist);
        let q_fine = surface.position * 68.0;
        let q_med = surface.position * 26.0 + vec3f(3.7, 1.9, 7.3);
        let p0 = value_noise3(q_fine);
        let p_med = value_noise3(q_med);
        let px = value_noise3(q_fine + vec3f(0.08, 0.0, 0.0)) - p0;
        let py = value_noise3(q_fine + vec3f(0.0, 0.08, 0.0)) - p0;
        let pz = value_noise3(q_fine + vec3f(0.0, 0.0, 0.08)) - p0;
        let sn = normalize(n - vec3f(px, py, pz) * (0.052 * pf));
        if (dot(sn, v) > 0.02) { n = sn; nv = max(dot(n, v), 0.0001); nl = dot(n, l); }
        // Organic capillary tone breakup + subtle pore roughness contrast (matte valleys / soft satin peaks).
        mat_base = clamp(mat_base * (1.0 + (p_med - 0.5) * 0.032 * pf + (p0 - 0.5) * 0.018 * pf), vec3f(0.0), vec3f(1.0));
        rough = clamp(rough + (p0 - 0.5) * 0.095 * pf + (p_med - 0.5) * 0.045 * pf, 0.42, 0.80);
    }
    // Subtle fine micro-grain for remaining rough procedural dielectrics (keeps studio walls/floors crisp).
    if (procedural && !is_skin && !is_scales && !is_sand && !is_grass && !is_rock && metal < 0.10 && rough > 0.42 && cam_dist < 56.0) {
        let fade = 1.0 - smoothstep(8.0, 56.0, cam_dist);
        let q = surface.position * 11.0;
        let g0 = value_noise3(q);
        let g1 = value_noise3(q * 2.3 + vec3f(11.7, 5.3, 19.1));
        let grain = (g0 * 0.65 + g1 * 0.35 - 0.5);
        mat_base = clamp(mat_base * (1.0 + grain * 0.024 * fade), vec3f(0.0), vec3f(1.0));
        if (rough > 0.55) {
            let bump_eps = 0.045;
            let gx = value_noise3(q + vec3f(bump_eps, 0.0, 0.0)) - g0;
            let gz = value_noise3(q + vec3f(0.0, 0.0, bump_eps)) - g0;
            let gy = value_noise3(q + vec3f(0.0, bump_eps, 0.0)) - g0;
            let perturbed = n - vec3f(gx, gy, gz) * (0.048 * fade * smoothstep(0.55, 0.88, rough));
            let pn = normalize(perturbed);
            if (dot(pn, v) > 0.02) {
                n = pn;
                nv = max(dot(n, v), 0.0001);
                nl = dot(n, l);
            }
        }
        rough = clamp(rough + grain * 0.018 * fade, 0.045, 1.0);
    }
// Subtle wet rain-puddle / dawn-dew sheen on low flat cobblestone/stone floors
    // (0 extra textures, 0 extra VRAM — instantly catches golden lantern & sky reflections!).
    if (!procedural && !is_skin && !is_hair && metal < 0.12 && n.y > 0.88 && world_y < 0.18 && cam_dist < 28.0) {
        let p_n0 = value_noise3(vec3f(surface.position.xz * 1.65, 2.3));
        let p_n1 = value_noise3(vec3f(surface.position.xz * 3.9 + vec2f(4.7, 1.9), 5.1));
        let puddle = smoothstep(0.56, 0.78, p_n0 * 0.68 + p_n1 * 0.32) * (1.0 - smoothstep(10.0, 28.0, cam_dist));
        if (puddle > 0.001) {
            mat_base *= mix(1.0, 0.58, puddle * 0.85);
            rough = mix(rough, 0.095, puddle * 0.88);
            // Flatten micro-normals inside the deepest standing puddle water so reflections look mirror-crisp!
            let flat_n = normalize(mix(n, vec3f(0.0, 1.0, 0.0), puddle * 0.78));
            if (dot(flat_n, v) > 0.02) {
                n = flat_n;
                nv = max(dot(n, v), 0.0001);
                nl = dot(n, l);
            }
        }
    }
    let f0 = mix(vec3f(0.04), mat_base, metal);
    var diffuse = mat_base * (1.0 - metal);
    var scattered = vec3f(0.0);
    if(surface.medium_slot > 0u && dot(surface.normal, v) > 0.0) {
        let b = frame.media.bindings[surface.medium_slot-1u];
        let chord = exit_length(b,surface.position,-v);
        if(chord > 0.0) {
            let t=exp(-b.lo_ext.w*chord);
            // Representative conditional median event, analytic internal sun
            // attenuation; no shadow rays, repeated scattering or traced GI.
            let p=surface.position-v*(-log(0.5+0.5*t)/b.lo_ext.w);
            let sun_t=exp(-b.lo_ext.w*exit_length(b,p,l));
            let incident=vec3f(0.27,0.34,0.43)+frame.radiance.rgb*(0.07957747*sun_t);
            scattered=diffuse*b.color_weight.w*b.color_weight.rgb*(1.0-t)*incident;
            diffuse*=1.0-b.color_weight.w;
        }
    }

    // Analytical Karis split-sum IBL + Kulla-Conty energy compensation +
    // sun-biased sky/ground hemisphere irradiance (zero extra textures/VRAM).
    let dfg = env_brdf_approx(rough, nv);
    let env_spec_f = f0 * dfg.x + vec3f(dfg.y);
    let multi_scatter = vec3f(1.0) + f0 * (1.0 / max(dfg.x + dfg.y, 0.05) - 1.0);
    let env_f = f0 + (max(vec3f(1.0 - rough), f0) - f0) * fifth(1.0 - nv);
    let refl_raw = reflect(-v, n);
    // Keep water reflections above the horizon so HDRI ground pixels never form sharp dark puddles.
    let refl = select(refl_raw, normalize(vec3f(refl_raw.x, max(refl_raw.y, 0.035), refl_raw.z)), is_water);
    let rough_blur = rough * rough;
    let refl_mu = max(dot(refl, l), 0.0);
    let sun_tint = frame.radiance.rgb / max(max(frame.radiance.r, frame.radiance.g), max(frame.radiance.b, 0.001));
    // Smooth reflections sample the prefiltered HDRI mip pyramid when loaded;
    // analytical scenes fall back to crisp sky + cloud reflection bounce.
    let refl_env = select(
        mix(sky(refl) + sky_clouds(refl, sun_tint, refl_mu) * (1.0 - rough_blur) * 0.65, hemi_irradiance(refl) * 1.45, rough_blur),
        sample_env_hdri(refl, rough),
        frame.env_params.z > 0.5,
    );
    let hemi = hemi_irradiance_at(n, surface.position);
    let key_energy = frame.radiance.r + frame.radiance.g + frame.radiance.b;
    // Deeper twilight/interior shadow contrast when local point lights drive the mood.
    let has_local = frame.point_count.x > 0u;
    let hemi_contrast = select(select(1.0, 0.78, key_energy > 4.5), 0.44, has_local);
    let hemi_final = hemi * hemi_contrast;
    // Glossy/rough surfaces trace real 3D Lumen Surface Cache reflections (works off-screen, 0 RT cores).
    let refl_env_final = select(
        refl_env,
        mix(refl_env, trace_lumen_reflection(surface.position, n, refl, rough, refl_env), clamp(0.88 - rough * 0.25, 0.25, 0.88)),
        frame.env_params.y > 1.5 && !is_water,
    );
    // Specular occlusion (Frostbite/Lagarde) prevents bright sky glare inside shadowed crevices.
    let spec_occ = mix(0.48, 1.0, smoothstep(-0.35, 0.45, nl) * 0.72 + lit * 0.28);
    // Subtle grazing backlight rim helps silhouettes separate from cool sky/shadow backdrops.
    let rim = fifth(1.0 - nv) * (1.0 - rough * 0.65) * max(dot(-v, l) * 0.5 + 0.5, 0.0);
    // Rich Beer-Lambert deep-navy-to-turquoise ocean water with subtle crisp crests.
    var water_base = diffuse;
    if (is_water) {
        let wave_noise = value_noise3(vec3f(surface.position.xz * 3.8, 1.1));
        let crest = smoothstep(0.16, 0.42, (1.0 - n.y) * 1.4 + max(surface.position.y * 0.22, 0.0) + (wave_noise - 0.5) * 0.12);
        let foam = smoothstep(0.86, 0.98, crest + wave_noise * 0.10) * 0.14;
        let deep_teal = vec3f(0.005, 0.068, 0.132);
        let sss_turq = vec3f(0.014, 0.22, 0.30);
        let view_depth = pow(nv, 0.80);
        let sss_sun = pow(max(dot(-v, l), 0.0), 3.0) * crest * 0.38;
        water_base = mix(sss_turq, deep_teal, view_depth * 0.78);
        water_base = mix(water_base, sss_turq * 1.24, clamp(crest * 0.24 + sss_sun, 0.0, 0.65));
        water_base = mix(water_base, vec3f(0.86, 0.92, 0.96), foam);
    }
    var color = water_base * (1.0 - env_f) * hemi_final
        + env_spec_f * multi_scatter * refl_env_final * spec_occ * select(1.0, 0.42, is_hair_card)
        + sun_tint * (rim * 0.115 * max(n.y * 0.5 + 0.5, 0.15) * select(1.0, 0.55, is_hair_card));

    if lit > 0.0 {
            // GGX normal distribution, height-correlated Smith visibility,
            // Schlick Fresnel, multi-scattering compensation, and complementary diffuse.
            let h = normalize(l + v);
            let nh = saturate(dot(n, h));
            let f = f0 + (1.0 - f0) * fifth(1.0 - saturate(dot(v, h)));
            let alpha = rough * rough;
            let a2 = alpha * alpha;
            let denom = (nh * a2 - nh) * nh + 1.0;
            let distribution = a2 / (3.14159265 * denom * denom);
            let lambda_v = nl * sqrt((nv - nv * a2) * nv + a2);
            let lambda_l = nv * sqrt((nl - nl * a2) * nl + a2);
            let smith = 0.5 / max(lambda_v + lambda_l, 0.00001);
            let brdf = (1.0 - f) * diffuse * 0.318309886
                + f * multi_scatter * distribution * smith;
            let eff_lit = select(lit, lit * smoothstep(-0.02, 0.22, nl), is_skin);
            color += brdf * frame.radiance.rgb * (max(nl, 0.0) * eff_lit);
            // Physical warm hemoglobin wrap-diffuse SSS + dual-lobe dermal oil sheen
            // (works on BOTH procedural faces and imported textured/scanned .glb skin).
            if (is_skin) {
                let wrap = max((nl + 0.50) / 1.50, 0.0);
                let term = max(wrap - max(nl, 0.0), 0.0) * smoothstep(-0.52, 0.30, nl);
                color += diffuse * vec3f(1.00, 0.34, 0.19) * frame.radiance.rgb * (term * 0.22 * lit);
                let oil_a2 = 0.40 * 0.40 * 0.40 * 0.40;
                let oil_d = (nh * oil_a2 - nh) * nh + 1.0;
                let oil_ndf = oil_a2 / (3.14159265 * oil_d * oil_d);
                let oil_f = 0.036 * fifth(1.0 - saturate(dot(v, h))) + 0.020;
                color += vec3f(1.0, 0.97, 0.93) * frame.radiance.rgb * (oil_ndf * oil_f * 0.068 * max(nl, 0.0) * lit);
            }
            // Dual-lobe Kajiya-Kay hair sheen preserves deep dark pigments while glistening along strands
            // on BOTH the inner dome and all sculpted alpha-MASK 3D hair-card locks.
            if (is_hair) {
                let strand_t = normalize(vec3f(0.0, -1.0, 0.0) - n * (-n.y) + vec3f(0.0001, 0.0, 0.0));
                let th1 = dot(normalize(strand_t + n * 0.16), h);
                let th2 = dot(normalize(strand_t - n * 0.24), h);
                let lobe1 = pow(sqrt(max(1.0 - th1 * th1, 0.0)), 96.0);
                let lobe2 = pow(sqrt(max(1.0 - th2 * th2, 0.0)), 36.0);
                // Keep front-lit dark hair richly pigmented instead of washing out silver-grey.
                let k_angle = smoothstep(0.08, 0.55, nl) * (0.45 + 0.55 * saturate(1.0 - nv * 0.65));
                let primary_col = vec3f(1.0, 0.95, 0.88) * (lobe1 * select(0.040, 0.028 * k_angle, is_hair_card));
                let secondary_col = mat_base * (lobe2 * select(0.062, 0.046 * k_angle, is_hair_card));
                color += (primary_col + secondary_col) * frame.radiance.rgb * (max(nl, 0.0) * lit);
            }
            // Charlie microfiber Sheen BRDF (Esteban & Conty 2017) gives wool/velvet rich grazing glow.
            if (is_cloth) {
                let s_alpha = clamp((1.0 - rough) * 0.45 + 0.32, 0.18, 0.75);
                let inv_a = 1.0 / s_alpha;
                let sin_th = sqrt(max(1.0 - nh * nh, 0.0));
                let d_charlie = (2.0 + inv_a) * pow(sin_th, inv_a) * 0.15915494;
                let sheen_vis = 1.0 / max(4.0 * (nl + nv - nl * nv), 0.12);
                let sheen_col = mix(mat_base, vec3f(1.0, 0.94, 0.90), 0.42);
                color += sheen_col * frame.radiance.rgb * (d_charlie * sheen_vis * 0.115 * max(nl, 0.0) * lit);
            }
            // Physical clearcoat specular lobe (sharp sparkling eye catchlights, glazed porcelain, varnished wood).
            if (is_coat) {
                let cc_a = 0.045 * 0.045;
                let cc_d = (nh * cc_a - nh) * nh + 1.0;
                let cc_ndf = cc_a / (3.14159265 * cc_d * cc_d);
                let cc_f = 0.04 + 0.96 * fifth(1.0 - saturate(dot(v, h)));
                color += vec3f(1.0, 0.98, 0.96) * frame.radiance.rgb * (cc_ndf * cc_f * 0.11 * max(nl, 0.0) * lit);
            }
    }
    // Delicate velvety cloth rim lift from ambient twilight/sunset grazing light.
    if (is_cloth) {
        let c_rim = pow(1.0 - nv, 3.6);
        let c_col = mix(mat_base, vec3f(1.0, 0.90, 0.84), 0.30);
        color += c_col * hemi * (c_rim * 0.24);
    }
    // Delicate translucent silhouette rim scatter on hair wisps (UE5 MetaHuman backlit sheen).
    if (is_hair) {
        let rim = pow(1.0 - saturate(dot(n, v)), 3.0);
        let back_sun = mix(0.28, 1.15, saturate(dot(-v, frame.sun.xyz) * 0.5 + 0.5));
        color += mix(mat_base, vec3f(1.0, 0.72, 0.44), 0.22) * frame.radiance.rgb * (rim * back_sun * select(0.056, 0.052, is_hair_card));
    }
    // Delicate skin scatter past the shadow terminator + backlit ear/nose translucency
    // + UE5 MetaHuman vellus peach-fuzz grazing micro-sheen.
    if (is_skin) {
        if (nl > -0.40 && nl < 0.24) {
            let back_wrap = smoothstep(-0.40, 0.08, nl) * (1.0 - smoothstep(-0.04, 0.24, nl));
            color += diffuse * vec3f(0.96, 0.42, 0.30) * frame.radiance.rgb * (back_wrap * 0.030);
        }
        let sss_back = pow(saturate(dot(-v, l)), 3.0) * pow(1.0 - nv, 2.0);
        color += diffuse * vec3f(1.00, 0.36, 0.22) * frame.radiance.rgb * (sss_back * 0.14);
        let peach_fuzz = pow(1.0 - nv, 4.4);
        color += mix(diffuse, vec3f(1.0, 0.90, 0.82), 0.55) * hemi_final * (peach_fuzz * 0.24);
    }
    // Physical local point lights (up to 16): UE4 inverse-square window attenuation,
    // full GGX specular + Smith + Schlick Fresnel + diffuse + warm skin SSS wrap +
    // clearcoat + HDR emissive bulb/flame core feeding directly into Gaussian bloom!
    let pl_count = min(frame.point_count.x, 16u);
    let sim_time = bitcast<f32>(frame.point_count.w);
    for (var i = 0u; i < pl_count; i++) {
        let pos_rad = frame.point_pos_rad[i];
        let col_int = frame.point_col_int[i];
        let pl_vec = pos_rad.xyz - surface.position;
        let dist2 = max(dot(pl_vec, pl_vec), 0.0025);
        let dist = sqrt(dist2);
        let er = frame.point_emissive[i / 4u][i % 4u];
        // Subtle organic flame flicker for emissive lanterns/torches driven by u_time
        let fi = f32(i) * 1.9;
        let flicker = select(1.0, 1.0 + 0.065 * sin(sim_time * 7.3 + fi) + 0.035 * sin(sim_time * 13.9 + fi * 1.7), er > 0.0 && sim_time > 0.0);
        let eff_int = col_int.w * flicker;
        if (er > 0.0 && dist <= er * 1.18) {
            let core_t = 1.0 - smoothstep(0.0, er * 1.18, dist);
            let core_col = mix(col_int.rgb, vec3f(1.0, 0.90, 0.65), core_t * 0.55);
            color += core_col * min(eff_int * (0.65 + core_t * 1.15), 7.5);
        }
        let range = max(pos_rad.w, 0.01);
        if (dist < range && eff_int > 0.0) {
            let pl = pl_vec / dist;
            let pl_nl = dot(n, pl);
            let ratio = dist / range;
            let r4 = ratio * ratio * ratio * ratio;
            let win = saturate(1.0 - r4);
            let atten = (win * win) / (dist2 + 0.16);
            let pl_vis = select(1.0, trace_point_shadow(surface.position, n, pos_rad.xyz), pl_nl > -0.25 && dist > 0.25);
            let rad_i = col_int.rgb * (eff_int * atten * pl_vis);
            if (pl_nl > 0.0) {
                let h = normalize(pl + v);
                let nh = saturate(dot(n, h));
                let f = f0 + (1.0 - f0) * fifth(1.0 - saturate(dot(v, h)));
                let alpha = rough * rough;
                let a2 = alpha * alpha;
                let denom = (nh * a2 - nh) * nh + 1.0;
                let d_ggx = a2 / (3.14159265 * denom * denom);
                let lv = pl_nl * sqrt((nv - nv * a2) * nv + a2);
                let ll = nv * sqrt((pl_nl - pl_nl * a2) * pl_nl + a2);
                let smith = 0.5 / max(lv + ll, 0.00001);
                let brdf = (1.0 - f) * diffuse * 0.318309886 + f * multi_scatter * d_ggx * smith;
                color += brdf * rad_i * pl_nl;
                if (is_coat) {
                    let cc_a = 0.045 * 0.045;
                    let cc_d = (nh * cc_a - nh) * nh + 1.0;
                    let cc_ndf = cc_a / (3.14159265 * cc_d * cc_d);
                    let cc_f = 0.04 + 0.96 * fifth(1.0 - saturate(dot(v, h)));
                    color += vec3f(1.0, 0.98, 0.96) * rad_i * (cc_ndf * cc_f * 0.14 * pl_nl);
                }
                // Damp cobblestone/stone grazing Fresnel reflection pools under warm lanterns.
                if (!is_skin && !is_hair && metal < 0.12 && rough < 0.56) {
                    let damp_f = fifth(1.0 - nv) * (1.0 - rough / 0.56) * 0.22;
                    color += rad_i * damp_f * pl_nl;
                }
            }
            if (is_skin && pl_nl > -0.45) {
                let wrap = max((pl_nl + 0.48) / 1.48, 0.0);
                let term = max(wrap - max(pl_nl, 0.0), 0.0) * smoothstep(-0.48, 0.25, pl_nl);
                color += diffuse * vec3f(1.00, 0.34, 0.18) * rad_i * (term * 0.28);
                if (pl_nl > 0.0) {
                    // Subtle dual-lobe dermal oil sheen from local lamps/lanterns
                    let hp = normalize(pl + v);
                    let nhp = saturate(dot(n, hp));
                    let oa2 = 0.38 * 0.38 * 0.38 * 0.38;
                    let od = (nhp * oa2 - nhp) * nhp + 1.0;
                    let ondf = oa2 / (3.14159265 * od * od);
                    let oil_f_p = 0.034 * fifth(1.0 - saturate(dot(v, hp))) + 0.018;
                    color += rad_i * (ondf * oil_f_p * 0.055 * pl_nl);
                }
            }
        }
    }
    let haze = dot(a.to_eye, a.to_eye) * (0.013 * 0.013);
    let haze_col = select(horizon, frame.env_horizon.rgb, frame.env_params.x > 0.5);
    var linear = mix(color + scattered, haze_col, haze / (1.0 + haze));
    // Subtle ground-hugging atmospheric dawn mist (grounds stone plinths, ferns & feet in depth).
    let g_mist = exp(-max(world_y, 0.0) * 3.2) * (1.0 - exp(-cam_dist * 0.048)) * 0.24;
    if (g_mist > 0.001) {
        let mist_col = mix(haze_col * 0.58, vec3f(0.18, 0.23, 0.32), 0.35);
        linear = mix(linear, mist_col, clamp(g_mist, 0.0, 0.24));
    }
    return vec4f(fog_color(linear, -v, length(a.to_eye)), 1.0);
}

@fragment fn fs_surface(surface: Surface) -> @location(0) vec4f {
    let a = surface_angles(surface);
    var lit = 0.0;
    if a.nl > 0.0 {
        lit = visibility(shadow_position(surface.position, a.n, a.nl));
    }
    return shade_ex(surface, a, lit, surface.albedo_metal.rgb, true, false);
}

@fragment fn fs_soft_surface(surface: Surface) -> @location(0) vec4f {
    let a = surface_angles(surface);
    var lit = 0.0;
    if a.nl > 0.0 {
        lit = contact_visibility(shadow_position(surface.position, a.n, a.nl), a.n, a.nl);
    }
    return shade_ex(surface, a, lit, surface.albedo_metal.rgb, true, false);
}

@fragment fn fs_surface_mapped(input: MappedSurface) -> @location(0) vec4f {
    let surface = unmapped(input);
    let a = surface_angles(surface);
    var lit = 0.0;
    if a.nl > 0.0 {
        lit = visibility(shadow_position(surface.position, a.n, a.nl));
    }
    return shade(surface, a, lit, mapped_color(input));
}

@fragment fn fs_soft_surface_mapped(input: MappedSurface) -> @location(0) vec4f {
    let surface = unmapped(input);
    let a = surface_angles(surface);
    var lit = 0.0;
    if a.nl > 0.0 {
        lit = contact_visibility(shadow_position(surface.position, a.n, a.nl), a.n, a.nl);
    }
    return shade(surface, a, lit, mapped_color(input));
}

fn sample_masked(input: MappedSurface) -> vec3f {
    let pixel = textureSampleLevel(base_color_map, base_color_sampler, input.uv, 0.0);
    if !keeps_alpha(pixel.a) {
        discard;
    }
    return pixel.rgb * input.albedo_metal.rgb;
}

fn hair_alpha_coverage(pixel: vec4f, albedo_metal: vec4f, roughness: f32, _clip_xy: vec2f) -> vec4f {
    let is_green_foliage = pixel.g > pixel.r * 1.12 && pixel.g > pixel.b * 1.12;
    let is_hair_card = !is_green_foliage && albedo_metal.w < 0.01 && roughness >= 0.48 && roughness <= 0.68;
    if is_hair_card {
        // Pure hardware 4x MSAA alpha-to-coverage with ZERO stochastic stipple noise!
        // Clean silky strand edges without salt-and-pepper dots on skin or hair tips.
        if pixel.a < 0.20 {
            discard;
        }
        let a_cov = smoothstep(0.20, 0.72, pixel.a);
        return vec4f(pixel.rgb * albedo_metal.rgb, a_cov);
    }
    if !keeps_alpha(pixel.a) {
        discard;
    }
    return vec4f(pixel.rgb * albedo_metal.rgb, 1.0);
}

fn sample_masked_a2c(input: MappedSurface) -> vec4f {
    let pixel = textureSampleLevel(base_color_map, base_color_sampler, input.uv, 0.0);
    return hair_alpha_coverage(pixel, input.albedo_metal, input.roughness, input.clip.xy);
}

@fragment fn fs_surface_masked(input: MappedSurface) -> @location(0) vec4f {
    let m = sample_masked_a2c(input);
    let surface = unmapped(input);
    let a = surface_angles(surface);
    var lit = 0.0;
    if a.nl > 0.0 {
        lit = visibility(shadow_position(surface.position, a.n, a.nl));
    }
    return vec4f(shade_ex(surface, a, lit, m.rgb, false, true).rgb, m.a);
}

@fragment fn fs_soft_surface_masked(input: MappedSurface) -> @location(0) vec4f {
    let m = sample_masked_a2c(input);
    let surface = unmapped(input);
    let a = surface_angles(surface);
    var lit = 0.0;
    if a.nl > 0.0 {
        lit = contact_visibility(shadow_position(surface.position, a.n, a.nl), a.n, a.nl);
    }
    return vec4f(shade_ex(surface, a, lit, m.rgb, false, true).rgb, m.a);
}

// Normal data is uploaded as raw RGBA8Unorm: the PNG's RGB bytes are
// directions, even when its metadata declares sRGB. Reuse the color sampler.
@group(1) @binding(2) var normal_map: texture_2d<f32>;

struct NormalSurface {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(perspective, centroid) position: vec3f,
    @location(1) @interpolate(perspective, centroid) normal: vec3f,
    @location(2) @interpolate(flat) albedo_metal: vec4f,
    @location(3) @interpolate(flat) roughness: f32,
    @location(4) @interpolate(perspective, centroid) uv: vec2f,
    @location(5) @interpolate(perspective, centroid) tangent: vec3f,
    @location(6) @interpolate(flat) signed_scale: f32,
}

@vertex fn vs_surface_normal(
    @location(0) position: vec3f,
    @location(1) normal_rough: vec4f,
    @location(2) albedo_metal: vec4f,
    @location(3) uv: vec2f,
    @location(4) tangent_scale: vec4f,
) -> NormalSurface {
    return NormalSurface(frame.camera_clip * vec4f(position, 1.0), position,
        normal_rough.xyz, albedo_metal, normal_rough.w, uv, tangent_scale.xyz, tangent_scale.w);
}

fn normal_albedo(input: NormalSurface) -> vec3f {
    return input.albedo_metal.rgb * textureSample(base_color_map, base_color_sampler, input.uv).rgb;
}

fn perturb_normal(input: NormalSurface, base: Surface, geometry: Angles, raw_sample: vec3f) -> Angles {
    if input.signed_scale == 0.0 {
        return geometry;
    }
    let raw = raw_sample * 2.0 - 1.0;
    let n = normalize(base.normal);
    let t0 = normalize(input.tangent);
    let t = normalize(t0 - n * dot(n, t0));
    let b = cross(n, t) * sign(input.signed_scale);
    let scale = abs(input.signed_scale);
    let direction = normalize(t * (raw.x * scale) + b * (raw.y * scale) + n * max(raw.z, 0.05));
    var surface = base;
    surface.normal = direction;
    return surface_angles(surface);
}

fn authored_angles(input: NormalSurface, base: Surface, geometry: Angles) -> Angles {
    // Sample in uniform control flow so hardware trilinear/anisotropic LOD works.
    let raw_sample = textureSample(normal_map, base_color_sampler, input.uv).rgb;
    return perturb_normal(input, base, geometry, raw_sample);
}

fn authored_angles_masked(input: NormalSurface, base: Surface, geometry: Angles) -> Angles {
    let raw_sample = textureSampleLevel(normal_map, base_color_sampler, input.uv, 0.0).rgb;
    return perturb_normal(input, base, geometry, raw_sample);
}

@fragment fn fs_surface_normal(input: NormalSurface) -> @location(0) vec4f {
    let base = Surface(input.clip, input.position, input.normal, input.albedo_metal, input.roughness, 0u);
    let geometry = surface_angles(base);
    let a = authored_angles(input, base, geometry);
    let albedo = normal_albedo(input);
    var lit = 0.0;
    // Normal maps change shading, not receiver-plane bias or casting geometry.
    if a.nl > 0.0 && geometry.nl > 0.0 {
        lit = visibility(shadow_position(base.position, geometry.n, geometry.nl));
    }
    return shade(base, a, lit, albedo);
}

@fragment fn fs_soft_surface_normal(input: NormalSurface) -> @location(0) vec4f {
    let base = Surface(input.clip, input.position, input.normal, input.albedo_metal, input.roughness, 0u);
    let geometry = surface_angles(base);
    let a = authored_angles(input, base, geometry);
    let albedo = normal_albedo(input);
    var lit = 0.0;
    if a.nl > 0.0 && geometry.nl > 0.0 {
        lit = contact_visibility(shadow_position(base.position, geometry.n, geometry.nl), geometry.n, geometry.nl);
    }
    return shade(base, a, lit, albedo);
}

// Camera-only MASK + normal variant using hardware 4x MSAA alpha-to-coverage
// and IGN stochastic hair feathering for silky wispy tips & baby hair.
fn masked_normal_a2c(input: NormalSurface) -> vec4f {
    let pixel = textureSampleLevel(base_color_map, base_color_sampler, input.uv, 0.0);
    return hair_alpha_coverage(pixel, input.albedo_metal, input.roughness, input.clip.xy);
}

@fragment fn fs_surface_masked_normal(input: NormalSurface) -> @location(0) vec4f {
    let m = masked_normal_a2c(input);
    let base = Surface(input.clip, input.position, input.normal, input.albedo_metal, input.roughness, 0u);
    let geometry = surface_angles(base);
    let a = authored_angles_masked(input, base, geometry);
    var lit = 0.0;
    if a.nl > 0.0 && geometry.nl > 0.0 {
        lit = visibility(shadow_position(base.position, geometry.n, geometry.nl));
    }
    return vec4f(shade_ex(base, a, lit, m.rgb, false, true).rgb, m.a);
}

@fragment fn fs_soft_surface_masked_normal(input: NormalSurface) -> @location(0) vec4f {
    let m = masked_normal_a2c(input);
    let base = Surface(input.clip, input.position, input.normal, input.albedo_metal, input.roughness, 0u);
    let geometry = surface_angles(base);
    let a = authored_angles_masked(input, base, geometry);
    var lit = 0.0;
    if a.nl > 0.0 && geometry.nl > 0.0 {
        lit = contact_visibility(shadow_position(base.position, geometry.n, geometry.nl), geometry.n, geometry.nl);
    }
    return vec4f(shade_ex(base, a, lit, m.rgb, false, true).rgb, m.a);
}

// Metallicity and roughness use raw G/B, not the base-color transfer
// function. Multiply the existing packed factors before the GPU BRDF floor.
@group(1) @binding(3) var metallic_roughness_map: texture_2d<f32>;

fn metallic_roughness(surface: Surface, uv: vec2f) -> Surface {
    let data = textureSample(metallic_roughness_map, base_color_sampler, uv).gb;
    var material = surface;
    material.roughness *= data.x;
    material.albedo_metal.w *= data.y;
    return material;
}

fn metallic_roughness_masked(surface: Surface, uv: vec2f) -> Surface {
    let data = textureSampleLevel(metallic_roughness_map, base_color_sampler, uv, 0.0).gb;
    var material = surface;
    material.roughness *= data.x;
    material.albedo_metal.w *= data.y;
    return material;
}

@fragment fn fs_surface_metallic(input: MappedSurface) -> @location(0) vec4f {
    let base = unmapped(input);
    let a = surface_angles(base);
    let material = metallic_roughness(base, input.uv);
    let albedo = mapped_color_pbr(input);
    var lit = 0.0;
    if a.nl > 0.0 {
        lit = visibility(shadow_position(base.position, a.n, a.nl));
    }
    return shade(material, a, lit, albedo);
}

@fragment fn fs_soft_surface_metallic(input: MappedSurface) -> @location(0) vec4f {
    let base = unmapped(input);
    let a = surface_angles(base);
    let material = metallic_roughness(base, input.uv);
    let albedo = mapped_color_pbr(input);
    var lit = 0.0;
    if a.nl > 0.0 {
        lit = contact_visibility(shadow_position(base.position, a.n, a.nl), a.n, a.nl);
    }
    return shade(material, a, lit, albedo);
}

@fragment fn fs_surface_normal_metallic(input: NormalSurface) -> @location(0) vec4f {
    let base = Surface(input.clip, input.position, input.normal, input.albedo_metal, input.roughness, 0u);
    let geometry = surface_angles(base);
    let a = authored_angles(input, base, geometry);
    let material = metallic_roughness(base, input.uv);
    let albedo = normal_albedo(input);
    var lit = 0.0;
    if a.nl > 0.0 && geometry.nl > 0.0 {
        lit = visibility(shadow_position(base.position, geometry.n, geometry.nl));
    }
    return shade(material, a, lit, albedo);
}

@fragment fn fs_soft_surface_normal_metallic(input: NormalSurface) -> @location(0) vec4f {
    let base = Surface(input.clip, input.position, input.normal, input.albedo_metal, input.roughness, 0u);
    let geometry = surface_angles(base);
    let a = authored_angles(input, base, geometry);
    let material = metallic_roughness(base, input.uv);
    let albedo = normal_albedo(input);
    var lit = 0.0;
    if a.nl > 0.0 && geometry.nl > 0.0 {
        lit = contact_visibility(shadow_position(base.position, geometry.n, geometry.nl), geometry.n, geometry.nl);
    }
    return shade(material, a, lit, albedo);
}

@fragment fn fs_mask_metallic(input: MappedSurface) -> @location(0) vec4f {
    let base = sample_masked(input);
    let surface = unmapped(input);
    let a = surface_angles(surface);
    var lit = 0.0;
    if a.nl > 0.0 {
        lit = visibility(shadow_position(surface.position, a.n, a.nl));
    }
    return shade(metallic_roughness_masked(surface, input.uv), a, lit, base);
}

@fragment fn fs_soft_mask_metallic(input: MappedSurface) -> @location(0) vec4f {
    let base = sample_masked(input);
    let surface = unmapped(input);
    let a = surface_angles(surface);
    var lit = 0.0;
    if a.nl > 0.0 {
        lit = contact_visibility(shadow_position(surface.position, a.n, a.nl), a.n, a.nl);
    }
    return shade(metallic_roughness_masked(surface, input.uv), a, lit, base);
}

@fragment fn fs_mask_normal_metallic(input: NormalSurface) -> @location(0) vec4f {
    let m = masked_normal_a2c(input);
    let base = Surface(input.clip, input.position, input.normal, input.albedo_metal, input.roughness, 0u);
    let geometry = surface_angles(base);
    let a = authored_angles_masked(input, base, geometry);
    var lit = 0.0;
    if a.nl > 0.0 && geometry.nl > 0.0 {
        lit = visibility(shadow_position(base.position, geometry.n, geometry.nl));
    }
    return vec4f(shade_ex(metallic_roughness_masked(base, input.uv), a, lit, m.rgb, false, true).rgb, m.a);
}

@fragment fn fs_soft_mask_normal_metallic(input: NormalSurface) -> @location(0) vec4f {
    let m = masked_normal_a2c(input);
    let base = Surface(input.clip, input.position, input.normal, input.albedo_metal, input.roughness, 0u);
    let geometry = surface_angles(base);
    let a = authored_angles_masked(input, base, geometry);
    var lit = 0.0;
    if a.nl > 0.0 && geometry.nl > 0.0 {
        lit = contact_visibility(shadow_position(base.position, geometry.n, geometry.nl), geometry.n, geometry.nl);
    }
    return vec4f(shade_ex(metallic_roughness_masked(base, input.uv), a, lit, m.rgb, false, true).rgb, m.a);
}
