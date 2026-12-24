// Both views are sRGB. Load the linear RGB of the exact corresponding source
// texel; the surface format encodes it once. No scaling/filtering or tone map.
@group(0) @binding(0) var source: texture_2d<f32>;

@vertex
fn vs_present(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
    let positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[vertex], 0.0, 1.0);
}

@fragment
fn fs_present(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    return vec4f(textureLoad(source, vec2i(pixel.xy), 0).rgb, 1.0);
}
