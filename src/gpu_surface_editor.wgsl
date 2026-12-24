@group(0) @binding(0) var scene: texture_2d<f32>;
// Uploaded native words are 0x00RRGGBB; the upper byte is 255 only for holes.
@group(0) @binding(1) var chrome: texture_2d<f32>;
@group(0) @binding(2) var<uniform> viewport: vec4<u32>;

@vertex
fn vs_present(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
    let positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[vertex], 0.0, 1.0);
}

@fragment
fn fs_editor(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let p = vec2u(pixel.xy);
    let ui = textureLoad(chrome, vec2i(p), 0);
    if ui.a > 0.5 && all(p >= viewport.xy) && all(p < viewport.xy + viewport.zw) {
        let source = (p - viewport.xy) * textureDimensions(scene) / viewport.zw;
        return vec4f(textureLoad(scene, vec2i(source), 0).rgb, 1.0);
    }
    return vec4f(ui.bgr, 1.0);
}
