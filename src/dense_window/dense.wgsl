struct Frame {
    clip: mat4x4f,
    eye: vec4f,
    key: vec4f,
    cursor: vec4f, // x, y, radius in client px, header height
    tint: vec4f,
};
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var clay: texture_2d<f32>;
@group(0) @binding(2) var chrome: texture_2d<f32>;

struct Vertex {
    @builtin(position) clip: vec4f,
    @location(0) point: vec3f,
    @location(1) normal: vec3f,
};
@vertex fn model(@location(0) pos: vec3f, @location(1) n: vec3f) -> Vertex {
    var out: Vertex;
    out.clip = frame.clip * vec4f(pos, 1.);
    out.point = pos;
    out.normal = n;
    return out;
}

// Camera-relative studio light, warm diffuse clay and a cool grazing rim.
@fragment fn shade(in: Vertex) -> @location(0) vec4f {
    let v = normalize(frame.eye.xyz - in.point);
    let nn = select(v, in.normal, dot(in.normal, in.normal) > 1e-8);
    let n = normalize(nn) * select(-1., 1., dot(nn, v) >= 0.);
    let l = frame.key.xyz;
    let diffuse = max(dot(n, l), 0.);
    let sheen = pow(max(dot(n, normalize(l + v)), 0.), 40.);
    let rim = pow(1. - clamp(dot(n, v), 0., 1.), 3.);
    let fill = vec3f(.09, .11, .14) * (.8 + .35 * n.y);
    let warm = vec3f(.65, .49, .36) * diffuse;
    return vec4f(fill + warm + .2 * sheen + rim * vec3f(.13, .22, .29), 1.);
}

@vertex fn screen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(2. * p - 1., 0., 1.);
}
@fragment fn compose(@builtin(position) p: vec4f) -> @location(0) vec4f {
    let coord = vec2i(p.xy);
    if p.y < frame.cursor.w {
        return textureLoad(chrome, coord, 0);
    }
    let base = textureLoad(clay, coord, 0);
    let y = p.y / f32(textureDimensions(clay).y);
    var rgb = mix(mix(vec3f(.040, .052, .070), vec3f(.011, .016, .025), y), base.rgb, base.a);
    if frame.cursor.z > 0. {
        let d = distance(p.xy, frame.cursor.xy);
        let edge = abs(d - frame.cursor.z);
        rgb = mix(rgb, frame.tint.rgb, .12 * (1. - smoothstep(0., frame.cursor.z, d)));
        rgb = mix(rgb, vec3f(.01), .85 * (1. - smoothstep(1.3, 2.6, edge)));
        rgb = mix(rgb, frame.tint.rgb, 1. - smoothstep(.5, 1.5, min(edge, d)));
    }
    return vec4f(rgb, 1.);
}
