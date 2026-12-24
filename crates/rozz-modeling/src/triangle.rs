//! One padded chart per triangle. All charts share a square grid; each triangle
//! is laid flat isometrically (up to uniform scale), without assuming planarity of the mesh.
pub fn triangle_chart(
    p: [[f64; 3]; 3],
    face: usize,
    count: usize,
) -> Result<[[f32; 2]; 3], &'static str> {
    if !(1..=16_384).contains(&count)
        || face >= count
        || p.iter()
            .flatten()
            .any(|v| !v.is_finite() || v.abs() > 8192.)
    {
        return Err("invalid UV face or chart budget");
    }
    let edge = |i: usize, j: usize| -> [f64; 3] { std::array::from_fn(|k| p[j][k] - p[i][k]) };
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let i = (0..3)
        .max_by(|&a, &b| {
            let ea = edge(a, (a + 1) % 3);
            let eb = edge(b, (b + 1) % 3);
            dot(ea, ea).total_cmp(&dot(eb, eb))
        })
        .unwrap_or(0);
    let j = (i + 1) % 3;
    let k = (i + 2) % 3;
    let u = edge(i, j);
    let v = edge(i, k);
    let len2 = dot(u, u);
    let cross = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let h = dot(cross, cross).sqrt() / len2;
    if !(h > 0. && h.is_finite()) {
        return Err("degenerate geometry");
    }
    let px = dot(u, v) / len2;
    let cols = (count as f64).sqrt().ceil() as usize;
    let inv = 1. / cols as f64;
    let gy = (face / cols) as f64;
    let gx = (face % cols) as f64;
    let map = |x: f64, y: f64| {
        [
            ((gx + 0.0625 + 0.875 * x) * inv) as f32,
            ((gy + 0.5 + 0.875 * (y - h * 0.5)) * inv) as f32,
        ]
    };
    let mut result = [[0.; 2]; 3];
    result[i] = map(0., 0.);
    result[j] = map(1., 0.);
    result[k] = map(px, h);
    let [a, b, c] = result.map(|v| v.map(f64::from));
    if (b[0] - a[0]) * (c[1] - a[1]) <= (c[0] - a[0]) * (b[1] - a[1]) {
        return Err("triangle chart collapses at saved f32 precision");
    }
    Ok(result)
}
