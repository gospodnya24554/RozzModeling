@group(0) @binding(4) var world: acceleration_structure;

fn trace(o: vec3f, d: vec3f) -> Hit {
    var q: ray_query;
    rayQueryInitialize(&q, world, RayDesc(0u, 255u, bias(o)*0.3, 100000.0, o, d));
    // All triangles in this BLAS are opaque. Complete traversal before reading.
    while rayQueryProceed(&q) {}
    let h = rayQueryGetCommittedIntersection(&q);
    if h.kind == 0u { return miss(); }
    return Hit(h.t, h.primitive_index, h.barycentrics);
}
