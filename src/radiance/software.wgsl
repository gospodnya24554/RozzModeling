// Threaded binary tree. The next node is the left child on hit, otherwise
// the escape offset takes us past the subtree, including for a leaf.
struct Node { lo: vec3f, escape: u32, hi: vec3f, count: u32, tris: vec4u }
@group(0) @binding(4) var<storage, read> nodes: array<Node>;

fn trace(o: vec3f, d: vec3f) -> Hit {
    var hit = miss();
    let inv = 1.0 / select(d, vec3f(1e-20), abs(d) < vec3f(1e-20));
    let tmin = bias(o) * 0.3;
    var at = 0u;
    while at < arrayLength(&nodes) {
        let node = nodes[at];
        let a = (node.lo-o)*inv;
        let b = (node.hi-o)*inv;
        let near = min(a,b);
        let far = max(a,b);
        if max(max(near.x,near.y),max(tmin,near.z)) > min(min(far.x,far.y),min(hit.t,far.z)) {
            at = node.escape;
            continue;
        }
        at++;
        for (var k=0u; k<node.count; k++) {
            let id = node.tris[k];
            let tri = ids(id);
            let p = verts[tri.x].pos.xyz;
            let e = verts[tri.y].pos.xyz-p;
            let f = verts[tri.z].pos.xyz-p;
            let q = cross(d,f);
            let det = dot(e,q);
            if abs(det) < 1e-18 { continue; }
            let v = o-p;
            let u = dot(v,q)/det;
            let r = cross(v,e);
            let w = dot(d,r)/det;
            let t = dot(f,r)/det;
            if u>=0.0 && w>=0.0 && u+w<=1.0 && t>=tmin && t<hit.t {
                hit = Hit(t,id,vec2f(u,w));
            }
        }
    }
    return hit;
}
