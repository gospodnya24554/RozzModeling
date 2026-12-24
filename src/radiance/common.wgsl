// A camera-independent, ping-ponged cache transports diffuse radiance between
// surfaces. Primary visibility and the first bounce stay at pixel resolution.
struct Params {
    size: vec4f, eye: vec4f, forward: vec4f, right: vec4f, up: vec4f,
    sun: vec4f, energy: vec4f, controls: vec4f
}
struct Vertex { pos: vec4f, normal: vec4f, color: vec4f }
struct Hit { t: f32, prim: u32, uv: vec2f }
struct Surface { p: vec3f, n: vec3f, kd: vec3f, f0: vec3f, rough: f32 }
@group(0) @binding(0) var<uniform> cfg: Params;
@group(0) @binding(1) var<storage, read> verts: array<Vertex>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> image: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> even: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> odd: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> guide: array<vec4f>;
const PI = 3.14159265359;
const NO_HIT = 0xffffffffu;
fn miss() -> Hit { return Hit(100000.0, NO_HIT, vec2f(0.0)); }
fn bias(p: vec3f) -> f32 { return max(0.000035, max(abs(p.x),max(abs(p.y),abs(p.z)))*0.000002); }
fn ids(id: u32) -> vec3u {
    let i = id*3u;
    return vec3u(indices[i],indices[i+1u],indices[i+2u]);
}
// TRAVERSAL
fn hash(x: u32) -> u32 {
    var y = (x^(x>>16u))*0x7feb352du;
    y = (y^(y>>15u))*0x846ca68bu;
    return y^(y>>16u);
}
fn samples(key: u32, step: f32) -> vec2f {
    let shift = vec2f(vec2u(hash(key),hash(key+0x9e3779b9u))>>vec2u(8u))*(1.0/16777216.0);
    return fract(shift + step*vec2f(0.754877666,0.569840296));
}
fn basis(n: vec3f) -> mat3x3f {
    let x = normalize(cross(select(vec3f(0,1,0),vec3f(1,0,0),abs(n.y)>0.9),n));
    return mat3x3f(x,cross(n,x),n);
}
fn disk(s: vec2f) -> vec2f {
    let phi = 2.0*PI*s.x;
    return sqrt(s.y)*vec2f(cos(phi),sin(phi));
}
fn hemisphere(n: vec3f,s: vec2f) -> vec3f {
    return basis(n)*vec3f(disk(s),sqrt(max(0.0,1.0-s.y)));
}
fn sky(d:vec3f) -> vec3f {
    return mix(vec3f(0.77,0.79,0.84),vec3f(0.24,0.46,0.90),sqrt(max(0.0,d.y))) *
           cfg.energy.w * (0.25+0.75*smoothstep(-0.2,0.2,d.y));
}
fn weights(h: Hit) -> vec3f { return vec3f(1.0-h.uv.x-h.uv.y,h.uv); }
fn surface(h: Hit, o: vec3f, d: vec3f) -> Surface {
    let tri = ids(h.prim);
    let a=verts[tri.x]; let b=verts[tri.y]; let c=verts[tri.z];
    let w=weights(h);
    let col=a.color.rgb*w.x+b.color.rgb*w.y+c.color.rgb*w.z;
    let metal=a.normal.w;
    let normal = a.normal.xyz*w.x+b.normal.xyz*w.y+c.normal.xyz*w.z;
    var n=normalize(select(cross(b.pos.xyz-a.pos.xyz,c.pos.xyz-a.pos.xyz),normal,dot(normal,normal)>1e-10));
    n=select(n,-n,dot(n,d)>0.0);
    let p=o+h.t*d;
    return Surface(p+n*bias(p),n,col*(1.0-metal)*0.96,mix(vec3f(0.04),col,metal),max(0.045,a.pos.w));
}
fn sun_dir(key:u32) -> vec3f {
    return normalize(basis(cfg.sun.xyz)*vec3f(disk(samples(key,cfg.size.w))*cfg.sun.w,1.0));
}
fn visible(s:Surface,l:vec3f) -> f32 {
    let nl=dot(s.n,l);
    if nl<=0.0 { return 0.0; }
    return select(0.0,nl,trace(s.p,l).prim==NO_HIT);
}
fn load_cache(i:u32, use_even:bool) -> vec3f {
    if use_even { return even[i].rgb; }
    return odd[i].rgb;
}
fn bounced(o:vec3f, d:vec3f, key:u32, use_even:bool) -> vec3f {
    let h=trace(o,d);
    if h.prim==NO_HIT { return sky(d); }
    let s=surface(h,o,d);
    let tri=ids(h.prim);
    let w=weights(h);
    let incoming = load_cache(tri.x,use_even)*w.x + load_cache(tri.y,use_even)*w.y + load_cache(tri.z,use_even)*w.z;
    return s.kd * (cfg.energy.rgb*(visible(s,sun_dir(key))/PI) + incoming);
}
@compute @workgroup_size(64)
fn update_cache(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x;
    if i>=arrayLength(&verts) { return; }
    let v=verts[i];
    let p=v.pos.xyz;
    let n=v.normal.xyz;
    let to_even=(u32(cfg.size.w)&1u)==0u;
    let key=hash(i+219u);
    let d=hemisphere(n,samples(key,cfg.size.w));
    // When the light changes the host resets the iteration. The first
    // iteration must never depend on the stale cache, even indirectly.
    var value=vec3f(0.0);
    if cfg.size.w>0.0 {
        let sample_value=bounced(p+n*bias(p),d,key+7u,!to_even);
        value=mix(load_cache(i,!to_even),sample_value,1.0/min(48.0,cfg.size.w));
    }
    if to_even { even[i]=vec4f(value,1); } else { odd[i]=vec4f(value,1); }
}
fn fresnel(f0:vec3f, c:f32) -> vec3f {
    return f0+(1.0-f0)*pow(clamp(1.0-c,0.0,1.0),5.0);
}
fn smith(nv:f32,a2:f32) -> f32 {
    return 2.0*nv/(nv+sqrt(a2+(1.0-a2)*nv*nv));
}
fn lighting(s:Surface, v:vec3f, key:u32) -> vec3f {
    let l=sun_dir(key);
    let nv=max(dot(s.n,v),0.0001);
    let a=s.rough*s.rough;
    let a2=a*a;
    let nl=visible(s,l);
    var result=vec3f(0);
    if nl>0.0 {
        let h=normalize(l+v);
        let nh=max(dot(s.n,h),0.0);
        let f=fresnel(s.f0,dot(h,v));
        let den=nh*nh*(a2-1.0)+1.0;
        let spec=f*smith(nl,a2)*smith(nv,a2)*a2/max(1e-8,4.0*nv*nl*den*den);
        result=cfg.energy.rgb*(nl/PI)*(s.kd+spec);
    }
    let current=(u32(cfg.size.w)&1u)==0u;
    if cfg.controls.x>0.0 && any(s.kd>vec3f(0.0)) {
        let diffuse=hemisphere(s.n,samples(key+1u,cfg.size.z));
        result+=s.kd*bounced(s.p,diffuse,key+2u,current);
    }
    // GGX half-vector importance sampling. D and the reflection Jacobian
    // cancel against the sampling density, leaving F G V.H / (N.V N.H).
    let xi=samples(key+3u,cfg.size.z);
    let nh=sqrt((1.0-xi.y)/max(1e-8,1.0+(a2-1.0)*xi.y));
    let h=basis(s.n)*vec3f(disk(vec2f(xi.x,max(0.0,1.0-nh*nh))),nh);
    let r=reflect(-v,h);
    let nr=dot(s.n,r);
    if nr>0.0 && cfg.controls.y>0.0 {
        let vh=max(0.0,dot(v,h));
        let weight=smith(nr,a2)*smith(nv,a2)*vh/max(nv*nh,1e-7);
        result+=fresnel(s.f0,vh)*min(weight,8.0)*bounced(s.p,r,key+4u,current);
    }
    return min(result,vec3f(64.0));
}
@compute @workgroup_size(8,8)
fn render(@builtin(global_invocation_id) gid:vec3u) {
    if any(gid.xy>=vec2u(cfg.size.xy)) { return; }
    let i=gid.x+gid.y*u32(cfg.size.x);
    let key=hash(i);
    let offset=select(samples(key+5u,cfg.size.z),vec2f(0.5),cfg.size.z==0.0);
    let uv=(vec2f(gid.xy)+offset)/cfg.size.xy*2.0-1.0;
    let d=normalize(cfg.forward.xyz+uv.x*cfg.right.xyz-uv.y*cfg.up.xyz);
    let h=trace(cfg.eye.xyz,d);
    var color=sky(d);
    var g=vec4f(0.0);
    if h.prim!=NO_HIT {
        let s=surface(h,cfg.eye.xyz,d);
        color=lighting(s,-d,key);
        g=vec4f(s.n,h.t);
    }
    if cfg.size.z==0.0 {
        guide[i]=g;
        image[i]=vec4f(color,1.0);
    } else {
        image[i]=vec4f(mix(image[i].rgb,color,1.0/(cfg.size.z+1.0)),1.0);
    }
}
