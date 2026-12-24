use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize as A, Ordering::SeqCst as O};

static LIVE: A = A::new(0);
static PEAK: A = A::new(0);
static WORLD: A = A::new(0);
static TRACER: A = A::new(0);
struct Count;
#[global_allocator]
static COUNT: Count = Count;
fn add(n: usize) { let now = LIVE.fetch_add(n, O) + n; PEAK.fetch_max(now, O); }
fn freed(p: *mut u8) {
    for slot in [&WORLD, &TRACER] {
        if slot.load(O) == p as usize { slot.store(0, O); }
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l); if !p.is_null() { add(l.size()); } p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l); if !p.is_null() { add(l.size()); } p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        freed(p); LIVE.fetch_sub(l.size(), O); System.dealloc(p,l);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = System.realloc(p,l,n);
        if !q.is_null() {
            if q != p { freed(p); }
            if n >= l.size() { add(n-l.size()); } else { LIVE.fetch_sub(l.size()-n,O); }
        }
        q
    }
}
fn stage(name: &str) {
    let v = LIVE.load(O);
    let pk = PEAK.swap(v,O);
    eprintln!("PHASE {name} {v} {pk} {} {}", WORLD.load(O) != 0, TRACER.load(O) != 0);
}
pub fn build(world: &crate::scene::Generated) {
    let m = world.meshes.iter().max_by_key(|m| m.vertices.len()).unwrap();
    assert!(!m.vertices.is_empty());
    WORLD.store(m.vertices.as_ptr() as usize, O); stage("build");
}
pub fn frame<T>(normals: &[T]) {
    assert!(!normals.is_empty());
    TRACER.store(normals.as_ptr() as usize,O); stage("frame");
}
pub fn encode() { stage("encode"); }
