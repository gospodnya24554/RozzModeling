//! Closed admitted R2 Bo travel profile. No retargeting or edits.
use super::*;

const BYTES: usize = 1_660_968;
const CRC32: u32 = 0xf897_fcfa;
// Independently read f32 words at each exact authored Walk key in the supplied
// travel source: [seconds, root local X, root local Y, root local Z].
const WALK_ROOT: [[u32; 4]; 48] = [
    [0x00000000, 0xbc187104, 0x3f56e5c3, 0xbe4886b9],
    [0x3ccdabe7, 0xbb90f516, 0x3f57c075, 0xbe2ed3b8],
    [0x3d4dabe7, 0x39f2cea6, 0x3f5a20ef, 0xbe15234e],
    [0x3d9a40ed, 0x3babc705, 0x3f5bfd5b, 0xbdf73982],
    [0x3dcdabe7, 0x3c20b3dc, 0x3f5d3f28, 0xbdc4c8ba],
    [0x3e008b70, 0x3c66823a, 0x3f5e632a, 0xbd9331c3],
    [0x3e1a40ed, 0x3c930394, 0x3f5fa59e, 0xbd454540],
    [0x3e33f66a, 0x3caf1fb8, 0x3f60ef4e, 0xbcccda4f],
    [0x3e4dabe7, 0x3cc73746, 0x3f622933, 0xbb1e8664],
    [0x3e676164, 0x3cdb0e94, 0x3f633d53, 0x3ca0cc54],
    [0x3e808b70, 0x3cea8a0c, 0x3f64178d, 0x3d28c3e8],
    [0x3e8d662f, 0x3cf5aa33, 0x3f64a86e, 0x3d7f998e],
    [0x3e9a40ed, 0x3cfc868e, 0x3f64e5c1, 0x3daab5ce],
    [0x3ea71bab, 0x3cff47f6, 0x3f64cb2f, 0x3dd5688b],
    [0x3eb3f66a, 0x3cfe22b9, 0x3f645a9e, 0x3e001a2f],
    [0x3ec0d128, 0x3cf95110, 0x3f639c14, 0x3e15b369],
    [0x3ecdabe7, 0x3cf10e4d, 0x3f629d30, 0x3e2ba31c],
    [0x3eda86a5, 0x3ce5932b, 0x3f61700f, 0x3e420642],
    [0x3ee76164, 0x3cd7136c, 0x3f602967, 0x3e58f1aa],
    [0x3ef43c22, 0x3cc5bd00, 0x3f5ed6ae, 0x3e70706c],
    [0x3f008b70, 0x3cb1b89d, 0x3f5cf582, 0x3e844197],
    [0x3f06f8cf, 0x3c9b2bc3, 0x3f5a3272, 0x3e909006],
    [0x3f0d662f, 0x3c823be6, 0x3f5789e6, 0x3e9d19ae],
    [0x3f13d38e, 0x3c4e24f1, 0x3f5707bf, 0x3ea9d07d],
    [0x3f1a40ed, 0x3c13c279, 0x3f589fc4, 0x3eb6a330],
    [0x3f20ae4c, 0x3bab9ae7, 0x3f5a8285, 0x3ec37e88],
    [0x3f271bab, 0x3aa72236, 0x3f5bce5f, 0x3ed04eab],
    [0x3f2d890b, 0xbb38cd48, 0x3f5cbf37, 0x3edd0088],
    [0x3f33f66a, 0xbbe5113f, 0x3f5dcbfa, 0x3ee98333],
    [0x3f3a63c9, 0xbc36ffca, 0x3f5f0206, 0x3ef5c91f],
    [0x3f40d128, 0xbc7a54be, 0x3f604b0a, 0x3f00e487],
    [0x3f473e88, 0xbc9d90ec, 0x3f618fc8, 0x3f06bf5e],
    [0x3f4dabe7, 0xbcbbf4d6, 0x3f62b987, 0x3f0c7595],
    [0x3f541946, 0xbcd7920f, 0x3f63b2cc, 0x3f120a47],
    [0x3f5a86a5, 0xbcefa6b1, 0x3f6469ed, 0x3f1782f1],
    [0x3f60f404, 0xbd01bda4, 0x3f64d1f2, 0x3f1ce70f],
    [0x3f676164, 0xbd0935a6, 0x3f64e37c, 0x3f223f92],
    [0x3f6dcec3, 0xbd0df6ac, 0x3f649d4b, 0x3f27963d],
    [0x3f743c22, 0xbd0fcd41, 0x3f64045d, 0x3f2cf4f5],
    [0x3f7aa981, 0xbd0e9a3a, 0x3f632395, 0x3f32650f],
    [0x3f808b70, 0xbd0a54dd, 0x3f620af7, 0x3f37eea0],
    [0x3f83c220, 0xbd030c0e, 0x3f60ce6c, 0x3f3d97f1],
    [0x3f86f8cf, 0xbcf1ccc6, 0x3f5f83f3, 0x3f436505],
    [0x3f8a2f7f, 0xbcd8420e, 0x3f5e1691, 0x3f49575c],
    [0x3f8d662f, 0xbcba1b49, 0x3f5bdf2d, 0x3f4f6dc9],
    [0x3f909cde, 0xbc981e88, 0x3f588861, 0x3f55a490],
    [0x3f93d38e, 0xbc665941, 0x3f560b12, 0x3f5bf5ac],
    [0x3f970a3d, 0xbc187104, 0x3f56e5c3, 0x3f625933],
];

const SHOE_ROOTS: [(usize, &str); 9] = [
    (3, "Footwear.Body"),
    (14, "Footwear.Sole.-1"),
    (15, "Footwear.Stitch.-1.0"),
    (16, "Footwear.Stitch.-1.1"),
    (17, "Footwear.Stitch.-1.2"),
    (18, "Footwear.Sole.1"),
    (19, "Footwear.Stitch.1.0"),
    (20, "Footwear.Stitch.1.1"),
    (21, "Footwear.Stitch.1.2"),
];

impl<'a> PreparedClip<'a, DIRECT_MAX_NODES> {
    pub(in super::super::super) fn from_person_place_bo(bytes: &'a [u8]) -> Result<Self> {
        let scope = || {
            error(
                "person_place_actor_scope",
                "--asset",
                "expected the bounded R2 Bo travel rig and original authored Walk",
            )
        };
        // This is a quick exact-file check for accidental substitutions, not
        // an authentication mechanism. All admitted buffers still pass the
        // strict direct parser and the relevant structure/motion checks.
        if bytes.len() != BYTES || crc32fast::hash(bytes) != CRC32 {
            return Err(scope());
        }
        let parsed = DirectProfile::new_bounded(bytes, DIRECT_MAX_INPUT)?;
        let (open, layout) = parsed.open_direct()?;
        let nodes = &parsed.doc.nodes;
        if layout.nodes != 203
            || layout.material_slots != 18
            || !layout.mesh_root_order.iter().copied().eq(163..203)
            || open.skin.skeleton != 0
            || !open.skin.joints.iter().copied().eq(0..163)
            || nodes[0].name.as_deref() != Some("root")
            || SHOE_ROOTS.iter().any(|&(mesh, label)| {
                nodes[layout.mesh_root_order[mesh]].name.as_deref() != Some(label)
                    || nodes
                        .iter()
                        .filter(|n| n.name.as_deref() == Some(label))
                        .count()
                        != 1
            })
        {
            return Err(scope());
        }
        let rig = DirectViewRig::from_open(open, "Walk")?;
        let clip = rig.base();
        let other = rig.timeline(ViewClipSlot::Other).ok_or_else(scope)?;
        if !clip.is_walk_run_pair()
            || other.name != "Run"
            || other.times.count != 33
            || clip.vertices() != 25_381
            || clip.triangles() != 48_789
            || clip.times.count != WALK_ROOT.len()
            || clip.tracks.len() != 14
        {
            return Err(scope());
        }
        let root = clip
            .tracks
            .iter()
            .find(|t| t.node == 0 && t.role == Role::Translation)
            .ok_or_else(scope)?;
        if root.output.count != WALK_ROOT.len()
            || !WALK_ROOT.iter().enumerate().all(|(i, row)| {
                let [x, y, z] = root.output.float::<3>(i).map(f32::to_bits);
                *row == [clip.times.float::<1>(i)[0].to_bits(), x, y, z]
            })
        {
            return Err(scope());
        }
        Ok(rig.initial)
    }
}
