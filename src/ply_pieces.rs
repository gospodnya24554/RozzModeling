//! Explicit geometry-only PLY pieces. The PKWARE APPNOTE classic STORE
//! container publishes a single result; each member remains ordinary PLY.
use crate::{
    error, output, ply, read_bytes,
    scene::{Geometry, Scene, MAX_OBJECTS, MAX_SCENE_BYTES, MAX_TRIANGLES, MAX_VERTICES},
    Result, SceneError,
};
use serde::Serialize;
use serde_json::json;
use std::{
    fs::{self, File},
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

const COMMAND: &str = "export-ply-pieces";
const MANIFEST: &str = "manifest.json";
const SCHEMA: &str = "rozz-ply-pieces-v1";
const SCOPE: &str = "geometry_only";
const CAP: usize = 16 * 1024 * 1024;
const WARNINGS: [&str; 2] = [
    "PLY pieces contain geometry only; scalar materials, camera and lighting are not exported.",
    "PLY texture coordinates use lower-left s/t and one float32 1-v reflection; the round-trip can round.",
];

#[derive(Serialize)]
struct Piece<'a> {
    ordinal: usize,
    object_id: &'a str,
    file: String,
    vertices: usize,
    triangles: usize,
    normals: bool,
    uv: bool,
}

#[derive(Serialize)]
struct Manifest<'a> {
    schema: &'static str,
    scope: &'static str,
    coordinates: &'static str,
    pieces: &'a [Piece<'a>],
    warnings: &'static [&'static str],
}

fn suffix(value: &str, required: &str) -> bool {
    value
        .get(value.len().saturating_sub(required.len())..)
        .is_some_and(|actual| actual.eq_ignore_ascii_case(required))
}

fn arguments(args: &[String]) -> Result<(&Path, &Path)> {
    let mut scene = None;
    let mut out = None;
    if args.len() != 4 {
        return Err(error(
            "usage",
            COMMAND,
            "expected --scene FILE.json --out NEW.ply.zip",
        ));
    }
    for pair in args.as_chunks::<2>().0 {
        let ((slot, ending), flag) = match pair[0].as_str() {
            "--scene" => ((&mut scene, ".json"), "--scene"),
            "--out" => ((&mut out, ".ply.zip"), "--out"),
            _ => {
                return Err(error(
                    "usage",
                    COMMAND,
                    "expected --scene FILE.json --out NEW.ply.zip",
                ))
            }
        };
        if slot.is_some() || pair[1].starts_with("--") || !suffix(&pair[1], ending) {
            return Err(error(
                "usage",
                flag,
                format!("expected one local {ending} file"),
            ));
        }
        *slot = Some(Path::new(&pair[1]));
    }
    Ok((
        scene.ok_or_else(|| error("usage", "--scene", "expected a native JSON scene"))?,
        out.ok_or_else(|| error("usage", "--out", "expected a new .ply.zip file"))?,
    ))
}

fn occupied(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(error(
            "output_conflict",
            "--out",
            "destination already exists",
        )),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(error("output_io", "--out", e)),
    }
}

fn check_scene(scene: &Scene) -> Result<()> {
    if scene.stock_athletic_top.is_some() {
        return Err(error(
            "unsupported_ply_pieces",
            "geometry",
            "stock attachments are not geometry-only PLY pieces",
        ));
    }
    if scene.objects.is_empty() || scene.objects.len() > MAX_OBJECTS {
        return Err(error(
            "invalid_ply",
            "geometry",
            "expected a bounded nonempty set of meshes",
        ));
    }
    for object in &scene.objects {
        if object.double_sided {
            return Err(error(
                "unsupported_ply_pieces",
                "geometry",
                "double-sided material cannot be represented in PLY pieces",
            ));
        }
        if matches!(object.geometry, Geometry::MeshCompactRgb { .. }) {
            return Err(error(
                "unsupported_vertex_color_backend",
                "--out",
                crate::scene::packed_rgb::BACKEND,
            ));
        }
        if !matches!(
            object.geometry,
            Geometry::Mesh { .. }
                | Geometry::MeshPacked { .. }
                | Geometry::MeshCompact { .. }
                | Geometry::MeshCompactUv { .. }
        ) {
            return Err(error(
                "unsupported_ply_pieces",
                "geometry",
                "only direct static triangle meshes can be exported as pieces",
            ));
        }
        if object.base_color_texture.is_some()
            || object.metallic_roughness_texture.is_some()
            || object.normal_texture.is_some()
        {
            return Err(error(
                "unsupported_texture_backend",
                "--out",
                ply::NO_TEXTURE,
            ));
        }
    }
    if !scene.images.is_empty() {
        return Err(error(
            "unsupported_texture_backend",
            "--out",
            "PLY pieces cannot preserve the native image table",
        ));
    }
    Ok(())
}

fn source_matches(path: &Path, expected: &[u8]) -> io::Result<bool> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() || metadata.len() != expected.len() as u64 {
        return Ok(false);
    }
    let mut file = File::open(path)?;
    let mut buffer = [0; 8192];
    for expected in expected.chunks(buffer.len()) {
        let chunk = &mut buffer[..expected.len()];
        file.read_exact(chunk)?;
        if chunk != expected {
            return Ok(false);
        }
    }
    Ok(file.read(&mut buffer[..1])? == 0)
}

fn publish_error(why: Box<dyn std::error::Error>) -> SceneError {
    match why.downcast::<SceneError>() {
        Ok(source) => *source,
        Err(other) => {
            if other
                .downcast_ref::<io::Error>()
                .is_some_and(|io| io.kind() == io::ErrorKind::AlreadyExists)
            {
                error("output_conflict", "--out", "destination already exists")
            } else {
                error("output_io", "--out", other)
            }
        }
    }
}

pub(crate) fn run(args: &[String]) -> Result<String> {
    run_with(args, || Ok(()))
}

fn run_with(args: &[String], before_publish: impl FnOnce() -> Result<()>) -> Result<String> {
    let (source, out) = arguments(args)?;
    occupied(out)?;
    if !fs::symlink_metadata(source)
        .map_err(|e| error("input_io", "--scene", e))?
        .is_file()
    {
        return Err(error(
            "input_file_type",
            "--scene",
            "expected a regular native scene file",
        ));
    }
    let baseline = read_bytes(source, MAX_SCENE_BYTES)?;
    let text = std::str::from_utf8(&baseline).map_err(|e| error("input_encoding", "--scene", e))?;
    let scene = Scene::parse(text.strip_prefix('\u{feff}').unwrap_or(text))?;
    check_scene(&scene)?;
    let world = scene.generate()?;
    if world.meshes.len() != scene.objects.len() {
        return Err(error(
            "unsupported_ply_pieces",
            "geometry",
            "each object must produce exactly one static mesh",
        ));
    }
    let mut writers = Vec::with_capacity(scene.objects.len());
    let mut pieces = Vec::with_capacity(scene.objects.len());
    let (mut vertices, mut triangles) = (0, 0);
    for (ordinal, (object, mesh)) in scene.objects.iter().zip(&world.meshes).enumerate() {
        let part = ply::prepare_piece(object, mesh)?;
        let (p_vertices, p_triangles, normals, uv) = part.profile();
        vertices += p_vertices;
        triangles += p_triangles;
        pieces.push(Piece {
            ordinal,
            object_id: &object.id,
            file: format!("mesh-{ordinal:03}.ply"),
            vertices: p_vertices,
            triangles: p_triangles,
            normals,
            uv,
        });
        writers.push(part);
    }
    let manifest = serde_json::to_vec(&Manifest {
        schema: SCHEMA,
        scope: SCOPE,
        coordinates: "world_xyz",
        pieces: &pieces,
        warnings: &WARNINGS,
    })
    .map_err(|e| error("output_json", "--out", e))?;
    // Max PLY row is 8 float32s, each triangle is 13 bytes. Reserve
    // generous room for each deterministic PLY header and ZIP record/name.
    if vertices > MAX_VERTICES
        || triangles > MAX_TRIANGLES
        || vertices * 32 + triangles * 13 + (pieces.len() + 1) * 1024 + manifest.len() > CAP
    {
        return Err(error(
            "invalid_ply",
            "geometry",
            "PLY pieces exceed the archive budget",
        ));
    }
    let mut output_bytes = 0;
    output::write_new_atomic(
        out,
        |file| {
            let mut writer = StoreZip::new(BufWriter::new(file));
            writer.member(MANIFEST, |out| out.write_all(&manifest))?;
            for (record, part) in pieces.iter().zip(&writers) {
                writer.member(&record.file, |out| part.write(out))?;
            }
            output_bytes = writer.finish()?;
            Ok(())
        },
        || {
            before_publish()?;
            if !source_matches(source, &baseline).unwrap_or(false) {
                return Err(error(
                    "input_changed",
                    "--scene",
                    "source changed before archive publication",
                )
                .into());
            }
            Ok(())
        },
    )
    .map_err(publish_error)?;
    Ok(json!({
        "ok": true, "command": COMMAND, "format": "ply_pieces_zip", "scope": SCOPE,
        "out": out, "output_bytes": output_bytes, "pieces": pieces.len(),
        "vertices": vertices, "triangles": triangles, "warnings": WARNINGS,
    })
    .to_string())
}

struct Record {
    name: String,
    offset: u32,
    crc: u32,
    bytes: u32,
}

struct StoreZip<W> {
    stream: W,
    entries: Vec<Record>,
}

struct HashWriter<'a, W> {
    stream: &'a mut W,
    crc: crc32fast::Hasher,
    left: usize,
}

impl<W: Write> Write for HashWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.left {
            return Err(zip_limit());
        }
        let count = self.stream.write(bytes)?;
        self.crc.update(&bytes[..count]);
        self.left -= count;
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

fn zip_limit() -> io::Error {
    io::Error::other("PLY pieces exceed the classic ZIP budget")
}

// Classic single-disk ZIP, STORE only, and deterministic 1980-01-01 time.
// The seek patches local CRC and sizes before the private file is published.
const VERSION: u16 = 10;
const DATE: u16 = 0x0021;

fn le16(out: &mut impl Write, values: &[u16]) -> io::Result<()> {
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn le32(out: &mut impl Write, values: &[u32]) -> io::Result<()> {
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

impl<W: Write + Seek> StoreZip<W> {
    fn new(stream: W) -> Self {
        Self {
            stream,
            entries: Vec::new(),
        }
    }

    fn position(&mut self) -> io::Result<u32> {
        let offset = self.stream.stream_position()?;
        if offset > CAP as u64 {
            return Err(zip_limit());
        }
        Ok(offset as u32)
    }

    fn member(
        &mut self,
        name: &str,
        write: impl FnOnce(&mut HashWriter<'_, W>) -> io::Result<()>,
    ) -> io::Result<()> {
        // All names are internal, fixed and ASCII. No directories or ID-derived paths.
        if self.entries.len() > MAX_OBJECTS || name.len() > 32 {
            return Err(zip_limit());
        }
        let offset = self.position()?;
        le32(&mut self.stream, &[0x0403_4b50])?;
        le16(&mut self.stream, &[VERSION, 0, 0, 0, DATE])?;
        le32(&mut self.stream, &[0, 0, 0])?;
        le16(&mut self.stream, &[name.len() as u16, 0])?;
        self.stream.write_all(name.as_bytes())?;
        let start = self.position()?;
        let mut writer = HashWriter {
            stream: &mut self.stream,
            crc: crc32fast::Hasher::new(),
            left: CAP - start as usize,
        };
        write(&mut writer)?;
        let crc = writer.crc.finalize();
        let end = self.position()?;
        let bytes = end - start;
        self.stream.seek(SeekFrom::Start(u64::from(offset) + 14))?;
        le32(&mut self.stream, &[crc, bytes, bytes])?;
        self.stream.seek(SeekFrom::Start(u64::from(end)))?;
        self.entries.push(Record {
            name: name.into(),
            offset,
            crc,
            bytes,
        });
        Ok(())
    }

    fn finish(mut self) -> io::Result<u32> {
        let start = self.position()?;
        let count = self.entries.len() as u16;
        for entry in &self.entries {
            le32(&mut self.stream, &[0x0201_4b50])?;
            le16(&mut self.stream, &[VERSION, VERSION, 0, 0, 0, DATE])?;
            le32(&mut self.stream, &[entry.crc, entry.bytes, entry.bytes])?;
            le16(&mut self.stream, &[entry.name.len() as u16, 0, 0, 0, 0])?;
            le32(&mut self.stream, &[0, entry.offset])?;
            self.stream.write_all(entry.name.as_bytes())?;
        }
        let central_bytes = self.position()? - start;
        le32(&mut self.stream, &[0x0605_4b50])?;
        le16(&mut self.stream, &[0, 0, count, count])?;
        le32(&mut self.stream, &[central_bytes, start])?;
        le16(&mut self.stream, &[0])?;
        self.stream.flush()?;
        self.position()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };

    const SOURCE: &str = r#"{"version":1,"camera":{"eye":[2,2,4],"target":[0,0,0],"fov_y_deg":40},
    "light":{"direction":[0.25,0.5,1],"color":[1,1,1],"intensity":2},
    "objects":[
        {"id":"with-uv","position":[0,0,0],"geometry":{"kind":"mesh",
            "positions":[[0,0,0],[1,0,0],[0,1,0]],"normals":[[0,0,1],[0,0,1],[0,0,1]],
            "indices":[0,1,2],"uv":[[-0.0,0.5],[1,0.25],[0,1]]},
            "material":{"base_color":[0.7,0.4,0.3],"roughness":0.6,"metallic":0.0}},
        {"id":"bare","position":[1.25,0,0],"geometry":{"kind":"mesh",
            "positions":[[0,0,0],[1,0,0],[0,1,0]],"indices":[0,1,2]},
            "material":{"base_color":[0.4,0.7,0.3],"roughness":0.6,"metallic":0.0}}
    ]}"#;

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn scratch() -> Scratch {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-ply-pieces-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Scratch(path)
    }

    fn args(scene: &Path, out: &Path) -> [String; 4] {
        [
            "--scene",
            scene.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]
        .map(str::to_owned)
    }

    #[test]
    fn actual_piece_archive_late_destination_or_same_length_source_edit_prevents_publish() {
        let room = scratch();
        let source = room.0.join("authored.scene.json");
        fs::write(&source, SOURCE).unwrap();
        let occupied = room.0.join("competing result.ply.zip");
        let problem = run_with(&args(&source, &occupied), || {
            fs::write(&occupied, b"late competing user file").unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(
            (problem.code, problem.path.as_str()),
            ("output_conflict", "--out")
        );
        assert_eq!(fs::read(&occupied).unwrap(), b"late competing user file");
        assert_eq!(fs::read_to_string(&source).unwrap(), SOURCE);
        assert_eq!(fs::read_dir(&room.0).unwrap().count(), 2);

        let absent = room.0.join("not published.ply.zip");
        let changed = SOURCE.replace("\"roughness\":0.6", "\"roughness\":0.7");
        assert_eq!(SOURCE.len(), changed.len());
        let problem = run_with(&args(&source, &absent), || {
            fs::write(&source, &changed).unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(
            (problem.code, problem.path.as_str()),
            ("input_changed", "--scene")
        );
        assert_eq!(fs::read_to_string(&source).unwrap(), changed);
        assert!(!absent.exists());
        assert_eq!(fs::read_dir(&room.0).unwrap().count(), 2);

        let published: serde_json::Value =
            serde_json::from_str(&run(&args(&source, &absent)).unwrap()).unwrap();
        assert_eq!(published["pieces"], 2);
        assert_eq!(
            published["output_bytes"].as_u64().unwrap(),
            fs::metadata(&absent).unwrap().len()
        );
        assert_eq!(fs::read_dir(&room.0).unwrap().count(), 3);
    }

    #[test]
    fn failing_stored_member_never_publishes_any_archive() {
        let room = scratch();
        let target = room.0.join("never complete.ply.zip");
        let outcome = output::write_new_atomic(
            &target,
            |file| {
                let mut zip = StoreZip::new(BufWriter::new(file));
                zip.member(MANIFEST, |out| out.write_all(b"{}"))?;
                zip.member("mesh-000.ply", |out| {
                    out.write_all(b"ply\nsome actual member payload")?;
                    Err(io::Error::other("injected partial member sink failure"))
                })?;
                let _ = zip.finish()?;
                Ok(())
            },
            || panic!("partial member must never reach publish"),
        );
        assert!(outcome.is_err());
        assert!(!target.exists());
        assert_eq!(fs::read_dir(&room.0).unwrap().count(), 0);
    }
}
