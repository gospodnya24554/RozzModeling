//! Descriptor and strict PNG witnesses; no renderer, file chooser or external asset.
use crate::scene::{Scene, StockTopTexture};
use base64::{engine::general_purpose::STANDARD, Engine};
use flate2::{write::ZlibEncoder, Compression};
use serde_json::{json, Value};
use std::io::Write;

const EDGE: usize = 64;
const PATH: &str = "stock_athletic_top.texture.png";
const CHART: &str = "stock_athletic_top_uv_v1";
const INVALID: &str = "invalid_stock_top_texture";
const UNSUPPORTED: &str = "unsupported_stock_top_texture";

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    let start = out.len();
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let crc = crc32fast::hash(&out[start + 4..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn pixels(channels: usize, alpha: u8) -> Vec<u8> {
    (0..EDGE * EDGE)
        .flat_map(|i| {
            let row = i / EDGE;
            let col = i % EDGE;
            let rgb = if col < 4 && row < 7 {
                [128, 128, 128]
            } else {
                [(3 * col + row) as u8, 220 - 2 * col as u8, 32 + row as u8]
            };
            [rgb[0], rgb[1], rgb[2], alpha].into_iter().take(channels)
        })
        .collect()
}

fn filtered(colors: &[u8], channels: usize) -> Vec<u8> {
    let row_bytes = EDGE * channels;
    let mut filtered = Vec::new();
    for y in 0..EDGE {
        let kind = y % 5;
        filtered.push(kind as u8);
        for x in 0..row_bytes {
            let i = y * row_bytes + x;
            let a = if x >= channels {
                colors[i - channels]
            } else {
                0
            };
            let b = if y > 0 { colors[i - row_bytes] } else { 0 };
            let c = if y > 0 && x >= channels {
                colors[i - row_bytes - channels]
            } else {
                0
            };
            let prediction = match kind {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                _ => {
                    let [a, b, c] = [a, b, c].map(i32::from);
                    let paeth = a + b - c;
                    [a, b, c]
                        .into_iter()
                        .min_by_key(|value| (paeth - value).abs())
                        .unwrap() as u8
                }
            };
            filtered.push(colors[i].wrapping_sub(prediction));
        }
    }
    filtered
}

fn compress(raw: &[u8]) -> Vec<u8> {
    let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
    z.write_all(raw).unwrap();
    z.finish().unwrap()
}

fn png(
    edge: u32,
    channels: usize,
    interlace: u8,
    metadata: &[(&[u8; 4], &[u8])],
    idat: &[&[u8]],
) -> Vec<u8> {
    let mut encoded = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = edge.to_be_bytes().repeat(2);
    ihdr.extend_from_slice(&[8, if channels == 4 { 6 } else { 2 }, 0, 0, interlace]);
    chunk(&mut encoded, b"IHDR", &ihdr);
    for &(kind, bytes) in metadata {
        chunk(&mut encoded, kind, bytes);
    }
    for bytes in idat {
        chunk(&mut encoded, b"IDAT", bytes);
    }
    chunk(&mut encoded, b"IEND", &[]);
    encoded
}

pub(crate) fn rgb_png() -> Vec<u8> {
    let data = compress(&filtered(&pixels(3, 255), 3));
    png(
        64,
        3,
        0,
        &[(b"sRGB", &[0])],
        &[
            &data[..1],
            &[],
            &data[1..data.len() - 2],
            &data[data.len() - 2..],
            &[],
        ],
    )
}

fn scene_value() -> Value {
    serde_json::from_str(include_str!("../examples/human-stock-top.scene.json")).unwrap()
}

fn mapped_value(encoded: &[u8]) -> Value {
    let mut value = scene_value();
    value["stock_athletic_top"]["texture"] =
        json!({"chart": CHART, "png": STANDARD.encode(encoded)});
    value
}

fn parsed(value: &Value) -> Result<Scene, crate::scene::SceneError> {
    Scene::parse(&value.to_string())
}

#[test]
fn stock_top_atlas_png_and_tint_roundtrip_with_single_shared_decode() {
    let png = rgb_png();
    let expected = pixels(3, 255);
    let value = mapped_value(&png);
    let mut scene = parsed(&value).unwrap();
    let texture = scene
        .stock_athletic_top
        .as_ref()
        .unwrap()
        .texture
        .as_ref()
        .unwrap()
        .clone();
    assert_eq!(texture.decode_entries(), 1);
    let image = texture.image().unwrap();
    assert_eq!(image.bytes(), png);
    let raw = image.pixels().unwrap();
    assert_eq!(raw.extent(), [EDGE, EDGE]);
    for (offset, rgb) in expected.as_chunks::<3>().0.iter().enumerate() {
        assert_eq!(raw.raw_rgb8(offset * 3), *rgb);
    }
    let texel = raw.texel(glam::DVec2::new(0.01, 0.01));
    assert_eq!(raw.raw_rgb8(texel), [128; 3]);
    assert!((f64::from(raw.linear_rgb(texel).x) * 0.5 - 0.107_930_250_056_949_63).abs() < 1e-7);

    let alias = scene.clone();
    let alias_tex = alias
        .stock_athletic_top
        .as_ref()
        .unwrap()
        .texture
        .as_ref()
        .unwrap();
    alias.validate_persistable().unwrap();
    assert!(alias_tex.image().unwrap().same_storage(image));
    assert!(std::ptr::eq(
        alias_tex.image().unwrap().pixels().unwrap(),
        raw
    ));
    assert_eq!(alias_tex.decode_entries(), 1);
    scene.stock_athletic_top.as_mut().unwrap().base_color = glam::Vec3::splat(0.5);
    scene.validate_persistable().unwrap();
    let img_now = scene
        .stock_athletic_top
        .as_ref()
        .unwrap()
        .texture
        .as_ref()
        .unwrap()
        .image()
        .unwrap();
    assert!(img_now.same_storage(image));

    let saved = serde_json::to_string(&scene).unwrap();
    let reopened = Scene::parse(&saved).unwrap();
    assert_eq!(scene, reopened);
    let reopened_top = reopened.stock_athletic_top.unwrap();
    assert_eq!(reopened_top.base_color, glam::Vec3::splat(0.5));
    let reopened = reopened_top.texture.unwrap();
    assert_eq!(reopened.decode_entries(), 1);
    assert_eq!(reopened.image().unwrap().bytes(), png);
    assert!(!reopened.image().unwrap().same_storage(image));
    assert_eq!(
        reopened.image().unwrap().pixels().unwrap().raw_rgb8(texel),
        [128; 3]
    );

    let old = parsed(&scene_value()).unwrap();
    let old: Value = serde_json::from_str(&serde_json::to_string(&old).unwrap()).unwrap();
    assert_eq!(
        old["stock_athletic_top"],
        scene_value()["stock_athletic_top"]
    );
    assert!(old.get("images").is_none());
}

#[test]
fn larger_stock_atlas_roundtrips_exact_rgb_and_opaque_rgba_texels() {
    for (edge, channels) in [(128usize, 3), (256, 4)] {
        let mut zlib = ZlibEncoder::new(Vec::new(), Compression::none());
        for y in 0..edge {
            let mut row = vec![0];
            for x in 0..edge {
                row.extend_from_slice(&[x as u8, y as u8, (x ^ y) as u8]);
                if channels == 4 {
                    row.push(255);
                }
            }
            zlib.write_all(&row).unwrap();
        }
        let data = zlib.finish().unwrap();
        let encoded = png(edge as u32, channels, 0, &[(b"sRGB", &[0])], &[&data]);
        if edge == 256 {
            assert!(encoded.len() > 256 * 1024);
        }
        let scene = parsed(&mapped_value(&encoded)).unwrap();
        let reopened = Scene::parse(&serde_json::to_string(&scene).unwrap()).unwrap();
        let texture = reopened.stock_athletic_top.unwrap().texture.unwrap();
        assert_eq!(texture.extent().unwrap(), [edge, edge]);
        let image = texture.image().unwrap();
        assert_eq!(image.bytes(), encoded);
        let samples = image.pixels().unwrap();
        assert_eq!(samples.extent(), [edge, edge]);
        for y in 0..edge {
            for x in 0..edge {
                let i = (y * edge + x) * channels;
                assert_eq!(samples.raw_rgb8(i), [x as u8, y as u8, (x ^ y) as u8]);
                assert_eq!(samples.alpha(i), 255);
            }
        }
    }
}

#[test]
fn stock_top_atlas_requires_a_named_known_chart_and_exact_stock_owner() {
    let valid = mapped_value(&rgb_png());
    for wrong in [
        Value::Null,
        json!([CHART, "not a positional list"]),
        json!({"chart": "wrong", "png": STANDARD.encode(rgb_png())}),
        json!({"chart": CHART, "png": STANDARD.encode(rgb_png()), "path": "other.png"}),
        json!({"chart": CHART, "png": 777}),
    ] {
        let mut value = valid.clone();
        value["stock_athletic_top"]["texture"] = wrong;
        assert_eq!(parsed(&value).unwrap_err().code, "invalid_json");
    }
    let mut value = valid;
    value["objects"][0]["position"] = json!([0.1, 0., 0.]);
    assert_eq!(parsed(&value).unwrap_err().code, "stock_top_owner");
}

#[test]
fn stock_top_atlas_exact_zlib_closure_and_rows_are_checked_once() {
    let raw = filtered(&pixels(3, 255), 3);
    let data = compress(&raw);
    let suffix = compress(&[]);
    let mut combined = data.clone();
    combined.extend_from_slice(&suffix);
    let mut one_extra_byte = data.clone();
    one_extra_byte.push(0);
    let mut wrong_adler = data.clone();
    *wrong_adler.last_mut().unwrap() ^= 1;
    let mut filter_five = raw.clone();
    filter_five[0] = 5;
    let mut extra_output = raw.clone();
    extra_output.push(0);
    let malformed = [
        png(64, 3, 0, &[(b"sRGB", &[0])], &[&combined]),
        png(64, 3, 0, &[(b"sRGB", &[0])], &[&data, &suffix]),
        png(64, 3, 0, &[(b"sRGB", &[0])], &[&one_extra_byte]),
        png(64, 3, 0, &[(b"sRGB", &[0])], &[&wrong_adler]),
        png(64, 3, 0, &[(b"sRGB", &[0])], &[&data[..data.len() - 1]]),
        png(
            64,
            3,
            0,
            &[(b"sRGB", &[0])],
            &[&compress(&raw[..raw.len() - 1])],
        ),
        png(64, 3, 0, &[(b"sRGB", &[0])], &[&compress(&filter_five)]),
        png(64, 3, 0, &[(b"sRGB", &[0])], &[&compress(&extra_output)]),
    ];
    for encoded in malformed {
        let value = mapped_value(&encoded);
        let image = StockTopTexture::from_png(encoded).unwrap();
        let alias = image.clone();
        assert_eq!(image.decode_entries(), 0);
        assert_eq!(image.image().unwrap_err().0, INVALID);
        assert_eq!(alias.image().unwrap_err().0, INVALID);
        assert_eq!(image.decode_entries(), 1);
        let error = parsed(&value).unwrap_err();
        assert_eq!((error.code, error.path.as_str()), (INVALID, PATH));
    }
}

#[test]
fn stock_top_atlas_rejects_non_simple_png_and_nonopaque_alpha() {
    let data = compress(&filtered(&pixels(3, 255), 3));
    let cases = [
        png(64, 3, 0, &[], &[&data]),
        png(96, 3, 0, &[(b"sRGB", &[0])], &[&data]),
        png(64, 3, 1, &[(b"sRGB", &[0])], &[&data]),
        png(
            64,
            3,
            0,
            &[(b"sRGB", &[0]), (b"iCCP", b"irrelevant")],
            &[&data],
        ),
        png(
            64,
            3,
            0,
            &[(b"sRGB", &[0]), (b"gAMA", &100_000u32.to_be_bytes())],
            &[&data],
        ),
        png(64, 3, 0, &[(b"sRGB", &[0]), (b"acTL", &[0; 8])], &[&data]),
        png(64, 3, 0, &[(b"sRGB", &[0]), (b"tRNS", &[0; 6])], &[&data]),
    ];
    for encoded in &cases {
        let error = parsed(&mapped_value(encoded)).unwrap_err();
        assert_eq!((error.code, error.path.as_str()), (UNSUPPORTED, PATH));
    }
    let chroma: Vec<_> = [
        31_270u32, 32_900, 64_000, 33_000, 30_000, 60_000, 15_000, 6_000,
    ]
    .into_iter()
    .flat_map(u32::to_be_bytes)
    .collect();
    let compatible_fallback = png(
        64,
        3,
        0,
        &[
            (b"gAMA", &45_455u32.to_be_bytes()),
            (b"cHRM", &chroma),
            (b"sRGB", &[0]),
        ],
        &[&data],
    );
    assert!(parsed(&mapped_value(&compatible_fallback)).is_ok());
    let mut bad_crc = png(64, 3, 0, &[(b"sRGB", &[0])], &[&data]);
    bad_crc[42] ^= 1;
    assert_eq!(parsed(&mapped_value(&bad_crc)).unwrap_err().code, INVALID);
    let mut trailing = rgb_png();
    trailing.push(0);
    assert_eq!(parsed(&mapped_value(&trailing)).unwrap_err().code, INVALID);
    let too_large = vec![0; StockTopTexture::MAX_PNG_BYTES + 1];
    assert_eq!(
        StockTopTexture::from_png(too_large).unwrap_err().0,
        "texture_budget"
    );

    for alpha in [255, 254] {
        let data = compress(&filtered(&pixels(4, alpha), 4));
        let rgba = png(64, 4, 0, &[(b"sRGB", &[0])], &[&data]);
        let result = parsed(&mapped_value(&rgba));
        if alpha == 255 {
            let scene = result.unwrap();
            let top = scene.stock_athletic_top.unwrap().texture.unwrap();
            assert_eq!(top.image().unwrap().bytes(), rgba);
            assert_eq!(top.image().unwrap().pixels().unwrap().alpha(0), 255);
        } else {
            let error = result.unwrap_err();
            assert_eq!((error.code, error.path.as_str()), (UNSUPPORTED, PATH));
        }
    }
}

#[test]
fn stock_top_atlas_counts_against_aggregate_before_any_decode_and_abort_is_atomic() {
    let mut encoded = compress(&filtered(&pixels(3, 255), 3));
    *encoded.last_mut().unwrap() ^= 1;
    let bad_image = png(64, 3, 0, &[(b"sRGB", &[0])], &[&encoded]);
    let mut value = mapped_value(&bad_image);
    // Individual headers fit; the 17th image exceeds the aggregate budget.
    // The bad Adler must not mask this with an earlier generic decode error.
    value["images"] = json!(vec![STANDARD.encode(&bad_image); super::MAX_IMAGES]);
    let error = parsed(&value).unwrap_err();
    assert_eq!((error.code, error.path.as_str()), ("texture_budget", PATH));

    // Check each bound separately with valid individual PNG headers but
    // deliberately invalid generic compressed streams. No decode may win.
    // Individual PNGs declare 8192×4096 (<= MAX_ONE) so 4× equals MAX_TEXELS
    // exactly; adding the 64×64 stock top overflows at the stock top path.
    let mut header_declares_full_area = png(4096, 3, 0, &[(b"sRGB", &[0])], &[b"bad deflate"]);
    header_declares_full_area[16..20].copy_from_slice(&8192u32.to_be_bytes());
    header_declares_full_area[20..24].copy_from_slice(&4096u32.to_be_bytes());
    let ihdr_crc = crc32fast::hash(&header_declares_full_area[12..29]);
    header_declares_full_area[29..33].copy_from_slice(&ihdr_crc.to_be_bytes());
    let mut texel_budget = mapped_value(&rgb_png());
    texel_budget["images"] = json!(vec![STANDARD.encode(header_declares_full_area); 4]);
    let error = parsed(&texel_budget).unwrap_err();
    assert_eq!((error.code, error.path.as_str()), ("texture_budget", PATH));

    let fixture = rgb_png();
    // MAX_BYTES (64 MiB) exceeds MAX_SCENE_BYTES (48 MiB) when base64-encoded
    // inline, so verify the aggregate encoded-byte cap directly on Budget.
    let mut byte_budget = crate::texture::Budget::default();
    let one_quarter = png(
        64,
        3,
        0,
        &[(b"sRGB", &[0])],
        &[&vec![0; super::MAX_BYTES / 4 - 128]],
    );
    assert!(4 * one_quarter.len() < super::MAX_BYTES);
    assert!(4 * one_quarter.len() + fixture.len() > super::MAX_BYTES);
    for _ in 0..4 {
        byte_budget.charge(&one_quarter).unwrap();
    }
    assert_eq!(
        byte_budget.charge(&fixture).unwrap_err().0,
        "texture_budget"
    );

    let mut image_limit = scene_value();
    image_limit["images"] = json!(vec![STANDARD.encode(&fixture); super::MAX_IMAGES]);
    let mut full_table = parsed(&image_limit).unwrap();
    let full_table_old = serde_json::to_vec(&full_table).unwrap();
    let overflow = StockTopTexture::from_png(fixture).unwrap();
    let overflow_observer = overflow.clone();
    assert_eq!(
        full_table
            .attach_stock_top_texture(overflow)
            .unwrap_err()
            .code,
        "texture_budget"
    );
    assert_eq!(overflow_observer.decode_entries(), 0);
    assert_eq!(serde_json::to_vec(&full_table).unwrap(), full_table_old);

    let mut scene = parsed(&scene_value()).unwrap();
    let old = serde_json::to_vec(&scene).unwrap();
    let candidate = StockTopTexture::from_png(bad_image).unwrap();
    let observe = candidate.clone();
    assert_eq!(observe.decode_entries(), 0);
    assert_eq!(
        scene.attach_stock_top_texture(candidate).unwrap_err().code,
        INVALID
    );
    assert_eq!(observe.decode_entries(), 1);
    assert_eq!(serde_json::to_vec(&scene).unwrap(), old);

    let good = StockTopTexture::from_png(rgb_png()).unwrap();
    let fresh_observer = good.clone();
    scene.check_stock_top_texture_target().unwrap();
    scene.attach_stock_top_texture(good).unwrap();
    assert_eq!(fresh_observer.decode_entries(), 1);
    let new = serde_json::to_vec(&scene).unwrap();
    assert_eq!(
        scene
            .attach_stock_top_texture(StockTopTexture::from_png(rgb_png()).unwrap())
            .unwrap_err()
            .code,
        "stock_top_texture_exists"
    );
    assert_eq!(serde_json::to_vec(&scene).unwrap(), new);

    let mut plain = Scene::demo();
    let no_owner = StockTopTexture::from_png(rgb_png()).unwrap();
    let observe = no_owner.clone();
    assert_eq!(
        plain.attach_stock_top_texture(no_owner).unwrap_err().code,
        "stock_top_owner"
    );
    assert_eq!(observe.decode_entries(), 0);
}
