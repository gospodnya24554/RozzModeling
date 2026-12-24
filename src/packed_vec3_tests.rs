//! Independent one-shot LE/Base64 writer as wire oracle; scene caps separate.
use super::{
    packed_vec3::{measure, Scratch},
    Vec3, MAX_VERTICES,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct RowSet {
    #[serde(with = "super::packed_vec3")]
    vectors: Vec<Vec3>,
}

fn words(i: usize) -> [u32; 3] {
    let i = i as u32;
    match i % 4 {
        0 => [0x8000_0000, 1, 0xbf80_0000],
        1 => [0x0080_0000, 0x8000_0001, 0x3f80_0000],
        2 => [0x3d00_0000 ^ i, 0x7f7f_ffff, 0x007f_ffff],
        _ => [0x8000_0000 | i, 0x3eaa_aaaa ^ i, 0xc234_5678],
    }
}

fn native_oracle(count: usize) -> (RowSet, String) {
    let bits = (0..count)
        .flat_map(words)
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let one_shot = STANDARD.encode(bits);
    let expected = format!(r#"{{"vectors":"{one_shot}"}}"#);
    let real = RowSet {
        vectors: (0..count)
            .map(|i| Vec3::from_array(words(i).map(f32::from_bits)))
            .collect(),
    };
    (real, expected)
}

#[test]
fn packed_vec3_whole_field_wire_is_exact_with_fixed_raw_scratch() {
    let mut census = Vec::new();
    for count in [
        0,
        1,
        2,
        63,
        64,
        65,
        127,
        128,
        129,
        263,
        26_244,
        MAX_VERTICES,
    ] {
        let (source, expected) = native_oracle(count);
        let (actual, stage) = measure(|| serde_json::to_string(&source));
        let actual = actual.unwrap();
        assert_eq!(actual, expected);
        let decoded: RowSet = serde_json::from_str(&actual).unwrap();
        assert!(decoded
            .vectors
            .iter()
            .map(|r| r.to_array().map(f32::to_bits))
            .eq((0..count).map(words)));
        if count == 0 {
            assert_eq!(actual, r#"{"vectors":""}"#);
        }
        if count == 1 {
            assert_eq!(actual, r#"{"vectors":"AAAAgAEAAAAAAIC/"}"#);
        }
        census.push((count, stage));
    }
    let too_large = RowSet {
        vectors: vec![Vec3::ZERO; MAX_VERTICES + 1],
    };
    let (result, stage) = measure(|| serde_json::to_writer(std::io::sink(), &too_large));
    assert!(result.unwrap_err().is_data());
    assert_eq!(stage, Scratch::default());
    let (count, maximum) = census.last().unwrap();
    assert_eq!(*count, MAX_VERTICES);
    println!("r121 max codec capacity: {maximum:?}");
    assert_eq!(
        maximum.raw_heap_allocations, 0,
        "max packed field should never reserve a raw heap buffer"
    );
    for (count, stage) in census {
        assert_eq!(stage.fields, 1);
        assert_eq!(
            stage.raw_heap_allocations, 0,
            "packed row backing allocation in {count} rows"
        );
        assert_eq!(stage.peak_raw_stack_bytes, 768);
        assert_eq!(stage.encoder_stack_bytes, 1024);
    }
}

#[test]
fn packed_vec3_partial_sink_refusal_has_the_exact_old_prefix_and_io_error() {
    use std::io::{self, Write};

    struct CutoffWriter {
        bytes: Vec<u8>,
        left: usize,
        refused: usize,
    }

    impl Write for CutoffWriter {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            if self.left == 0 {
                self.refused += 1;
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "packed vector sink refusal",
                ));
            }
            let take = data.len().min(self.left);
            self.left -= take;
            self.bytes.extend_from_slice(&data[..take]);
            Ok(take)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let (source, canonical) = native_oracle(129);
    let data = r#"{"vectors":""#.len();
    // Reject at the first fragment, partway into two later fragments, and
    // before JSON's final delimiters: no extra fragment may reach the sink.
    for limit in [data, data + 1024 + 17, data + 2048 + 7, canonical.len() - 1] {
        let mut sink = CutoffWriter {
            bytes: Vec::new(),
            left: limit,
            refused: 0,
        };
        let error = serde_json::to_writer(&mut sink, &source).unwrap_err();
        assert_eq!(error.io_error_kind(), Some(io::ErrorKind::BrokenPipe));
        assert!(error.to_string().contains("packed vector sink refusal"));
        assert_eq!(sink.refused, 1);
        assert_eq!(sink.bytes, canonical.as_bytes()[..limit]);
    }
}

#[test]
fn packed_vec3_decoder_keeps_wrong_shape_and_wrong_alphabet_refusals() {
    for (input, message) in [
        ("A", "invalid packed mesh vector length"),
        ("AAAAAAAAAAAAAAA=", "invalid packed mesh vector bytes"),
        ("AAAAAAAAAAAAAAA_", "Invalid symbol"),
    ] {
        let json = format!(r#"{{"vectors":"{input}"}}"#);
        match serde_json::from_str::<RowSet>(&json) {
            Err(problem) => assert!(problem.to_string().contains(message), "{problem}"),
            Ok(_) => panic!("decoder accepted malformed {input}"),
        }
    }
}

#[test]
fn packed_vec3_decode_preserves_max_wire_bits_without_whole_field_intermediates() {
    let (_, fixture) = native_oracle(MAX_VERTICES);
    let (decoded, counters) =
        super::packed_vec3::measure_decode(|| serde_json::from_str::<RowSet>(&fixture));
    let decoded = decoded.unwrap();
    assert!(decoded
        .vectors
        .iter()
        .map(|r| r.to_array().map(f32::to_bits))
        .eq((0..MAX_VERTICES).map(words)));
    assert_eq!(counters.fields, 1);
    let field = counters.observed[0];
    assert_eq!(field.final_typed_heap, MAX_VERTICES * 12);
    eprintln!("R125 packed maximum read: {field:?}");
    assert_eq!(
        (field.owned_encoded_heap, field.decoded_raw_heap),
        (0, 0),
        "canonical packed decoding must not allocate an encoded String or full raw Vec"
    );
    assert!(field.borrowed_input);
    assert_eq!(field.raw_stack, 768);
}

#[derive(Deserialize)]
struct IssuedRows {
    #[serde(deserialize_with = "issued_decode")]
    vectors: Vec<Vec3>,
}

// Independently pin the actual R124 one-shot contract, including Serde's
// exact errors. No shared chunking, row reservation or error rebasing.
fn issued_decode<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Vec3>, D::Error> {
    use serde::de::Error;
    let encoded = String::deserialize(d)?;
    if encoded.len() > 16 * MAX_VERTICES || !encoded.len().is_multiple_of(16) {
        return Err(D::Error::custom("invalid packed mesh vector length"));
    }
    let bytes = STANDARD.decode(encoded).map_err(D::Error::custom)?;
    if !bytes.len().is_multiple_of(12) {
        return Err(D::Error::custom("invalid packed mesh vector bytes"));
    }
    Ok(bytes
        .as_chunks::<12>()
        .0
        .iter()
        .map(|p| {
            let v = |i| f32::from_le_bytes(p[i..i + 4].try_into().unwrap());
            Vec3::new(v(0), v(4), v(8))
        })
        .collect())
}

fn issued_differential(source: &str) {
    fn bit_values(v: Vec<Vec3>) -> Vec<[u32; 3]> {
        v.into_iter()
            .map(|r| r.to_array().map(f32::to_bits))
            .collect()
    }
    let expected = serde_json::from_str::<IssuedRows>(source)
        .map(|o| bit_values(o.vectors))
        .map_err(|why| why.to_string());
    let actual = serde_json::from_str::<RowSet>(source)
        .map(|o| bit_values(o.vectors))
        .map_err(|why| why.to_string());
    assert_eq!(actual, expected);
}

#[test]
fn packed_vec3_error_offsets_and_padding_match_one_shot_across_all_chunk_edges() {
    let check = |value: &[u8]| {
        issued_differential(
            &serde_json::json!({"vectors":std::str::from_utf8(value).unwrap()}).to_string(),
        );
    };
    for n in [16, 32, 1008, 1024, 1040, 2048, 2064, 3072] {
        let mut data = vec![b'A'; n];
        check(&data);
        for at in [
            0,
            1,
            2,
            3,
            4,
            15,
            1019,
            1020,
            1021,
            1022,
            1023,
            1024,
            1025,
            2043,
            2044,
            2045,
            2046,
            2047,
            2048,
            n - 4,
            n - 3,
            n - 2,
            n - 1,
        ] {
            if at >= n {
                continue;
            }
            for ch in *b"-_=/ \n" {
                data[at] = ch;
                check(&data);
            }
            data[at] = b'A';
        }
        for at in [0, 1020, 2044, n - 4] {
            if at + 4 > n {
                continue;
            }
            for last in [
                b"AAA=", b"AA==", b"AAB=", b"AB==", b"A===", b"====", b"AA=A", b"AA=_", b"_AA=",
                b"=AAA",
            ] {
                data[at..at + 4].copy_from_slice(last);
                check(&data);
                if at > 0 {
                    data[at - 1] = b'_';
                    check(&data);
                    data[at - 1] = b'A';
                }
            }
            data[at..at + 4].fill(b'A');
        }
        check(&data[..n - 1]);
    }
    for source in [
        r#"{"vectors":false}"#,
        r#"{"vectors":null}"#,
        r#"{"vectors":[]}"#,
        r#"{"vectors":"","vectors":""}"#,
        r#"{"vectors":"AAAAAAAAAAAAAAA\u005f"}"#,
    ] {
        issued_differential(source);
    }
    issued_differential(&format!(
        r#"{{"vectors":"{}"}}"#,
        "A".repeat((MAX_VERTICES + 1) * 16)
    ));
}

#[test]
fn packed_vec3_escaped_and_reader_json_keep_exact_old_wire_words() {
    let (_, fixture) = native_oracle(129);
    let val: serde_json::Value = serde_json::from_str(&fixture).unwrap();
    let escaped = val["vectors"].as_str().unwrap().bytes().enumerate().fold(
        String::new(),
        |mut s, (i, c)| {
            use std::fmt::Write;
            if [0, 63, 64, 1023, 1024, 2047, 2048].contains(&i) {
                write!(s, "\\u{c:04x}").unwrap();
            } else if c == b'/' {
                s.push_str(r#"\/"#);
            } else {
                s.push(char::from(c));
            }
            s
        },
    );
    let raw = format!(r#"{{"vectors":"{escaped}"}}"#);
    issued_differential(&raw);
    let parsed: RowSet = serde_json::from_reader(raw.as_bytes()).unwrap();
    assert_eq!(serde_json::to_string(&parsed).unwrap(), fixture);
}

#[test]
fn packed_vec3_reader_errors_keep_the_outer_serde_location() {
    for input in [
        r#"{"vectors":"-AAAAAAAAAAAAAAA"}"#.to_owned(),
        r#"{"vectors":"AAAAAAAAAAAAAAA\u005f"}"#.to_owned(),
        "{\n\"vectors\": \n\"AAAAAAAAAAAAAAA=\"\n}\n".to_owned(),
        format!(
            r#"{{"vectors":"{}AA=={}","other":0}}"#,
            "A".repeat(1020),
            "A".repeat(16)
        ),
        format!(r#"{{"vectors":"{}-{}"}}"#, "A".repeat(1024), "A".repeat(15)),
    ] {
        let expected = serde_json::from_reader::<_, IssuedRows>(input.as_bytes())
            .err()
            .unwrap();
        let actual = serde_json::from_reader::<_, RowSet>(input.as_bytes())
            .err()
            .unwrap();
        assert_eq!(actual.to_string(), expected.to_string());
        assert_eq!(
            (actual.line(), actual.column()),
            (expected.line(), expected.column())
        );
    }
}
