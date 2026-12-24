//! Text glTF framing only. All geometry, materials and image validation
//! still happens in the binary glTF module, against the decoded buffer.
use super::{super::MAX_IMPORT_BYTES, error, Result, MAX_JSON};
use base64::{encoded_len, engine::general_purpose::STANDARD, Engine};
use serde::Deserialize;
use serde_json::value::RawValue;
use std::borrow::Cow;

#[derive(Deserialize)]
struct Envelope<'a> {
    #[serde(borrow)]
    buffers: &'a RawValue,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TextBuffer<'a> {
    #[serde(borrow)]
    uri: Option<&'a RawValue>,
    byte_length: usize,
}

fn invalid(path: &'static str, reason: impl Into<String>) -> super::super::ImportError {
    error("invalid_gltf", path, reason)
}

fn unsupported(path: &'static str, reason: &'static str) -> super::super::ImportError {
    error("unsupported_gltf", path, reason)
}

fn metadata_error() -> super::super::ImportError {
    error("import_limit", "JSON", "glTF metadata exceeds 2 MiB")
}

fn limit_error() -> super::super::ImportError {
    error(
        "import_limit",
        "buffers[0].byteLength",
        "glTF decoded buffer exceeds 16 MiB",
    )
}

const URI_FIELD: &str = "buffers[0].uri";

pub(super) fn decode(input: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    // Borrow just the buffer declaration. Skipping the rest of the JSON
    // first avoids materializing huge accessor/mesh arrays from text input.
    let envelope: Envelope<'_> = serde_json::from_slice(input)
        .map_err(|e| invalid("JSON", e.to_string().chars().take(240).collect::<String>()))?;
    let [buffer]: [&RawValue; 1] = serde_json::from_str(envelope.buffers.get())
        .map_err(|_| unsupported("buffers", "expected exactly one self-contained glTF buffer"))?;
    let buffer: TextBuffer<'_> = serde_json::from_str(buffer.get()).map_err(|e| {
        invalid(
            "buffers[0]",
            e.to_string().chars().take(240).collect::<String>(),
        )
    })?;
    let quoted = buffer
        .uri
        .ok_or_else(|| {
            unsupported(
                URI_FIELD,
                "self-contained glTF requires an embedded buffer URI",
            )
        })?
        .get();
    let raw = quoted
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or_else(|| invalid(URI_FIELD, "expected a JSON string"))?;

    // Keep the existing limit for everything other than the one buffer
    // string. RawValue borrows a contiguous range of the original input.
    let start = quoted
        .as_ptr()
        .addr()
        .checked_sub(input.as_ptr().addr())
        .ok_or_else(|| invalid(URI_FIELD, "invalid buffer URI bounds"))?;
    let end = start
        .checked_add(quoted.len())
        .filter(|&n| n <= input.len())
        .ok_or_else(|| invalid(URI_FIELD, "invalid buffer URI bounds"))?;
    let meta_len = input.len() - raw.len();
    if meta_len > MAX_JSON {
        return Err(metadata_error());
    }
    let n = buffer.byte_length;
    if n == 0 {
        return Err(invalid(
            "buffers[0].byteLength",
            "glTF buffer must be nonempty",
        ));
    }
    if n > MAX_IMPORT_BYTES {
        return Err(limit_error());
    }
    let uri: Cow<'_, str> = if raw.as_bytes().contains(&b'\\') {
        Cow::Owned(
            serde_json::from_str(quoted).map_err(|_| invalid(URI_FIELD, "invalid escaped URI"))?,
        )
    } else {
        Cow::Borrowed(raw)
    };
    let data = uri.strip_prefix(crate::glb::TEXT_BUFFER_PREFIX)
        .or_else(|| uri.strip_prefix("data:application/octet-stream;base64,"))
        .ok_or_else(|| unsupported(URI_FIELD, "expected an embedded glTF-buffer or octet-stream base64 URI (no external resources)"))?;
    if encoded_len(n, true) != Some(data.len()) {
        return Err(invalid(
            URI_FIELD,
            "base64 length does not match buffer byteLength",
        ));
    }
    let mut bin = vec![0; n];
    let wrote = STANDARD
        .decode_slice(data, &mut bin)
        .map_err(|_| invalid(URI_FIELD, "invalid base64 or buffer byteLength mismatch"))?;
    if wrote != n {
        return Err(invalid(
            URI_FIELD,
            "decoded size does not match buffer byteLength",
        ));
    }
    drop(uri);
    // Remove the large payload before reusing the typed GLB Document. The
    // empty string marks textual framing and can never be treated as a path.
    let mut metadata = Vec::with_capacity(meta_len);
    metadata.extend_from_slice(&input[..start]);
    metadata.extend_from_slice(b"\"\"");
    metadata.extend_from_slice(&input[end..]);
    Ok((metadata, bin))
}

pub(super) fn format_error(mut e: super::super::ImportError) -> super::super::ImportError {
    e.code = match e.code {
        "invalid_glb" => "invalid_gltf",
        "unsupported_glb" => "unsupported_gltf",
        code => code,
    };
    e
}
