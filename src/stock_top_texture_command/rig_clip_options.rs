//! Shared clip options and report fields on both checked backends.
use super::{profile, usage};
use crate::Result;
use serde_json::{json, Value};

pub(super) fn clip_arity(args: &[String], old: usize) -> bool {
    let len = args.len();
    len == old
        || ((len == old + 2 || len == old + 4)
            && args
                .as_chunks::<2>()
                .0
                .iter()
                .any(|pair| pair[0] == "--clip"))
}

pub(super) fn clip_value<'a>(slot: &mut Option<&'a str>, value: &'a str) -> Result<()> {
    if slot.is_some() {
        return Err(usage("--clip", "duplicate option"));
    }
    if !profile::valid_clip_name(value) {
        return Err(usage(
            "--clip",
            "expected the exact short authored clip name",
        ));
    }
    *slot = Some(value);
    Ok(())
}

pub(super) fn report_wide(report: &mut Value, [three, four]: [usize; 2]) {
    if three != 0 || four != 0 {
        report["weight_mode"] = json!("blend_four");
        report["three_weight_vertices"] = json!(three);
        report["four_weight_vertices"] = json!(four);
    }
}
