# Working on RozzModeling
- Read PROGRESS.md, KNOWN_ISSUES.md, and NEXT_TASK.md before changing the code.
- Keep the end-to-end demo working: generate → inspect → edit → render → export.
- Put production behavior in tests; do not add empty subsystems. Maintain strict bounds on the scene, command input, allocation sizes, and render dimensions.
- Preserve machine-readable error codes and version semantics for the JSON interface.
- Never label estimates as measurements. Record commands, environment, scene, resolution, sample count, and comparable output quality.
- Run `cargo fmt --all -- --check`, `cargo clippy --locked --all-targets -- -D warnings`, `cargo test --locked`, and `cargo build --release --locked`. Run the window smoke test when a display is available; exercise the headless CLI independently.
- Record results and outstanding work in PROGRESS.md, BENCHMARKS.md and NEXT_TASK.md.
