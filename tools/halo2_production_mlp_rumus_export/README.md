# `tools/halo2_production_mlp_rumus_export` — RUMUS exporter for the production MLP

Standalone Cargo package (not a workspace member) that produces / verifies `crates/omni-proofs-halo2-production-mlp/tests/fixtures/rumus_corpus.json` by running the production `production-fixedpoint-mlp-v1` spec (`16 → 32 → 16 → 8` with ReLU) through `rumus = "=0.4.0"`'s deterministic CPU `FixedI16` path.

It serves the production spec only. The bounded `halo2-mlp-v1` (`4 → 8 → 4`) reference spec has its own exporter, [`tools/rumus_export/`](../rumus_export/); the two share no code and no fixture paths.

## Why standalone

The root `Cargo.toml` declares `exclude = ["tools"]`, so `cargo build -p omni-node` cannot reach `rumus` through this package. CI asserts this on every run (see below).

## What it does

1. Parses `crates/omni-proofs-halo2-production-mlp/assets/canonical_spec.json` and refuses any spec whose `spec_name` / `spec_version`, `architecture.layers`, or `quantization` contract (i16 values, i64 accumulator, round-nearest-ties-away-from-zero, bias in the widened domain before saturation, saturate to i16, i16 little-endian) differs from what RUMUS's fixed path implements. RUMUS's own named semantics (`rumus::fixed::FIXED_ROUNDING`, `FIXED_OVERFLOW`) are checked too.
2. Builds the stack from RUMUS primitives: three `rumus::fixed::FixedLinear` layers (`i16 × i16` products accumulated in `i64`, bias promoted `<< scale_log2` before `rumus::fixed::requantize`) with `rumus::fixed::relu` between them. No arithmetic is re-implemented here.
3. Runs the spec's `canonical_evaluation.input` and checks all five pinned stages (`hidden1_pre_relu`, `hidden1_after_relu`, `hidden2_pre_relu`, `hidden2_after_relu`, `output`).
4. Runs every entry of the ground-truth `tests/fixtures/corpus.json` and fails on any output or hash drift before anything is written.

## Usage

```bash
# Verify: RUMUS reproduces corpus.json, and the committed rumus_corpus.json
# carries the same entries AND is byte-identical to corpus-regen output.
cargo run --release --manifest-path tools/halo2_production_mlp_rumus_export/Cargo.toml -- corpus-verify

# Regenerate the committed rumus_corpus.json.
cargo run --release --manifest-path tools/halo2_production_mlp_rumus_export/Cargo.toml -- corpus-regen
```

Pass `--spec` / `--corpus-in` / `--corpus-out` to override paths. Output is rendered exactly as `tools/halo2_production_mlp_regen` renders the other corpora (`serde_json::to_string_pretty` + trailing newline).

The committed file records `generation_mode = LiveExport`, `runtime_mode = rumus-fixed-linear`, `rumus_version = 0.4.0`, and RUMUS's rounding / overflow identifiers.

## CI

`.github/workflows/production-mlp-exporters.yml` (job `rumus-export`) runs `corpus-verify` with `--locked` on every push / pull request to `main` that touches the exporters, the production spec or its fixtures, and asserts that neither this package nor `rumus` appears in the root workspace.

## If RUMUS regresses

If `rumus = "=0.4.0"` stops resolving, `rumus::fixed` changes shape, or its arithmetic stops matching the canonical spec, this exporter fails (compile error, contract refusal, or drift). Do not hand-edit `rumus_corpus.json` back to a placeholder — surface the blocker and update the spec or the pinned RUMUS version explicitly.
