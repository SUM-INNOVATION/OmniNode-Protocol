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
5. Runs a seeded input set and writes it as `seeded_entries`: 64 inputs, seeded entry `i` taking as input the 32-byte BLAKE3 hash of the UTF-8 string `"production-fixedpoint-mlp-v1/seeded-inputs/1:<i>"`, read as 16 little-endian i16 values (generator `blake3-i16le-v1`, shared by all four production exporters). Every entry also records `trace_blake3`, a BLAKE3 hash over the five stages of its forward pass. `crates/omni-proofs-halo2-production-mlp/tests/cross_framework_corpus.rs` re-derives these inputs and checks every output against `canonical_evaluate` and every trace against the canonical evaluator's stages, bit for bit.

## Usage

```bash
# Verify: RUMUS reproduces corpus.json, and the committed rumus_corpus.json
# carries the same entries AND is byte-identical to corpus-regen output.
cargo run --release --manifest-path tools/halo2_production_mlp_rumus_export/Cargo.toml -- corpus-verify

# Regenerate the committed rumus_corpus.json.
cargo run --release --manifest-path tools/halo2_production_mlp_rumus_export/Cargo.toml -- corpus-regen
```

Pass `--spec` / `--corpus-in` / `--corpus-out` to override paths. Output is rendered exactly as `tools/halo2_production_mlp_regen` renders the other corpora (`serde_json::to_string_pretty` + trailing newline).

The committed file records `generation_mode = LiveExport`, `runtime_mode = rumus-fixed-linear`, `rumus_version = 0.4.0`, RUMUS's rounding / overflow identifiers, `regen_command`, `input_set` (path, BLAKE3 hash and entry count of `corpus.json`; seed, generator, seeded count) and `outputs_blake3`, a BLAKE3 hash over every output in order. RUMUS's output does not depend on the host, so `corpus-regen` reproduces the committed bytes on any host.

## CI

`.github/workflows/production-mlp-exporters.yml` (job `rumus-export`) runs on every push / pull request to `main` that touches the exporters, the production crate's sources, spec or fixtures: it asserts that neither this package nor `rumus` appears in the root workspace, runs `corpus-regen --locked` into `$RUNNER_TEMP` and uploads the result as the `production-mlp-rumus-corpus` artifact. Job `canonical-equality` runs `cross_framework_corpus` on that file, and job `committed-fixtures` requires the committed `rumus_corpus.json` to be byte-identical to it (what `corpus-verify` checks locally).

## If RUMUS regresses

If `rumus = "=0.4.0"` stops resolving, `rumus::fixed` changes shape, or its arithmetic stops matching the canonical spec, this exporter fails (compile error, contract refusal, or drift). Do not hand-edit `rumus_corpus.json` back to a placeholder — surface the blocker and update the spec or the pinned RUMUS version explicitly.
