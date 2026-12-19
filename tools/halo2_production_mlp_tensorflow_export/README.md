# `tools/halo2_production_mlp_tensorflow_export` — TensorFlow exporter for the production MLP

Python script that produces / verifies `crates/omni-proofs-halo2-production-mlp/tests/fixtures/tensorflow_corpus.json` by running the production `production-fixedpoint-mlp-v1` spec (`16 → 32 → 16 → 8` with ReLU) through TensorFlow with **explicit `tf.int64` integer arithmetic** (no `tf.quantization` / `tf.lite` quantization APIs).

It serves the production spec only. The bounded `halo2-mlp-v1` reference spec has its own exporter, [`tools/tensorflow_export/`](../tensorflow_export/).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r tools/halo2_production_mlp_tensorflow_export/requirements.txt
```

CPU-only is sufficient. The pins are exact (`tensorflow==2.22.0`, `numpy==2.5.4`, `blake3==1.0.11`): the committed `tensorflow_corpus.json` records them.

## Usage

```bash
# Verify: TensorFlow reproduces every corpus.json entry, and the committed
# tensorflow_corpus.json is byte-identical to what corpus-regen writes here.
python3 tools/halo2_production_mlp_tensorflow_export/halo2_production_mlp_tensorflow_export.py corpus-verify
# On a host with another TensorFlow / Python version: compare the entries only.
python3 tools/halo2_production_mlp_tensorflow_export/halo2_production_mlp_tensorflow_export.py corpus-verify --entries-only

# Regenerate the committed tensorflow_corpus.json (generation_mode = LiveExport).
python3 tools/halo2_production_mlp_tensorflow_export/halo2_production_mlp_tensorflow_export.py corpus-regen
```

Pass `--spec` / `--corpus-in` / `--corpus-out` to override paths.

Both modes refuse a spec whose `spec_name` / `spec_version`, `architecture.layers` or `quantization` contract differs from the one implemented here, run the spec's `canonical_evaluation.input` and check all five pinned stages, then run every `corpus.json` entry and fail on any output or hash drift before anything is written. `corpus-verify` compares label, input, output, input_hash, output_hash and trace_blake3 per entry and per seeded entry (plus both counts and the spec header), then byte identity (see below).

## Provenance and the seeded input set

Besides the 16 `corpus.json` entries, the file carries `seeded_entries`: TensorFlow's outputs for 64 seeded inputs (`SEED = "production-fixedpoint-mlp-v1/seeded-inputs/1"`; seeded entry `i` has as input the 32-byte BLAKE3 hash of the UTF-8 string `"<SEED>:<i>"`, read as 16 little-endian i16 values, generator `blake3-i16le-v1`). `generator_metadata` records the runtime and Python, NumPy and blake3 versions, the platform, `regen_command`, `input_set` (path, BLAKE3 hash and entry count of `corpus.json`; seed, generator, seeded count) and `outputs_blake3`, a BLAKE3 hash over every output in order; every entry records `trace_blake3`, a BLAKE3 hash over the five stages of its forward pass. `crates/omni-proofs-halo2-production-mlp/tests/cross_framework_corpus.rs` re-derives the seeded inputs and checks every output against `canonical_evaluate` and every trace against the canonical evaluator's stages, bit for bit.

`corpus-verify` requires the committed file to be byte-identical to what `corpus-regen` writes on the host, so the committed provenance must be this runtime's. `requirements.txt` pins every package exactly, and CI runs Python 3.12.12 on ubuntu-24.04: the committed file is the one that runtime writes. On a host with another runtime version, pass `--entries-only` to compare the entries alone.

## Arithmetic contract

Per dense layer, on `tf.int64` tensors:

1. `acc = reduce_sum(expand_dims(input.int64, 1) * W.int64, axis=0)` — exact, no overflow (elementwise int64 `Mul` + `Sum`, so the exporter does not depend on `MatMul` having an int64 CPU kernel).
2. `with_bias = acc + tf.bitwise.left_shift(bias.int64, scale_log2)` — bias enters the widened scale² domain before requantization.
3. `q = round_half_away_from_zero_div(with_bias, scale_log2)` — `(|n| + d/2) // d` with the sign restored.
4. `out = cast(clip_by_value(q, -32768, 32767), int16)`.

ReLU (`maximum(x, 0)`) follows the first two dense layers.

## CI

`.github/workflows/production-mlp-exporters.yml` (job `python-export`, `tensorflow`) installs these requirements with Python 3.12.12 on a GitHub-hosted ubuntu-24.04 runner, runs `corpus-regen` into `$RUNNER_TEMP` and uploads that file (with `pip freeze`) as the `production-mlp-tensorflow-corpus` artifact. Job `canonical-equality` runs `cross_framework_corpus` on it, and job `committed-fixtures` requires the committed `tensorflow_corpus.json` to be byte-identical to it. To update the committed file, commit it from that artifact.
