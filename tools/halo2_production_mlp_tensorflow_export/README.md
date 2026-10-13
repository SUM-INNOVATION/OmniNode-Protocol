# `tools/halo2_production_mlp_tensorflow_export` — TensorFlow exporter for the production MLP

Python script that produces / verifies `crates/omni-proofs-halo2-production-mlp/tests/fixtures/tensorflow_corpus.json` by running the production `production-fixedpoint-mlp-v1` spec (`16 → 32 → 16 → 8` with ReLU) through TensorFlow with **explicit `tf.int64` integer arithmetic** (no `tf.quantization` / `tf.lite` quantization APIs).

It serves the production spec only. The bounded `halo2-mlp-v1` reference spec has its own exporter, [`tools/tensorflow_export/`](../tensorflow_export/).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r tools/halo2_production_mlp_tensorflow_export/requirements.txt
```

CPU-only is sufficient.

## Usage

```bash
# Verify: TensorFlow reproduces every corpus.json entry, and the committed
# tensorflow_corpus.json carries the same entries.
python3 tools/halo2_production_mlp_tensorflow_export/halo2_production_mlp_tensorflow_export.py corpus-verify

# Regenerate the committed tensorflow_corpus.json (generation_mode = LiveExport).
python3 tools/halo2_production_mlp_tensorflow_export/halo2_production_mlp_tensorflow_export.py corpus-regen
```

Pass `--spec` / `--corpus-in` / `--corpus-out` to override paths.

Both modes refuse a spec whose `spec_name` / `spec_version`, `architecture.layers` or `quantization` contract differs from the one implemented here, run the spec's `canonical_evaluation.input` and check all five pinned stages, then run every `corpus.json` entry and fail on any output or hash drift before anything is written. `corpus-verify` compares label, input, output, input_hash and output_hash per entry (plus entry count and the spec header), like the reference exporters' `corpus-verify`; provenance metadata (TensorFlow version, generation mode) is reported, not asserted.

## Arithmetic contract

Per dense layer, on `tf.int64` tensors:

1. `acc = matvec(transpose(W.int64), input.int64)` — exact, no overflow.
2. `with_bias = acc + tf.bitwise.left_shift(bias.int64, scale_log2)` — bias enters the widened scale² domain before requantization.
3. `q = round_half_away_from_zero_div(with_bias, scale_log2)` — `(|n| + d/2) // d` with the sign restored.
4. `out = cast(clip_by_value(q, -32768, 32767), int16)`.

ReLU (`maximum(x, 0)`) follows the first two dense layers.

## CI

`.github/workflows/production-mlp-exporters.yml` (job `python-export`, `tensorflow`) installs these requirements on a GitHub-hosted runner, runs `corpus-regen` into `$RUNNER_TEMP` and uploads that file as the `production-mlp-tensorflow-corpus` artifact, then runs `corpus-verify` against the committed file.
