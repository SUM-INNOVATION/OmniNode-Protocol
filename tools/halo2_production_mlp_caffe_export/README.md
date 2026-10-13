# `tools/halo2_production_mlp_caffe_export` — Caffe exporter for the production MLP (with auditable pure-NumPy fallback)

Python script that produces / verifies `crates/omni-proofs-halo2-production-mlp/tests/fixtures/caffe_corpus.json` for the production `production-fixedpoint-mlp-v1` spec (`16 → 32 → 16 → 8` with ReLU).

It serves the production spec only. The bounded `halo2-mlp-v1` reference spec has its own exporter, [`tools/caffe_export/`](../caffe_export/), whose dual-mode behaviour this one mirrors exactly.

Caffe is an equal primary compatibility target alongside RUMUS, PyTorch and TensorFlow, but its Python bindings are not installable from PyPI or from the current Ubuntu archives. As in the reference exporter, the real-Caffe path is an explicit stub (`compute_real_caffe`), and the exporter falls back to a pure-NumPy emulation of the same canonical arithmetic. The corpus file records which path produced it — fallbacks are never silent.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r tools/halo2_production_mlp_caffe_export/requirements.txt
```

## Usage

```bash
# Verify: the Caffe path reproduces every corpus.json entry, and the committed
# caffe_corpus.json carries the same entries.
python3 tools/halo2_production_mlp_caffe_export/halo2_production_mlp_caffe_export.py corpus-verify

# Regenerate the committed caffe_corpus.json.
python3 tools/halo2_production_mlp_caffe_export/halo2_production_mlp_caffe_export.py corpus-regen

# Force the pure-NumPy path even if a caffe module is importable.
python3 tools/halo2_production_mlp_caffe_export/halo2_production_mlp_caffe_export.py corpus-regen --force-numpy
```

Pass `--spec` / `--corpus-in` / `--corpus-out` to override paths.

Both modes refuse a spec whose `spec_name` / `spec_version`, `architecture.layers` or `quantization` contract differs from the one implemented here, run the spec's `canonical_evaluation.input` and check all five pinned stages, then run every `corpus.json` entry and fail on any output or hash drift before anything is written. `corpus-verify` compares label, input, output, input_hash and output_hash per entry (plus entry count and the spec header), like the reference exporters' `corpus-verify`; provenance metadata is reported, not asserted.

## Runtime-mode contract (file-level)

| Real Caffe available and implemented | `generation_mode`          | `generator_metadata.runtime_mode` | `caffe_runtime_present` |
|--------------------------------------|----------------------------|-----------------------------------|-------------------------|
| Yes                                  | `LiveExport`               | `caffe-runtime`                   | `true`                  |
| No (or stubbed, or `--force-numpy`)  | `PureNumpyCompatibility`   | `pure-numpy-emulation`            | `false`                 |

The fallback also records `generator_metadata.fallback_reason`.

## Arithmetic contract

Per dense layer, on `np.int64` arrays:

1. `acc = input.int64 @ W.int64` — exact, no overflow.
2. `with_bias = acc + (bias.int64 << scale_log2)` — bias enters the widened scale² domain before requantization.
3. `q = round_half_away_from_zero_div(with_bias, scale_log2)` — `(|n| + d/2) // d` with the sign restored.
4. `out = clip(q, -32768, 32767).astype(int16)`.

ReLU (`maximum(x, 0)`) follows the first two dense layers.

## CI

`.github/workflows/production-mlp-exporters.yml` (job `python-export`, `caffe`) installs these requirements on a GitHub-hosted runner, runs `corpus-regen` into `$RUNNER_TEMP` and uploads that file as the `production-mlp-caffe-corpus` artifact, then runs `corpus-verify` against the committed file. No Caffe runtime exists on the runner, so CI exercises the `PureNumpyCompatibility` path.
