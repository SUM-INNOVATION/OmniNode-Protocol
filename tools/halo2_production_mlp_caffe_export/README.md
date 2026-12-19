# `tools/halo2_production_mlp_caffe_export` — Caffe exporter for the production MLP (with auditable pure-NumPy fallback)

Python script that produces / verifies `crates/omni-proofs-halo2-production-mlp/tests/fixtures/caffe_corpus.json` for the production `production-fixedpoint-mlp-v1` spec (`16 → 32 → 16 → 8` with ReLU).

It serves the production spec only. The bounded `halo2-mlp-v1` reference spec has its own exporter, [`tools/caffe_export/`](../caffe_export/), whose dual-mode behaviour this one mirrors exactly.

Caffe is an equal primary compatibility target alongside RUMUS, PyTorch and TensorFlow, but its Python bindings are not installable from PyPI or from the current Ubuntu archives. As in the reference exporter, the real-Caffe path is an explicit stub (`compute_real_caffe`), and the exporter falls back to a pure-NumPy emulation of the same canonical arithmetic. The corpus file records which path produced it — fallbacks are never silent.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r tools/halo2_production_mlp_caffe_export/requirements.txt
```

The pins are exact (`numpy==2.5.4`, `blake3==1.0.11`): the committed `caffe_corpus.json` records them.

## Usage

```bash
# Verify: the Caffe path reproduces every corpus.json entry, and the committed
# caffe_corpus.json is byte-identical to what corpus-regen writes here.
python3 tools/halo2_production_mlp_caffe_export/halo2_production_mlp_caffe_export.py corpus-verify
# On a host with another NumPy / Python version: compare the entries only.
python3 tools/halo2_production_mlp_caffe_export/halo2_production_mlp_caffe_export.py corpus-verify --entries-only

# Regenerate the committed caffe_corpus.json.
python3 tools/halo2_production_mlp_caffe_export/halo2_production_mlp_caffe_export.py corpus-regen

# Force the pure-NumPy path even if a caffe module is importable.
python3 tools/halo2_production_mlp_caffe_export/halo2_production_mlp_caffe_export.py corpus-regen --force-numpy
```

Pass `--spec` / `--corpus-in` / `--corpus-out` to override paths.

Both modes refuse a spec whose `spec_name` / `spec_version`, `architecture.layers` or `quantization` contract differs from the one implemented here, run the spec's `canonical_evaluation.input` and check all five pinned stages, then run every `corpus.json` entry and fail on any output or hash drift before anything is written. `corpus-verify` compares label, input, output, input_hash, output_hash and trace_blake3 per entry and per seeded entry (plus both counts and the spec header), then byte identity (see below).

## Provenance and the seeded input set

Besides the 16 `corpus.json` entries, the file carries `seeded_entries`: the selected path's outputs for 64 seeded inputs (`SEED = "production-fixedpoint-mlp-v1/seeded-inputs/1"`; seeded entry `i` has as input the 32-byte BLAKE3 hash of the UTF-8 string `"<SEED>:<i>"`, read as 16 little-endian i16 values, generator `blake3-i16le-v1`). `generator_metadata` records the runtime mode and Python, NumPy and blake3 versions, the platform, `regen_command`, `input_set` (path, BLAKE3 hash and entry count of `corpus.json`; seed, generator, seeded count) and `outputs_blake3`, a BLAKE3 hash over every output in order; every entry records `trace_blake3`, a BLAKE3 hash over the five stages of its forward pass. `crates/omni-proofs-halo2-production-mlp/tests/cross_framework_corpus.rs` re-derives the seeded inputs and checks every output against `canonical_evaluate` and every trace against the canonical evaluator's stages, bit for bit.

`corpus-verify` requires the committed file to be byte-identical to what `corpus-regen` writes on the host, so the committed provenance must be this host's. `requirements.txt` pins every package exactly, and CI runs Python 3.12.12 on ubuntu-24.04: the committed file is the one that runtime writes. On a host with another runtime version, pass `--entries-only` to compare the entries alone.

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

`.github/workflows/production-mlp-exporters.yml` (job `python-export`, `caffe`) installs these requirements with Python 3.12.12 on a GitHub-hosted ubuntu-24.04 runner, runs `corpus-regen` into `$RUNNER_TEMP` and uploads that file (with `pip freeze`) as the `production-mlp-caffe-corpus` artifact. Job `canonical-equality` runs `cross_framework_corpus` on it, and job `committed-fixtures` requires the committed `caffe_corpus.json` to be byte-identical to it. To update the committed file, commit it from that artifact. No Caffe runtime exists on the runner, so CI exercises the `PureNumpyCompatibility` path.
