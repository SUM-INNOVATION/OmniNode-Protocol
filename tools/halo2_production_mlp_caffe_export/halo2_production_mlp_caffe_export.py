#!/usr/bin/env python3
"""Issue #75 -- Caffe exporter for the production fixed-point MLP
(with the auditable pure-NumPy fallback).

Serves the production ``production-fixedpoint-mlp-v1`` spec
(16 -> 32 -> 16 -> 8 with ReLU) only. Reads
``crates/omni-proofs-halo2-production-mlp/assets/canonical_spec.json`` and
the ground-truth ``tests/fixtures/corpus.json`` (written by
``tools/halo2_production_mlp_regen generate-corpus`` from the pure-Rust
canonical evaluator), re-runs every entry, and:

  corpus-verify (default)  asserts the Caffe path reproduces every
                           corpus.json entry and that the committed
                           caffe_corpus.json carries the same entries
                           (label, input, output, input_hash, output_hash);
  corpus-regen             (re)writes caffe_corpus.json.

Both modes first run the spec's own canonical_evaluation.input and check
all five pinned stages (hidden1_pre_relu ... output), and refuse a spec
whose declared architecture or quantization contract differs from the one
implemented here.

The file also carries seeded_entries, this runtime's outputs for a seeded
input set (SEED, SEEDED_COUNT, generator blake3-i16le-v1), and a provenance
block in generator_metadata: framework, Python, NumPy and blake3 versions,
platform, regen command, the input set (BLAKE3 of corpus.json, seed,
counts) and outputs_blake3, a BLAKE3 hash over every output. Every entry
also records trace_blake3, a BLAKE3 hash over all five stages of its
forward pass. tests/cross_framework_corpus.rs re-derives the seeded inputs
and checks every output against canonical_evaluate and every trace against
the canonical evaluator's stages. corpus-verify requires the
committed file to be byte-identical to corpus-regen output on the host
(--entries-only relaxes that for a host with another runtime version).

Runtime modes mirror tools/caffe_export/ (the bounded halo2-mlp-v1
reference exporter) exactly, and are file-level -- the whole corpus comes
from one path, and the file records which:

  real Caffe present and implemented: generation_mode = LiveExport,
      generator_metadata.runtime_mode = "caffe-runtime",
      generator_metadata.caffe_runtime_present = true.
  otherwise (or --force-numpy):       generation_mode = PureNumpyCompatibility,
      generator_metadata.runtime_mode = "pure-numpy-emulation",
      generator_metadata.caffe_runtime_present = false.

As in the reference exporter, the real-Caffe path is an explicit stub:
Caffe's Python bindings are not installable from PyPI or from the current
Ubuntu archives, so no host this project uses (developer or CI) can run
it. Fallbacks are never silent.

Usage:
    python3 tools/halo2_production_mlp_caffe_export/halo2_production_mlp_caffe_export.py corpus-verify
    python3 tools/halo2_production_mlp_caffe_export/halo2_production_mlp_caffe_export.py corpus-regen [--force-numpy]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

REQUIREMENTS = "tools/halo2_production_mlp_caffe_export/requirements.txt"

try:
    import numpy as np
except ImportError as e:
    sys.exit(f"numpy not installed: {e}. Run `pip install -r {REQUIREMENTS}`.")

try:
    import blake3
except ImportError as e:
    sys.exit(f"blake3 not installed: {e}. Run `pip install -r {REQUIREMENTS}`.")


TOOL = "halo2_production_mlp_caffe_export"
FRAMEWORK = "Caffe"
CORPUS_FILE = "caffe_corpus.json"
SPEC_NAME = "production-fixedpoint-mlp-v1"
SPEC_VERSION = 1
INPUT_DIM, HIDDEN1_DIM, HIDDEN2_DIM, OUTPUT_DIM = 16, 32, 16, 8

# The layer stack this exporter drives, exactly as canonical_spec.json
# declares it.
EXPECTED_LAYERS = [
    {"kind": "Dense", "input_dim": 16, "output_dim": 32, "weights_ref": "W1", "biases_ref": "B1"},
    {"kind": "ReLU"},
    {"kind": "Dense", "input_dim": 32, "output_dim": 16, "weights_ref": "W2", "biases_ref": "B2"},
    {"kind": "ReLU"},
    {"kind": "Dense", "input_dim": 16, "output_dim": 8, "weights_ref": "W3", "biases_ref": "B3"},
]

# The numeric contract implemented below, as canonical_spec.json names it.
EXPECTED_QUANTIZATION = {
    "dtype": "i16",
    "accumulator_dtype": "i64",
    "rounding": "round-nearest-ties-away-from-zero",
    "bias_application": "widened-domain-before-saturation",
    "overflow": "saturate-to-i16",
    "tensor_encoding": "i16-little-endian",
}

STAGES = ("hidden1_pre_relu", "hidden1_after_relu", "hidden2_pre_relu", "hidden2_after_relu", "output")

# The ground-truth corpus, as recorded in the provenance block.
CORPUS_REL = "crates/omni-proofs-halo2-production-mlp/tests/fixtures/corpus.json"

# Seeded input set, shared by all four production-MLP exporters and
# re-derived by tests/cross_framework_corpus.rs: seeded entry i (label
# seeded_NNN) has as input the 32-byte BLAKE3 hash of the UTF-8 string
# f"{SEED}:{i}", read as 16 little-endian i16 values.
SEEDED_GENERATOR = "blake3-i16le-v1"
SEED = "production-fixedpoint-mlp-v1/seeded-inputs/1"
SEEDED_COUNT = 64


def fail(msg: str):
    sys.exit(f"{TOOL}: error: {msg}")


def workspace_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def crate_dir() -> Path:
    return workspace_root() / "crates/omni-proofs-halo2-production-mlp"


# ---------------------------------------------------------------------------
# Spec loading + contract checks
# ---------------------------------------------------------------------------

def i16_list(value, length: int, what: str) -> list[int]:
    if not isinstance(value, list) or len(value) != length:
        fail(f"{what} must be a list of {length} integers")
    for i, v in enumerate(value):
        if isinstance(v, bool) or not isinstance(v, int) or not -32768 <= v <= 32767:
            fail(f"{what}[{i}] = {v!r} is not an i16")
    return list(value)


def spec_matrix(spec: dict, name: str, rows: int, cols: int) -> list[list[int]]:
    w = spec["weights"][name]
    if w.get("shape") != [rows, cols]:
        fail(f"weights.{name} must be [{rows}, {cols}], spec declares {w.get('shape')}")
    values = w.get("values")
    if not isinstance(values, list) or len(values) != rows:
        fail(f"weights.{name} must have {rows} rows")
    return [i16_list(row, cols, f"weights.{name}[{r}]") for r, row in enumerate(values)]


def spec_vector(spec: dict, name: str, n: int) -> list[int]:
    b = spec["weights"][name]
    if b.get("shape") != [n]:
        fail(f"weights.{name} must be [{n}], spec declares {b.get('shape')}")
    return i16_list(b.get("values"), n, f"weights.{name}")


def check_contract(spec: dict) -> int:
    """Refuse any spec this exporter does not implement; return scale_log2."""
    if spec.get("spec_name") != SPEC_NAME or spec.get("spec_version") != SPEC_VERSION:
        fail(
            f"spec is {spec.get('spec_name')}/v{spec.get('spec_version')}, "
            f"this exporter serves {SPEC_NAME}/v{SPEC_VERSION} only"
        )
    if spec.get("architecture", {}).get("layers") != EXPECTED_LAYERS:
        fail("architecture.layers is not the Dense(16->32) ReLU Dense(32->16) ReLU Dense(16->8) stack this exporter drives")
    q = spec.get("quantization", {})
    for field, want in EXPECTED_QUANTIZATION.items():
        if q.get(field) != want:
            fail(f"quantization.{field} = {q.get(field)!r}; this exporter implements {want!r}")
    scale_log2 = q.get("scale_log2")
    if isinstance(scale_log2, bool) or not isinstance(scale_log2, int) or not 0 <= scale_log2 <= 15:
        fail(f"quantization.scale_log2 = {scale_log2!r} is not in [0, 15]")
    if q.get("scale") != 1 << scale_log2:
        fail(f"quantization.scale = {q.get('scale')!r} is not 2^scale_log2 = {1 << scale_log2}")
    return scale_log2


# ---------------------------------------------------------------------------
# Caffe / pure-NumPy arithmetic (explicit np.int64)
# ---------------------------------------------------------------------------

def _try_caffe():
    """Return (caffe_module, version_label) if importable; else (None, None)."""
    try:
        import caffe  # type: ignore
        return caffe, f"caffe {getattr(caffe, '__version__', 'unknown')}"
    except Exception:
        return None, None


def compute_real_caffe(caffe, spec: dict):
    """Reserved for a contributor with a working Caffe install.

    Caffe has no integer fixed-point path, so a real-Caffe implementation
    would drive Caffe's InnerProduct layers to produce each dense layer's
    accumulator and then apply the canonical requantization below. Such an
    implementation must set runtime_mode = "caffe-runtime" and
    caffe_runtime_present = true, and is only sound if it proves its float
    accumulators exact. Until then this stub raises and the exporter falls
    back to the auditable pure-NumPy emulation -- the same posture as
    tools/caffe_export/.
    """
    raise NotImplementedError(
        "the real-Caffe path is intentionally left as a stub: Caffe's Python "
        "bindings are not installable on the hosts this project uses. The "
        "exporter falls back to the auditable pure-NumPy emulation."
    )


def round_half_away_from_zero_div(n: np.ndarray, scale_log2: int) -> np.ndarray:
    """Integer-domain round-half-away-from-zero divide by 2**scale_log2.

    Matches the spec's ``quantization.rounding``. np.int64 in, np.int64 out.
    """
    assert n.dtype == np.int64
    d = 1 << scale_log2
    half = d >> 1
    sign = np.where(n >= 0, np.int64(1), np.int64(-1))
    abs_n = np.where(n >= 0, n, -n)
    q = (abs_n + half) // d
    return sign * q


def saturate_to_i16(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -32768, 32767).astype(np.int16)


def dense_numpy(input_i16: np.ndarray, weights_i16: np.ndarray, biases_i16: np.ndarray, scale_log2: int) -> np.ndarray:
    """Pure-NumPy canonical dense layer.

    input_i16:   [in]       np.int16 (fixed-point at scale 2**scale_log2)
    weights_i16: [in, out]  np.int16 (same scale)
    biases_i16:  [out]      np.int16 (same scale)
    Returns np.int16 [out] at the same scale.
    """
    x = input_i16.astype(np.int64)
    w = weights_i16.astype(np.int64)
    b = biases_i16.astype(np.int64)
    acc = x @ w                                                # int64 accumulator, [out]
    assert acc.dtype == np.int64
    with_bias = acc + (b << scale_log2)                        # bias enters scale^2 domain before saturation
    q = round_half_away_from_zero_div(with_bias, scale_log2)   # back to scale S
    return saturate_to_i16(q)


def relu_i16(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, np.int16(0)).astype(np.int16)


class Mlp:
    """The production 16 -> 32 -> 16 -> 8 stack as int16 NumPy arrays
    (the pure-NumPy Caffe fallback)."""

    def __init__(self, spec: dict, scale_log2: int, fallback_reason: str):
        self.scale_log2 = scale_log2
        self.fallback_reason = fallback_reason
        self.w1 = np.array(spec_matrix(spec, "W1", INPUT_DIM, HIDDEN1_DIM), dtype=np.int16)
        self.b1 = np.array(spec_vector(spec, "B1", HIDDEN1_DIM), dtype=np.int16)
        self.w2 = np.array(spec_matrix(spec, "W2", HIDDEN1_DIM, HIDDEN2_DIM), dtype=np.int16)
        self.b2 = np.array(spec_vector(spec, "B2", HIDDEN2_DIM), dtype=np.int16)
        self.w3 = np.array(spec_matrix(spec, "W3", HIDDEN2_DIM, OUTPUT_DIM), dtype=np.int16)
        self.b3 = np.array(spec_vector(spec, "B3", OUTPUT_DIM), dtype=np.int16)

    def forward(self, input_list: list[int]) -> dict:
        x = np.array(input_list, dtype=np.int16)
        h1_pre = dense_numpy(x, self.w1, self.b1, self.scale_log2)
        h1 = relu_i16(h1_pre)
        h2_pre = dense_numpy(h1, self.w2, self.b2, self.scale_log2)
        h2 = relu_i16(h2_pre)
        out = dense_numpy(h2, self.w3, self.b3, self.scale_log2)
        stages = (h1_pre, h1, h2_pre, h2, out)
        return {name: [int(v) for v in t.tolist()] for name, t in zip(STAGES, stages)}

    def label(self) -> str:
        return f"numpy {np.__version__} (pure-numpy-emulation)"

    def runtime_header(self) -> dict:
        return {
            "framework": FRAMEWORK,
            "framework_version": "Caffe (legacy; runtime-mode varies per dev host)",
            "generation_mode": "PureNumpyCompatibility",
            "generator_metadata": {
                "runtime_mode": "pure-numpy-emulation",
                "caffe_runtime_present": False,
                "fallback_reason": self.fallback_reason,
                "numpy_version": np.__version__,
                "python_version": sys.version.split()[0],
                "exporter": "tools/halo2_production_mlp_caffe_export",
                "regen_command": "python3 tools/halo2_production_mlp_caffe_export/halo2_production_mlp_caffe_export.py corpus-regen",
            },
            "description": "Caffe corpus generated in pure-numpy-emulation mode (file-level runtime "
                           "mode): every entry re-computed through an explicit np.int64 dense+ReLU "
                           "pipeline (bias promoted to the scale^2 domain, round-half-away-from-zero, "
                           "saturate to i16) over the production 16 -> 32 -> 16 -> 8 stack, and "
                           "checked against corpus.json; seeded_entries are checked against "
                           "canonical_evaluate by tests/cross_framework_corpus.rs.",
        }


def add_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--force-numpy", action="store_true",
                   help="Force the pure-NumPy fallback even if real Caffe is importable.")


def make_model(spec: dict, scale_log2: int, args: argparse.Namespace) -> Mlp:
    """Select the runtime once for the whole corpus (file-level mode)."""
    if args.force_numpy:
        reason = "--force-numpy was passed"
    else:
        caffe_module, caffe_label = _try_caffe()
        if caffe_module is None:
            reason = "Caffe Python bindings are not importable on this host"
        else:
            try:
                compute_real_caffe(caffe_module, spec)
            except NotImplementedError as e:
                print(f"{TOOL}: real-Caffe path is stubbed: {e}", file=sys.stderr)
                reason = f"{caffe_label} is importable but the real-Caffe path is a stub"
            else:
                fail("compute_real_caffe() returned, but no caffe-runtime path is wired into Mlp; "
                     "wire it (and its LiveExport metadata) before relying on it")
    print(f"{TOOL}: using the pure-NumPy emulation ({reason}).", file=sys.stderr)
    return Mlp(spec, scale_log2, fallback_reason=(
        f"{reason}; the exporter ran the canonical contract directly in NumPy int64. "
        "The arithmetic is the spec's (deterministic, integer-only). The "
        "PureNumpyCompatibility generation_mode + this metadata block make the "
        "fallback auditable."
    ))


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

def encode_le(values: list[int]) -> bytes:
    return b"".join(int(v).to_bytes(2, "little", signed=True) for v in values)


def hex_blake3(data: bytes) -> str:
    return blake3.blake3(data).hexdigest()


def trace_blake3(trace: dict) -> str:
    """BLAKE3 over all five stages of one forward pass (STAGES order), each
    i16 LE, concatenated: pins every hidden-layer value, not only the output."""
    return hex_blake3(b"".join(encode_le(trace[stage]) for stage in STAGES))


def seeded_input(i: int) -> list[int]:
    """Input of seeded entry ``i`` (generator ``blake3-i16le-v1``)."""
    digest = blake3.blake3(f"{SEED}:{i}".encode("utf-8")).digest()
    return [int.from_bytes(digest[k:k + 2], "little", signed=True) for k in range(0, 2 * INPUT_DIM, 2)]


def check_canonical(spec: dict, model) -> list[int]:
    ev = spec.get("canonical_evaluation", {})
    trace = model.forward(i16_list(ev.get("input"), INPUT_DIM, "canonical_evaluation.input"))
    for stage in STAGES:
        if trace[stage] != ev.get(stage):
            fail(f"canonical_evaluation.{stage}: {FRAMEWORK} produced {trace[stage]}, spec pins {ev.get(stage)}")
    return trace["output"]


def build_payload(spec: dict, spec_hash: str, truth: dict, truth_bytes: bytes, model) -> dict:
    """Re-run every ground-truth entry; fail on any disagreement before anything is written.

    Also runs the seeded input set (``seeded_entries``), records each
    entry's trace_blake3 (tests/cross_framework_corpus.rs checks outputs
    and traces against the canonical evaluator), and records the provenance
    block: runtime environment, input set (corpus hash, seed) and a BLAKE3
    hash over every output.
    """
    for key, want in (
        ("spec_name", spec["spec_name"]),
        ("spec_version", spec["spec_version"]),
        ("spec_hash", spec_hash),
        ("tensor_encoding", spec["quantization"]["tensor_encoding"]),
    ):
        if truth.get(key) != want:
            fail(f"corpus.json {key} = {truth.get(key)!r}, expected {want!r} (from canonical_spec.json)")
    truth_entries = truth.get("entries")
    if not isinstance(truth_entries, list) or not truth_entries:
        fail("corpus.json entries must be a non-empty list")

    entries = []
    all_outputs_le = bytearray()  # every output, in order (entries, then seeded_entries), i16 LE
    for i, entry in enumerate(truth_entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("label"), str):
            fail(f"corpus.json entry {i}: not an object with a string label")
        label = entry["label"]
        input_list = i16_list(entry.get("input"), INPUT_DIM, f"corpus.json entry {label} input")
        truth_output = i16_list(entry.get("output"), OUTPUT_DIM, f"corpus.json entry {label} output")
        trace = model.forward(input_list)
        output = trace["output"]
        if output != truth_output:
            fail(f"{FRAMEWORK} drift on corpus entry {label!r}: {FRAMEWORK} produced {output}, corpus.json has {truth_output}")
        input_hash = hex_blake3(encode_le(input_list))
        output_hash = hex_blake3(encode_le(output))
        for key, ours in (("input_hash", input_hash), ("output_hash", output_hash)):
            if entry.get(key) != ours:
                fail(f"corpus.json entry {label!r} {key} {entry.get(key)!r} != BLAKE3 of LE tensor {ours}")
        all_outputs_le += encode_le(output)
        entries.append({
            "label": label,
            "input": input_list,
            "output": output,
            "input_hash": input_hash,
            "output_hash": output_hash,
            "trace_blake3": trace_blake3(trace),
            "notes": entry.get("notes", ""),
        })

    seeded_entries = []
    for i in range(SEEDED_COUNT):
        input_list = seeded_input(i)
        trace = model.forward(input_list)
        output = trace["output"]
        all_outputs_le += encode_le(output)
        seeded_entries.append({
            "label": f"seeded_{i:03d}",
            "input": input_list,
            "output": output,
            "input_hash": hex_blake3(encode_le(input_list)),
            "output_hash": hex_blake3(encode_le(output)),
            "trace_blake3": trace_blake3(trace),
        })

    payload = model.runtime_header()
    payload["generator_metadata"].update({
        "platform": f"{platform.system()}-{platform.machine()}",
        "blake3_version": metadata.version("blake3"),
        "input_set": {
            "corpus": CORPUS_REL,
            "corpus_blake3": hex_blake3(truth_bytes),
            "corpus_entries": len(entries),
            "seeded_generator": SEEDED_GENERATOR,
            "seed": SEED,
            "seeded_count": SEEDED_COUNT,
        },
        "outputs_blake3": hex_blake3(bytes(all_outputs_le)),
    })
    payload.update({
        "spec_name": spec["spec_name"],
        "spec_version": spec["spec_version"],
        "spec_hash": spec_hash,
        "tensor_encoding": spec["quantization"]["tensor_encoding"],
        "entries": entries,
        "seeded_entries": seeded_entries,
    })
    return payload


def render(payload: dict) -> str:
    # Sorted keys + raw UTF-8, matching serde_json::to_string_pretty as used
    # by tools/halo2_production_mlp_regen for the committed corpora.
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def verify(payload: dict, corpus_out: Path, entries_only: bool) -> None:
    """Compare against the committed corpus file.

    First entry by entry, for a precise error: label, input, output,
    input_hash, output_hash and trace_blake3 of every ``entries`` and
    ``seeded_entries`` item, both counts, and the header the
    cross-framework test pins. Then, unless ``--entries-only``, byte
    identity with what corpus-regen writes on this host, so the committed
    provenance (framework, Python, NumPy and blake3 versions, platform,
    input set, outputs hash) must be this runtime's. CI runs the exact pins in requirements.txt, so there a
    committed file passes only if that runtime produced it.
    ``--entries-only`` is for hosts with another runtime version.
    """
    if not corpus_out.is_file():
        fail(f"{corpus_out}: missing. Run corpus-regen with the pinned runtime and commit the result.")
    on_disk_bytes = corpus_out.read_bytes()
    on_disk = json.loads(on_disk_bytes)
    for key in ("framework", "spec_name", "spec_version", "spec_hash", "tensor_encoding"):
        if on_disk.get(key) != payload[key]:
            fail(f"{corpus_out}: {key} drift: committed {on_disk.get(key)!r}, {FRAMEWORK} run {payload[key]!r}")
    for list_key in ("entries", "seeded_entries"):
        ours, theirs = payload[list_key], on_disk.get(list_key)
        if not isinstance(theirs, list) or len(theirs) != len(ours):
            committed = len(theirs) if isinstance(theirs, list) else "no list"
            fail(f"{corpus_out}: {list_key} count drift: committed {committed}, {FRAMEWORK} run {len(ours)}")
        for i, (t, d) in enumerate(zip(ours, theirs)):
            if not isinstance(d, dict):
                fail(f"{corpus_out}: {list_key}[{i}] is not an object")
            for key in ("label", "input", "output", "input_hash", "output_hash", "trace_blake3"):
                if t[key] != d.get(key):
                    fail(f"{corpus_out}: {list_key}[{i}] ({t['label']}) {key} drift: committed {d.get(key)!r}, {FRAMEWORK} {t[key]!r}")
    counts = f"{len(payload['entries'])} + {len(payload['seeded_entries'])} seeded entries"
    identical = on_disk_bytes == render(payload).encode("utf-8")
    if not identical and not entries_only:
        fail(
            f"{corpus_out}: the entries match {FRAMEWORK}, but the file is not byte-identical to what "
            f"corpus-regen writes on this host ({payload['framework_version']}): its provenance or "
            f"formatting differs (committed generation_mode={on_disk.get('generation_mode')!r}). "
            f"Commit the file corpus-regen writes with the runtime pinned in requirements.txt, or pass "
            f"--entries-only on a host with another runtime."
        )
    if not identical:
        print(f"NOTE: {corpus_out.name} provenance differs from this host's runtime; not asserted (--entries-only).",
              file=sys.stderr)
    mode = "byte-identical to corpus-regen output" if identical else "entries only"
    print(f"{TOOL} corpus-verify OK ({counts}; {mode}; {payload['framework_version']})")


def main() -> int:
    p = argparse.ArgumentParser(description=f"{FRAMEWORK} exporter for the production fixed-point MLP corpus.")
    p.add_argument("mode", nargs="?", default="corpus-verify", choices=["corpus-verify", "corpus-regen"])
    p.add_argument("--spec", type=Path, default=None, help="canonical_spec.json (default: in-repo production spec)")
    p.add_argument("--corpus-in", type=Path, default=None, help="ground-truth corpus.json (default: in-repo)")
    p.add_argument("--corpus-out", type=Path, default=None, help=f"{CORPUS_FILE} to verify or write (default: in-repo)")
    p.add_argument("--entries-only", action="store_true",
                   help="corpus-verify: compare entries only, not byte identity (hosts with another runtime version)")
    add_runtime_args(p)
    args = p.parse_args()

    fixtures = crate_dir() / "tests/fixtures"
    spec_path = args.spec or crate_dir() / "assets/canonical_spec.json"
    corpus_in = args.corpus_in or fixtures / "corpus.json"
    corpus_out = args.corpus_out or fixtures / CORPUS_FILE

    spec_bytes = spec_path.read_bytes()
    spec = json.loads(spec_bytes)
    spec_hash = hex_blake3(spec_bytes)
    scale_log2 = check_contract(spec)
    model = make_model(spec, scale_log2, args)

    canonical_output = check_canonical(spec, model)
    print(f"{TOOL}: {model.label()} reproduces canonical_evaluation (all five stages); output = {canonical_output}")

    truth_bytes = corpus_in.read_bytes()
    truth = json.loads(truth_bytes)
    payload = build_payload(spec, spec_hash, truth, truth_bytes, model)
    n = len(payload["entries"])
    print(f"{TOOL}: {model.label()} reproduces all {n} corpus.json entries (spec_hash {spec_hash})")

    if args.mode == "corpus-verify":
        verify(payload, corpus_out, args.entries_only)
    else:
        corpus_out.write_bytes(render(payload).encode("utf-8"))
        print(f"{TOOL} corpus-regen wrote {corpus_out} ({n} + {len(payload['seeded_entries'])} seeded entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
