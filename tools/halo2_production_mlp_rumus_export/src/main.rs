//! Issue #75 — RUMUS exporter for the production fixed-point MLP
//! (`production-fixedpoint-mlp-v1`, `16 → 32 → 16 → 8` with ReLU).
//!
//! Reads the production `canonical_spec.json` and the ground-truth
//! `tests/fixtures/corpus.json` (written by
//! `tools/halo2_production_mlp_regen generate-corpus` from the pure-Rust
//! canonical evaluator), re-computes every corpus entry through RUMUS's
//! deterministic CPU fixed-point path, and:
//!
//!   - `corpus-verify` (default): asserts RUMUS reproduces every entry of
//!     `corpus.json`, that the committed `rumus_corpus.json` carries the
//!     same entries, and that it is byte-for-byte what `corpus-regen`
//!     writes;
//!   - `corpus-regen`: (re)writes `rumus_corpus.json`.
//!
//! Before touching the corpus, both modes run the spec's own
//! `canonical_evaluation.input` through RUMUS and check all five pinned
//! stages (`hidden1_pre_relu` … `output`).
//!
//! The file also carries `seeded_entries`, RUMUS's outputs for a seeded
//! input set (`SEED`, `SEEDED_COUNT`, generator `blake3-i16le-v1`), and a
//! provenance block in `generator_metadata`: the regen command, the input
//! set (BLAKE3 of `corpus.json`, seed, counts) and `outputs_blake3`, a
//! BLAKE3 hash over every output. Every entry also records `trace_blake3`,
//! a BLAKE3 hash over all five stages of its forward pass.
//! `tests/cross_framework_corpus.rs` re-derives the seeded inputs and
//! checks every output against `canonical_evaluate` and every trace
//! against the canonical evaluator's stages.
//!
//! The arithmetic is RUMUS's, not re-implemented here:
//! `rumus::fixed::FixedLinear::forward` accumulates `i16 × i16` products
//! in `i64`, promotes the bias into the scale² domain before calling
//! `rumus::fixed::requantize` (round-half-away-from-zero, saturate to
//! `i16`), and `rumus::fixed::relu` is `max(x, 0)`. The spec's declared
//! contract is checked against RUMUS's own named semantics
//! (`FIXED_ROUNDING`, `FIXED_OVERFLOW`), so a spec asking for anything
//! else is refused rather than silently computed under RUMUS's rules.
//!
//! Standalone package outside the workspace (`exclude = ["tools"]`), so
//! the operator binary's build graph cannot reach `rumus`. Distinct from
//! `tools/rumus_export/`, which serves the bounded `halo2-mlp-v1`
//! reference spec only.

use std::fmt::Display;
use std::path::{Path, PathBuf};

use clap::{Parser, ValueEnum};
use rumus::fixed::{
    relu, FixedLinear, FixedOverflow, FixedRounding, FIXED_OVERFLOW, FIXED_ROUNDING,
};
use rumus::tensor::Tensor;
use serde::Deserialize;
use serde_json::{json, Value};

const TOOL: &str = "halo2_production_mlp_rumus_export";
const SPEC_NAME: &str = "production-fixedpoint-mlp-v1";
const SPEC_VERSION: u64 = 1;
const INPUT_DIM: usize = 16;
const HIDDEN1_DIM: usize = 32;
const HIDDEN2_DIM: usize = 16;
const OUTPUT_DIM: usize = 8;
/// Must match the exact `rumus = "=0.4.0"` pin in Cargo.toml.
const RUMUS_VERSION: &str = "0.4.0";
const FRAMEWORK: &str = "Rumus";
const REGEN_COMMAND: &str = "cargo run --release --manifest-path tools/halo2_production_mlp_rumus_export/Cargo.toml -- corpus-regen";
/// The ground-truth corpus, as recorded in the provenance block.
const CORPUS_REL: &str = "crates/omni-proofs-halo2-production-mlp/tests/fixtures/corpus.json";

// Seeded input set, shared by all four production-MLP exporters and
// re-derived by `tests/cross_framework_corpus.rs`: seeded entry `i`
// (label `seeded_NNN`) has as input the 32-byte BLAKE3 hash of the UTF-8
// string `"<SEED>:<i>"`, read as 16 little-endian i16 values.
const SEEDED_GENERATOR: &str = "blake3-i16le-v1";
const SEED: &str = "production-fixedpoint-mlp-v1/seeded-inputs/1";
const SEEDED_COUNT: usize = 64;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Mode {
    /// Re-run every corpus entry through RUMUS and assert the committed
    /// `rumus_corpus.json` is exactly what `corpus-regen` would write.
    CorpusVerify,
    /// Re-run every corpus entry through RUMUS and overwrite
    /// `rumus_corpus.json` (developer host).
    CorpusRegen,
}

#[derive(Debug, Parser)]
#[command(name = TOOL)]
struct Args {
    /// Operating mode.
    #[arg(value_enum, default_value_t = Mode::CorpusVerify)]
    mode: Mode,
    /// Path to the production canonical_spec.json. Defaults to the in-repo location.
    #[arg(long)]
    spec: Option<PathBuf>,
    /// Path to the ground-truth corpus.json. Defaults to the in-repo location.
    #[arg(long)]
    corpus_in: Option<PathBuf>,
    /// Path to rumus_corpus.json (read by corpus-verify, written by corpus-regen).
    #[arg(long)]
    corpus_out: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct Spec {
    spec_name: String,
    spec_version: u64,
    architecture: Architecture,
    quantization: Quantization,
    weights: Weights,
    canonical_evaluation: CanonicalEvaluation,
}

#[derive(Debug, Deserialize)]
struct Architecture {
    layers: Value,
}

#[derive(Debug, Deserialize)]
struct Quantization {
    dtype: String,
    accumulator_dtype: String,
    scale: i64,
    scale_log2: u8,
    rounding: String,
    bias_application: String,
    overflow: String,
    tensor_encoding: String,
}

#[derive(Debug, Deserialize)]
struct Matrix {
    shape: Vec<usize>,
    values: Vec<Vec<i16>>,
}

#[derive(Debug, Deserialize)]
struct Vector {
    shape: Vec<usize>,
    values: Vec<i16>,
}

#[derive(Debug, Deserialize)]
struct Weights {
    #[serde(rename = "W1")]
    w1: Matrix,
    #[serde(rename = "B1")]
    b1: Vector,
    #[serde(rename = "W2")]
    w2: Matrix,
    #[serde(rename = "B2")]
    b2: Vector,
    #[serde(rename = "W3")]
    w3: Matrix,
    #[serde(rename = "B3")]
    b3: Vector,
}

#[derive(Debug, Deserialize)]
struct CanonicalEvaluation {
    input: Vec<i16>,
    hidden1_pre_relu: Vec<i16>,
    hidden1_after_relu: Vec<i16>,
    hidden2_pre_relu: Vec<i16>,
    hidden2_after_relu: Vec<i16>,
    output: Vec<i16>,
}

/// Every intermediate tensor of one forward pass, as RUMUS produced it.
struct Trace {
    hidden1_pre_relu: Vec<i16>,
    hidden1_after_relu: Vec<i16>,
    hidden2_pre_relu: Vec<i16>,
    hidden2_after_relu: Vec<i16>,
    output: Vec<i16>,
}

/// The production stack as three `rumus::fixed::FixedLinear` layers with
/// `rumus::fixed::relu` between them.
struct RumusMlp {
    l1: FixedLinear,
    l2: FixedLinear,
    l3: FixedLinear,
    scale_log2: u8,
}

impl RumusMlp {
    fn from_spec(spec: &Spec) -> Self {
        let s = spec.quantization.scale_log2;
        let w = &spec.weights;
        Self {
            l1: fixed_linear("W1/B1", &w.w1, &w.b1, INPUT_DIM, HIDDEN1_DIM, s),
            l2: fixed_linear("W2/B2", &w.w2, &w.b2, HIDDEN1_DIM, HIDDEN2_DIM, s),
            l3: fixed_linear("W3/B3", &w.w3, &w.b3, HIDDEN2_DIM, OUTPUT_DIM, s),
            scale_log2: s,
        }
    }

    fn forward(&self, input: &[i16]) -> Trace {
        assert_eq!(
            input.len(),
            INPUT_DIM,
            "input must have {INPUT_DIM} elements"
        );
        let x = Tensor::from_i16_fixed(input.to_vec(), vec![1, INPUT_DIM], self.scale_log2);
        let h1_pre = self.l1.forward(&x);
        let h1 = relu(&h1_pre);
        let h2_pre = self.l2.forward(&h1);
        let h2 = relu(&h2_pre);
        let out = self.l3.forward(&h2);
        let trace = Trace {
            hidden1_pre_relu: i16_data(&h1_pre),
            hidden1_after_relu: i16_data(&h1),
            hidden2_pre_relu: i16_data(&h2_pre),
            hidden2_after_relu: i16_data(&h2),
            output: i16_data(&out),
        };
        assert_eq!(
            trace.output.len(),
            OUTPUT_DIM,
            "RUMUS output must have {OUTPUT_DIM} elements"
        );
        trace
    }
}

fn i16_data(t: &Tensor) -> Vec<i16> {
    t.fixed_i16_data().to_vec()
}

fn fail(msg: impl Display) -> ! {
    eprintln!("{TOOL}: error: {msg}");
    std::process::exit(1);
}

fn fixed_linear(
    name: &str,
    w: &Matrix,
    b: &Vector,
    in_dim: usize,
    out_dim: usize,
    scale_log2: u8,
) -> FixedLinear {
    if w.shape != [in_dim, out_dim]
        || w.values.len() != in_dim
        || w.values.iter().any(|row| row.len() != out_dim)
    {
        fail(format!(
            "{name}: weights must be [{in_dim}, {out_dim}], spec declares shape {:?}",
            w.shape
        ));
    }
    if b.shape != [out_dim] || b.values.len() != out_dim {
        fail(format!(
            "{name}: biases must be [{out_dim}], spec declares shape {:?}",
            b.shape
        ));
    }
    // FixedLinear takes row-major [in_features, out_features] — the
    // spec's layout, so no transpose.
    let flat: Vec<i16> = w.values.iter().flatten().copied().collect();
    FixedLinear::new(flat, Some(b.values.clone()), in_dim, out_dim, scale_log2)
}

/// The layer stack this exporter drives, exactly as `canonical_spec.json`
/// declares it.
fn expected_layers() -> Value {
    json!([
        {"kind": "Dense", "input_dim": 16, "output_dim": 32, "weights_ref": "W1", "biases_ref": "B1"},
        {"kind": "ReLU"},
        {"kind": "Dense", "input_dim": 32, "output_dim": 16, "weights_ref": "W2", "biases_ref": "B2"},
        {"kind": "ReLU"},
        {"kind": "Dense", "input_dim": 16, "output_dim": 8, "weights_ref": "W3", "biases_ref": "B3"}
    ])
}

/// Refuse any spec whose declared contract is not the one RUMUS's fixed
/// path implements.
fn check_contract(spec: &Spec) {
    if spec.spec_name != SPEC_NAME || spec.spec_version != SPEC_VERSION {
        fail(format!(
            "spec is {}/v{}, this exporter serves {SPEC_NAME}/v{SPEC_VERSION} only",
            spec.spec_name, spec.spec_version
        ));
    }
    if spec.architecture.layers != expected_layers() {
        fail("architecture.layers is not the Dense(16→32) ReLU Dense(32→16) ReLU Dense(16→8) stack this exporter drives");
    }
    let q = &spec.quantization;
    for (field, got, want) in [
        ("dtype", q.dtype.as_str(), "i16"),
        ("accumulator_dtype", q.accumulator_dtype.as_str(), "i64"),
        (
            "rounding",
            q.rounding.as_str(),
            "round-nearest-ties-away-from-zero",
        ),
        (
            "bias_application",
            q.bias_application.as_str(),
            "widened-domain-before-saturation",
        ),
        ("overflow", q.overflow.as_str(), "saturate-to-i16"),
        (
            "tensor_encoding",
            q.tensor_encoding.as_str(),
            "i16-little-endian",
        ),
    ] {
        if got != want {
            fail(format!(
                "quantization.{field} = {got:?}; RUMUS's fixed path implements {want:?}"
            ));
        }
    }
    if q.scale_log2 > 15 || q.scale != 1i64 << q.scale_log2 {
        fail(format!(
            "quantization.scale = {} is not 2^scale_log2 (scale_log2 = {})",
            q.scale, q.scale_log2
        ));
    }
    // RUMUS's own named semantics for every op in `rumus::fixed`.
    if !matches!(FIXED_ROUNDING, FixedRounding::NearestTiesAwayFromZero) {
        fail("rumus::fixed::FIXED_ROUNDING is not NearestTiesAwayFromZero");
    }
    if !matches!(FIXED_OVERFLOW, FixedOverflow::SaturateI16) {
        fail("rumus::fixed::FIXED_OVERFLOW is not SaturateI16");
    }
}

/// Run the spec's pinned `canonical_evaluation.input` and check every
/// pinned stage.
fn check_canonical(spec: &Spec, model: &RumusMlp) -> Vec<i16> {
    let ev = &spec.canonical_evaluation;
    if ev.input.len() != INPUT_DIM {
        fail(format!(
            "canonical_evaluation.input must have {INPUT_DIM} elements"
        ));
    }
    let t = model.forward(&ev.input);
    for (stage, got, want) in [
        (
            "hidden1_pre_relu",
            &t.hidden1_pre_relu,
            &ev.hidden1_pre_relu,
        ),
        (
            "hidden1_after_relu",
            &t.hidden1_after_relu,
            &ev.hidden1_after_relu,
        ),
        (
            "hidden2_pre_relu",
            &t.hidden2_pre_relu,
            &ev.hidden2_pre_relu,
        ),
        (
            "hidden2_after_relu",
            &t.hidden2_after_relu,
            &ev.hidden2_after_relu,
        ),
        ("output", &t.output, &ev.output),
    ] {
        if got != want {
            fail(format!(
                "canonical_evaluation.{stage}: RUMUS produced {got:?}, spec pins {want:?}"
            ));
        }
    }
    t.output
}

fn encode_le(values: &[i16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// BLAKE3 over all five stages of one forward pass (`hidden1_pre_relu`,
/// `hidden1_after_relu`, `hidden2_pre_relu`, `hidden2_after_relu`,
/// `output`), each i16 LE, concatenated: `trace_blake3` pins every
/// hidden-layer value, not only the output.
fn trace_blake3(t: &Trace) -> String {
    let mut bytes = Vec::with_capacity(2 * (2 * HIDDEN1_DIM + 2 * HIDDEN2_DIM + OUTPUT_DIM));
    for stage in [
        &t.hidden1_pre_relu,
        &t.hidden1_after_relu,
        &t.hidden2_pre_relu,
        &t.hidden2_after_relu,
        &t.output,
    ] {
        bytes.extend(encode_le(stage));
    }
    hex_blake3(&bytes)
}

fn hex_blake3(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// Input of seeded entry `i` (generator `blake3-i16le-v1`).
fn seeded_input(i: usize) -> Vec<i16> {
    let digest = blake3::hash(format!("{SEED}:{i}").as_bytes());
    let b = digest.as_bytes();
    (0..INPUT_DIM)
        .map(|k| i16::from_le_bytes([b[2 * k], b[2 * k + 1]]))
        .collect()
}

fn i16_array(v: &Value, len: usize, what: &str) -> Vec<i16> {
    let arr = v
        .as_array()
        .unwrap_or_else(|| fail(format!("{what} is not an array")));
    if arr.len() != len {
        fail(format!("{what} has {} elements, expected {len}", arr.len()));
    }
    arr.iter()
        .enumerate()
        .map(|(i, x)| {
            x.as_i64()
                .and_then(|n| i16::try_from(n).ok())
                .unwrap_or_else(|| fail(format!("{what}[{i}] = {x} is not an i16")))
        })
        .collect()
}

fn workspace_root() -> PathBuf {
    // This package lives at <root>/tools/halo2_production_mlp_rumus_export.
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    here.parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or(here)
}

fn crate_dir() -> PathBuf {
    workspace_root().join("crates/omni-proofs-halo2-production-mlp")
}

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| fail(format!("read {}: {e}", path.display())))
}

/// Re-run every ground-truth entry through RUMUS and build the
/// `rumus_corpus.json` payload. Fails on any disagreement with the
/// ground truth before anything is written. Also runs the seeded input
/// set (`seeded_entries`), whose outputs `tests/cross_framework_corpus.rs`
/// checks against `canonical_evaluate`, and records the provenance
/// block: input set (corpus hash, seed) and a hash over every output.
fn build_payload(
    spec: &Spec,
    spec_hash: &str,
    truth: &Value,
    truth_bytes: &[u8],
    model: &RumusMlp,
) -> Value {
    if truth["spec_name"].as_str() != Some(spec.spec_name.as_str()) {
        fail(format!(
            "corpus.json spec_name {} != spec {}",
            truth["spec_name"], spec.spec_name
        ));
    }
    if truth["spec_version"].as_u64() != Some(spec.spec_version) {
        fail(format!(
            "corpus.json spec_version {} != spec {}",
            truth["spec_version"], spec.spec_version
        ));
    }
    if truth["spec_hash"].as_str() != Some(spec_hash) {
        fail(format!(
            "corpus.json spec_hash {} != BLAKE3(canonical_spec.json) {spec_hash}",
            truth["spec_hash"]
        ));
    }
    if truth["tensor_encoding"].as_str() != Some(spec.quantization.tensor_encoding.as_str()) {
        fail(format!(
            "corpus.json tensor_encoding {} != spec",
            truth["tensor_encoding"]
        ));
    }
    let truth_entries = truth["entries"]
        .as_array()
        .unwrap_or_else(|| fail("corpus.json entries is not an array"));
    if truth_entries.is_empty() {
        fail("corpus.json has no entries");
    }

    let mut entries = Vec::with_capacity(truth_entries.len());
    // Every output, in order (entries, then seeded_entries), i16 LE.
    let mut all_outputs_le = Vec::new();
    for (i, entry) in truth_entries.iter().enumerate() {
        let label = entry["label"]
            .as_str()
            .unwrap_or_else(|| fail(format!("corpus.json entry {i}: label is not a string")));
        let input = i16_array(
            &entry["input"],
            INPUT_DIM,
            &format!("corpus.json entry {label} input"),
        );
        let truth_output = i16_array(
            &entry["output"],
            OUTPUT_DIM,
            &format!("corpus.json entry {label} output"),
        );
        let trace = model.forward(&input);
        let output = trace.output.clone();
        if output != truth_output {
            fail(format!(
                "RUMUS drift on corpus entry {label}: RUMUS produced {output:?}, corpus.json has {truth_output:?}"
            ));
        }
        let input_hash = hex_blake3(&encode_le(&input));
        let output_hash = hex_blake3(&encode_le(&output));
        for (key, ours) in [("input_hash", &input_hash), ("output_hash", &output_hash)] {
            if entry[key].as_str() != Some(ours.as_str()) {
                fail(format!(
                    "corpus.json entry {label} {key} {} != BLAKE3 of LE tensor {ours}",
                    entry[key]
                ));
            }
        }
        all_outputs_le.extend(encode_le(&output));
        entries.push(json!({
            "label": label,
            "input": input,
            "output": output,
            "input_hash": input_hash,
            "output_hash": output_hash,
            "trace_blake3": trace_blake3(&trace),
            "notes": entry.get("notes").cloned().unwrap_or_else(|| json!("")),
        }));
    }

    let seeded_entries: Vec<Value> = (0..SEEDED_COUNT)
        .map(|i| {
            let input = seeded_input(i);
            let trace = model.forward(&input);
            let output = trace.output.clone();
            all_outputs_le.extend(encode_le(&output));
            json!({
                "label": format!("seeded_{i:03}"),
                "input": input,
                "output": output,
                "input_hash": hex_blake3(&encode_le(&input)),
                "output_hash": hex_blake3(&encode_le(&output)),
                "trace_blake3": trace_blake3(&trace),
            })
        })
        .collect();

    json!({
        "framework": FRAMEWORK,
        "framework_version": format!(
            "rumus {RUMUS_VERSION} (crates.io; MIT OR Apache-2.0; default features = [], CPU-only)"
        ),
        "generation_mode": "LiveExport",
        "generator_metadata": {
            "runtime_mode": "rumus-fixed-linear",
            "rumus_version": RUMUS_VERSION,
            "rumus_license": "MIT OR Apache-2.0",
            "rumus_crate_features": Vec::<String>::new(),
            "rumus_rounding": FIXED_ROUNDING.as_str(),
            "rumus_overflow": FIXED_OVERFLOW.as_str(),
            "exporter": "tools/halo2_production_mlp_rumus_export",
            "regen_command": REGEN_COMMAND,
            "input_set": {
                "corpus": CORPUS_REL,
                "corpus_blake3": hex_blake3(truth_bytes),
                "corpus_entries": entries.len(),
                "seeded_generator": SEEDED_GENERATOR,
                "seed": SEED,
                "seeded_count": SEEDED_COUNT,
            },
            "outputs_blake3": hex_blake3(&all_outputs_le),
        },
        "spec_name": spec.spec_name,
        "spec_version": spec.spec_version,
        "spec_hash": spec_hash,
        "tensor_encoding": spec.quantization.tensor_encoding,
        "description": "RUMUS corpus: every entry re-computed through rumus::fixed::FixedLinear \
            (i16 x i16 -> i64 accumulation, bias promoted to the scale^2 domain, \
            rumus::fixed::requantize) and rumus::fixed::relu over the production \
            16 -> 32 -> 16 -> 8 stack. `entries` are checked against corpus.json; \
            `seeded_entries` (generator_metadata.input_set) are checked against \
            canonical_evaluate by tests/cross_framework_corpus.rs.",
        "entries": entries,
        "seeded_entries": seeded_entries,
    })
}

/// Same rendering as `tools/halo2_production_mlp_regen`'s corpus writer.
fn render(payload: &Value) -> String {
    serde_json::to_string_pretty(payload).expect("serialize corpus") + "\n"
}

fn verify(payload: &Value, corpus_out: &Path) {
    let file = corpus_out.display();
    let on_disk_bytes = read(corpus_out);
    let on_disk: Value = serde_json::from_slice(&on_disk_bytes)
        .unwrap_or_else(|e| fail(format!("parse {file}: {e}")));

    // Entry-level comparison — the same fields `tools/rumus_export`
    // corpus-verify compares for the reference spec, plus the label and
    // the header the cross-framework test pins.
    for key in [
        "framework",
        "spec_name",
        "spec_version",
        "spec_hash",
        "tensor_encoding",
    ] {
        if on_disk[key] != payload[key] {
            fail(format!(
                "{file}: {key} drift: committed {}, RUMUS run {}",
                on_disk[key], payload[key]
            ));
        }
    }
    for list in ["entries", "seeded_entries"] {
        let ours = payload[list].as_array().expect("payload entry list");
        let theirs = on_disk[list]
            .as_array()
            .unwrap_or_else(|| fail(format!("{file}: {list} is not an array")));
        if ours.len() != theirs.len() {
            fail(format!(
                "{file}: {list} count drift: committed {}, RUMUS run {}",
                theirs.len(),
                ours.len()
            ));
        }
        for (i, (t, d)) in ours.iter().zip(theirs).enumerate() {
            for key in [
                "label",
                "input",
                "output",
                "input_hash",
                "output_hash",
                "trace_blake3",
            ] {
                if t[key] != d[key] {
                    fail(format!(
                        "{file}: {list}[{i}] ({}) {key} drift: committed {}, RUMUS {}",
                        t["label"], d[key], t[key]
                    ));
                }
            }
        }
    }

    // Byte identity: the committed file must be exactly the exporter's
    // output, so its provenance metadata cannot drift from the runtime
    // that produced the entries.
    if on_disk_bytes != render(payload).as_bytes() {
        fail(format!(
            "{file}: entries match RUMUS, but the file is not byte-identical to corpus-regen \
             output (provenance metadata or formatting differs). Run `corpus-regen` and commit \
             the result."
        ));
    }
    println!(
        "{TOOL} corpus-verify OK ({} + {} seeded entries; byte-identical to corpus-regen output)",
        payload["entries"].as_array().map_or(0, Vec::len),
        payload["seeded_entries"].as_array().map_or(0, Vec::len),
    );
}

fn main() {
    let args = Args::parse();
    let fixtures = crate_dir().join("tests/fixtures");
    let spec_path = args
        .spec
        .unwrap_or_else(|| crate_dir().join("assets/canonical_spec.json"));
    let corpus_in = args
        .corpus_in
        .unwrap_or_else(|| fixtures.join("corpus.json"));
    let corpus_out = args
        .corpus_out
        .unwrap_or_else(|| fixtures.join("rumus_corpus.json"));

    let spec_bytes = read(&spec_path);
    let spec: Spec = serde_json::from_slice(&spec_bytes)
        .unwrap_or_else(|e| fail(format!("parse {}: {e}", spec_path.display())));
    let spec_hash = hex_blake3(&spec_bytes);
    check_contract(&spec);

    let model = RumusMlp::from_spec(&spec);
    let canonical_output = check_canonical(&spec, &model);
    println!("{TOOL}: rumus {RUMUS_VERSION} reproduces canonical_evaluation (all five stages); output = {canonical_output:?}");

    let truth_bytes = read(&corpus_in);
    let truth: Value = serde_json::from_slice(&truth_bytes)
        .unwrap_or_else(|e| fail(format!("parse {}: {e}", corpus_in.display())));
    let payload = build_payload(&spec, &spec_hash, &truth, &truth_bytes, &model);
    let n = payload["entries"].as_array().map_or(0, Vec::len);
    println!("{TOOL}: rumus {RUMUS_VERSION} reproduces all {n} corpus.json entries (spec_hash {spec_hash})");

    match args.mode {
        Mode::CorpusVerify => verify(&payload, &corpus_out),
        Mode::CorpusRegen => {
            std::fs::write(&corpus_out, render(&payload))
                .unwrap_or_else(|e| fail(format!("write {}: {e}", corpus_out.display())));
            println!(
                "{TOOL} corpus-regen wrote {} ({n} + {SEEDED_COUNT} seeded entries)",
                corpus_out.display()
            );
        }
    }
}
