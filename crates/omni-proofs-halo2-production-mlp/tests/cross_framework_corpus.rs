//! Stage 11d.2 — cross-framework corpus equivalence test.
//!
//! Asserts:
//!   (a) every entry in `tests/fixtures/corpus.json` matches what
//!       the pure-Rust `canonical_evaluate` produces for its input;
//!   (b) every per-framework corpus file (`rumus_corpus.json`,
//!       `pytorch_corpus.json`, `tensorflow_corpus.json`,
//!       `caffe_corpus.json`, `framework_agnostic_corpus.json`)
//!       has the same set of (input, output, input_hash,
//!       output_hash) tuples as the ground-truth corpus, in the
//!       same order;
//!   (c) every corpus file declares the same `spec_hash` /
//!       `spec_name` / `spec_version`;
//!   (d) #75: each of the four framework corpora (RUMUS, PyTorch,
//!       TensorFlow, Caffe) records that its exporter ran the framework
//!       runtime: `generation_mode` / `runtime_mode` name that runtime
//!       (a canonical-evaluator `IntendedRepresentation` placeholder
//!       fails), and `generator_metadata` records the runtime version,
//!       the regen command, the input set (BLAKE3 of `corpus.json`'s
//!       bytes, seed, counts) and `outputs_blake3`;
//!   (e) #75: every output in each framework corpus equals
//!       `canonical_evaluate` of its input, bit for bit: the
//!       `corpus.json` entries and the `seeded_entries`, whose inputs are
//!       re-derived here from the recorded seed. Each entry's
//!       `trace_blake3` (all five stages of the forward pass) equals the
//!       canonical evaluator's, so a hidden-layer difference the
//!       attenuating last layer would hide still fails. All four
//!       framework corpora use one seeded input set.
//!
//! That each framework corpus is byte-identical to what its runtime
//! writes is checked where the runtimes run:
//! `.github/workflows/production-mlp-exporters.yml`.
//!
//! Pure-Rust; no framework runtime invoked. Suitable for PR CI
//! (does NOT require the `verify`/`prove` features).

use omni_fixedpoint_mlp::FixedPointMlp;
use omni_proofs_halo2_production_mlp::{
    canonical_evaluate,
    encoding::{encode_canonical_input, encode_canonical_output},
    EXPECTED_PRODUCTION_SPEC_HASH,
};

fn expected_spec_hash_hex() -> String {
    let mut s = String::with_capacity(64);
    for b in EXPECTED_PRODUCTION_SPEC_HASH {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

fn hex_blake3(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn fixtures_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn load_corpus(filename: &str) -> serde_json::Value {
    let path = fixtures_dir().join(filename);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn entry_input(entry: &serde_json::Value) -> [i16; 16] {
    let arr = entry["input"].as_array().expect("entry.input is array");
    assert_eq!(arr.len(), 16, "entry.input must have 16 elements");
    let mut out = [0i16; 16];
    for (i, v) in arr.iter().enumerate() {
        out[i] = v.as_i64().expect("entry.input[i] is integer") as i16;
    }
    out
}

fn entry_output(entry: &serde_json::Value) -> [i16; 8] {
    let arr = entry["output"].as_array().expect("entry.output is array");
    assert_eq!(arr.len(), 8, "entry.output must have 8 elements");
    let mut out = [0i16; 8];
    for (i, v) in arr.iter().enumerate() {
        out[i] = v.as_i64().expect("entry.output[i] is integer") as i16;
    }
    out
}

#[test]
fn canonical_corpus_matches_pure_rust_evaluator() {
    let corpus = load_corpus("corpus.json");
    assert_eq!(
        corpus["spec_hash"].as_str().unwrap(),
        expected_spec_hash_hex(),
        "corpus.spec_hash drift vs build-time EXPECTED_PRODUCTION_SPEC_HASH"
    );
    let entries = corpus["entries"].as_array().expect("entries is array");
    // Criteria §1.2 Claim C2: committed corpus of `≥ 16 inputs`
    // spanning declared-domain boundaries. The Stage 11d.2 PR
    // commits exactly 16; downstream PRs MAY add more, but never
    // fewer. This assertion catches accidental deletions or
    // truncations during a regen.
    assert!(
        entries.len() >= 16,
        "Stage 11d.2 corpus must have ≥ 16 entries to satisfy criteria §1.2 Claim C2; \
         got {}",
        entries.len()
    );

    for entry in entries {
        let label = entry["label"].as_str().unwrap_or("?");
        let input = entry_input(entry);
        let claimed_output = entry_output(entry);
        let computed = canonical_evaluate(input);
        assert_eq!(
            claimed_output, computed,
            "corpus entry {label}: claimed output {claimed_output:?} differs from \
             canonical_evaluate({input:?}) = {computed:?}"
        );
        let input_hash = hex_blake3(&encode_canonical_input(&input));
        assert_eq!(
            entry["input_hash"].as_str().unwrap(),
            input_hash,
            "corpus entry {label}: input_hash drift"
        );
        let output_hash = hex_blake3(&encode_canonical_output(&computed));
        assert_eq!(
            entry["output_hash"].as_str().unwrap(),
            output_hash,
            "corpus entry {label}: output_hash drift"
        );
    }
}

fn assert_framework_corpus_matches(filename: &str, expected_framework: &str) {
    let truth = load_corpus("corpus.json");
    let fw = load_corpus(filename);

    assert_eq!(fw["spec_hash"], truth["spec_hash"], "{filename}: spec_hash drift");
    assert_eq!(fw["spec_name"], truth["spec_name"], "{filename}: spec_name drift");
    assert_eq!(
        fw["spec_version"], truth["spec_version"],
        "{filename}: spec_version drift"
    );
    assert_eq!(
        fw["framework"].as_str().unwrap_or(""),
        expected_framework,
        "{filename}: framework field mismatch"
    );

    let truth_entries = truth["entries"].as_array().unwrap();
    let fw_entries = fw["entries"].as_array().unwrap();
    assert_eq!(
        truth_entries.len(),
        fw_entries.len(),
        "{filename}: entry count differs from ground truth"
    );

    for (i, (t, f)) in truth_entries.iter().zip(fw_entries.iter()).enumerate() {
        assert_eq!(t["label"], f["label"], "{filename}[{i}]: label drift");
        assert_eq!(t["input"], f["input"], "{filename}[{i}]: input drift");
        assert_eq!(t["output"], f["output"], "{filename}[{i}]: output drift");
        assert_eq!(t["input_hash"], f["input_hash"], "{filename}[{i}]: input_hash drift");
        assert_eq!(t["output_hash"], f["output_hash"], "{filename}[{i}]: output_hash drift");
    }
}

#[test]
fn rumus_corpus_matches_ground_truth() {
    assert_framework_corpus_matches("rumus_corpus.json", "Rumus");
}

#[test]
fn pytorch_corpus_matches_ground_truth() {
    assert_framework_corpus_matches("pytorch_corpus.json", "PyTorch");
}

#[test]
fn tensorflow_corpus_matches_ground_truth() {
    assert_framework_corpus_matches("tensorflow_corpus.json", "TensorFlow");
}

#[test]
fn caffe_corpus_matches_ground_truth() {
    assert_framework_corpus_matches("caffe_corpus.json", "Caffe");
}

#[test]
fn framework_agnostic_corpus_matches_ground_truth() {
    assert_framework_corpus_matches("framework_agnostic_corpus.json", "FrameworkAgnostic");
}

// ── #75: runtime provenance and the seeded input set ────────────────────────

/// Generator of the seeded input set each framework corpus carries as
/// `seeded_entries`: seeded entry `i` has as input the 32-byte BLAKE3 hash
/// of the UTF-8 string `"<seed>:<i>"`, read as 16 little-endian i16 values.
const SEEDED_GENERATOR: &str = "blake3-i16le-v1";
/// Lower bound on the size of the seeded input set.
const MIN_SEEDED_COUNT: u64 = 64;
/// The ground-truth corpus, as the provenance block names it.
const CORPUS_REL: &str = "crates/omni-proofs-halo2-production-mlp/tests/fixtures/corpus.json";

/// BLAKE3 over the canonical evaluator's five stages for `input`
/// (`hidden1_pre_relu`, `hidden1_after_relu`, `hidden2_pre_relu`,
/// `hidden2_after_relu`, `output`; each i16 LE, concatenated), the
/// exporters' `trace_blake3`. The stages are the layer prefixes of
/// `omni_fixedpoint_mlp::FixedPointMlp::canonical()` (pinned to this
/// crate's evaluator by `fixedpoint_crate_equivalence.rs`), and the last
/// one must equal `canonical_evaluate`.
fn canonical_trace_blake3(model: &FixedPointMlp, input: &[i16; 16]) -> String {
    let mut bytes = Vec::with_capacity(208);
    let mut stage = Vec::new();
    for k in 1..=model.layers().len() {
        let prefix = FixedPointMlp::new(model.layers()[..k].to_vec()).expect("layer prefix chains");
        stage = prefix.evaluate(input).expect("evaluate layer prefix");
        for v in &stage {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    assert_eq!(
        stage,
        canonical_evaluate(*input).to_vec(),
        "the canonical model's last stage differs from canonical_evaluate"
    );
    hex_blake3(&bytes)
}

fn seeded_input(seed: &str, i: usize) -> [i16; 16] {
    let digest = blake3::hash(format!("{seed}:{i}").as_bytes());
    let b = digest.as_bytes();
    std::array::from_fn(|k| i16::from_le_bytes([b[2 * k], b[2 * k + 1]]))
}

/// What a framework corpus must record to count as its runtime's output.
struct Runtime {
    file: &'static str,
    framework: &'static str,
    /// Accepted `(generation_mode, generator_metadata.runtime_mode)` pairs.
    modes: &'static [(&'static str, &'static str)],
    /// `generator_metadata` key that holds the runtime's version.
    version_key: &'static str,
    exporter: &'static str,
}

const RUMUS: Runtime = Runtime {
    file: "rumus_corpus.json",
    framework: "Rumus",
    modes: &[("LiveExport", "rumus-fixed-linear")],
    version_key: "rumus_version",
    exporter: "tools/halo2_production_mlp_rumus_export",
};

const PYTORCH: Runtime = Runtime {
    file: "pytorch_corpus.json",
    framework: "PyTorch",
    modes: &[("LiveExport", "pytorch-int64-explicit")],
    version_key: "torch_version",
    exporter: "tools/halo2_production_mlp_pytorch_export",
};

const TENSORFLOW: Runtime = Runtime {
    file: "tensorflow_corpus.json",
    framework: "TensorFlow",
    modes: &[("LiveExport", "tensorflow-int64-explicit")],
    version_key: "tensorflow_version",
    exporter: "tools/halo2_production_mlp_tensorflow_export",
};

/// Real Caffe, or the auditable pure-NumPy fallback that records it ran
/// (#75: "real Caffe if importable, auditable pure-NumPy fallback
/// otherwise", as `tools/caffe_export/` does).
const CAFFE: Runtime = Runtime {
    file: "caffe_corpus.json",
    framework: "Caffe",
    modes: &[
        ("LiveExport", "caffe-runtime"),
        ("PureNumpyCompatibility", "pure-numpy-emulation"),
    ],
    version_key: "numpy_version",
    exporter: "tools/halo2_production_mlp_caffe_export",
};

const RUNTIMES: [&Runtime; 4] = [&RUMUS, &PYTORCH, &TENSORFLOW, &CAFFE];

fn load_runtime_corpus(rt: &Runtime) -> serde_json::Value {
    let path = fixtures_dir().join(rt.file);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "read {}: {e}. Commit the file `{} corpus-regen` writes; the \
             production-mlp-exporters workflow uploads it as an artifact.",
            path.display(),
            rt.exporter
        )
    });
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

/// The provenance and canonical-equality checks (d) and (e) for one
/// framework corpus.
fn assert_runtime_corpus(rt: &Runtime) {
    let file = rt.file;
    let fw = load_runtime_corpus(rt);
    assert_eq!(
        fw["framework"].as_str(),
        Some(rt.framework),
        "{file}: framework"
    );

    // (d) The runtime wrote this file.
    let meta = &fw["generator_metadata"];
    let mode = (
        fw["generation_mode"].as_str().unwrap_or(""),
        meta["runtime_mode"].as_str().unwrap_or(""),
    );
    assert!(
        rt.modes.iter().any(|&(g, r)| (g, r) == mode),
        "{file}: (generation_mode, runtime_mode) = {mode:?} is not {} runtime output \
         (accepted: {:?}). A placeholder written by the canonical evaluator does not \
         count; commit the file `{} corpus-regen` writes (the production-mlp-exporters \
         workflow uploads it as an artifact).",
        rt.framework,
        rt.modes,
        rt.exporter
    );
    let version = meta[rt.version_key].as_str().unwrap_or("");
    assert!(
        !version.is_empty(),
        "{file}: generator_metadata.{} (runtime version) is missing",
        rt.version_key
    );
    let command = meta["regen_command"].as_str().unwrap_or("");
    assert!(
        command.contains(rt.exporter) && command.ends_with("corpus-regen"),
        "{file}: generator_metadata.regen_command {command:?} is not {}'s corpus-regen",
        rt.exporter
    );

    // The input set: the exact corpus.json bytes, and the seed.
    let set = &meta["input_set"];
    let truth_bytes = std::fs::read(fixtures_dir().join("corpus.json")).expect("read corpus.json");
    let entries = fw["entries"].as_array().expect("entries is array");
    assert_eq!(
        set["corpus"].as_str(),
        Some(CORPUS_REL),
        "{file}: input_set.corpus"
    );
    assert_eq!(
        set["corpus_blake3"].as_str(),
        Some(hex_blake3(&truth_bytes).as_str()),
        "{file}: input_set.corpus_blake3 is not BLAKE3(corpus.json); re-run the exporter \
         after a corpus.json change"
    );
    assert_eq!(
        set["corpus_entries"].as_u64(),
        Some(entries.len() as u64),
        "{file}: input_set.corpus_entries"
    );
    assert_eq!(
        set["seeded_generator"].as_str(),
        Some(SEEDED_GENERATOR),
        "{file}: input_set.seeded_generator"
    );
    let seed = set["seed"].as_str().unwrap_or("");
    assert!(!seed.is_empty(), "{file}: input_set.seed is missing");
    let count = set["seeded_count"].as_u64().unwrap_or(0);
    assert!(
        count >= MIN_SEEDED_COUNT,
        "{file}: input_set.seeded_count = {count}, expected >= {MIN_SEEDED_COUNT}"
    );

    // (e) Every output equals canonical_evaluate, and every trace the
    // canonical evaluator's, bit for bit.
    let model = FixedPointMlp::canonical();
    let mut all_outputs = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let input = entry_input(entry);
        let output = entry_output(entry);
        let expected = canonical_evaluate(input);
        assert_eq!(
            output, expected,
            "{file}: entries[{i}] ({}) output differs from canonical_evaluate",
            entry["label"]
        );
        assert_eq!(
            entry["trace_blake3"].as_str(),
            Some(canonical_trace_blake3(&model, &input).as_str()),
            "{file}: entries[{i}] ({}) trace_blake3: a layer stage differs from the \
             canonical evaluator's",
            entry["label"]
        );
        all_outputs.extend(encode_canonical_output(&output));
    }
    let seeded = fw["seeded_entries"]
        .as_array()
        .unwrap_or_else(|| panic!("{file}: seeded_entries is missing"));
    assert_eq!(seeded.len() as u64, count, "{file}: seeded_entries count");
    for (i, entry) in seeded.iter().enumerate() {
        assert_eq!(
            entry["label"].as_str(),
            Some(format!("seeded_{i:03}").as_str()),
            "{file}: seeded_entries[{i}] label"
        );
        let input = entry_input(entry);
        assert_eq!(
            input,
            seeded_input(seed, i),
            "{file}: seeded_entries[{i}] input is not the {SEEDED_GENERATOR} input for seed {seed:?}"
        );
        let output = entry_output(entry);
        let expected = canonical_evaluate(input);
        assert_eq!(
            output, expected,
            "{file}: seeded_entries[{i}] output differs from canonical_evaluate"
        );
        assert_eq!(
            entry["trace_blake3"].as_str(),
            Some(canonical_trace_blake3(&model, &input).as_str()),
            "{file}: seeded_entries[{i}] trace_blake3: a layer stage differs from the \
             canonical evaluator's"
        );
        assert_eq!(
            entry["input_hash"].as_str(),
            Some(hex_blake3(&encode_canonical_input(&input)).as_str()),
            "{file}: seeded_entries[{i}] input_hash"
        );
        assert_eq!(
            entry["output_hash"].as_str(),
            Some(hex_blake3(&encode_canonical_output(&output)).as_str()),
            "{file}: seeded_entries[{i}] output_hash"
        );
        all_outputs.extend(encode_canonical_output(&output));
    }
    assert_eq!(
        meta["outputs_blake3"].as_str(),
        Some(hex_blake3(&all_outputs).as_str()),
        "{file}: generator_metadata.outputs_blake3 is not BLAKE3 over every output"
    );
}

#[test]
fn rumus_corpus_is_rumus_runtime_output_equal_to_canonical_evaluate() {
    assert_runtime_corpus(&RUMUS);
}

#[test]
fn pytorch_corpus_is_pytorch_runtime_output_equal_to_canonical_evaluate() {
    assert_runtime_corpus(&PYTORCH);
}

#[test]
fn tensorflow_corpus_is_tensorflow_runtime_output_equal_to_canonical_evaluate() {
    assert_runtime_corpus(&TENSORFLOW);
}

#[test]
fn caffe_corpus_is_caffe_path_output_equal_to_canonical_evaluate() {
    assert_runtime_corpus(&CAFFE);
}

#[test]
fn framework_corpora_share_one_seeded_input_set() {
    let sets: Vec<(String, u64)> = RUNTIMES
        .iter()
        .map(|rt| {
            let set = &load_runtime_corpus(rt)["generator_metadata"]["input_set"];
            (
                set["seed"].as_str().unwrap_or("").to_owned(),
                set["seeded_count"].as_u64().unwrap_or(0),
            )
        })
        .collect();
    for (rt, set) in RUNTIMES.iter().zip(&sets) {
        assert_eq!(
            set, &sets[0],
            "{}: seeded input set {set:?} differs from {}'s {:?}",
            rt.file, RUNTIMES[0].file, sets[0]
        );
    }
}
