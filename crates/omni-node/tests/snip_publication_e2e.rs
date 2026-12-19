//! Issue #149 — end to end: `run-job` publishes its response bytes
//! idempotently, against a real SUM Chain devnet and real SNIP archives.
//!
//! Ignored by default; it needs three prebuilt upstream binaries:
//!
//! ```text
//! OMNI_E2E_SUMCHAIN=<sum-chain>/target/release/sumchain
//! OMNI_E2E_SETUP_LOCAL_TESTNET=<sum-chain>/target/release/setup-local-testnet
//! OMNI_E2E_SUM_NODE=<SNIP>/target/release/sum-node
//! cargo test -p omni-node --test snip_publication_e2e -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Synthetic and local only. `setup-local-testnet --mode smoke` generates a
//! one-validator devnet (chain id 1337, SNIP V2 from genesis) and throwaway
//! funded keys in a fresh temporary directory; the validator's RPC, P2P and
//! health endpoints are bound to 127.0.0.1. Three `sum-node listen` archives
//! are registered with stake and serve it; SNIP's processes find each other
//! by mDNS, as in SNIP's own local-mirror harness (`sum-node` has no option
//! to bind only loopback). No key is printed. Every process is killed and the
//! directory deleted at the end, pass or fail (`OMNI_E2E_KEEP=1` keeps the
//! directory for inspection).
//!
//! Scenarios, each with its own response bytes unless stated:
//!
//! 1. the same job run three times: `ingested`; then, beside its complete
//!    checkpoint, nothing recomputed and the same result written again;
//!    then, without the checkpoint, `reused_active`;
//! 2. a different job with the same response bytes: `reused_active`;
//! 3. the chain RPC lost right after the response's registration lands
//!    (issue #149's observed case): no result, the root left Pending, SNIP's
//!    reason in the error; the retry `resumed` from the checkpoint;
//! 4. the run killed right after the registration lands: no result; the retry
//!    `resumed` from the checkpoint;
//! 5. the result write failing after activation: the retry signs from the
//!    checkpoint, with no SNIP call;
//! 6. conflicting metadata (a registration of the root with another size),
//!    by another account and by the configured one: refused;
//! 7. the root Pending, registered by another account: refused;
//! 8. the chain RPC unreachable from the start (the run fails at its input
//!    download), and lost after the runner, just before publication (the
//!    chain lookup fails; nothing is ingested): no result, nothing
//!    registered; that run's retry publishes from its checkpoint;
//! 9. `post-job` twice, `publish-result-link` twice and `announce-result`
//!    (which re-publishes a published link): every repeated publication is
//!    reused.
//!
//! Scenarios 3, 4, 5 and 8 use an external runner that answers different
//! bytes on its second call; the test asserts it is called exactly once.
//!
//! Every produced result passes `verify-result` (`overall=ok`); the response
//! fetched back by a fresh `sum-node download` hashes to the signed
//! `response_hash`; the validator's log shows every root registered in
//! exactly one block and no refused duplicate registration anywhere; the chain's
//! record of a root keeps its `created_at` across retries; and no failing run
//! leaves a result file.
//!
//! # Issue #132: `fetch_set` against real SNIP archives
//!
//! A second ignored test starts its own devnet the same way (the two tests
//! take a lock, so two devnets never run at once) and drives
//! `OmniStore::fetch_set` through the real `SnipV2Cli`, with no fake adapter.
//! Four synthetic GGUF models are ingested with `OmniStore::ingest_model` and
//! published with `OmniStore::publish_to_snip`. In one of them, a shard's
//! SNIP V2 reference names a copy of the shard with one byte changed. The
//! caller supplies the model-hash → manifest-root map (OmniNode keeps no
//! index) and fetches into fresh stores:
//!
//! 1. three models in one call, in an order other than the publication order:
//!    one progress surface (the exact event sequence), the manifests in request
//!    order, every shard in the store hashing to its published BLAKE3; on
//!    Linux, the process's peak resident memory grows by less than half the
//!    largest shard (8 MiB). A positive control then runs in the state the
//!    fetch left, and shows that the probe sees at least three quarters of a
//!    fresh shard-sized allocation there;
//! 2. the chain RPC lost after the first model: one `SetFetchError` naming
//!    the failing model and the completed one; the completed model's shards
//!    stay, nothing of the others is in the store; the retry skips the
//!    completed model's shards and fetches the rest;
//! 3. a map entry naming another model's manifest: refused as `WrongModel`,
//!    the manifest directory left as it was; a model the map lacks: refused
//!    before any download;
//! 4. the tampered shard: SNIP serves the changed bytes, and the streaming
//!    verification refuses them (`IntegrityMismatch` with the changed bytes'
//!    BLAKE3); the shard never appears in the store, and no staging remains.
//!
//! Run the two tests one at a time (`--test-threads=1`): other tests running
//! beside the memory probe would raise the measured peak.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use omni_contributor::canonical::{hex_lower, job_hash_hex};
use omni_contributor::{
    BaseUnitRewardPolicy, ContributorJob, ContributorResult, ContributorSigner, JobAccounting,
    VerificationRequirement,
};
use omni_store::snip_v2_publish::{SnipV2FileInfo, public_object_root};
use omni_store::{
    OmniStore, PublishReport, SetFetchError, SetFetchEvent, SetFetchFailure, SnipV2Cli,
    SnipV2CliConfig, SnipV2Error, StoreError,
};
use omni_types::config::StoreConfig;
use omni_types::model::{ModelManifest, ShardDescriptor};
use omni_types::phase5::{SnipV2Lifecycle, SnipV2ObjectId, SnipV2ObjectRef};

const CHAIN_ID: u64 = 1337;
/// `sum-node register-node` default stake.
const ARCHIVE_STAKE: &str = "1000000000";
/// `sum-node`'s default per-transaction fee (`--attest-fee`).
const TX_FEE: u128 = 1_000_000;
/// Token counts the stub runner reports, and the job declares.
const INPUT_TOKENS: u64 = 16;
const OUTPUT_TOKENS: u64 = 8;
/// The contributor's result-signing seed (synthetic).
const CONTRIBUTOR_SEED: [u8; 32] = [0x5a; 32];

// ── Small utilities ──────────────────────────────────────────────────────────

fn env_path(name: &str) -> PathBuf {
    let v = std::env::var_os(name)
        .unwrap_or_else(|| panic!("{name} must name the prebuilt binary (see the module docs)"));
    let p = PathBuf::from(v);
    assert!(p.is_file(), "{name}={} is not a file", p.display());
    p
}

/// One devnet at a time: each ignored test starts its own, and SNIP's
/// processes find each other by mDNS, so two devnets at once would see each
/// other's archives.
static ONE_DEVNET: Mutex<()> = Mutex::new(());

fn one_devnet_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    ONE_DEVNET
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A fresh directory for one run; `OMNI_E2E_KEEP` keeps it, pass or fail.
fn e2e_run_dir(prefix: &str) -> (Option<tempfile::TempDir>, PathBuf) {
    let tmp = tempfile::Builder::new().prefix(prefix).tempdir().unwrap();
    if std::env::var_os("OMNI_E2E_KEEP").is_some() {
        let p = tmp.keep();
        eprintln!("[e2e] keeping {}", p.display());
        (None, p)
    } else {
        let p = tmp.path().to_path_buf();
        (Some(tmp), p)
    }
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn wait_until<T>(what: &str, timeout: Duration, mut f: impl FnMut() -> Option<T>) -> T {
    let start = Instant::now();
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(
            start.elapsed() < timeout,
            "timed out after {timeout:?} waiting for {what}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for n in chars.by_ref() {
                    if ('@'..='~').contains(&n) {
                        break;
                    }
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

fn rpc(url: &str, method: &str, params: serde_json::Value) -> Result<serde_json::Value, String> {
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(Duration::from_secs(10)))
        .build()
        .new_agent();
    let body = serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        .to_string();
    let text = agent
        .post(url)
        .header("content-type", "application/json")
        .send(&body)
        .map_err(|e| e.to_string())?
        .body_mut()
        .read_to_string()
        .map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    if let Some(e) = v.get("error").filter(|e| !e.is_null()) {
        return Err(e.to_string());
    }
    Ok(v.get("result").cloned().unwrap_or(serde_json::Value::Null))
}

fn output_text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn kv<'a>(stdout: &'a str, key: &str) -> Option<&'a str> {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
}

// ── Processes ────────────────────────────────────────────────────────────────

/// A long-running child, killed (with its process group) on drop.
struct Proc {
    name: String,
    child: Child,
}

impl Proc {
    fn spawn(name: &str, mut cmd: Command, log: &Path) -> Proc {
        use std::os::unix::process::CommandExt;
        let f = std::fs::File::create(log).unwrap();
        cmd.stdin(Stdio::null())
            .stdout(f.try_clone().unwrap())
            .stderr(f)
            .process_group(0);
        let child = cmd.spawn().unwrap_or_else(|e| panic!("spawn {name}: {e}"));
        Proc {
            name: name.to_string(),
            child,
        }
    }

    fn kill_group(&mut self) {
        let pgid = self.child.id();
        let _ = Command::new("kill")
            .args(["-KILL", &format!("-{pgid}")])
            .stderr(Stdio::null())
            .status();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Proc {
    fn drop(&mut self) {
        self.kill_group();
        eprintln!("[e2e] stopped {}", self.name);
    }
}

// ── A switchable loopback TCP proxy in front of the chain RPC ────────────────

/// Forwards connections to `upstream` while up; while down it refuses new
/// connections (accepts and closes them) and has shut every open one.
struct RpcProxy {
    url: String,
    up: Arc<AtomicBool>,
    conns: Arc<Mutex<Vec<TcpStream>>>,
}

impl RpcProxy {
    fn start(upstream: std::net::SocketAddr) -> RpcProxy {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let up = Arc::new(AtomicBool::new(true));
        let conns: Arc<Mutex<Vec<TcpStream>>> = Arc::new(Mutex::new(Vec::new()));
        let (up2, conns2) = (up.clone(), conns.clone());
        std::thread::spawn(move || {
            for client in listener.incoming() {
                let Ok(client) = client else { continue };
                if !up2.load(Ordering::SeqCst) {
                    let _ = client.shutdown(Shutdown::Both);
                    continue;
                }
                let Ok(server) = TcpStream::connect(upstream) else {
                    let _ = client.shutdown(Shutdown::Both);
                    continue;
                };
                {
                    let mut c = conns2.lock().unwrap();
                    c.push(client.try_clone().unwrap());
                    c.push(server.try_clone().unwrap());
                }
                for (mut from, mut to) in [
                    (client.try_clone().unwrap(), server.try_clone().unwrap()),
                    (server, client),
                ] {
                    std::thread::spawn(move || {
                        let mut buf = [0u8; 16384];
                        loop {
                            match from.read(&mut buf) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    if to.write_all(&buf[..n]).is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                        let _ = to.shutdown(Shutdown::Both);
                    });
                }
            }
        });
        RpcProxy { url, up, conns }
    }

    fn cut(&self) {
        self.up.store(false, Ordering::SeqCst);
        for c in self.conns.lock().unwrap().drain(..) {
            let _ = c.shutdown(Shutdown::Both);
        }
    }

    fn restore(&self) {
        self.up.store(true, Ordering::SeqCst);
    }
}

// ── The devnet ───────────────────────────────────────────────────────────────

struct Devnet {
    dir: PathBuf,
    rpc_url: String,
    rpc_addr: std::net::SocketAddr,
    validator_log: PathBuf,
    sum_node: PathBuf,
    omni_node: PathBuf,
    /// Role → `sum-node --key-file` (hex seed).
    key_files: BTreeMap<String, PathBuf>,
    /// Role → seed.
    seeds: BTreeMap<String, [u8; 32]>,
    /// Kept last so they stop before the directory goes.
    procs: Vec<Proc>,
}

impl Devnet {
    fn start(dir: &Path) -> Devnet {
        let sumchain = env_path("OMNI_E2E_SUMCHAIN");
        let setup = env_path("OMNI_E2E_SETUP_LOCAL_TESTNET");
        let sum_node = env_path("OMNI_E2E_SUM_NODE");
        let omni_node = PathBuf::from(env!("CARGO_BIN_EXE_omni-node"));

        // 1. Provision: throwaway keys and genesis, in this run's directory.
        let devnet = dir.join("devnet");
        std::fs::create_dir(&devnet).unwrap();
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&devnet, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        let out = Command::new(&setup)
            .args(["--mode", "smoke", "--output-dir"])
            .arg(&devnet)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "setup-local-testnet: {:?}",
            output_text(&out)
        );

        let keys = dir.join("keys");
        std::fs::create_dir(&keys).unwrap();
        let mut key_files = BTreeMap::new();
        let mut seeds = BTreeMap::new();
        for role in [
            "archive1", "archive2", "archive3", "client", "verifier", "funder",
        ] {
            let bytes: Vec<u8> = serde_json::from_slice(
                &std::fs::read(devnet.join("keys").join(format!("{role}.json"))).unwrap(),
            )
            .unwrap();
            let seed: [u8; 32] = bytes.try_into().expect("32-byte seed");
            let p = keys.join(format!("{role}.hex"));
            std::fs::write(&p, hex_lower(&seed)).unwrap();
            key_files.insert(role.to_string(), p);
            seeds.insert(role.to_string(), seed);
        }

        // 2. The validator, loopback only.
        let (rpc_port, p2p_port, health_port) = (free_port(), free_port(), free_port());
        let config = dir.join("validator.toml");
        std::fs::write(
            &config,
            format!("[health]\naddr = \"127.0.0.1:{health_port}\"\n"),
        )
        .unwrap();
        let validator_log = dir.join("validator.log");
        let mut cmd = Command::new(&sumchain);
        cmd.arg("run")
            .arg("--config")
            .arg(&config)
            .arg("--genesis")
            .arg(devnet.join("genesis.json"))
            .arg("--data-dir")
            .arg(devnet.join("data"))
            .arg("--validator-key")
            .arg(devnet.join("keys").join("validator.json"))
            .arg("--p2p-addr")
            .arg(format!("/ip4/127.0.0.1/tcp/{p2p_port}"))
            .arg("--rpc-addr")
            .arg(format!("127.0.0.1:{rpc_port}"));
        let mut procs = vec![Proc::spawn("validator", cmd, &validator_log)];
        let rpc_url = format!("http://127.0.0.1:{rpc_port}");
        let rpc_addr: std::net::SocketAddr = format!("127.0.0.1:{rpc_port}").parse().unwrap();

        let height = |url: &str| -> Option<u64> {
            rpc(url, "chain_getBlockHeight", serde_json::json!(["latest"]))
                .ok()
                .and_then(|v| v.get("height").and_then(|h| h.as_u64()))
        };
        let first = wait_until("the validator's RPC", Duration::from_secs(120), || {
            height(&rpc_url)
        });
        wait_until("block production", Duration::from_secs(120), || {
            height(&rpc_url).filter(|h| *h > first)
        });
        eprintln!("[e2e] validator producing at {rpc_url}");

        let mut dev = Devnet {
            dir: dir.to_path_buf(),
            rpc_url,
            rpc_addr,
            validator_log,
            sum_node,
            omni_node,
            key_files,
            seeds,
            procs: Vec::new(),
        };

        // 3. Three staked archives.
        for i in 1..=3 {
            let role = format!("archive{i}");
            let out = dev
                .sum_node_cmd(&role, &format!("store-{role}"), &dev.rpc_url)
                .args(["register-node", "--stake", ARCHIVE_STAKE])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{role} register-node: {:?}",
                output_text(&out)
            );
            let mut cmd = dev.sum_node_cmd(&role, &format!("store-{role}"), &dev.rpc_url);
            cmd.arg("listen");
            procs.push(Proc::spawn(&role, cmd, &dir.join(format!("{role}.log"))));
        }
        let url = dev.rpc_url.clone();
        wait_until("three active archives", Duration::from_secs(120), || {
            let h = height(&url)?;
            let nodes = rpc(
                &url,
                "storage_getActiveNodesAtHeight",
                serde_json::json!([h]),
            )
            .ok()?;
            let n = nodes
                .as_array()?
                .iter()
                .filter(|n| n["role"] == "ArchiveNode" && n["status"] == "Active")
                .count();
            (n >= 3).then_some(())
        });
        eprintln!("[e2e] three archives registered and listening");
        dev.procs = procs;
        dev
    }

    /// `sum-node` as `role`, with its own store, against `rpc_url`.
    fn sum_node_cmd(&self, role: &str, store: &str, rpc_url: &str) -> Command {
        let mut cmd = Command::new(&self.sum_node);
        cmd.env("RUST_LOG", "info")
            .arg("--key-file")
            .arg(&self.key_files[role])
            .arg("--store-dir")
            .arg(self.dir.join(store))
            .arg("--rpc-url")
            .arg(rpc_url)
            .arg("--chain-id")
            .arg(CHAIN_ID.to_string());
        cmd
    }

    fn address(&self, role: &str) -> String {
        omni_store::snip_v2::snip_account_from_seed(&self.seeds[role]).unwrap()
    }

    /// Publish `bytes` as `role` with `sum-node ingest-v2`; their root.
    fn ingest(&self, role: &str, bytes: &[u8], name: &str) -> SnipV2ObjectId {
        let path = self.dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        let out = self
            .sum_node_cmd(role, &format!("store-{role}"), &self.rpc_url)
            .arg("ingest-v2")
            .arg(&path)
            .args(["--visibility", "public"])
            .output()
            .unwrap();
        let (so, se) = output_text(&out);
        assert!(out.status.success(), "ingest {name}: {so}\n{se}");
        let root = kv(&so.replace(": ", "="), "merkle_root")
            .unwrap_or_else(|| panic!("ingest {name}: no root: {so}\n{se}"))
            .to_string();
        assert!(so.contains("lifecycle: Active"), "ingest {name}: {so}");
        let root = SnipV2ObjectId::from_hex(&root).unwrap();
        assert_eq!(
            root,
            public_object_root(bytes),
            "SNIP's root = ours ({name})"
        );
        root
    }

    fn record(&self, root: &SnipV2ObjectId) -> Option<SnipV2FileInfo> {
        SnipV2Cli::new(SnipV2CliConfig {
            rpc_url: Some(self.rpc_url.clone()),
            ..SnipV2CliConfig::default()
        })
        .file_info_v2(root)
        .expect("chain lookup")
    }

    /// Register `root` Pending as `role` with the given metadata, by a
    /// hand-built `RegisterFilePendingV2` (what any account can send; the
    /// chain cannot check sizes against bytes it never sees). Nothing is
    /// pushed, so it stays Pending.
    fn register_pending_raw(&self, role: &str, root: &SnipV2ObjectId, size: u64, chunks: u32) {
        use sumchain_wire::storage_metadata::{
            StorageMetadataOperationV2, StorageMetadataV2TxData,
        };
        use sumchain_wire::transaction::{SignedTransaction, TransactionV2, TxPayload};
        use sumchain_wire::{Address, Hash};

        let signer = ContributorSigner::from_seed_bytes(&self.seeds[role]).unwrap();
        let pk = signer.pubkey_bytes();
        let from = Address::from_public_key(&pk);
        let nonce = rpc(
            &self.rpc_url,
            "get_nonce",
            serde_json::json!([from.to_base58()]),
        )
        .unwrap()
        .as_u64()
        .expect("nonce");
        let tx = TransactionV2 {
            chain_id: CHAIN_ID,
            from,
            fee: TX_FEE,
            nonce,
            payload: TxPayload::StorageMetadataV2(StorageMetadataV2TxData {
                operation: StorageMetadataOperationV2::RegisterFilePendingV2 {
                    merkle_root: Hash::new(*root.as_bytes()),
                    plaintext_size_bytes: size,
                    stored_size_bytes: size,
                    chunk_count: chunks,
                    fee_deposit: 0,
                    visibility: 0,
                    initial_access: vec![],
                },
            }),
        };
        let sig = signer.sign(tx.signing_hash().as_bytes());
        let hex = SignedTransaction::new_v2(tx, sig, pk).to_hex();
        rpc(
            &self.rpc_url,
            "send_raw_transaction",
            serde_json::json!([hex]),
        )
        .expect("send_raw_transaction");
        wait_until(
            "the hand-built registration",
            Duration::from_secs(60),
            || self.record(root),
        );
    }

    /// Lines of the validator's log containing every needle.
    fn validator_lines(&self, needles: &[&str]) -> usize {
        let log = strip_ansi(&std::fs::read_to_string(&self.validator_log).unwrap_or_default());
        log.lines()
            .filter(|l| needles.iter().all(|n| l.contains(n)))
            .count()
    }

    /// The blocks whose execution logged `event` for `root`. The proposer
    /// executes a block it proposes twice (it screens the proposal, then
    /// executes the block), logging each transaction's effect twice under
    /// the same block number; the set of blocks is what counts.
    fn blocks_logging(&self, event: &str, root: &SnipV2ObjectId) -> BTreeSet<u64> {
        let log = strip_ansi(&std::fs::read_to_string(&self.validator_log).unwrap_or_default());
        let needle = format!("merkle_root={}", root.to_hex());
        let mut block = None;
        let mut blocks = BTreeSet::new();
        for line in log.lines() {
            if let Some(rest) = line.split("Executing block ").nth(1) {
                block = rest
                    .split_whitespace()
                    .next()
                    .and_then(|n| n.parse::<u64>().ok());
            } else if line.contains(event) && line.contains(&needle) {
                blocks.insert(block.expect("an execution line precedes every effect"));
            }
        }
        blocks
    }

    /// Blocks that registered `root`.
    fn registrations_of(&self, root: &SnipV2ObjectId) -> usize {
        self.blocks_logging("V2 file registered Pending", root)
            .len()
    }

    /// Blocks that activated `root`.
    fn activations_of(&self, root: &SnipV2ObjectId) -> usize {
        self.blocks_logging("V2 file activated", root).len()
    }
}

impl Drop for Devnet {
    fn drop(&mut self) {
        // Stop archives first, then the validator.
        while let Some(p) = self.procs.pop() {
            drop(p);
        }
    }
}

// ── Jobs and runs ────────────────────────────────────────────────────────────

struct JobFiles {
    job: ContributorJob,
    job_path: PathBuf,
}

fn make_job(
    dev: &Devnet,
    manifest: &[u8],
    manifest_root: &SnipV2ObjectId,
    input: &[u8],
    name: &str,
) -> JobFiles {
    let input_root = dev.ingest("verifier", input, &format!("{name}.input"));
    let mut job = ContributorJob {
        schema_version: 1,
        job_id: String::new(),
        model_hash: hex_lower(blake3::hash(manifest).as_bytes()),
        manifest_snip_root: manifest_root.to_hex(),
        input_snip_root: input_root.to_hex(),
        input_hash: hex_lower(blake3::hash(input).as_bytes()),
        verification_requirement: VerificationRequirement::AttestationOnly,
        accounting: JobAccounting {
            tokenizer_hash: hex_lower(blake3::hash(b"e2e-tokenizer").as_bytes()),
            tokenizer_id: "e2e/tokenizer".into(),
            input_token_count: INPUT_TOKENS,
            max_output_token_count: OUTPUT_TOKENS,
            base_unit_reward_policy: BaseUnitRewardPolicy::Unspecified,
        },
        dispatched_at_utc: "2026-10-28T00:00:00Z".into(),
        expires_at_utc: None,
        dispatcher_pubkey_hex: None,
        dispatcher_signature_hex: None,
        notes: Some(format!("issue-149 e2e {name}")),
    };
    job.job_id = job_hash_hex(&job).unwrap();
    let job_path = dev.dir.join(format!("{name}.job.json"));
    std::fs::write(&job_path, serde_json::to_vec_pretty(&job).unwrap()).unwrap();
    JobFiles { job, job_path }
}

struct RunOutcome {
    ok: bool,
    stdout: String,
    stderr: String,
}

impl RunOutcome {
    fn publication(&self) -> Option<&str> {
        kv(&self.stdout, "response_publication")
    }

    fn resumed_from(&self) -> Option<&str> {
        kv(&self.stdout, "checkpoint_resumed_from")
    }
}

/// `omni-node operator contributor run-job` as the `client` account, without
/// its runner flags.
fn run_job_base(dev: &Devnet, job: &JobFiles, out: &Path, rpc_url: &str) -> Command {
    let seed = dev.dir.join("contributor.seed");
    if !seed.exists() {
        std::fs::write(&seed, CONTRIBUTOR_SEED).unwrap();
    }
    let mut cmd = Command::new(&dev.omni_node);
    cmd.env("SUM_RPC_URL", rpc_url)
        .env("SUM_KEY_FILE", &dev.key_files["client"])
        .env("SUM_STORE_DIR", dev.dir.join("store-contributor"))
        .env("SUM_CHAIN_ID", CHAIN_ID.to_string())
        .env("RUST_LOG", "info")
        .args(["operator", "contributor", "run-job", "--job"])
        .arg(&job.job_path)
        .arg("--out")
        .arg(out)
        .arg("--seed-file")
        .arg(&seed)
        .arg("--snip-binary")
        .arg(&dev.sum_node);
    cmd
}

/// [`run_job_base`] with the stub runner answering `response`.
fn run_job_cmd(
    dev: &Devnet,
    job: &JobFiles,
    response: &Path,
    out: &Path,
    rpc_url: &str,
) -> Command {
    let mut cmd = run_job_base(dev, job, out, rpc_url);
    cmd.args(["--runner", "stub", "--stub-response"])
        .arg(response)
        .args([
            "--stub-input-tokens",
            &INPUT_TOKENS.to_string(),
            "--stub-output-tokens",
            &OUTPUT_TOKENS.to_string(),
        ]);
    cmd
}

/// Standard base64 with padding.
fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// The external runner's stdout envelope answering `response`.
fn envelope(response: &[u8]) -> String {
    let signer = ContributorSigner::from_seed_bytes(&CONTRIBUTOR_SEED).unwrap();
    serde_json::json!({
        "response_b64": base64(response),
        "measured_input_tokens": INPUT_TOKENS,
        "measured_output_tokens": OUTPUT_TOKENS,
        "stage_contributions": [{
            "contributor_pubkey_hex": signer.pubkey_hex(),
            "stage_label": "e2e",
            "work_unit_kind": "tokens",
            "work_units": INPUT_TOKENS + OUTPUT_TOKENS,
        }],
    })
    .to_string()
}

fn write_script(path: &Path, body: &str) {
    std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// An external runner that appends a line to `calls` each time it runs,
/// waits for `go`, then answers `response`: it holds `run-job` between the
/// downloads and the publication.
fn gated_runner(dev: &Devnet, response: &[u8], calls: &Path, go: &Path) -> PathBuf {
    let script = dev.dir.join("gated-runner.sh");
    write_script(
        &script,
        &format!(
            "echo call >> '{calls}'\nwhile [ ! -f '{go}' ]; do /bin/sleep 0.1; done\nprintf '%s' '{env}'",
            calls = calls.display(),
            go = go.display(),
            env = envelope(response),
        ),
    );
    script
}

/// An external runner that answers `first` on its first call and `later`
/// on every later one — a nondeterministic job. It appends a line to
/// `<name>.calls` each time it runs.
fn changing_runner(dev: &Devnet, name: &str, first: &[u8], later: &[u8]) -> (PathBuf, PathBuf) {
    let script = dev.dir.join(format!("{name}.sh"));
    let calls = dev.dir.join(format!("{name}.calls"));
    write_script(
        &script,
        &format!(
            "echo call >> '{calls}'\nn=0\nwhile read -r _; do n=$((n+1)); done < '{calls}'\n\
             if [ \"$n\" -eq 1 ]; then printf '%s' '{a}'; else printf '%s' '{b}'; fi",
            calls = calls.display(),
            a = envelope(first),
            b = envelope(later),
        ),
    );
    (script, calls)
}

/// How many times a runner that logs to `calls` ran.
fn runner_calls(calls: &Path) -> usize {
    std::fs::read_to_string(calls)
        .map(|s| s.lines().count())
        .unwrap_or(0)
}

/// `run-job` with an external runner, plus `extra` flags.
fn run_job_ext(
    dev: &Devnet,
    job: &JobFiles,
    runner: &Path,
    out: &Path,
    rpc_url: &str,
    extra: &[&str],
) -> RunOutcome {
    let o = run_job_ext_cmd(dev, job, runner, out, rpc_url, extra)
        .output()
        .unwrap();
    let (stdout, stderr) = output_text(&o);
    RunOutcome {
        ok: o.status.success(),
        stdout,
        stderr,
    }
}

fn run_job_ext_cmd(
    dev: &Devnet,
    job: &JobFiles,
    runner: &Path,
    out: &Path,
    rpc_url: &str,
    extra: &[&str],
) -> Command {
    let mut cmd = run_job_base(dev, job, out, rpc_url);
    cmd.args(["--runner", "external", "--external-command"])
        .arg(runner)
        .args(extra);
    cmd
}

fn run_job(dev: &Devnet, job: &JobFiles, response: &Path, out: &Path, rpc_url: &str) -> RunOutcome {
    let o = run_job_cmd(dev, job, response, out, rpc_url)
        .output()
        .unwrap();
    let (stdout, stderr) = output_text(&o);
    RunOutcome {
        ok: o.status.success(),
        stdout,
        stderr,
    }
}

fn write_response(dev: &Devnet, name: &str, bytes: &[u8]) -> PathBuf {
    let p = dev.dir.join(format!("{name}.response"));
    std::fs::write(&p, bytes).unwrap();
    p
}

/// `verify-result` says `overall=ok`, and a fresh download of the response
/// hashes to the signed `response_hash`.
fn assert_result_verifies(dev: &Devnet, job: &JobFiles, out: &Path, expected_bytes: &[u8]) {
    let result: ContributorResult =
        serde_json::from_slice(&std::fs::read(out).expect("result written")).unwrap();
    let o = Command::new(&dev.omni_node)
        .env("SUM_RPC_URL", &dev.rpc_url)
        .env("SUM_KEY_FILE", &dev.key_files["funder"])
        .env("SUM_STORE_DIR", dev.dir.join("store-verifier"))
        .env("SUM_CHAIN_ID", CHAIN_ID.to_string())
        .args(["operator", "contributor", "verify-result", "--job"])
        .arg(&job.job_path)
        .arg("--result")
        .arg(out)
        .arg("--snip-binary")
        .arg(&dev.sum_node)
        .output()
        .unwrap();
    let (so, se) = output_text(&o);
    assert!(o.status.success(), "verify-result: {so}\n{se}");
    assert_eq!(kv(&so, "overall"), Some("ok"), "verify-result: {so}\n{se}");
    assert_eq!(kv(&so, "response_hash_ok"), Some("true"), "{so}");

    let fetched = dev
        .dir
        .join(format!("fetched-{}", &result.response_hash[..16]));
    let store = format!("store-download-{}", &result.response_hash[..16]);
    let o = dev
        .sum_node_cmd("funder", &store, &dev.rpc_url)
        .arg("download")
        .arg(&result.response_snip_root)
        .arg("--output")
        .arg(&fetched)
        .output()
        .unwrap();
    assert!(o.status.success(), "download: {:?}", output_text(&o));
    let bytes = std::fs::read(&fetched).unwrap();
    assert_eq!(bytes, expected_bytes, "fetched response bytes");
    assert_eq!(
        hex_lower(blake3::hash(&bytes).as_bytes()),
        result.response_hash,
        "fetched bytes hash to the signed response_hash"
    );
    assert_eq!(result.job_id, job.job.job_id);
}

fn response_bytes(tag: u8) -> Vec<u8> {
    // 8 little-endian i16 outputs, as the canonical MLP produces.
    (0..16u8).map(|i| tag.wrapping_mul(17) ^ i).collect()
}

// ── The test ─────────────────────────────────────────────────────────────────

#[test]
#[ignore = "needs a local SUM Chain devnet and SNIP binaries; see the module docs"]
fn run_job_publishes_its_response_idempotently_against_a_real_devnet() {
    let _one = one_devnet_at_a_time();
    let (_tmp_guard, run_dir) = e2e_run_dir("omni-149-e2e-");
    let dev = Devnet::start(&run_dir);
    let client = dev.address("client");
    let funder = dev.address("funder");

    let manifest = b"issue-149 e2e manifest (stand-in for a model manifest)".to_vec();
    let manifest_root = dev.ingest("verifier", &manifest, "manifest");
    // The log reading itself: one ingest is one registration, one activation.
    assert_eq!(dev.registrations_of(&manifest_root), 1);
    assert_eq!(dev.activations_of(&manifest_root), 1);

    // ── 1. The same job, twice ────────────────────────────────────────────
    let r1 = response_bytes(1);
    let root1 = public_object_root(&r1);
    let resp1 = write_response(&dev, "r1", &r1);
    let job_a = make_job(&dev, &manifest, &manifest_root, b"input-a", "job-a");
    let out_a1 = dev.dir.join("job-a.result.1.json");
    let run = run_job(&dev, &job_a, &resp1, &out_a1, &dev.rpc_url);
    assert!(run.ok, "1st run: {}\n{}", run.stdout, run.stderr);
    assert_eq!(run.publication(), Some("ingested"));
    assert_eq!(
        kv(&run.stdout, "response_snip_root"),
        Some(root1.to_hex().as_str())
    );
    let created1 = dev.record(&root1).unwrap().created_at;
    assert_result_verifies(&dev, &job_a, &out_a1, &r1);

    assert_eq!(run.resumed_from(), Some("none"));
    // Again, beside the first: its checkpoint is complete, so nothing runs
    // or is sent, and the same result is written again.
    let out_a2 = dev.dir.join("job-a.result.2.json");
    let run = run_job(&dev, &job_a, &resp1, &out_a2, &dev.rpc_url);
    assert!(run.ok, "2nd run: {}\n{}", run.stdout, run.stderr);
    assert_eq!(run.resumed_from(), Some("result_written"));
    assert_eq!(
        std::fs::read(&out_a2).unwrap(),
        std::fs::read(&out_a1).unwrap(),
        "the same signed result"
    );
    // Again, without the checkpoint (another directory): the job runs, and
    // the publication finds the response already Active.
    let elsewhere = dev.dir.join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();
    let out_a3 = elsewhere.join("job-a.result.json");
    let run = run_job(&dev, &job_a, &resp1, &out_a3, &dev.rpc_url);
    assert!(run.ok, "3rd run: {}\n{}", run.stdout, run.stderr);
    assert_eq!(run.resumed_from(), Some("none"));
    assert_eq!(run.publication(), Some("reused_active"));
    assert_result_verifies(&dev, &job_a, &out_a3, &r1);
    eprintln!(
        "[e2e] 1. same job three times: ingested; checkpoint complete (same result); \
         reused_active without the checkpoint ({root1})"
    );

    // ── 2. A different job, identical response bytes ─────────────────────
    let job_b = make_job(&dev, &manifest, &manifest_root, b"input-b", "job-b");
    assert_ne!(job_a.job.job_id, job_b.job.job_id);
    let out_b = dev.dir.join("job-b.result.json");
    let run = run_job(&dev, &job_b, &resp1, &out_b, &dev.rpc_url);
    assert!(run.ok, "job b: {}\n{}", run.stdout, run.stderr);
    assert_eq!(run.publication(), Some("reused_active"));
    assert_result_verifies(&dev, &job_b, &out_b, &r1);
    assert_eq!(dev.registrations_of(&root1), 1, "root1 registered once");
    let rec1 = dev.record(&root1).unwrap();
    assert_eq!((rec1.lifecycle, rec1.created_at), (1, created1));
    assert_eq!(rec1.owner, client);
    eprintln!("[e2e] 2. different job, same bytes: reused_active");

    // ── 3. RPC lost right after the registration lands (issue #149) ───────
    let r3 = response_bytes(3);
    let root3 = public_object_root(&r3);
    let (runner3, calls3) = changing_runner(&dev, "runner3", &r3, &response_bytes(33));
    let job_c = make_job(&dev, &manifest, &manifest_root, b"input-c", "job-c");
    let proxy = RpcProxy::start(dev.rpc_addr);
    let out_c = dev.dir.join("job-c.result.json");
    let child = run_job_ext_cmd(&dev, &job_c, &runner3, &out_c, &proxy.url, &[])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_until("root3's registration", Duration::from_secs(120), || {
        dev.record(&root3).filter(|r| r.lifecycle == 0)
    });
    proxy.cut();
    let o = child.wait_with_output().unwrap();
    let (so, se) = output_text(&o);
    assert!(!o.status.success(), "attempt 1 must fail: {so}\n{se}");
    assert!(!out_c.exists(), "no result after a failed run");
    assert!(
        se.contains("not confirmed") && se.contains("re-reading the chain record then failed"),
        "the error names the unconfirmed publication and the failed re-read: {se}"
    );
    assert!(
        se.contains("sum-node ingest-v2") && (se.contains("log: ") || se.contains("stderr: ")),
        "what sum-node reported is in the error, not only a missing line: {se}"
    );
    std::thread::sleep(Duration::from_secs(5));
    let rec = dev.record(&root3).unwrap();
    assert_eq!(
        (rec.lifecycle, rec.owner.as_str()),
        (0, client.as_str()),
        "left Pending"
    );
    let created3 = rec.created_at;
    eprintln!(
        "[e2e] 3. RPC cut after registration: failed with: {}",
        se.lines().find(|l| l.starts_with("Error")).unwrap_or("")
    );

    proxy.restore();
    let run = run_job_ext(&dev, &job_c, &runner3, &out_c, &proxy.url, &[]);
    assert!(run.ok, "retry: {}\n{}", run.stdout, run.stderr);
    assert_eq!(run.publication(), Some("resumed"));
    assert_eq!(run.resumed_from(), Some("publishing"));
    assert_eq!(runner_calls(&calls3), 1, "the job never ran again");
    assert!(
        dev.record(&public_object_root(&response_bytes(33)))
            .is_none()
    );
    assert_result_verifies(&dev, &job_c, &out_c, &r3);
    let rec = dev.record(&root3).unwrap();
    assert_eq!((rec.lifecycle, rec.created_at), (1, created3));
    assert_eq!(dev.registrations_of(&root3), 1, "root3 registered once");
    assert_eq!(dev.activations_of(&root3), 1);
    eprintln!("[e2e] 3. retry: resumed");

    // ── 4. The run killed right after the registration lands ──────────────
    let r4 = response_bytes(4);
    let root4 = public_object_root(&r4);
    let (runner4, calls4) = changing_runner(&dev, "runner4", &r4, &response_bytes(44));
    let job_d = make_job(&dev, &manifest, &manifest_root, b"input-d", "job-d");
    let out_d = dev.dir.join("job-d.result.json");
    let mut run_proc = Proc::spawn(
        "run-job (to be killed)",
        run_job_ext_cmd(&dev, &job_d, &runner4, &out_d, &dev.rpc_url, &[]),
        &dev.dir.join("job-d.killed.log"),
    );
    wait_until("root4's registration", Duration::from_secs(120), || {
        dev.record(&root4).filter(|r| r.lifecycle == 0)
    });
    run_proc.kill_group();
    drop(run_proc);
    std::thread::sleep(Duration::from_secs(5));
    assert!(!out_d.exists(), "no result after a killed run");
    let rec = dev.record(&root4).unwrap();
    assert_eq!(rec.lifecycle, 0, "killed before activation");
    let created4 = rec.created_at;
    let run = run_job_ext(&dev, &job_d, &runner4, &out_d, &dev.rpc_url, &[]);
    assert!(run.ok, "retry: {}\n{}", run.stdout, run.stderr);
    assert_eq!(run.publication(), Some("resumed"));
    assert_eq!(runner_calls(&calls4), 1, "the job never ran again");
    assert!(
        dev.record(&public_object_root(&response_bytes(44)))
            .is_none()
    );
    assert_result_verifies(&dev, &job_d, &out_d, &r4);
    assert_eq!(dev.record(&root4).unwrap().created_at, created4);
    assert_eq!(dev.registrations_of(&root4), 1, "root4 registered once");
    eprintln!("[e2e] 4. killed after registration; retry: resumed");

    // ── 5. Activated, then the result write fails ─────────────────────────
    let r5 = response_bytes(5);
    let root5 = public_object_root(&r5);
    let (runner5, calls5) = changing_runner(&dev, "runner5", &r5, &response_bytes(55));
    let job_e = make_job(&dev, &manifest, &manifest_root, b"input-e", "job-e");
    // The result path is a directory: the write fails after activation.
    let bad_out = dev.dir.join("job-e.out-is-a-directory");
    std::fs::create_dir(&bad_out).unwrap();
    let run = run_job_ext(&dev, &job_e, &runner5, &bad_out, &dev.rpc_url, &[]);
    assert!(!run.ok, "the result write must fail: {}", run.stdout);
    assert!(run.stderr.contains("write result"), "{}", run.stderr);
    assert_eq!(
        dev.record(&root5).unwrap().lifecycle,
        1,
        "Active before the write"
    );
    let out_e = dev.dir.join("job-e.result.json");
    let run = run_job_ext(&dev, &job_e, &runner5, &out_e, &dev.rpc_url, &[]);
    assert!(run.ok, "retry: {}\n{}", run.stdout, run.stderr);
    assert_eq!(run.resumed_from(), Some("active"));
    assert_eq!(run.publication(), Some("ingested"), "recorded by attempt 1");
    assert_eq!(runner_calls(&calls5), 1, "the job never ran again");
    assert_result_verifies(&dev, &job_e, &out_e, &r5);
    assert_eq!(dev.registrations_of(&root5), 1, "root5 registered once");
    eprintln!("[e2e] 5. result write failed after activation; retry: signed from the checkpoint");

    // ── 6. Conflicting metadata ───────────────────────────────────────────
    for (tag, role) in [(6u8, "funder"), (7u8, "client")] {
        let r = response_bytes(tag);
        let root = public_object_root(&r);
        dev.register_pending_raw(role, &root, r.len() as u64 + 1, 1);
        let resp = write_response(&dev, &format!("r{tag}"), &r);
        let job = make_job(
            &dev,
            &manifest,
            &manifest_root,
            &[b'i', tag],
            &format!("job-{tag}"),
        );
        let out = dev.dir.join(format!("job-{tag}.result.json"));
        let run = run_job(&dev, &job, &resp, &out, &dev.rpc_url);
        assert!(!run.ok, "conflict ({role}) must fail: {}", run.stdout);
        assert!(!out.exists());
        assert!(
            run.stderr.contains("plaintext_size_bytes") && run.stderr.contains("refusing"),
            "{}",
            run.stderr
        );
        let rec = dev.record(&root).unwrap();
        assert_eq!(
            (rec.lifecycle, rec.plaintext_size_bytes),
            (0, 17),
            "untouched"
        );
        assert_eq!(dev.registrations_of(&root), 1);
        eprintln!("[e2e] 6. conflicting metadata registered by {role}: refused");
    }

    // ── 7. Pending, registered by another account ─────────────────────────
    let r8 = response_bytes(8);
    let root8 = public_object_root(&r8);
    dev.register_pending_raw("funder", &root8, r8.len() as u64, 1);
    let resp8 = write_response(&dev, "r8", &r8);
    let job_h = make_job(&dev, &manifest, &manifest_root, b"input-h", "job-h");
    let out_h = dev.dir.join("job-h.result.json");
    let run = run_job(&dev, &job_h, &resp8, &out_h, &dev.rpc_url);
    assert!(!run.ok, "must fail: {}", run.stdout);
    assert!(!out_h.exists());
    assert!(
        run.stderr.contains(&funder) && run.stderr.contains(&client),
        "{}",
        run.stderr
    );
    let rec = dev.record(&root8).unwrap();
    assert_eq!((rec.lifecycle, rec.owner.as_str()), (0, funder.as_str()));
    assert_eq!(dev.registrations_of(&root8), 1);
    eprintln!("[e2e] 7. Pending registered by another account: refused");

    // ── 8. Chain RPC unreachable ──────────────────────────────────────────
    // 8a. From the start: the run fails at its first SNIP call (the input
    //     download), long before publication.
    let r9 = response_bytes(9);
    let root9 = public_object_root(&r9);
    let resp9 = write_response(&dev, "r9", &r9);
    let job_i = make_job(&dev, &manifest, &manifest_root, b"input-i", "job-i");
    let out_i = dev.dir.join("job-i.result.json");
    let dead = format!("http://127.0.0.1:{}", free_port());
    let run = run_job(&dev, &job_i, &resp9, &out_i, &dead);
    assert!(!run.ok, "must fail: {}", run.stdout);
    assert!(!out_i.exists());
    assert!(run.stderr.contains("RPC"), "{}", run.stderr);
    assert!(dev.record(&root9).is_none(), "nothing registered");
    eprintln!("[e2e] 8a. RPC unreachable from the start: failed, nothing registered");

    // 8b. Lost after the downloads and the runner, before publication: the
    //     chain lookup fails and nothing is ingested.
    let r10 = response_bytes(10);
    let root10 = public_object_root(&r10);
    let job_j = make_job(&dev, &manifest, &manifest_root, b"input-j", "job-j");
    let out_j = dev.dir.join("job-j.result.json");
    let (ran, go) = (dev.dir.join("runner.calls"), dev.dir.join("runner.go"));
    let runner = gated_runner(&dev, &r10, &ran, &go);
    let proxy8 = RpcProxy::start(dev.rpc_addr);
    let child = run_job_base(&dev, &job_j, &out_j, &proxy8.url)
        .args(["--runner", "external", "--external-command"])
        .arg(&runner)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_until("the runner", Duration::from_secs(180), || {
        ran.exists().then_some(())
    });
    proxy8.cut();
    std::fs::write(&go, b"").unwrap();
    let o = child.wait_with_output().unwrap();
    let (so, se) = output_text(&o);
    assert!(!o.status.success(), "must fail: {so}\n{se}");
    assert!(!out_j.exists());
    assert!(
        se.contains("storage_getFileInfoV2") && !se.contains("sum-node ingest-v2"),
        "the lookup failed and no ingest ran: {se}"
    );
    assert!(dev.record(&root10).is_none(), "nothing registered");
    eprintln!(
        "[e2e] 8b. RPC lost before publication: {}",
        se.lines().find(|l| l.starts_with("Error")).unwrap_or("")
    );
    // The restart: the checkpoint was written before any registration, so
    // the retry publishes the recorded response without running the job.
    proxy8.restore();
    let run = run_job_ext(&dev, &job_j, &runner, &out_j, &proxy8.url, &[]);
    assert!(run.ok, "retry: {}\n{}", run.stdout, run.stderr);
    assert_eq!(run.resumed_from(), Some("publishing"));
    assert_eq!(run.publication(), Some("ingested"));
    assert_eq!(runner_calls(&ran), 1, "the job never ran again");
    assert_result_verifies(&dev, &job_j, &out_j, &r10);
    assert_eq!(dev.registrations_of(&root10), 1);
    eprintln!("[e2e] 8b. retry: ingested from the checkpoint");

    // ── 9. The other publications: post-job, publish-result-link, announce ─
    let contributor_env = |cmd: &mut Command, key: &str| {
        cmd.env("SUM_RPC_URL", &dev.rpc_url)
            .env("SUM_KEY_FILE", &dev.key_files[key])
            .env("SUM_STORE_DIR", dev.dir.join(format!("store-cli-{key}")))
            .env("SUM_CHAIN_ID", CHAIN_ID.to_string());
    };
    let cli = |key: &str, args: &[&std::ffi::OsStr]| -> (bool, String, String) {
        let mut cmd = Command::new(&dev.omni_node);
        contributor_env(&mut cmd, key);
        cmd.args(["operator", "contributor"]).args(args);
        let o = cmd.output().unwrap();
        let (so, se) = output_text(&o);
        (o.status.success(), so, se)
    };
    let sum_node = dev.sum_node.as_os_str();
    let job_root = public_object_root(&std::fs::read(&job_a.job_path).unwrap());
    let posted = [dev.dir.join("posted-1.json"), dev.dir.join("posted-2.json")];
    for p in &posted {
        let (ok, so, se) = cli(
            "verifier",
            &[
                "post-job".as_ref(),
                "--job".as_ref(),
                job_a.job_path.as_os_str(),
                "--posted-out".as_ref(),
                p.as_os_str(),
                "--snip-binary".as_ref(),
                sum_node,
            ],
        );
        assert!(ok, "post-job: {so}\n{se}");
        assert_eq!(kv(&so, "job_snip_root"), Some(job_root.to_hex().as_str()));
    }
    let seed = dev.dir.join("contributor.seed");
    let links = [dev.dir.join("link-1.json"), dev.dir.join("link-2.json")];
    let mut link_roots = Vec::new();
    for l in &links {
        let (ok, so, se) = cli(
            "client",
            &[
                "publish-result-link".as_ref(),
                "--result".as_ref(),
                out_a1.as_os_str(),
                "--posted-job".as_ref(),
                posted[0].as_os_str(),
                "--link-out".as_ref(),
                l.as_os_str(),
                "--seed-file".as_ref(),
                seed.as_os_str(),
                "--snip-binary".as_ref(),
                sum_node,
            ],
        );
        assert!(ok, "publish-result-link: {so}\n{se}");
        link_roots.push(kv(&so, "link_snip_root").unwrap().to_string());
    }
    let result_root = public_object_root(
        serde_json::to_string_pretty(
            &serde_json::from_slice::<ContributorResult>(&std::fs::read(&out_a1).unwrap()).unwrap(),
        )
        .unwrap()
        .as_bytes(),
    );
    let (ok, so, se) = cli(
        "client",
        &[
            "announce-result".as_ref(),
            "--posted-result-link".as_ref(),
            links[0].as_os_str(),
            "--seed-file".as_ref(),
            seed.as_os_str(),
            "--peer-wait-secs".as_ref(),
            "0".as_ref(),
            "--propagation-wait-ms".as_ref(),
            "0".as_ref(),
            "--snip-binary".as_ref(),
            sum_node,
        ],
    );
    assert!(ok, "announce-result: {so}\n{se}");
    assert_eq!(
        kv(&so, "posted_result_link_snip_root"),
        Some(link_roots[0].as_str())
    );
    for (what, root) in [
        ("job", job_root),
        ("result", result_root),
        ("link", SnipV2ObjectId::from_hex(&link_roots[0]).unwrap()),
    ] {
        assert_eq!(dev.registrations_of(&root), 1, "{what} registered once");
    }
    eprintln!(
        "[e2e] 9. post-job twice, publish-result-link twice, announce-result: \
         every repeated publication reused, each root registered once"
    );

    // ── No duplicate registration, anywhere ───────────────────────────────
    assert_eq!(
        dev.validator_lines(&["already registered as V2 file"]),
        0,
        "the chain refused no duplicate registration in the whole run"
    );
    for (n, root) in [
        (1, &root1),
        (3, &root3),
        (4, &root4),
        (5, &root5),
        (10, &root10),
    ] {
        assert_eq!(dev.registrations_of(root), 1, "root{n}");
        assert_eq!(dev.activations_of(root), 1, "root{n}");
    }
    eprintln!("[e2e] every root registered once; no refused duplicate registration");

    drop(dev);
}

// ── Issue #132: fetch a set of models from real SNIP archives ────────────────

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;

/// `sum-node` with its own SNIP store. `SnipV2Cli` hands `sum-node` its
/// endpoint and key (`SUM_RPC_URL`, `SUM_KEY_FILE`) and leaves the store
/// directory and chain id to `SUM_STORE_DIR` and `SUM_CHAIN_ID` in the
/// environment it inherits, which this test process does not set. The
/// wrapper sets them, then runs the real binary with the same arguments.
fn sum_node_with_store(dir: &Path, sum_node: &Path, name: &str) -> PathBuf {
    let script = dir.join(format!("sum-node-{name}.sh"));
    write_script(
        &script,
        &format!(
            "SUM_STORE_DIR='{store}' SUM_CHAIN_ID={CHAIN_ID} RUST_LOG=info exec '{bin}' \"$@\"",
            store = dir.join(format!("store-{name}")).display(),
            bin = sum_node.display(),
        ),
    );
    script
}

/// The real SNIP V2 adapter, signing as `role`, with the SNIP store `name`.
fn snip_adapter(dev: &Devnet, name: &str, role: &str, rpc_url: &str) -> SnipV2Cli {
    SnipV2Cli::new(SnipV2CliConfig {
        binary_path: sum_node_with_store(&dev.dir, &dev.sum_node, name),
        rpc_url: Some(rpc_url.to_string()),
        key_file: Some(dev.key_files[role].clone()),
        ..SnipV2CliConfig::default()
    })
}

/// The bytes of block `index` of the synthetic model `name`: incompressible,
/// and distinct for every model and block.
fn block_bytes(name: &str, index: usize) -> blake3::OutputReader {
    let mut h = blake3::Hasher::new();
    h.update(b"issue-132 e2e block")
        .update(name.as_bytes())
        .update(&(index as u64).to_le_bytes());
    h.finalize_xof()
}

/// Write a synthetic GGUF v3 model to `path`: one 1-D F16 tensor per
/// transformer block (`blk.<i>.attn_q.weight`), `blocks[i]` bytes each,
/// streamed to disk 64 KiB at a time. Returns its model hash (BLAKE3 of the
/// file, as `ModelManifest::model_hash` holds it).
fn write_model(path: &Path, name: &str, blocks: &[u64]) -> String {
    fn put_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(blocks.len() as u64).to_le_bytes()); // tensors
    header.extend_from_slice(&2u64.to_le_bytes()); // metadata entries
    for (key, value) in [("general.architecture", "llama"), ("general.name", name)] {
        put_str(&mut header, key);
        header.extend_from_slice(&8u32.to_le_bytes()); // STRING
        put_str(&mut header, value);
    }
    let mut offset = 0u64;
    for (i, &len) in blocks.iter().enumerate() {
        assert_eq!(len % 32, 0, "every tensor stays 32-byte aligned");
        put_str(&mut header, &format!("blk.{i}.attn_q.weight"));
        header.extend_from_slice(&1u32.to_le_bytes()); // 1-D
        header.extend_from_slice(&(len / 2).to_le_bytes()); // F16 elements
        header.extend_from_slice(&1u32.to_le_bytes()); // F16
        header.extend_from_slice(&offset.to_le_bytes());
        offset += len;
    }
    while header.len() % 32 != 0 {
        header.push(0);
    }

    let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut hash = blake3::Hasher::new();
    file.write_all(&header).unwrap();
    hash.update(&header);
    let mut piece = vec![0u8; 64 * 1024];
    for (i, &len) in blocks.iter().enumerate() {
        let mut bytes = block_bytes(name, i);
        let mut left = len as usize;
        while left > 0 {
            let n = left.min(piece.len());
            bytes.fill(&mut piece[..n]);
            file.write_all(&piece[..n]).unwrap();
            hash.update(&piece[..n]);
            left -= n;
        }
    }
    file.into_inner().unwrap().sync_all().unwrap();
    hash.finalize().to_hex().to_string()
}

/// A model published to SNIP V2 by [`publish_model`].
struct Published {
    name: &'static str,
    model_hash: String,
    /// Its shards, as the SNIP copy of its manifest lists them.
    shards: Vec<ShardDescriptor>,
    /// Its manifest's SNIP V2 root: what the set's registry records.
    root: SnipV2ObjectId,
}

impl Published {
    fn hash(&self) -> &str {
        &self.model_hash
    }
}

/// A shard whose SNIP V2 reference names other bytes (see [`publish_model`]).
struct Substitute {
    index: usize,
    /// BLAKE3 and CID of the bytes the reference names.
    blake3: String,
    cid: String,
}

/// Write the synthetic model `name` and publish it as an operator does:
/// `OmniStore::ingest_model`, then `OmniStore::publish_to_snip` through the
/// real adapter. With `substitute = Some(i)`, shard `i`'s SNIP V2 reference
/// names a copy of the shard with one byte changed, published on its own,
/// while the manifest keeps the real shard's CID and BLAKE3: what a reader
/// sees when a stored shard has been tampered with.
fn publish_model(
    dev: &Devnet,
    store: &OmniStore,
    publisher: &SnipV2Cli,
    name: &'static str,
    blocks: &[u64],
    substitute: Option<usize>,
) -> (Published, Option<Substitute>) {
    let models = dev.dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let gguf = models.join(format!("{name}.gguf"));
    let model_hash = write_model(&gguf, name, blocks);
    let mut manifest = store.ingest_model(&gguf).unwrap();
    assert_eq!(manifest.model_hash, model_hash, "{name}: model hash");
    let sizes: Vec<u64> = manifest.shards.iter().map(|s| s.size_bytes).collect();
    assert_eq!(sizes, blocks, "{name}: one shard per block");

    let substitute = substitute.map(|index| {
        let shard = &manifest.shards[index];
        let mut bytes = store.local.get(&shard.cid).unwrap();
        let middle = bytes.len() / 2;
        bytes[middle] ^= 0x01;
        let path = models.join(format!("{name}.shard-{index}.substitute"));
        std::fs::write(&path, &bytes).unwrap();
        let object = publisher
            .ingest_public(&path)
            .unwrap_or_else(|e| panic!("{name}: publish the substitute: {e}"));
        assert_eq!(
            object.merkle_root,
            public_object_root(&bytes),
            "SNIP's root = ours"
        );
        manifest.shards[index].snip_v2 = Some(SnipV2ObjectRef {
            merkle_root: object.merkle_root,
            lifecycle: object.lifecycle,
            plaintext_size_bytes: Some(bytes.len() as u64),
        });
        Substitute {
            index,
            blake3: blake3::hash(&bytes).to_hex().to_string(),
            cid: omni_store::cid_from_data(&bytes),
        }
    });

    let manifest_path = models.join(format!("{name}.manifest"));
    omni_store::manifest::write_manifest(&manifest, &manifest_path).unwrap();
    let report = store
        .publish_to_snip(publisher, &mut manifest, &manifest_path)
        .unwrap_or_else(|e| panic!("{name}: publish_to_snip: {e}"));
    let substituted = usize::from(substitute.is_some());
    assert_eq!(
        report,
        PublishReport {
            shards_published: blocks.len() - substituted,
            shards_skipped_already_populated: substituted,
            manifest_published: true,
            manifest_skipped_already_populated: false,
        },
        "{name}"
    );
    let manifest_ref = manifest
        .snip_v2
        .take()
        .expect("publish_to_snip records the manifest's root");
    assert_eq!(manifest_ref.lifecycle, SnipV2Lifecycle::Active, "{name}");
    let shard_roots = manifest
        .shards
        .iter()
        .map(|s| s.snip_v2.as_ref().unwrap().merkle_root);
    for root in std::iter::once(manifest_ref.merkle_root).chain(shard_roots) {
        assert_eq!(
            dev.record(&root).map(|r| r.lifecycle),
            Some(1),
            "{name}: {root} is Active on chain"
        );
    }
    eprintln!(
        "[e2e #132] published {name}: model_hash={model_hash} shard_bytes={sizes:?} \
         manifest_root={}",
        manifest_ref.merkle_root
    );
    let published = Published {
        name,
        model_hash,
        shards: manifest.shards,
        root: manifest_ref.merkle_root,
    };
    (published, substitute)
}

/// A [`SetFetchEvent`], owned.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Step {
    Resolved(usize),
    Manifest {
        index: usize,
        model: String,
        shards: usize,
    },
    Ready {
        index: usize,
        model: String,
        downloaded: usize,
        cached: usize,
    },
}

impl Step {
    fn of(event: &SetFetchEvent<'_>) -> Step {
        match event {
            SetFetchEvent::Resolved { models } => Step::Resolved(*models),
            SetFetchEvent::ManifestRestored {
                index,
                model_hash,
                shards,
            } => Step::Manifest {
                index: *index,
                model: model_hash.to_string(),
                shards: *shards,
            },
            SetFetchEvent::ModelReady {
                index,
                model_hash,
                report,
            } => Step::Ready {
                index: *index,
                model: model_hash.to_string(),
                downloaded: report.shards_downloaded,
                cached: report.shards_skipped_already_cached,
            },
        }
    }

    /// The two events of model `m` at `index`: its manifest, then its
    /// shards, all downloaded or (`cached`) all already in the store.
    fn model(index: usize, m: &Published, cached: bool) -> [Step; 2] {
        let n = m.shards.len();
        [
            Step::Manifest {
                index,
                model: m.model_hash.clone(),
                shards: n,
            },
            Step::Ready {
                index,
                model: m.model_hash.clone(),
                downloaded: if cached { 0 } else { n },
                cached: if cached { n } else { 0 },
            },
        ]
    }
}

/// One `fetch_set` call: its result and every event it reported, in order.
/// `on_event` runs after each event is recorded.
fn fetch_models(
    store: &OmniStore,
    adapter: &SnipV2Cli,
    registry: &HashMap<String, SnipV2ObjectId>,
    manifest_dir: &Path,
    set: &[&str],
    mut on_event: impl FnMut(&SetFetchEvent<'_>),
) -> (Result<Vec<ModelManifest>, SetFetchError>, Vec<Step>) {
    let mut steps = Vec::new();
    let result = store.fetch_set(adapter, registry, manifest_dir, set, |event| {
        steps.push(Step::of(&event));
        on_event(&event);
    });
    (result, steps)
}

fn file_blake3(path: &Path) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut hash = blake3::Hasher::new();
    std::io::copy(&mut file, &mut hash).unwrap();
    Some(hash.finalize().to_hex().to_string())
}

/// Every shard of `m` is in `store`, and its bytes hash to the published
/// BLAKE3 (read back here, independently of the store's own check).
fn assert_in_store(store: &OmniStore, m: &Published, what: &str) {
    for s in &m.shards {
        let path = store.local.shard_path(&s.cid).unwrap();
        assert_eq!(
            file_blake3(&path).as_deref(),
            Some(s.blake3_hash.as_str()),
            "{what}: {} shard {} ({})",
            m.name,
            s.shard_index,
            s.cid
        );
    }
}

/// No shard of `m` is in `store`.
fn assert_not_in_store(store: &OmniStore, m: &Published, what: &str) {
    for s in &m.shards {
        assert!(
            !store.has_shard(&s.cid),
            "{what}: {} shard {} is in the store",
            m.name,
            s.shard_index
        );
    }
}

/// The names in `dir` that begin with `prefix`, sorted.
fn names_with_prefix(dir: &Path, prefix: &str) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(prefix))
        .collect();
    names.sort();
    names
}

/// Every file in `dir` with its bytes, sorted by name.
fn dir_contents(dir: &Path) -> Vec<(String, Vec<u8>)> {
    names_with_prefix(dir, "")
        .into_iter()
        .map(|n| {
            let bytes = std::fs::read(dir.join(&n)).unwrap();
            (n, bytes)
        })
        .collect()
}

/// No staging is left: none of the store's publication attempts
/// (`.publish-*`) and none of `fetch_set`'s manifest attempts (`.fetch-set-*`).
fn assert_no_staging(store: &OmniStore, manifest_dir: &Path, what: &str) {
    assert_eq!(
        names_with_prefix(store.local.root(), ".publish-"),
        Vec::<String>::new(),
        "{what}: store staging"
    );
    assert_eq!(
        names_with_prefix(manifest_dir, ".fetch-set-"),
        Vec::<String>::new(),
        "{what}: manifest staging"
    );
}

/// `got` are the manifests of `want`, in that order, as published (the SNIP
/// copy, which has no top-level self-pointer), and each is in `manifest_dir`
/// under its model hash.
fn assert_manifests(got: &[ModelManifest], want: &[&Published], manifest_dir: &Path) {
    let got_hashes: Vec<&str> = got.iter().map(|m| m.model_hash.as_str()).collect();
    let want_hashes: Vec<&str> = want.iter().map(|m| m.hash()).collect();
    assert_eq!(got_hashes, want_hashes, "manifests in request order");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.shards, w.shards, "{}: shards as published", w.name);
        assert!(g.snip_v2.is_none(), "{}: no self-pointer", w.name);
        let file = manifest_dir.join(format!("{}.manifest.json", w.model_hash));
        let on_disk = omni_store::manifest::read_manifest(&file).unwrap();
        assert_eq!(
            (on_disk.model_hash.as_str(), &on_disk.shards),
            (w.hash(), &w.shards),
            "{}: manifest file",
            w.name
        );
    }
}

/// The most a set fetch may raise the fetching process's peak resident
/// memory when its largest shard is `shard` bytes: half the shard. A fetch
/// that held a shard in memory would break it.
fn memory_bound(shard: u64) -> u64 {
    shard / 2
}

/// The least growth the positive control accepts from a fresh, touched
/// allocation of `bytes`: three quarters of it.
///
/// Not all of it. Linux's resident-memory counters are approximate (kept per
/// CPU and folded in batches), and the allocator may hand back a few pages
/// that are already resident, so the mark can trail a touched allocation by
/// some pages. A hosted run saw 8,314,880 bytes for 8,388,608, 18 pages
/// short. Three quarters of a shard is still 1.5 times [`memory_bound`]: a
/// probe that passes the control reports a shard-sized buffer as breaking
/// the bound, with a quarter of the shard to spare.
fn control_minimum(bytes: u64) -> u64 {
    bytes / 4 * 3
}

/// A peak-memory probe: `reset` sets the resident high-water mark to the
/// current resident size, and `peak` reads the mark, in bytes.
struct PeakProbe {
    reset: Box<dyn Fn()>,
    peak: Box<dyn Fn() -> u64>,
}

impl PeakProbe {
    /// This process's own mark (Linux: `VmHWM` in `/proc/self/status`, reset
    /// by writing `5` to `/proc/self/clear_refs`). `None` elsewhere.
    fn this_process() -> Option<PeakProbe> {
        if !cfg!(target_os = "linux") {
            return None;
        }
        Some(PeakProbe {
            reset: Box::new(|| {
                std::fs::write("/proc/self/clear_refs", "5")
                    .expect("reset the resident high-water mark")
            }),
            peak: Box::new(|| {
                let status = std::fs::read_to_string("/proc/self/status").unwrap();
                let kib: u64 = status
                    .lines()
                    .find_map(|l| l.strip_prefix("VmHWM:"))
                    .expect("VmHWM in /proc/self/status")
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse()
                    .unwrap();
                kib * 1024
            }),
        })
    }

    /// Run `f`, and say how far it raised the mark.
    fn growth<T>(&self, f: impl FnOnce() -> T) -> (T, u64) {
        (self.reset)();
        let base = (self.peak)();
        let out = f();
        let grown = (self.peak)().saturating_sub(base);
        (out, grown)
    }

    /// The positive control: a fresh, touched allocation of `bytes` must
    /// raise the mark by at least [`control_minimum`] of it. What the probe
    /// saw, or why it fails.
    fn control(&self, bytes: u64) -> Result<u64, String> {
        let (_, seen) = self.growth(|| std::hint::black_box(vec![1u8; bytes as usize]).len());
        let minimum = control_minimum(bytes);
        if seen >= minimum {
            Ok(seen)
        } else {
            Err(format!(
                "positive control: the probe must see at least {minimum} bytes of a \
                 {bytes}-byte allocation; it saw {seen}"
            ))
        }
    }
}

#[test]
#[ignore = "needs a local SUM Chain devnet and SNIP binaries; see the module docs"]
fn fetch_set_fetches_a_model_set_from_real_snip_archives_and_verifies_every_shard() {
    let _one = one_devnet_at_a_time();
    let (_tmp_guard, run_dir) = e2e_run_dir("omni-132-e2e-");
    let dev = Devnet::start(&run_dir);
    let open_store = |name: &str| {
        OmniStore::new(StoreConfig {
            store_dir: dev.dir.join(name),
            layers_per_shard: 1,
            ..StoreConfig::default()
        })
        .unwrap()
    };

    // ── Publication: four models, each as an operator publishes one ──────
    let publisher = snip_adapter(&dev, "publisher", "verifier", &dev.rpc_url);
    let source = open_store("omni-publisher");
    let largest = 8 * MIB;
    let (alpha, _) = publish_model(
        &dev,
        &source,
        &publisher,
        "alpha",
        &[largest, 96 * KIB],
        None,
    );
    let (beta, _) = publish_model(
        &dev,
        &source,
        &publisher,
        "beta",
        &[64 * KIB, 160 * KIB],
        None,
    );
    let (gamma, _) = publish_model(
        &dev,
        &source,
        &publisher,
        "gamma",
        &[48 * KIB, 48 * KIB + 32, MIB + 32],
        None,
    );
    let (tampered, substitute) = publish_model(
        &dev,
        &source,
        &publisher,
        "tampered",
        &[64 * KIB, 64 * KIB],
        Some(1),
    );
    let substitute = substitute.unwrap();

    // The caller supplies where each model's manifest is (issue #132): the
    // registry that names the set records each model's manifest root next to
    // its model hash, and the caller passes that map to `fetch_set`. OmniNode
    // keeps no index.
    let registry: HashMap<String, SnipV2ObjectId> = [&alpha, &beta, &gamma, &tampered]
        .iter()
        .map(|m| (m.model_hash.clone(), m.root))
        .collect();

    // ── 1. One operation: three models, one progress surface ─────────────
    let fetcher = snip_adapter(&dev, "fetcher", "funder", &dev.rpc_url);
    let store = open_store("omni-fetcher");
    let manifests = dev.dir.join("manifests");
    std::fs::create_dir(&manifests).unwrap();
    let set = [&gamma, &alpha, &beta];
    let hashes: Vec<&str> = set.iter().map(|m| m.hash()).collect();

    // Memory (Linux): the fetch is measured first, and the positive control
    // then runs in the state the fetch left.
    //
    // `growth` resets the high-water mark to the current resident size, so
    // only newly resident pages count: a buffer the allocator serves from
    // freed memory it kept resident would not raise the mark. Hence the
    // order. A shard buffer the fetch allocated and freed would be left in
    // such a pool, and a pool large enough to hide one during the fetch would
    // still be there afterwards. If a fresh shard-sized allocation, made in
    // that state, still raises the mark by `control_minimum`, no such pool
    // existed and the fetch's growth is a true measure. A control run before
    // the fetch would change what the fetch is measured against: once a large
    // block is freed, glibc serves later large allocations from its heap and
    // keeps them resident.
    let bound = memory_bound(largest);
    let probe = PeakProbe::this_process();
    let fetch = || fetch_models(&store, &fetcher, &registry, &manifests, &hashes, |_| {});
    let ((result, steps), memory) = match &probe {
        Some(probe) => {
            let (out, growth) = probe.growth(fetch);
            let control = probe.control(largest);
            (out, Some((growth, control)))
        }
        None => (fetch(), None),
    };
    let fetched = result.unwrap_or_else(|e| panic!("fetch_set: {e} ({e:?})"));
    let mut want = vec![Step::Resolved(3)];
    for (i, m) in set.iter().enumerate() {
        want.extend(Step::model(i, m, false));
    }
    assert_eq!(steps, want, "one progress surface, in request order");
    assert_manifests(&fetched, &set, &manifests);
    for m in set {
        assert_in_store(&store, m, "1");
    }
    assert_not_in_store(&store, &tampered, "1");
    assert_no_staging(&store, &manifests, "1");
    eprintln!(
        "[e2e #132] 1. one operation: fetch_set([gamma, alpha, beta]) returned their \
         manifests in request order; events: Resolved(3), then ManifestRestored and \
         ModelReady for each model in order ({} events); all {} shards in the store \
         hash to their published BLAKE3",
        steps.len(),
        set.iter().map(|m| m.shards.len()).sum::<usize>()
    );
    match memory {
        Some((growth, control)) => {
            let seen = control.unwrap_or_else(|e| {
                panic!("{e} (after fetch_set, which raised the peak by {growth} bytes)")
            });
            assert!(
                growth < bound,
                "fetching a set with a {largest}-byte shard raised the peak resident memory \
                 by {growth} bytes (bound {bound}; positive control after the fetch +{seen})"
            );
            eprintln!(
                "[e2e #132] 1. streaming: largest shard {largest} bytes; peak resident memory \
                 +{growth} bytes during fetch_set (bound {bound}); positive control (after \
                 fetch): +{seen} bytes for a {largest}-byte allocation (minimum {})",
                control_minimum(largest)
            );
        }
        None => {
            eprintln!("[e2e #132] 1. streaming: peak resident memory not measured (Linux only)")
        }
    }

    // ── 2. Partial failure: the chain RPC lost after the first model ─────
    let proxy = RpcProxy::start(dev.rpc_addr);
    let via_proxy = snip_adapter(&dev, "fetcher-2", "funder", &proxy.url);
    let store2 = open_store("omni-fetcher-2");
    let manifests2 = dev.dir.join("manifests-2");
    std::fs::create_dir(&manifests2).unwrap();
    let set2 = [&beta, &gamma, &alpha];
    let hashes2: Vec<&str> = set2.iter().map(|m| m.hash()).collect();
    let (result, steps) = fetch_models(
        &store2,
        &via_proxy,
        &registry,
        &manifests2,
        &hashes2,
        |event| {
            if matches!(event, SetFetchEvent::ModelReady { index: 0, .. }) {
                proxy.cut();
            }
        },
    );
    let err = result.expect_err("the set fails once the chain RPC is lost");
    let mut want = vec![Step::Resolved(3)];
    want.extend(Step::model(0, &beta, false));
    assert_eq!(steps, want, "no event after the failure");
    assert_eq!(
        (err.requested, err.index, err.completed.clone()),
        (3, 1, vec![beta.model_hash.clone()]),
        "{err}"
    );
    assert!(
        matches!(
            &err.failure,
            SetFetchFailure::Manifest {
                model_hash,
                source: StoreError::SnipV2(SnipV2Error::DownloadFailed { .. }),
            } if *model_hash == gamma.model_hash
        ),
        "{err:?}"
    );
    assert_in_store(&store2, &beta, "2");
    assert_not_in_store(&store2, &gamma, "2");
    assert_not_in_store(&store2, &alpha, "2");
    assert_eq!(
        names_with_prefix(&manifests2, ""),
        vec![format!("{}.manifest.json", beta.model_hash)],
        "only the completed model's manifest"
    );
    assert_no_staging(&store2, &manifests2, "2");
    eprintln!("[e2e #132] 2. chain RPC lost after the first model: {err}");

    proxy.restore();
    let (result, steps) = fetch_models(
        &store2,
        &via_proxy,
        &registry,
        &manifests2,
        &hashes2,
        |_| {},
    );
    let fetched = result.unwrap_or_else(|e| panic!("retry: {e} ({e:?})"));
    let mut want = vec![Step::Resolved(3)];
    want.extend(Step::model(0, &beta, true));
    want.extend(Step::model(1, &gamma, false));
    want.extend(Step::model(2, &alpha, false));
    assert_eq!(steps, want, "the retry skips the completed model's shards");
    assert_manifests(&fetched, &set2, &manifests2);
    for m in set2 {
        assert_in_store(&store2, m, "2 retry");
    }
    assert_no_staging(&store2, &manifests2, "2 retry");
    eprintln!(
        "[e2e #132] 2. retry: beta's {} shards skipped as cached and verified; gamma and \
         alpha downloaded; the set complete",
        beta.shards.len()
    );

    // ── 3. Mismatch: a map entry naming another model's manifest ─────────
    let mut misdirected = registry.clone();
    misdirected.insert(beta.model_hash.clone(), alpha.root);
    let before = dir_contents(&manifests);
    let (result, steps) = fetch_models(
        &store,
        &fetcher,
        &misdirected,
        &manifests,
        &[gamma.hash(), beta.hash()],
        |_| {},
    );
    let err = result.expect_err("another model's manifest is refused");
    let mut want = vec![Step::Resolved(2)];
    want.extend(Step::model(0, &gamma, true));
    assert_eq!(steps, want);
    assert_eq!(
        (err.requested, err.index, err.completed.clone()),
        (2, 1, vec![gamma.model_hash.clone()]),
        "{err}"
    );
    assert!(
        matches!(
            &err.failure,
            SetFetchFailure::WrongModel { requested, found }
                if *requested == beta.model_hash && *found == alpha.model_hash
        ),
        "{err:?}"
    );
    assert_eq!(
        dir_contents(&manifests),
        before,
        "the manifest directory is left as it was"
    );
    assert_no_staging(&store, &manifests, "3");
    eprintln!("[e2e #132] 3. map entry naming another model's manifest: {err}");

    // A model the map lacks: refused before anything is downloaded.
    let unknown = blake3::hash(b"issue-132 e2e: a model no registry lists")
        .to_hex()
        .to_string();
    let (result, steps) = fetch_models(
        &store,
        &fetcher,
        &registry,
        &manifests,
        &[gamma.hash(), unknown.as_str()],
        |_| {},
    );
    let err = result.expect_err("an unresolved model is refused");
    assert_eq!(steps, Vec::<Step>::new(), "refused before the set resolved");
    assert_eq!((err.requested, err.index, err.completed.len()), (2, 1, 0));
    assert!(
        matches!(&err.failure, SetFetchFailure::Unresolved(h) if *h == unknown),
        "{err:?}"
    );
    assert_eq!(dir_contents(&manifests), before);
    eprintln!("[e2e #132] 3. model missing from the map: {err}");

    // ── 4. Tampering: SNIP serves a shard that is not the manifest's ─────
    let (result, steps) = fetch_models(
        &store,
        &fetcher,
        &registry,
        &manifests,
        &[alpha.hash(), tampered.hash()],
        |_| {},
    );
    let err = result.expect_err("the tampered shard is refused");
    let mut want = vec![Step::Resolved(2)];
    want.extend(Step::model(0, &alpha, true));
    want.push(Step::model(1, &tampered, false)[0].clone());
    assert_eq!(steps, want, "no ModelReady for the tampered model");
    assert_eq!(
        (err.requested, err.index, err.completed.clone()),
        (2, 1, vec![alpha.model_hash.clone()]),
        "{err}"
    );
    let shard = &tampered.shards[substitute.index];
    assert!(
        matches!(
            &err.failure,
            SetFetchFailure::Shards {
                model_hash,
                source: StoreError::IntegrityMismatch { expected, actual },
            } if *model_hash == tampered.model_hash
                && *expected == shard.blake3_hash
                && *actual == substitute.blake3
        ),
        "the refusal names the manifest's BLAKE3 and that of the bytes SNIP served: {err:?}"
    );
    // The shards before it were verified and kept; the refused bytes never
    // became visible, under either CID.
    for s in &tampered.shards[..substitute.index] {
        let path = store.local.shard_path(&s.cid).unwrap();
        assert_eq!(file_blake3(&path).as_deref(), Some(s.blake3_hash.as_str()));
    }
    assert!(
        !store.has_shard(&shard.cid),
        "the refused shard is not in the store"
    );
    assert!(!store.has_shard(&substitute.cid));
    assert_no_staging(&store, &manifests, "4");
    eprintln!("[e2e #132] 4. tampered shard: {err}");

    eprintln!("[e2e #132] every case passed");
    drop(dev);
}

#[test]
fn synthetic_models_ingest_into_one_shard_per_block() {
    let dir = tempfile::tempdir().unwrap();
    let blocks = [96 * KIB, 32, MIB + 32];
    let path = dir.path().join("unit.gguf");
    let model_hash = write_model(&path, "unit", &blocks);
    assert_eq!(
        model_hash,
        blake3::hash(&std::fs::read(&path).unwrap())
            .to_hex()
            .to_string()
    );
    let store = OmniStore::new(StoreConfig {
        store_dir: dir.path().join("store"),
        layers_per_shard: 1,
        ..StoreConfig::default()
    })
    .unwrap();
    let manifest = store.ingest_model(&path).unwrap();
    assert_eq!(
        (
            manifest.model_name.as_str(),
            manifest.architecture.as_str(),
            manifest.model_hash.as_str()
        ),
        ("unit", "llama", model_hash.as_str())
    );
    assert_eq!(manifest.shards.len(), blocks.len());
    for (i, (shard, &len)) in manifest.shards.iter().zip(&blocks).enumerate() {
        let mut want = vec![0u8; len as usize];
        block_bytes("unit", i).fill(&mut want);
        assert_eq!(shard.size_bytes, len, "shard {i}");
        assert!(
            store.local.get(&shard.cid).unwrap() == want,
            "shard {i} holds block {i}"
        );
    }
    let block = |name: &str, i: usize| {
        let mut b = [0u8; 32];
        block_bytes(name, i).fill(&mut b);
        b
    };
    assert_ne!(block("unit", 0), block("unit", 1));
    assert_ne!(block("unit", 0), block("other", 0));
}

#[test]
fn the_sum_node_wrapper_gives_snip_v2_cli_its_own_store() {
    let dir = tempfile::tempdir().unwrap();
    // A stand-in `sum-node`: writes its environment and arguments to the
    // file its `--output` names.
    let fake = dir.path().join("fake-sum-node");
    write_script(
        &fake,
        "out=; prev=\nfor a in \"$@\"; do [ \"$prev\" = --output ] && out=$a; prev=$a; done\n\
         printf '%s\\n' \"$SUM_STORE_DIR\" \"$SUM_CHAIN_ID\" \"$SUM_RPC_URL\" \"$SUM_KEY_FILE\" \
         \"$@\" > \"$out\"",
    );
    let key = dir.path().join("key.hex");
    let adapter = SnipV2Cli::new(SnipV2CliConfig {
        binary_path: sum_node_with_store(dir.path(), &fake, "fetcher"),
        rpc_url: Some("http://127.0.0.1:1".into()),
        key_file: Some(key.clone()),
        ..SnipV2CliConfig::default()
    });
    let root = public_object_root(b"wrapper");
    let out = dir.path().join("out");
    adapter.download_public(&root, &out).unwrap();
    let got = std::fs::read_to_string(&out).unwrap();
    let want = [
        dir.path().join("store-fetcher").display().to_string(),
        CHAIN_ID.to_string(),
        "http://127.0.0.1:1".to_string(),
        key.display().to_string(),
        "download".to_string(),
        root.to_hex(),
        "--output".to_string(),
        out.display().to_string(),
    ];
    assert_eq!(got.lines().collect::<Vec<_>>(), want);
}

#[test]
fn the_peak_memory_probe_passes_its_positive_control_on_linux() {
    let shard = 8 * MIB;
    let probe = PeakProbe::this_process();
    assert_eq!(
        probe.is_some(),
        cfg!(target_os = "linux"),
        "a probe on Linux, and only there"
    );
    if let Some(probe) = probe {
        let seen = probe.control(shard).unwrap_or_else(|e| panic!("{e}"));
        assert!(seen > memory_bound(shard), "{seen}");
    }
}

/// A probe whose mark reads 64 MiB, then 64 MiB + `seen` on every later
/// read: it reports `seen` bytes of growth for whatever it measures.
fn scripted_probe(seen: u64) -> PeakProbe {
    let reads = std::cell::Cell::new(0u32);
    PeakProbe {
        reset: Box::new(|| {}),
        peak: Box::new(move || {
            let n = reads.get();
            reads.set(n + 1);
            if n == 0 { 64 * MIB } else { 64 * MIB + seen }
        }),
    }
}

#[test]
fn a_broken_peak_memory_probe_fails_the_positive_control() {
    let shard = 8 * MIB;
    let minimum = control_minimum(shard);
    // A probe that reads a constant sees no growth at all.
    let constant = PeakProbe {
        reset: Box::new(|| {}),
        peak: Box::new(|| 64 * MIB),
    };
    assert!(constant.control(shard).is_err());
    // One that sees less than three quarters of the allocation fails: nothing
    // (as when the allocator serves the control from a resident pool that a
    // buffering fetch left behind), the bound, or just under the minimum. The
    // minimum itself, and what a hosted runner saw for 8 MiB (18 pages
    // short), pass.
    assert!(scripted_probe(0).control(shard).is_err());
    assert!(scripted_probe(memory_bound(shard)).control(shard).is_err());
    assert!(scripted_probe(minimum - 1).control(shard).is_err());
    assert_eq!(scripted_probe(minimum).control(shard), Ok(minimum));
    assert_eq!(scripted_probe(8_314_880).control(shard), Ok(8_314_880));
    // The control's minimum stays clear of the bound the fetch is held to.
    assert_eq!((minimum, memory_bound(shard)), (6 * MIB, 4 * MIB));
}

#[test]
fn base64_matches_rfc_4648_vectors() {
    for (raw, enc) in [
        ("", ""),
        ("f", "Zg=="),
        ("fo", "Zm8="),
        ("foo", "Zm9v"),
        ("foob", "Zm9vYg=="),
        ("fooba", "Zm9vYmE="),
        ("foobar", "Zm9vYmFy"),
    ] {
        assert_eq!(base64(raw.as_bytes()), enc);
    }
}
