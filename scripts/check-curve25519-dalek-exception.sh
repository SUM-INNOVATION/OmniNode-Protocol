#!/bin/sh
# Guard for the scoped RustSec exception in .cargo/audit.toml:
#   RUSTSEC-2026-0620  curve25519-dalek 4.1.3
#   "Scalar Multiplication Arithmetic Bug in AVX-512 Backend" (x86_64;
#   patched >= 5.1.0; no fixed 4.x release).
#
# For 4.0.0-4.1.3 the advisory says the AVX-512 backend is used only when the
# crate is compiled with nightly, and lists "compile on stable" as the
# workaround: src/backend/mod.rs declares that backend under cfg(nightly),
# which build.rs emits only when rustc reports the nightly channel, and
# src/lib.rs turns on the nightly-only features it needs under the same cfg.
# Every build here uses a stable toolchain, so the affected code is not
# compiled.
#
# The 4.1.3 copy comes from sumchain-crypto 0.4.0 and sumchain-primitives
# 0.4.0 (directly, and through ed25519-dalek 2.2.0 and x25519-dalek 2.0.1).
# omni-sumchain pulls those in only under its `submit` feature, so omni-node
# compiles 4.1.3 under `submit`, `settlement-submit` and `settlement-dispute`,
# including the release `submit` binaries. The other copy in Cargo.lock,
# curve25519-dalek 5.1.0 (libp2p: ed25519-dalek 3, x25519-dalek 3, snow),
# is patched.
#
# The exception is sound only while ALL of the following hold; this script
# fails when any of them stops holding:
#   1. .cargo/audit.toml lists the exception (and deny.toml too, if one is
#      added).
#   2. every curve25519-dalek in Cargo.lock is either >= 5.1.0 or the reviewed
#      4.1.3 (checksum pinned), and the reviewed copy is still there.
#   3. rust-toolchain.toml selects the stable channel ("stable" or a release
#      number), and the rustc on PATH is a stable release.
#   4. cargo compiles with that rustc: no RUSTC, CARGO_BUILD_RUSTC or rustc
#      wrapper is set in the environment, no cargo configuration file cargo
#      reads for this tree (.cargo/config[.toml] here and in every parent
#      directory, and in CARGO_HOME) sets build.rustc or a rustc wrapper, and
#      no build path names one.
#   5. nothing sets a curve25519_dalek_backend cfg, a target-cpu or a target
#      feature: not those cargo configuration files, not any *RUSTFLAGS
#      variable in the environment (RUSTFLAGS, CARGO_BUILD_RUSTFLAGS,
#      CARGO_ENCODED_RUSTFLAGS, CARGO_TARGET_<triple>_RUSTFLAGS, ...), and not
#      the build paths below.
#   6. the build paths install only stable toolchains: every `toolchain:` and
#      `--default-toolchain` value is "stable" or a release number, and none
#      of them names nightly, beta or RUSTUP_TOOLCHAIN.
#   7. nothing unlocks nightly-only code on a stable compiler: RUSTC_BOOTSTRAP
#      is not set in the environment, in a cargo configuration file ([env])
#      or in a build path, and no rustflags pass a `nightly` cfg.
#   8. every toolchain a build path selects on a command line is stable or a
#      release number: `cargo +<t>`, `rustc +<t>`, `rustup toolchain install
#      <t>`, `rustup install <t>`, `rustup run <t>` and `--toolchain <t>`.
#   9. the build-path list is complete: every workflow is listed in
#      BUILD_PATHS or NON_BUILD_PATHS, a NON_BUILD_PATHS entry invokes no
#      cargo, rustc, rustup or maturin, and every script, Makefile,
#      Dockerfile, justfile or pyproject.toml in the tree that does is listed
#      in BUILD_PATHS.
# CI runs it before compiling in every job that builds a chain feature
# (submit, settlement-read, settlement-submit, settlement-dispute,
# pool-client) and in every release build (x86_64 and aarch64, default and
# submit); the curve25519-exception-guard job runs it and its self-test.
# Remove the exception, this script, its self-test and those CI steps once
# Cargo.lock holds no curve25519-dalek below 5.1.0 (sumchain-crypto and
# sumchain-primitives on curve25519-dalek >= 5.1).
#
# POSIX sh (dash, BusyBox); needs awk, find, grep, sed, tr and rustc.
# Run: sh scripts/check-curve25519-dalek-exception.sh
# CURVE_GUARD_ROOT=<dir> checks another tree (used by the self-test).
set -u
ROOT="${CURVE_GUARD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT" || { echo "::error::RUSTSEC-2026-0620 guard: cannot enter $ROOT"; exit 1; }
ROOT="$(pwd)"

ADV=RUSTSEC-2026-0620
LOCK=Cargo.lock
AUDIT=.cargo/audit.toml
DENY=deny.toml
TOOLCHAIN_FILE=rust-toolchain.toml
REVIEWED_VERSION=4.1.3
REVIEWED_CHECKSUM=97fb8b7c4503de7d6ae7b42ab72a5a59857b4c937ec27a3d4539dba95b5ab2be
# Every file in this repository that compiles Rust, or drives a tool that
# does (cargo, rustc, rustup, maturin):
#   ci.yml                    every CI build/test job: default, msrv (1.88.0),
#                             submit, settlement-read/-submit/-dispute,
#                             pool-client, contributor, halo2-reference and
#                             stage11d jobs, and the maturin bridge tests
#   release.yml               release binaries: x86_64 and aarch64 linux-gnu,
#                             default and submit
#   snip-publication-e2e.yml  omni-node tests (default features); it also
#                             builds the pinned sum-chain and SNIP checkouts
#                             with their own lockfiles and toolchains
#   r0-zkvm-bench.yml         tools/r0-zkvm-bench (own lockfile, 1.87.0)
#   pyproject.toml            maturin's build of omni-bridge
#   scripts/acceptance/*.sh   cargo builds of omni-contributor / omni-node
#   scripts/preflight-pyo3.sh cargo test -p omni-bridge
#   tools/r0-zkvm-bench/scripts/check_no_prod_dep.sh  cargo metadata only
BUILD_PATHS=".github/workflows/ci.yml
.github/workflows/release.yml
.github/workflows/snip-publication-e2e.yml
.github/workflows/r0-zkvm-bench.yml
pyproject.toml
scripts/acceptance/result-delivery.sh
scripts/acceptance/routing-controls.sh
scripts/preflight-pyo3.sh
tools/r0-zkvm-bench/scripts/check_no_prod_dep.sh"
# Workflows that compile nothing (checked: they invoke no cargo, rustc,
# rustup or maturin):
#   verify-release.yml  downloads a signed release bundle and verifies it
NON_BUILD_PATHS=".github/workflows/verify-release.yml"
# This guard and its self-test name rustc and cargo but compile nothing.
SELF_PATHS="scripts/check-curve25519-dalek-exception.sh
scripts/test-curve25519-dalek-exception.sh"
# Tokens that would select or enable a vector backend, or force a CPU.
FLAG_TOKENS='curve25519_dalek_backend|target-cpu|target-feature|avx512'
# Tokens that would move a build off a stable toolchain.
TOOLCHAIN_TOKENS='(^|[^A-Za-z])(nightly|beta)([^A-Za-z]|$)|RUSTUP_TOOLCHAIN|rustup (default|override)'
# Tokens that would make cargo compile with another compiler, or unlock
# nightly-only code on a stable one.
COMPILER_TOKENS='(^|[^A-Za-z0-9_])(RUSTC|RUSTC_WRAPPER|RUSTC_WORKSPACE_WRAPPER|CARGO_BUILD_RUSTC|CARGO_BUILD_RUSTC_WRAPPER|CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER)[[:space:]]*[:=]|build\.rustc|--config|RUSTC_BOOTSTRAP'
# The compiler keys of a cargo configuration file ([build] or dotted).
CONFIG_COMPILER_KEYS='^[[:space:]]*(build\.)?(rustc|rustc-wrapper|rustc-workspace-wrapper)[[:space:]]*='
# A command that compiles Rust or drives a tool that does.
INVOKES='(^|[^A-Za-z0-9_.-])(cargo|rustc|rustup|maturin)([[:space:]]|$)'
# A stable toolchain name: the channel, or a release number.
STABLE_NAME='^(stable|[0-9]+\.[0-9]+(\.[0-9]+)?)$'

failures=0
fail() { echo "::error::$ADV guard: $1"; failures=$((failures + 1)); }
ok() { echo "ok - $1"; }
TMP="${TMPDIR:-/tmp}/curve-guard.$$"
trap 'rm -f "$TMP.cfg" "$TMP.files"' EXIT
trap 'exit 1' INT TERM

# The file without its comment lines (first non-blank character '#').
code_of() { grep -v '^[[:space:]]*#' "$1"; }

# Is the advisory listed as an ignore entry (a quoted string on its own line)?
ignored_in() { grep -Eq "^[[:space:]]*\"$ADV\",?[[:space:]]*(#.*)?\$" "$1" 2>/dev/null; }

# Is $1 one of the newline-separated paths in $2?
listed_in() { printf '%s\n' "$2" | grep -Fxq -- "$1"; }

# ver_ge A B: release version A >= B (numeric major.minor.patch).
ver_ge() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    split(a, x, "."); split(b, y, ".")
    for (i = 1; i <= 3; i++) { if (x[i] + 0 > y[i] + 0) exit 0; if (x[i] + 0 < y[i] + 0) exit 1 }
    exit 0 }'
}

# Every toolchain a file selects on a command line, one per line: the word
# after `cargo +`, `rustc +`, `rustup toolchain install` / `rustup install`
# (each name up to the first option), `rustup run` and `--toolchain`.
cli_toolchains() {
  code_of "$1" | tr -d "\"'" | awk '{
    for (i = 1; i <= NF; i++) {
      w = $i; sub(/^[$(`]+/, "", w)
      if ((w == "cargo" || w == "rustc") && substr($(i + 1), 1, 1) == "+") print substr($(i + 1), 2)
      if (w == "rustup" && $(i + 1) == "toolchain" && $(i + 2) == "install") {
        for (j = i + 3; j <= NF && substr($j, 1, 1) != "-" && $j != "\\" && $j != "&&" && $j != ";"; j++) print $j
      }
      if (w == "rustup" && $(i + 1) == "install") {
        for (j = i + 2; j <= NF && substr($j, 1, 1) != "-" && $j != "\\" && $j != "&&" && $j != ";"; j++) print $j
      }
      if (w == "rustup" && $(i + 1) == "run") print $(i + 2)
      if ($i == "--toolchain") print $(i + 1)
      if (substr($i, 1, 12) == "--toolchain=") print substr($i, 13)
    }
  }'
}

# Every cargo configuration file cargo reads for a build in this tree:
# .cargo/config and .cargo/config.toml here and in each parent directory,
# then in CARGO_HOME (default $HOME/.cargo). One path per line.
cargo_config_files() {
  d="$ROOT"
  while :; do
    for f in "$d/.cargo/config" "$d/.cargo/config.toml"; do
      [ -f "$f" ] && printf '%s\n' "$f"
    done
    [ "$d" = / ] && break
    d="$(dirname "$d")"
  done
  h="${CARGO_HOME:-${HOME:-/nonexistent}/.cargo}"
  for f in "$h/config" "$h/config.toml"; do
    [ -f "$f" ] && printf '%s\n' "$f"
  done
}

[ -f "$LOCK" ] || { echo "::error::$ADV guard: $LOCK missing in $ROOT"; exit 1; }

# (1) the exception is listed (and deny.toml agrees, if present).
if ignored_in "$AUDIT"; then
  ok "$ADV is ignored in $AUDIT"
else
  fail "$ADV is not ignored in $AUDIT; if the exception was removed, delete this guard, its self-test and their CI steps"
fi
if [ -f "$DENY" ] && ! ignored_in "$DENY"; then
  fail "$DENY exists but does not list $ADV; keep it identical to $AUDIT"
fi

# (2) every copy is patched or the reviewed 4.1.3, and the reviewed copy exists.
copies="$(awk '
  function emit() { if (name == "curve25519-dalek") print version " " checksum }
  /^\[\[package\]\]$/ { emit(); name = ""; version = ""; checksum = ""; next }
  /^name = "/     { name = $0; sub(/^name = "/, "", name); sub(/"$/, "", name); next }
  /^version = "/  { version = $0; sub(/^version = "/, "", version); sub(/"$/, "", version); next }
  /^checksum = "/ { checksum = $0; sub(/^checksum = "/, "", checksum); sub(/"$/, "", checksum); next }
  END { emit() }
' "$LOCK")"
reviewed=0
for c in $(printf '%s\n' "$copies" | tr ' ' '@'); do
  v="${c%%@*}"; sum="${c#*@}"
  [ "$sum" = "$c" ] && sum=""
  if [ "$v" = "$REVIEWED_VERSION" ] && [ "$sum" = "$REVIEWED_CHECKSUM" ]; then
    reviewed=1
    ok "curve25519-dalek $v in $LOCK is the reviewed copy (checksum pinned)"
  elif printf '%s' "$v" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' && ver_ge "$v" 5.1.0; then
    ok "curve25519-dalek $v in $LOCK is patched (>= 5.1.0)"
  else
    fail "curve25519-dalek $v ($sum) in $LOCK is neither patched (>= 5.1.0) nor the reviewed $REVIEWED_VERSION ($REVIEWED_CHECKSUM); re-review $ADV"
  fi
done
if [ "$reviewed" = 0 ]; then
  fail "the reviewed curve25519-dalek $REVIEWED_VERSION has left $LOCK; remove the $ADV exception, this guard, its self-test and their CI steps"
fi

# (3) the stable channel, and a stable rustc on PATH.
channel="$(awk -F'"' '/^[[:space:]]*channel[[:space:]]*=/ {print $2; exit}' "$TOOLCHAIN_FILE" 2>/dev/null)"
if printf '%s' "$channel" | grep -Eq "$STABLE_NAME"; then
  ok "$TOOLCHAIN_FILE selects stable (\"$channel\")"
  if vv="$(rustc -vV 2>/dev/null)"; then
    release="$(printf '%s\n' "$vv" | sed -n 's/^release: //p')"
    first="$(printf '%s\n' "$vv" | head -n1)"
    if printf '%s' "$release" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' && ! printf '%s' "$first" | grep -Eq 'nightly|beta|dev'; then
      ok "rustc on PATH is a stable release ($first)"
    else
      fail "rustc on PATH is \"$first\" (release \"$release\"), not a stable release"
    fi
  else
    fail "cannot run rustc to confirm a stable toolchain"
  fi
else
  fail "$TOOLCHAIN_FILE channel is \"$channel\", not stable"
fi

# (4, 7) cargo compiles with that rustc, and nothing unlocks nightly-only code.
before=$failures
for var in RUSTC CARGO_BUILD_RUSTC RUSTC_WRAPPER CARGO_BUILD_RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER RUSTC_BOOTSTRAP; do
  val="$(printenv "$var" 2>/dev/null || true)"
  [ -z "$val" ] || fail "$var is set ($val); cargo would compile with it instead of the stable rustc checked above"
done
[ "$failures" = "$before" ] && ok "no RUSTC, CARGO_BUILD_RUSTC, rustc wrapper or RUSTC_BOOTSTRAP is set in this environment"

# (4, 5, 7) every cargo configuration file cargo reads for this tree.
configs="$(cargo_config_files)"
if [ -z "$configs" ]; then
  ok "no cargo configuration file applies to this tree"
fi
printf '%s\n' "$configs" | while IFS= read -r f; do
  [ -n "$f" ] || continue
  hits="$(code_of "$f" | grep -En "$CONFIG_COMPILER_KEYS" || true)"
  [ -z "$hits" ] || echo "::error::$ADV guard: $f sets the compiler cargo uses: $(printf '%s' "$hits" | head -n3 | tr '\n' ' ')"
  hits="$(code_of "$f" | grep -En "rustflags|$FLAG_TOKENS" || true)"
  [ -z "$hits" ] || echo "::error::$ADV guard: $f sets compiler flags: $(printf '%s' "$hits" | head -n3 | tr '\n' ' ')"
  hits="$(code_of "$f" | grep -En "RUSTC_BOOTSTRAP|nightly" || true)"
  [ -z "$hits" ] || echo "::error::$ADV guard: $f sets RUSTC_BOOTSTRAP or a nightly cfg: $(printf '%s' "$hits" | head -n3 | tr '\n' ' ')"
done > "$TMP.cfg"
n_cfg="$(grep -c '^::error::' "$TMP.cfg" || true)"
cat "$TMP.cfg"
failures=$((failures + n_cfg))
if [ -n "$configs" ] && [ "$n_cfg" = 0 ]; then
  ok "the cargo configuration files for this tree ($(printf '%s' "$configs" | tr '\n' ' ')) set no compiler, rustc wrapper, rustflags, backend cfg, target-cpu, target feature or RUSTC_BOOTSTRAP"
fi

# (5, 7) no backend, CPU, target-feature or nightly flag in any *RUSTFLAGS variable.
before=$failures
for var in RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_RUSTFLAGS $(env | sed -n 's/^\([A-Za-z0-9_]*RUSTFLAGS\)=.*/\1/p'); do
  val="$(printenv "$var" 2>/dev/null || true)"
  if printf '%s' "$val" | grep -Eq "$FLAG_TOKENS|nightly"; then
    fail "$var in this environment sets a backend cfg, target-cpu, target feature or nightly cfg: $val"
  fi
done
[ "$failures" = "$before" ] && ok "no RUSTFLAGS variable in this environment sets a backend cfg, target-cpu, target feature or nightly cfg"

# (4-8) the build paths: no compiler override, no flag override, stable toolchains only.
before=$failures
for f in $BUILD_PATHS; do
  if [ ! -f "$f" ]; then
    fail "build path $f is missing; re-review the list in this script"
    continue
  fi
  hits="$(code_of "$f" | grep -En -- "$COMPILER_TOKENS" || true)"
  [ -z "$hits" ] || fail "$f names a compiler override or RUSTC_BOOTSTRAP: $(printf '%s' "$hits" | head -n3 | tr '\n' ' ')"
  hits="$(code_of "$f" | grep -En "$FLAG_TOKENS" || true)"
  [ -z "$hits" ] || fail "$f sets a backend cfg, target-cpu or target feature: $(printf '%s' "$hits" | head -n3 | tr '\n' ' ')"
  hits="$(code_of "$f" | grep -En "$TOOLCHAIN_TOKENS" || true)"
  [ -z "$hits" ] || fail "$f names a non-stable toolchain: $(printf '%s' "$hits" | head -n3 | tr '\n' ' ')"
  for t in $(code_of "$f" | sed -n \
      -e 's/^[[:space:]]*toolchain:[[:space:]]*\([^[:space:]#]*\).*$/\1/p' \
      -e 's/.*--default-toolchain[[:space:]=]*\([^[:space:]]*\).*$/\1/p' | tr -d "\"'"); do
    printf '%s' "$t" | grep -Eq "$STABLE_NAME" || fail "$f installs toolchain \"$t\", not stable or a release number"
  done
  for t in $(cli_toolchains "$f"); do
    printf '%s' "$t" | grep -Eq "$STABLE_NAME" || fail "$f selects toolchain \"$t\" on a command line, not stable or a release number"
  done
done
[ "$failures" = "$before" ] && ok "the build paths name no compiler override or RUSTC_BOOTSTRAP, set no backend cfg, target-cpu or target feature, and select only stable toolchains"

# (9) the build-path list is complete.
before=$failures
for f in $NON_BUILD_PATHS; do
  if [ ! -f "$f" ]; then
    fail "non-build path $f is missing; re-review the list in this script"
  elif code_of "$f" | grep -Eq "$INVOKES"; then
    fail "$f is listed as compiling nothing but invokes cargo, rustc, rustup or maturin; move it to BUILD_PATHS"
  fi
done
for f in .github/workflows/*.yml .github/workflows/*.yaml; do
  [ -f "$f" ] || continue
  listed_in "$f" "$BUILD_PATHS" || listed_in "$f" "$NON_BUILD_PATHS" \
    || fail "workflow $f is not reviewed: list it in BUILD_PATHS (it compiles Rust) or NON_BUILD_PATHS (it does not)"
done
find . \( -name .git -o -name target -o -name node_modules -o -name '.venv*' -o -path ./upstream \) -prune -o -type f \
  \( -name '*.sh' -o -name '*.bash' -o -name Makefile -o -name makefile -o -name GNUmakefile -o -name '*.mk' \
     -o -name 'Dockerfile*' -o -name '*.Dockerfile' -o -name '*.dockerfile' -o -name 'Containerfile*' \
     -o -name justfile -o -name Justfile -o -name .justfile -o -name pyproject.toml \) -print > "$TMP.files"
while IFS= read -r f; do
  f="${f#./}"
  listed_in "$f" "$SELF_PATHS" && continue
  listed_in "$f" "$BUILD_PATHS" && continue
  if code_of "$f" | grep -Eq "$INVOKES"; then
    fail "$f invokes cargo, rustc, rustup or maturin but is not in BUILD_PATHS; review it and list it"
  fi
done < "$TMP.files"
[ "$failures" = "$before" ] && ok "every workflow is reviewed, and every script, Makefile, Dockerfile, justfile or pyproject.toml that invokes cargo, rustc, rustup or maturin is in BUILD_PATHS"

if [ "$failures" -ne 0 ]; then
  echo "$ADV guard: $failures check(s) failed"
  exit 1
fi
echo "$ADV guard: all checks passed"
