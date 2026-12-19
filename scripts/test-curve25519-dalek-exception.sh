#!/bin/sh
# Self-test for scripts/check-curve25519-dalek-exception.sh: the guard must pass
# on this tree and fail, for the stated reason, on each premise of the
# RUSTSEC-2026-0620 exception broken in a copy. No network; needs awk, find,
# grep, sed, rustc (stable) and mktemp. Each case runs with an empty
# CARGO_HOME, so the result does not depend on the cargo configuration of the
# machine. GUARD_SH selects the shell that runs the guard (default: sh).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
GUARD="$HERE/scripts/check-curve25519-dalek-exception.sh"
GUARD_SH="${GUARD_SH:-sh}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/curve-guard-test.XXXXXX")" || exit 1
WORK="$(cd "$WORK" && pwd)"
trap 'rm -rf "$WORK"' EXIT
trap 'exit 1' INT TERM

# The paths the guard reviews, read from the guard itself so the two cannot
# drift apart.
paths_of() {
  awk -v v="$1" '
    $0 ~ "^" v "=\"" { on = 1; sub("^" v "=\"", "") }
    on { line = $0; done = sub(/"$/, "", line); if (line != "") print line; if (done) exit }
  ' "$GUARD"
}
FILES="Cargo.lock
rust-toolchain.toml
.cargo/audit.toml
$(paths_of BUILD_PATHS)
$(paths_of NON_BUILD_PATHS)"
failures=0
n=0

# A fresh copy of the files the guard reads, an empty CARGO_HOME, and no cargo
# configuration in the copy's parent directory.
fresh() {
  rm -rf "${WORK:?}/t" "${WORK:?}/home" "${WORK:?}/.cargo"; mkdir -p "$WORK/t" "$WORK/home"
  for f in $FILES; do
    mkdir -p "$WORK/t/$(dirname "$f")"
    cp "$HERE/$f" "$WORK/t/$f"
  done
}

# In-place edit with sed, portable across GNU, BSD and BusyBox sed.
edit() { f="$WORK/t/$1"; shift; sed "$@" "$f" > "$f.new" && mv "$f.new" "$f"; }

# after <file> <prefix> <line>: insert <line> after every line that starts
# with the literal <prefix> (passed through the environment, so awk applies
# no escape processing).
after() {
  f="$WORK/t/$1"
  PRE="$2" ADD="$3" awk '{ print } index($0, ENVIRON["PRE"]) == 1 { print ENVIRON["ADD"] }' "$f" > "$f.new" && mv "$f.new" "$f"
}

# expect pass|fail "<case>" "<text the guard must print>" [VAR=value ...]:
# run the guard on the copy; a failing case must fail for the stated reason.
expect() {
  want="$1"; name="$2"; why="$3"; shift 3
  n=$((n + 1))
  # shellcheck disable=SC2086 # GUARD_SH may carry options, e.g. "bash --posix"
  if env CARGO_HOME="$WORK/home" "$@" CURVE_GUARD_ROOT="$WORK/t" $GUARD_SH "$GUARD" > "$WORK/out" 2>&1; then got=pass; else got=fail; fi
  if [ "$got" = "$want" ] && grep -Fq -- "$why" "$WORK/out"; then
    echo "ok $n - $name ($got)"
  else
    echo "not ok $n - $name: expected $want with \"$why\", got $got"; sed 's/^/    /' "$WORK/out"
    failures=$((failures + 1))
  fi
}

[ -n "$(paths_of BUILD_PATHS)" ] || { echo "cannot read BUILD_PATHS from $GUARD"; exit 1; }

# --- The cases of SNIP's guard, adapted to this repository. ---

fresh
expect pass "this tree as it is" "guard: all checks passed"

fresh; edit .cargo/audit.toml -e '/"RUSTSEC-2026-0620"/d'
expect fail "the exception is removed from .cargo/audit.toml" "is not ignored in .cargo/audit.toml"

fresh; printf '[advisories]\nignore = []\n' > "$WORK/t/deny.toml"
expect fail "a deny.toml that does not list the exception" "deny.toml exists but does not list"

fresh; edit Cargo.lock -e 's/97fb8b7c4503de7d6ae7b42ab72a5a59857b4c937ec27a3d4539dba95b5ab2be/0000000000000000000000000000000000000000000000000000000000000000/'
expect fail "the 4.1.3 copy has another checksum" "curve25519-dalek 4.1.3 (0000000000000000"

fresh; edit Cargo.lock -e '/^name = "curve25519-dalek"$/{n;s/^version = "5\.1\.0"$/version = "5.0.0"/;}'
expect fail "the libp2p copy is 5.0.0 (unpatched, not reviewed)" "curve25519-dalek 5.0.0 ("

fresh; edit Cargo.lock -e '/^name = "curve25519-dalek"$/{n;s/^version = "4\.1\.3"$/version = "5.1.1"/;}'
expect fail "no reviewed 4.1.3 copy is left" "has left Cargo.lock"

fresh; edit rust-toolchain.toml -e 's/^channel *= *"stable"/channel    = "nightly"/'
expect fail "rust-toolchain.toml selects nightly" "channel is \"nightly\", not stable"

fresh; edit .github/workflows/release.yml -e 's/cargo build --release --locked/cargo +nightly build --release --locked/'
expect fail "release.yml builds with cargo +nightly" "release.yml selects toolchain \"nightly\" on a command line"

fresh; edit .github/workflows/ci.yml -e 's/rustup toolchain install 1\.88\.0/rustup toolchain install beta/'
expect fail "the msrv job installs beta" "ci.yml selects toolchain \"beta\" on a command line"

fresh; mkdir -p "$WORK/t/.cargo"; printf '[build]\nrustflags = ["-C", "target-cpu=native"]\n' > "$WORK/t/.cargo/config.toml"
expect fail ".cargo/config.toml sets target-cpu=native" ".cargo/config.toml sets compiler flags"

fresh
expect fail "RUSTFLAGS sets an AVX-512 target feature" "RUSTFLAGS in this environment sets" RUSTFLAGS="-C target-feature=+avx512ifma,+avx512vl"

fresh
expect fail "a target-specific RUSTFLAGS sets target-cpu" "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS in this environment sets" CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-cpu=native"

# The compiler cargo uses: overrides through the environment and configuration.
fresh
expect fail "RUSTC names another compiler" "RUSTC is set (/opt/other/bin/rustc)" RUSTC=/opt/other/bin/rustc

fresh
expect fail "CARGO_BUILD_RUSTC names another compiler" "CARGO_BUILD_RUSTC is set" CARGO_BUILD_RUSTC=/opt/other/bin/rustc

fresh
expect fail "RUSTC_WRAPPER wraps the compiler" "RUSTC_WRAPPER is set" RUSTC_WRAPPER=/opt/other/bin/wrapper

fresh; mkdir -p "$WORK/t/.cargo"; printf '[build]\nrustc = "/opt/other/bin/rustc"\n' > "$WORK/t/.cargo/config.toml"
expect fail "the tree's .cargo/config.toml sets build.rustc" "t/.cargo/config.toml sets the compiler cargo uses"

fresh; mkdir -p "$WORK/.cargo"; printf 'build.rustc = "/opt/other/bin/rustc"\n' > "$WORK/.cargo/config.toml"
expect fail "a parent directory's .cargo/config.toml sets build.rustc" "$WORK/.cargo/config.toml sets the compiler cargo uses"

fresh; printf '[build]\nrustc-wrapper = "/opt/other/bin/wrapper"\n' > "$WORK/home/config.toml"
expect fail "CARGO_HOME/config.toml sets a rustc wrapper" "home/config.toml sets the compiler cargo uses"

fresh; after .github/workflows/release.yml '      FEATURES: ' '      RUSTC: /opt/other/bin/rustc'
expect fail "the release build matrix sets RUSTC" "release.yml names a compiler override"

fresh; rm "$WORK/t/.github/workflows/release.yml"
expect fail "a build path is missing" "build path .github/workflows/release.yml is missing"

# --- OmniNode: the chain features, the release lanes and the build-path list. ---

fresh; after .github/workflows/ci.yml '      - name: cargo build -p omni-node --features submit' '        env: { RUSTFLAGS: "-C target-cpu=native" }'
expect fail "the submit job sets a feature-specific RUSTFLAGS" "ci.yml sets a backend cfg, target-cpu or target feature"

fresh; after .github/workflows/ci.yml '      - name: cargo build -p omni-node --features settlement-dispute' '        env: { RUSTFLAGS: "--cfg curve25519_dalek_backend=simd" }'
expect fail "the settlement-dispute job selects a dalek backend" "ci.yml sets a backend cfg, target-cpu or target feature"

fresh; edit .github/workflows/ci.yml -e 's/run: cargo build -p omni-node --features settlement-submit/run: cargo +custom-avx build -p omni-node --features settlement-submit/'
expect fail "the settlement-submit job builds with a custom toolchain" "ci.yml selects toolchain \"custom-avx\" on a command line"

fresh; edit .github/workflows/release.yml -e 's/cargo build --release --locked/cargo +1.90.0-beta.3 build --release --locked/'
expect fail "the release build uses a pre-release toolchain override" "release.yml names a non-stable toolchain"

fresh; after .github/workflows/release.yml '      FEATURES: ' '      RUSTUP_TOOLCHAIN: nightly-2026-12-01'
expect fail "the release build matrix sets RUSTUP_TOOLCHAIN" "release.yml names a non-stable toolchain"

fresh; after .github/workflows/release.yml '      FEATURES: ' '      RUSTC_BOOTSTRAP: "1"'
expect fail "the release build matrix sets RUSTC_BOOTSTRAP" "release.yml names a compiler override or RUSTC_BOOTSTRAP"

fresh; edit .github/workflows/r0-zkvm-bench.yml -e 's/rustup run 1\.87\.0/rustup run dev-local/'
expect fail "a workflow runs rustup run with a custom toolchain" "r0-zkvm-bench.yml selects toolchain \"dev-local\" on a command line"

fresh
expect fail "RUSTC_BOOTSTRAP is set in the environment" "RUSTC_BOOTSTRAP is set" RUSTC_BOOTSTRAP=1

fresh
expect fail "RUSTFLAGS passes a nightly cfg" "RUSTFLAGS in this environment sets" RUSTFLAGS="--cfg nightly"

fresh
expect fail "the aarch64 release lane's RUSTFLAGS selects a dalek backend" "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS in this environment sets" CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS='--cfg curve25519_dalek_backend="simd"'

fresh; printf '[env]\nRUSTC_BOOTSTRAP = "1"\n' > "$WORK/home/config.toml"
expect fail "CARGO_HOME/config.toml sets RUSTC_BOOTSTRAP through [env]" "home/config.toml sets RUSTC_BOOTSTRAP or a nightly cfg"

fresh; after pyproject.toml '[tool.maturin]' 'rustc-args = ["-C", "target-cpu=native"]'
expect fail "maturin (pyproject.toml) passes target-cpu to rustc" "pyproject.toml sets a backend cfg, target-cpu or target feature"

fresh; after pyproject.toml '[tool.maturin]' 'config = ["build.rustc=\"/opt/other/bin/rustc\""]'
expect fail "maturin (pyproject.toml) sets build.rustc" "pyproject.toml names a compiler override"

fresh; printf 'name: bench\non: push\njobs:\n  b:\n    runs-on: ubuntu-latest\n    steps:\n      - run: cargo bench -p omni-node --features submit\n' > "$WORK/t/.github/workflows/bench.yml"
expect fail "a new workflow that compiles is not reviewed" "workflow .github/workflows/bench.yml is not reviewed"

fresh; printf '#!/bin/sh\ncargo build --release -p omni-node --features submit\n' > "$WORK/t/scripts/build-release.sh"
expect fail "a new script that runs cargo is not in BUILD_PATHS" "scripts/build-release.sh invokes cargo, rustc, rustup or maturin but is not in BUILD_PATHS"

fresh; printf 'FROM rust:1\nRUN cargo build --release -p omni-node --features submit\n' > "$WORK/t/Dockerfile"
expect fail "a Dockerfile that builds is not in BUILD_PATHS" "Dockerfile invokes cargo, rustc, rustup or maturin but is not in BUILD_PATHS"

fresh; printf '      - run: cargo build --release -p omni-node\n' >> "$WORK/t/.github/workflows/verify-release.yml"
expect fail "verify-release.yml starts compiling" "verify-release.yml is listed as compiling nothing but invokes"

fresh; awk '
  /^name = "curve25519-dalek"$/ { c = 1 }
  c && /^version = "4\.1\.3"$/ { v = 1 }
  c && v && /^source = / { print "source = \"git+https://example.invalid/curve25519-dalek?rev=0#0\""; next }
  c && v && /^checksum = / { c = 0; v = 0; next }
  /^\[\[package\]\]$/ { c = 0; v = 0 }
  { print }
' "$WORK/t/Cargo.lock" > "$WORK/t/Cargo.lock.new" && mv "$WORK/t/Cargo.lock.new" "$WORK/t/Cargo.lock"
expect fail "4.1.3 comes from a git source (a [patch]) without the reviewed checksum" "curve25519-dalek 4.1.3 () in Cargo.lock is neither"

# --- Fail closed: a check whose command crashes must fail the guard. ---

# A grep that dies of SIGSEGV whenever its arguments include the backend/CPU
# flag tokens, as a forked child of macOS /bin/dash has been seen to do. On
# this clean tree the guard must fail, not read the crash as "no match".
REAL_GREP="$(command -v grep)"
fresh; mkdir -p "$WORK/shim"
printf '#!/bin/sh\ncase "$*" in *target-cpu*) kill -SEGV $$ ;; esac\nexec "%s" "$@"\n' "$REAL_GREP" > "$WORK/shim/grep"
chmod +x "$WORK/shim/grep"
expect fail "a flag check's grep crashes (fault injected)" "grep failed (status" PATH="$WORK/shim:$PATH"

if [ "$failures" -ne 0 ]; then
  echo "curve25519-dalek exception guard self-test: $failures of $n case(s) failed"
  exit 1
fi
echo "curve25519-dalek exception guard self-test: all $n cases passed"
