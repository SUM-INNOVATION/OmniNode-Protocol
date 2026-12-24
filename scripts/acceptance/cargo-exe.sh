#!/usr/bin/env bash
# Build with cargo and print the path of exactly one executable it produced,
# taken from cargo's machine-readable output (the `executable` field of the
# `compiler-artifact` message for the named target), never from its
# human-readable "Executable ..." line. That line is coloured when
# CARGO_TERM_COLOR=always, and its path depends on cargo's build-directory
# layout (target/debug/deps/... in older cargo,
# target/debug/build/<pkg>/<hash>/out/... in newer); the JSON field is neither.
#
# Usage:
#   cargo-exe.sh build --name NAME --kind KIND -- <cargo arguments...>
#       Runs `cargo <arguments> --message-format=json-render-diagnostics` in
#       the repository root and prints the one executable of target NAME with
#       kind KIND (test, bin, example, bench). cargo's own output is shown
#       only if something fails.
#   cargo-exe.sh pick --name NAME --kind KIND < cargo-json
#       The same choice, from cargo JSON messages on stdin.
#   cargo-exe.sh selftest
#       Checks `pick` against fixtures: both build-directory layouts, a
#       repeated (fresh) report, a same-named target of another kind, and
#       the refusals below.
#
# Refusals (exit 2): no matching executable; two or more different ones; a
# path JSON had to escape; a path that does not exist or is not executable.

set -euo pipefail

die() { echo "cargo-exe: $*" >&2; exit 2; }
usage() { sed -n '2,/^set -euo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'; }

CMD=${1:-}
[ -n "$CMD" ] || { usage; exit 2; }
shift
case "$CMD" in
  -h|--help|help) usage; exit 0 ;;
  build|pick|selftest) ;;
  *) die "unknown command: $CMD (build|pick|selftest)" ;;
esac

NAME=""; KIND=""; CARGO_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --) shift; CARGO_ARGS=("$@"); break ;;
  esac
  [ $# -ge 2 ] || die "$1 needs a value"
  case "$1" in
    --name) NAME=$2 ;;
    --kind) KIND=$2 ;;
    *) die "unknown option: $1" ;;
  esac
  shift 2
done

# pick_from <file> <name> <kind>: print the one executable, or fail with a reason.
pick_from() {
  local file=$1 name=$2 kind=$3 found n
  case "$name$kind" in *[!A-Za-z0-9_-]*|'') echo "bad target name or kind: '$name' '$kind'"; return 1 ;; esac
  # One JSON message per line. Keep the compiler-artifact messages for this
  # target name and kind that carry an executable (null for libraries).
  found=$(grep -F '"reason":"compiler-artifact"' "$file" \
            | grep -F "\"kind\":[\"$kind\"]" \
            | grep -F "\"name\":\"$name\"" \
            | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' \
            | sort -u || true)
  n=$(printf '%s' "$found" | grep -c . || true)
  if [ "$n" = 0 ]; then echo "no $kind executable named $name in cargo's output"; return 1; fi
  if [ "$n" != 1 ]; then echo "$n different $kind executables named $name: $(echo "$found" | tr '\n' ' ')"; return 1; fi
  case "$found" in *\\*) echo "executable path needed JSON escaping, not handled: $found"; return 1 ;; esac
  case "$found" in /*) ;; *) echo "executable path is not absolute: $found"; return 1 ;; esac
  [ -f "$found" ] || { echo "executable does not exist: $found"; return 1; }
  [ -x "$found" ] || { echo "not executable: $found"; return 1; }
  printf '%s\n' "$found"
}

TMP=$(mktemp -d "${TMPDIR:-/tmp}/cargo-exe.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

case "$CMD" in
  pick)
    [ -n "$NAME" ] && [ -n "$KIND" ] || die "pick needs --name and --kind"
    cat > "$TMP/json"
    out=$(pick_from "$TMP/json" "$NAME" "$KIND") || die "$out"
    printf '%s\n' "$out"
    ;;

  build)
    [ -n "$NAME" ] && [ -n "$KIND" ] || die "build needs --name and --kind"
    [ ${#CARGO_ARGS[@]} -gt 0 ] || die "build needs cargo arguments after --"
    REPO=$(cd "$(dirname "$0")/../.." && pwd)
    if ! (cd "$REPO" && cargo "${CARGO_ARGS[@]}" --message-format=json-render-diagnostics) \
         > "$TMP/json" 2> "$TMP/log"; then
      cat "$TMP/log" >&2
      die "cargo ${CARGO_ARGS[*]} failed"
    fi
    out=$(pick_from "$TMP/json" "$NAME" "$KIND") || { cat "$TMP/log" >&2; die "$out"; }
    printf '%s\n' "$out"
    ;;

  selftest)
    # Fixtures: cargo JSON messages as cargo prints them (one per line), with
    # executables made under a temporary directory in both layouts.
    old="$TMP/t/debug/deps/watch_network_jobs_exit_delivery-0123abcd"
    new="$TMP/t/debug/build/omni-contributor/0123abcd/out/watch_network_jobs_exit_delivery-0123abcd"
    other="$TMP/t/debug/deps/watch_network_jobs_exit_delivery-4567ef01"
    bin="$TMP/t/debug/watch_network_jobs_exit_delivery"
    for f in "$old" "$new" "$other" "$bin"; do mkdir -p "$(dirname "$f")"; : > "$f"; chmod +x "$f"; done
    plain="$TMP/t/debug/deps/watch_network_jobs_exit_delivery-noexec"; : > "$plain"
    pkg='"package_id":"path+file:///repo/crates/omni-contributor#omni-contributor@0.1.1","manifest_path":"/repo/crates/omni-contributor/Cargo.toml"'
    lib() { echo "{\"reason\":\"compiler-artifact\",$pkg,\"target\":{\"kind\":[\"lib\"],\"crate_types\":[\"lib\"],\"name\":\"omni_contributor\",\"src_path\":\"/repo/crates/omni-contributor/src/lib.rs\",\"edition\":\"2024\",\"doctest\":true,\"test\":true},\"profile\":{\"opt_level\":\"0\",\"test\":false},\"features\":[\"network\"],\"filenames\":[\"/x/libomni_contributor.rlib\"],\"executable\":null,\"fresh\":true}"; }
    art() { # art <kind> <executable path> [fresh]
      echo "{\"reason\":\"compiler-artifact\",$pkg,\"target\":{\"kind\":[\"$1\"],\"crate_types\":[\"bin\"],\"name\":\"watch_network_jobs_exit_delivery\",\"src_path\":\"/repo/crates/omni-contributor/tests/watch_network_jobs_exit_delivery.rs\",\"edition\":\"2024\",\"doctest\":false,\"test\":true},\"profile\":{\"opt_level\":\"0\",\"test\":true},\"features\":[\"network\"],\"filenames\":[\"$2\"],\"executable\":\"$2\",\"fresh\":${3:-false}}"
    }
    done_msg='{"reason":"build-finished","success":true}'
    fails=0
    expect() { # expect <case> <want: path|REFUSE> <fixture file>
      local got rc=0
      got=$(pick_from "$3" watch_network_jobs_exit_delivery test 2>&1) || rc=$?
      if [ "$2" = REFUSE ]; then
        if [ $rc = 0 ]; then echo "FAIL $1: accepted $got"; fails=$((fails + 1)); else echo "ok   $1: refused ($got)"; fi
      elif [ $rc = 0 ] && [ "$got" = "$2" ]; then echo "ok   $1"
      else echo "FAIL $1: wanted $2, got (rc=$rc) $got"; fails=$((fails + 1)); fi
    }
    { lib; art test "$old"; echo "$done_msg"; } > "$TMP/f1"; expect "deps layout (target/debug/deps/...)" "$old" "$TMP/f1"
    { lib; art test "$new"; echo "$done_msg"; } > "$TMP/f2"; expect "build-dir layout (target/debug/build/<pkg>/<hash>/out/...)" "$new" "$TMP/f2"
    { art test "$new"; art test "$new" true; echo "$done_msg"; } > "$TMP/f3"; expect "the same executable reported twice" "$new" "$TMP/f3"
    { art bin "$bin"; art test "$old"; } > "$TMP/f4"; expect "a same-named bin target is not the test" "$old" "$TMP/f4"
    { lib; echo "$done_msg"; } > "$TMP/f5"; expect "no executable" REFUSE "$TMP/f5"
    { art test "$old"; art test "$other"; } > "$TMP/f6"; expect "two different executables" REFUSE "$TMP/f6"
    { art test "$old"; art test "$new"; } > "$TMP/f7"; expect "one per layout, still two" REFUSE "$TMP/f7"
    { art test "$TMP/t/debug/deps/missing-0000"; } > "$TMP/f8"; expect "a path that does not exist" REFUSE "$TMP/f8"
    { art test "$plain"; } > "$TMP/f9"; expect "a file that is not executable" REFUSE "$TMP/f9"
    { art test 'C:\\t\\x.exe'; } > "$TMP/f10"; expect "a path JSON had to escape" REFUSE "$TMP/f10"
    { art test "t/debug/deps/watch_network_jobs_exit_delivery-0123abcd"; } > "$TMP/f11"; expect "a relative path" REFUSE "$TMP/f11"
    # The human-readable line, coloured as under CARGO_TERM_COLOR=always, is not JSON and is ignored.
    printf '\033[1m\033[92m  Executable\033[0m tests/watch_network_jobs_exit_delivery.rs (%s)\n' "$new" > "$TMP/f12"
    expect "only cargo's human-readable line" REFUSE "$TMP/f12"
    { printf '\033[1m\033[92m  Executable\033[0m tests/x.rs (%s)\n' "$other"; art test "$new"; } > "$TMP/f13"
    expect "JSON beside a coloured human line" "$new" "$TMP/f13"
    if [ $fails = 0 ]; then echo "selftest: PASS (13 cases)"; else echo "selftest: FAIL ($fails of 13)"; exit 1; fi
    ;;
esac
