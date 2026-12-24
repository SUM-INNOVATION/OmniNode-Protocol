#!/usr/bin/env bash
# The #158 acceptance runner on a network-namespace topology (netns-lab.sh):
# every node a separate network namespace on one Linux machine, joined by
# veth pairs and a bridge with no uplink. Meant for a GitHub-hosted ubuntu
# runner (.github/workflows/hosted-netns-routing.yml), and runnable on any
# Linux machine with sudo, iproute2 and setpriv.
#
# Evidence class: "hosted netns topology". Separate kernel network stacks,
# real UDP/QUIC and IPv4 multicast through the kernel. NOT separate hosts:
# one kernel, one clock, a virtual path (no NIC, switch, cable or WAN).
# Every record says so.
#
# Usage:
#   hosted-netns.sh routing --omni-node PATH --out DIR [options]  #158 steps 1-4
#
# routing (scripts/acceptance/routing-controls.sh node|scan across namespaces):
#   --steps LIST         1,2,3,4       the runner doc's two-host procedure
#   --observe-secs N     30            how long each node watches
#
# Common: --prefix P (lab prefix, default omni), --user NAME (when run as root).
#
# Verdicts. routing step: PASS, FAIL, or INCONCLUSIVE (steps 2 and 3 when
# step 1's positive control did not pass). RESULT=PASS needs every requested
# step to PASS; the exit status is 0 only then.

set -euo pipefail

die() { echo "hosted-netns: $*" >&2; exit 2; }
usage() { sed -n '2,/^set -euo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'; }

MODE=${1:-}
[ -n "$MODE" ] || { usage; exit 2; }
shift
case "$MODE" in
  -h|--help|help) usage; exit 0 ;;
  routing) ;;
  *) die "unknown mode: $MODE (routing)" ;;
esac

OMNI_NODE=""; OUT=""; PREFIX=omni; RUN_USER=""; STEPS="1 2 3 4"; OBSERVE=30
while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || die "$1 needs a value"
  case "$1" in
    --omni-node) OMNI_NODE=$2 ;;
    --out) OUT=$2 ;;
    --prefix) PREFIX=$2 ;;
    --user) RUN_USER=$2 ;;
    --steps) STEPS=$(echo "$2" | tr ',' ' ') ;;
    --observe-secs) OBSERVE=$2 ;;
    *) die "unknown option: $1" ;;
  esac
  shift 2
done
case "$OBSERVE" in ''|*[!0-9]*) die "--observe-secs: not a non-negative integer" ;; esac

[ "$(uname -s)" = Linux ] || die "needs Linux (network namespaces)"
HERE=$(cd "$(dirname "$0")" && pwd)
# HOSTED_NETNS_LAB replaces netns-lab.sh, to test this script's own flow.
LAB=${HOSTED_NETNS_LAB:-$HERE/netns-lab.sh}
ROUTING_SH="$HERE/routing-controls.sh"
if [ "$(id -u)" = 0 ]; then
  SUDO=""
  [ -n "$RUN_USER" ] || die "as root, name the user the nodes run as with --user"
else
  SUDO="sudo"
  RUN_USER=$(id -un)
fi

[ -n "$OUT" ] || die "--out DIR is required"
[ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && die "--out $OUT exists and is not empty"
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)

lab() { $SUDO "$LAB" "$@" --prefix "$PREFIX"; }
lab_exec() { local node=$1; shift; $SUDO "$LAB" exec --prefix "$PREFIX" --node "$node" --user "$RUN_USER" -- "$@"; }

BG=""
cleanup() {
  for p in $BG; do kill -TERM "$p" 2>/dev/null || true; done
  lab down >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

wait_bounded() { # wait_bounded <pid> <secs>: its exit status, or 124 after killing it
  local pid=$1 limit=$2 start rc=0
  start=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    if [ $(( $(date +%s) - start )) -ge "$limit" ]; then
      kill -TERM "$pid" 2>/dev/null || true; sleep 2; kill -KILL "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      return 124
    fi
    sleep 0.5
  done
  wait "$pid" || rc=$?
  return $rc
}

wait_file() { # wait_file <path> <secs>
  local i=0
  while [ ! -s "$1" ]; do
    i=$((i + 1)); [ $i -le $(( $2 * 5 )) ] || return 1
    sleep 0.2
  done
}

STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
REPO=$(cd "$HERE/../.." && pwd)
{
  echo "mode=$MODE started_utc=$STARTED"
  echo "host=$(hostname 2>/dev/null || echo unknown) kernel=$(uname -srm)"
  echo "commit=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "worktree_changes=$(git -C "$REPO" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
  echo "runner=${GITHUB_ACTIONS:+GitHub Actions ${RUNNER_OS:-} ${RUNNER_ARCH:-} ${ImageOS:-} ${ImageVersion:-} run ${GITHUB_RUN_ID:-}/${GITHUB_RUN_ATTEMPT:-} job ${GITHUB_JOB:-}}"
} > "$OUT/run.env"
$SUDO "$LAB" probe > "$OUT/probe.txt" 2>&1 || true

RESULTS="$OUT/results.tsv"
: > "$RESULTS"
record() { # record <name> <verdict> <details>
  printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "${4:--}" >> "$RESULTS"
  printf '%-26s %-12s %s\n' "$1" "$2" "$3"
}

finish() { # finish <evidence class>
  local fails inconcl passes verdict
  fails=$(awk -F'\t' '$2=="FAIL"' "$RESULTS" | wc -l | tr -d ' ')
  inconcl=$(awk -F'\t' '$2=="INCONCLUSIVE"' "$RESULTS" | wc -l | tr -d ' ')
  passes=$(awk -F'\t' '$2=="PASS"' "$RESULTS" | wc -l | tr -d ' ')
  verdict=PASS
  { [ "$inconcl" != 0 ] || [ "$passes" = 0 ]; } && verdict=INCOMPLETE
  [ "$fails" != 0 ] && verdict=FAIL
  {
    cat "$OUT/run.env"
    echo "evidence_class=$1"
    sed 's/^/probe: /' "$OUT/probe.txt"
    awk -F'\t' '{printf "%-26s %-12s %s\n", $1, $2, $3}' "$RESULTS"
    echo "pass=$passes fail=$fails inconclusive=$inconcl"
    echo "ended_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "RESULT=$verdict ($1)"
  } > "$OUT/summary.txt"
  cat "$OUT/summary.txt"
  [ "$verdict" = PASS ]
}

TOPOLOGY="one Linux machine, one kernel; each node in its own network namespace; veth pairs to a Linux bridge in a separate namespace with no uplink"

# ── routing (#158) ───────────────────────────────────────────────────────────
[ -n "$OMNI_NODE" ] && [ -x "$OMNI_NODE" ] || die "--omni-node: the omni-node binary under test"
OMNI_NODE=$(cd "$(dirname "$OMNI_NODE")" && pwd)/$(basename "$OMNI_NODE")
EC="hosted netns topology ($TOPOLOGY); real IPv4 multicast between separate kernel network stacks on an isolated segment; NOT separate hosts"
IPC=""; IPD=""

strip() { sed 's/\x1b\[[0-9;]*m//g' "$1"; }
log_of() { echo "$1/$2/node/N.log"; }
peer_in() { { strip "$1" | grep -o 'local_peer_id=[1-9A-HJ-NP-Za-km-z]*' | head -1 | cut -d= -f2; } 2>/dev/null || true; }
port_in() { { strip "$1" | grep 'listening on address' | grep -o '/udp/[0-9]*/' | head -1 | tr -dc '0-9'; } 2>/dev/null || true; }
refusal_in() { # refusal_in <log> <source-regex> <address fragment>
  strip "$1" | grep 'address not in --outbound-allow, refused' | grep -E "source=\"?($2)\"?" | grep -qF -- "$3"
}
scan() { # scan <log> [peer...] > the routing runner's own reading of the log
  local log=$1; shift
  local args=()
  for p in "$@"; do args+=(--peer "$p"); done
  "$ROUTING_SH" scan --log "$log" "${args[@]+"${args[@]}"}"
}
field() { { grep "^$2" "$1" | head -1 | sed "s/^$2 *//"; } || true; }   # field <scan file> <label:>

# node_bg <dir> <name> <ns> [omni-node routing flags...]: one routing-controls.sh node in the background
node_bg() {
  local dir=$1 name=$2 ns=$3; shift 3
  lab_exec "$ns" "$ROUTING_SH" node --omni-node "$OMNI_NODE" --observe-secs "$OBSERVE" \
    --out "$dir/$name" -- "$@" > "$dir/$name.out" 2>&1 &
  BG="$BG $!"
  eval "PID_$name=$!"
}
node_ready() { # node_ready <log>: peer id and port logged (bounded 30 s)
  local i=0
  while [ -z "$(peer_in "$1" 2>/dev/null)" ] || [ -z "$(port_in "$1" 2>/dev/null)" ]; do
    i=$((i + 1)); [ $i -le 150 ] || return 1
    sleep 0.2
  done
}
node_wait() { local p; eval "p=\$PID_$1"; wait_bounded "$p" $(( OBSERVE + 90 )) || true; }

CHECKS=""
check() { local what=$1; shift; if "$@"; then CHECKS="$CHECKS ok:$what;"; return 0; fi; CHECKS="$CHECKS FAILED:$what;"; return 1; }
not() { ! "$@"; }
has() { grep -qF -- "$2" "$1"; }

fresh_lab() { # fresh_lab <dir>: sets IPC and IPD
  lab down >/dev/null 2>&1 || true
  lab up --nodes c,d --subnet 10.158.0 > "$1/lab-up.txt"
  IPC=$(lab ip --node c); IPD=$(lab ip --node d)
  lab describe > "$1/topology.txt" 2>&1 || true
}

STEP1=""; PC=""; PD=""
step_mdns() { # step_mdns <step> <on|off|refused>: C mDNS on, allows D; D per the step. Sets PC, PD.
  local d="$OUT/step$1"
  mkdir -p "$d"; fresh_lab "$d"
  node_bg "$d" C c --outbound-allow "$IPD"
  case "$2" in
    on) node_bg "$d" D d --outbound-allow "$IPC" ;;
    off) node_bg "$d" D d --mdns off --outbound-allow "$IPC" ;;
    refused) node_bg "$d" D d --outbound-allow 127.0.0.1 ;;
  esac
  node_wait C; node_wait D
  lab describe > "$d/topology-after.txt" 2>&1 || true
  local lc ld
  lc=$(log_of "$d" C); ld=$(log_of "$d" D); PC=$(peer_in "$lc"); PD=$(peer_in "$ld")
  [ -n "$PC" ] && [ -n "$PD" ] || echo "a node did not start: C=$PC D=$PD" >> "$d/notes.txt"
  scan "$lc" "${PD:-none}" > "$d/scan-C.txt" 2>&1 || true
  scan "$ld" "${PC:-none}" > "$d/scan-D.txt" 2>&1 || true
}

for st in $STEPS; do
  CHECKS=""; ok=1
  case "$st" in
    1)
      step_mdns 1 on; d="$OUT/step1"; pc=$PC; pd=$PD
      check "C started mDNS" has "$d/scan-C.txt" "mdns instances started: yes" || ok=0
      check "D started mDNS" has "$d/scan-D.txt" "mdns instances started: yes" || ok=0
      check "C discovered and connected D" has "$d/scan-C.txt" "peer $pd: connected=yes discovered=yes" || ok=0
      check "D discovered and connected C" has "$d/scan-D.txt" "peer $pc: connected=yes discovered=yes" || ok=0
      if [ $ok = 1 ]; then STEP1=PASS; record step1-mdns-on PASS "$CHECKS"; else STEP1=FAIL; record step1-mdns-on FAIL "$CHECKS"; fi
      ;;
    2)
      step_mdns 2 off; d="$OUT/step2"; pc=$PC; pd=$PD
      check "D's policy says mdns=off" has "$d/scan-D.txt" "mdns=off" || ok=0
      check "D started no mDNS" has "$d/scan-D.txt" "mdns instances started: no" || ok=0
      check "D discovered nothing" has "$d/scan-D.txt" "mdns discoveries: 0" || ok=0
      check "C did not discover D" has "$d/scan-C.txt" "peer $pd: connected=no discovered=no" || ok=0
      check "C started mDNS (it was listening)" has "$d/scan-C.txt" "mdns instances started: yes" || ok=0
      if [ $ok = 0 ]; then record step2-mdns-off FAIL "$CHECKS"
      elif [ "$STEP1" != PASS ]; then record step2-mdns-off INCONCLUSIVE "$CHECKS but step 1 (positive control) did not pass in this run"
      else record step2-mdns-off PASS "$CHECKS"; fi
      ;;
    3)
      step_mdns 3 refused; d="$OUT/step3"; pc=$PC; pd=$PD
      lc=$(log_of "$d" C); ld=$(log_of "$d" D)
      check "D refused C's address from mDNS (source=mdns)" refusal_in "$ld" mdns "/ip4/$IPC/" || ok=0
      check "D did not discover or connect C" has "$d/scan-D.txt" "peer $pc: connected=no discovered=no" || ok=0
      check "C discovered D (D still answers)" has "$d/scan-C.txt" "peer $pd: connected=no discovered=yes" || ok=0
      check "D refused C's inbound connection (source=inbound)" refusal_in "$ld" inbound "/ip4/$IPC/" || ok=0
      if [ $ok = 0 ]; then record step3-mdns-refused FAIL "$CHECKS"
      elif [ "$STEP1" != PASS ]; then record step3-mdns-refused INCONCLUSIVE "$CHECKS but step 1 (positive control) did not pass in this run"
      else record step3-mdns-refused PASS "$CHECKS"; fi
      ;;
    4)
      d="$OUT/step4"; mkdir -p "$d"; fresh_lab "$d"
      # dial-peer: B and C2 on c (plain); A on d allows only C2 and is given both.
      node_bg "$d" B c --mdns off
      node_bg "$d" C2 c --mdns off
      node_ready "$(log_of "$d" B)" && node_ready "$(log_of "$d" C2)" || { record step4-dial-peer FAIL "setup: B or C2 not ready"; continue; }
      pb=$(peer_in "$(log_of "$d" B)"); portb=$(port_in "$(log_of "$d" B)")
      pc2=$(peer_in "$(log_of "$d" C2)"); portc2=$(port_in "$(log_of "$d" C2)")
      node_bg "$d" A d --mdns off --outbound-allow "/ip4/$IPC/udp/$portc2/quic-v1" \
        --peer "/ip4/$IPC/udp/$portb/quic-v1/p2p/$pb" --peer "/ip4/$IPC/udp/$portc2/quic-v1/p2p/$pc2"
      # inbound: A2 on d allows nothing in the lab; B2 on c dials it.
      node_bg "$d" A2 d --mdns off --outbound-allow "/ip4/$IPC/udp/9/quic-v1"
      node_ready "$(log_of "$d" A2)" || { record step4-inbound FAIL "setup: A2 not ready"; continue; }
      pa2=$(peer_in "$(log_of "$d" A2)"); porta2=$(port_in "$(log_of "$d" A2)")
      node_bg "$d" B2 c --mdns off --peer "/ip4/$IPD/udp/$porta2/quic-v1/p2p/$pa2"
      for n in B C2 A A2 B2; do node_wait "$n"; done
      lab describe > "$d/topology-after.txt" 2>&1 || true
      la=$(log_of "$d" A); la2=$(log_of "$d" A2)
      scan "$la" "$pb" "$pc2" > "$d/scan-A.txt"; scan "$la2" > "$d/scan-A2.txt"
      scan "$(log_of "$d" B2)" "$pa2" > "$d/scan-B2.txt"
      check "A connected to C2" has "$d/scan-A.txt" "peer $pc2: connected=yes" || ok=0
      check "A never connected to B" has "$d/scan-A.txt" "peer $pb: connected=no" || ok=0
      check "B refused at admission (source=bootstrap)" refusal_in "$la" bootstrap "/udp/$portb/" || ok=0
      check "A's connections within {C2}" test "$(field "$d/scan-A.txt" "connected peers:" | tr -s ' ' '\n' | grep -v "^$pc2\$" | grep -c . || true)" = 0 || ok=0
      if [ $ok = 1 ]; then record step4-dial-peer PASS "$CHECKS"; else record step4-dial-peer FAIL "$CHECKS"; fi
      CHECKS=""; ok=1
      check "A2 refused B2's inbound connection (source=inbound)" refusal_in "$la2" inbound "/ip4/$IPC/" || ok=0
      check "A2 has no connection" test -z "$(field "$d/scan-A2.txt" "connected peers:" | tr -d ' ')" || ok=0
      if [ $ok = 1 ]; then record step4-inbound PASS "$CHECKS"; else record step4-inbound FAIL "$CHECKS"; fi
      ;;
    *) die "unknown step: $st" ;;
  esac
done
lab down >/dev/null 2>&1 || true
finish "$EC; observe ${OBSERVE}s per node"
