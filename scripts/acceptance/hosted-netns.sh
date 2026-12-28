#!/usr/bin/env bash
# The #150 and #158 acceptance runners on a network-namespace topology
# (netns-lab.sh): every node a separate network namespace on one Linux
# machine, joined by veth pairs and a bridge with no uplink. Meant for
# GitHub-hosted ubuntu runners (.github/workflows/hosted-netns-acceptance.yml
# runs delivery, hosted-netns-routing.yml runs routing), and runnable on any
# Linux machine with sudo, iproute2 and setpriv.
#
# Evidence class: "hosted netns topology". Separate kernel network stacks,
# real UDP/QUIC and IPv4 multicast through the kernel, OS shaping with tc
# netem. NOT separate hosts: one kernel, one clock, a virtual path (no NIC,
# switch, cable or WAN). Every record says so.
#
# Usage:
#   hosted-netns.sh delivery --test-bin PATH --out DIR [options]   #150 matrix rows
#   hosted-netns.sh routing  --omni-node PATH --out DIR [options]  #158 steps 1-4
#
# delivery (scripts/acceptance/result-delivery.sh watcher|contributor across namespaces):
#   --rows LIST          1,2,3,3x,4    1 no shaping; 2 delay; 3 delay + loss, once per
#                                      --loss-levels value; 3x as 3 at the longer drain
#                                      (--long-drain-ms), once per --long-drain-loss-levels
#                                      value; 4 two watchers, no shaping
#   --runs N             20            runs per session
#   --propagation-wait-ms N  200       the drain under test; every row also runs
#                                      --propagation-wait-ms 0 control sessions
#   --control-sessions N 5             at most N control sessions of --runs runs per
#                                      row, stopping at the first that loses a run
#   --delay-ms N         150           tc netem delay on every node's egress (one way)
#   --jitter-ms N        20            tc netem jitter (+/-)
#   --loss-levels LIST   1,5           row 3 loss percentages, each direction
#   --long-drain-ms N    1000          row 3x drain (--propagation-wait-ms)
#   --long-drain-loss-levels LIST 5    row 3x loss percentages
#   --exit-status MODE   verdict       verdict: exit 0 only if RESULT=PASS.
#                                      adopted-limit: exit 0 only if every row PASSes,
#                                      or is the adopted 200 ms limit (a --recorded-limit
#                                      row FAILing by delivery loss alone), or is a
#                                      non-blocking INCONCLUSIVE (its measured drain
#                                      session passed in full and its no-drain controls
#                                      lost nothing; reported, and not counted toward
#                                      #150). Any other FAIL, INCONCLUSIVE, setup
#                                      failure, VOID, SKIPPED, invalid control, missing
#                                      evidence or statistics exits 1. Verdicts and
#                                      statistics are unchanged.
#   --recorded-limit LIST row3-loss5   rows whose delivery loss is a recorded, measured
#                                      limit: still FAIL, labelled as such, and named
#                                      in the summary's OVERALL line
#   --session LABEL      s1            recorded with every session (e.g. the CI job)
#   --no-netem                         rows 2 and 3 are SKIPPED (no sch_netem here)
#
# routing (scripts/acceptance/routing-controls.sh node|scan across namespaces):
#   --steps LIST         1,2,3,4       the runner doc's two-host procedure
#   --observe-secs N     30            how long each node watches
#
# Common: --prefix P (lab prefix, default omni), --user NAME (when run as root).
#
# Verdicts. delivery row: PASS when the drain session passes at every watcher
# (and on the contributor side) AND its drain-0 control lost at least one run;
# INCONCLUSIVE when no control session lost one (the setup did not show a
# loss); FAIL otherwise; SKIPPED without netem. A FAIL says whether runs were
# lost (delivery) or never reached the watcher (a contributor past its
# deadline: a setup failure, which the runner also counts as FAIL). RESULT
# covers every row; the OVERALL line names any recorded-limit row that
# failed by delivery loss alone instead of hiding it. Every session ends with
# delivery statistics (delivery-stats.py: sample counts, delivery rate,
# 95 % Wilson interval, drain and latency figures). routing step: PASS, FAIL, or
# INCONCLUSIVE (steps 2 and 3 when step 1's positive control did not pass).
# RESULT=PASS needs every requested row or step to PASS; the exit status is 0
# only then.

set -euo pipefail

die() { echo "hosted-netns: $*" >&2; exit 2; }
usage() { sed -n '2,/^set -euo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'; }

MODE=${1:-}
[ -n "$MODE" ] || { usage; exit 2; }
shift
case "$MODE" in
  -h|--help|help) usage; exit 0 ;;
  delivery|routing) ;;
  *) die "unknown mode: $MODE (delivery|routing)" ;;
esac

TEST_BIN=""; OMNI_NODE=""; OUT=""; PREFIX=omni; RUN_USER=""
ROWS="1 2 3 3x 4"; RUNS=20; PWAIT=200; DELAY_MS=150; JITTER_MS=20; LOSS_LEVELS="1 5"
LONG_DRAIN_MS=1000; LONG_LOSS_LEVELS="5"; RECORDED_LIMIT="row3-loss5"; EXIT_STATUS=verdict
SESSION=s1; NETEM=1; STEPS="1 2 3 4"; OBSERVE=30; CONTROL_SESSIONS=5
while [ $# -gt 0 ]; do
  case "$1" in
    --no-netem) NETEM=0; shift; continue ;;
  esac
  [ $# -ge 2 ] || die "$1 needs a value"
  case "$1" in
    --test-bin) TEST_BIN=$2 ;;
    --omni-node) OMNI_NODE=$2 ;;
    --out) OUT=$2 ;;
    --prefix) PREFIX=$2 ;;
    --user) RUN_USER=$2 ;;
    --rows) ROWS=$(echo "$2" | tr ',' ' ') ;;
    --runs) RUNS=$2 ;;
    --propagation-wait-ms) PWAIT=$2 ;;
    --delay-ms) DELAY_MS=$2 ;;
    --jitter-ms) JITTER_MS=$2 ;;
    --loss-levels) LOSS_LEVELS=$(echo "$2" | tr ',' ' ') ;;
    --session) SESSION=$2 ;;
    --steps) STEPS=$(echo "$2" | tr ',' ' ') ;;
    --observe-secs) OBSERVE=$2 ;;
    --control-sessions) CONTROL_SESSIONS=$2 ;;
    --long-drain-ms) LONG_DRAIN_MS=$2 ;;
    --long-drain-loss-levels) LONG_LOSS_LEVELS=$(echo "$2" | tr ',' ' ') ;;
    --recorded-limit) RECORDED_LIMIT=$(echo "$2" | tr ',' ' ') ;;
    --exit-status) EXIT_STATUS=$2 ;;
    *) die "unknown option: $1" ;;
  esac
  shift 2
done
for n in "$RUNS" "$PWAIT" "$DELAY_MS" "$JITTER_MS" "$OBSERVE" "$CONTROL_SESSIONS" "$LONG_DRAIN_MS"; do
  case "$n" in ''|*[!0-9]*) die "not a non-negative integer: '$n'" ;; esac
done
[ "$CONTROL_SESSIONS" -ge 1 ] || die "--control-sessions must be at least 1"
case "$EXIT_STATUS" in verdict|adopted-limit) ;; *) die "--exit-status: verdict or adopted-limit" ;; esac
case "$SESSION" in ''|*[!A-Za-z0-9._-]*) die "--session: letters, digits, . _ - only" ;; esac
for x in $LOSS_LEVELS $LONG_LOSS_LEVELS; do case "$x" in *[!0-9.]*) die "loss levels: numbers only: '$x'" ;; esac; done
for x in $RECORDED_LIMIT; do case "$x" in *[!a-z0-9-]*) die "--recorded-limit: row names only: '$x'" ;; esac; done

[ "$(uname -s)" = Linux ] || die "needs Linux (network namespaces)"
HERE=$(cd "$(dirname "$0")" && pwd)
# HOSTED_NETNS_LAB replaces netns-lab.sh, to test this script's own flow.
LAB=${HOSTED_NETNS_LAB:-$HERE/netns-lab.sh}
DELIVERY_SH="$HERE/result-delivery.sh"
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
  echo "mode=$MODE session=$SESSION started_utc=$STARTED"
  echo "host=$(hostname 2>/dev/null || echo unknown) kernel=$(uname -srm)"
  echo "commit=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "worktree_changes=$(git -C "$REPO" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
  echo "runner=${GITHUB_ACTIONS:+GitHub Actions ${RUNNER_OS:-} ${RUNNER_ARCH:-} ${ImageOS:-} ${ImageVersion:-} run ${GITHUB_RUN_ID:-}/${GITHUB_RUN_ATTEMPT:-} job ${GITHUB_JOB:-}}"
} > "$OUT/run.env"
$SUDO "$LAB" probe > "$OUT/probe.txt" 2>&1 || true

RESULTS="$OUT/results.tsv"
: > "$RESULTS"
record() { # record <name> <verdict> <details> [failure class: delivery|setup|delivery+setup|void]
  printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "${4:--}" >> "$RESULTS"
  printf '%-26s %-12s %s\n' "$1" "$2" "$3"
}

# OVERALL: every row's verdict stands; a recorded-limit row that failed by
# delivery loss alone is named, not hidden and not counted as a pass.
overall_line() {
  local others limit_fails
  others=$(awk -F'\t' -v lim=" $RECORDED_LIMIT " 'index(lim, " " $1 " ") == 0 {print $2}' "$RESULTS" | sort | uniq -c | awk '{printf "%s=%s ", $2, $1}')
  limit_fails=$(awk -F'\t' -v lim=" $RECORDED_LIMIT " 'index(lim, " " $1 " ") > 0 && $2 == "FAIL" {printf "%s (FAIL: %s) ", $1, ($4 == "delivery" ? "DELIVERY LOSS, recorded measured limit" : $4)}' "$RESULTS")
  echo "OVERALL: rows other than the recorded limit: ${others:-none}${limit_fails:+; recorded limit: $limit_fails}"
}

# session_facts <session dir>: what one session's own records say, as
# "expected seen lost process_failures deadline_overruns void complete":
# runs expected and seen, and runs lost, summed over the watchers (their
# verdict lines); the contributor's failed processes and deadline overruns;
# whether any summary says VOID; and whether every record is there.
session_facts() {
  local d=$1 e=0 s=0 l=0 p="" q="" v=0 ok=1 w line n=0
  for w in "$d"/watcher-*; do
    [ -d "$w" ] || continue
    n=$((n + 1))
    line=$(grep -ho 'delivery-runner verdict=[A-Z]* delivered=[0-9]*/[0-9]* lost=[0-9]* .*runs_seen=[0-9]*' "$w/watcher.log" 2>/dev/null | tail -1 || true)
    if [ -z "$line" ]; then ok=0; continue; fi
    e=$((e + $(echo "$line" | sed 's/.*delivered=[0-9]*\/\([0-9]*\).*/\1/')))
    s=$((s + $(echo "$line" | sed 's/.*runs_seen=\([0-9]*\).*/\1/')))
    l=$((l + $(echo "$line" | sed 's/.* lost=\([0-9]*\).*/\1/')))
    if grep -qs '^RESULT=VOID' "$w/summary.txt"; then v=1; fi
  done
  [ "$n" -gt 0 ] || ok=0
  if [ -s "$d/contributor/summary.txt" ]; then
    p=$(sed -n 's/.*processes_failed=\([0-9]*\).*/\1/p' "$d/contributor/summary.txt" | tail -1)
    q=$(sed -n 's/.*deadline_exceeded=\([0-9]*\).*/\1/p' "$d/contributor/summary.txt" | tail -1)
    if grep -qs '^RESULT=VOID' "$d/contributor/summary.txt"; then v=1; fi
  else
    ok=0
  fi
  [ -n "$p" ] && [ -n "$q" ] || ok=0
  echo "$e $s $l ${p:-0} ${q:-0} $v $ok"
}

# row_gate <row> <verdict> <class> <exempt: 1|0>: how the row counts for the
# job under the maintainers' rule (2026-12-24, scoped the same day). Prints
# "ok", "limit", "nonblocking" or "bad <reason>", from the row's own session
# records under $OUT/<row>.
row_gate() {
  local row=$1 verdict=$2 class=$3 exempt=$4 d="$OUT/$1" f ce=0 cs=0 cl=0 cp=0 cq=0 cv=0 cok=1 nc=0
  local me ms ml mp mq mv mok nm=0 c x
  [ "$verdict" != SKIPPED ] || { echo "bad SKIPPED"; return; }
  for x in "$d"/drain-*; do [ -d "$x" ] && nm=$((nm + 1)) && f=$x; done
  [ "$nm" = 1 ] || { echo "bad missing evidence ($nm drain sessions)"; return; }
  read -r me ms ml mp mq mv mok <<EOF
$(session_facts "$f")
EOF
  for c in "$d"/control-0 "$d"/control-0-*; do
    [ -d "$c" ] || continue
    nc=$((nc + 1))
    read -r e s l p q v ok <<EOF
$(session_facts "$c")
EOF
    ce=$((ce + e)); cs=$((cs + s)); cl=$((cl + l)); cp=$((cp + p)); cq=$((cq + q))
    [ "$v" = 0 ] || cv=1
    [ "$ok" = 1 ] || cok=0
  done
  [ "$mok" = 1 ] || { echo "bad missing evidence (drain session records)"; return; }
  if [ "$nc" = 0 ] || [ "$cok" = 0 ]; then echo "bad invalid control (no complete control session)"; return; fi
  if [ "$cs" -lt "$ce" ] || [ "$cp" != 0 ] || [ "$cq" != 0 ] || [ "$cv" = 1 ]; then
    echo "bad invalid control (runs seen $cs/$ce, process failures $cp, deadline overruns $cq, void $cv)"; return
  fi
  case "$verdict" in
    PASS) echo ok ;;
    FAIL)
      if [ "$exempt" = 1 ] && [ "$class" = delivery ]; then echo limit
      else echo "bad FAIL (${class:-unclassified})"; fi ;;
    INCONCLUSIVE)
      if [ "$mv" = 0 ] && [ "$ml" = 0 ] && [ "$ms" = "$me" ] && [ "$me" -gt 0 ] && [ "$mp" = 0 ] && [ "$mq" = 0 ] && [ "$cl" = 0 ]; then
        echo nonblocking
      else
        echo "bad INCONCLUSIVE (measured run: lost $ml, seen $ms/$me, process failures $mp, deadline overruns $mq; control lost $cl)"
      fi ;;
    *) echo "bad $verdict" ;;
  esac
}

# adopted_limit_status: the job status under the maintainers' rule
# (2026-12-24, scoped the same day). The job succeeds only if every row
# counts as one of:
#   PASS;
#   the adopted 200 ms limitation: a --recorded-limit row at the 200 ms drain
#     whose FAIL is a delivery loss alone;
#   INCONCLUSIVE, non-blocking: its measured drain session passed (every run
#     delivered, every run seen, no process failure) and its no-drain controls
#     lost nothing. It is reported as such and does not count toward #150.
# Anything else fails the job: any other FAIL (a delivery loss at 1 % and
# 200 ms, or at 1000 ms, included), a setup failure, VOID, SKIPPED, an
# invalid control (a control session with runs not seen, a process failure
# or VOID), missing evidence, no rows. Prints the decision with every
# reason; returns 0 or 1. Reads RESULTS, RECORDED_LIMIT, PWAIT and OUT.
adopted_limit_status() {
  local lim=" $RECORDED_LIMIT " bad="" notes="" row verdict details class exempt g
  # The adopted limitation is the 200 ms drain's; at another drain it is not.
  [ "${PWAIT:-200}" = 200 ] || lim=" "
  [ -s "$RESULTS" ] || bad="no rows; "
  while IFS="$(printf '\t')" read -r row verdict details class; do
    [ -n "$row" ] || continue
    case "$lim" in *" $row "*) exempt=1 ;; *) exempt=0 ;; esac
    g=$(row_gate "$row" "$verdict" "${class:--}" "$exempt")
    case "$g" in
      ok) ;;
      limit) notes="$notes$row FAIL (delivery loss: the adopted 200 ms limitation); " ;;
      nonblocking) notes="$notes$row INCONCLUSIVE (non-blocking: measured requirement passed; no-drain control produced no loss; does not count toward #150 acceptance); " ;;
      *) bad="$bad$row ${g#bad }; " ;;
    esac
  done < "$RESULTS"
  if [ -n "$bad" ]; then
    echo "EXIT_STATUS=adopted-limit: FAIL: ${bad%; }${notes:+. Also: ${notes%; }}"
    return 1
  fi
  if [ -n "$notes" ]; then
    echo "EXIT_STATUS=adopted-limit: PASS: ${notes%; }; every other row passed. The verdicts above are unchanged"
  else
    echo "EXIT_STATUS=adopted-limit: PASS: every row passed. The verdicts above are unchanged"
  fi
  return 0
}

finish() { # finish <evidence class>
  local fails inconcl skipped passes verdict
  fails=$(awk -F'\t' '$2=="FAIL"' "$RESULTS" | wc -l | tr -d ' ')
  inconcl=$(awk -F'\t' '$2=="INCONCLUSIVE"' "$RESULTS" | wc -l | tr -d ' ')
  skipped=$(awk -F'\t' '$2=="SKIPPED"' "$RESULTS" | wc -l | tr -d ' ')
  passes=$(awk -F'\t' '$2=="PASS"' "$RESULTS" | wc -l | tr -d ' ')
  verdict=PASS
  { [ "$inconcl" != 0 ] || [ "$skipped" != 0 ] || [ "$passes" = 0 ]; } && verdict=INCOMPLETE
  [ "$fails" != 0 ] && verdict=FAIL
  local stats="" stats_ok=1 exit_line="" exit_ok=1
  if [ "$MODE" = delivery ]; then
    stats=$(python3 -I "$HERE/delivery-stats.py" --recorded-limit "${RECORDED_LIMIT// /,}" "$OUT" 2>&1) || { stats="statistics unavailable: $stats"; stats_ok=0; }
  fi
  if [ "$EXIT_STATUS" = adopted-limit ]; then
    exit_line=$(adopted_limit_status) || exit_ok=0
    if [ "$stats_ok" = 0 ]; then exit_ok=0; exit_line="$exit_line; and the statistics could not be produced"; fi
  fi
  {
    cat "$OUT/run.env"
    echo "evidence_class=$1"
    sed 's/^/probe: /' "$OUT/probe.txt"
    awk -F'\t' '{printf "%-26s %-12s %s\n", $1, $2, $3}' "$RESULTS"
    echo "pass=$passes fail=$fails inconclusive=$inconcl skipped=$skipped"
    overall_line
    echo "ended_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "RESULT=$verdict ($1)"
    [ -z "$exit_line" ] || echo "$exit_line"
    if [ "$MODE" = delivery ]; then
      echo "NOTE: hosted netns topology (one machine). #150's external acceptance requires separate hosts over a real network path; no result here meets that requirement, whatever its verdict."
    fi
    if [ "$MODE" = delivery ]; then
      echo "--- delivery statistics (this session) ---"
      echo "$stats"
    fi
  } > "$OUT/summary.txt"
  cat "$OUT/summary.txt"
  if [ "$EXIT_STATUS" = adopted-limit ]; then
    [ "$exit_ok" = 1 ]
    return
  fi
  [ "$verdict" = PASS ]
}

TOPOLOGY="one Linux machine, one kernel; each node in its own network namespace; veth pairs to a Linux bridge in a separate namespace with no uplink"

# ── delivery (#150) ──────────────────────────────────────────────────────────
if [ "$MODE" = delivery ]; then
  [ -n "$TEST_BIN" ] && [ -x "$TEST_BIN" ] || die "--test-bin: the result-delivery test executable (result-delivery.sh build)"
  TEST_BIN=$(cd "$(dirname "$TEST_BIN")" && pwd)/$(basename "$TEST_BIN")
  EC_BASE="hosted netns topology ($TOPOLOGY); NOT separate hosts; path: virtual (veth + software bridge)"

  # session <dir> <pwait> <watchers: 1|2> <delay> <jitter> <loss>
  # One runner session across namespaces a (contributor) and b[, b2] (watchers).
  # Sets S_WATCHERS_OK, S_CONTRIB_OK, S_LOST, S_SEEN and S_EXPECTED (summed
  # over watchers), S_PFAIL and S_DEADLINE (contributor processes failed, and
  # of those past their deadline), S_NOTE.
  session() {
    local d=$1 pwait=$2 nw=$3 delay=$4 jitter=$5 loss=$6 nodes="a,b" w ipa note ec
    [ "$nw" = 2 ] && nodes="a,b,b2"
    mkdir -p "$d"
    lab down >/dev/null 2>&1 || true
    lab up --nodes "$nodes" --subnet 10.150.0 > "$d/lab-up.txt"
    ipa=$(lab ip --node a)
    local watchers="b" allow_c="" addrs="" pids=""
    [ "$nw" = 2 ] && watchers="b b2"
    if [ "$delay" != 0 ] || awk -v x="$loss" 'BEGIN{exit !(x>0)}'; then
      for n in a $watchers; do lab shape --node "$n" --delay-ms "$delay" --jitter-ms "$jitter" --loss-pct "$loss" >> "$d/shaping.txt"; done
      note="OS shaping: tc netem on every node's lab0 egress (each direction): delay ${delay}ms ${jitter}ms$(awk -v x="$loss" 'BEGIN{if (x>0) printf " loss %s%%", x}')"
    else
      note="no shaping"
    fi
    for w in $watchers; do
      lab_exec a ping -c 5 -i 0.2 -W 3 "$(lab ip --node "$w")" > "$d/ping-a-$w.txt" 2>&1 || true
    done
    note="$note; measured ping a->b: $(grep -o 'rtt.*' "$d/ping-a-b.txt" 2>/dev/null || echo n/a)"
    ec="$EC_BASE; session $SESSION"
    # The runner derives its per-run deadline from its own emulated link,
    # which is off here; give it the same bound for the OS-shaped delay.
    local deadline=$(( (10 * (1250 + pwait + 14 * (delay + jitter)) + 999) / 1000 ))
    [ "$deadline" -ge 20 ] || deadline=20
    lab describe > "$d/topology-before.txt" 2>&1 || true
    local port=4709
    for w in $watchers; do
      port=$((port + 1))
      lab_exec "$w" "$DELIVERY_SH" watcher --test-bin "$TEST_BIN" --runs "$RUNS" --run-deadline-secs "$deadline" \
        --listen-port "$port" --advertise-ip "$(lab ip --node "$w")" --outbound-allow "$ipa" \
        --start-grace-secs 120 --evidence-class "$ec" --link-note "$note" \
        --session "$SESSION-$(basename "$d")-$w" --out "$d/watcher-$w" > "$d/watcher-$w.out" 2>&1 &
      pids="$pids $!"; BG="$BG $!"
    done
    for w in $watchers; do
      wait_file "$d/watcher-$w/watcher.addr" 60 || { echo "watcher $w did not start" >> "$d/notes.txt"; }
      addrs="${addrs:+$addrs,}$(cat "$d/watcher-$w/watcher.addr" 2>/dev/null)"
      allow_c="${allow_c:+$allow_c,}$(lab ip --node "$w")"
    done
    S_CONTRIB_OK=0
    if lab_exec a "$DELIVERY_SH" contributor --test-bin "$TEST_BIN" --runs "$RUNS" --run-deadline-secs "$deadline" \
         --watcher-addr "$addrs" --propagation-wait-ms "$pwait" --outbound-allow "$allow_c" \
         --evidence-class "$ec" --link-note "$note" --session "$SESSION-$(basename "$d")" \
         --out "$d/contributor" > "$d/contributor.out" 2>&1; then
      S_CONTRIB_OK=1
    fi
    S_WATCHERS_OK=1; S_LOST=0; S_SEEN=0; S_EXPECTED=0
    for p in $pids; do
      # The watcher's own deadline bounds it; this only stops a stuck one.
      wait_bounded "$p" $(( RUNS * 60 + 300 )) || S_WATCHERS_OK=0
    done
    for w in $watchers; do
      grep -q '^RESULT=PASS' "$d/watcher-$w/summary.txt" 2>/dev/null || S_WATCHERS_OK=0
      local l
      l=$(grep -ho 'delivery-runner verdict=[A-Z]* delivered=[0-9]*/[0-9]* lost=[0-9]*' "$d/watcher-$w/watcher.log" 2>/dev/null | tail -1 | sed 's/.*lost=//' || true)
      S_LOST=$(( S_LOST + ${l:-0} ))
      l=$(grep -ho 'delivery-runner verdict=.* runs_seen=[0-9]*' "$d/watcher-$w/watcher.log" 2>/dev/null | tail -1 | sed 's/.*runs_seen=//' || true)
      S_SEEN=$(( S_SEEN + ${l:-0} )); S_EXPECTED=$(( S_EXPECTED + RUNS ))
    done
    S_PFAIL=$(sed -n 's/.*processes_failed=\([0-9]*\).*/\1/p' "$d/contributor/summary.txt" 2>/dev/null | tail -1 || true)
    S_DEADLINE=$(sed -n 's/.*deadline_exceeded=\([0-9]*\).*/\1/p' "$d/contributor/summary.txt" 2>/dev/null | tail -1 || true)
    S_PFAIL=${S_PFAIL:-unknown}; S_DEADLINE=${S_DEADLINE:-unknown}
    S_VOID=0
    grep -qs '^RESULT=VOID' "$d"/watcher-*/summary.txt "$d/contributor/summary.txt" && S_VOID=1
    lab describe > "$d/topology-after.txt" 2>&1 || true
    lab down >/dev/null 2>&1 || true
    S_NOTE=$note
  }

  # row <name> <watchers> <delay> <jitter> <loss>: the drain session and its drain-0 control.
  # The control must lose at least one run to show this setup can see a loss.
  # How often the pre-#152 exit loses a run depends on the machine's timing
  # (on GitHub-hosted runners: from 0 of 20 to 21 of 40 per session), so a
  # single 20-run control can miss it. Up to --control-sessions sessions run,
  # each in a fresh lab, stopping at the first with a loss. The requirement
  # itself (at least one lost run) is unchanged.
  row() { # row <name> <watchers> <delay> <jitter> <loss> <drain ms>
    local name=$1 nw=$2 delay=$3 jitter=$4 loss=$5 pwait=$6 d="$OUT/$1" main drains k cdir class=""
    session "$d/drain-$pwait" "$pwait" "$nw" "$delay" "$jitter" "$loss"
    main=FAIL; [ "$S_WATCHERS_OK" = 1 ] && [ "$S_CONTRIB_OK" = 1 ] && main=PASS
    drains=$(grep -h '^drain_outcomes:' "$d/drain-$pwait/contributor/summary.txt" 2>/dev/null | sed 's/drain_outcomes: //' || true)
    local main_detail="drain $pwait: $main (seen $S_SEEN/$S_EXPECTED, lost $S_LOST; contributor processes failed $S_PFAIL, past deadline $S_DEADLINE; drains: ${drains:-none})"
    if [ "$main" != PASS ]; then
      if [ "$S_LOST" -gt 0 ]; then main_detail="$main_detail: DELIVERY LOSS ($S_LOST run(s) lost)"; class=delivery; fi
      if [ "$S_VOID" = 1 ]; then main_detail="$main_detail: VOID (the machine slept during the session)"; class=void; fi
      if [ "$S_SEEN" -lt "$S_EXPECTED" ] || [ "$S_DEADLINE" != 0 ]; then
        main_detail="$main_detail: SETUP FAILURE ($((S_EXPECTED - S_SEEN)) run(s) never reached a watcher; not a delivery loss, still a FAIL)"
        class=${class:+$class+}setup
      fi
      [ -n "$class" ] || class=other
      case " $RECORDED_LIMIT " in
        *" $name "*) [ "$class" = delivery ] && main_detail="RECORDED MEASURED LIMIT (kept on record by the maintainers' decision of 2026-12-19; the bounded drain is not a delivery guarantee): $main_detail" ;;
      esac
    fi
    local ctl_lost=0 ctl_runs=0
    k=1
    while :; do
      cdir="$d/control-0"; [ "$k" -gt 1 ] && cdir="$d/control-0-$k"
      session "$cdir" 0 "$nw" "$delay" "$jitter" "$loss"
      ctl_lost=$((ctl_lost + S_LOST)); ctl_runs=$((ctl_runs + RUNS))
      [ "$S_LOST" -lt 1 ] && [ "$k" -lt "$CONTROL_SESSIONS" ] || break
      k=$((k + 1))
    done
    local ctrl="control (drain 0): lost $ctl_lost in $k session(s) of $RUNS runs ($ctl_runs runs per watcher)"
    local details="$main_detail; $ctrl; $S_NOTE"
    if [ "$main" != PASS ]; then
      record "$name" FAIL "$details" "$class"
    elif [ "$ctl_lost" -lt 1 ]; then
      record "$name" INCONCLUSIVE "$details; no control session lost a run, so this setup did not show it can see a loss"
    else
      case "$drains" in *recipients_gone*) details="$details; INVESTIGATE recipients_gone" ;; esac
      record "$name" PASS "$details"
    fi
  }

  for r in $ROWS; do
    case "$r" in
      1) row row1-no-shaping 1 0 0 0 "$PWAIT" ;;
      2) if [ "$NETEM" = 1 ]; then row row2-delay 1 "$DELAY_MS" "$JITTER_MS" 0 "$PWAIT"
         else record row2-delay SKIPPED "no sch_netem on this machine"; fi ;;
      3) for x in $LOSS_LEVELS; do
           if [ "$NETEM" = 1 ]; then row "row3-loss$x" 1 "$DELAY_MS" "$JITTER_MS" "$x" "$PWAIT"
           else record "row3-loss$x" SKIPPED "no sch_netem on this machine"; fi
         done ;;
      3x) for x in $LONG_LOSS_LEVELS; do
           if [ "$NETEM" = 1 ]; then row "row3-loss$x-drain$LONG_DRAIN_MS" 1 "$DELAY_MS" "$JITTER_MS" "$x" "$LONG_DRAIN_MS"
           else record "row3-loss$x-drain$LONG_DRAIN_MS" SKIPPED "no sch_netem on this machine"; fi
         done ;;
      4) row row4-two-watchers 2 0 0 0 "$PWAIT" ;;
      *) die "unknown row: $r" ;;
    esac
  done
  finish "$EC_BASE; runs=$RUNS per session; up to $CONTROL_SESSIONS control sessions per row; drains $PWAIT ms (row 3x: $LONG_DRAIN_MS ms); session $SESSION"
  exit $?
fi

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
