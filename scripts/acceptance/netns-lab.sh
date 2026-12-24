#!/usr/bin/env bash
# A network-namespace lab on one Linux machine, for the #150 and #158
# acceptance runners: each node gets its own network namespace (its own
# interfaces, addresses, routes, sockets and port space), joined to the others
# by a veth pair and a Linux bridge that lives in a separate "switch"
# namespace. The bridge has no uplink: nothing outside the lab is on the
# segment, and nothing in the lab can reach anything outside it.
#
#   <prefix>-sw     the switch: bridge br0 (multicast snooping off), one port per node
#   <prefix>-<n>    one per node: lo, and lab0 with <subnet>.<k>/24 (k = 1, 2, ... in
#                   --nodes order); a route for 224.0.0.0/4 on lab0; IPv6 off
#
# What this is and is not:
#   - IS: separate kernel network stacks, real UDP/QUIC through the kernel's
#     IP stack, real IPv4 multicast (mDNS) across a bridge, and OS-level
#     shaping with tc netem on each node's egress.
#   - IS NOT: separate machines. Every namespace shares one kernel, one clock,
#     one CPU and one filesystem. The path is virtual (veth and a software
#     bridge): no NIC, driver, cable, switch or WAN. Record it as a
#     "netns topology", never as "two hosts".
#
# Usage (needs root, ip(8) from iproute2; tc(8) and sch_netem for shaping):
#   netns-lab.sh probe                                  what this machine supports
#   netns-lab.sh up       --nodes a,b[,...] [--subnet 10.150.0] [--prefix omni]
#   netns-lab.sh ip       --node a [--prefix omni]      print a node's address
#   netns-lab.sh shape    --node a --delay-ms N [--jitter-ms N] [--loss-pct X] [--prefix omni]
#   netns-lab.sh unshape  --node a [--prefix omni]
#   netns-lab.sh exec     --node a --user NAME [--prefix omni] -- CMD...
#                         run CMD in the node's namespace as NAME (setpriv), with a
#                         minimal environment (HOME, USER, PATH, LANG)
#   netns-lab.sh describe [--prefix omni]               topology, addresses, routes,
#                         qdiscs (with netem counters), bridge settings, link counters
#   netns-lab.sh down     [--prefix omni]               delete every namespace of the lab
#
# Shaping is tc netem on the node's lab0 egress, so it delays or drops what
# that node sends. Shape both ends for a symmetric path. Jitter is netem's
# (delay +/- jitter), which can reorder packets.

set -euo pipefail

die() { echo "netns-lab: $*" >&2; exit 2; }
usage() { sed -n '2,/^set -euo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'; }

CMD=${1:-}
[ -n "$CMD" ] || { usage; exit 2; }
shift
case "$CMD" in
  -h|--help|help) usage; exit 0 ;;
  probe|up|ip|shape|unshape|exec|describe|down) ;;
  *) die "unknown command: $CMD" ;;
esac

PREFIX=omni; NODES=""; SUBNET=10.150.0; NODE=""; RUN_USER=""
DELAY_MS=""; JITTER_MS=0; LOSS_PCT=0; EXEC_CMD=()
while [ $# -gt 0 ]; do
  case "$1" in
    --) shift; EXEC_CMD=("$@"); break ;;
  esac
  [ $# -ge 2 ] || die "$1 needs a value"
  case "$1" in
    --prefix) PREFIX=$2 ;;
    --nodes) NODES=$(echo "$2" | tr ',' ' ') ;;
    --subnet) SUBNET=$2 ;;
    --node) NODE=$2 ;;
    --user) RUN_USER=$2 ;;
    --delay-ms) DELAY_MS=$2 ;;
    --jitter-ms) JITTER_MS=$2 ;;
    --loss-pct) LOSS_PCT=$2 ;;
    *) die "unknown option: $1" ;;
  esac
  shift 2
done

case "$PREFIX" in ''|*[!a-z0-9]*) die "--prefix: lower-case letters and digits only" ;; esac
[ ${#PREFIX} -le 8 ] || die "--prefix: at most 8 characters"
for n in $NODES $NODE; do
  case "$n" in ''|*[!a-z0-9]*) die "node names: lower-case letters and digits only: '$n'" ;; esac
  [ ${#n} -le 8 ] || die "node name '$n': at most 8 characters"
done
case "$SUBNET" in *[!0-9.]*) die "--subnet: three octets, e.g. 10.150.0" ;; esac
[ "$(echo "$SUBNET" | tr -cd . | wc -c)" -eq 2 ] || die "--subnet: three octets, e.g. 10.150.0"

SW="$PREFIX-sw"
ns_of() { echo "$PREFIX-$1"; }
need_root() { [ "$(id -u)" = 0 ] || die "$CMD needs root (run it with sudo)"; }
lab_namespaces() { ip netns list 2>/dev/null | awk '{print $1}' | grep -E "^$PREFIX-" || true; }
node_exists() { ip netns list 2>/dev/null | awk '{print $1}' | grep -qx "$(ns_of "$1")"; }
node_ip() { ip -n "$(ns_of "$1")" -4 -o addr show dev lab0 | awk '{print $4}' | cut -d/ -f1; }

netem_works() { # can a netem qdisc be added? (in a throwaway namespace)
  local t="nlprobe$$" ok=1
  ip netns add "$t" 2>/dev/null || return 1
  ip -n "$t" link add d0 type dummy 2>/dev/null && ip -n "$t" link set d0 up 2>/dev/null &&
    ip netns exec "$t" tc qdisc add dev d0 root netem delay 1ms 2>/dev/null && ok=0
  ip netns del "$t" 2>/dev/null || true
  return $ok
}

case "$CMD" in
  probe)
    echo "kernel: $(uname -srvm)"
    echo "uid: $(id -u)"
    echo "iproute2: $(ip -V 2>&1 | head -1)"
    echo "tc: $(command -v tc || echo missing)"
    echo "setpriv: $(command -v setpriv || echo missing)"
    if [ "$(id -u)" != 0 ]; then echo "netns: unknown (probe needs root)"; echo "netem: unknown (probe needs root)"; exit 0; fi
    t="nlprobe$$"
    if ip netns add "$t" 2>/dev/null; then
      ok=yes
      ip -n "$t" link add br0 type bridge 2>/dev/null || ok="no (bridge)"
      ip -n "$t" link add v0 type veth peer name v1 2>/dev/null || ok="no (veth)"
      ip netns del "$t"
      echo "netns: $ok"
    else
      echo "netns: no"
    fi
    modprobe sch_netem 2>/dev/null && echo "modprobe sch_netem: ok" || echo "modprobe sch_netem: failed"
    if netem_works; then echo "netem: yes"; else echo "netem: no"; fi
    ;;

  up)
    need_root
    [ -n "$NODES" ] || die "up needs --nodes"
    [ -z "$(lab_namespaces)" ] || die "a lab with prefix $PREFIX exists; run: $0 down --prefix $PREFIX"
    ip netns add "$SW"
    ip -n "$SW" link set lo up
    ip -n "$SW" link add br0 type bridge
    # mDNS is link-local multicast, which a bridge floods anyway; with snooping
    # off every multicast frame is flooded, whatever IGMP state the bridge has.
    ip -n "$SW" link set br0 type bridge mcast_snooping 0
    # No netfilter on the switch: bridged frames are not handed to iptables.
    for f in bridge-nf-call-iptables bridge-nf-call-ip6tables bridge-nf-call-arptables; do
      ip netns exec "$SW" sh -c "[ -w /proc/sys/net/bridge/$f ] && echo 0 > /proc/sys/net/bridge/$f" 2>/dev/null || true
    done
    ip -n "$SW" link set br0 up
    k=0
    for n in $NODES; do
      k=$((k + 1))
      ns=$(ns_of "$n")
      ip netns add "$ns"
      ip -n "$ns" link set lo up
      ip netns exec "$ns" sysctl -qw net.ipv6.conf.all.disable_ipv6=1 net.ipv6.conf.default.disable_ipv6=1 || true
      a="nl$$x$k"; b="nl$$y$k"
      ip link add "$a" type veth peer name "$b"
      ip link set "$a" netns "$ns"
      ip -n "$ns" link set "$a" name lab0
      ip link set "$b" netns "$SW"
      ip -n "$SW" link set "$b" name "p-$n"
      ip -n "$SW" link set "p-$n" master br0
      ip -n "$SW" link set "p-$n" up
      ip -n "$ns" addr add "$SUBNET.$k/24" dev lab0
      ip -n "$ns" link set lab0 up
      ip -n "$ns" route add 224.0.0.0/4 dev lab0
      echo "$n $ns $SUBNET.$k"
    done
    ;;

  ip)
    [ -n "$NODE" ] || die "ip needs --node"
    node_exists "$NODE" || die "no node $NODE in lab $PREFIX"
    node_ip "$NODE"
    ;;

  shape)
    need_root
    [ -n "$NODE" ] && [ -n "$DELAY_MS" ] || die "shape needs --node and --delay-ms"
    for v in "$DELAY_MS" "$JITTER_MS"; do case "$v" in ''|*[!0-9]*) die "not a non-negative integer: $v" ;; esac; done
    case "$LOSS_PCT" in ''|*[!0-9.]*) die "--loss-pct: not a number" ;; esac
    node_exists "$NODE" || die "no node $NODE in lab $PREFIX"
    args=(delay "${DELAY_MS}ms")
    [ "$JITTER_MS" != 0 ] && args+=("${JITTER_MS}ms")
    awk -v x="$LOSS_PCT" 'BEGIN{exit !(x>0)}' && args+=(loss "${LOSS_PCT}%")
    ip netns exec "$(ns_of "$NODE")" tc qdisc replace dev lab0 root netem "${args[@]}"
    echo "$(ns_of "$NODE") lab0: tc qdisc replace dev lab0 root netem ${args[*]}"
    ;;

  unshape)
    need_root
    [ -n "$NODE" ] || die "unshape needs --node"
    ip netns exec "$(ns_of "$NODE")" tc qdisc del dev lab0 root 2>/dev/null || true
    ;;

  exec)
    need_root
    [ -n "$NODE" ] && [ -n "$RUN_USER" ] || die "exec needs --node and --user"
    [ ${#EXEC_CMD[@]} -gt 0 ] || die "exec needs a command after --"
    node_exists "$NODE" || die "no node $NODE in lab $PREFIX"
    uid=$(id -u "$RUN_USER") || die "no user $RUN_USER"
    gid=$(id -g "$RUN_USER")
    home=$(getent passwd "$RUN_USER" | cut -d: -f6)
    exec ip netns exec "$(ns_of "$NODE")" setpriv --reuid="$uid" --regid="$gid" --init-groups -- \
      env -i HOME="$home" USER="$RUN_USER" LOGNAME="$RUN_USER" LANG=C.UTF-8 \
      PATH="${LAB_PATH:-/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}" "${EXEC_CMD[@]}"
    ;;

  describe)
    echo "lab: $PREFIX"
    echo "kernel: $(uname -srvm)"
    echo "namespaces: $(lab_namespaces | tr '\n' ' ')"
    if ip netns list 2>/dev/null | awk '{print $1}' | grep -qx "$SW"; then
      echo "--- $SW: bridge"
      ip -n "$SW" -d link show br0 | sed 's/^/  /'
      echo "  ports: $(ip -n "$SW" -o link show master br0 | awk -F': ' '{print $2}' | cut -d@ -f1 | tr '\n' ' ')"
      echo "  addresses on the switch: $(ip -n "$SW" -4 -o addr show | awk '{print $2, $4}' | tr '\n' ';')"
      echo "  bridge netfilter: $(ip netns exec "$SW" sh -c 'cat /proc/sys/net/bridge/bridge-nf-call-iptables 2>/dev/null || echo "not loaded"')"
    fi
    for ns in $(lab_namespaces); do
      [ "$ns" = "$SW" ] && continue
      echo "--- $ns"
      ip -n "$ns" -br addr | sed 's/^/  addr  /'
      ip -n "$ns" route | sed 's/^/  route /'
      ip netns exec "$ns" tc -s qdisc show dev lab0 2>/dev/null | sed 's/^/  qdisc /'
      ip -n "$ns" -s link show lab0 | sed 's/^/  link  /'
    done
    ;;

  down)
    need_root
    for ns in $(lab_namespaces); do
      ip netns pids "$ns" 2>/dev/null | xargs -r kill -KILL 2>/dev/null || true
      ip netns del "$ns"
    done
    ;;
esac
