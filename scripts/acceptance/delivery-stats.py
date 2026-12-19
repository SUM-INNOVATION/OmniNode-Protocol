#!/usr/bin/env python3
"""Delivery statistics for the #150 hosted netns runs (hosted-netns.sh delivery).

Usage:
  delivery-stats.py [--recorded-limit ROW[,ROW]] [--tsv FILE] DIR [DIR...]
  delivery-stats.py --selftest

Each DIR is one session's records (hosted-netns.sh delivery --out DIR); several
DIRs (for example one per CI job) are pooled. For every row, separately for the
drain sessions and the drain-0 controls, it reports:

  sessions          session directories pooled
  runs              runs expected (per watcher) / runs that reached a watcher
  delivered, lost   from the watchers' own records
  setup failures    runs that never reached a watcher (expected - seen)
  stalled           contributor_stalled records, by reason, where the runner writes them
  delivery rate     delivered / runs that reached a watcher, with its 95 % Wilson interval
  drain waited_ms   median / max, from the contributor records
  probe-ack RTT     median / max (ms), the handshake round trip before the job
  publish->receipt  median / max (ms): contributor loop return to the watcher's
                    receipt. Both clocks are the same machine's clock here (one
                    kernel); across real hosts this figure would need clock sync.

Delivery rates are measurements over the runs taken, not guarantees: the bounded
drain does not acknowledge delivery. Standard library only.
"""

import argparse
import datetime
import glob
import json
import math
import os
import sys

Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """95 % Wilson score interval for k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def jsonl(path):
    out = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def utc(s):
    if not s:
        return None
    try:
        return datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def med_max(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return "-"
    m = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
    return f"{m:g} / {v[-1]:g}"


class Tally:
    def __init__(self):
        self.sessions = 0
        self.expected = self.seen = self.delivered = self.lost = 0
        self.stalled = {}
        self.waited = []
        self.rtt = []
        self.latency = []

    def add_session(self, sdir):
        self.sessions += 1
        contrib = jsonl(os.path.join(sdir, "contributor", "contributor.jsonl"))
        runs = {r.get("posted_id"): r for r in contrib if r.get("kind") == "contributor_run"}
        for r in runs.values():
            self.waited.append((r.get("drain") or {}).get("waited_ms"))
            self.rtt.append(r.get("probe_ack_rtt_ms"))
        for r in contrib:
            if r.get("kind") == "contributor_stalled":
                key = f"{r.get('reason')}@{(r.get('progress') or {}).get('phase')}"
                self.stalled[key] = self.stalled.get(key, 0) + 1
        for wf in sorted(glob.glob(os.path.join(sdir, "watcher-*", "watcher.jsonl"))):
            ev = jsonl(wf)
            summ = [e for e in ev if e.get("kind") == "summary"]
            if summ:
                s = summ[-1]
                self.expected += int(s.get("runs_expected", 0))
                self.seen += int(s.get("runs_seen", 0))
                self.delivered += int(s.get("delivered", 0))
                self.lost += int(s.get("lost", 0))
            for e in ev:
                if e.get("kind") != "receipt" or e.get("outcome") != "delivered":
                    continue
                r = runs.get(e.get("posted_id"))
                t0, t1 = utc((r or {}).get("loop_returned_utc")), utc(e.get("at_utc"))
                if t0 and t1:
                    self.latency.append(round((t1 - t0).total_seconds() * 1000))

    def cells(self):
        lo, hi = wilson(self.delivered, self.seen)
        rate = f"{self.delivered}/{self.seen} = {100 * self.delivered / self.seen:.1f} %" if self.seen else "-"
        ci = f"{100 * lo:.1f}–{100 * hi:.1f} %" if self.seen else "-"
        stalled = ", ".join(f"{k}={v}" for k, v in sorted(self.stalled.items())) or "0"
        return [
            str(self.sessions), f"{self.expected} / {self.seen}", str(self.delivered),
            str(self.lost), str(self.expected - self.seen), stalled, rate, ci,
            med_max(self.waited), med_max(self.rtt), med_max(self.latency),
        ]


HEAD = ["row", "kind", "sessions", "runs expected / seen", "delivered", "lost",
        "setup failures", "stalled", "delivery rate", "95 % Wilson", "drain waited ms (median / max)",
        "probe-ack RTT ms (median / max)", "publish→receipt ms (median / max)", "note"]


def collect(dirs):
    rows = {}
    order = []
    for d in dirs:
        for rdir in sorted(glob.glob(os.path.join(d, "row*"))):
            if not os.path.isdir(rdir):
                continue
            row = os.path.basename(rdir)
            if row not in rows:
                rows[row] = {}
                order.append(row)
            for sdir in sorted(glob.glob(os.path.join(rdir, "*"))):
                name = os.path.basename(sdir)
                if not os.path.isdir(sdir):
                    continue
                kind = "control (drain 0)" if name.startswith("control-") else name
                rows[row].setdefault(kind, Tally()).add_session(sdir)
    return order, rows


def report(dirs, recorded_limit, tsv=None):
    order, rows = collect(dirs)
    lines = ["| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    flat = []
    for row in order:
        kinds = sorted(rows[row], key=lambda k: (k.startswith("control"), k))
        for kind in kinds:
            note = ""
            if row in recorded_limit and not kind.startswith("control"):
                note = "recorded measured limit (not a delivery guarantee)"
            cells = [row, kind] + rows[row][kind].cells() + [note]
            flat.append(cells)
            lines.append("| " + " | ".join(cells) + " |")
    print(f"Pooled from {len(dirs)} session record set(s). Delivery rate = delivered / runs that "
          "reached a watcher; 95 % Wilson score interval. Measurements, not guarantees.")
    print("\n".join(lines))
    if tsv:
        with open(tsv, "w") as f:
            f.write("\t".join(HEAD) + "\n")
            for c in flat:
                f.write("\t".join(c) + "\n")


def selftest():
    cases = [((56, 59), (0.8608, 0.9826)), ((60, 60), (0.9398, 1.0)), ((0, 20), (0.0, 0.1611)),
             ((3, 59), (0.0174, 0.1392)), ((119, 120), (0.9543, 0.9985))]
    bad = 0
    for (k, n), (lo, hi) in cases:
        got = wilson(k, n)
        ok = abs(got[0] - lo) < 5e-4 and abs(got[1] - hi) < 5e-4
        print(f"{'ok  ' if ok else 'FAIL'} wilson({k},{n}) = {got[0]:.4f}..{got[1]:.4f} (want {lo}..{hi})")
        bad += not ok
    for v, want in (([3, 1, 2], "2 / 3"), ([4, 1, 3, 2], "2.5 / 4"), ([], "-")):
        got = med_max(v)
        print(f"{'ok  ' if got == want else 'FAIL'} med_max({v}) = {got!r}")
        bad += got != want
    print("selftest: " + ("PASS" if not bad else f"FAIL ({bad})"))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--recorded-limit", default="")
    ap.add_argument("--tsv")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.dirs:
        ap.error("give at least one records directory")
    report(a.dirs, {r for r in a.recorded_limit.split(",") if r}, a.tsv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
