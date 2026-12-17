"""Progress block for one checkpoint's closed-loop run (printed by colab_closed_loop.sh every minute).

Reads the result lines in --out-dir (all shard files) and prints, per suite/variant, episodes done out
of the total, success rate, the rate since --since and an ETA, plus what every client finished last.
Tolerates the half-written last line a killed session can leave. Python 3.8 compatible.

  python scr/closed_loop_progress.py --out-dir RES --tag pi05_libero_al1.00 --trials 50 \
      --suites libero_spatial libero_object libero_goal libero_10 [--since EPOCH] [--ckpt 1/9] [--final]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import time

TASKS_PER_SUITE = {"libero_90": 90}          # every other LIBERO suite has 10 tasks
BAR = 24


def read_rows(out_dir: str) -> list:
    rows = []
    for f in sorted(glob.glob(os.path.join(out_dir, "*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                r["_file"] = os.path.basename(f)
                rows.append(r)
    return rows


def expected_totals(args) -> "collections.OrderedDict[str, int]":
    totals = collections.OrderedDict()
    if args.tasks_json:
        with open(args.tasks_json) as f:
            for t in json.load(f):
                key = group_of(t)
                totals[key] = totals.get(key, 0) + args.trials
    else:
        for suite in args.suites:
            totals[suite] = TASKS_PER_SUITE.get(suite, 10) * args.trials
    return totals


def group_of(r: dict) -> str:
    """LIBERO: the suite. Manifest (LangGap): suite + variant, e.g. libero_goal original / extended."""
    if r.get("benchmark", "libero") == "libero":
        return r.get("suite", "?")
    variant = (r.get("variant") or "").split("/")[0]
    return ("%s %s" % (r.get("suite", ""), variant)).strip() or "tasks"


def bar(frac: float) -> str:
    n = int(round(frac * BAR))
    return "[" + "#" * n + "." * (BAR - n) + "]"


def hours(h: float) -> str:
    return "%dh%02dm" % (int(h), int(round((h - int(h)) * 60)) % 60) if h >= 1 else "%dm" % max(1, round(h * 60))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--trials", type=int, required=True)
    p.add_argument("--suites", nargs="*", default=[])
    p.add_argument("--tasks-json")
    p.add_argument("--since", type=float, default=0.0, help="epoch when this run started (rate + ETA)")
    p.add_argument("--ckpt", default="", help="e.g. 3/9")
    p.add_argument("--clients", type=int, default=0)
    p.add_argument("--final", action="store_true", help="one summary block incl. timing, no client lines")
    args = p.parse_args()

    totals = expected_totals(args)
    rows = read_rows(args.out_dir)
    done = {}                                      # (task_key, ep) -> finished row (errors excluded)
    for r in rows:
        if not r.get("error"):
            done[(r["task_key"], r["ep"])] = r
    ok = list(done.values())
    errors = sum(1 for r in rows if r.get("error"))

    by_group = collections.OrderedDict((g, [0, 0]) for g in totals)    # group -> [done, success]
    for r in ok:
        g = group_of(r)
        by_group.setdefault(g, [0, 0])
        by_group[g][0] += 1
        by_group[g][1] += bool(r.get("success"))

    n_total = sum(totals.values()) or len(ok)
    n_done = len(ok)
    n_succ = sum(bool(r.get("success")) for r in ok)
    now = time.time()
    recent = [r for r in ok if (r.get("finished_at") or 0) >= args.since] if args.since else []
    elapsed_h = (now - args.since) / 3600 if args.since else 0.0
    rate = len(recent) / elapsed_h if elapsed_h > 0.02 and recent else 0.0     # episodes per hour

    head = "[%s] %s" % (time.strftime("%H:%M:%S"), args.tag)
    if args.ckpt:
        head += "  (checkpoint %s)" % args.ckpt
    if args.clients:
        head += "  %d clients" % args.clients
    print(head)
    width = max([len(g) for g in by_group] + [5])
    for g, (d, s) in by_group.items():
        tot = totals.get(g, d) or 1
        tsr = " TSR %5.1f%%" % (100.0 * s / d) if d else ""
        print("  %-*s %s %5d/%-5d%s" % (width, g, bar(min(d / tot, 1.0)), d, tot, tsr))
    line = "  %-*s %s %5d/%-5d" % (width, "total", bar(min(n_done / max(n_total, 1), 1.0)), n_done, n_total)
    if n_done:
        line += " TSR %5.1f%%" % (100.0 * n_succ / n_done)
    if rate:
        left = max(n_total - n_done, 0)
        line += "  |  %.0f ep/h, ETA %s" % (rate, hours(left / rate) if left else "0m")
    if errors:
        line += "  |  %d errored (retried on rerun)" % errors
    print(line)

    if args.final:
        if ok:
            secs = sum(r.get("seconds") or 0 for r in ok) / n_done
            gpu = sum(r.get("infer_ms") or 0 for r in ok) / n_done / 1000
            calls = sum(r.get("infer_calls") or 0 for r in ok) / n_done
            print("  %.1f s/episode per client, of which %.1f s GPU (%.0f calls, %.0f ms/call)"
                  % (secs, gpu, calls, 1000 * gpu / max(calls, 1)))
        return

    # what each client finished last (shard files are shard<i>_of<N>_<host>.jsonl)
    last = {}
    for r in rows:
        m = re.match(r"shard(\d+)_of(\d+)_", r["_file"])
        if m and (not args.clients or int(m.group(2)) == args.clients):
            i = int(m.group(1))
            if (r.get("finished_at") or 0) >= (last.get(i, {}).get("finished_at") or 0):
                last[i] = r
    if last:
        parts = []
        for i in sorted(last):
            r = last[i]
            mark = "ERR" if r.get("error") else ("ok" if r.get("success") else "fail")
            parts.append("c%d %s ep%d %s" % (i, r["task_key"], r["ep"], mark))
        print("  last: " + " | ".join(parts))
        prompt = max(last.values(), key=lambda r: r.get("finished_at") or 0).get("prompt")
        if prompt:
            print('  task: "%s"' % prompt)


if __name__ == "__main__":
    main()
