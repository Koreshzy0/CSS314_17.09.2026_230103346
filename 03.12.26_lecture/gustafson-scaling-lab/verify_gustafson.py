#!/usr/bin/env python3
"""Hash auditor, 95-minute runtime gate and ASCII table printer.

Usage:  python3 verify_gustafson.py | tee RESULTS.txt
Checks: JSONL validity and schema, trial coverage, phase-sum consistency, per-(variant, p)
digest determinism, Task 4 ipc == shm hashes, chronological order of trials, cumulative
recorded trial time >= 5700 s, and (if this is a git repo) that each log was committed after
its last trial finished, in task order.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import labutil as lu

TASKS = {
    "task1": {"trials": 3, "variants": [None], "title": "Task 1 - Monte Carlo (embarrassingly parallel)"},
    "task2": {"trials": 2, "variants": [None], "title": "Task 2 - memory bandwidth / cache contention"},
    "task3": {"trials": 2, "variants": [None], "title": "Task 3 - centralized serial merge"},
    "task4": {"trials": 1, "variants": ["ipc", "shm"], "title": "Task 4 - iso-work N-body, ipc vs shm"},
}
REQUIRED = ["task", "p", "trial", "W_ratio", "parent_pid", "worker_pids", "t_setup", "t_parallel",
            "t_reduce", "t_total", "alpha_p", "digest", "rusage_parent", "rusage_children",
            "wall_start_unix", "wall_end_unix", "host", "workers"]


class Report:
    def __init__(self):
        self.fails = 0

    def check(self, ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        if not ok:
            self.fails += 1
        return ok

    def info(self, msg):
        print(f"  [INFO] {msg}")


def load(path, rep):
    recs = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError as e:
                rep.check(False, f"{path}:{ln} invalid JSON ({e})")
    return recs


def git_commit_time(path):
    """Unix time of the first commit that added `path`, or None."""
    try:
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", path],
                             capture_output=True, text=True, check=True).stdout.split()
        return int(out[-1]) if out else None
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--min-seconds", type=float, default=5700.0)
    args = ap.parse_args()
    rep = Report()
    print("=" * 78)
    print("GUSTAFSON WEAK-SCALING LAB - VERIFICATION REPORT")
    print(f"generated {time.strftime('%Y-%m-%d %H:%M:%S %Z')}  logdir={args.logdir}")
    print("=" * 78)

    all_trials, tables, last_end, hosts = [], [], {}, set()
    for task, spec in TASKS.items():
        path = os.path.join(args.logdir, f"{task}.jsonl")
        print(f"\n## {task}  ({path})")
        if not rep.check(os.path.exists(path), "log file exists"):
            continue
        recs = load(path, rep)
        rep.check(any(r.get("kind") == "meta" for r in recs), "meta record present")
        trials = [r for r in recs if r.get("kind") == "trial"]
        calib = [r for r in recs if r.get("kind") == "calibration"]
        missing = [(i, k) for i, r in enumerate(trials) for k in REQUIRED if k not in r]
        if not rep.check(not missing, f"{len(trials)} trial records carry all required telemetry fields"):
            print(f"         first missing: {missing[:5]}")
            continue
        bad = []
        for r in trials:
            s = r["t_setup"] + r["t_parallel"] + r["t_reduce"]
            if r["t_total"] <= 0 or not (0 <= r["alpha_p"] <= 1) or abs(s - r["t_total"]) > max(0.01 * r["t_total"], 0.05):
                bad.append((r["p"], r.get("variant"), r["trial"]))
            if r["parent_pid"] in r["worker_pids"] or not r["worker_pids"]:
                bad.append(("pids", r["p"], r["trial"]))
            if len(r["digest"]) != 64:
                bad.append(("digest", r["p"], r["trial"]))
            wall = r["wall_end_unix"] - r["wall_start_unix"]
            if abs(wall - r["t_total"]) > 2 + 0.02 * r["t_total"]:
                bad.append(("wallclock", r["p"], r["trial"]))
        rep.check(not bad, "phase sums, alpha range, PIDs, digests and wall-clock consistent" +
                  (f" (bad: {bad[:5]})" if bad else ""))
        groups_ok = True
        for v in spec["variants"]:
            for p in lu.P_VALUES:
                rs = [r for r in trials if r.get("variant") == v and r["p"] == p]
                tag = f"{v}/p={p}" if v else f"p={p}"
                ok_n = len(rs) == spec["trials"]
                ok_d = len({r["digest"] for r in rs}) <= 1
                if not (ok_n and ok_d):
                    groups_ok = False
                    rep.check(ok_n, f"{tag}: {len(rs)} trials (expected {spec['trials']})")
                    rep.check(ok_d, f"{tag}: deterministic digest across trials")
        if groups_ok:
            rep.check(True, f"every (variant, p) group has {spec['trials']} trial(s) with one deterministic digest")
        starts = [r["wall_start_unix"] for r in recs if r.get("kind") in ("trial", "calibration")]
        rep.check(starts == sorted(starts), "trials recorded in chronological order")
        if task == "task4":
            for p in lu.P_VALUES:
                d = {r["variant"]: r["digest"] for r in trials if r["p"] == p}
                rep.check(d.get("ipc") is not None and d.get("ipc") == d.get("shm"),
                          f"p={p}: ipc digest == shm digest ({str(d.get('ipc'))[:16]}...)")
        if task == "task1":
            errs = [r["abs_error"] / max(r["stderr"], 1e-300) for r in trials]
            rep.check(max(errs) < 6, f"MC estimate within 6 sigma of exact value (max {max(errs):.2f} sigma)")
        t_task = sum(r["t_total"] for r in trials)
        rep.info(f"recorded trial time {t_task:.1f}s, calibration {sum(r['t_total'] for r in calib):.1f}s")
        hosts |= {r["host"]["nodename"] for r in trials}
        last_end[task] = max([r["wall_end_unix"] for r in trials] or [0])
        all_trials += trials
        tables.append(lu.ascii_table(lu.aggregate(trials), spec["title"]))

    print("\n## global")
    total = sum(r["t_total"] for r in all_trials)
    rep.check(total >= args.min_seconds,
              f"cumulative recorded trial time {total:.1f}s ({total / 60:.1f} min) >= {args.min_seconds:.0f}s")
    rep.check(len(hosts) == 1, f"all trials from one host: {sorted(hosts)}")
    order = [last_end[t] for t in TASKS if t in last_end]
    rep.check(order == sorted(order), "tasks executed in order 1 -> 4")
    if os.path.isdir(".git"):
        times = []
        for t in TASKS:
            ct = git_commit_time(os.path.join(args.logdir, f"{t}.jsonl"))
            if ct is None:
                rep.info(f"{t}.jsonl not committed yet")
                continue
            rep.check(ct >= int(last_end.get(t, 0)), f"{t}.jsonl committed after its last trial finished")
            times.append(ct)
        rep.check(times == sorted(times), "log commits are in task order")
        try:
            cts = [int(x) for x in subprocess.run(["git", "log", "--format=%ct"], capture_output=True,
                                                  text=True, check=True).stdout.split()]
            rep.info(f"{len(cts)} commits so far, spanning {(max(cts) - min(cts)) / 60:.1f} min "
                     f"(commit RESULTS.txt next for the final one)")
        except (OSError, subprocess.CalledProcessError, ValueError):
            rep.info("could not read git log")
    else:
        rep.info("not inside a git repository - commit checks skipped")

    host = all_trials[0]["host"] if all_trials else {}
    print("\n" + "=" * 78)
    print(f"HOST {host.get('nodename')} | {host.get('system')} {host.get('release')} {host.get('machine')} | "
          f"cpus={host.get('cpu_count')} | python {host.get('python')}")
    print("S_scaled = p - alpha_p (p-1) (Gustafson, from measured serial fraction);  "
          "p*E_weak = empirical scaled speedup")
    print("=" * 78)
    for t in tables:
        print("\n" + t)
    print("\nOVERALL:", "PASS" if rep.fails == 0 else f"FAIL ({rep.fails} failed checks)")
    sys.exit(0 if rep.fails == 0 else 1)


if __name__ == "__main__":
    main()
