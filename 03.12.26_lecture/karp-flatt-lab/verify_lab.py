#!/usr/bin/env python3
"""Hash verifier, runtime auditor & ASCII table generator for the Karp-Flatt lab.

Usage:  python3 verify_lab.py | tee RESULTS.txt
Checks every log: valid JSONL, required telemetry fields, every multi-worker hash == its p=1
baseline hash, Task 3 hash == Task 2 hash, chronological order, single host, total recorded
wall-clock >= 7000 s, and (inside git) that each log was committed after its last run, in order.
"""
import argparse
import os
import subprocess
import sys
import time

import kfutil as kf

TASKS = {
    "task1": "Task 1 - GIL: ThreadPoolExecutor vs ProcessPoolExecutor",
    "task2": "Task 2 - stencil, Pool.map ghost-row IPC",
    "task3": "Task 3 - stencil, SharedMemory + Barrier",
    "task4": "Task 4 - heavy-tailed Mandelbrot, chunksize regimes",
}
REQUIRED = ["task", "mode", "p", "trial", "parent_pid", "worker_pids", "wall_ns", "t_wall", "perf_start_ns",
            "perf_end_ns", "parent_cpu_ns", "parent_nvcsw", "parent_nivcsw", "digest", "workers", "host",
            "wall_start_unix", "wall_end_unix"]


class Rep:
    fails = 0

    def check(self, ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        self.fails += 0 if ok else 1
        return ok

    def info(self, msg):
        print(f"  [INFO] {msg}")


def git_added(path):
    try:
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", path],
                             capture_output=True, text=True, check=True).stdout.split()
        return int(out[-1]) if out else None
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--min-seconds", type=float, default=7000.0)
    a = ap.parse_args()
    rep = Rep()
    print("=" * 80)
    print("KARP-FLATT LAB - VERIFICATION REPORT")
    print(f"generated {time.strftime('%Y-%m-%d %H:%M:%S %Z')}  logdir={a.logdir}")
    print("=" * 80)

    timed, tables, hosts, last_end, data = [], [], set(), {}, {}
    for task, title in TASKS.items():
        path = os.path.join(a.logdir, f"{task}.jsonl")
        print(f"\n## {task}  ({path})")
        if not rep.check(os.path.exists(path), "log file exists"):
            continue
        try:
            recs = kf.read_jsonl(path)
        except ValueError as e:
            rep.check(False, f"valid JSONL ({e})")
            continue
        meta = next((r for r in recs if r.get("kind") == "meta"), None)
        rep.check(meta is not None, "meta record present")
        runs = [r for r in recs if r.get("kind") in ("trial", "calibration")]
        trials = [r for r in runs if r["kind"] == "trial"]
        data[task] = (meta, trials)
        miss = [(r.get("mode"), r.get("p"), k) for r in runs for k in REQUIRED if k not in r]
        if not rep.check(not miss, f"{len(trials)} trials + {len(runs) - len(trials)} calibration runs carry "
                                   f"all telemetry fields" + (f" (missing {miss[:4]})" if miss else "")):
            continue
        bad = [(r["mode"], r["p"], r["trial"]) for r in runs
               if r["wall_ns"] <= 0 or r["perf_end_ns"] - r["perf_start_ns"] != r["wall_ns"]
               or len(r["digest"]) != 64 or not r["worker_pids"]
               or abs((r["wall_end_unix"] - r["wall_start_unix"]) - r["t_wall"]) > 2 + 0.02 * r["t_wall"]]
        rep.check(not bad, "timers, wall clock, PIDs and digests consistent" + (f" (bad {bad[:4]})" if bad else ""))
        base = [r for r in trials if r["p"] == 1]
        rep.check(len({r["digest"] for r in base}) == 1, f"{len(base)} p=1 baseline runs share one digest")
        if base:
            ref = base[0]["digest"]
            multi = [r for r in trials if r["p"] > 1]
            wrong = [(r["mode"], r["p"], r["trial"]) for r in multi if r["digest"] != ref]
            rep.check(not wrong, f"all {len(multi)} multi-worker hashes match the p=1 baseline {ref[:16]}..."
                      + (f" (mismatch {wrong[:4]})" if wrong else ""))
        starts = [r["wall_start_unix"] for r in runs]
        rep.check(starts == sorted(starts), "runs recorded in chronological order")
        if task == "task1" and meta:
            prm = meta["params"]
            rep.info(f"calibrated N={prm['N']}, sweep N={prm['N_sweep']} ({prm['sweep_reason']})")
            cal = [r["t_wall"] for r in runs if r["kind"] == "calibration"]
            rep.check(any(prm["calib_window_s"][0] <= t <= prm["calib_window_s"][1] for t in cal),
                      f"calibration T1(N) inside {prm['calib_window_s']} s (runs: {[round(t, 1) for t in cal]})")
        tot = sum(r["t_wall"] for r in runs)
        rep.info(f"recorded wall-clock {tot:.1f}s ({tot / 60:.1f} min)")
        timed += runs
        hosts |= {r["host"]["nodename"] for r in runs}
        last_end[task] = max(r["wall_end_unix"] for r in runs) if runs else 0
        tables.append(kf.ascii_table(sorted(kf.aggregate(trials), key=lambda r: (r["p"] > 1, r["mode"], r["p"])), title))

    print("\n## cross-task")
    if "task2" in data and "task3" in data and data["task2"][1] and data["task3"][1]:
        d2 = next(r["digest"] for r in data["task2"][1] if r["p"] == 1)
        d3 = {r["digest"] for r in data["task3"][1]}
        rep.check(d3 == {d2}, f"Task 3 converged grid hash == Task 2 hash bit-for-bit ({d2[:16]}...)")
        m2, m3 = data["task2"][0]["params"], data["task3"][0]["params"]
        rep.check((m2["rows"], m2["cols"], m2["steps"]) == (m3["rows"], m3["cols"], m3["steps"]),
                  "Task 3 used the same grid and step count as Task 2")
    total = sum(r["t_wall"] for r in timed)
    rep.check(total >= a.min_seconds, f"total recorded wall-clock {total:.1f}s ({total / 60:.1f} min) "
                                      f">= {a.min_seconds:.0f}s")
    rep.check(len(hosts) == 1, f"single host: {sorted(hosts)}")
    order = [last_end[t] for t in TASKS if t in last_end]
    rep.check(order == sorted(order), "tasks ran in order 1 -> 4")
    if os.path.isdir(".git"):
        cts = []
        for t in TASKS:
            ct = git_added(os.path.join(a.logdir, f"{t}.jsonl"))
            if ct is None:
                rep.info(f"{t}.jsonl not committed yet")
                continue
            rep.check(ct >= int(last_end.get(t, 0)), f"{t}.jsonl committed after its last run finished")
            cts.append(ct)
        rep.check(cts == sorted(cts), "log commits in task order")
        try:
            allc = [int(x) for x in subprocess.run(["git", "log", "--format=%ct"], capture_output=True,
                                                   text=True, check=True).stdout.split()]
            rep.info(f"{len(allc)} commits so far spanning {(max(allc) - min(allc)) / 60:.1f} min "
                     f"(commit RESULTS.txt next)")
        except (OSError, subprocess.CalledProcessError, ValueError):
            pass
    else:
        rep.info("not a git repository - commit checks skipped")

    h = timed[0]["host"] if timed else {}
    print("\n" + "=" * 80)
    print(f"HOST {h.get('nodename')} | {h.get('system')} {h.get('release')} {h.get('machine')} | "
          f"cpus={h.get('cpu_count')} | python {h.get('python')} | GIL {'on' if h.get('gil_enabled', True) else 'off'}")
    print("S(p) = T1/Tp   E(p) = S/p   e(p) = (p*Tp - T1) / (T1*(p-1))   (T1 = mean serial p=1 time per task)")
    print("=" * 80)
    for t in tables:
        print("\n" + t)
    print("\nOVERALL:", "PASS" if rep.fails == 0 else f"FAIL ({rep.fails} failed checks)")
    sys.exit(0 if rep.fails == 0 else 1)


if __name__ == "__main__":
    main()
