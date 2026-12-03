#!/usr/bin/env python3
"""Task 1 - Calibration & embarrassingly parallel weak scaling (Monte Carlo path integral).

Each worker simulates n Brownian trajectories W(t) on [0, 1] (64 steps) and estimates the
Feynman-Kac functional  E[exp(-lambda * integral_0^1 W(t)^2 dt)],  whose exact value is
1/sqrt(cosh(sqrt(2*lambda))), so every run also checks its own numerical correctness.

Weak scaling: N(p) = p * N1 trajectories on p workers (ProcessPoolExecutor), N1 calibrated
so that T1(N1) is in [180 s, 210 s]. 3 trials for each p in {1, 2, 4, 8}.
"""
import hashlib
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import labutil as lu

TASK = "task1"
STEPS = 64
LAM = 0.5
T_END = 1.0
EXACT = 1.0 / math.sqrt(math.cosh(math.sqrt(2.0 * LAM) * T_END))
TRIALS = 3


def mc_paths(seed_hex, n_paths):
    rng = random.Random(int(seed_hex, 16))
    gauss, exp = rng.gauss, math.exp
    dt = T_END / STEPS
    sdt = math.sqrt(dt)
    coef = LAM * 0.5 * dt  # trapezoid rule: integral ~ dt/2 * sum(W_k^2 + W_{k+1}^2)
    s = s2 = 0.0
    for _ in range(n_paths):
        w = w2 = integ = 0.0
        for _ in range(STEPS):
            w += sdt * gauss(0.0, 1.0)
            w2n = w * w
            integ += w2 + w2n
            w2 = w2n
        f = exp(-coef * integ)
        s += f
        s2 += f * f
    return s, s2


def mc_worker(worker_id, seed_hex, n_paths):
    t0 = lu.ns()
    s, s2 = mc_paths(seed_hex, n_paths)
    t1 = lu.ns()
    return {"worker_id": worker_id, "pid": os.getpid(), "n": n_paths, "seed_prefix": seed_hex[:16],
            "sum_hex": s.hex(), "sumsq_hex": s2.hex(), "t_compute": lu.sec(t0, t1),
            "rusage_self": lu.rusage("self")}


def run_trial(p, n1, seeds, trial, kind, host):
    ru_s0, ru_c0 = lu.rusage("self"), lu.rusage("children")
    wall_start = time.time()
    t0 = lu.ns()
    ex = ProcessPoolExecutor(max_workers=p)
    warm = lu.warm_executor(ex, p)
    t1 = lu.ns()
    futs = [ex.submit(mc_worker, w, seeds[w], n1) for w in range(p)]
    res = [f.result() for f in futs]
    t2 = lu.ns()
    # ---- global reduction (serial, parent)
    n_tot = sum(r["n"] for r in res)
    s = math.fsum(float.fromhex(r["sum_hex"]) for r in res)
    s2 = math.fsum(float.fromhex(r["sumsq_hex"]) for r in res)
    mean = s / n_tot
    var = max(s2 / n_tot - mean * mean, 0.0)
    h = hashlib.sha256()
    for r in sorted(res, key=lambda r: r["worker_id"]):
        h.update(f"{r['worker_id']}:{r['n']}:{r['sum_hex']}:{r['sumsq_hex']};".encode())
    h.update(mean.hex().encode())
    digest = h.hexdigest()
    t3 = lu.ns()
    ex.shutdown(wait=True)
    t4 = lu.ns()
    rec = lu.trial_record(TASK, kind, p, trial, wall_start, lu.phases_from_marks(t0, t1, t2, t3, t4),
                          ru_s0, ru_c0, res, digest, w_ratio=n_tot / n1, host=host, extra_pids=warm)
    rec.update({"N1": n1, "N_total": n_tot, "steps": STEPS, "estimate": mean,
                "stderr": math.sqrt(var / n_tot), "exact": EXACT, "abs_error": abs(mean - EXACT)})
    return rec


def main():
    args = lu.parse_args(__doc__)
    log = lu.prepare_log(args, "task1.jsonl")
    host = lu.host_info()
    target, lo, hi, probe_min = (2.0, 1.5, 3.0, 0.3) if args.smoke else (195.0, 180.0, 210.0, 3.0)
    seeds = [lu.seed_hex(w) for w in range(max(lu.P_VALUES))]
    lu.append_jsonl(log, lu.meta_record(TASK, host, {"steps": STEPS, "lambda": LAM, "trials": TRIALS,
                                                    "calib_window_s": [lo, hi], "smoke": args.smoke}))
    lu.warn_cores(TASK, host)

    # ---- calibration: probe in-process, extrapolate, then confirm with a real p=1 run
    n = 200
    while True:
        a = lu.ns(); mc_paths(seeds[0], n); t = lu.sec(a, lu.ns())
        lu.say(TASK, f"probe n={n}: {t:.2f}s")
        if t >= probe_min:
            break
        n = int(n * max(2.0, 1.5 * probe_min / max(t, 1e-4)))
    n1 = max(1, round(n * target / t))
    for attempt in range(1, 6):
        lu.say(TASK, f"calibration run {attempt}: p=1, N1={n1} (target {target:.0f}s) ...")
        rec = run_trial(1, n1, seeds, attempt, "calibration", host)
        lu.append_jsonl(log, rec)
        lu.say(TASK, f"  T1={rec['t_total']:.2f}s")
        if lo <= rec["t_total"] <= hi:
            break
        n1 = max(1, round(n1 * target / rec["t_total"]))
    else:
        lu.say(TASK, "WARNING: calibration window not hit after 5 attempts; continuing with last N1")
    lu.say(TASK, f"calibrated N1={n1}")

    # ---- weak-scaling trials
    t1ref, trials = lu.T1Ref(), []
    for p in lu.P_VALUES:
        for k in range(1, TRIALS + 1):
            lu.say(TASK, f"p={p} trial {k}/{TRIALS}: N={p * n1} ...")
            rec = run_trial(p, n1, seeds, k, "trial", host)
            if p == 1:
                t1ref.add(None, rec["t_total"])
            lu.add_metrics(rec, t1ref.get(None))
            lu.append_jsonl(log, rec)
            trials.append(rec)
            lu.say(TASK, f"  Tp={rec['t_total']:.2f}s alpha={rec['alpha_p']:.5f} "
                         f"E={rec['E_weak']:.4f} S={rec['S_scaled']:.3f} "
                         f"est={rec['estimate']:.6f} (exact {EXACT:.6f})")
    rows = lu.aggregate(trials)
    lu.append_jsonl(log, {"kind": "summary", "task": TASK, "N1": n1, "rows": rows, "wall_unix": time.time()})
    print(lu.ascii_table(rows, "Task 1 - Monte Carlo weak scaling"))
    print(f"\nDone. Now commit:  git add {log} && git commit -m 'Task 1: raw telemetry'")


if __name__ == "__main__":
    main()
