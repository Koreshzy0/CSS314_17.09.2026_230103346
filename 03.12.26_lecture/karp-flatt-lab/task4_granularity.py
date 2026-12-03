#!/usr/bin/env python3
"""Task 4 - Skewed workload & granularity tuning (Mandelbrot escape times).

M = W x H points on the asymmetric region Re in [-2.0, 0.6], Im in [-0.15, 1.15], processed in
row-major order from Im = -0.15 upwards. Escape-time cost is heavy-tailed: most points escape
in a few iterations, points inside the set run the full MAX_ITER = 20000, and the expensive
points cluster in the first rows. That makes static contiguous chunks badly unbalanced.

Serial T1 calibrated to ~240 s (2 trials). Then p in {4, 8} under four chunking regimes of
Pool.imap: static (ceil(M/p)), medium (M // (8p)), small (M // (64p)) and fine-grained dynamic
dispatch (chunksize = 1). Per-worker busy time gives the load-imbalance ratio max/mean.
The SHA-256 of the escape-count array must equal the serial hash in every run.
"""
import hashlib
import math
import multiprocessing as mp
import os
import time
from array import array

import kfutil as kf

TASK = "task4"
RE0, RE1, IM0, IM1 = -2.0, 0.6, -0.15, 1.15
MAX_ITER = 20000
P_VALUES = (4, 8)
TRIALS_SERIAL = 2
_W = _H = 0


def _init(w, h):
    global _W, _H
    _W, _H = w, h


def escape(i):
    x, y = i % _W, i // _W
    cr = RE0 + (x + 0.5) * (RE1 - RE0) / _W
    ci = IM0 + (y + 0.5) * (IM1 - IM0) / _H
    zr = zi = 0.0
    for n in range(MAX_ITER):
        zr2, zi2 = zr * zr, zi * zi
        if zr2 + zi2 > 4.0:
            return n
        zi = 2.0 * zr * zi + ci
        zr = zr2 - zi2 + cr
    return MAX_ITER


def timed_escape(i):
    t0 = kf.ns()
    n = escape(i)
    return n, os.getpid(), kf.ns() - t0


def _report(_):
    time.sleep(0.05)
    ru = kf.rusage("self")
    return {"pid": os.getpid(), "cpu_ns": time.process_time_ns(), "nvcsw": ru["ru_nvcsw"], "nivcsw": ru["ru_nivcsw"]}


def regimes(m, p):
    return [("static", math.ceil(m / p)), ("medium", max(1, m // (8 * p))),
            ("small", max(1, m // (64 * p))), ("fine", 1)]


def serial(w, h, trial, host):
    _init(w, h)
    tr = kf.Trial(TASK, "trial", "serial", 1, trial, host).start()
    cpu0, ru0 = time.process_time_ns(), kf.rusage("self")
    a = kf.ns()
    counts = array("I", (escape(i) for i in range(w * h)))
    tel = kf.worker_telemetry(cpu0, ru0, busy_ns=kf.ns() - a, tasks=w * h)
    rec = tr.finish(hashlib.sha256(counts.tobytes()).hexdigest(), [tel], [os.getpid()],
                    W=w, H=h, M=w * h, chunksize=None)
    rec["mean_iter"] = sum(counts) / len(counts)
    rec["frac_max_iter"] = counts.count(MAX_ITER) / len(counts)
    return rec


def parallel(w, h, p, regime, cs, host):
    m = w * h
    tr = kf.Trial(TASK, "trial", regime, p, 1, host).start()
    counts = array("I")
    busy, ntask = {}, {}
    with mp.Pool(p, initializer=_init, initargs=(w, h)) as pool:
        pids = set(pool.map(kf._pid, [0.05] * p, chunksize=1))
        a = kf.ns()
        for n, pid, bn in pool.imap(timed_escape, range(m), chunksize=cs):
            counts.append(n)
            busy[pid] = busy.get(pid, 0) + bn
            ntask[pid] = ntask.get(pid, 0) + 1
        t_comp = kf.ns() - a
        rep = {r["pid"]: r for r in pool.map(_report, range(p), chunksize=1)}
        pool.close(); pool.join()
    workers = [{"pid": pid, "busy_ns": bn, "tasks": ntask[pid],
                **{k: v for k, v in rep.get(pid, {}).items() if k != "pid"}} for pid, bn in sorted(busy.items())]
    bs = [w_["busy_ns"] for w_ in workers] + [0] * (p - len(workers))  # idle workers count as 0
    rec = tr.finish(hashlib.sha256(counts.tobytes()).hexdigest(), workers, pids,
                    W=w, H=h, M=m, chunksize=cs, n_chunks=math.ceil(m / cs))
    rec["t_compute_s"] = t_comp / 1e9
    rec["imbalance_max_over_mean"] = max(bs) / (sum(bs) / p)
    return rec


def main():
    args = kf.parse_args(__doc__)
    log = kf.prepare_log(args, "task4.jsonl")
    host = kf.host_info()
    target, probe_min = (3.0, 0.3) if args.smoke else (250.0, 3.0)
    w, h = 40, 20
    while True:
        _init(w, h)
        a = kf.ns()
        for i in range(w * h):
            escape(i)
        t = kf.sec(a, kf.ns())
        kf.say(TASK, f"probe {w}x{h}: {t:.2f}s")
        if t >= probe_min:
            break
        f = max(1.5, math.sqrt(1.5 * probe_min / max(t, 1e-4)))
        w, h = int(w * f), int(h * f)
    s = math.sqrt(target / t)
    W, H = max(4, round(w * s)), max(2, round(h * s))
    kf.say(TASK, f"calibrated grid {W} x {H} = {W * H} tasks, MAX_ITER={MAX_ITER}")
    kf.append_jsonl(log, kf.meta_record(TASK, host, {
        "region": [RE0, RE1, IM0, IM1], "max_iter": MAX_ITER, "W": W, "H": H, "M": W * H,
        "regimes": {str(p): regimes(W * H, p) for p in P_VALUES}, "target_T1_s": target,
        "smoke": args.smoke, "calibration": {"probe_W": w, "probe_H": h, "probe_s": t}}))

    trials, t1s = [], []
    for k in range(1, TRIALS_SERIAL + 1):
        kf.say(TASK, f"serial p=1 trial {k}/{TRIALS_SERIAL} ...")
        rec = serial(W, H, k, host)
        t1s.append(rec["t_wall"])
        kf.add_metrics(rec, sum(t1s) / len(t1s))
        kf.append_jsonl(log, rec); trials.append(rec)
        kf.say(TASK, f"  T1={rec['t_wall']:.2f}s mean_iter={rec['mean_iter']:.0f} "
                     f"inside-set={100 * rec['frac_max_iter']:.1f}%")
    t1, ref = sum(t1s) / len(t1s), trials[0]["digest"]
    for p in P_VALUES:
        for regime, cs in regimes(W * H, p):
            kf.say(TASK, f"p={p} {regime} (chunksize={cs}) ...")
            rec = kf.add_metrics(parallel(W, H, p, regime, cs, host), t1)
            rec["hash_matches_p1"] = rec["digest"] == ref
            kf.append_jsonl(log, rec); trials.append(rec)
            kf.say(TASK, f"  Tp={rec['t_wall']:.2f}s S={rec['S']:.3f} e={rec['e_kf']:.4f} "
                         f"imbalance={rec['imbalance_max_over_mean']:.2f} "
                         f"hash={'OK' if rec['hash_matches_p1'] else 'MISMATCH'}")
    rows = kf.aggregate(trials)
    kf.append_jsonl(log, {"kind": "summary", "task": TASK, "rows": rows, "wall_unix": time.time()})
    print(kf.ascii_table(rows, "Task 4 - chunksize sensitivity on a heavy-tailed workload"))
    print(f"\nDone. Commit now:  git add {log} && git commit -m 'Task 4 telemetry'")


if __name__ == "__main__":
    main()
