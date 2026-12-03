#!/usr/bin/env python3
"""Task 2 - Memory bandwidth & cache contention under weak scaling.

Each worker allocates a PRIVATE array('Q') of M1 64-bit integers (well beyond per-core L2)
and performs 40 pseudo-random-stride read-modify-write sweeps over it. The stride is large and
coprime with M1, so each sweep touches every element exactly once in a cache-hostile order.

Weak scaling: total footprint p * M1 across p workers; M1 calibrated so T1(M1) ~ 150 s.
There is no algorithmic serial work (alpha_p ~ 0), so any rise of Tp with p comes from shared
L3 / DRAM / scheduler contention. 2 trials for each p in {1, 2, 4, 8}.
"""
import hashlib
import math
import os
import time
from array import array
from concurrent.futures import ProcessPoolExecutor

import labutil as lu

TASK = "task2"
SWEEPS = 40
TRIALS = 2
MIX = 0xBF58476D1CE4E5B9
MASK = (1 << 64) - 1


def pick_stride(seed, m):
    s = (m // 3 + seed % max(1, m // 3)) | 1
    while math.gcd(s, m) != 1:
        s += 2
    return s % m or 1


def membw_kernel(seed_hex, m, sweeps):
    seed = int(seed_hex, 16)
    ta = lu.ns()
    buf = array("Q", range(m))
    tb = lu.ns()
    stride = pick_stride(seed, m)
    idx = seed % m
    mix, mask = MIX, MASK
    for s in range(sweeps):
        for _ in range(m):
            v = buf[idx]
            buf[idx] = ((v ^ (v >> 29)) * mix + idx + s) & mask
            idx += stride
            if idx >= m:
                idx -= m
    tc = lu.ns()
    digest = hashlib.sha256(buf).hexdigest()
    td = lu.ns()
    return {"stride": stride, "digest": digest, "t_alloc": lu.sec(ta, tb),
            "t_sweep": lu.sec(tb, tc), "t_hash": lu.sec(tc, td)}


def membw_worker(worker_id, seed_hex, m, sweeps):
    r = membw_kernel(seed_hex, m, sweeps)
    moved = 16 * m * sweeps  # 8 B read + 8 B write per element per sweep
    r.update({"worker_id": worker_id, "pid": os.getpid(), "M": m, "bytes_buffer": 8 * m,
              "bytes_moved": moved, "eff_MBps": moved / r["t_sweep"] / 1e6,
              "rusage_self": lu.rusage("self")})
    return r


def run_trial(p, m1, seeds, trial, host):
    ru_s0, ru_c0 = lu.rusage("self"), lu.rusage("children")
    wall_start = time.time()
    t0 = lu.ns()
    ex = ProcessPoolExecutor(max_workers=p)
    warm = lu.warm_executor(ex, p)
    t1 = lu.ns()
    res = [f.result() for f in [ex.submit(membw_worker, w, seeds[w], m1, SWEEPS) for w in range(p)]]
    t2 = lu.ns()
    h = hashlib.sha256()
    for r in sorted(res, key=lambda r: r["worker_id"]):
        h.update(f"{r['worker_id']}:{r['M']}:{r['digest']};".encode())
    digest = h.hexdigest()
    agg_bw = sum(r["bytes_moved"] for r in res) / max(r["t_sweep"] for r in res) / 1e6
    t3 = lu.ns()
    ex.shutdown(wait=True)
    t4 = lu.ns()
    rec = lu.trial_record(TASK, "trial", p, trial, wall_start, lu.phases_from_marks(t0, t1, t2, t3, t4),
                          ru_s0, ru_c0, res, digest, w_ratio=p, host=host, extra_pids=warm)
    rec.update({"M1": m1, "sweeps": SWEEPS, "footprint_bytes": 8 * m1 * p,
                "aggregate_MBps": agg_bw,
                "mean_worker_t_sweep": sum(r["t_sweep"] for r in res) / p,
                "max_worker_t_sweep": max(r["t_sweep"] for r in res)})
    return rec


def main():
    args = lu.parse_args(__doc__)
    log = lu.prepare_log(args, "task2.jsonl")
    host = lu.host_info()
    target, m_probe, probe_sweeps = (2.0, 1 << 16, 2) if args.smoke else (155.0, 1 << 22, 3)
    seeds = [lu.seed_hex(w, "task2") for w in range(max(lu.P_VALUES))]
    lu.warn_cores(TASK, host)

    # ---- calibration (in-process probe, linear in M * sweeps)
    a = lu.ns(); pr = membw_kernel(seeds[0], m_probe, probe_sweeps); t = lu.sec(a, lu.ns())
    per_elem_sweep = pr["t_sweep"] / (m_probe * probe_sweeps)
    per_elem_fixed = (pr["t_alloc"] + pr["t_hash"]) / m_probe
    m1 = int(target / (per_elem_sweep * SWEEPS + per_elem_fixed))
    lu.say(TASK, f"probe M={m_probe} x {probe_sweeps} sweeps: {t:.2f}s "
                 f"({per_elem_sweep * 1e9:.1f} ns/elem/sweep) -> M1={m1} ({8 * m1 / 2**20:.0f} MiB/worker)")
    phys = host["phys_mem_bytes"]
    if phys and 8 * m1 * max(lu.P_VALUES) > 0.5 * phys:
        cap = int(0.5 * phys / (8 * max(lu.P_VALUES)))
        lu.say(TASK, f"WARNING: p=8 footprint would exceed 50% of RAM; capping M1 {m1} -> {cap} "
                     f"(T1 will be shorter than {target:.0f}s)")
        m1 = cap
    lu.append_jsonl(log, lu.meta_record(TASK, host, {
        "sweeps": SWEEPS, "trials": TRIALS, "M1": m1, "target_T1_s": target, "smoke": args.smoke,
        "calibration": {"M_probe": m_probe, "probe_sweeps": probe_sweeps, "probe_s": t,
                        "ns_per_elem_sweep": per_elem_sweep * 1e9}}))

    t1ref, trials = lu.T1Ref(), []
    for p in lu.P_VALUES:
        for k in range(1, TRIALS + 1):
            lu.say(TASK, f"p={p} trial {k}/{TRIALS}: footprint {8 * m1 * p / 2**20:.0f} MiB ...")
            rec = run_trial(p, m1, seeds, k, host)
            if p == 1:
                t1ref.add(None, rec["t_total"])
            lu.add_metrics(rec, t1ref.get(None))
            lu.append_jsonl(log, rec)
            trials.append(rec)
            lu.say(TASK, f"  Tp={rec['t_total']:.2f}s alpha={rec['alpha_p']:.5f} E={rec['E_weak']:.4f} "
                         f"aggBW={rec['aggregate_MBps']:.0f} MB/s")
    rows = lu.aggregate(trials)
    lu.append_jsonl(log, {"kind": "summary", "task": TASK, "M1": m1, "rows": rows, "wall_unix": time.time()})
    print(lu.ascii_table(rows, "Task 2 - memory-bound weak scaling"))
    print(f"\nDone. Now commit:  git add {log} && git commit -m 'Task 2: raw telemetry'")


if __name__ == "__main__":
    main()
