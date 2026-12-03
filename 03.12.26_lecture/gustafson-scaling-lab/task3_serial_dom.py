#!/usr/bin/env python3
"""Task 3 - Non-negligible serial aggregation & expanding alpha_p.

Parallel phase: each of p workers derives K1 candidate tuples from a 32-step SHA-256 hash
chain and keeps the ~1/16 whose low 4 bits are zero (local filter).
Serial phase (parent only): pack all p*K1/16 candidates, deterministic merge-sort, exact
deduplication, 28-bit-prefix collision detection (birthday collisions grow ~ (p*K1)^2) and a
neighbour cross-correlation (Hamming distance of sorted neighbours), folded into one SHA-256.

alpha_p = (T_setup + T_reduce) / Tp grows with p because the reduce works on p*K1 items while
the per-worker parallel work stays constant. K1 calibrated so T1(K1) ~ 150 s. 2 trials per p.
"""
import hashlib
import os
import time
from array import array
from concurrent.futures import ProcessPoolExecutor

import labutil as lu

TASK = "task3"
CHAIN = 32
KEEP_MASK = 0xF
KEY_BITS = 28
TRIALS = 2


def extract(seed_hex, k):
    seed = bytes.fromhex(seed_hex)
    sha = hashlib.sha256
    hashes, idxs = array("Q"), array("Q")
    keep = KEEP_MASK
    for i in range(k):
        d = sha(seed + i.to_bytes(8, "little")).digest()
        for _ in range(CHAIN - 1):
            d = sha(d).digest()
        h = int.from_bytes(d[:8], "little")
        if h & keep == 0:
            hashes.append(h)
            idxs.append(i)
    return hashes, idxs


def extract_worker(worker_id, seed_hex, k):
    t0 = lu.ns()
    hashes, idxs = extract(seed_hex, k)
    t1 = lu.ns()
    return {"worker_id": worker_id, "pid": os.getpid(), "K": k, "kept": len(hashes),
            "t_compute": lu.sec(t0, t1), "rusage_self": lu.rusage("self"),
            "hashes": hashes, "idxs": idxs}


def serial_reduce(res):
    packed = []
    ap = packed.append
    for r in sorted(res, key=lambda r: r["worker_id"]):
        base = r["worker_id"] << 32
        for h, i in zip(r["hashes"], r["idxs"]):
            ap((h << 36) | base | i)
    packed.sort()  # deterministic (Timsort = merge sort)
    shift = 64 - KEY_BITS
    rolling = hashlib.sha256()
    prev_h = prev_key = -1
    dups = collisions = uniq = 0
    ham_sum = 0
    ham_hist = [0] * 65
    for x in packed:
        h = x >> 36
        if h == prev_h:
            dups += 1
            continue
        key = h >> shift
        if key == prev_key:
            collisions += 1
        if prev_h >= 0:
            d = bin(h ^ prev_h).count("1")
            ham_hist[d] += 1
            ham_sum += d
        rolling.update(x.to_bytes(13, "little"))
        prev_h, prev_key = h, key
        uniq += 1
    rolling.update(f"{uniq}:{dups}:{collisions}:{ham_sum}".encode())
    return rolling.hexdigest(), {"n_candidates": len(packed), "n_unique": uniq, "n_duplicates": dups,
                                 "n_prefix_collisions": collisions,
                                 "mean_neighbour_hamming": ham_sum / max(1, uniq - 1)}


def run_trial(p, k1, seeds, trial, host):
    ru_s0, ru_c0 = lu.rusage("self"), lu.rusage("children")
    wall_start = time.time()
    t0 = lu.ns()
    ex = ProcessPoolExecutor(max_workers=p)
    warm = lu.warm_executor(ex, p)
    t1 = lu.ns()
    res = [f.result() for f in [ex.submit(extract_worker, w, seeds[w], k1) for w in range(p)]]
    t2 = lu.ns()
    digest, stats = serial_reduce(res)
    t3 = lu.ns()
    ex.shutdown(wait=True)
    t4 = lu.ns()
    workers = [{k: v for k, v in r.items() if k not in ("hashes", "idxs")} for r in res]
    rec = lu.trial_record(TASK, "trial", p, trial, wall_start, lu.phases_from_marks(t0, t1, t2, t3, t4),
                          ru_s0, ru_c0, workers, digest, w_ratio=p, host=host, extra_pids=warm)
    rec.update({"K1": k1, "chain": CHAIN, "key_bits": KEY_BITS})
    rec.update(stats)
    return rec


def main():
    args = lu.parse_args(__doc__)
    log = lu.prepare_log(args, "task3.jsonl")
    host = lu.host_info()
    target, probe_min = (2.0, 0.3) if args.smoke else (155.0, 4.0)
    seeds = [lu.seed_hex(w, "task3") for w in range(max(lu.P_VALUES))]
    lu.warn_cores(TASK, host)

    k = 2000
    while True:
        a = lu.ns(); extract(seeds[0], k); t = lu.sec(a, lu.ns())
        lu.say(TASK, f"probe K={k}: {t:.2f}s")
        if t >= probe_min:
            break
        k = int(k * max(2.0, 1.5 * probe_min / max(t, 1e-4)))
    k1 = max(1, round(k * target / t))
    lu.say(TASK, f"calibrated K1={k1}")
    lu.append_jsonl(log, lu.meta_record(TASK, host, {
        "chain": CHAIN, "keep_mask": KEEP_MASK, "key_bits": KEY_BITS, "trials": TRIALS, "K1": k1,
        "target_T1_s": target, "smoke": args.smoke, "calibration": {"K_probe": k, "probe_s": t}}))

    t1ref, trials = lu.T1Ref(), []
    for p in lu.P_VALUES:
        for j in range(1, TRIALS + 1):
            lu.say(TASK, f"p={p} trial {j}/{TRIALS}: {p * k1} records ...")
            rec = run_trial(p, k1, seeds, j, host)
            if p == 1:
                t1ref.add(None, rec["t_total"])
            lu.add_metrics(rec, t1ref.get(None))
            lu.append_jsonl(log, rec)
            trials.append(rec)
            lu.say(TASK, f"  Tp={rec['t_total']:.2f}s Treduce={rec['t_reduce']:.2f}s "
                         f"alpha={rec['alpha_p']:.5f} E={rec['E_weak']:.4f} S={rec['S_scaled']:.3f} "
                         f"collisions={rec['n_prefix_collisions']}")
    rows = lu.aggregate(trials)
    lu.append_jsonl(log, {"kind": "summary", "task": TASK, "K1": k1, "rows": rows, "wall_unix": time.time()})
    print(lu.ascii_table(rows, "Task 3 - serial-dominated aggregation"))
    print(f"\nDone. Now commit:  git add {log} && git commit -m 'Task 3: raw telemetry'")


if __name__ == "__main__":
    main()
