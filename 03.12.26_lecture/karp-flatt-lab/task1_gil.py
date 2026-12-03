#!/usr/bin/env python3
"""Task 1 - Calibration & GIL vs. process isolation.

Kernel (pure Python, holds the GIL): for every work unit i
  1. proof-of-work style modular chain: x <- x^65537 mod (2^127 - 1), 48 rounds,
     starting from sha256(f"{nodename}:{login}") XOR i;
  2. prime-gap sieve over a 1536-number window starting at 10^9 + (x mod 10^9),
     reporting the prime count and the maximal prime gap in the window.
The per-unit results (x mod 2^64, #primes, max gap) are hashed in unit order, so the SHA-256
is identical for any partitioning.

Phase A: calibrate N so the serial run T1(N) is in [720 s, 900 s].
Phase B: on the sweep workload (N/4 by default, see --full-sweep) run p=1 serially (3 trials),
then ThreadPoolExecutor and ProcessPoolExecutor for p in {2, 4, 8} (3 trials each).
Threads serialize on the GIL (e(p) -> 1), processes scale (e(p) small and ~constant).
"""
import hashlib
import os
import threading
import time
from array import array
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import kfutil as kf

TASK = "task1"
M127 = (1 << 127) - 1
ROUNDS = 48
WINDOW = 1536
BASE0 = 10 ** 9
TRIALS = 3
P_SWEEP = (2, 4, 8)


def _small_primes(limit):
    s = bytearray(b"\x01") * (limit + 1)
    s[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytes(len(range(i * i, limit + 1, i)))
    return [i for i in range(limit + 1) if s[i]]


SMALL_PRIMES = _small_primes(int((2 * BASE0 + WINDOW) ** 0.5) + 1)
ZEROS = bytes(WINDOW)


def work_range(seed_int, lo, hi):
    out = array("Q")
    primes, zeros, W = SMALL_PRIMES, ZEROS, WINDOW
    for i in range(lo, hi):
        x = (seed_int ^ (i * 0x9E3779B97F4A7C15)) % M127 or 1
        for _ in range(ROUNDS):
            x = pow(x, 65537, M127)
        base = BASE0 + x % BASE0
        sv = bytearray(b"\x01") * W
        for q in primes:
            st = (-base) % q
            if st < W:
                sv[st::q] = zeros[:(W - 1 - st) // q + 1]
        cnt = gap = 0
        prev = -1
        k = sv.find(1)
        while k != -1:
            cnt += 1
            if prev >= 0 and k - prev > gap:
                gap = k - prev
            prev = k
            k = sv.find(1, k + 1)
        out.append(x & 0xFFFFFFFFFFFFFFFF)
        out.append(cnt)
        out.append(gap)
    return out


def chunk_task(seed_int, lo, hi):
    cpu0, ru0, th0 = time.process_time_ns(), kf.rusage("self"), time.thread_time_ns()
    t0 = kf.ns()
    out = work_range(seed_int, lo, hi)
    busy = kf.ns() - t0
    tel = kf.worker_telemetry(cpu0, ru0, lo=lo, hi=hi, busy_ns=busy,
                              thread_native_id=threading.get_native_id(),
                              thread_cpu_ns=time.thread_time_ns() - th0)
    return out.tobytes(), tel


def chunks(n, p):
    return [(n * k // p, n * (k + 1) // p) for k in range(p)]


def run(mode, p, n, seed_int, trial, host, kind="trial"):
    tr = kf.Trial(TASK, kind, mode, p, trial, host).start()
    h = hashlib.sha256()
    if mode == "serial":
        data, tel = chunk_task(seed_int, 0, n)
        h.update(data)
        workers, pids = [tel], [os.getpid()]
    else:
        Ex = ThreadPoolExecutor if mode == "thread" else ProcessPoolExecutor
        with Ex(max_workers=p) as ex:
            res = list(ex.map(chunk_task, [seed_int] * p, *zip(*chunks(n, p))))
        for data, _ in res:
            h.update(data)
        workers = [t for _, t in res]
        pids = []
    rec = tr.finish(h.hexdigest(), workers, pids, N=n)
    rec["distinct_worker_threads"] = len({(w["pid"], w["thread_native_id"]) for w in workers})
    return rec


def main():
    args = kf.parse_args(__doc__, lambda ap: ap.add_argument(
        "--full-sweep", action="store_true",
        help="use the full calibrated N (not N/4) for the p-sweep (thread runs then take ~T1 each)"))
    log = kf.prepare_log(args, "task1.jsonl")
    host = kf.host_info()
    seed_hex = kf.machine_seed()
    seed_int = int(seed_hex, 16)
    target, lo, hi, probe_min = (4.0, 3.0, 5.0, 0.5) if args.smoke else (840.0, 720.0, 900.0, 5.0)
    cores = kf.usable_cores(host)
    kf.say(TASK, f"seed={seed_hex[:16]}... cores={cores} GIL={'on' if host['gil_enabled'] else 'off'}")

    # ---- Phase A: calibration
    n = 50
    while True:
        a = kf.ns(); work_range(seed_int, 0, n); t = kf.sec(a, kf.ns())
        kf.say(TASK, f"probe N={n}: {t:.2f}s")
        if t >= probe_min:
            break
        n = int(n * max(2.0, 1.5 * probe_min / max(t, 1e-4)))
    N = max(8, round(n * target / t))
    calib = []
    for attempt in range(1, 4):
        kf.say(TASK, f"calibration run {attempt}: serial p=1, N={N} (target {target:.0f}s) ...")
        rec = run("serial", 1, N, seed_int, attempt, host, kind="calibration")
        calib.append(rec)
        kf.say(TASK, f"  T1(N)={rec['t_wall']:.1f}s")
        if lo <= rec["t_wall"] <= hi:
            break
        N = max(8, round(N * target / rec["t_wall"]))
    n_sweep = N if args.full_sweep else max(8, N // 4)
    reason = ("--full-sweep" if args.full_sweep else
              f"N/4 sub-workload ({'fewer than 8 cores' if cores < 8 else 'keeps the 21-run sweep inside the time plan'})")
    kf.append_jsonl(log, kf.meta_record(TASK, host, {
        "rounds": ROUNDS, "window": WINDOW, "N": N, "N_sweep": n_sweep, "sweep_reason": reason,
        "trials": TRIALS, "calib_window_s": [lo, hi], "seed_prefix": seed_hex[:16], "smoke": args.smoke}))
    for r in calib:
        kf.append_jsonl(log, r)
    kf.say(TASK, f"calibrated N={N}; sweep workload N_sweep={n_sweep} ({reason})")

    # ---- Phase B: sweep
    t1_runs, trials = [], []
    for k in range(1, TRIALS + 1):
        kf.say(TASK, f"serial p=1 trial {k}/{TRIALS} (N_sweep) ...")
        rec = run("serial", 1, n_sweep, seed_int, k, host)
        t1_runs.append(rec["t_wall"])
        kf.add_metrics(rec, sum(t1_runs) / len(t1_runs))
        kf.append_jsonl(log, rec); trials.append(rec)
        kf.say(TASK, f"  T1={rec['t_wall']:.2f}s digest={rec['digest'][:16]}")
    t1 = sum(t1_runs) / len(t1_runs)
    base_digest = trials[0]["digest"]
    for p in P_SWEEP:
        for mode in ("thread", "process"):
            for k in range(1, TRIALS + 1):
                kf.say(TASK, f"{mode} p={p} trial {k}/{TRIALS} ...")
                rec = kf.add_metrics(run(mode, p, n_sweep, seed_int, k, host), t1)
                rec["hash_matches_p1"] = rec["digest"] == base_digest
                kf.append_jsonl(log, rec); trials.append(rec)
                kf.say(TASK, f"  Tp={rec['t_wall']:.2f}s S={rec['S']:.3f} E={rec['E']:.3f} "
                             f"e={rec['e_kf']:.4f} hash={'OK' if rec['hash_matches_p1'] else 'MISMATCH'}")
    rows = kf.aggregate(trials)
    kf.append_jsonl(log, {"kind": "summary", "task": TASK, "rows": rows, "wall_unix": time.time()})
    print(kf.ascii_table(rows, "Task 1 - GIL (threads) vs processes"))
    print(f"\nDone. Commit now:  git add {log} && git commit -m 'Task 1 telemetry'")


if __name__ == "__main__":
    main()
