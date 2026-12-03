#!/usr/bin/env python3
"""Task 3 - Zero-copy SharedMemory + Barrier version of Task 2.

Same grid, kernel and step count as Task 2 (read from logs/task2.jsonl). Two SharedMemory
buffers A and B hold the whole grid; p persistent worker processes own contiguous row slices.
Step s: read from (A if s even else B), write own rows into the other buffer,
multiprocessing.Barrier(p).wait(), swap. Nothing is pickled per step; the remaining overhead is
barrier synchronization (measured per worker) and cache-line traffic at slice boundaries.
The final SHA-256 must equal Task 2's p=1 hash bit-for-bit. Prints e(p) of Task 3 vs Task 2.
"""
import multiprocessing as mp
import os
import time
from multiprocessing import shared_memory

import kfutil as kf
from task2_ipc import (P_VALUES, STEPS, TRIALS, calibrate, init_grid, relax_block, row_parts, run)

TASK = "task3"
BARRIER_TIMEOUT = 3600


def attach(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)  # Python >= 3.13
    except TypeError:
        return shared_memory.SharedMemory(name=name)


def shm_worker(names, rows, cols, lo, hi, steps, barrier, start_evt, q):
    cpu0, ru0 = time.process_time_ns(), kf.rusage("self")
    shms = [attach(n) for n in names]
    bufs = [s.buf[:rows * cols] for s in shms]
    q.put(("ready", os.getpid()))
    start_evt.wait()
    t_comp = t_bar = 0
    a0, a1 = (lo - 1) * cols, (hi + 1) * cols
    w0, w1 = lo * cols, hi * cols
    for s in range(steps):
        src, dst = bufs[s & 1], bufs[1 - (s & 1)]
        a = kf.ns()
        dst[w0:w1] = relax_block(bytes(src[a0:a1]), cols)  # read neighbours' rows in place, write own rows
        b = kf.ns()
        barrier.wait()
        t_comp += b - a
        t_bar += kf.ns() - b
    for b_ in bufs:
        b_.release()
    for s_ in shms:
        s_.close()
    q.put(("done", kf.worker_telemetry(cpu0, ru0, lo=lo, hi=hi, busy_ns=t_comp, barrier_wait_ns=t_bar)))


def shm_run(grid, rows, cols, steps, p):
    ctx = mp.get_context()
    size = rows * cols
    shms = [shared_memory.SharedMemory(create=True, size=size) for _ in range(2)]
    try:
        for s in shms:
            s.buf[:size] = grid
        barrier, start_evt, q = ctx.Barrier(p, timeout=BARRIER_TIMEOUT), ctx.Event(), ctx.Queue()
        procs = [ctx.Process(target=shm_worker,
                             args=([s.name for s in shms], rows, cols, lo, hi, steps, barrier, start_evt, q))
                 for lo, hi in row_parts(rows, p)]
        for pr in procs:
            pr.start()
        pids = [q.get(timeout=600)[1] for _ in range(p)]
        t_start = kf.ns()
        start_evt.set()
        workers = [q.get(timeout=BARRIER_TIMEOUT)[1] for _ in range(p)]
        t_par = kf.ns() - t_start
        final = bytes(shms[steps & 1].buf[:size])  # after `steps` swaps the result sits here
        for pr in procs:
            pr.join()
    finally:
        for s in shms:
            s.close()
            s.unlink()
    workers.sort(key=lambda w: w["lo"])
    stats = {"t_parallel_s": t_par / 1e9,
             "mean_barrier_wait_s": sum(w["barrier_wait_ns"] for w in workers) / p / 1e9,
             "max_barrier_wait_s": max(w["barrier_wait_ns"] for w in workers) / 1e9,
             "exitcodes": [pr.exitcode for pr in procs]}
    return final, workers, pids, stats


def main():
    args = kf.parse_args(__doc__)
    log = kf.prepare_log(args, "task3.jsonl")
    host = kf.host_info()
    t2_path = os.path.join(args.logdir, "task2.jsonl")
    t2 = kf.read_jsonl(t2_path) if os.path.exists(t2_path) else []
    t2_meta = next((r for r in t2 if r.get("kind") == "meta"), None)
    t2_trials = [r for r in t2 if r.get("kind") == "trial"]
    if t2_meta:
        rows, cols, steps = (t2_meta["params"][k] for k in ("rows", "cols", "steps"))
        ref = next(r["digest"] for r in t2_trials if r["p"] == 1)
        kf.say(TASK, f"using Task 2 grid {rows} x {cols}, {steps} steps; reference hash {ref[:16]}")
    else:
        kf.say(TASK, "WARNING: no Task 2 log found - calibrating standalone (hash parity cannot be checked)")
        cols = 128 if args.smoke else 2048
        rows, _ = calibrate(3.0 if args.smoke else 310.0, 0.3 if args.smoke else 3.0, cols)
        steps, ref = STEPS, None
    kf.append_jsonl(log, kf.meta_record(TASK, host, {"rows": rows, "cols": cols, "steps": steps,
                                                    "trials": TRIALS, "task2_reference_digest": ref,
                                                    "smoke": args.smoke}))
    grid0 = init_grid(rows, cols)
    trials, t1s = [], []
    for p in P_VALUES:
        for k in range(1, TRIALS + 1):
            mode = "serial" if p == 1 else "shm_barrier"
            kf.say(TASK, f"{mode} p={p} trial {k}/{TRIALS} ...")
            rec = run(mode, p, grid0, rows, cols, steps, k, host, task=TASK, runner=shm_run)
            if p == 1:
                t1s.append(rec["t_wall"])
            kf.add_metrics(rec, sum(t1s) / len(t1s))
            rec["hash_matches_p1"] = rec["digest"] == (trials[0]["digest"] if trials else rec["digest"])
            rec["hash_matches_task2"] = (rec["digest"] == ref) if ref else None
            kf.append_jsonl(log, rec); trials.append(rec)
            e = "-" if rec["e_kf"] is None else f"{rec['e_kf']:.4f}"
            kf.say(TASK, f"  Tp={rec['t_wall']:.2f}s S={rec['S']:.3f} e={e} "
                         f"task2-parity={'OK' if rec['hash_matches_task2'] else rec['hash_matches_task2']}")
    rows3 = kf.aggregate(trials)
    kf.append_jsonl(log, {"kind": "summary", "task": TASK, "rows": rows3, "wall_unix": time.time()})
    print(kf.ascii_table(rows3, "Task 3 - SharedMemory double buffer + Barrier(p)"))
    if t2_trials:
        rows2 = {r["p"]: r for r in kf.aggregate(t2_trials)}
        print("\nKarp-Flatt e(p): Task 2 (Pool.map IPC) vs Task 3 (SharedMemory)")
        print(" p | e_task2 | e_task3 | change")
        for r in rows3:
            if r["p"] > 1 and r["p"] in rows2:
                e2, e3 = rows2[r["p"]]["e"], r["e"]
                print(f" {r['p']} | {e2:7.4f} | {e3:7.4f} | {e3 - e2:+.4f}")
    print(f"\nDone. Commit now:  git add {log} && git commit -m 'Task 3 telemetry'")


if __name__ == "__main__":
    main()
