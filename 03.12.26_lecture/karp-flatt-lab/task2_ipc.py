#!/usr/bin/env python3
"""Task 2 - Serialization & IPC pipe saturation (stencil via Pool.map).

2D integer relaxation on an R x C uint8 grid stored as one flat bytes object, 500 steps:
    new[r][c] = (N + S + W + E + 4*centre) >> 3
Row 0 is held at 255 and row R-1 at 0 (Dirichlet); columns are clamped at the edges.

Parallel model: the interior rows are split into p contiguous slices. At EVERY step the parent
slices the grid (each slice plus one ghost row above and below), Pool.map pickles the slices to
the workers through pipes, the workers return their updated interior rows, and the parent joins
them into the next grid. All of this copying / pickle framing is overhead that a serial run does
not have, so e(p) climbs with p.

R is calibrated so the serial T1 ~ 300 s. p in {1, 2, 4, 8}, 3 trials each (p=1 is the serial
baseline). Task 3 reuses this module's kernel and grid size and must reproduce its hash.
"""
import hashlib
import multiprocessing as mp
import os
import random
import time

import kfutil as kf

TASK = "task2"
STEPS = 500
COLS = 2048
TRIALS = 3
P_VALUES = (1, 2, 4, 8)


def init_grid(rows, cols):
    rng = random.Random(int(kf.machine_seed("stencil"), 16))
    g = bytearray(rng.getrandbits(8) for _ in range(rows * cols))
    g[0:cols] = b"\xff" * cols
    g[(rows - 1) * cols:] = bytes(cols)
    return bytes(g)


def relax_block(block, cols):
    """block = ghost row + k interior rows + ghost row (bytes). Returns the k updated rows."""
    n = len(block) // cols
    out = []
    up, cur = block[0:cols], block[cols:2 * cols]
    for k in range(1, n - 1):
        down = block[(k + 1) * cols:(k + 2) * cols]
        left = cur[:1] + cur[:-1]
        right = cur[1:] + cur[-1:]
        out.append(bytes([(u + d + l + r + 4 * c) >> 3 for u, d, l, r, c in zip(up, down, left, right, cur)]))
        up, cur = cur, down
    return b"".join(out)


def row_parts(rows, p):
    """Split interior rows 1..rows-2 into p contiguous [lo, hi) ranges."""
    m = rows - 2
    return [(1 + m * k // p, 1 + m * (k + 1) // p) for k in range(p)]


def serial_run(grid, rows, cols, steps):
    top, bottom = grid[:cols], grid[(rows - 1) * cols:]
    for _ in range(steps):
        grid = top + relax_block(grid, cols) + bottom
    return grid


def ipc_task(args):
    block, cols = args
    t0 = kf.ns()
    out = relax_block(block, cols)
    return out, os.getpid(), kf.ns() - t0


def _worker_report(_):
    time.sleep(0.05)
    return {"pid": os.getpid(), "cpu_ns": time.process_time_ns(),
            "nvcsw": kf.rusage("self")["ru_nvcsw"], "nivcsw": kf.rusage("self")["ru_nivcsw"]}


def ipc_run(grid, rows, cols, steps, p):
    parts = row_parts(rows, p)
    top, bottom = grid[:cols], grid[(rows - 1) * cols:]
    busy, t_map, t_glue, bytes_out = {}, 0, 0, 0
    with mp.Pool(p) as pool:
        pids = set(pool.map(kf._pid, [0.05] * p, chunksize=1))
        for _ in range(steps):
            a = kf.ns()
            blocks = [(grid[(lo - 1) * cols:(hi + 1) * cols], cols) for lo, hi in parts]
            res = pool.map(ipc_task, blocks, chunksize=1)
            b = kf.ns()
            grid = top + b"".join(r[0] for r in res) + bottom
            c = kf.ns()
            for _, pid, bn in res:
                busy[pid] = busy.get(pid, 0) + bn
            t_map += b - a; t_glue += c - b
            bytes_out += sum(len(x[0]) for x in blocks)
        reports = pool.map(_worker_report, range(p), chunksize=1)
        pool.close(); pool.join()
    rep = {r["pid"]: r for r in reports}
    workers = [{"pid": pid, "busy_ns": bn, **{k: v for k, v in rep.get(pid, {}).items() if k != "pid"}}
               for pid, bn in sorted(busy.items())]
    stats = {"t_map_s": t_map / 1e9, "t_glue_s": t_glue / 1e9, "ipc_bytes_sent": bytes_out,
             "ipc_bytes_returned_est": (rows - 2) * cols * steps}
    return grid, workers, pids, stats


def run(mode, p, grid0, rows, cols, steps, trial, host, task=TASK, runner=None):
    tr = kf.Trial(task, "trial", mode, p, trial, host).start()
    if p == 1:
        cpu0, ru0 = time.process_time_ns(), kf.rusage("self")
        a = kf.ns()
        g = serial_run(grid0, rows, cols, steps)
        workers = [kf.worker_telemetry(cpu0, ru0, busy_ns=kf.ns() - a)]
        pids, stats = [os.getpid()], {}
    else:
        g, workers, pids, stats = (runner or ipc_run)(grid0, rows, cols, steps, p)
    rec = tr.finish(hashlib.sha256(g).hexdigest(), workers, pids, rows=rows, cols=cols, steps=steps)
    rec.update(stats)
    return rec


def calibrate(target, probe_min, cols):
    r = 34
    while True:
        g = init_grid(r, cols)
        a = kf.ns(); serial_run(g, r, cols, 3); t = kf.sec(a, kf.ns())
        if t >= probe_min:
            break
        r = int(r * max(2.0, 1.5 * probe_min / max(t, 1e-4)))
    per_row_step = t / (3 * (r - 2))
    return max(10, round(target / (STEPS * per_row_step)) + 2), {"R_probe": r, "probe_s": t,
                                                               "us_per_row_step": per_row_step * 1e6}


def main():
    args = kf.parse_args(__doc__)
    log = kf.prepare_log(args, "task2.jsonl")
    host = kf.host_info()
    cols = 128 if args.smoke else COLS
    target, probe_min = (3.0, 0.3) if args.smoke else (310.0, 3.0)
    rows, cal = calibrate(target, probe_min, cols)
    kf.say(TASK, f"calibrated grid {rows} x {cols} ({rows * cols / 2**20:.1f} MiB), {STEPS} steps")
    kf.append_jsonl(log, kf.meta_record(TASK, host, {"rows": rows, "cols": cols, "steps": STEPS,
                                                    "trials": TRIALS, "target_T1_s": target,
                                                    "smoke": args.smoke, "calibration": cal}))
    grid0 = init_grid(rows, cols)
    trials, t1s = [], []
    for p in P_VALUES:
        for k in range(1, TRIALS + 1):
            mode = "serial" if p == 1 else "pool_map"
            kf.say(TASK, f"{mode} p={p} trial {k}/{TRIALS} ...")
            rec = run(mode, p, grid0, rows, cols, STEPS, k, host)
            if p == 1:
                t1s.append(rec["t_wall"])
            kf.add_metrics(rec, sum(t1s) / len(t1s))
            rec["hash_matches_p1"] = rec["digest"] == trials[0]["digest"] if trials else True
            kf.append_jsonl(log, rec); trials.append(rec)
            e = "-" if rec["e_kf"] is None else f"{rec['e_kf']:.4f}"
            kf.say(TASK, f"  Tp={rec['t_wall']:.2f}s S={rec['S']:.3f} e={e} "
                         f"hash={'OK' if rec['hash_matches_p1'] else 'MISMATCH'} {rec['digest'][:16]}")
    rows_ = kf.aggregate(trials)
    kf.append_jsonl(log, {"kind": "summary", "task": TASK, "rows": rows_, "wall_unix": time.time()})
    print(kf.ascii_table(rows_, "Task 2 - stencil with Pool.map ghost-row exchange"))
    print(f"\nDone. Commit now:  git add {log} && git commit -m 'Task 2 telemetry'")


if __name__ == "__main__":
    main()
