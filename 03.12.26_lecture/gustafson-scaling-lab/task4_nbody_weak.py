#!/usr/bin/env python3
"""Task 4 - Iso-work N-body weak scaling, N(p) = round(sqrt(p) * N1).

Direct all-pairs softened gravity, 25 timesteps of semi-implicit Euler. Total pair work is
N(p)^2 ~ p * N1^2, so each of the p workers (owning N/p particles) does ~N1^2 pairs per step.

Two state-exchange mechanisms:
  ipc : multiprocessing.Pool.map - full coordinate arrays are pickled to every worker each
        step, forces are pickled back, the parent integrates (serial reduce per step).
  shm : multiprocessing.shared_memory.SharedMemory + Barrier(p) - persistent workers read the
        shared positions (no serialization), compute forces, Barrier, update their own slice
        in place, Barrier. The parent only spawns, starts and hashes the final state.
Both use identical floating-point operation order, so the final SHA-256 must match per p.
N1 calibrated so T1(N1) ~ 160 s.
"""
import hashlib
import math
import multiprocessing as mp
import os
import random
import time
from array import array
from multiprocessing import shared_memory

import labutil as lu

TASK = "task4"
STEPS = 25
DT = 1e-3
EPS2 = 1e-3
BARRIER_TIMEOUT = 3600


def n_for(p, n1):
    return int(round(math.sqrt(p) * n1))


def bounds(n, p):
    return [(n * k // p, n * (k + 1) // p) for k in range(p)]


def init_state(n):
    rng = random.Random(int(lu.seed_hex("state", f"task4:n={n}"), 16))
    pos = array("d", [rng.uniform(-1.0, 1.0) for _ in range(3 * n)])  # [x..., y..., z...]
    vel = array("d", [rng.gauss(0.0, 0.05) for _ in range(3 * n)])
    mass = array("d", [rng.uniform(0.5, 1.5) / n for _ in range(n)])
    return pos, vel, mass


def accel_chunk(xs, ys, zs, ms, lo, hi):
    eps2, sqrt = EPS2, math.sqrt
    bodies = list(zip(xs, ys, zs, ms))
    ax, ay, az = [], [], []
    for i in range(lo, hi):
        xi, yi, zi = xs[i], ys[i], zs[i]
        sx = sy = sz = 0.0
        for xj, yj, zj, mj in bodies:  # j == i contributes exactly 0 (dx = dy = dz = 0)
            dx = xj - xi
            dy = yj - yi
            dz = zj - zi
            r2 = dx * dx + dy * dy + dz * dz + eps2
            inv = mj / (r2 * sqrt(r2))
            sx += dx * inv
            sy += dy * inv
            sz += dz * inv
        ax.append(sx); ay.append(sy); az.append(sz)
    return ax, ay, az


def integrate(pos, vel, n, lo, hi, ax, ay, az):
    """Identical arithmetic for both variants (pos/vel: array('d') or memoryview 'd')."""
    for k, i in enumerate(range(lo, hi)):
        for off, a in ((0, ax), (n, ay), (2 * n, az)):
            j = off + i
            v = vel[j] + a[k] * DT
            vel[j] = v
            pos[j] = pos[j] + v * DT


def state_digest(pos_bytes, vel_bytes):
    return hashlib.sha256(pos_bytes + vel_bytes).hexdigest()


# ------------------------------------------------------------------ variant (a): Pool.map IPC
def ipc_task(args):
    xs, ys, zs, ms, lo, hi = args
    t0 = lu.ns()
    ax, ay, az = accel_chunk(xs.tolist(), ys.tolist(), zs.tolist(), ms.tolist(), lo, hi)
    return lo, hi, array("d", ax), array("d", ay), array("d", az), os.getpid(), lu.sec(t0, lu.ns())


def run_ipc(p, n, n1, trial, host):
    pos, vel, mass = init_state(n)
    ru_s0, ru_c0 = lu.rusage("self"), lu.rusage("children")
    wall_start = time.time()
    t0 = lu.ns()
    pool = mp.Pool(p)
    warm = sorted(set(pool.map(lu._warm_pid, [0.05] * p, chunksize=1)))
    t1 = lu.ns()
    t_par = t_red = 0
    per_pid = {}
    bnds = bounds(n, p)
    for _ in range(STEPS):
        a = lu.ns()
        xs, ys, zs = pos[0:n], pos[n:2 * n], pos[2 * n:3 * n]
        out = pool.map(ipc_task, [(xs, ys, zs, mass, lo, hi) for lo, hi in bnds], chunksize=1)
        b = lu.ns()
        for lo, hi, ax, ay, az, pid, tc in out:
            integrate(pos, vel, n, lo, hi, ax, ay, az)
            per_pid[pid] = per_pid.get(pid, 0.0) + tc
        c = lu.ns()
        t_par += b - a
        t_red += c - b
    a = lu.ns()
    digest = state_digest(pos.tobytes(), vel.tobytes())
    t3 = lu.ns()
    t_red += t3 - a
    pool.close(); pool.join()
    t4 = lu.ns()
    phases = {"t_spawn": lu.sec(t0, t1), "t_teardown": lu.sec(t3, t4),
              "t_parallel": t_par / 1e9, "t_reduce": t_red / 1e9, "t_total": lu.sec(t0, t4)}
    phases["t_setup"] = phases["t_spawn"] + phases["t_teardown"]
    phases["t_unaccounted"] = phases["t_total"] - phases["t_setup"] - phases["t_parallel"] - phases["t_reduce"]
    workers = [{"pid": pid, "t_compute": t} for pid, t in sorted(per_pid.items())]
    rec = lu.trial_record(TASK, "trial", p, trial, wall_start, phases, ru_s0, ru_c0, workers, digest,
                          w_ratio=(n / n1) ** 2, host=host, variant="ipc", extra_pids=warm)
    rec["ipc_bytes_per_step_est"] = p * 8 * 4 * n + 8 * 3 * n
    return rec


# ------------------------------------------------------------------ variant (b): SharedMemory
def attach(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)  # Python >= 3.13
    except TypeError:
        return shared_memory.SharedMemory(name=name)


def shm_worker(wid, names, n, lo, hi, steps, barrier, start_evt, q):
    s_pos, s_vel, s_mass = (attach(nm) for nm in names)
    b_pos, b_vel, b_mass = s_pos.buf[:24 * n], s_vel.buf[:24 * n], s_mass.buf[:8 * n]
    pos, vel, mass = b_pos.cast("d"), b_vel.cast("d"), b_mass.cast("d")
    ms = mass.tolist()
    q.put(("ready", wid, os.getpid()))
    start_evt.wait()
    t_comp = t_sync = t_upd = 0
    for _ in range(steps):
        a = lu.ns()
        snap = pos.tolist()  # read shared positions directly (no pickling / pipes)
        ax, ay, az = accel_chunk(snap[0:n], snap[n:2 * n], snap[2 * n:3 * n], ms, lo, hi)
        b = lu.ns()
        barrier.wait()  # everyone has read step-t positions
        c = lu.ns()
        integrate(pos, vel, n, lo, hi, ax, ay, az)
        d = lu.ns()
        barrier.wait()  # everyone has written step-(t+1) positions
        e = lu.ns()
        t_comp += b - a; t_sync += (c - b) + (e - d); t_upd += d - c
    for mv in (pos, vel, mass, b_pos, b_vel, b_mass):
        mv.release()
    for s in (s_pos, s_vel, s_mass):
        s.close()
    q.put(("done", wid, {"worker_id": wid, "pid": os.getpid(), "lo": lo, "hi": hi,
                         "t_compute": t_comp / 1e9, "t_barrier_wait": t_sync / 1e9,
                         "t_update": t_upd / 1e9, "rusage_self": lu.rusage("self")}))


def run_shm(p, n, n1, trial, host):
    pos, vel, mass = init_state(n)
    ctx = mp.get_context()
    ru_s0, ru_c0 = lu.rusage("self"), lu.rusage("children")
    wall_start = time.time()
    t0 = lu.ns()
    shms = [shared_memory.SharedMemory(create=True, size=sz) for sz in (24 * n, 24 * n, 8 * n)]
    try:
        for s, arr in zip(shms, (pos, vel, mass)):
            s.buf[:len(arr) * 8] = arr.tobytes()
        barrier, start_evt, q = ctx.Barrier(p, timeout=BARRIER_TIMEOUT), ctx.Event(), ctx.Queue()
        names = [s.name for s in shms]
        procs = [ctx.Process(target=shm_worker, args=(w, names, n, lo, hi, STEPS, barrier, start_evt, q))
                 for w, (lo, hi) in enumerate(bounds(n, p))]
        for pr in procs:
            pr.start()
        ready = [q.get(timeout=600) for _ in range(p)]
        t1 = lu.ns()
        start_evt.set()
        workers = []
        while len(workers) < p:
            msg = q.get(timeout=BARRIER_TIMEOUT)
            if msg[0] == "done":
                workers.append(msg[2])
        t2 = lu.ns()
        digest = state_digest(bytes(shms[0].buf[:24 * n]), bytes(shms[1].buf[:24 * n]))
        t3 = lu.ns()
        for pr in procs:
            pr.join()
    finally:
        for s in shms:
            s.close()
            s.unlink()
    t4 = lu.ns()
    workers.sort(key=lambda w: w["worker_id"])
    rec = lu.trial_record(TASK, "trial", p, trial, wall_start, lu.phases_from_marks(t0, t1, t2, t3, t4),
                          ru_s0, ru_c0, workers, digest, w_ratio=(n / n1) ** 2, host=host, variant="shm",
                          extra_pids=[r[2] for r in ready])
    rec["exitcodes"] = [pr.exitcode for pr in procs]
    return rec


def main():
    args = lu.parse_args(__doc__)
    log = lu.prepare_log(args, "task4.jsonl")
    host = lu.host_info()
    target, probe_min = (2.0, 0.3) if args.smoke else (165.0, 3.0)
    lu.warn_cores(TASK, host)

    n = 100
    while True:
        pos, _, mass = init_state(n)
        a = lu.ns()
        accel_chunk(pos[0:n].tolist(), pos[n:2 * n].tolist(), pos[2 * n:].tolist(), mass.tolist(), 0, n)
        t = lu.sec(a, lu.ns())
        lu.say(TASK, f"probe N={n}, 1 step: {t:.2f}s")
        if t >= probe_min:
            break
        n = int(n * max(1.4, math.sqrt(1.5 * probe_min / max(t, 1e-4))))
    n1 = max(2, round(n * math.sqrt(target / (STEPS * t))))
    lu.say(TASK, f"calibrated N1={n1}  (N(p) = {[n_for(p, n1) for p in lu.P_VALUES]})")
    lu.append_jsonl(log, lu.meta_record(TASK, host, {
        "steps": STEPS, "dt": DT, "eps2": EPS2, "N1": n1, "N_p": {str(p): n_for(p, n1) for p in lu.P_VALUES},
        "target_T1_s": target, "smoke": args.smoke, "start_method": mp.get_start_method(),
        "calibration": {"N_probe": n, "probe_step_s": t}}))

    t1ref, trials = lu.T1Ref(), []
    for p in lu.P_VALUES:
        np_ = n_for(p, n1)
        for variant, fn in (("ipc", run_ipc), ("shm", run_shm)):
            lu.say(TASK, f"p={p} {variant}: N={np_} ...")
            rec = fn(p, np_, n1, 1, host)
            rec["N"], rec["N1"], rec["steps"] = np_, n1, STEPS
            if p == 1:
                t1ref.add(variant, rec["t_total"])
            lu.add_metrics(rec, t1ref.get(variant))
            lu.append_jsonl(log, rec)
            trials.append(rec)
            lu.say(TASK, f"  Tp={rec['t_total']:.2f}s alpha={rec['alpha_p']:.5f} E={rec['E_weak']:.4f} "
                         f"digest={rec['digest'][:16]}")
        a, b = trials[-2]["digest"], trials[-1]["digest"]
        lu.say(TASK, f"  hash ipc == shm for p={p}: {'OK' if a == b else 'MISMATCH'}")
    rows = lu.aggregate(trials)
    lu.append_jsonl(log, {"kind": "summary", "task": TASK, "N1": n1, "rows": rows, "wall_unix": time.time()})
    print(lu.ascii_table(rows, "Task 4 - iso-work N-body (ipc vs shm)"))
    print(f"\nDone. Now commit:  git add {log} && git commit -m 'Task 4: raw telemetry'")


if __name__ == "__main__":
    main()
