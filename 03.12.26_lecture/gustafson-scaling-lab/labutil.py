"""Shared helpers for the Gustafson weak-scaling lab (Python standard library only).

Telemetry, phase timing, deterministic machine-bound seeding, JSONL logging and
the weak-scaling metric definitions used by every task and by the verifier.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time

P_VALUES = (1, 2, 4, 8)
RUSAGE_FIELDS = ("ru_utime", "ru_stime", "ru_maxrss", "ru_minflt", "ru_majflt",
                 "ru_nvcsw", "ru_nivcsw")


# ---------------------------------------------------------------- timing
def ns():
    return time.perf_counter_ns()


def sec(a_ns, b_ns):
    return (b_ns - a_ns) / 1e9


def say(task, msg):
    print(f"[{time.strftime('%H:%M:%S')}] [{task}] {msg}", flush=True)


# ---------------------------------------------------------------- identity / seeding
def login_name():
    try:
        return os.getlogin()
    except OSError:  # no controlling terminal (IDE, nohup, cron)
        return os.environ.get("USER") or os.environ.get("USERNAME") or "unknown"


def seed_hex(worker_id, salt=None):
    """sha256(f"{nodename}:{login}:{worker_id}") as required by the lab sheet.

    Computed in the parent and passed to workers so every worker sees the same identity.
    An optional salt gives tasks 2-4 their own independent streams.
    """
    s = f"{os.uname().nodename}:{login_name()}:{worker_id}"
    if salt:
        s = f"{s}:{salt}"
    return hashlib.sha256(s.encode()).hexdigest()


# ---------------------------------------------------------------- kernel telemetry
def rusage(who="self"):
    r = resource.getrusage(resource.RUSAGE_SELF if who == "self" else resource.RUSAGE_CHILDREN)
    return {f: getattr(r, f) for f in RUSAGE_FIELDS}


def rusage_delta(before, after):
    d = {f: after[f] - before[f] for f in RUSAGE_FIELDS if f != "ru_maxrss"}
    d["ru_maxrss_peak"] = after["ru_maxrss"]  # maxrss is a high-water mark, not additive
    return d


def phys_mem_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def host_info():
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = None
    return {
        "nodename": os.uname().nodename,
        "login": login_name(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": affinity,
        "phys_mem_bytes": phys_mem_bytes(),
        "maxrss_unit": "bytes" if sys.platform == "darwin" else "KiB",
    }


# ---------------------------------------------------------------- process-pool warm-up
def _warm_pid(delay):
    time.sleep(delay)
    return os.getpid()


def warm_executor(ex, p, delay=0.05):
    """Force all p workers to spawn (part of T_setup) and return their PIDs."""
    return sorted({f.result() for f in [ex.submit(_warm_pid, delay) for _ in range(p)]})


# ---------------------------------------------------------------- records
def phases_from_marks(t0, t1, t2, t3, t4):
    """t0 start | t1 workers ready | t2 parallel done | t3 reduce done | t4 teardown done."""
    t_spawn, t_teardown = sec(t0, t1), sec(t3, t4)
    return {
        "t_spawn": t_spawn,
        "t_teardown": t_teardown,
        "t_setup": t_spawn + t_teardown,
        "t_parallel": sec(t1, t2),
        "t_reduce": sec(t2, t3),
        "t_total": sec(t0, t4),
    }


def trial_record(task, kind, p, trial, wall_start, phases, ru_self0, ru_child0,
                 workers, digest, w_ratio, host, variant=None, extra_pids=()):
    pids = {w["pid"] for w in workers} | set(extra_pids)
    rec = {
        "kind": kind,
        "task": task,
        "variant": variant,
        "p": p,
        "trial": trial,
        "W_ratio": w_ratio,
        "wall_start_unix": wall_start,
        "wall_end_unix": time.time(),
        "parent_pid": os.getpid(),
        "worker_pids": sorted(pids),
        "rusage_parent": rusage_delta(ru_self0, rusage("self")),
        "rusage_children": rusage_delta(ru_child0, rusage("children")),
        "workers": workers,
        "digest": digest,
        "host": host,
    }
    rec.update(phases)
    rec["t_serial"] = rec["t_setup"] + rec["t_reduce"]
    rec["alpha_p"] = rec["t_serial"] / rec["t_total"]
    return rec


def add_metrics(rec, t1_ref):
    """Gustafson metrics. E_weak = T1(W1)/Tp(p*W1); S_scaled = p - alpha_p (p-1)."""
    p, tp, a = rec["p"], rec["t_total"], rec["alpha_p"]
    rec["T1_ref"] = t1_ref
    rec["E_weak"] = t1_ref / tp
    rec["S_scaled"] = p - a * (p - 1)
    rec["S_empirical"] = p * t1_ref / tp
    return rec


class T1Ref:
    """Mean T_total of the p=1 trials, per variant (p=1 always runs first)."""

    def __init__(self):
        self.data = {}

    def add(self, variant, t):
        self.data.setdefault(variant, []).append(t)

    def get(self, variant):
        v = self.data[variant]
        return sum(v) / len(v)


def aggregate(trials):
    """Rows of p, W/W1, mean Tp, mean alpha, E, S_scaled, S_emp per variant."""
    rows = []
    variants = []
    for r in trials:
        if r.get("variant") not in variants:
            variants.append(r.get("variant"))
    for v in variants:
        sub = [r for r in trials if r.get("variant") == v]
        base = [r["t_total"] for r in sub if r["p"] == 1]
        if not base:
            continue
        t1 = sum(base) / len(base)
        for p in sorted({r["p"] for r in sub}):
            rs = [r for r in sub if r["p"] == p]
            tp = sum(r["t_total"] for r in rs) / len(rs)
            a = sum(r["alpha_p"] for r in rs) / len(rs)
            w = sum(r["W_ratio"] for r in rs) / len(rs)
            rows.append({"variant": v, "p": p, "n": len(rs), "W_ratio": w, "Tp": tp,
                         "alpha": a, "E": t1 / tp, "S_scaled": p - a * (p - 1),
                         "S_emp": p * t1 / tp})
    return rows


def ascii_table(rows, title):
    hdr = ["variant", "p", "trials", "W(p)/W1", "Tp [s]", "alpha_p", "E_weak", "S_scaled", "p*E_weak"]
    body = [[str(r["variant"] or "-"), str(r["p"]), str(r["n"]), f"{r['W_ratio']:.3f}",
             f"{r['Tp']:.2f}", f"{r['alpha']:.5f}", f"{r['E']:.4f}", f"{r['S_scaled']:.4f}",
             f"{r['S_emp']:.4f}"] for r in rows]
    widths = [max(len(h), *(len(b[i]) for b in body)) if body else len(h) for i, h in enumerate(hdr)]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    line = lambda cells: "| " + " | ".join(c.rjust(w) for c, w in zip(cells, widths)) + " |"
    out = [title, sep, line(hdr), sep.replace("-", "=")]
    out += [line(b) for b in body]
    out.append(sep)
    return "\n".join(out)


# ---------------------------------------------------------------- CLI / logging
def parse_args(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny workloads for a functional check only; logs go to logs_smoke/")
    ap.add_argument("--logdir", default=None, help="log directory (default logs/ or logs_smoke/)")
    ap.add_argument("--fresh", action="store_true", help="delete this task's existing log first")
    args = ap.parse_args()
    if args.logdir is None:
        args.logdir = "logs_smoke" if args.smoke else "logs"
    return args


def prepare_log(args, fname):
    path = os.path.join(args.logdir, fname)
    if os.path.exists(path):
        if not args.fresh:
            sys.exit(f"{path} already exists. Re-run with --fresh to discard it and start over.")
        os.remove(path)
    os.makedirs(args.logdir, exist_ok=True)
    return path


def append_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def meta_record(task, host, params):
    return {"kind": "meta", "task": task, "wall_unix": time.time(), "parent_pid": os.getpid(),
            "host": host, "params": params}


def warn_cores(task, host):
    cores = host["cpu_affinity"] or host["cpu_count"] or 1
    if cores < max(P_VALUES):
        say(task, f"NOTE: only {cores} usable cores; p={max(P_VALUES)} will be oversubscribed "
                  f"(this is a real, reportable result, but expect E_weak to drop).")
