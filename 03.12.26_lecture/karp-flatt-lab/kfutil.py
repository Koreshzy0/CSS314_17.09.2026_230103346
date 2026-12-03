"""Shared helpers for the Karp-Flatt lab (Python standard library only).

Telemetry (PIDs, perf_counter_ns, process_time_ns, getrusage context switches), machine-bound
seeding, JSONL logging and the speedup / efficiency / Karp-Flatt metric definitions.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time

RUSAGE_FIELDS = ("ru_utime", "ru_stime", "ru_maxrss", "ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw")


def ns():
    return time.perf_counter_ns()


def sec(a, b):
    return (b - a) / 1e9


def say(task, msg):
    print(f"[{time.strftime('%H:%M:%S')}] [{task}] {msg}", flush=True)


def login_name():
    try:
        return os.getlogin()
    except OSError:  # no controlling terminal
        return os.environ.get("USER") or os.environ.get("USERNAME") or "unknown"


def machine_seed(salt=None):
    """sha256(f"{nodename}:{login}") exactly as on the lab sheet; optional salt per task."""
    s = f"{os.uname().nodename}:{login_name()}"
    if salt:
        s = f"{s}:{salt}"
    return hashlib.sha256(s.encode()).hexdigest()


def rusage(who="self"):
    r = resource.getrusage(resource.RUSAGE_SELF if who == "self" else resource.RUSAGE_CHILDREN)
    return {f: getattr(r, f) for f in RUSAGE_FIELDS}


def rusage_delta(a, b):
    d = {f: b[f] - a[f] for f in RUSAGE_FIELDS if f != "ru_maxrss"}
    d["ru_maxrss_peak"] = b["ru_maxrss"]
    return d


def worker_telemetry(cpu0_ns, ru0, **extra):
    """Called inside a worker process at the end of its work."""
    ru1 = rusage("self")
    d = {"pid": os.getpid(), "cpu_ns": time.process_time_ns() - cpu0_ns,
         "nvcsw": ru1["ru_nvcsw"] - ru0["ru_nvcsw"], "nivcsw": ru1["ru_nivcsw"] - ru0["ru_nivcsw"]}
    d.update(extra)
    return d


def host_info():
    try:
        aff = len(os.sched_getaffinity(0))
    except AttributeError:
        aff = None
    phys = None
    try:
        phys = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    return {"nodename": os.uname().nodename, "login": login_name(), "system": platform.system(),
            "release": platform.release(), "machine": platform.machine(), "processor": platform.processor(),
            "python": platform.python_version(), "cpu_count": os.cpu_count(), "cpu_affinity": aff,
            "phys_mem_bytes": phys, "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: True)(),
            "maxrss_unit": "bytes" if sys.platform == "darwin" else "KiB"}


class Trial:
    """Brackets one timed run: start() ... finish(...) -> record dict."""

    def __init__(self, task, kind, mode, p, trial, host):
        self.meta = {"kind": kind, "task": task, "mode": mode, "p": p, "trial": trial, "host": host}

    def start(self):
        self.ru0, self.ruc0 = rusage("self"), rusage("children")
        self.wall_start = time.time()
        self.cpu0 = time.process_time_ns()
        self.t0 = ns()
        return self

    def finish(self, digest, workers, worker_pids=(), **extra):
        t1 = ns()
        cpu = time.process_time_ns() - self.cpu0
        rec = dict(self.meta)
        ru_p = rusage_delta(self.ru0, rusage("self"))
        rec.update({
            "parent_pid": os.getpid(),
            "worker_pids": sorted(set(worker_pids) | {w["pid"] for w in workers if "pid" in w}),
            "perf_start_ns": self.t0, "perf_end_ns": t1, "wall_ns": t1 - self.t0, "t_wall": sec(self.t0, t1),
            "parent_cpu_ns": cpu, "parent_nvcsw": ru_p["ru_nvcsw"], "parent_nivcsw": ru_p["ru_nivcsw"],
            "rusage_parent": ru_p, "rusage_children": rusage_delta(self.ruc0, rusage("children")),
            "wall_start_unix": self.wall_start, "wall_end_unix": time.time(),
            "digest": digest, "workers": workers,
        })
        rec.update(extra)
        return rec


def karp_flatt(t1, tp, p):
    s = t1 / tp
    e = s / p
    kf = (p * tp - t1) / (t1 * (p - 1)) if p > 1 else None
    return s, e, kf


def add_metrics(rec, t1):
    rec["T1"] = t1
    rec["S"], rec["E"], rec["e_kf"] = karp_flatt(t1, rec["t_wall"], rec["p"])
    return rec


def aggregate(trials, key="mode"):
    """Mean Tp per (key, p); T1 = mean of the p=1 trials in the same list."""
    base = [r["t_wall"] for r in trials if r["p"] == 1]
    if not base:
        return []
    t1 = sum(base) / len(base)
    groups = {}
    for r in trials:
        groups.setdefault((r[key], r["p"]), []).append(r["t_wall"])
    rows = []
    for (m, p), ts in groups.items():
        tp = sum(ts) / len(ts)
        s, e, kf = karp_flatt(t1, tp, p)
        rows.append({"mode": m, "p": p, "n": len(ts), "T1": t1, "Tp": tp, "S": s, "E": e, "e": kf})
    return rows


def ascii_table(rows, title):
    hdr = ["mode", "p", "trials", "T1 [s]", "Tp [s]", "S(p)", "E(p)", "e(p) Karp-Flatt"]
    body = [[str(r["mode"]), str(r["p"]), str(r["n"]), f"{r['T1']:.2f}", f"{r['Tp']:.2f}", f"{r['S']:.4f}",
             f"{r['E']:.4f}", "-" if r["e"] is None else f"{r['e']:.4f}"] for r in rows]
    w = [max([len(h)] + [len(b[i]) for b in body]) for i, h in enumerate(hdr)]
    sep = "+" + "+".join("-" * (x + 2) for x in w) + "+"
    line = lambda c: "| " + " | ".join(v.rjust(x) for v, x in zip(c, w)) + " |"
    return "\n".join([title, sep, line(hdr), sep.replace("-", "=")] + [line(b) for b in body] + [sep])


def parse_args(description, extra=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--smoke", action="store_true", help="tiny workloads, functional check only; logs_smoke/")
    ap.add_argument("--logdir", default=None)
    ap.add_argument("--fresh", action="store_true", help="delete this task's existing log first")
    if extra:
        extra(ap)
    a = ap.parse_args()
    if a.logdir is None:
        a.logdir = "logs_smoke" if a.smoke else "logs"
    return a


def prepare_log(args, fname):
    path = os.path.join(args.logdir, fname)
    if os.path.exists(path):
        if not args.fresh:
            sys.exit(f"{path} already exists. Re-run with --fresh to discard it and start over.")
        os.remove(path)
    os.makedirs(args.logdir, exist_ok=True)
    return path


def append_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def meta_record(task, host, params):
    return {"kind": "meta", "task": task, "wall_unix": time.time(), "parent_pid": os.getpid(),
            "host": host, "params": params}


def usable_cores(host):
    return host["cpu_affinity"] or host["cpu_count"] or 1


def _pid(delay):
    time.sleep(delay)
    return os.getpid()
