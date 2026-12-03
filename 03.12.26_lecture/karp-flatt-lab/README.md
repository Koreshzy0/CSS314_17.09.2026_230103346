# karp-flatt-lab

Empirical scalability and Karp-Flatt metric analysis in pure-stdlib Python.

| File | What it does |
|---|---|
| `kfutil.py` | shared telemetry (PIDs, `perf_counter_ns`, `process_time_ns`, `getrusage`), seeding, JSONL, metrics |
| `task1_gil.py` | modexp proof-of-work + prime-gap sieve; calibrates T1 ∈ [720, 900] s; threads vs processes, p ∈ {2,4,8} × 3 |
| `task2_ipc.py` | 500-step 2D integer stencil; ghost rows shipped every step through `Pool.map` |
| `task3_shm.py` | same stencil on double-buffered `SharedMemory` + `Barrier(p)`; hash must match Task 2 |
| `task4_granularity.py` | heavy-tailed Mandelbrot; static / medium / small / fine (`chunksize=1`) at p = 4, 8 |
| `verify_lab.py` | hash parity, ≥ 7000 s runtime gate, chronology/git checks, ASCII table |

Requires macOS or Linux (on Windows, use WSL) and Python ≥ 3.9.

```bash
for t in task1_gil task2_ipc task3_shm task4_granularity; do python3 $t.py --smoke; done
python3 verify_lab.py --logdir logs_smoke --min-seconds 0   # quick functional check
caffeinate -i ./run_all.sh                                   # real run (~2-2.5 h)
```

Karp-Flatt: e(p) = (p·Tp − T1) / (T1·(p − 1)), with S(p) = T1/Tp and E(p) = S(p)/p.
