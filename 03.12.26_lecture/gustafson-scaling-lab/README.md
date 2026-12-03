# gustafson-scaling-lab

Weak-scaling (Gustafson's law) benchmarks in pure-stdlib Python, p ∈ {1, 2, 4, 8}.

| File | What it does |
|---|---|
| `labutil.py` | shared telemetry (PIDs, `perf_counter_ns`, `getrusage`), seeding, JSONL, metrics |
| `task1_mc.py` | Monte Carlo path integral, N(p) = p·N1, calibrated T1 ∈ [180, 210] s, 3 trials |
| `task2_membw.py` | private `array('Q')` per worker, 40 random-stride RMW sweeps, 2 trials |
| `task3_serial_dom.py` | parallel hash-chain extraction + serial sort/dedup/collision merge, 2 trials |
| `task4_nbody_weak.py` | all-pairs N-body, N(p) = √p·N1, `Pool.map` IPC vs `SharedMemory` + `Barrier(p)` |
| `verify_gustafson.py` | schema/hash/chronology/git checks, 5700 s gate, ASCII summary table |

Requires Linux or macOS (or WSL on Windows) and Python ≥ 3.8; there are no third-party packages.

```bash
for t in task1_mc task2_membw task3_serial_dom task4_nbody_weak; do python3 $t.py --smoke; done
python3 verify_gustafson.py --logdir logs_smoke --min-seconds 0   # quick functional check
./run_all.sh                                                      # real run (~100+ min)
```

Metrics: α_p = (T_setup + T_reduce) / T_p, E_weak(p) = T1(W1) / T_p(p·W1),
S_scaled(p) = p − α_p(p − 1), and empirical scaled speedup p·E_weak(p).
