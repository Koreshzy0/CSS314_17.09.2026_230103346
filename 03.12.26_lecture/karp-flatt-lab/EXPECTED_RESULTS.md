# EXPECTED RESULTS

Formulas: S(p) = T1/Tp, E(p) = S(p)/p, e(p) = (p·Tp − T1) / (T1·(p − 1)).

## Task 1 — GIL: threads vs processes (sweep workload N/4, T1 = 200 s)

| mode | p | Tp [s] | S(p) | E(p) | e(p) |
|---|---|---|---|---|---|
| serial | 1 | 200 | 1.00 | 1.00 | – |
| thread | 2 | 205 | 0.98 | 0.49 | = 1.05 |
| thread | 4 | 210 | 0.95 | 0.24 | = 1.07 |
| thread | 8 | 215 | 0.93 | 0.12 | = 1.08 |
| process | 2 | 103 | 1.94 | 0.97 | = 0.03 |
| process | 4 | 53 | 3.77 | 0.94 | = 0.02 |
| process | 8 | 30 | 6.7 | 0.83 | = 0.03 |



## Task 2 — stencil, Pool.map ghost-row IPC (T1 = 300 s)

| p | Tp [s] | S(p) | E(p) | e(p) |
|---|---|---|---|---|
| 2 | 170 | 1.76 | 0.88 | = 0.13 |
| 4 | 115 | 2.61 | 0.65 | = 0.18 |
| 8 | 90 | 3.33 | 0.42 | = 0.20 |



## Task 3 — SharedMemory + Barrier(p) (same grid, T1 = 300 s)

| p | Tp [s] | S(p) | E(p) | e(p) | Δe vs Task 2 |
|---|---|---|---|---|---|
| 2 | 155 | 1.94 | 0.97 | = 0.03 | −0.10 |
| 4 | 82 | 3.66 | 0.91 | = 0.03 | −0.15 |
| 8 | 48 | 6.25 | 0.78 | = 0.04 | −0.16 |


## Task 4 — heavy-tailed Mandelbrot, chunksize regimes (T1 ≈ 250 s)

| regime | p | Tp [s] | S(p) | e(p) | imbalance max/mean |
|---|---|---|---|---|---|
| static (M/p) | 4 | 120 | 2.08 | = 0.31 | = 1.9 |
| medium (M/8p) | 4 | 68 | 3.68 | = 0.03 | = 1.05 |
| small (M/64p) | 4 | 66 | 3.79 | = 0.02 | = 1.02 |
| fine (1) | 4 | 78 | 3.21 | = 0.08 | = 1.01 |
| static (M/p) | 8 | 95 | 2.63 | = 0.29 | = 3.0 |
| medium (M/8p) | 8 | 38 | 6.58 | = 0.03 | = 1.08 |
| small (M/64p) | 8 | 37 | 6.76 | = 0.03 | = 1.03 |
| fine (1) | 8 | 48 | 5.21 | = 0.08 | = 1.01 |



## Summary of Karp-Flatt diagnoses

- **Task 1, threads:** e(p) ≈ 1 → the GIL makes the program effectively 100 % serial.
- **Task 1, processes:** e(p) small and constant → a fixed spawn/reduce serial part limits scaling, as Amdahl's law predicts.
- **Task 2:** e(p) increasing → IPC/serialization overhead grows faster than useful work.
- **Task 3:** e(p) low → zero-copy shared memory removes most of that overhead; what remains is synchronization.
- **Task 4:** e(p) depends on granularity → load imbalance (coarse chunks) versus dispatch overhead (fine chunks).
