# Gustafson's Law & Weak-Scaling Lab — Report

**Machine:** MacBook-Air-Altynay.local · Apple Silicon (arm64), 8 cores, 8 GB RAM · macOS (Darwin 27.0.0) · Python 3.14.10 · start method `spawn`

## 0. Data status

This report uses only measured telemetry from my machine. Nothing in it is estimated or invented.

| Log | Mode | Status |
|---|---|---|
| `logs/task1.jsonl` | **full run** (T1 = 195 s) | p = 1, 2, 4: 3/3 trials ✔; p = 8: **2 of 3 trials** done (trial 3 was still running when this was written) |
| `logs_smoke/task1–4.jsonl` | `--smoke` functional run (T1 = 2 s) | all tasks, all p, complete |

The smoke runs use about 2-second workloads. They prove that every kernel, hash check and metric works, and
they already show the qualitative effects. They do **not** count toward the 95-minute runtime gate, which
needs the full run of Tasks 2–4 (`./run_all.sh`). At this point the recorded full-run time is
2,816 s (46.9 min) of the required 5,700 s.

Metrics: αp = (T_setup + T_reduce)/Tp · E_weak(p) = T1(W1)/Tp(p·W1) · S_scaled(p) = p − αp(p−1) ·
empirical scaled speedup = p·E_weak.

---

## Task 1 — Calibration & embarrassingly parallel Monte Carlo (`task1_mc.py`)

**Calibration.** A probe of 349,961 paths took 4.46 s. The calibrated N1 = 15,288,708 paths (64 steps each)
gave T1(N1) = 194.60 s, inside the required 180–210 s window.

**Full run (measured):**

| p | trials | W(p)/W1 | Tp [s] | αp | E_weak | S_scaled | p·E_weak | involuntary ctx switches (children) |
|---|---|---|---|---|---|---|---|---|
| 1 | 3 | 1 | 194.71 | 0.00082 | 1.000 | 1.000 | 1.00 | ~8.2 k |
| 2 | 3 | 2 | 206.81 | 0.00088 | 0.941 | 1.999 | 1.88 | ~89 k |
| 4 | 3 | 4 | 257.25 | 0.00074 | 0.757 | 3.998 | 3.03 | ~223 k |
| 8 | 2 (of 3) | 8 | 419.88 | 0.00056 | 0.464 | 7.996 | 3.71 | ~1.61 M (trial 1) |

**Correctness.** All trials with the same p produced the same SHA-256 digest. Every estimate lies within about
1σ of the exact value 1/√cosh(1) = 0.805018. For example, at p = 8 the estimate is 0.804993, with
error 2.5·10⁻⁵ and standard error 1.6·10⁻⁵.

**p = 8 individual trials:** trial 1 = 403.33 s (E = 0.483), trial 2 = 436.42 s (E = 0.446). The second trial
ran 8 % slower than the first: the laptop was already hot from 50 minutes of continuous load.

**Smoke run, for comparison (2-second workload):** E_weak = 0.98 / 0.93 / 0.65 for p = 2 / 4 / 8.

**Analysis.**
- The serial fraction is negligible: αp < 0.1 % at every p. Gustafson's law therefore predicts an almost ideal
  scaled speedup, S_scaled = 2.00, 4.00, 8.00.
- The measured efficiency is much lower: 0.94, 0.76 and 0.46. Tp should stay flat at about 195 s. Instead it
  grows by +6 %, +32 % and +116 %.
- The kernel has no communication and αp is near zero, so the loss comes from **hardware**, not from the algorithm:
  1. **Thermal throttling.** The MacBook Air has no fan. In the 2-second smoke run, p = 4 kept E = 0.93.
     Under sustained load, efficiency fell to 0.76. This suggests that thermal throttling may contribute to the
     performance loss, although CPU temperature and clock frequency were not directly measured. The two p = 8
     trials also became slower over time (403.33 s, then 436.42 s), which is consistent with—but does not prove—
     a thermal effect.
  2. **Heterogeneous cores.** p = 8 has to use the slower efficiency cores as well as the performance cores,
     and the slowest worker sets Tp. In the first p = 8 trial, worker compute times were approximately 400–403 s.
     This is consistent with broad slowdown across workers rather than one isolated straggler; the second trial
     took 436.42 s overall.
  3. **Scheduler pressure.** Involuntary context switches rise from about 8 k to about 1.6 M at p = 8.
     This indicates greater scheduler activity as 8 workers share the machine with the OS and background apps;
     context-switch counts alone do not establish how much of the slowdown they caused.
- **Conclusion.** This is the *sublinear weak scaling* case from the lab sheet. Even a perfectly parallel workload
  reaches only about 46 % weak-scaling efficiency at p = 8 on this laptop. S_scaled, computed from αp alone,
  overestimates real performance because it cannot see hardware contention.

---

## Task 2 — Memory bandwidth & cache contention (`task2_membw.py`) — smoke data

Each worker has a private `array('Q')` buffer of M1 = 270,038 elements (2.1 MB per worker) and runs
40 random-stride read-modify-write sweeps over it.

| p | Tp [s] | αp | E_weak | S_scaled | p·E_weak | aggregate BW [MB/s] | BW per worker [MB/s] |
|---|---|---|---|---|---|---|---|
| 1 | 2.31 | 0.052 | 1.000 | 1.000 | 1.00 | 79 | 79.3 |
| 2 | 2.38 | 0.050 | 0.970 | 1.950 | 1.94 | 153 | 77.6 |
| 4 | 2.50 | 0.052 | 0.922 | 3.844 | 3.69 | 292 | 75.4 |
| 8 | 3.76 | 0.047 | 0.613 | 7.668 | 4.90 | 387 | 49.7 |

**Analysis.** The reduction phase is negligible: T_reduce < 0.1 ms, and αp = 5 % is only process-spawn time
because the smoke workload is tiny. So the efficiency loss cannot come from serial code. Per-worker bandwidth
stays near 75–79 MB/s up to p = 4, then drops by about 37 % at p = 8. Aggregate bandwidth grows sub-linearly:
4.9× instead of 8×.

Caveat: in smoke mode the per-worker buffer (2.1 MB) still largely fits in the shared L2/SLC caches, and
pure-Python loops are interpreter-bound. The p = 8 drop may reflect a combination of heterogeneous-core and frequency effects, together with
shared-cache contention; the smoke measurements do not isolate their individual contributions. The full run uses buffers of about 100 MB per worker, well beyond the
caches, and will isolate the DRAM-bandwidth component.

---

## Task 3 — Non-negligible serial aggregation (`task3_serial_dom.py`) — smoke data

Workers generate K1 = 230,762 SHA-256 hash-chain candidates each, keeping about 1/16. The parent then sorts,
deduplicates, detects collisions and correlates **all** p·K1/16 candidates on a single core.

| p | Tp [s] | T_reduce [s] | αp | E_weak | S_scaled | p·E_weak | candidates merged | 28-bit collisions |
|---|---|---|---|---|---|---|---|---|
| 1 | 2.12 | 0.0080 | 0.0598 | 1.000 | 1.000 | 1.00 | 14,333 | 1 |
| 2 | 2.25 | 0.0163 | 0.0599 | 0.944 | 1.940 | 1.89 | 28,519 | 2 |
| 4 | 2.30 | 0.0326 | 0.0708 | 0.921 | 3.788 | 3.69 | 57,054 | 7 |
| 8 | 3.25 | 0.0662 | 0.0764 | 0.652 | 7.465 | 5.22 | 114,666 | 23 |

**Analysis.** This is the expected Gustafson signature. T_reduce doubles every time p doubles
(8 → 16 → 33 → 66 ms), because the merge processes p·K1 items while the parallel work per worker stays
constant. As a result αp **expands** from 0.060 to 0.076, and S_scaled bends away from the linear ideal:
S_scaled(8) = 7.47 instead of 8. The number of collisions increases with the number of candidates (1 → 23), which is qualitatively consistent
with the birthday paradox. These four measurements are not sufficient to establish a precise quadratic scaling law. In the full run T1 = 150 s and the merge handles millions of candidates, so the
absolute T_reduce becomes seconds and the bend becomes more visible. All trials with the same p produced
identical digests.

---

## Task 4 — Iso-work N-body, IPC vs SharedMemory (`task4_nbody_weak.py`) — smoke data

N(p) = round(√p · N1), with N1 = 717, giving N = 717 / 1014 / 1434 / 2028. W(p)/W1 = (N/N1)² = 1.000 / 2.000 / 4.000 / 8.000.

| p | variant | Tp [s] | αp | E_weak | S_scaled | p·E_weak | serial reduce [s] | max barrier wait [s] |
|---|---|---|---|---|---|---|---|---|
| 1 | ipc | 2.09 | 0.063 | 1.000 | 1.000 | 1.00 | 0.0088 | – |
| 2 | ipc | 2.14 | 0.061 | 0.977 | 1.939 | 1.95 | 0.0122 | – |
| 4 | ipc | 2.30 | 0.064 | 0.908 | 3.810 | 3.63 | 0.0183 | – |
| 8 | ipc | 3.52 | 0.058 | 0.595 | 7.592 | 4.76 | 0.0277 | – |
| 1 | shm | 2.02 | 0.029 | 1.000 | 1.000 | 1.00 | 0.0001 | 0.000 |
| 2 | shm | 2.13 | 0.027 | 0.948 | 1.973 | 1.90 | 0.0001 | 0.064 |
| 4 | shm | 2.31 | 0.029 | 0.872 | 3.914 | 3.49 | 0.0001 | 0.077 |
| 8 | shm | 3.57 | 0.029 | 0.565 | 7.794 | 4.52 | 0.0001 | 0.344 |

**Hash verification.** For every p, the IPC and SharedMemory variants produced **bit-identical** final-state
SHA-256 digests (p = 1: `76f8e90d…`, p = 2: `e809187a…`, p = 4: `81c6ae95…`, p = 8: `311504ff…`).

**Analysis.**
- **Pool.map (IPC).** The parent pickles the full coordinate arrays to every worker at each step and integrates
  serially, so the serial reduce grows with N ∝ √p (8.8 → 27.7 ms). αp stays at about 6 %.
- **SharedMemory + Barrier(p).** There is no serialization, and integration is distributed across the workers.
  The parent's reduce is only the final hash (0.1 ms), so αp is halved to about 3 %, and S_scaled is closer
  to the ideal (7.79 vs 7.59).
- The overhead moves into **barrier synchronization**: the maximum barrier wait grows from 0.06 s at p = 2
  to 0.34 s at p = 8. Each timestep waits for the slowest worker, and at p = 8 the slowest worker may be
  affected by heterogeneous-core performance. The worker's core assignment was not directly measured.
- At p = 8 both variants lose most of their efficiency (E = 0.57–0.60), for the same hardware reasons as in
  Task 1. In smoke mode the compute per step is small, so the barrier cost slightly outweighs the saved IPC.
  The full run (target T1 = 160 s) will show whether the reduced serialization overhead outweighs the synchronization
  cost under larger workloads; that advantage cannot be concluded from the smoke data alone.

---

## Overall conclusions

1. **Gustafson's S_scaled is an upper bound.** It counts only algorithmic serial time (αp). On this laptop,
   αp < 0.1 % in the purely parallel Task 1, yet measured efficiency at p = 8 is only 0.46. This is consistent
   with hardware-related effects, including possible thermal throttling, heterogeneous P/E-core performance
   and increased OS scheduling activity. Temperature and clock frequency were not directly measured.
2. **A centralized reduce makes αp grow with p** (Task 3: T_reduce ∝ p, αp from 0.060 to 0.076). This is the
   mechanism that bends S_scaled away from the linear ideal.
3. **Zero-copy shared memory halves the serial fraction** compared with pickled IPC (Task 4: αp from about
   6 % to about 3 %). The remaining overhead shows up as barrier waiting, which load imbalance amplifies.
4. **Observed scaling on this machine.** In Task 1, weak-scaling efficiency is 0.94 at p = 2, 0.76 at p = 4
   and 0.46 at p = 8 under sustained load. These measurements suggest that performance degrades substantially
   at p = 8; they do not by themselves establish a universal hardware limit.
