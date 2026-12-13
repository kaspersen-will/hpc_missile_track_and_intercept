# Real-time multi-radar tracking and impact prediction

HPC group project: William Kaspersen, Georgy Lifshitz, Xander Chen, Elshan Ragimov.

A ballistic target is observed by several radars at 10 Hz. A particle filter
tracks it (predict / weight / resample), and a Monte Carlo ensemble propagates
the particle cloud to the ground to predict the impact footprint. The goal is
to keep every update inside a **100 ms deadline** as particle count grows.

## Status

| Stage | State |
|---|---|
| Serial / OpenMP tracker (`src/pf_track.c`) | done, jobs 34211, 37988; 10-seed accuracy in job 44724 (`results/accuracy_44724*`) |
| OpenMP thread sweep (`slurm/baseline_omp.sh`) | done, job 34211 (`results/baseline_34211_*`) |
| Optimisation: parallel prefix-sum resampling | done, job 37988: 1.35x at 32 threads, N = 1e6 (`results/opt_resample_37988_*`) |
| Hybrid MPI + OpenMP (`src/pf_track_mpi.c`) | done, jobs 43609-43611, re-run after the Alltoallv self-copy fix as 43647-43649 |
| Communication / computation overlap (`--comm overlap`) | done, jobs 43645 (2 nodes), 43646 (1 node) |
| Profiling: gprof, STREAM, thread binding / NUMA | done, jobs 43650 (gprof), 43651 / 43652 (NUMA, STREAM) |
| GPU: CUDA and OpenACC ports (`slurm/gpu_cuda.sh`, `gpu_acc.sh`) | CUDA done on RTX 6000 Ada (44726) and RTX PRO 6000 Blackwell (44727), CPU break-even 43620. OpenACC builds and runs but fails its FP64 weight-stage self-test at N = 1e5 on both GPUs (44728, 44729), so no OpenACC timings |
| Multiple targets on rank groups (`src/pf_track_mt.c`, `slurm/multitarget.sh`) | done: 1 node job 44745, 2 nodes job 45326 (Open MPI ob1/TCP; the earlier 2-node job 45287 hit the cluster's cross-node UCX segfault and is not used) |
| Debris break-up footprint (`src/pf_debris*.h`, `src/pf_track_cuda_debris.cu`) | done, CPU job 44746, CUDA job 45284 (julia) |
| Sensor placement (`src/placement_farm.c`): MPI task farm + Cramer-Rao surrogate | done, jobs 44744 (scaling), 44747 (sweep), 45283 (refine). 2 nodes job 45343 (earlier 2-node attempts 45288, 45327, 45332 failed: node-local /var/tmp, fixed in 14ab6ff) |
| Library comparison: Stone Soup PF / EKF / UKF; CUB vs Thrust vs hand-written scans | done, jobs 45285 (Stone Soup), 45286 (scans, julia) |

Figures: `results/*.png`. Tables of every experiment: `results/tables/` and `results/*_table.md`.

## Layout

```
src/pf_track.c          tracker + impact prediction, stage timers, CSV output (OpenMP)
src/pf_track_mpi.c      hybrid MPI + OpenMP version (includes pf_track.c)
src/pf_track_mt.c       K independent targets on MPI rank groups (includes pf_track_mpi.c)
src/placement_farm.c    sensor-placement Monte Carlo: MPI task farm over (layout, seed) + CRLB surrogate
src/pf_*.h, *.cu, *_acc.c  shared model + CPU / CUDA / OpenACC back ends, debris stage
src/pf_dump.c           exports the simulated world for the Stone Soup comparison
src/bench/              GPU scan micro-benchmark (CUB / Thrust / hand-written)
src/test/               resampling and debris tests, GPU toolchain smoke test
slurm/                  Slurm scripts (submit from repo root)
env/                    modules, versions, compiler flags (env/README.md)
data/                   how inputs are generated (no external dataset)
docs/                   final report + EuroHPC plan (PDF, Typst source), slides
scripts/                plotting / analysis / checks
results/                CSV, job logs, plots, tables
```

See [REPRODUCE.md](REPRODUCE.md) for exact commands. Report and slides: `docs/` (rebuild with `typst compile --root . docs/report.typ docs/Group03_Part2_Final_Report.pdf`).
