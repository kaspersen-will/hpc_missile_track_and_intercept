# Real-time multi-radar tracking and impact prediction

HPC group project: William Kaspersen, Georgy Lifshitz, Xander Chen, Elshan Ragimov.

A ballistic target is observed by several radars at 10 Hz. A particle filter
tracks it (predict / weight / resample), and a Monte Carlo ensemble propagates
the particle cloud to the ground to predict the impact footprint. The goal is
to keep every update inside a **100 ms deadline** as particle count grows.

## Status

| Stage | State |
|---|---|
| Serial / OpenMP tracker (`src/pf_track.c`) | done. Accuracy so far is one seed (12345): position RMSE 37-40 m at N = 1e5-1e7 (jobs 34211, 37988). Multi-seed numbers: row below |
| OpenMP thread sweep (`slurm/baseline_omp.sh`) | done, job 34211 (`results/baseline_34211_*`) |
| Optimisation: parallel prefix-sum resampling | done, job 37988: 1.35x at 32 threads, N = 1e6 (`results/opt_resample_37988_*`) |
| Hybrid MPI + OpenMP (`src/pf_track_mpi.c`) | done, jobs 43609 / 43610 / 43611 (`results/hybrid_43609_43610_43611_*`) |
| Multiple targets on rank groups (`src/pf_track_mt.c`, `slurm/multitarget.sh`): targets within the deadline vs cores / nodes | code, checks and job script in the repo; not run on the cluster yet |
| GPU: CUDA and OpenACC ports | code and job scripts in the repo (`slurm/gpu_cuda.sh`, `gpu_acc.sh`); results not in `results/` yet |
| Profiling: gprof, STREAM, per-stage bandwidth (`slurm/prof_gprof.sh`, `slurm/numa_stream.sh`) | scripts ready, not run yet |
| Thread binding / NUMA (`slurm/numa_stream.sh`) | scripts ready, not run yet |
| Multi-seed accuracy, 10 seeds (`slurm/accuracy_seeds.sh`) | scripts ready, not run yet |

## Layout

```
src/pf_track.c          tracker + impact prediction, stage timers, CSV output (OpenMP)
src/pf_track_mpi.c      hybrid MPI + OpenMP version (includes pf_track.c)
src/pf_track_mt.c       K independent targets on MPI rank groups (includes pf_track_mpi.c)
src/pf_*.h, *.cu, *_acc.c  shared model + CPU / CUDA / OpenACC back ends
src/test/               resampling tests, GPU toolchain smoke test
slurm/                  Slurm scripts (submit from repo root)
scripts/                plotting / analysis / checks
results/                CSV, job logs, plots, tables
```

See [REPRODUCE.md](REPRODUCE.md) for exact commands.
