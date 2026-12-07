# Reproducing the experiments

All commands run from the repository root on the SciTech cluster.
`results/` must exist before `sbatch`, otherwise Slurm cannot write the log.

## 1. Baseline + OpenMP thread sweep (one node)

```bash
mkdir -p results
sbatch slurm/baseline_omp.sh             # ~10-20 min of compute, 64 cores
squeue -u $USER                          # wait for it to finish
python3 scripts/plot_baseline.py results/baseline_<jobid>.csv
```

What the job runs (all on one node, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`):

| label | particles | threads | purpose |
|---|---|---|---|
| `strong_1e5` | 100 000 | 1..64 | strong scaling, reduced problem (baseline = 1 thread) |
| `strong_1e6` | 1 000 000 | 1..64 | same at 10x size (problem-size sensitivity) |
| `radars_3/6/12` | 100 000 | 16 | sensitivity to sensor count (weight-stage cost, accuracy) |

Fixed: 200 tracking steps (20 s at 10 Hz), impact ensemble 2000, seed 12345, 3 repeats.
The job log records the node, git commit, compiler, modules, CPU model and `CFLAGS`.

## 2. Optimisation: parallel prefix-sum resampling (before vs after)

```bash
mkdir -p results
sbatch slurm/opt_resample.sh             # ~20 min of compute, 32 cores
module load matplotlib/3.7.2-gfbf-2023a  # same 2023a toolchain as the build
python3 scripts/compare_resample.py results/opt_resample_<jobid>.csv > results/opt_resample_<jobid>_table.md
```

Same binary for both sides; only `--resample serial|parallel` changes, and the
modes are interleaved inside each repeat.

| label | particles | threads | purpose |
|---|---|---|---|
| `serial_1e6` / `parallel_1e6` | 1 000 000 | 1..32 | main before/after strong scaling |
| `serial_1e5` / `parallel_1e5` | 100 000 | 1..32 | same on the small problem |
| `serial_1e7` / `parallel_1e7` | 10 000 000 | 16, 32 | deadline stress test (100 ms per update) |

The job first runs `build/test_resample` (32 threads): the parallel walk must
pick exactly the same particles as the serial walk on the same CDF, and the
two CDFs must agree to within 1e-12. At 1-2 threads the two modes give
bit-identical CSV rows; at higher thread counts they differ slightly because
a blocked sum rounds differently from a running sum, and the filter carries that forward.

## 3. Hybrid MPI + OpenMP (`src/pf_track_mpi.c`)

One target's particle set is split across MPI ranks (rank r owns global
particles `[N*r/P, N*(r+1)/P)`), with OpenMP threads inside each rank. The
source `#include`s `pf_track.c` for the physics and RNG, so `pf_track` and its
results are unchanged. Random numbers are keyed on the global particle index,
so 1 rank reproduces `pf_track` bit-for-bit at 1 thread.

| Stage | Communication |
|---|---|
| weight | `Allreduce` (max log-weight; weight sum; packed [sum w², weighted mean xyz]) |
| resample | `Exscan` (rank offset in the two-level prefix sum), `Exscan(MAX)` (CDF slice bounds), `Alltoall` + `Alltoallv` (rebalance to N/P per rank), `Allreduce` (12 moments for roughening) |
| impact | `Reduce_scatter` (drawn ensemble states to the ranks that propagate them), `Allreduce` (impact sums) |

### Smoke test on the cluster (2 ranks x 16 threads)

```bash
mkdir -p results
sbatch slurm/mpi_smoke.sh                # ~5 min, julia, 32 physical cores
```
The job builds on the node into `build/job_<jobid>/`, picks the launcher
whose **measured** core binding is right, runs `test_resample_mpi` and
`scripts/check_mpi.sh`, then times N=1e6 as `pf_track` 32 threads,
`pf_track_mpi` 1x32 and 2x16. Check two lines in the log before going on:
`binding 1n x 2r x 16t via ...: OK` and `CHECK_MPI: PASS`.

**Placement** (all hybrid jobs, `slurm/hybrid_common.sh`): `--hint=nomultithread`
(one thread per physical core), `OMP_NUM_THREADS=<threads per rank>`,
`OMP_PROC_BIND=close`, `OMP_PLACES=cores`, and every `srun` gets
`--ntasks/--ntasks-per-node/--cpus-per-task` explicitly (srun no longer
inherits `--cpus-per-task` from sbatch). `scripts/binding_report.sh` runs under
the same launcher and the job checks that each rank owns exactly
`<threads>` distinct physical cores and that no core is shared. Launchers are
tried in the order `srun --cpu-bind=cores` (guide 03), `srun
--hint=nomultithread` (for Slurm versions whose job steps do not inherit the
hint, where `--cpu-bind=cores` would give a rank SMT siblings instead of
cores), `mpirun --map-by ppr:<r>:node:PE=<t> --bind-to core`. The log names the
one used.

### Hybrid experiments: submission order

The QOS allows 32 physical cores per user **in total** (64 CPUs counted as
hardware threads), so these jobs run one at a time; extra ones wait with
`QOSMaxCpuPerUserLimit`, which is harmless. Submit from the repo root:

```bash
mkdir -p results
# 1. smoke test, then read its binding + CHECK_MPI lines (above)
sbatch slurm/mpi_smoke.sh
# 2. layouts; 3 + 4 wait for it and take the fastest layout from its CSV
L=$(sbatch --parsable slurm/hybrid_layouts.sh)
S=$(sbatch --parsable --dependency=afterok:$L --export=ALL,LAYOUT_CSV=results/hybrid_layouts_$L.csv slurm/hybrid_scaling.sh)
M=$(sbatch --parsable --dependency=afterok:$L --export=ALL,LAYOUT_CSV=results/hybrid_layouts_$L.csv slurm/hybrid_multinode.sh)
echo "layouts $L  scaling $S  multinode $M"
# 5. after all three finished
module load matplotlib/3.7.2-gfbf-2023a
python3 scripts/plot_hybrid.py --layouts results/hybrid_layouts_$L.csv \
    --scaling results/hybrid_scaling_$S.csv --multinode results/hybrid_multinode_$M.csv
```
The 2-node job needs both big nodes, which the `gpu` and `interactive`
partitions share, so it may wait longest; it is safe to submit it early.
`TPR=<threads per rank>` in `--export` replaces `LAYOUT_CSV`.

| # | script | allocation | walltime (limit) | cost | runs (x3 repeats, interleaved, order rotated per repeat) |
|---|---|---|---|---|---|
| 1 | `mpi_smoke.sh` | 1 node, 32 cores | ~5 min (20) | ~3 core-h | checks + 3 timed runs at 1e6 |
| 2 | `hybrid_layouts.sh` | julia, 32 cores | ~5 min (20) | ~3 core-h | 1x32, 2x16, 4x8, 8x4, 16x2, 32x1 + `pf_track` 32t, at 1e6 and 1e5 |
| 3 | `hybrid_scaling.sh` | julia, 32 cores | ~20 min (40) | ~11 core-h | strong 1..32 cores at 1e6 and 1e5 (series 1xc, best layout, cx1); weak 31,250 particles/core; 1e7 at 16 and 32 cores |
| 4 | `hybrid_multinode.sh` | 2 nodes x 16 cores | ~13 min (30) | ~7 core-h | 16 cores on 1 node vs 8+8 on 2 nodes; 32 cores as 2 x 16; strong 1..16 cores/node on 1 and 2 nodes; weak on 1 and 2 nodes |

Core-hours are for 32 physical cores; Slurm accounting counts hardware
threads, i.e. twice these numbers. Each `.out` log records date, job, node
list, git commit, compiler, `mpicc`/`mpirun`/Slurm versions, MPI transport
layers, modules, CPU model and `-march=native` target of every node, `CFLAGS`,
the launcher and the per-rank core binding of every layout used.

**Expected output files**

| file | content |
|---|---|
| `results/mpi_smoke_<id>.{out,csv}` | smoke test |
| `results/hybrid_layouts_<id>.csv` | labels `layout_<N>_n1` (`pf_track_mpi`), `omp_<N>_n1` (`pf_track`, comm columns empty) |
| `results/hybrid_layouts_<id>_affinity.txt` | OpenMP thread -> CPU placement for each layout (`OMP_DISPLAY_AFFINITY`) |
| `results/hybrid_scaling_<id>.csv` | `strong_<N>_n1`, `weak_31250pc_n1`, `deadline_1e7_n1` |
| `results/hybrid_multinode_<id>.csv` | `samecores_1e6_n{1,2}`, `wide_1e6_n2`, `strong_<N>_n{1,2}`, `weak_31250pc_n{1,2}` |
| `results/hybrid_<L>_<S>_<M>_layouts.png` | per-stage compute vs comm (hatched) for each layout |
| `..._strong.png` | speedup and efficiency vs cores: 1xc, best layout, cx1, 1 node vs 2 nodes |
| `..._weak.png` | weak efficiency T(1)/T(c), whole run and without the fixed-size impact ensemble |
| `..._comm.png` | share of the run inside MPI calls vs cores |
| `..._karpflatt.png` | Karp-Flatt serial fraction vs cores (rising = growing overhead, not a fixed serial part) |
| `..._deadline.png` | updates within 100 ms and worst update vs cores, per N, 1 vs 2 nodes |
| `..._table.md` | every number behind the figures, run-to-run spread, stage-timer sum check |

**Local dry run** (no Slurm; tests the scripts and plots, not performance):
without `SLURM_JOB_ID` the jobs run with `mpirun --oversubscribe`, skip the
binding check and write to the git-ignored `results/local_test/`:
```bash
CORES=4 SIZES="20000" STEPS=40 bash slurm/hybrid_layouts.sh
CORES=8 TPR=2 STRONG_SIZES="40000" WEAK_PER_CORE=5000 DEADLINE_SIZES="100000" STEPS=40 bash slurm/hybrid_scaling.sh
PER_NODE=4 TPR=2 STRONG_SIZES="40000" SAME_SIZES=40000 WEAK_PER_CORE=5000 STEPS=40 bash slurm/hybrid_multinode.sh
python3 scripts/plot_hybrid.py --layouts results/local_test/hybrid_layouts_*.csv \
    --scaling results/local_test/hybrid_scaling_*.csv --multinode results/local_test/hybrid_multinode_*.csv
```

### Build and check by hand

```bash
module load OpenMPI/4.1.5-GCC-12.3.0     # macOS: brew install open-mpi libomp
make                                     # build/pf_track, pf_track_mpi, test_resample(_mpi)
scripts/check_mpi.sh                     # PARTICLES=..., SEEDS="...", BIN=build/job_<id>, MPIRUN="srun" NP_FLAG=-n
OMP_NUM_THREADS=16 mpirun -np 2 ./build/pf_track_mpi --particles 1000000
./build/pf_track_mpi --header
```
`check_mpi.sh` passes when (1) the distributed resampler picks the same
particles as the serial kernels at 1-4 ranks, (2) 1 rank x 1 thread gives the
same n_resample, RMSE, final error, impact error and spread as `pf_track` at
1 thread, and (3) 2/3/4 ranks agree with 1 rank within 5% RMSE and 0.25 x
impact spread. `pf_track` itself is not run-to-run reproducible at more than
one thread (OpenMP reduction order, `schedule(dynamic)` in the impact stage),
so bit-identity is only checked at 1 thread.

### CSV columns added by `pf_track_mpi`

The first 22 columns match `pf_track`. `threads` = ranks x threads_per_rank
(total cores). Stage times are the max over ranks. The per-update latency
(`cycle_*`, `deadline_frac`) uses the max over ranks of each update.

| column | meaning |
|---|---|
| `ranks`, `threads_per_rank` | layout |
| `t_comm_max`, `t_comm_mean` | time inside MPI calls (max / mean over ranks); includes waiting for slower ranks |
| `t_comm_weight`, `t_comm_resample`, `t_comm_impact` | same, per stage (max over ranks) |
| `t_xchg` | `Alltoall` + `Alltoallv` rebalance only (max) |
| `xchg_frac` | particles sent to another rank per resample / N |
| `t_compute_imbalance` | max / mean over ranks of (t_total - t_comm) |

## 4. GPU smoke test (toolchain check only)

```bash
sbatch slurm/ncu_test.sh                       # any GPU node
sbatch --nodelist=julia slurm/ncu_test.sh      # specific node
```
`ncu` is expected to fail with `ERR_NVGPUCTRPERM`: GPU performance counters are
locked on this cluster (confirmed with admins). Use `nsys` timings instead.

## 5. GPU experiment: CUDA and OpenACC ports (predict + weight + resample + impact ensemble)

```bash
mkdir -p results
sbatch --nodelist=haskell slurm/gpu_cuda.sh    # CUDA, RTX 6000 Ada (sm_89)
sbatch --nodelist=julia   slurm/gpu_cuda.sh    # CUDA, Blackwell (sm_120)
sbatch --nodelist=haskell slurm/gpu_acc.sh     # OpenACC, same job with MODEL=acc
sbatch --nodelist=julia   slurm/gpu_acc.sh
sbatch slurm/cpu_breakeven.sh                  # CPU 32 cores at the same N (small-N end of the break-even)
# afterwards (login node): CUDA alone
module load matplotlib/3.7.2-gfbf-2023a
python3 scripts/plot_gpu.py results/gpu_cuda_haskell_<job>.csv results/gpu_cuda_julia_<job>.csv \
    --cpu results/opt_resample_37988.csv results/cpu_breakeven_<job>.csv \
    --out results/gpu_cuda > results/gpu_cuda_table.md
# CPU vs CUDA vs OpenACC on the same figures + the programming-model table
python3 scripts/plot_gpu.py results/gpu_cuda_haskell_<job>.csv results/gpu_cuda_julia_<job>.csv \
    results/gpu_acc_haskell_<job>.csv results/gpu_acc_julia_<job>.csv \
    --cpu results/opt_resample_37988.csv results/cpu_breakeven_<job>.csv \
    --out results/gpu_models > results/gpu_models_table.md
```

Expected walltime: 5-15 min per GPU job, CUDA or OpenACC (limit 45 min; most
of it is the two builds and the 1e7 runs with per-update copies), ~5 min for
`cpu_breakeven.sh`.

`slurm/gpu_acc.sh` is only a Slurm header that runs `slurm/gpu_cuda.sh` with
`MODEL=acc`, so both models go through the same build log, gates, sweep, nsys
and nvidia-smi code. Differences for OpenACC: the build is
`nvc -O3 -acc=gpu -gpu=ccnative -Minfo=accel` (knob `ACC_GPU`, e.g.
`cc89,cc120`), and its `-Minfo=accel` output is saved to
`results/gpu_acc_minfo_<node>_<job>.txt` (what was offloaded, data clauses,
implicit copies: quote a line in the report). nsys also traces `openacc`, and
step 3c runs one N = 1e6 tracker run with `NVCOMPILER_ACC_TIME=1` (the OpenACC
runtime's per-construct device times, in the log).

**Plot outputs** (`--out PREFIX`): `_time` (time vs N, speedup), `_transfer`,
`_stages` (one panel per back end and GPU), `_deadline`, and `_models` (FP64
resident only: CPU 32 cores vs CUDA vs OpenACC, time vs N and seconds per
stage at 1e6 / 1e7). The printed tables end with the programming-model table:
code lines per back end, lines changed vs the CPU back end, `#pragma acc` /
CUDA-specific line counts, time at 1e6 / 1e7, speedup, transfer share
(resident / `--transfer step`), D2H bytes per update.

**Code layout** (one physics/RNG source for every back end):

| file | role |
|---|---|
| `src/pf_model.h`, `src/pf_physics.inc` | constants, counter-based RNG, physics, per-particle stage bodies; `__host__ __device__` under nvcc |
| `src/pf_backend.h` | back-end interface (`PfBackend` table) |
| `src/pf_backend_cpu.h` | OpenMP back end (same loops as `pf_track.c`) |
| `src/pf_driver.h` | CLI, world, filter control flow, latency, CSV, lock-step self-test |
| `src/pf_track_ref.c` | CPU build of the driver (runs on a laptop) |
| `src/pf_track_cuda.cu` | CUDA back end + `main` |
| `src/pf_backend_acc.h`, `src/pf_track_acc.c` | OpenACC back end + `main` |

Each port only fills `PfBackend`; driver, CLI and CSV stay the same, so the
rows are directly comparable (column `backend` = `cpu-omp` / `cuda` / `openacc`).

**OpenACC vs CUDA, design differences** (details in the header of
`src/pf_backend_acc.h`):
- Same residency: particles, weights, CDF and all measurements are entered
  once (`acc enter data`); with `--transfer resident` nothing goes H2D during
  the run and the same 48 B per update come back (weight-stage reductions).
  OpenACC reductions always land in host scalars, so a resample also returns
  the 12 moment sums (96 B) and the 6 roughening sds go back as kernel
  arguments; CUDA keeps them on the device.
- Resampling CDF: CUB `DeviceScan` in CUDA; in OpenACC a three-level blocked
  scan (chunks of 128, groups of 128, one `acc serial` scan of N/16384 group
  sums), all on the device.
- All OpenACC constructs are synchronous (one queue, one host wait per
  kernel); CUDA only synchronises when a result is needed.
- Stage columns: CUDA = device time (cudaEvents); OpenACC = host wall time
  around the constructs (includes launch, waits and the reduction copies).
  Compare `t_total`; use nsys / `NVCOMPILER_ACC_TIME` for device-only times.

**What the job does**, in order (the log records node, commit, nvcc / host
compiler / nsys versions, modules, CPU, GPU name / compute capability / driver
/ clocks / power limit / PCIe, and the build flags):

1. Correctness, before any timing; the job stops if an FP64 check fails.
   - `scripts/check_ref.sh`: the shared code (`pf_track_ref`) reproduces
     `pf_track` at 1 thread (n_resample, RMSE, errors, spread identical), plus
     the self-test harness on the CPU.
   - `pf_track_cuda --selftest 60` (or `pf_track_acc`, N = 1e5): GPU and CPU back
     ends run in lock step; after every stage the particle states, weights, ESS,
     estimate and impact point are compared (FP64 tolerance 1e-10 relative; 1e-8
     for the roughened state, whose sd comes from a cancelling variance and so
     depends on the summation order of the moments), then the GPU is
     reset to the CPU state, so each stage is checked on identical inputs.
     Same for the FP32 build (looser tolerances, reported only).
   - End to end: `pf_track` (CPU at 1, 2, 4 and 8 threads) vs `pf_track_cuda` /
     `pf_track_acc`, same seed, N = 1e5 (3 seeds) and 1e6, checked by
     `scripts/check_gpu.py`: the GPU value has to lie inside the CPU's own
     [min, max] over those runs, widened by tolerances derived from the CPU's
     run-to-run spread (job 37988). The CPU band matters: for seed 1 the CPU
     alone gives n_resample 50-60 and footprint spread 480-580 m.
2. Sweep N = 1e4 ... 1e7, 3 repeats: FP64 resident, FP32 resident, and FP64
   with `--transfer step` (naive port: particles copied H2D and D2H every
   update) at 1e5 / 1e6 / 1e7. `nvidia-smi` samples every 100 ms in the
   background (`results/gpu_cuda_smi_<node>_<job>.csv`, run start times in
   `..._runs_...log`). `utilization.gpu` only says "a kernel was running".
3. `nsys profile --stats=true` of one N = 1e6 run (set `NSYS_STEP=1` for a
   second, per-update-copy run). Read `cuda_gpu_kern_sum`,
   `cuda_gpu_mem_time_sum`, `cuda_api_sum` from the log; copy the
   `.nsys-rep` (git-ignored) off the cluster for a timeline screenshot.

Knobs: `SIZES`, `STEP_SIZES`, `REPEATS`, `FP32=0`, `NSYS_N`, `NSYS_STEP`,
`CUDA_ARCH="89;120"` (fat binary instead of `-arch=native`), e.g.
`sbatch --nodelist=julia --export=ALL,REPEATS=5 slurm/gpu_cuda.sh`.

**Extra CSV columns** (after `resample_mode`, which is `gpu-scan` for the GPU):
`backend, device, precision, transfer, t_setup, h2d_s, d2h_s, h2d_mb, d2h_mb,
cycle_p50_ms, cycle_p99_ms, impact_x, impact_y`. For the GPU, `t_predict ...
t_impact` are **device** times from cudaEvents around each stage's kernels;
copies are in `h2d_s` / `d2h_s`; `t_total - stages - copies` is host-side
launch / synchronisation time. `t_setup` (context, allocation, measurement
upload, one warm-up update) is not part of `t_total`. `cycle_*` and
`deadline_frac` are wall-clock times per update, taken after the update's
results are on the host.

**By hand / locally (no GPU):**

```bash
scripts/check_ref.sh                       # builds build/pf_track{,_ref,_ref_fp32,_acc_host{,_fp32}}, runs the CPU checks
                                           # step 4 = OpenACC back end as plain C (pragmas ignored) vs CPU back end
# on a GPU node:
module load nvhpc/25.7
nvcc -O3 -std=c++17 -arch=native src/pf_track_cuda.cu -o build/pf_track_cuda
nvcc -O3 -std=c++17 -arch=native -DPF_FP32 src/pf_track_cuda.cu -o build/pf_track_cuda_fp32
./build/pf_track_cuda --particles 100000 --selftest 60
./build/pf_track_cuda --particles 1000000 [--transfer step]
nvc -O3 -acc=gpu -gpu=ccnative -Minfo=accel src/pf_track_acc.c -o build/pf_track_acc
nvc -O3 -acc=gpu -gpu=ccnative -DPF_FP32 src/pf_track_acc.c -o build/pf_track_acc_fp32
./build/pf_track_acc --particles 100000 --selftest 60
./build/pf_track_acc --particles 1000000 [--transfer step]
NVCOMPILER_ACC_TIME=1 ./build/pf_track_acc --particles 1000000   # per-construct device times
```

## Single run by hand (compute node only)

```bash
gcc -O3 -march=native -fopenmp -std=c11 src/pf_track.c -lm -o build/pf_track
OMP_NUM_THREADS=8 ./build/pf_track --particles 100000 --steps 200
./build/pf_track --header      # CSV column names
```
MPI: `OMP_NUM_THREADS=16 mpirun -np 2 ./build/pf_track_mpi ...` takes the same options.
Options: `--particles --steps --radars --ensemble --impact-every --seed --label --resample serial|parallel`
(default `parallel`; `serial` reproduces the job 34211 baseline).
`pf_track_ref` / `pf_track_cuda` / `pf_track_acc` take the same options plus `--transfer resident|step` and `--selftest UPDATES`.

## 6. Library comparison I: Stone Soup (particle filter, EKF, UKF) on identical inputs

Purpose: check our tracker against an established tracking library (Stone
Soup 1.9.1, Dstl) on **exactly the same inputs**, compare accuracy and time
per update at matched particle counts, and compare with Kalman filters
(EKF / UKF) to answer *why a particle filter at all*.

| file | role |
|---|---|
| `src/pf_dump.c` | writes the world of one seed to CSV: truth, radar positions + noise, every measurement, process noise, prior mean/sd, true impact point. Uses `pf_world_build` / `pf_config_from` from `pf_driver.h` (the code `scripts/check_ref.sh` shows reproduces `pf_track` bit for bit); `pf_track` itself is untouched |
| `scripts/ss_compare.py` | Stone Soup filters on a dumped world; custom `BallisticDragRK4` transition model (one RK4 step of gravity + exponential drag per update, discrete white-noise acceleration as in `pf_predict_particle`), `StackedRadars` (Stone Soup's `CartesianToElevationBearingRange` per radar, translation offset = radar position, one 9-D detection per update), `RougheningRegulariser` (our roughening) |
| `scripts/setup_stonesoup.sh` | records `module spider Python` and every install attempt; venv with `--system-site-packages` on top of the matplotlib/SciPy module, `pip install stonesoup`, then `--no-deps` and `--user` fallbacks |
| `slurm/stonesoup_compare.sh` | dumps worlds, runs `pf_track` (1 and 32 threads) and Stone Soup on them |
| `scripts/plot_stonesoup.py` | tables (Markdown) + `_accuracy.png`, `_time.png`, `_stress.png` |

Stone Soup filters (`--filters`): `pf_rough` = SIR, ESS < N/2 -> systematic
resampling, then our roughening (same algorithm as `pf_track`); `pf_mcmc` =
same with Stone Soup's stock `MCMCRegulariser` (Metropolis-Hastings move);
`pf_none` = no regularisation; `ekf`, `ukf` = extended / unscented Kalman
filter with the same two models.

**Cluster.** Install once on the login node (compute nodes may have no
internet), then submit:

```bash
mkdir -p results
bash scripts/setup_stonesoup.sh results/stonesoup_setup_login.log | tail -2   # STONESOUP_PYTHON=... on success
sbatch slurm/stonesoup_compare.sh       # CPU node, 32 cores, ~40-60 min; reuses $HOME/venvs/stonesoup
module load matplotlib/3.7.2-gfbf-2023a
python3 scripts/plot_stonesoup.py --c results/ss_c_<job>.csv --ss results/ss_stonesoup_<job>.csv \
    --out results/stonesoup_<job> > results/stonesoup_<job>_table.md
```
The job repeats the setup (and logs `module spider Python` and the install
outcome to `results/stonesoup_setup_<job>.log`; grep `STONESOUP_INSTALL`). If
Stone Soup is not importable it still runs the C part and says so.

**Laptop fallback** (if the cluster install is impossible; say so in the report):
```bash
# cluster: C rows only
sbatch --export=ALL,PHASES="c" slurm/stonesoup_compare.sh
# laptop (macOS: brew install libomp; any Python >= 3.10): everything, same seeds
python3 -m venv ~/venvs/stonesoup && ~/venvs/stonesoup/bin/pip install stonesoup==1.9.1 matplotlib
STONESOUP_PYTHON=~/venvs/stonesoup/bin/python bash slurm/stonesoup_compare.sh   # -> results/local_test/
python3 scripts/plot_stonesoup.py --c results/local_test/ss_c_local-*.csv \
    --ss results/local_test/ss_stonesoup_local-*.csv --out results/local_test/stonesoup
```
Accuracy rows from the laptop and the cluster are comparable (same worlds up
to libm last-bit differences: the start-up check prints them). For the
**speed** comparison use the C and Stone Soup rows from the same machine
(the laptop run includes its own `pf_track` rows); `--c` accepts several files.

Knobs: `SEEDS` (default `1 2 3 4 5`), `RADAR_SETS` (`3 1`; 1 radar = weak
geometry), `SIZES` (`1000 10000 100000 1000000`), `SS_FILTERS`, `MCMC_MAX` /
`NONE_MAX` (100000), `STRESS_SCALES` (`1 5 20`) and `STRESS_N` (100000),
`C_THREADS` (`1 32`), `PHASES` (`setup c ss`).

**Same inputs, checked.** `ss_compare.py` stops before any filtering unless
(1) the dumped measurements minus Stone Soup's measurement model evaluated on
the dumped truth look like the radar noise (mean ~0, sd ~1 in units of
sigma, per radar and component; a convention error gives offsets of radians
or kilometres) and Stone Soup's h(x) equals `pf_measure_d` on the truth to
1e-15 rad / 1e-11 m, and (2) its NumPy RK4 reproduces the dumped truth and
the true impact point (diff 0 / 1e-11 m locally). Conventions: both use x east,
y north, z up; azimuth = atan2(dy, dx) (from +x, counter-clockwise);
elevation = asin(dz / r) in Stone Soup, atan2(dz, hypot(dx, dy)) in ours
(identical). Stone Soup orders a measurement as (elevation, bearing, range).

**What is and is not identical.** Inputs, models, noise levels, prior,
ESS threshold, resampling scheme (systematic) and roughening bandwidth are
the same. Random numbers are not (Stone Soup uses NumPy generators), so
`pf_rough` vs `pf_track` agreement is statistical: compare means over seeds
(table "Paired, same seed and N"). Stone Soup's `SystematicResampler` sorts
the weights first (O(N log N)); its posterior mean is taken after resampling
(ours before). Timing = predict + weight/update + resample per update for both
(`pf_track`: `(t_predict + t_weight + t_resample) / steps`; the impact
ensemble is excluded on both sides). Stone Soup runs in one process with
BLAS pinned to one thread, so the like-for-like row is `pf_track 1t`.

**Expected output files**

| file | content |
|---|---|
| `results/stonesoup_<job>.out` | log: environment, convention/physics checks, one line per Stone Soup run |
| `results/stonesoup_setup_<job>.log` | `module spider Python` output, modules tried, every pip command and its exit code |
| `results/ss_world_<job>/r<R>/seed<S>_*.csv` | the exact inputs (truth, meas, radars, params) |
| `results/ss_c_<job>.csv` | `pf_track` rows (its usual 22 columns), labels `c_t1`, `c_t32` |
| `results/ss_stonesoup_<job>.csv` | Stone Soup rows: filter, N, seed, RMSE, final error, impact error/spread, final claimed position sd, resamples, time per update (mean/p50/p99/max); labels `ss_r<R>` and `stress_r3` |
| `results/stonesoup_<job>_{accuracy,time,stress}.png`, `_table.md` | figures and tables |

## 7. Library comparison II: CUB vs hand-written scans vs Thrust (GPU resampling)

Micro-benchmark of the resampling CDF (inclusive prefix sum of N FP64
weights, `cdf[N-1] = 1`) plus the systematic selection (parent of output
`i` = first `j` with `cdf[j] >= u0 + i/N`), N = 1e4 ... 1e8, cudaEvent timing,
median of 20 reps after 3 warm-ups. Source: `src/bench/scan_bench.cu`.

| variant | scan | selection |
|---|---|---|
| `cub` | `cub::DeviceScan::InclusiveSum` (single pass, decoupled look-back) | one thread per output, binary search = `pf_track_cuda.cu` |
| `cub_walk` | same | one thread per 32 outputs: one binary search, then the serial walk (our CPU parallel resampler) |
| `acc3` | the OpenACC back end's 3-level blocked scan, ported kernel for kernel (chunks of 128, groups of 128, one device thread over the group sums) | as `cub` |
| `blocked` | standard reduce-then-scan: 2048-element tiles, coalesced loads via shared memory, warp-shuffle block scans (3 kernels, reads w twice) | as `cub` |
| `thrust` | `thrust::inclusive_scan` (default allocator: temp storage allocated per call, timed) | `thrust::upper_bound` over a transform iterator |

Correctness, every variant and N, before its row counts: the CDF is compared
with a Kahan-compensated CPU running sum (`cdf_err`), the parents with the
serial walk on that CDF; a differing parent is accepted only if the reference
CDF puts `u_i` within `2 cdf_err` of that boundary (`unexplained` must be 0),
and no zero-weight particle (1% of them, `--zero-frac`) may be picked. Any
failure makes the row `FAIL` and the job exit non-zero. The CPU's plain
running sum (`pf_track --resample serial`) is measured against the same
reference (`cpu_cdf_err`) for context.

```bash
mkdir -p results
sbatch --nodelist=haskell slurm/scan_bench.sh     # RTX 6000 Ada, sm_89, ~5-10 min
sbatch --nodelist=julia   slurm/scan_bench.sh     # Blackwell, sm_120
module load matplotlib/3.7.2-gfbf-2023a
python3 scripts/plot_scan_bench.py results/scan_bench_haskell_<job>.csv results/scan_bench_julia_<job>.csv \
    --out results/scan_bench > results/scan_bench_table.md
```
By hand on a GPU node: `module load nvhpc/25.7 && nvcc -O3 -std=c++17 -arch=native
src/bench/scan_bench.cu -o build/scan_bench && ./build/scan_bench --sizes "1e6 1e8"`.
Knobs: `SIZES`, `REPS`, `WARMUP`, `ZERO_FRAC`, `VARIANTS`, `NSYS_N` (default
`1e7`; one `nsys profile --stats=true` run for kernel names and device times,
since ncu counters are locked), `CUDA_ARCH`.

Outputs: `results/scan_bench_<job>.out` (environment as in section 5, one line
per variant and N, `SCAN_BENCH:` verdict, nsys stats),
`results/scan_bench_<node>_<job>.csv`, `results/scan_bench.png` (scan time,
scan + selection time, scan GB/s vs N per GPU) and `results/scan_bench_table.md`.
`scan_gbs` = 16 B x N / scan time (read w + write cdf), the minimum traffic of
a single-pass scan; compare it with the GPU's memory bandwidth in the log.
