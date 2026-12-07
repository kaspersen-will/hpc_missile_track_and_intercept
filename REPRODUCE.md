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

## 6. Sensor placement: Monte Carlo task farm (`src/placement_farm.c`)

Where should the radars stand so that the tracker is most accurate? Each
candidate layout is scored by complete tracker runs (1e5 particles, 200
updates, 2000-member impact ensemble, the project's standard run) over K
seeds. The objective is the position RMSE (mean ± 95% CI over seeds); the
impact-footprint spread and impact error come second. This is the most
cluster-heavy experiment of the project (~7,800 tracker runs) and its
throughput numbers feed the EuroHPC core-hour estimate.

**Radar positions are configurable** in `pf_track`: `--radar-file CSV` (one
`x,y[,z]` per line, metres; `#` and header lines skipped) or
`--radars-at "x,y,z;x,y,z;..."`. The radar count is then the number of
positions. Without these options the code path is the old one: the default
world and every CSV column except the timings are unchanged (checked against
commit `e7c9c11`, see the checks below), and `pf_track_mpi`, which
`#include`s `pf_track.c`, is untouched (`check_mpi.sh` and `check_ref.sh` pass).

**Candidates** (`scripts/placement_layouts.py`, frame: defended point at the
origin, `u` along the target's ground track, `v` to its left):

| group | what | count |
|---|---|---|
| `grid` | 3 radars evenly on a ring of radius ρ centred at (u, v), rotated by φ: u = -140…40 km (step 20), v = 0/30/60 km, ρ = 5/10/20/30/40/60/80 km, φ = 0/60° | 420 |
| `ref` | the default 40 km rings with 3 / 6 / 12 radars (`ref3` = the default world, bit for bit) | 3 |
| `random_sbest` | 4000 random 3-radar layouts (u -150…50, v -60…60 km) are scored by the surrogate; the 32 best | 32 |
| `random_ctrl` | 32 of the remaining random layouts drawn at random (control group) | 32 |

The tracked part of the flight is u ≈ -120…-70 km at 70→52 km altitude; the
impact is at u ≈ +35 km.

**Surrogate** (`placement_farm --surrogate`): the posterior Cramér-Rao bound
along the true trajectory, with the tracker's own motion model (Jacobian of
one RK4 step), process noise, prior and measurement noise; the bound on the
footprint is the final covariance pushed through the Jacobian of the impact
point. ~0.2 ms per layout, so 4000 candidates cost under a second. It ignores
the filter's regularisation jitter and finite N, so the PF sits above it; the
question is whether it *ranks* layouts like the PF (Spearman / Kendall, and
how many of the PF's top 10 survive pruning to the surrogate's best q%).
Sanity check: for the default rings it gives 37.9 / 27.7 / 20.4 m for 3 / 6 /
12 radars, against the PF's 39.5 / 27.1 / 22.0 m in job 34211.

**Seeds**: the same seeds for every layout (common random numbers), so two
layouts are compared on the same prior offset and process-noise draws; the
tables report paired differences (vs `ref3` and vs the best layout). Tasks are
handed out seed-major, so a job that hits its time limit still has every
layout with fewer seeds.

**Farm** (`src/placement_farm.c`): `pf_track.c` is `#include`d with `main`
renamed, and each task calls it in-process with `--radars-at` (stdout captured),
so a farm row is exactly the row `pf_track` prints (checked). Dynamic load
balancing by a master that hands out one task index per request
(`MPI_Send`/`MPI_Iprobe`; every rank has the task list). The master is a
thread of rank 0 that sleeps 200 µs between polls (`MPI_THREAD_SERIALIZED`),
so rank 0 also runs tasks and no core is reserved for it; `--master-works 0`
gives a dedicated master rank instead. Each rank runs one tracker at a time
with `OMP_NUM_THREADS` = threads per run. Throughput is measured by the farm
itself: makespan from the first task start to the last result, runs/hour,
busy fraction = Σ run time / (workers × makespan), core-seconds per run.

### Submission order

The QOS allows 32 physical cores in total, so these run one after another
(extra jobs wait with `QOSMaxCpuPerUserLimit`). From `~/hpc_missile_track_and_intercept`:

```bash
mkdir -p results
C=$(sbatch --parsable slurm/placement_scaling.sh)
S=$(sbatch --parsable --dependency=afterok:$C --export=ALL,SCALING_CSV=results/placement_scaling_$C.csv slurm/placement_sweep.sh)
R=$(sbatch --parsable --dependency=afterok:$S --export=ALL,SWEEP=$S slurm/placement_refine.sh)
M=$(sbatch --parsable slurm/placement_multinode.sh)
echo "scaling $C  sweep $S  refine $R  multinode $M"
# after all four finished (login node)
module load matplotlib/3.7.2-gfbf-2023a
python3 scripts/plot_placement.py --sweep results/placement_sweep_$S.csv --refine results/placement_refine_$R.csv \
    --scaling results/placement_scaling_$C.csv --multinode results/placement_multinode_$M.csv \
    > results/placement_${S}_table.md
```
The sweep takes the threads per run with the highest runs/hour at 32 cores
from the scaling CSV (`TPR=<t>` in `--export` overrides; without either it
uses 1). The sweep does not need the scaling job to succeed: if `C` fails,
submit it alone with `sbatch slurm/placement_sweep.sh`.

| # | script | allocation | expected time (limit) | cost | what |
|---|---|---|---|---|---|
| 1 | `placement_scaling.sh` | julia, 32 cores | ~25 min (45) | ~13 core-h | throughput vs cores, 1/2/4/8 threads per run, 4 runs per core, 2 repeats; N = 1e6 cost probe |
| 2 | `placement_sweep.sh` | julia, 32 cores | ~25 min (45) | ~13 core-h | surrogate for 4000 random layouts; PF on 487 layouts × seeds 1-12 = 5844 runs |
| 3 | `placement_refine.sh` | julia, 32 cores | ~10 min (30) | ~6 core-h | best 16 by RMSE + 4 by footprint + `ref3`, seeds 13-100 (1848 runs); best 4 + `ref3` at N = 1e6, seeds 1-12 |
| 4 | `placement_multinode.sh` | 2 nodes × 16 cores | ~20 min (45) | ~11 core-h | same throughput series on 2 nodes (and the 1-node reference inside the same allocation), 1 and 4 threads per run |

Times are estimates from job 34211 (6.9 s per 1e5 run at 1 thread on julia);
the jobs have not been run yet. Each job builds on the node
(`build/job_<id>/`, `-march=native`), runs `scripts/check_placement.sh`
before any timing, picks the launcher by measured core binding
(`slurm/hybrid_common.sh`) and logs node, commit, compiler, MPI, modules and CPU.

**Correctness gate** (`scripts/check_placement.sh`, also runnable by hand):
1. `pf_track` vs `pf_track` built from `e7c9c11`: same `--header` and same CSV
   row (all non-timing columns) at 1 thread, both `--resample` modes, 3/6/12 radars;
2. `ref3` given explicitly (`--radars-at`, `--radar-file`) reproduces the default row;
3. farm rows = standalone `pf_track` rows for the same layout and seed, from
   rank 0's in-process worker, remote ranks, and with a dedicated master rank;
4. the bound falls with radar count. Last line `CHECK_PLACEMENT: PASS`.

**Output files** (`results/`):

| file | content |
|---|---|
| `placement_sweep_<S>.csv` | one row per (layout, seed): `task, layout_id, seed, rank, host, t_start, t_end, run_s, rc`, then the 22 `pf_track` columns |
| `placement_sweep_<S>_layouts.csv`, `_sur.csv` | the 487 PF layouts; the same with `crlb_rmse_m, crlb_final_m, crlb_impact_m, gdop_mid_m` |
| `placement_sweep_<S>_random_sur.csv` | all 4000 random candidates with the bound |
| `placement_sweep_<S>_summary.csv`, `placement_refine_<R>_summary.csv` | throughput of the production runs |
| `placement_refine_<R>.csv`, `_1e6.csv`, `_layouts.csv` | second round (seeds 13-100), N = 1e6 check |
| `placement_scaling_<C>.csv`, `placement_multinode_<M>.csv` | one row per configuration and repeat: nodes, ranks, threads per run, cores, runs, makespan, runs/hour, busy, core-s per run |
| `..._tasks.csv` | every task of the scaling runs (per-run times, host; load balance) |
| `placement_<S>_table.md` | best layouts (mean ± CI, paired Δ vs `ref3` and vs #1), best with all radars within 60 km of the defended point, footprint ranking, surrogate-vs-PF agreement and pruning recall, random pruned vs control, 1e5 vs 1e6, throughput, core-hour extrapolation |
| `placement_<S>_landscape_{rmse,impact,crlb}.png` | RMSE / footprint spread / bound over (u, ρ), one panel per (φ, v) |
| `placement_<S>_map.png` | ground track, impact, default / best / best-in-home-zone radars |
| `placement_<S>_surrogate.png` | bound vs PF per layout (RMSE and footprint) with rank correlations |
| `placement_<S>_random.png` | PF RMSE: grid vs surrogate-best random vs random control |
| `placement_<S>_scaling.png` | runs/hour and efficiency vs cores, per threads/run, 1 vs 2 nodes |

**EuroHPC extrapolation** (last table of `_table.md`): core-hours =
runs × measured core-seconds per run (1e5 from the sweep's own summary, 1e6
from the cost probe) × (1 + 0.062 (R − 3)) for R radars (weight-stage cost,
job 34211) / farm busy fraction (2-node measurement). Scenarios: this study;
the same grid with 100 seeds at 1e6; and a realistic search of 3-8 radars ×
2000 surrogate-pruned layouts × 50 seeds × 20 threat trajectories at 1e6
(and at 1e5, if the 1e6 table shows the ranking holds). The farm's limit at
scale is the single master: one ~0.3 kB message per run of several seconds,
i.e. ~10³ messages/s at 10⁴ ranks, which one thread handles; this is an
estimate, not measured beyond 32 ranks. Past that, use several masters or
hand out tasks in chunks.

**Local dry run** (no Slurm, `results/local_test/`, tests scripts and plots, not performance):
```bash
make build/pf_track build/placement_farm && scripts/check_placement.sh
CORES=4 TPRS="1 2" RUNS_PER_CORE=1 PARTICLES=5000 ENSEMBLE=300 COST=0 bash slurm/placement_scaling.sh
CORES=8 NSEEDS=3 PARTICLES=5000 ENSEMBLE=300 GRID_ARGS="--u=-120,-80,-40,0,40 --v=0,40 --rho=5,20,60" \
    NRANDOM=400 KSEL=4 bash slurm/placement_sweep.sh
SWEEP=<local id> CORES=8 SEED_HI=15 PARTICLES=5000 ENSEMBLE=300 N1E6=20000 bash slurm/placement_refine.sh
python3 scripts/plot_placement.py --sweep results/local_test/placement_sweep_<id>.csv \
    --refine results/local_test/placement_refine_<id>.csv --scaling results/local_test/placement_scaling_<id>.csv
```
(negative values in `GRID_ARGS` need the `--u=...` form.)

**By hand:**
```bash
./build/pf_track --radars-at "-110000,5000,0;-100000,15000,0;-95000,-5000,0" --particles 100000
python3 scripts/placement_layouts.py grid > lay.csv
mpirun -np 1 ./build/placement_farm --layouts lay.csv --surrogate sur.csv --surrogate-only
OMP_NUM_THREADS=1 mpirun -np 8 ./build/placement_farm --layouts lay.csv --seeds 1-4 \
    --pf-args "--particles 100000 --ensemble 2000" --out res.csv --summary sum.csv
```

## Single run by hand (compute node only)

```bash
gcc -O3 -march=native -fopenmp -std=c11 src/pf_track.c -lm -o build/pf_track
OMP_NUM_THREADS=8 ./build/pf_track --particles 100000 --steps 200
./build/pf_track --header      # CSV column names
```
MPI: `OMP_NUM_THREADS=16 mpirun -np 2 ./build/pf_track_mpi ...` takes the same options.
Options: `--particles --steps --radars --ensemble --impact-every --seed --label --resample serial|parallel`
(default `parallel`; `serial` reproduces the job 34211 baseline), `--radar-file CSV` / `--radars-at "x,y,z;..."`
(explicit radar positions in metres, section 6; `pf_track` only).
`pf_track_ref` / `pf_track_cuda` / `pf_track_acc` take the same options plus `--transfer resident|step` and `--selftest UPDATES`.
