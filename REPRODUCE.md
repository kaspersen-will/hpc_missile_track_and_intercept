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

## 3. GPU smoke test (toolchain check only)

```bash
sbatch slurm/ncu_test.sh                       # any GPU node
sbatch --nodelist=julia slurm/ncu_test.sh      # specific node
```
`ncu` is expected to fail with `ERR_NVGPUCTRPERM`: GPU performance counters are
locked on this cluster (confirmed with admins). Use `nsys` timings instead.

## 4. GPU experiment: CUDA and OpenACC ports (predict + weight + resample + impact ensemble)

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
Options: `--particles --steps --radars --ensemble --impact-every --seed --label --resample serial|parallel`
(default `parallel`; `serial` reproduces the job 34211 baseline).
`pf_track_ref` / `pf_track_cuda` / `pf_track_acc` take the same options plus `--transfer resident|step` and `--selftest UPDATES`.
