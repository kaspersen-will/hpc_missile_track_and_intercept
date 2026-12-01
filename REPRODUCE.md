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
The job builds on the node, probes `srun` then `mpirun` as launcher, prints
the core bindings, runs `test_resample_mpi` and `scripts/check_mpi.sh`, then
times N=1e6 as `pf_track` 32 threads, `pf_track_mpi` 1x32 and 2x16.
Binding: `srun --cpu-bind=cores` (or `mpirun --map-by slot:PE=<threads>
--bind-to core`), `OMP_PROC_BIND=close`, `OMP_PLACES=cores`.

### Build and check by hand

```bash
module load OpenMPI/4.1.5-GCC-12.3.0     # macOS: brew install open-mpi libomp
make                                     # build/pf_track, pf_track_mpi, test_resample(_mpi)
scripts/check_mpi.sh                     # PARTICLES=..., SEEDS="...", MPIRUN="srun" NP_FLAG=-n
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

## Single run by hand (compute node only)

```bash
gcc -O3 -march=native -fopenmp -std=c11 src/pf_track.c -lm -o build/pf_track
OMP_NUM_THREADS=8 ./build/pf_track --particles 100000 --steps 200
./build/pf_track --header      # CSV column names
```
MPI: `OMP_NUM_THREADS=16 mpirun -np 2 ./build/pf_track_mpi ...` takes the same options.
Options: `--particles --steps --radars --ensemble --impact-every --seed --label --resample serial|parallel`
(default `parallel`; `serial` reproduces the job 34211 baseline).
