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

## Single run by hand (compute node only)

```bash
gcc -O3 -march=native -fopenmp -std=c11 src/pf_track.c -lm -o build/pf_track
OMP_NUM_THREADS=8 ./build/pf_track --particles 100000 --steps 200
./build/pf_track --header      # CSV column names
```
MPI: `OMP_NUM_THREADS=16 mpirun -np 2 ./build/pf_track_mpi ...` takes the same options.
Options: `--particles --steps --radars --ensemble --impact-every --seed --label --resample serial|parallel`
(default `parallel`; `serial` reproduces the job 34211 baseline).
