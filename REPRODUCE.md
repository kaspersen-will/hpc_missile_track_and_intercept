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

| Stage | `--comm blocking` (default) | `--comm overlap` |
|---|---|---|
| weight | `Allreduce` x3, each needing the previous one (max log-weight; weight sum; packed [sum w², weighted mean xyz]) | one `Allgather` of 6 doubles per rank (per-rank log-sum-exp summaries, merged identically on every rank) |
| resample | `Exscan` (rank offset in the two-level prefix sum), `Exscan(MAX)` (CDF slice bounds), `Alltoall` + `Alltoallv` (rebalance to N/P per rank; own block copied by threads outside MPI), `Allreduce` (12 moments for roughening) | offsets, slice bounds and all send/receive counts come from the weight-stage `Allgather`; `Ialltoallv` overlapped with the moment sums (over the walk output) and the self copy, `Iallreduce` of the moments overlapped with the self copy, `MPI_Testall` progress calls in between |
| impact | `Reduce_scatter` (drawn ensemble states to the ranks that propagate them), `Allreduce` (impact sums) | same |

The two modes are the same binary. Why the overlap mode looks like this
(dependency analysis, rejected alternatives such as chunk pipelining and
deferring the impact reduction) is in the header of `src/pf_track_mpi.c`.
`blocking` is bit-identical to `pf_track` at 1 rank x 1 thread; `overlap` sums
in a different order and is checked within noise.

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

**Re-running 2-4 after the self-block fix.** In jobs 43609-43611 each rank's
own resample block still went through `Alltoallv`, single-threaded: at 1x32
that was 0.97 s of 2.87 s at N=1e6 (34% of the run, with 0% of the particles
moving), which made threads-per-rank layouts look worse than they are. The
fix does not change any result (bit-identical at 1 thread per rank), only the
time. The scripts need no change; re-submit 2-4 exactly as above (they read
the new best layout from the new layouts CSV). The `Alltoallv (s)` table
column is now `rebalance t_xchg (s)` and includes the threaded self copy.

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

### Communication optimisation: blocking vs overlap (`slurm/hybrid_overlap.sh`)

Measured motivation: on 2 nodes the weight-stage `Allreduce`s took 0.3-0.5 s,
~25% of the run (table "One node vs two nodes", job 43611). The job runs
`--comm blocking`, `--comm overlap` and `--comm overlap --progress none` (no
`MPI_Testall` progress calls: Open MPI 4.1 has no asynchronous progress
thread, so this measures whether the calls matter) from the same binary,
back to back for every layout, mode and layout order rotated per repeat,
3 repeats. One script, two allocations, each the full 32-core QOS (so they
run one after the other):

```bash
cd ~/hpc_missile_track_and_intercept && mkdir -p results
O2=$(sbatch --parsable slurm/hybrid_overlap.sh)                       # 2 nodes x 16 cores
O1=$(sbatch --parsable --nodes=1 --ntasks-per-node=32 --nodelist=julia slurm/hybrid_overlap.sh)   # 1 node x 32
echo "overlap 2-node $O2  1-node $O1"
# after both finished
module load matplotlib/3.7.2-gfbf-2023a
python3 scripts/plot_overlap.py results/hybrid_overlap_$O2.csv results/hybrid_overlap_$O1.csv
```

| allocation | layouts (N = 1e6, 1e5) | N = 1e7 | checks | walltime (limit) | cost |
|---|---|---|---|---|---|
| 2 nodes x 16 | 1+1 x16, 2+2 x8, 4+4 x4, 16+16 x1 | 1+1 x16, 16+16 x1 | binding of every layout, `test_resample_mpi` (both modes) across the nodes | ~12 min (30) | ~7 core-h |
| 1 node x 32 (julia) | 1x32, 2x16, 4x8, 8x4, 16x2, 32x1 | 1x32, 32x1 | same + `check_mpi.sh` for both modes | ~14 min (30) | ~7.5 core-h |

Check in each log: `RESULT: PASS` for both `test_resample_mpi` lines, and in
the 1-node log `CHECK_MPI: PASS`.

| file | content |
|---|---|
| `results/hybrid_overlap_<id>.{out,csv}` | labels `ovl_<N>_n<nodes>`, column `comm_mode` = `blocking` / `overlap` / `overlap_noprog` |
| `results/hybrid_overlap_<O2>_<O1>.png` | per allocation at N=1e6: run time per layout and mode (speedup over blocking on the overlap bars); time inside MPI (max over ranks) with the least-waiting rank marked |
| `results/hybrid_overlap_<O2>_<O1>_table.md` | every size and layout: median time, speedup, whether it beats the run-to-run spread, comm max/min overall and in the weight stage, rebalance time, worst update, deadline share, n_resample and RMSE per mode (must agree within noise) |

What to expect, and how to read it: the fused weight stage removes 2 of the 3
dependent collectives per update and all 3 scan/count collectives per
resample, so the gain is the latency of those calls, largest on 2 nodes with
many ranks. Comm time that is waiting for the slower node (`t_comm_weight`
max well above `t_comm_weight_min`, `t_compute_imbalance` > 1 on 2 nodes)
cannot be hidden by any overlap and will remain. At 1 rank both modes call no
collectives, so 1x32 should be unchanged.

Local dry run:
```bash
NODES=2 PER_NODE=4 SIZES="20000" BIG_SIZES="" STEPS=40 REPEATS=1 bash slurm/hybrid_overlap.sh
NODES=1 PER_NODE=4 SIZES="20000" BIG_SIZES="" STEPS=40 REPEATS=1 bash slurm/hybrid_overlap.sh
python3 scripts/plot_overlap.py results/local_test/hybrid_overlap_*.csv
```

### Build and check by hand

```bash
module load OpenMPI/4.1.5-GCC-12.3.0     # macOS: brew install open-mpi libomp
make                                     # build/pf_track, pf_track_mpi, test_resample(_mpi)
scripts/check_mpi.sh                     # PARTICLES=..., SEEDS="...", BIN=build/job_<id>, MPIRUN="srun" NP_FLAG=-n
OMP_NUM_THREADS=16 mpirun -np 2 ./build/pf_track_mpi --particles 1000000
OMP_NUM_THREADS=16 mpirun -np 2 ./build/pf_track_mpi --particles 1000000 --comm overlap   # --progress test|none
./build/pf_track_mpi --header
```
`check_mpi.sh` passes when (1) the distributed resampler picks the same
particles as the serial kernels at 1-4 ranks, in both modes (for `overlap`
also: merged weight sum = 1 and the overlapped moments equal the moments of
the output), (2) with `--comm blocking`, 1 rank x 1 thread gives the same
n_resample, RMSE, final error, impact error and spread as `pf_track` at
1 thread (with `--comm overlap`: identical or within the tolerance of (3)), and
(3) 2/3/4 ranks agree with 1 rank within 5% RMSE and 0.25 x impact spread, in
both modes. `COMMS="blocking"` restricts it to one mode. `pf_track` itself is not run-to-run reproducible at more than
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
| `t_xchg` | rebalance wall time (max): `Alltoall` (counts) + threaded copy of the rank's own block + `Alltoallv` of the off-rank blocks. The self copy is compute, so it is in `t_xchg` but not in `t_comm_*` (in jobs 43609-43611 the self block still went through `Alltoallv`, single-threaded, and was counted as comm) |
| `xchg_frac` | particles sent to another rank per resample / N |
| `t_compute_imbalance` | max / mean over ranks of (t_total - t_comm) |
| `comm_mode` | `blocking`, `overlap`, or `overlap_noprog` (`--comm overlap --progress none`) |
| `t_comm_min`, `t_comm_weight_min` | time inside MPI calls, total and weight stage, of the rank that spent the LEAST (roughly the communication cost without waiting for slower ranks; max - min ~ waiting) |

In `overlap` mode `t_comm_*` is the exposed communication (time inside the
posts, `MPI_Testall` and waits), and `t_xchg` is the wall time from posting
the `Ialltoallv` to its completion, including the overlapped moment sums and
self copy.

### Multi-target capacity: targets within the deadline vs cores (`src/pf_track_mt.c`, `slurm/multitarget.sh`)

The proposal promised that the number of objects tracked within the deadline
grows with the node count (decision O2, option B). `pf_track_mt` tracks
`--targets K` independent ballistic objects: every radar measures every
object, the measurements arrive labelled by object (no data association),
and every object has its own particle filter and impact ensemble, exactly
the filter of `pf_track_mpi` (the file `#include`s it; `pf_track` and
`pf_track_mpi` are unchanged: same outputs, `check_mpi.sh` and
`check_ref.sh` pass).

- **Objects.** Target 0 is the usual scenario and seed. Target k >= 1 has its
  own seed and launch state drawn from `(seed, k)`: bearing 0-360 deg, 100-140
  km from the defended point, 60-80 km altitude, 2-3 km/s towards the
  defended point +-10 deg, sinking at 600-1000 m/s. Draws that would reach
  the ground within `--steps` are rejected, so all objects stay airborne for
  the run. They do not depend on ranks, groups or threads.
- **Decomposition.** `MPI_Comm_split` cuts the P ranks into G = P / R groups
  of R consecutive ranks (`--ranks-per-target R`, default P). Target k goes
  to group k mod G (round robin; when G does not divide K some groups hold
  one target more: `targets_per_group_max/min`). Inside a group the targets
  are updated one after another, each with the distributed filter on the
  group's communicator (`--comm blocking|overlap` as before). R = 1 is one
  rank per target with no MPI inside a target; R = P is one group.
- **Deadline.** Measurements of all objects arrive together every 100 ms, so
  a *frame* is done when the slowest group has updated all its targets.
  After each frame one `MPI_Allreduce(MAX)` (outside the timed frame;
  `t_frame_sync`) gives the frame latency = max over groups and starts the
  next frame together, as the next radar frame would. `deadline_frac` = share
  of frames within 100 ms. `--max-misses X` stops a run once more than X
  frames missed (`steps_done` < `steps`).
- **Impact phase.** `--impact-phase aligned` (default, as `pf_track`): every
  target runs its ensemble every 10th update, so all ensembles land in the
  same frame and that frame sets the capacity. `staggered`: target k runs it
  at (t + k) % 10 == 0, spreading the ensembles over the frames (target 0
  unchanged; no extra ensemble at the last step).

**Experiment.** One script, two allocations (each the whole 32-core QOS, so
the second waits in `QOSMaxCpuPerUserLimit`):
```bash
cd ~/hpc_missile_track_and_intercept && mkdir -p results
T1=$(sbatch --parsable slurm/multitarget.sh)                                   # julia, 1 node x 32 cores
T2=$(sbatch --parsable --nodes=2 --ntasks-per-node=16 slurm/multitarget.sh)    # julia + 2nd node, 16 + 16
echo "multitarget 1-node $T1  2-node $T2"
# after both finished
module load matplotlib/3.7.2-gfbf-2023a
python3 scripts/plot_multitarget.py results/multitarget_$T1.csv results/multitarget_$T2.csv
```
For every configuration the job searches K_max, the largest K with >= 99% of
200 frames within 100 ms: targets per group k = 1 first, then the next k is
predicted from the last passing run's p99 frame time (k x 100 ms / p99, at
least k + 1, at most 4k) until a run fails, then bisection. K = k x G
(identical groups: one more target on any group makes it a k + 1 group).
Runs that can no longer reach 99% stop early (`--max-misses 2`), so a search
is 3-4 runs. 1 rank per core (`TPR=1`, fastest layout in job 43610;
`TPR=<t>` in `--export` changes it).

| allocation | cores (nodes) | ranks per target R | N per target | phases | checks | walltime (limit) | cost |
|---|---|---|---|---|---|---|---|
| 1 node x 32 (julia) | 1, 2, 4, 8, 16, 32 | 1, 4, 16, all (where R <= ranks) | 1e5, 1e6 | aligned, then staggered | binding of every core count, `check_mt.sh` (both comm modes) | ~25 min (50) | ~15 core-h |
| 2 nodes x 16 | 32 (16 + 16), 16 (8 + 8), 16 (1 node, same allocation) | same | same | same | binding of every core count | ~15 min (50) | ~9 core-h |

Ranks are placed by block, so on 2 nodes a group of R <= 16 ranks stays on
one node (no network inside a target) and R = 32 spans both. Searches are
skipped (logged as `SKIPPED (time budget)`) once `BUDGET_MIN` (40) minutes of
the job are used; aligned runs come first. Check in the 1-node log:
`binding ...: OK` for every core count and `CHECK_MT: PASS`.

| file | content |
|---|---|
| `results/multitarget_<id>.csv` | one row per run; label `mt_<N>_n<nodes>_c<cores>_r<R>_<phase>` |
| `results/multitarget_<id>_targets.csv` | one row per target per run: RMSE, impact error / spread, per-target latency mean / p99 / max, launch altitude and speed, true impact point |
| `results/multitarget_<id>.out` | environment, bindings, `check_mt.sh`, search log (`=> ... K_max = ...` per configuration) |
| `results/multitarget_<T1>_<T2>_capacity.png` | K_max vs cores, one panel per N, one line per split R, aligned solid / staggered dashed, 2-node points hollow |
| `..._frames.png` | p99 frame time vs K at 32 cores on 1 node (filled = pass, hollow = fail) |
| `..._table.md` | K_max per configuration with its bracket (first failing K), frame mean / p99, group imbalance, comm share, per-target RMSE / impact error at K_max; best split per core count |

**Local check and dry run** (no Slurm; correctness and the scripts, not performance):
```bash
make && scripts/check_mt.sh          # PARTICLES, STEPS, KT, COMMS, BIN, MPIRUN as check_mpi.sh
PER_NODE=4 SIZES="20000" STEPS=40 ENSEMBLE=200 bash slurm/multitarget.sh
NODES=2 PER_NODE=2 SIZES="20000" STEPS=40 ENSEMBLE=200 PHASES=aligned bash slurm/multitarget.sh
python3 scripts/plot_multitarget.py results/local_test/multitarget_*.csv --out results/local_test/multitarget
```
`check_mt.sh` passes when (1) `--targets 1` with R = P gives the same
n_resample, RMSE, final / impact error, spread and moved fraction as
`pf_track_mpi` at 1x1, 2x1, 3x1, 2x2, in both comm modes (bit-identical:
same filter, communicator of the same size); (2) K = 5 targets on 4 ranks
as 1 group, 2 groups of 2 and 4 groups of 1 give per-target results within
the `check_mpi.sh` tolerance of each other, and target 0 of the R = 1 run
equals target 0 alone; (3) every target is tracked (RMSE < 150 m), round
robin over groups is right for K not divisible by G, the CSV row matches the
header, staggered runs, and `--max-misses` stops an overloaded run.

**CSV columns of `pf_track_mt`.** The first 35 are `pf_track_mpi`'s, aggregated
over targets: `particles` and `ensemble` per target; stage times = max over
ranks of the rank's sum over its targets; `n_resample` = sum over targets;
`cycle_*` / `deadline_frac` = frame latency (max over groups) over the frames
that ran; `rmse_pos_m`, `final_pos_err_m`, `impact_err_m`,
`impact_spread_m` = mean over targets; `t_compute_imbalance` excludes the
frame sync. Then:

| column | meaning |
|---|---|
| `targets`, `ranks_per_target`, `groups` | K, R, G = ranks / R |
| `targets_per_group_max`, `targets_per_group_min` | round-robin load: differ by 1 when G does not divide K |
| `impact_phase` | `aligned` or `staggered` |
| `steps_done` | frames run (< `steps` when `--max-misses` stopped the run) |
| `cycle_p99_ms` | 99th percentile frame latency (nearest rank) |
| `cycle_group_imbalance` | mean over frames of max / mean frame time over the groups holding targets |
| `target_lat_mean_ms`, `target_lat_max_ms` | one target's update (predict to impact) on its group, max over the group's ranks; mean / max over targets and frames |
| `rmse_pos_max_m`, `final_pos_err_max_m`, `impact_err_max_m` | worst target |
| `t_frame_sync` | time in the end-of-frame `Allreduce` (max over ranks; waiting for the slowest group) |

`--targets-csv FILE` (header: `pf_track_mt --header-targets`) appends one
row per target: label, target, group, targets, groups, ranks_per_target,
threads_per_rank, particles, impact_phase, comm_mode, seed, steps_done,
n_resample, rmse_pos_m, final_pos_err_m, impact_err_m, impact_spread_m,
lat_mean_ms, lat_p99_ms, lat_max_ms, z0_m, speed0_ms, true_impact_x_m,
true_impact_y_m.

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

## 6. Profiling, thread binding / NUMA, multi-seed accuracy (OpenMP `pf_track`)

Three jobs, four submissions. They only build and run `src/pf_track.c` (outputs
unchanged) and share `slurm/omp_common.sh` (same record / build conventions as
the other jobs; builds go to `build/job_<id>/` or `build/gprof_<id>/`).
The QOS allows 32 physical cores at a time, so the 32-core jobs run one after
another; the others wait with `QOSMaxCpuPerUserLimit`, which is harmless.

```bash
cd ~/hpc_missile_track_and_intercept
mkdir -p results
bash scripts/fetch_stream.sh                                  # login node: STREAM 5.10 source + sha256 check
sbatch slurm/prof_gprof.sh                                    # T6 gprof, 1 core
sbatch slurm/numa_stream.sh                                   # T6 STREAM + O6, split 16+16 cores
sbatch --distribution=block:block slurm/numa_stream.sh        # same, 32 cores in one NUMA domain
sbatch slurm/accuracy_seeds.sh                                # T7, 10 seeds
```

After the jobs (login node; `<S>` = split job, `<O>` = one-socket job):
```bash
module load matplotlib/3.7.2-gfbf-2023a
python3 scripts/gprof_summary.py results/gprof_<id>.csv > results/gprof_<id>_summary.md   # the job already writes it
python3 scripts/stage_bandwidth.py --stream results/stream_<S>.csv results/stream_<O>.csv \
    --runs results/numa_<S>.csv results/numa_<O>.csv --out results/bandwidth_<S>_<O> > results/bandwidth_<S>_<O>_table.md
python3 scripts/plot_numa.py results/numa_<S>.csv results/numa_<O>.csv > results/numa_<S>_<O>_table.md
python3 scripts/accuracy_table.py results/accuracy_<id>.csv \
    --ref results/opt_resample_37988.csv results/baseline_34211.csv > results/accuracy_<id>_table.md
```

| script | allocation | walltime (limit) | what it runs |
|---|---|---|---|
| `prof_gprof.sh` | julia, 1 core, 4 GB | ~5 min (20) | serial build (no `-fopenmp`) as `plain`, `pg_O3` (-pg) and `pg_noinline` (-pg -fno-inline), N = 1e5 and 1e6, 200 steps, seed 12345 |
| `numa_stream.sh` | julia, 32 cores (`--ntasks=32`), 16 GB | ~15 min (30) | STREAM 1..32 threads one domain / both domains; stage sweep N = 1e6 at 1, 2, 4, 8 threads; O6 at N = 1e6 and 1e7, 3 repeats |
| `accuracy_seeds.sh` | julia, 32 cores, 8 GB | ~2 min (15) | seeds 1-10 x {N = 1e5, 1e6 (3 radars); N = 1e5 with 6 and 12 radars}, 32 threads |

**gprof (T6).** gprof samples only one thread, so the profile is of the serial
build. Builds are linked `-static` when possible (otherwise the time inside
`libm.so` is invisible to gprof; the log says which) and use `-fno-ipa-cp
-fno-ipa-sra` because gprof ignores clone symbols such as `rk4.constprop.0`
and books their time to the preceding function. `pg_O3` is the code as
measured (small functions inlined into `main`, so it shows libm vs the rest);
`pg_noinline` keeps every function's symbol so the call graph splits `rk4`
between predict (`main`) and the impact ensemble (`propagate_to_ground`).
The summary lists the -pg overhead (vs `plain`) and the share of wall time
gprof actually sampled.

**STREAM (T6).** `third_party/stream/stream.c` v5.10 (git-ignored; fetched by
`scripts/fetch_stream.sh`, sha256 checked), built in the job with `gcc -O3
-march=native -mcmodel=medium -fopenmp -DSTREAM_ARRAY_SIZE=268435456 -DNTIMES=10`:
2 GiB per array, 4x the node's 512 MiB L3, unmodified ("standard" result).
`OMP_PROC_BIND=close` with explicit `OMP_PLACES` (one place per allocated
physical core): `one` = the first T cores of NUMA domain A, `both` = T/2 from
each domain. Arrays are first-touched by the same threads, so memory is local.

**Per-stage bandwidth (T6).** `scripts/stage_bandwidth.py` prints the byte
model per stage (bytes per particle per update, with the breakdown by array,
write-allocate counted), the GB moved per run (bytes x N x events), and for
every run: stage time, GB/s, % of STREAM Triad at the same thread count and
the same number of NUMA domains, and core-ns per particle. Below 25% of
STREAM the stage is called compute-bound. Plot: `results/bandwidth_<S>_<O>_stream.png`.

**Binding / NUMA (O6).** One allocation cannot hold both 32 cores in one
domain and 16 + 16, so `numa_stream.sh` is submitted twice: with the script's
default `--distribution=block:cyclic` (16 + 16, as job 43609 got) and with
`--distribution=block:block` (32 + 0). The job reads its cpuset, maps each
core to its NUMA node and runs only the configurations the allocation holds;
`alloc` in the CSV and the log line `allocation (cores in A + B)` say what
Slurm actually gave. If the one-socket job still reports `16+16` (busy node),
resubmit it later. Configurations (N = 1e6 and 1e7, 3 repeats, interleaved,
order rotated per repeat):

| config | threads | binding | cores |
|---|---|---|---|
| `close32` / `spread32` | 32 | close / spread, `OMP_PLACES=cores` | all 32 (same set: control); one vs two domains = one-socket job vs split job |
| `close16` / `spread16` | 16 | close / spread, `OMP_PLACES=cores` | first 16 places / every 2nd place |
| `one16` | 16 | close, explicit places | 16 cores of domain A |
| `split16` | 16 | close, explicit places | 8 of A + 8 of B (split job only) |

`numactl --hardware` / `--show` and `lscpu` go to `results/numa_<id>_hardware.txt`;
every configuration's thread placement is measured once with
`OMP_DISPLAY_AFFINITY` (`results/numa_<id>_affinity.txt`) and its threads per
domain go into column `threads_A_B` (e.g. `16/0`, `8/8`).
`scripts/plot_numa.py` prints time, per-stage times, cycle mean / max and
deadline hit-rate per configuration with run-to-run min / max, then the
ratios close vs spread, one vs two domains at 16 and at 32 threads.

**Multi-seed accuracy (T7).** Seeds 1-10 (`--export=ALL,SEEDS="..."` for
more). The seed changes measurement noise, prior offset, particles, process
noise, resampling and impact draws; the truth trajectory is fixed. Failed runs
are logged as `RUN FAILED` and reported as missing seeds by the table script.
`--ref` places the old single-seed (12345) numbers inside the distribution (z-score).

**Output files**

| file | content |
|---|---|
| `results/gprof_<id>.{out,csv}` | log (builds, link type, top of each profile), one pf_track row per run (`<build>_<N>`) |
| `results/gprof_<id>_<build>_<N>_{flat,callgraph}.txt` | `gprof -b -p` / `-q` for `pg_O3` and `pg_noinline`, N = 1e5 and 1e6 |
| `results/gprof_<id>_summary.md` | overhead, sampled share, top functions tagged by stage, inclusive times, rk4 by caller |
| `results/numa_<id>.{out,csv}` | log; columns `job,alloc,config,proc_bind,places,threads_A_B` + pf_track columns (labels `sweep_1e6`, `bind_<N>`) |
| `results/numa_<id>_{hardware,affinity}.txt` | numactl / lscpu; OMP_DISPLAY_AFFINITY per configuration |
| `results/stream_<id>.csv` | `job,alloc,layout,threads,threads_A_B,kernel,best_MBps,avg_s,min_s,max_s,validated` |
| `results/bandwidth_<S>_<O>_table.md`, `_stream.png` | byte model, GB moved, per-stage GB/s vs STREAM |
| `results/numa_<S>_<O>_table.md`, `_time.png`, `_deadline.png` | O6 table + comparisons, stage bars, deadline vs time |
| `results/accuracy_<id>.{out,csv}`, `_table.md`, `_accuracy.png` | per-seed rows; mean +- sd [min, max] per configuration |

**Local dry run** (no Slurm: `make` build, tiny sizes, output in the
git-ignored `results/local_test/`; without `lscpu` (macOS) or with a single
NUMA node the topology is FAKED as two halves; gprof needs Linux):
```bash
bash scripts/fetch_stream.sh
STREAM_N=2000000 SIZES="20000" SWEEP_N=20000 STEPS=40 REPEATS=1 bash slurm/numa_stream.sh
SIZES="20000" STEPS=40 bash slurm/prof_gprof.sh
SEEDS="1 2 3" SIZES="20000" STEPS=40 THREADS=4 bash slurm/accuracy_seeds.sh
```

## 7. Debris footprint stage (T5): CPU (OpenMP) and CUDA

A ground-hazard analysis. At a break-up trigger chosen by the user, the
tracked object splits into fragments, and the stage predicts where the
debris lands. The trigger is an altitude (`--breakup-alt H`, m) or a dynamic
pressure (`--breakup-q Q`, Pa); the code does not model what causes the
break-up. Outputs: the footprint, the probability of debris in given ground
zones, and the spread of arrival times. Only fragment propagation and the
ground footprint are modelled.

The stage runs **inside the update, right after the impact stage**, at the
same cadence (every 10th update + the last one). For each of M_d ensemble
members:
1. Pick the member's particle with the same draw as the impact stage, and
   integrate it with RK4 (nominal β) until the first full step past the
   trigger. The break-up is late by at most one 0.1 s step. A member already
   past the trigger breaks up immediately; one that lands first counts as
   intact.
2. Split it into K fragments. Each fragment gets β = BETA x median x
   exp(σ g), log-normal, plus an isotropic Δv ~ N(0, dv²) per axis, and is
   integrated to the ground with the same RK4 and interpolation as the
   impact stage.

The cost is O(M_d) parent legs plus O(M_d K) fragment legs, and the M_d K
fragments are the parallel loop.

It is built on the shared driver (`pf_driver.h`). `src/pf_track.c`,
`src/pf_track_mpi.c` and `src/pf_track_cuda.cu` are unchanged:

| file | role |
|---|---|
| `src/pf_debris.h` | model and per-member / per-fragment bodies (`PF_HD`, shared by CPU and GPU), CLI, statistics, CSV columns |
| `src/pf_physics.inc` | `pf_deriv_b` / `pf_rk4_b` (β as an argument, same expressions), `pf_qdyn`; existing functions untouched |
| `src/pf_debris_cpu.h` | OpenMP: parallel for over members, then one flat `parallel for schedule(dynamic,64)` over M_d x K with reductions |
| `src/pf_track_cuda_debris.cu` | `#include`s `pf_track_cuda.cu` (main renamed) + 1 thread / member, 1 thread / fragment kernels, two-pass reductions, 248 B D2H per evaluation |
| `src/test/test_debris.c`, `scripts/check_debris.sh` | unit tests and the local check |

**Options** (`pf_track_ref`, `pf_track_cuda_debris`; the stage is off unless `--fragments K > 0`):

| option | default | meaning |
|---|---|---|
| `--fragments K` | 0 (off) | fragments per member |
| `--debris-members M_d` | `--ensemble` | members of the debris ensemble |
| `--breakup-alt H` / `--breakup-q Q` | alt 20000 | trigger: z <= H (m) or ½ρv² >= Q (Pa) |
| `--frag-beta-median F`, `--frag-beta-sigma S` | 0.5, 0.5 | β_k = BETA · F · exp(S g) |
| `--frag-dv V` | 20 | isotropic velocity kick, m/s per axis |
| `--zone cx,cy,r` | none | ground zone (circle, m), repeatable, up to 8 |
| `--debris-out FILE` | | fragment impacts of the last evaluation (written after the clocks stop) |
| `--debris-verify` | | with K = 1, no spread, F = 1: check the debris sums == impact sums exactly |

**CSV.** With `--fragments K > 0`, 30 columns follow the 35 driver columns.
`--header` prints them only when given together with `--fragments`. Plain
`--header` and every row with the stage off are unchanged:
`fragments,debris_members,breakup_mode,breakup_value,frag_beta_median,frag_beta_sigma,frag_dv,`
`t_debris` (s, host wall time of the stage, which blocks until its results are on the host),
`t_debris_dev` (GPU: device time between cudaEvents; CPU: = t_debris), `n_debris` (evaluations),
`debris_ms_max` (slowest evaluation), then the footprint of the **last** evaluation:
`deb_hits,deb_intact_frac,deb_mean_x,deb_mean_y,deb_ell_a95_m,deb_ell_b95_m,deb_ell_angle_deg,`
`deb_ell_area_km2` (95% ellipse from the covariance, χ²₂ = 5.991), `deb_xmin..deb_ymax`
(bounding box), `toa_mean_s,toa_sd_s,toa_min_s,toa_max_s` (arrival time from the last update),
`zones` (`cx:cy:r;...`), `p_zone_frag` (fraction of all fragments in each zone, `;`-separated),
`p_zone_any` (fraction of members with at least one fragment in the zone, i.e. P(any debris)).
The stage's time is part of `cycle_*_ms` / `deadline_frac` / `t_total`.

**Validation** (`scripts/check_debris.sh`, also gate 1 of both jobs):
- Unit tests, FP64 and FP32:
  - K = 1 with no spread lands bit for bit where the impact member lands, for an immediate, a mid-flight and a never-reached trigger (altitude and q).
  - Drag-free (β = ∞) against the closed-form parabola, within the linear-interpolation bound g h²/(8|v_z|).
  - Drag-free with Δv: sd of the landing points and arrival times against the first-order analytic spread, within 3%.
  - Break-up happens on the first step past the trigger.
  - Ellipse of a known Gaussian cloud.
- `--debris-verify` at 1 thread (seeds x resample modes x both triggers, FP64 and FP32).
- With the stage on, the tracker's columns are identical to the stage-off run.
- Header and field counts.
- Lock-step `--selftest` with the two debris rows:
  - `debris (footprint, toa)`: hits exact, means / ellipse axes / arrival times to 1e-9 (FP64) or 1e-4 (FP32), relative.
  - `debris (zone counts)`: may differ by at most 1e-4 of the fragments.
- With the stage off, the rows are identical to `main`. This was checked locally against a build of `main` (3 seeds x 2 resample modes, FP64 and FP32), and `scripts/check_ref.sh` still passes.

**Jobs** (submit from the repo root):
```bash
cd ~/hpc_missile_track_and_intercept
mkdir -p results
sbatch slurm/debris_cpu.sh                              # julia, 32 cores: gates + CPU sweeps
sbatch --nodelist=haskell slurm/debris_gpu.sh           # RTX 6000 Ada (sm_89)
sbatch --nodelist=julia   slurm/debris_gpu.sh           # Blackwell (sm_120)
# afterwards (login node)
module load matplotlib/3.7.2-gfbf-2023a
python3 scripts/plot_debris.py --cpu results/debris_cpu_<job>.csv \
    --off results/debris_cpu_off_<job>.csv --map results/debris_map_<job>.csv \
    --gpu results/debris_gpu_haskell_<job>.csv results/debris_gpu_julia_<job>.csv \
    --out results/debris > results/debris_table.md
```

Fixed parameters for both jobs:
- N = 1e5 particles, 200 updates, impact ensemble 2000, seed 12345 → 20 debris evaluations per run
- β median 0.5, σ 0.5, dv 20 m/s, break-up at 20 km
- zones `35000,700,1000` (around the intact impact point), `30000,1000,2000`, `25000,0,2000` (up-range)

| script | allocation | walltime (limit) | what it runs (labels) |
|---|---|---|---|
| `debris_cpu.sh` | julia, 32 cores, 8 GB | ~15 min (45) | `thr_T` T = 1..32 (K = 32, M_d = 2000); `k_K` K = 1..256; `m_M` M_d = 250..16000 (K = 32); `alt_H` / `q_Q` other triggers; `conv_K_M` (one evaluation, K 1..256 x M_d 250..16000); `map` (K = 64, M_d = 4000, `--debris-out`); stage-off rows in `debris_cpu_off_<job>.csv`. 3 repeats, interleaved |
| `debris_gpu.sh` | 1 GPU + 8 cores, 32 GB | ~10-20 min (45) | build `pf_track_cuda_debris` (+ FP32), `check_debris.sh` with gcc, GPU-vs-CPU selftest (stops on FP64 failure); `k_K` K = 1..1024, `m_M` M_d = 250..64000, `big_K_M` up to 4.1M fragments, FP64 and `_fp32`, 3 repeats |

**Figures** (`--out PREFIX`):
- `_threads`: CPU time per evaluation and speedup / efficiency against threads.
- `_cost`: time per evaluation and worst update against M_d x K, for CPU 32 cores and each GPU, with the 100 ms line and the stage-off worst update.
- `_convergence`: |statistic − reference| against M_d x K, with a 1/√ guide. P(any debris) depends on K itself, so it is compared within the same K.
- `_map`: density grid, 95% ellipse, convex hull of all fragments and of the 95% closest, the zones with P(any debris), the true intact impact point, and an arrival-time histogram.

The table states, for each configuration, whether the worst update stays within 100 ms, plus the GPU speedup over the CPU and FP32 vs FP64.

**MPI mapping (not implemented, `pf_track_mpi.c` is another thread's):**
- Split the members over ranks, exactly as the impact ensemble is split now.
- Each rank runs both phases for its members.
- One `MPI_Reduce` of a fixed vector: 17 sums + 6 extremes (as maxima) + 8 zone "any" counts.

Communication is independent of K, and the "any" flags are per member, so they reduce as counts. The OpenACC back end has no debris stage and rejects `--fragments` with a message.

**Local dry run** (no `SLURM_JOB_ID`: small sizes, `results/local_test/`; without
`nvcc` the GPU script uses the CPU binary as a stand-in, which tests the
pipeline, not the GPU):
```bash
scripts/check_debris.sh
bash slurm/debris_cpu.sh
bash slurm/debris_gpu.sh

## 8. Sensor placement: Monte Carlo task farm (`src/placement_farm.c`)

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

## 9. Library comparison I: Stone Soup (particle filter, EKF, UKF) on identical inputs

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

## 10. Library comparison II: CUB vs hand-written scans vs Thrust (GPU resampling)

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

## Single run by hand (compute node only)

```bash
gcc -O3 -march=native -fopenmp -std=c11 src/pf_track.c -lm -o build/pf_track
OMP_NUM_THREADS=8 ./build/pf_track --particles 100000 --steps 200
./build/pf_track --header      # CSV column names
```
MPI: `OMP_NUM_THREADS=16 mpirun -np 2 ./build/pf_track_mpi ...` takes the same options.
Options: `--particles --steps --radars --ensemble --impact-every --seed --label --resample serial|parallel`
(default `parallel`; `serial` reproduces the job 34211 baseline), `--radar-file CSV` / `--radars-at "x,y,z;..."`
(explicit radar positions in metres, section 8; `pf_track` only).
`pf_track_ref` / `pf_track_cuda` / `pf_track_acc` take the same options plus `--transfer resident|step` and `--selftest UPDATES`.
