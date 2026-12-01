#!/bin/bash
# Smoke test for the hybrid MPI + OpenMP tracker on one node:
# 2 ranks x 16 threads = 32 physical cores (student QOS: 64 CPUs incl. SMT).
#
# Submit from the REPO ROOT:
#     mkdir -p results && sbatch slurm/mpi_smoke.sh
#
# Produces:
#     results/mpi_smoke_<jobid>.csv   one row per run (pf_track_mpi --header;
#                                     the pf_track reference row is padded
#                                     with ranks=1 and empty comm columns)
#     results/mpi_smoke_<jobid>.out   environment, launcher, bindings,
#                                     correctness checks, summaries
#
# Steps: build on the node -> pick a launcher whose MEASURED binding is
# right (srun --cpu-bind=cores, else srun --hint=nomultithread, else mpirun;
# see slurm/hybrid_common.sh) -> test_resample_mpi + scripts/check_mpi.sh
# (N=1e5) -> one timed run each at N=1e6: pf_track 32t, pf_track_mpi 1x32
# and 2x16.
#
# Changes after checking against guide 03 (Slurm hybrid layouts):
#   * every srun passes --cpus-per-task (not inherited from sbatch since
#     Slurm 22.05) and the layout explicitly;
#   * the old script printed the binding but did not check it. Whether srun
#     steps inherit --hint=nomultithread is version dependent; without it,
#     --cpu-bind=cores gives a rank 16 hardware threads = 8 physical cores.
#     The binding is now checked per rank (distinct physical cores, no core
#     shared between ranks) and the launcher is chosen by that check;
#   * binaries go to build/job_<id>/ so concurrent jobs cannot overwrite them;
#   * allocation is 32 tasks x 1 CPU (as the other hybrid jobs), so any
#     ranks x threads split of the 32 cores fits as a job step.
#
#SBATCH --job-name=pf-mpi-smoke
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=results/mpi_smoke_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/hybrid_common.sh
hc_modules
hc_record
hc_build

hc_pick_launcher 1 2 16
hc_check_layouts 1 1x32

# ---- correctness first ----------------------------------------------------
echo "== test_resample_mpi (2 x 16) =="
launch 1 2 16 "$BUILD/test_resample_mpi"
echo "== check_mpi.sh (N=1e5, correctness only: unbound, oversubscribed) =="
BIN=$BUILD MPIRUN="mpirun --oversubscribe --bind-to none" SEEDS="12345" scripts/check_mpi.sh || echo "WARNING: check_mpi.sh FAILED (see above)"

# ---- timed smoke runs -----------------------------------------------------
CSV=$OUTDIR/mpi_smoke_${JOBID}.csv
"$BUILD/pf_track_mpi" --header > "$CSV" 2>/dev/null || launch 1 1 1 "$BUILD/pf_track_mpi" --header > "$CSV"
echo "== timed runs, N=1e6 =="
run_omp omp_1x32 32 --particles 1000000
run_mpi mpi_1x32 1 1 32 --particles 1000000
run_mpi mpi_2x16 1 2 16 --particles 1000000
echo "== done: $CSV =="
cat "$CSV"
