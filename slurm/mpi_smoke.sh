#!/bin/bash
# Smoke test for the hybrid MPI + OpenMP tracker on one node:
# 2 ranks x 16 threads = 32 physical cores (student QOS: 64 CPUs incl. SMT).
#
# Submit from the REPO ROOT:
#     mkdir -p results && sbatch slurm/mpi_smoke.sh
#
# Produces:
#     results/mpi_smoke_<jobid>.csv   one row per run (pf_track_mpi --header;
#                                     the pf_track reference row has the
#                                     OpenMP columns only)
#     results/mpi_smoke_<jobid>.out   environment, launcher, bindings,
#                                     correctness checks, summaries
#
# Steps: build on the node -> pick a launcher that works (srun, else
# mpirun) -> test_resample_mpi + scripts/check_mpi.sh (N=1e5) -> one
# timed run each at N=1e6: pf_track 32t, pf_track_mpi 1x32 and 2x16.
#
#SBATCH --job-name=pf-mpi-smoke
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=results/mpi_smoke_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load OpenMPI/4.1.5-GCC-12.3.0

echo "== Reproducibility record =="
echo "date:        $(date -Is)"
echo "node:        $(hostname)"
echo "job:         $SLURM_JOB_ID  ntasks=$SLURM_NTASKS cpus-per-task=$SLURM_CPUS_PER_TASK"
echo "git commit:  $(git rev-parse --short HEAD 2>/dev/null || echo n/a)  $(git status --porcelain --untracked-files=no | wc -l) uncommitted file(s)"
echo "compiler:    $(gcc --version | head -1)"
echo "mpicc:       $(mpicc --showme 2>/dev/null || echo n/a)"
echo "mpirun:      $(mpirun --version 2>/dev/null | head -1)"
echo "slurm:       $(srun --version)"
module list 2>&1 | sed 's/^/  /'
lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node' | sed 's/^/  /'

# ---- build on the compute node (-march=native must match it) --------------
CFLAGS="-O3 -march=native -fopenmp -std=c11 -Wall"
echo "CFLAGS:      $CFLAGS"
mkdir -p build
gcc   $CFLAGS src/pf_track.c                 -lm -o build/pf_track
mpicc $CFLAGS src/pf_track_mpi.c             -lm -o build/pf_track_mpi
mpicc $CFLAGS src/test/test_resample_mpi.c   -lm -o build/test_resample_mpi

# ---- binding: one rank per block of physical cores, threads packed --------
export OMP_PROC_BIND=close
export OMP_PLACES=cores

# launch <ranks> <threads/rank> <cmd...>
# srun binds each rank to its own <threads> cores; the mpirun fallback does
# the same with --map-by slot:PE=<threads>.
LAUNCHER=""
launch() {
    local np=$1 nt=$2; shift 2
    if [ "$LAUNCHER" = srun ]; then
        OMP_NUM_THREADS=$nt srun --ntasks=$np --cpus-per-task=$nt --cpu-bind=cores "$@"
    else
        OMP_NUM_THREADS=$nt mpirun -np $np --map-by slot:PE=$nt --bind-to core "$@"
    fi
}
echo "== launcher probe =="
for L in srun mpirun; do
    LAUNCHER=$L
    if launch 2 16 ./build/test_resample_mpi 1000 >/dev/null 2>&1; then break; fi
    echo "  $L failed"; LAUNCHER=""
done
[ -n "$LAUNCHER" ] || { echo "no working MPI launcher"; exit 1; }
echo "  using $LAUNCHER"
echo "== bindings (2 x 16) =="
if [ "$LAUNCHER" = srun ]; then
    OMP_NUM_THREADS=16 srun --ntasks=2 --cpus-per-task=16 --cpu-bind=cores,verbose true 2>&1 | sed 's/^/  /'
else
    OMP_NUM_THREADS=16 mpirun -np 2 --map-by slot:PE=16 --bind-to core --report-bindings true 2>&1 | sed 's/^/  /'
fi

# ---- correctness first ----------------------------------------------------
echo "== test_resample_mpi (2 x 16) =="
launch 2 16 ./build/test_resample_mpi
echo "== check_mpi.sh (N=1e5, correctness only: unbound, oversubscribed) =="
MPIRUN="mpirun --oversubscribe --bind-to none" SEEDS="12345" scripts/check_mpi.sh || echo "WARNING: check_mpi.sh FAILED (see above)"

# ---- timed smoke runs -----------------------------------------------------
CSV=results/mpi_smoke_${SLURM_JOB_ID}.csv
./build/pf_track_mpi --header > "$CSV"
ARGS="--particles 1000000 --steps 200 --ensemble 2000 --seed 12345"
echo "== timed runs, N=1e6 =="
OMP_NUM_THREADS=32 ./build/pf_track --label omp_1x32 $ARGS >> "$CSV"
launch 1 32 ./build/pf_track_mpi --label mpi_1x32 $ARGS >> "$CSV"
launch 2 16 ./build/pf_track_mpi --label mpi_2x16 $ARGS >> "$CSV"
echo "== done: $CSV =="
cat "$CSV"
