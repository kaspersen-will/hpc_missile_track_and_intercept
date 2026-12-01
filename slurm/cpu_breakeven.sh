#!/bin/bash
# CPU side of the GPU break-even: pf_track at 32 cores over the same particle
# counts as slurm/gpu_cuda.sh. results/opt_resample_37988.csv only has
# N = 1e5, 1e6, 1e7, so without this the break-even below 1e5 cannot be
# located (plot_gpu.py never extrapolates). Same binary, flags, binding and
# fixed parameters as slurm/opt_resample.sh; parallel resampling only.
#
# Submit from the REPO ROOT (CPU node, like the other OpenMP jobs):
#     mkdir -p results && sbatch slurm/cpu_breakeven.sh
# Then:
#     python3 scripts/plot_gpu.py results/gpu_cuda_<node>_<job>.csv \
#         --cpu results/opt_resample_37988.csv results/cpu_breakeven_<job>.csv
#
#SBATCH --job-name=pf-cpu-breakeven
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=results/cpu_breakeven_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load OpenMPI/4.1.5-GCC-12.3.0 || echo "WARNING: module load failed, using system gcc"

echo "== Reproducibility record =="
echo "date:        $(date -Is)"
echo "node:        $(hostname)"
echo "job:         $SLURM_JOB_ID  cpus-per-task=$SLURM_CPUS_PER_TASK"
echo "git commit:  $(git rev-parse --short HEAD 2>/dev/null || echo n/a)  $(git status --porcelain --untracked-files=no | wc -l) uncommitted file(s)"
echo "compiler:    $(gcc --version | head -1)"
module list 2>&1 | sed 's/^/  /'
lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node\(s\)|L3' | sed 's/^/  /'

CFLAGS="-O3 -march=native -fopenmp -std=c11 -Wall"
BUILD=build/job_$SLURM_JOB_ID
mkdir -p "$BUILD"
echo "CFLAGS:      $CFLAGS   (binaries in $BUILD/)"
gcc $CFLAGS src/pf_track.c -lm -o "$BUILD/pf_track"

export OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=32
CSV=results/cpu_breakeven_${SLURM_JOB_ID}.csv
"$BUILD/pf_track" --header > "$CSV"
SIZES=${SIZES:-"10000 30000 100000 300000 1000000 3000000 10000000"}
REPEATS=${REPEATS:-3}
for r in $(seq "$REPEATS"); do
    for n in $SIZES; do
        "$BUILD/pf_track" --label "parallel_$n" --particles "$n" --steps 200 --ensemble 2000 \
            --seed 12345 --resample parallel >> "$CSV"
    done
done
echo "== done: $CSV ($(($(wc -l < "$CSV") - 1)) runs) =="
