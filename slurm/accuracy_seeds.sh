#!/bin/bash
# T7 multi-seed accuracy: the same configurations as the published runs, but
# over many seeds, so accuracy is reported as mean +- sd and min / max
# instead of the single seed 12345 of jobs 34211 / 37988.
#
# The seed drives everything random in pf_track: the radar measurement noise,
# the cueing offset of the prior, the particle cloud, the process noise, the
# resampling offsets and the impact draws. The truth trajectory is fixed.
#
# Configurations (pf_track, OpenMP, 32 threads, close/cores, parallel resampling):
#   acc_1e5         N = 1e5, 3 radars
#   acc_1e6         N = 1e6, 3 radars
#   radars_3/6/12   N = 1e5, 3 / 6 / 12 radars  (radars_3 is acc_1e5 under its sweep name:
#                   it is run once and the table reuses it)
# A run that fails (e.g. "filter collapsed", exit 2) is logged as RUN FAILED
# and counted as missing by scripts/accuracy_table.py; it is never dropped silently.
#
# Submit from the REPO ROOT:
#     mkdir -p results && sbatch slurm/accuracy_seeds.sh
#     sbatch --export=ALL,SEEDS="$(seq -s ' ' 1 20)" slurm/accuracy_seeds.sh    # more seeds
# Then (login node):
#     module load matplotlib/3.7.2-gfbf-2023a
#     python3 scripts/accuracy_table.py results/accuracy_<jobid>.csv > results/accuracy_<jobid>_table.md
# Local test:
#     SEEDS="1 2 3" SIZES="20000" STEPS=40 THREADS=4 bash slurm/accuracy_seeds.sh
#
# Produces:
#     results/accuracy_<jobid>.out    environment + per-run summaries + failures
#     results/accuracy_<jobid>.csv    one pf_track row per (configuration, seed)
#
# Cost: per seed ~0.25 s (1e5) + ~1.8 s (1e6) + ~0.7 s (6 and 12 radars) at
# 32 cores (job 37988) -> 10 seeds ~30 s of runs; the 15 min limit is slack.
#
#SBATCH --job-name=pf-accuracy
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=results/accuracy_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/omp_common.sh
oc_modules
oc_record
oc_build_pf_track

SEEDS=${SEEDS:-"1 2 3 4 5 6 7 8 9 10"}
THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-32}}
SIZES=${SIZES:-"100000 1000000"}           # acc_<N>, 3 radars
RADAR_N=${RADAR_N:-$(echo "$SIZES" | awk '{print $1}')}
RADARS=${RADARS:-"6 12"}                   # 3 radars at RADAR_N = acc_<RADAR_N>
STEPS=${STEPS:-200}; ENSEMBLE=${ENSEMBLE:-2000}
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=$THREADS
echo "seeds:       $SEEDS"
echo "threads:     $THREADS (OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES)   steps $STEPS  ensemble $ENSEMBLE"

CSV=$OUTDIR/accuracy_${JOBID}.csv
"$BUILD/pf_track" --header > "$CSV"
FAILED=0
run() {  # run <label> <seed> <args...>
    local label=$1 seed=$2 rc=0; shift 2
    "$BUILD/pf_track" --label "$label" --seed "$seed" --steps "$STEPS" --ensemble "$ENSEMBLE" \
        --resample parallel "$@" >> "$CSV" || rc=$?
    if [ "$rc" != 0 ]; then echo "RUN FAILED: $label seed=$seed exit=$rc $*"; FAILED=$(( FAILED + 1 )); fi
}

for s in $SEEDS; do
    echo "== seed $s =="
    for N in $SIZES; do run "acc_$(oc_size "$N")" "$s" --particles "$N" --radars 3; done
    for R in $RADARS; do run "radars_$R" "$s" --particles "$RADAR_N" --radars "$R"; done
done

echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) runs, $FAILED failed) =="
