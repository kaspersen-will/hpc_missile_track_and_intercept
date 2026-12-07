#!/bin/bash
# Layout sensitivity: ranks x threads at a FIXED 32 physical cores on one node
# (1x32, 2x16, 4x8, 8x4, 16x2, 32x1), plus the OpenMP-only binary pf_track at
# 32 threads as the reference, all in ONE allocation on the same node.
# Answers: which split of 32 cores into MPI ranks and OpenMP threads is
# fastest, and how much of each stage is compute vs communication.
#
# Submit from the REPO ROOT:
#     mkdir -p results && sbatch slurm/hybrid_layouts.sh
# Local test of the script itself (no Slurm, mpirun, tiny sizes):
#     CORES=4 SIZES="20000" STEPS=40 bash slurm/hybrid_layouts.sh
#
# Produces:
#     results/hybrid_layouts_<jobid>.csv           one row per run (pf_track_mpi --header)
#     results/hybrid_layouts_<jobid>.out           environment, bindings, checks, run summaries
#     results/hybrid_layouts_<jobid>_affinity.txt  per-thread OpenMP placement of every layout
# Labels: layout_<N>_n1 (pf_track_mpi), omp_<N>_n1 (pf_track reference).
#
# Cost: ~(7 layouts x (2 s at 1e6 + 0.3 s at 1e5) + srun overhead) x 3 repeats
# ~ 2-3 min of runs + build/checks; the 20 min limit is slack.
# 32 cores x 0.1 h ~ 3 core-hours (6 CPU-hours as Slurm counts hardware threads).
#
#SBATCH --job-name=pf-hybrid-layouts
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=results/hybrid_layouts_%j.out
# --nodelist=julia: same node as the OpenMP baseline (job 34211) and the
# optimisation (job 37988). Override with sbatch --nodelist=<node> if needed.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/hybrid_common.sh
hc_modules
hc_record
hc_build

CORES=${CORES:-32}
REPEATS=${REPEATS:-3}
SIZES=${SIZES:-"1000000 100000"}          # add 10000000 for the deadline stress size (+~7 min)
LAYOUTS=""; for r in 1 2 4 8 16 32; do [ $r -le "$CORES" ] && LAYOUTS="$LAYOUTS ${r}x$(( CORES / r ))"; done
CSV=$OUTDIR/hybrid_layouts_${JOBID}.csv
AFF=$OUTDIR/hybrid_layouts_${JOBID}_affinity.txt
echo "layouts:    $LAYOUTS (+ pf_track ${CORES} threads)   sizes: $SIZES   repeats: $REPEATS   $COMMON_ARGS $MPI_ARGS"

# ---- placement first: every layout gets its own cores ------------------------
hc_pick_launcher 1 2 $(( CORES / 2 ))
hc_check_layouts 1 $LAYOUTS
echo "== per-thread placement (OMP_DISPLAY_AFFINITY) -> $AFF =="
: > "$AFF"
for l in $LAYOUTS; do
    echo "# layout $l" >> "$AFF"
    OMP_DISPLAY_AFFINITY=TRUE OMP_AFFINITY_FORMAT="host=%H pid=%P thread=%n/%N cpus=%A" \
        launch 1 "${l%x*}" "${l#*x}" "$BUILD/pf_track_mpi" --particles 20000 --steps 2 >/dev/null 2>>"$AFF" || true
done
echo "  thread placement lines: $(grep -c 'thread=' "$AFF" || true)"

# ---- correctness at the extreme layouts ---------------------------------------
echo "== test_resample_mpi =="
for l in "2x$(( CORES / 2 ))" "${CORES}x1"; do
    launch 1 "${l%x*}" "${l#*x}" "$BUILD/test_resample_mpi" | grep -E 'RESULT|ranks' | sed "s/^/  $l: /"
done

# ---- warm-up (untimed): page cache, first srun on the node -------------------
launch 1 2 $(( CORES / 2 )) "$BUILD/pf_track_mpi" --particles 100000 --steps 20 >/dev/null 2>&1 || true

# ---- experiment ----------------------------------------------------------------
"$BUILD/pf_track_mpi" --header > "$CSV" 2>/dev/null || launch 1 1 1 "$BUILD/pf_track_mpi" --header > "$CSV"
CONFIGS="omp $LAYOUTS"
for r in $(seq "$REPEATS"); do
    echo "== repeat $r/$REPEATS =="
    for N in $SIZES; do
        S=$(hc_size "$N")
        for cfg in $(rotate "$r" $CONFIGS); do
            if [ "$cfg" = omp ]; then
                run_omp "omp_${S}_n1" "$CORES" --particles "$N"
            else
                run_mpi "layout_${S}_n1" 1 "${cfg%x*}" "${cfg#*x}" --particles "$N"
            fi
        done
    done
done

echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) runs) =="
