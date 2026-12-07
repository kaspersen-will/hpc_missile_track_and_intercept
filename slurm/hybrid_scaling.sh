#!/bin/bash
# Strong + weak scaling of the hybrid tracker on ONE node, 1 -> 32 physical cores.
# (The 2-node part is slurm/hybrid_multinode.sh: it needs its own allocation.)
#
# Three layout series, each run once per (cores, layout) and interleaved:
#   omp     1 rank  x c threads                (OpenMP inside the MPI binary)
#   hybrid  c/TPR ranks x TPR threads           (the best layout from
#           hybrid_layouts.sh; 1 rank x c threads while c < TPR)
#   mpi     c ranks x 1 thread                  (pure MPI)
# Series that coincide at a core count share the same run (e.g. 1x1).
#
# Strong:  N = 1e6 and 1e5 fixed, c = 1 2 4 8 16 32.
#          T(1) is pf_track_mpi 1x1, bit-identical to pf_track at 1 thread.
# Weak:    31,250 particles per core (-> 1e6 at 32 cores), c = 1 .. 32.
#          The impact ensemble stays 2,000 members (an application
#          requirement, not a per-particle cost), so that stage is a fixed
#          amount of work spread over more cores; the plot script reports
#          weak efficiency with and without it.
# Deadline: N = 1e7 at 16 and 32 cores, omp and hybrid layouts (1e7 is the
#          size where 32 OpenMP threads met only 82% of the 100 ms deadlines).
#
# Submit from the REPO ROOT, after hybrid_layouts.sh (TPR = threads per rank of
# its fastest layout is read from its CSV):
#     L=$(sbatch --parsable slurm/hybrid_layouts.sh)
#     sbatch --dependency=afterok:$L --export=ALL,LAYOUT_CSV=results/hybrid_layouts_$L.csv slurm/hybrid_scaling.sh
# or set it by hand:  sbatch --export=ALL,TPR=16 slurm/hybrid_scaling.sh
# Local test:  CORES=4 STRONG_SIZES="20000" WEAK_PER_CORE=5000 DEADLINE_SIZES= STEPS=40 REPEATS=2 bash slurm/hybrid_scaling.sh
#
# Produces:
#     results/hybrid_scaling_<jobid>.csv   labels strong_<N>_n1, weak_<per-core>pc_n1, deadline_<N>_n1
#     results/hybrid_scaling_<jobid>.out   environment, bindings, run summaries
#
# Cost per repeat (from jobs 34211/37988, ~0.5 s srun overhead per run):
#   strong 1e6 ~160 s (omp 1..32 ~100 s, mpi 2..32 ~50 s, hybrid extras),
#   strong 1e5 ~25 s, weak ~35 s, deadline 1e7 ~105 s  -> ~5.5 min,
#   x 3 repeats ~17 min + build/checks. Limit 40 min.
#   32 cores x ~0.33 h ~ 11 core-hours (21 CPU-hours as Slurm counts hw threads).
#
#SBATCH --job-name=pf-hybrid-scaling
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=results/hybrid_scaling_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/hybrid_common.sh
hc_modules
hc_record
hc_build

CORES=${CORES:-32}
REPEATS=${REPEATS:-3}
STRONG_SIZES=${STRONG_SIZES-"1000000 100000"}
WEAK_PER_CORE=${WEAK_PER_CORE:-31250}
DEADLINE_SIZES=${DEADLINE_SIZES-"10000000"}
DEADLINE_CORES=${DEADLINE_CORES:-"$(( CORES / 2 )) $CORES"}
CSV=$OUTDIR/hybrid_scaling_${JOBID}.csv

if [ -z "${TPR:-}" ] && [ -n "${LAYOUT_CSV:-}" ]; then
    TPR=$(hc_pick_tpr "$LAYOUT_CSV")
    echo "TPR:         $TPR (fastest layout in $LAYOUT_CSV)"
fi
if [ -z "${TPR:-}" ]; then
    TPR=$(( CORES / 2 ))
    echo "WARNING: no TPR and no LAYOUT_CSV; hybrid series uses $TPR threads per rank"
fi
CS=""; c=1; while [ $c -le "$CORES" ]; do CS="$CS $c"; c=$(( c * 2 )); done

# layout <series> <cores> -> "<ranks>x<threads>"
layout() {
    case $1 in
      omp)    echo "1x$2" ;;
      mpi)    echo "$2x1" ;;
      hybrid) if [ "$2" -le "$TPR" ]; then echo "1x$2"; else echo "$(( $2 / TPR ))x$TPR"; fi ;;
    esac
}
# unique layouts over all series for a list of core counts
layouts_for() { local s c; for c in $2; do for s in $1; do layout $s $c; done; done | awk '!seen[$0]++'; }

STRONG_L=$(layouts_for "omp hybrid mpi" "$CS")
DEAD_L=$(layouts_for "omp hybrid" "$DEADLINE_CORES")
echo "cores:       $CS   TPR=$TPR   repeats=$REPEATS   $COMMON_ARGS $MPI_ARGS"
echo "strong:      N=$STRONG_SIZES   layouts:" $STRONG_L
echo "weak:        $WEAK_PER_CORE particles/core   layouts: same"
echo "deadline:    N=$DEADLINE_SIZES   layouts:" $DEAD_L

hc_pick_launcher 1 2 $(( CORES / 2 ))
hc_check_layouts 1 $STRONG_L

launch 1 2 $(( CORES / 2 )) "$BUILD/pf_track_mpi" --particles 100000 --steps 20 >/dev/null 2>&1 || true  # warm-up

"$BUILD/pf_track_mpi" --header > "$CSV" 2>/dev/null || launch 1 1 1 "$BUILD/pf_track_mpi" --header > "$CSV"
for r in $(seq "$REPEATS"); do
    echo "== repeat $r/$REPEATS =="
    for N in $STRONG_SIZES; do
        S=$(hc_size "$N")
        for l in $(rotate "$r" $STRONG_L); do run_mpi "strong_${S}_n1" 1 "${l%x*}" "${l#*x}" --particles "$N"; done
    done
    for l in $(rotate "$r" $STRONG_L); do
        c=$(( ${l%x*} * ${l#*x} ))
        run_mpi "weak_${WEAK_PER_CORE}pc_n1" 1 "${l%x*}" "${l#*x}" --particles $(( WEAK_PER_CORE * c ))
    done
    for N in $DEADLINE_SIZES; do
        S=$(hc_size "$N")
        for l in $(rotate "$r" $DEAD_L); do run_mpi "deadline_${S}_n1" 1 "${l%x*}" "${l#*x}" --particles "$N"; done
    done
done

echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) runs) =="
