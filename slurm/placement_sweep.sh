#!/bin/bash
# Sensor-placement sweep: where should 3 radars stand to track best?
# Monte Carlo over (layout, seed) with placement_farm on one node, 32 cores.
#
#   1. correctness gate: scripts/check_placement.sh (default pf_track world
#      unchanged, farm rows == pf_track rows, surrogate sanity)
#   2. candidates (scripts/placement_layouts.py):
#        grid    420 layouts of the parametrised family (u along track,
#                v across, ring radius rho, orientation phi; R = 3)
#        ref     the default 40 km rings with 3 / 6 / 12 radars
#        random  4000 random 3-radar layouts in u -150..50 km, v -60..60 km;
#                surrogate (Cramer-Rao bound) for all of them, then the 32
#                with the lowest bound ("random_sbest") and 32 others drawn
#                at random ("random_ctrl", the control group)
#   3. PF Monte Carlo: every grid/ref/selected layout x seeds 1..NSEEDS
#      (default 12) = 487 x 12 = 5844 tracker runs at 1e5 particles,
#      200 updates, 2000-member impact ensemble. The same seeds are used for
#      every layout (common random numbers: layouts are compared on the same
#      prior offsets / process noise draws, which makes ranking cheaper).
#      Tasks are seed-major, so a job cut short still has all layouts with
#      fewer seeds.
#
# Threads per run TPR: from the scaling job's CSV (fastest at 32 cores), else
# TPR=1 (throughput-optimal for independent runs is expected to be 1).
#
# Submit from the REPO ROOT (see REPRODUCE.md section 8 for the full chain):
#     mkdir -p results && sbatch slurm/placement_sweep.sh
#     sbatch --export=ALL,SCALING_CSV=results/placement_scaling_<id>.csv slurm/placement_sweep.sh
# Local test (no Slurm):
#     CORES=4 NSEEDS=1 PARTICLES=5000 ENSEMBLE=300 GRID_ARGS="--u=-100,0 --v=0 --rho=10,40" NRANDOM=200 KSEL=2 bash slurm/placement_sweep.sh
#
# Produces (prefix results/placement_sweep_<jobid>):
#     .csv                one row per (layout, seed): farm columns + pf_track row
#     _layouts.csv        the PF layouts (grid + ref + random_sbest + random_ctrl)
#     _sur.csv            the same layouts + surrogate columns (crlb_*, gdop_mid_m)
#     _random_sur.csv     all 4000 random candidates + surrogate columns
#     _summary.csv        the farm's throughput row for this production run
#     .out                environment, binding, checks, farm summary
#
# Cost: 5844 runs x ~7 s (1e5, 1 thread, julia) / 32 cores ~ 22 min, + build
# and check ~2 min. Limit 45 min. 32 cores x ~0.4 h ~ 13 core-hours.
#
#SBATCH --job-name=pf-place-sweep
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=results/placement_sweep_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/placement_common.sh
hc_modules
hc_record
pl_build

CORES=${CORES:-32}
NSEEDS=${NSEEDS:-12}
NRANDOM=${NRANDOM:-4000}
KSEL=${KSEL:-32}
GRID_ARGS=${GRID_ARGS:-}
P=$OUTDIR/placement_sweep_${JOBID}

if [ -z "${TPR:-}" ] && [ -n "${SCALING_CSV:-}" ]; then
    TPR=$(pl_pick_tpr "$SCALING_CSV")
    echo "TPR:         ${TPR:-?} (highest runs/hour at 32 cores in $SCALING_CSV)"
fi
TPR=${TPR:-1}
NP=$(( CORES / TPR ))
echo "farm:        $NP ranks x $TPR threads, seeds 1-$NSEEDS, $PF_ARGS --steps $STEPS"

pl_check
hc_pick_launcher 1 "$NP" "$TPR"

echo "== candidates =="
python3 scripts/placement_layouts.py grid $GRID_ARGS > "$P"_grid.csv
python3 scripts/placement_layouts.py random --n "$NRANDOM" > "$P"_random.csv
launch 1 1 1 "$BUILD/placement_farm" --layouts "$P"_random.csv --steps "$STEPS" \
    --surrogate "$P"_random_sur.csv --surrogate-only
python3 scripts/placement_layouts.py select "$P"_random_sur.csv --k "$KSEL" > "$P"_random_sel.csv
{ cat "$P"_grid.csv; tail -n +2 "$P"_random_sel.csv; } > "$P"_layouts.csv
rm -f "$P"_grid.csv "$P"_random.csv "$P"_random_sel.csv
echo "  $(( $(wc -l < "$P"_layouts.csv) - 1 )) PF layouts: $(tail -n +2 "$P"_layouts.csv | cut -d, -f2 | sort | uniq -c | tr '\n' ' ')"

echo "== PF Monte Carlo =="
run_farm sweep 1 "$NP" "$TPR" --layouts "$P"_layouts.csv --seeds "1-$NSEEDS" \
    --surrogate "$P"_sur.csv --out "$P".csv --summary "$P"_summary.csv
echo "== done: $P.csv ($(( $(wc -l < "$P".csv) - 1 )) runs) =="
