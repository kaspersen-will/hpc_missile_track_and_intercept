#!/bin/bash
# Sensor-placement, second round: more seeds for the best layouts of the sweep,
# and a check that their ranking holds at 10x the particle count.
#
#   refine   the 16 layouts with the lowest mean PF position RMSE in the sweep,
#            the 4 next-best by mean impact-footprint spread, and ref3 (the
#            default world), seeds 13..SEED_HI (default 100): together with
#            the sweep's seeds 1..12 each has 100 seeds (CI ~ 1/sqrt(100))
#   1e6      the 4 best by RMSE + ref3 at N = 1e6 particles, seeds 1..12
#            (does the 1e5 ranking survive a better filter?)
#
# Submit from the REPO ROOT after the sweep (SWEEP=<its job id>):
#     sbatch --dependency=afterok:<sweep id> --export=ALL,SWEEP=<sweep id> slurm/placement_refine.sh
# Local test:
#     SWEEP=<local id> CORES=4 SEED_HI=14 PARTICLES=5000 ENSEMBLE=300 N1E6=20000 bash slurm/placement_refine.sh
#
# Produces (prefix results/placement_refine_<jobid>):
#     .csv            refine rows (same format as the sweep CSV)
#     _layouts.csv    the 21 refined layouts
#     _1e6.csv        the N = 1e6 rows
#     _summary.csv    farm throughput rows (refine, 1e6)
#
# Cost: 21 x 88 = 1848 runs x ~7 s / 32 ~ 7 min; 1e6: 60 runs x ~55 s on
# 32 workers ~ 2 min; + build/check ~2 min. Limit 30 min. ~6 core-hours.
#
#SBATCH --job-name=pf-place-refine
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=results/placement_refine_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/placement_common.sh
hc_modules
hc_record
pl_build

: "${SWEEP:?set SWEEP=<job id of placement_sweep.sh>}"
CORES=${CORES:-32}
TPR=${TPR:-1}
NP=$(( CORES / TPR ))
SEED_HI=${SEED_HI:-100}
[ "$SEED_HI" -ge 13 ] || { echo "SEED_HI must be >= 13 (the sweep used seeds 1-12)"; exit 1; }
N1E6=${N1E6:-1000000}
S=$OUTDIR/placement_sweep_${SWEEP}
[ -r "$S".csv ] || S=results/placement_sweep_${SWEEP}
P=$OUTDIR/placement_refine_${JOBID}
echo "sweep:       $S.csv"
echo "farm:        $NP ranks x $TPR threads, seeds 13-$SEED_HI; 1e6: N=$N1E6 seeds 1-12"

pl_check
python3 scripts/placement_layouts.py refine --layouts "$S"_layouts.csv --results "$S".csv > "$P"_layouts.csv
echo "  refine layouts: $(tail -n +2 "$P"_layouts.csv | cut -d, -f1 | tr '\n' ' ')"
{ head -5 "$P"_layouts.csv; grep '^ref3,' "$P"_layouts.csv || true; } | awk '!seen[$0]++' > "$P"_layouts_1e6.csv

hc_pick_launcher 1 "$NP" "$TPR"

echo "== refine: seeds 13-$SEED_HI =="
run_farm refine 1 "$NP" "$TPR" --layouts "$P"_layouts.csv --seeds "13-$SEED_HI" \
    --out "$P".csv --summary "$P"_summary.csv
echo "== 1e6: seeds 1-12 =="
PF_ARGS="--particles $N1E6 --ensemble $ENSEMBLE --resample $RESAMPLE" \
    run_farm refine_1e6 1 "$NP" "$TPR" --layouts "$P"_layouts_1e6.csv --seeds 1-12 \
    --out "$P"_1e6.csv --summary "$P"_summary.csv
rm -f "$P"_layouts_1e6.csv
echo "== done: $P.csv ($(( $(wc -l < "$P".csv) - 1 )) runs), $P"_1e6.csv" ($(( $(wc -l < "$P"_1e6.csv) - 1 )) runs) =="
