#!/bin/bash
# T5 debris footprint stage, CPU (OpenMP, pf_track_ref + src/pf_debris_cpu.h):
# correctness gates, then cost vs threads / fragments K / members M_d /
# break-up trigger, the 100 ms deadline, footprint convergence, and one
# fragment dump for the footprint map.
#
# Fixed: N = 1e5 particles, 200 updates, impact ensemble 2000, seed 12345,
# debris evaluated with the impact stage (every 10th update + the last: 20
# evaluations per run), log-normal beta (median 0.5 x BETA, sigma 0.5),
# dv = 20 m/s, three illustrative ground zones (ZONES). OMP_PROC_BIND=close,
# OMP_PLACES=cores, parallel resampling.
#
# Sweeps (labels in the CSV; REPEATS repeats, interleaved):
#   thr_<T>       K = 32, M_d = 2000, T = THREADS_LIST
#   k_<K>         32 threads, M_d = 2000, K = K_LIST
#   m_<M>         32 threads, K = 32, M_d = M_LIST
#   alt_<H> / q_<Q>  32 threads, K = 32, M_d = 2000, other break-up triggers
#   conv_<K>_<M>  32 threads, --impact-every 200 (one evaluation, at the last
#                 update), every (K, M_d) of CONV_K x CONV_M: footprint
#                 statistics vs number of fragments (1 repeat)
#   map           K = 64, M_d = 4000, --debris-out (fragment impacts for the map)
# Stage-off reference rows (same runs without --fragments, 32 threads) go to
# a separate CSV: they have the 35 tracker columns only.
#
# Submit from the REPO ROOT (CPU node):
#     mkdir -p results && sbatch slurm/debris_cpu.sh
# Then (login node):
#     module load matplotlib/3.7.2-gfbf-2023a
#     python3 scripts/plot_debris.py --cpu results/debris_cpu_<job>.csv \
#         --off results/debris_cpu_off_<job>.csv --map results/debris_map_<job>.csv \
#         --out results/debris > results/debris_table.md
# Local test (no SLURM_JOB_ID: small sizes, results/local_test/):
#     bash slurm/debris_cpu.sh
#
# Produces:
#     results/debris_cpu_<job>.out        environment, gates, per-run summaries
#     results/debris_cpu_<job>.csv        one row per run, debris columns
#     results/debris_cpu_off_<job>.csv    stage-off reference rows
#     results/debris_map_<job>.csv        fragment impacts of the map run
#
#SBATCH --job-name=pf-debris-cpu
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=results/debris_cpu_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/omp_common.sh
oc_modules
oc_record

if [ "$LOCAL" = 1 ]; then
    BUILD=build/local_debris
    N=${N:-20000}; STEPS=${STEPS:-60}; REPEATS=${REPEATS:-1}
    THREADS_LIST=${THREADS_LIST:-"1 2 4"}; TMAX=${TMAX:-4}
    K_LIST=${K_LIST:-"1 4 16"}; M_LIST=${M_LIST:-"500 2000"}
    CONV_K=${CONV_K:-"1 4 16"}; CONV_M=${CONV_M:-"250 1000"}
    MAP_K=${MAP_K:-16}; MAP_M=${MAP_M:-1000}
else
    BUILD=build/job_$JOBID
    N=${N:-100000}; STEPS=${STEPS:-200}; REPEATS=${REPEATS:-3}
    THREADS_LIST=${THREADS_LIST:-"1 2 4 8 16 32"}; TMAX=${TMAX:-${SLURM_CPUS_PER_TASK:-32}}
    K_LIST=${K_LIST:-"1 2 4 8 16 32 64 128 256"}
    M_LIST=${M_LIST:-"250 500 1000 2000 4000 8000 16000"}
    CONV_K=${CONV_K:-"1 4 16 64 256"}; CONV_M=${CONV_M:-"250 1000 4000 16000"}
    MAP_K=${MAP_K:-64}; MAP_M=${MAP_M:-4000}
fi
ENSEMBLE=2000; SEED=${SEED:-12345}; K0=32; M0=2000
ZONES=${ZONES:-"35000,700,1000 30000,1000,2000 25000,0,2000"}
TRIGGERS=${TRIGGERS:-"alt:10000 alt:30000 alt:40000 q:50000 q:200000"}
ZARGS=""; for z in $ZONES; do ZARGS="$ZARGS --zone $z"; done

mkdir -p "$BUILD"
CFLAGS="-O3 -march=native -fopenmp -std=c11 -Wall"
[ "$LOCAL" = 1 ] && CFLAGS="(scripts/check_debris.sh defaults for $(uname -s))"
echo "CFLAGS:      $CFLAGS   (binaries in $BUILD/, built by scripts/check_debris.sh)"
echo "fixed:       N=$N steps=$STEPS ensemble=$ENSEMBLE seed=$SEED repeats=$REPEATS zones: $ZONES"

# ---- 1. gates (also builds pf_track_ref, test_debris, ...) -------------------
echo
echo "== 1. scripts/check_debris.sh (unit tests, K=1 bit-identity, stage-off rows, selftest) =="
CC=gcc scripts/check_debris.sh "$BUILD" || { echo "CHECK_DEBRIS FAILED: stopping before the timings"; exit 1; }
BIN=$BUILD/pf_track_ref

export OMP_PROC_BIND=close OMP_PLACES=cores
CSV=$OUTDIR/debris_cpu_${JOBID}.csv
OFF=$OUTDIR/debris_cpu_off_${JOBID}.csv
MAP=$OUTDIR/debris_map_${JOBID}.csv
"$BIN" --fragments 1 --header > "$CSV"
"$BIN" --header > "$OFF"
FAILED=0
COMMON="--particles $N --steps $STEPS --ensemble $ENSEMBLE --seed $SEED --resample parallel"
run() {   # run <csv> <threads> <label> <args...>
    local csv=$1 t=$2 label=$3 rc=0; shift 3
    OMP_NUM_THREADS=$t "$BIN" --label "$label" $COMMON "$@" >> "$csv" || rc=$?
    if [ "$rc" != 0 ]; then echo "RUN FAILED: $label threads=$t exit=$rc $*"; FAILED=$(( FAILED + 1 )); fi
}
deb() { echo "--fragments $1 --debris-members $2 $ZARGS"; }

# ---- 2. timing sweeps ----------------------------------------------------------
echo
echo "== 2. sweeps: threads [$THREADS_LIST], K [$K_LIST], M_d [$M_LIST], triggers [$TRIGGERS] =="
for r in $(seq "$REPEATS"); do
    echo "-- repeat $r --"
    run "$OFF" "$TMAX" off
    for t in $(rotate "$r" $THREADS_LIST); do run "$CSV" "$t" "thr_$t" $(deb $K0 $M0); done
    for k in $(rotate "$r" $K_LIST); do run "$CSV" "$TMAX" "k_$k" $(deb "$k" $M0); done
    for m in $(rotate "$r" $M_LIST); do run "$CSV" "$TMAX" "m_$m" $(deb $K0 "$m"); done
    for tr in $TRIGGERS; do
        mode=${tr%%:*}; val=${tr#*:}
        run "$CSV" "$TMAX" "${mode}_$val" $(deb $K0 $M0) "--breakup-$mode" "$val"
    done
done

# ---- 3. convergence of the footprint statistics (one evaluation per run) -----
echo
echo "== 3. convergence: K [$CONV_K] x M_d [$CONV_M], one evaluation (--impact-every $STEPS) =="
for k in $CONV_K; do
    for m in $CONV_M; do
        run "$CSV" "$TMAX" "conv_${k}_$m" $(deb "$k" "$m") --impact-every "$STEPS"
    done
done

# ---- 4. fragment dump for the footprint map --------------------------------
echo
echo "== 4. map: K=$MAP_K M_d=$MAP_M, fragment impacts -> $MAP =="
run "$CSV" "$TMAX" map $(deb "$MAP_K" "$MAP_M") --debris-out "$MAP"

echo
echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) runs), $OFF ($(( $(wc -l < "$OFF") - 1 ))), $FAILED failed =="
echo "plot:  module load matplotlib/3.7.2-gfbf-2023a && python3 scripts/plot_debris.py --cpu $CSV --off $OFF --map $MAP --out ${OUTDIR}/debris"
