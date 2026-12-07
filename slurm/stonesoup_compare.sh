#!/bin/bash
# Library comparison: Stone Soup (Dstl) particle filter + EKF/UKF on exactly
# the inputs pf_track filters, against pf_track at 1 and 32 threads.
#
# Submit from the REPO ROOT (CPU node):
#     mkdir -p results && sbatch slurm/stonesoup_compare.sh
# Laptop / no Slurm (same script; output in results/local_test/):
#     SIZES="1000 10000" SEEDS="1 2" bash slurm/stonesoup_compare.sh
# If Stone Soup cannot be installed on the cluster: PHASES="c" on the
# cluster, everything on the laptop (REPRODUCE.md section 6).
#
# Knobs (environment, all optional):
#     PHASES="setup c ss"            setup = find Python + install Stone Soup,
#                                    c = pf_track runs, ss = Stone Soup runs
#     SEEDS="1 2 3 4 5"              worlds (pf_track --seed)
#     RADAR_SETS="3 1"               3 = the project's scenario, 1 = weak geometry
#     SIZES="1000 10000 100000 1000000"   matched particle counts (C and Stone Soup PF)
#     SS_FILTERS="ekf ukf pf_rough pf_mcmc pf_none"
#     MCMC_MAX=100000                pf_mcmc only up to this N
#     NONE_MAX=100000                pf_none only up to this N
#     STRESS_SCALES="1 5 20"         prior offset/sd x scale (Stone Soup only;
#                                    pf_track has no such option), at N=STRESS_N
#     STRESS_N=100000
#     C_THREADS="1 32"               pf_track thread counts
#     SS_VENV=$HOME/venvs/stonesoup  virtualenv (scripts/setup_stonesoup.sh)
#     STONESOUP_PYTHON=...           skip setup, use this python
#
# Produces (TAG = <jobid>, or local-<date> without Slurm):
#     results/stonesoup_<TAG>.out          log: environment, setup, checks
#     results/stonesoup_setup_<TAG>.log    module spider Python + every pip step
#     results/ss_world_<TAG>/r<R>/seed<S>_{truth,meas,radars,params}.csv
#     results/ss_c_<TAG>.csv               pf_track rows (its own CSV header)
#     results/ss_stonesoup_<TAG>.csv       Stone Soup rows (scripts/ss_compare.py)
#
#SBATCH --job-name=pf-stonesoup
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=results/stonesoup_%j.out

set -euo pipefail
if [ -n "${SLURM_JOB_ID:-}" ]; then
    cd "$SLURM_SUBMIT_DIR"
    TAG=$SLURM_JOB_ID
    OUT=results
    CPUS=${SLURM_CPUS_PER_TASK:-32}
    module purge
    module load OpenMPI/4.1.5-GCC-12.3.0 || echo "WARNING: module load failed, using system gcc"
else
    cd "$(dirname "$0")/.."
    TAG=local-$(date +%Y%m%d-%H%M%S)
    OUT=results/local_test
    mkdir -p "$OUT"
    CPUS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
    exec > >(tee "$OUT/stonesoup_$TAG.out") 2>&1
fi

PHASES=${PHASES:-"setup c ss"}
SEEDS=${SEEDS:-"1 2 3 4 5"}
RADAR_SETS=${RADAR_SETS:-"3 1"}
SIZES=${SIZES:-"1000 10000 100000 1000000"}
SS_FILTERS=${SS_FILTERS:-"ekf ukf pf_rough pf_mcmc pf_none"}
MCMC_MAX=${MCMC_MAX:-100000}
NONE_MAX=${NONE_MAX:-100000}
STRESS_SCALES=${STRESS_SCALES:-"1 5 20"}
STRESS_N=${STRESS_N:-100000}
C_THREADS=${C_THREADS:-"1 $CPUS"}
STEPS=200; ENSEMBLE=2000
has() { case " $PHASES " in *" $1 "*) return 0 ;; esac; return 1; }

echo "== Reproducibility record (Stone Soup comparison) =="
echo "date:        $(date -Is)"
echo "node:        $(hostname)"
echo "job:         ${SLURM_JOB_ID:-none (local)}  cpus=$CPUS  phases='$PHASES'"
echo "git commit:  $(git rev-parse --short HEAD 2>/dev/null || echo n/a)  $(git status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ') uncommitted file(s)"
echo "seeds:       $SEEDS   radars: $RADAR_SETS   N: $SIZES   steps: $STEPS   ensemble: $ENSEMBLE"
if command -v lscpu >/dev/null; then
    lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node\(s\)|L3' | sed 's/^/  /'
else
    echo "  cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
fi
type module >/dev/null 2>&1 && module list 2>&1 | sed 's/^/  /'

# ---- build: pf_track (unchanged) + pf_dump ----------------------------------
BUILD=build/job_$TAG
mkdir -p "$BUILD"
if [ "$(uname -s)" = Darwin ]; then
    CC=clang
    L=${LIBOMP:-$(brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)}
    OMPC="-Xpreprocessor -fopenmp -I$L/include"; OMPL="-L$L/lib -lomp"
else
    CC=gcc; OMPC="-fopenmp"; OMPL=""
fi
CFLAGS="-O3 -march=native -std=c11 -Wall"
echo "compiler:    $($CC --version | head -1)"
echo "CFLAGS:      $CFLAGS $OMPC   (binaries in $BUILD/)"
$CC $CFLAGS $OMPC src/pf_track.c $OMPL -lm -o "$BUILD/pf_track"
$CC $CFLAGS src/pf_dump.c -lm -o "$BUILD/pf_dump"

# ---- worlds: the exact inputs, one directory per radar count ----------------
WORLD=$OUT/ss_world_$TAG
for R in $RADAR_SETS; do
    mkdir -p "$WORLD/r$R"
    for s in $SEEDS; do
        "$BUILD/pf_dump" --seed "$s" --radars "$R" --steps $STEPS --ensemble $ENSEMBLE \
            --out "$WORLD/r$R/seed$s"
    done
done

# ---- C: pf_track on the same worlds ------------------------------------------
CCSV=$OUT/ss_c_$TAG.csv
if has c; then
    echo
    echo "== C: pf_track, threads {$C_THREADS}, OMP_PROC_BIND=close OMP_PLACES=cores =="
    "$BUILD/pf_track" --header > "$CCSV"
    for R in $RADAR_SETS; do
        for n in $SIZES; do
            for s in $SEEDS; do
                for T in $C_THREADS; do
                    [ "$T" -le "$CPUS" ] || continue
                    OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES=cores \
                        "$BUILD/pf_track" --label "c_t${T}" --particles "$n" --seed "$s" \
                        --radars "$R" --steps $STEPS --ensemble $ENSEMBLE >> "$CCSV" 2>/dev/null \
                        || echo "RUN FAILED: pf_track N=$n seed=$s R=$R T=$T"
                done
            done
        done
        echo "   radars=$R done ($(($(wc -l < "$CCSV") - 1)) rows)"
    done
fi

# ---- Stone Soup ---------------------------------------------------------------
if has ss; then
    echo
    echo "== Stone Soup: Python + install (full record in $OUT/stonesoup_setup_$TAG.log) =="
    SLOG=$OUT/stonesoup_setup_$TAG.log
    : > "$SLOG"
    if [ -z "${STONESOUP_PYTHON:-}" ] && has setup; then
        set +e
        SETUP=$(bash scripts/setup_stonesoup.sh "$SLOG" | grep '^STONESOUP_')
        set -e
        eval "$SETUP"
        if [ -n "${STONESOUP_MODULE:-}" ]; then module load $STONESOUP_MODULE || echo "WARNING: module load $STONESOUP_MODULE failed"; fi
    fi
    if [ -z "${STONESOUP_PYTHON:-}" ]; then
        echo "STONESOUP: not available here (see $SLOG). Run the 'ss' phase on a laptop:"
        echo "   PHASES=\"c ss\" bash slurm/stonesoup_compare.sh   (REPRODUCE.md section 6)"
    else
        echo "python:      $STONESOUP_PYTHON ($($STONESOUP_PYTHON --version 2>&1))"
        # Stone Soup runs single-threaded (one Python process); pin BLAS to one
        # thread so it is a 1-core vs 1-core comparison with pf_track at T=1.
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        SCSV=$OUT/ss_stonesoup_$TAG.csv
        rm -f "$SCSV"
        for R in $RADAR_SETS; do
            echo "== Stone Soup, radars=$R: convention + physics checks =="
            "$STONESOUP_PYTHON" scripts/ss_compare.py --world "$WORLD/r$R" --seeds "$SEEDS" --check-only
            # Kalman filters + particle filters at matched N
            for f in $SS_FILTERS; do
                case $f in
                    pf_mcmc) cap=$MCMC_MAX ;;
                    pf_none) cap=$NONE_MAX ;;
                    *)       cap="" ;;
                esac
                sizes=""
                for n in $SIZES; do
                    if [ -z "$cap" ] || [ "$n" -le "$cap" ]; then sizes="$sizes $n"; fi
                done
                [ -n "$sizes" ] || continue
                "$STONESOUP_PYTHON" scripts/ss_compare.py --world "$WORLD/r$R" --seeds "$SEEDS" \
                    --filters "$f" --particles "$sizes" --ensemble $ENSEMBLE \
                    --max-particles-mcmc "$MCMC_MAX" --label "ss_r$R" --out "$SCSV" 2>&1 \
                    | grep -v '^\[convention\|^   \|^\[physics\|^CHECKS' || true
            done
        done
        # stress: larger prior offset + sd (track initiation from a coarse cue)
        R0=$(echo $RADAR_SETS | awk '{print $1}')
        if [ -n "$STRESS_SCALES" ]; then
            echo "== Stone Soup stress test: prior x {$STRESS_SCALES}, radars=$R0, PF N=$STRESS_N =="
            "$STONESOUP_PYTHON" scripts/ss_compare.py --world "$WORLD/r$R0" --seeds "$SEEDS" \
                --filters "ekf ukf pf_rough pf_mcmc" --particles "$STRESS_N" --ensemble $ENSEMBLE \
                --max-particles-mcmc "$STRESS_N" --prior-scale "$STRESS_SCALES" \
                --label "stress_r$R0" --out "$SCSV" 2>&1 \
                | grep -v '^\[convention\|^   \|^\[physics\|^CHECKS' || true
        fi
        echo "== Stone Soup done: $SCSV ($(($(wc -l < "$SCSV") - 1)) rows) =="
    fi
fi

echo
echo "== done =="
echo "plot:  python3 scripts/plot_stonesoup.py --c $CCSV --ss $OUT/ss_stonesoup_$TAG.csv --out $OUT/stonesoup_$TAG"
