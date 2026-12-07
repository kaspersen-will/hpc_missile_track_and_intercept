#!/bin/bash
# T6 profiling beyond the application's stage timers: gprof of the SERIAL
# build of pf_track (no -fopenmp, so the OpenMP pragmas are ignored and the
# loops run in one thread) at N = 1e5 and 1e6.
#
# Why serial: gprof samples only the main thread (ITIMER_PROF) and its mcount
# call counts are not thread-safe, so a gprof profile of the OpenMP build is
# meaningless. perf / PAPI / LIKWID are not available (perf_event_paranoid=4).
#
# Two instrumented builds, both -O3 -march=native -pg -fno-ipa-cp -fno-ipa-sra:
#   pg_O3        the code as it is measured everywhere else. GCC inlines the
#                small static functions (deriv, rk4, measure, gauss, mix64)
#                into main, so most time shows up under main: the flat
#                profile says WHERE the libm time is, not which stage.
#   pg_noinline  + -fno-inline: every function keeps its own symbol, so the
#                flat profile and the call graph attribute time to rk4 /
#                deriv / measure / gauss / propagate_to_ground (inflated by
#                call overhead; compare its t_total with pg_O3).
# Both are linked -static when the toolchain allows it: gprof's histogram
# only covers the executable's own text, so with a shared libm every sample
# inside exp/log/atan2/cos is LOST (not attributed). The log says which link
# was used; scripts/gprof_summary.py prints profiled seconds vs wall time.
# A plain -O3 serial build (no -pg) at the same sizes measures the -pg overhead.
#
# Submit from the REPO ROOT:
#     mkdir -p results && sbatch slurm/prof_gprof.sh
# Local test (no Slurm; needs gcc + gprof, so not on macOS):
#     SIZES="20000" STEPS=40 bash slurm/prof_gprof.sh
#
# Produces:
#     results/gprof_<jobid>.out                          environment + run summaries
#     results/gprof_<jobid>.csv                          one pf_track row per run (labels <build>_<N>)
#     results/gprof_<jobid>_<build>_<N>_flat.txt         gprof -b -p (flat profile)
#     results/gprof_<jobid>_<build>_<N>_callgraph.txt    gprof -b -q (call graph)
#     results/gprof_<jobid>_summary.md                   scripts/gprof_summary.py
#
# Cost: serial 1e6 x 200 steps ~ 52 s (job 37988); pg_O3 ~55 s, pg_noinline
# ~60-90 s, plain ~52 s, plus 1e5 (~7 s each): ~5 min on ONE core.
#
#SBATCH --job-name=pf-gprof
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=results/gprof_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/omp_common.sh
oc_modules
oc_record
# gprof is part of binutils; the EESSI GCC module does not put it on PATH by itself
if ! command -v gprof >/dev/null && [ "$LOCAL" = 0 ]; then
    module load binutils/2.40-GCCcore-12.3.0 2>/dev/null || echo "WARNING: no binutils module"
fi
echo "gprof:       $(command -v gprof || echo MISSING)  $(gprof --version 2>/dev/null | head -1)"
command -v gprof >/dev/null || { echo "ERROR: gprof not found (binutils)"; exit 1; }

SIZES=${SIZES:-"100000 1000000"}
STEPS=${STEPS:-200}; ENSEMBLE=${ENSEMBLE:-2000}; SEED=${SEED:-12345}
ARGS="--steps $STEPS --ensemble $ENSEMBLE --seed $SEED --resample parallel"

# ---- builds -----------------------------------------------------------------------
B=build/gprof_$JOBID
mkdir -p "$B"
# -fno-ipa-cp -fno-ipa-sra: no "rk4.constprop.0"-style clones. gprof ignores
# symbols containing a dot and books their samples AND call arcs to the
# preceding symbol (seen in a test: rk4.constprop.0 reported as "wtime").
# All three builds use the same flags, so the -pg overhead is measured fairly.
BASE="-O3 -march=native -std=c11 -Wall -Wno-unknown-pragmas -fno-ipa-cp -fno-ipa-sra"
build() {  # build <name> <extra flags...>: tries -static first
    local name=$1; shift
    if gcc $BASE "$@" -static src/pf_track.c -lm -o "$B/$name" 2>"$B/$name.static.err"; then
        echo "build $name: gcc $BASE $* -static   (static: libm samples are attributed)"
    else
        gcc $BASE "$@" src/pf_track.c -lm -o "$B/$name"
        echo "build $name: gcc $BASE $*   (DYNAMIC: -static failed, see $B/$name.static.err;"
        echo "             time inside libm.so is NOT in the gprof histogram)"
    fi
}
build plain
build pg_O3 -pg
build pg_noinline -pg -fno-inline
for v in pg_O3 pg_noinline; do
    clones=$(nm "$B/$v" | awk '$2 ~ /^[tT]$/ && $3 ~ /^(main|wtime|mix64|rng_key|u01|gauss|deriv|rk4|propagate_to_ground|measure|wrap_pi|build_cdf|resample_systematic)\./ {print $3}' | tr '\n' ' ')
    [ -z "$clones" ] || echo "WARNING $v: gprof books these clones to the preceding symbol: $clones"
done

# ---- runs -------------------------------------------------------------------------
CSV=$OUTDIR/gprof_${JOBID}.csv
"$B/plain" --header > "$CSV"
for N in $SIZES; do
    S=$(oc_size "$N")
    for v in plain pg_O3 pg_noinline; do
        d=$B/run_${v}_$S; mkdir -p "$d"
        echo "== $v N=$N =="
        # gmon.out is written to the current directory at exit
        ( cd "$d" && "../$v" --label "${v}_$S" --particles "$N" $ARGS ) >> "$CSV"
        if [ "$v" != plain ]; then
            gprof -b -p "$B/$v" "$d/gmon.out" > "$OUTDIR/gprof_${JOBID}_${v}_${S}_flat.txt"
            gprof -b -q "$B/$v" "$d/gmon.out" > "$OUTDIR/gprof_${JOBID}_${v}_${S}_callgraph.txt"
            echo "  top of flat profile:"
            sed -n '1,12p' "$OUTDIR/gprof_${JOBID}_${v}_${S}_flat.txt" | sed 's/^/    /'
        fi
    done
done

# ---- summary (plain python3, no matplotlib needed) ---------------------------------
python3 scripts/gprof_summary.py "$CSV" > "$OUTDIR/gprof_${JOBID}_summary.md" \
    && cat "$OUTDIR/gprof_${JOBID}_summary.md" \
    || echo "summary failed; rerun: python3 scripts/gprof_summary.py $CSV"
echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) runs) =="
