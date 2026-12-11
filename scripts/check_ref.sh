#!/bin/bash
# Local / CPU-side check of the shared GPU code path (no GPU needed).
#
#   1. pf_track_ref (pf_model.h + pf_driver.h + CPU back end) must reproduce
#      the published src/pf_track.c at 1 thread: identical n_resample, RMSE,
#      final error, impact error, spread, for both --resample modes.
#      (At >1 thread pf_track itself is not run-to-run reproducible: the
#      order in which OpenMP combines reduction partials varies.)
#   2. pf_track_ref --selftest: the lock-step stage comparison harness that
#      pf_track_cuda uses, here serial-resample CPU vs parallel-resample CPU.
#   3. The FP32 CPU build runs and its selftest passes.
#   4. The OpenACC back end (src/pf_track_acc.c) compiled as plain C, i.e.
#      with the "#pragma acc" lines ignored: it then runs serially on the
#      host, and its selftest against the CPU back end checks the host logic
#      of that back end (blocked scan, resampling, reductions, bookkeeping)
#      without a GPU or nvc. FP64 and FP32.
#
# usage: scripts/check_ref.sh [BUILD_DIR]
#   BUILD_DIR given and containing pf_track + pf_track_ref: use those.
#   Otherwise build into build/ (gcc + -fopenmp on Linux, clang + Homebrew
#   libomp on macOS).
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:-build}
mkdir -p "$B"

if [ ! -x "$B/pf_track" ] || [ ! -x "$B/pf_track_ref" ] || [ ! -x "$B/pf_track_ref_fp32" ]; then
    if [ "$(uname -s)" = Darwin ]; then
        L=${LIBOMP:-$(brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)}
        CC=clang; OMPC="-Xpreprocessor -fopenmp -I$L/include"; OMPL="-L$L/lib -lomp"
        ARCH=""
    else
        CC=${CC:-gcc}; OMPC="-fopenmp"; OMPL=""; ARCH="-march=native"
    fi
    F="-O3 $ARCH -std=c11 -Wall"
    echo "building with $CC $F $OMPC"
    $CC $F $OMPC src/pf_track.c     $OMPL -lm -o "$B/pf_track"
    $CC $F $OMPC src/pf_track_ref.c $OMPL -lm -o "$B/pf_track_ref"
    $CC $F $OMPC -DPF_FP32 src/pf_track_ref.c $OMPL -lm -o "$B/pf_track_ref_fp32"
fi
if [ ! -x "$B/pf_track_acc_host" ] || [ ! -x "$B/pf_track_acc_host_fp32" ]; then
    if [ "$(uname -s)" = Darwin ]; then
        L=${LIBOMP:-$(brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)}
        CC=clang; OMPC="-Xpreprocessor -fopenmp -I$L/include"; OMPL="-L$L/lib -lomp"
    else
        CC=${CC:-gcc}; OMPC="-fopenmp"; OMPL=""
    fi
    F="-O3 -std=c11 -Wall"
    case "$($CC --version 2>&1 | head -1)" in   # gcc/clang only; nvc rejects it
        *gcc*|*GCC*|*clang*) F="$F -Wno-unknown-pragmas" ;;
    esac
    echo "building the OpenACC back end as plain C (pragmas ignored): $CC $F"
    $CC $F $OMPC src/pf_track_acc.c $OMPL -lm -o "$B/pf_track_acc_host"
    $CC $F $OMPC -DPF_FP32 src/pf_track_acc.c $OMPL -lm -o "$B/pf_track_acc_host_fp32"
fi

fail=0
ARGS="--particles 20000 --steps 200 --ensemble 2000 --seed 12345"
echo "== 1. pf_track_ref vs pf_track, 1 thread (n_resample, rmse, final err, impact err, spread) =="
for m in serial parallel; do
    a=$(OMP_NUM_THREADS=1 "$B/pf_track"     $ARGS --resample $m 2>/dev/null | cut -d, -f14,18-22)
    b=$(OMP_NUM_THREADS=1 "$B/pf_track_ref" $ARGS --resample $m 2>/dev/null | cut -d, -f14,18-22)
    if [ "$a" = "$b" ]; then v=ok; else v=FAIL; fail=1; fi
    printf '  %-8s pf_track %-50s ref %-50s %s\n' "$m" "$a" "$b" "$v"
done

T=$(( $(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4) < 4 ? 1 : 4 ))
echo "== 2. selftest harness (FP64, $T threads) =="
OMP_NUM_THREADS=$T "$B/pf_track_ref" --particles 50000 --selftest 40 || fail=1
echo "== 3. FP32 CPU build: selftest + one run =="
OMP_NUM_THREADS=$T "$B/pf_track_ref_fp32" --particles 50000 --selftest 40 | tail -1 || fail=1
OMP_NUM_THREADS=$T "$B/pf_track_ref_fp32" $ARGS >/dev/null 2>&1
echo "== 4. OpenACC back end, pragmas ignored (host logic), vs CPU back end at $T threads =="
OMP_NUM_THREADS=$T "$B/pf_track_acc_host" --particles 20000 --selftest 40 || fail=1
OMP_NUM_THREADS=$T "$B/pf_track_acc_host_fp32" --particles 20000 --selftest 40 | tail -1 || fail=1
echo
[ $fail = 0 ] && echo "CHECK_REF: PASS" || echo "CHECK_REF: FAIL"
exit $fail
