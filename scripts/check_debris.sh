#!/bin/bash
# Local / CPU check of the debris footprint stage (src/pf_debris.h,
# src/pf_debris_cpu.h, the --fragments path of pf_driver.h). No GPU needed.
#
#   1. Unit tests (src/test/test_debris.c), FP64 and FP32: K = 1 fragment ==
#      impact member bit for bit, drag-free closed form, velocity spread vs
#      first-order analytic, triggers, ellipse / zones, CPU stage sums.
#   2. K = 1, no spread, nominal beta, 1 thread: --debris-verify, i.e. the
#      debris sums equal the impact stage's sums exactly at every evaluation
#      (seeds x resample modes x altitude / dynamic-pressure trigger).
#   3. Stage on does not touch the tracker: every non-timing column of the
#      first 35 equals the stage-off row (1 thread).
#   4. CSV: plain --header is the 35-column header of main; with --fragments
#      the header and every row have the same number of fields.
#   5. Lock-step self-test with the debris rows (serial vs parallel resample
#      CPU back ends), FP64 and FP32.
#   6. The OpenACC back end (no debris stage) rejects --fragments cleanly.
#
# usage: scripts/check_debris.sh [BUILD_DIR]     (default build/)
#   Builds pf_track_ref(_fp32), test_debris(_fp32) and pf_track_acc_host into
#   BUILD_DIR unless they are there already. CC=gcc forces gcc on a node where
#   a module exported another CC (nvhpc: CC=nvc).
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:-build}
mkdir -p "$B"

if [ "$(uname -s)" = Darwin ]; then
    L=${LIBOMP:-$(brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)}
    CC=clang; OMPC="-Xpreprocessor -fopenmp -I$L/include"; OMPL="-L$L/lib -lomp"; ARCH=""
else
    CC=${CC:-gcc}; OMPC="-fopenmp"; OMPL=""; ARCH="-march=native"
fi
F="-O3 $ARCH -std=c11 -Wall"
build() {   # build <out> <src> <extra flags...>
    local out=$1 src=$2; shift 2
    [ -x "$B/$out" ] && return 0
    echo "  $CC $F $* $src -> $B/$out"
    $CC $F $OMPC "$@" "$src" $OMPL -lm -o "$B/$out"
}
echo "building with $CC $F $OMPC"
build pf_track_ref       src/pf_track_ref.c
build pf_track_ref_fp32  src/pf_track_ref.c -DPF_FP32
build test_debris        src/test/test_debris.c
build test_debris_fp32   src/test/test_debris.c -DPF_FP32
case "$($CC --version 2>&1 | head -1)" in   # gcc/clang only
    *gcc*|*GCC*|*clang*) build pf_track_acc_host src/pf_track_acc.c -Wno-unknown-pragmas ;;
    *) build pf_track_acc_host src/pf_track_acc.c ;;
esac

fail=0
T=$(( $(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4) < 4 ? 1 : 4 ))

echo "== 1. unit tests =="
OMP_NUM_THREADS=$T "$B/test_debris"      | sed 's/^/  /' | tail -n +1 || fail=1
OMP_NUM_THREADS=$T "$B/test_debris_fp32" | tail -1 | sed 's/^/  /'
OMP_NUM_THREADS=$T "$B/test_debris_fp32" > /dev/null || fail=1

echo "== 2. K = 1, no spread: debris sums == impact sums (1 thread, --debris-verify) =="
K1="--fragments 1 --frag-dv 0 --frag-beta-sigma 0 --frag-beta-median 1 --debris-verify"
for bin in pf_track_ref pf_track_ref_fp32; do
    for seed in 12345 1; do
        for m in serial parallel; do
            for trig in "--breakup-alt 20000" "--breakup-q 60000"; do
                r=$(OMP_NUM_THREADS=1 "$B/$bin" --particles 20000 --steps 200 --ensemble 2000 \
                        --seed $seed --resample $m $K1 $trig 2>&1 >/dev/null | grep DEBRIS_VERIFY || true)
                case "$r" in *PASS*) v=ok ;; *) v=FAIL; fail=1 ;; esac
                printf '  %-18s seed %-6s %-8s %-20s %s\n' "$bin" "$seed" "$m" "$trig" "$v"
            done
        done
    done
done

echo "== 3. stage on leaves the tracker untouched (non-timing columns 1-35, 1 thread) =="
C=1-8,14,18-26,30,31,34,35
for seed in 12345 7; do
    A="--particles 20000 --steps 200 --ensemble 2000 --seed $seed"
    a=$(OMP_NUM_THREADS=1 "$B/pf_track_ref" $A 2>/dev/null | cut -d, -f$C)
    b=$(OMP_NUM_THREADS=1 "$B/pf_track_ref" $A --fragments 8 --zone 30000,0,2000 2>/dev/null | cut -d, -f$C)
    if [ -n "$a" ] && [ "$a" = "$b" ]; then v=ok; else v=FAIL; fail=1; fi
    echo "  seed $seed: $v"
done

echo "== 4. CSV header / field counts =="
H0="label,threads,particles,steps,radars,ensemble,impact_every,seed,t_total,t_predict,t_weight,t_resample,t_impact,n_resample,cycle_mean_ms,cycle_max_ms,deadline_frac,rmse_pos_m,final_pos_err_m,impact_err_m,impact_spread_m,resample_mode,backend,device,precision,transfer,t_setup,h2d_s,d2h_s,h2d_mb,d2h_mb,cycle_p50_ms,cycle_p99_ms,impact_x,impact_y"
if [ "$("$B/pf_track_ref" --header)" = "$H0" ]; then v=ok; else v=FAIL; fail=1; fi
echo "  plain --header unchanged (35 columns): $v"
nh=$("$B/pf_track_ref" --fragments 4 --header | awk -F, '{print NF}')
nr=$(OMP_NUM_THREADS=$T "$B/pf_track_ref" --particles 5000 --steps 40 --fragments 4 \
        --zone 0,0,1 --zone 1,1,1 2>/dev/null | awk -F, '{print NF}')
if [ "$nh" = "$nr" ] && [ "$nh" -gt 35 ]; then v=ok; else v=FAIL; fail=1; fi
echo "  --fragments: header $nh fields, row $nr fields: $v"

echo "== 5. self-test with the debris rows ($T threads) =="
OMP_NUM_THREADS=$T "$B/pf_track_ref" --particles 30000 --selftest 30 --fragments 8 \
    --zone 34000,700,1500 | sed 's/^/  /' || fail=1
OMP_NUM_THREADS=$T "$B/pf_track_ref_fp32" --particles 30000 --selftest 30 --fragments 8 \
    --zone 34000,700,1500 | tail -1 | sed 's/^/  FP32: /' || fail=1

echo "== 6. OpenACC back end rejects --fragments =="
if "$B/pf_track_acc_host" --particles 2000 --steps 20 --fragments 2 >/dev/null 2>&1; then
    echo "  accepted: FAIL"; fail=1
else
    echo "  rejected with: $("$B/pf_track_acc_host" --particles 2000 --steps 20 --fragments 2 2>&1 | head -1)"
fi

echo
[ $fail = 0 ] && echo "CHECK_DEBRIS: PASS" || echo "CHECK_DEBRIS: FAIL"
exit $fail
