#!/bin/bash
# Correctness check for the multi-target tracker pf_track_mt (run from repo root).
#
#   1. K = 1, R = P (one group) must be BIT-IDENTICAL to pf_track_mpi at the same
#      ranks x threads and --comm mode in every deterministic column
#      (n_resample, rmse, final error, impact error, spread, xchg_frac):
#      the same filter on a communicator of the same size. 1x1, 2x1, 3x1, 2x2.
#   2. Target k does not depend on the decomposition: K = KT targets run as
#      1 group of P ranks, as P groups of 1 rank (R = 1) and as P/2 groups of
#      2 ranks must give per-target results within noise of each other
#      (|d rmse| <= 5%, |d impact_err| <= 0.25 x spread, as check_mpi.sh);
#      R = 1 at 1 thread per rank is bit-identical to running that target
#      alone, so target 0 of the R = 1 run must equal the K = 1 1x1 run.
#   3. K > 1 sanity: every target tracked (RMSE < 150 m), round robin
#      (targets_per_group max/min), K not divisible by the groups, one CSV row
#      per target in --targets-csv, staggered impact phase runs, --max-misses
#      stops a run that cannot meet the deadline.
#
# Env: PARTICLES (default 20000), STEPS (default 60), KT (default 5),
#      COMMS (default "blocking overlap"), BIN (default build), MPIRUN.
# Exit status 0 = all checks passed.
set -uo pipefail
PARTICLES=${PARTICLES:-20000}
STEPS=${STEPS:-60}
KT=${KT:-5}
COMMS=${COMMS:-"blocking overlap"}
MPIRUN=${MPIRUN:-"mpirun --oversubscribe"}
NP_FLAG=${NP_FLAG:--np}
BIN=${BIN:-build}
[ -x $BIN/pf_track_mt ] && [ -x $BIN/pf_track_mpi ] || { [ "$BIN" = build ] && make -s all; }
TMP=$(mktemp -d "${TMPDIR:-/tmp}/check_mt.XXXXXX"); trap 'rm -rf "$TMP"' EXIT
fail=0
ARGS="--particles $PARTICLES --steps $STEPS --seed 12345 --label chk"
DET=1-8,14,18-24,31,33       # deterministic columns shared by both binaries
mpi() { local np=$1 nt=$2; shift 2; OMP_NUM_THREADS=$nt $MPIRUN $NP_FLAG $np "$@" 2>/dev/null; }
col() { awk -F, -v h="$1" 'NR == 1 { for (i = 1; i <= NF; ++i) if ($i == h) c = i; next } { print $c }'; }

echo "== 1. K = 1, R = P vs pf_track_mpi (N=$PARTICLES, $STEPS steps) =="
for comm in $COMMS; do
    for layout in 1x1 2x1 3x1 2x2; do
        np=${layout%x*}; nt=${layout#*x}
        a=$(mpi $np $nt $BIN/pf_track_mpi $ARGS --comm $comm | cut -d, -f$DET)
        b=$(mpi $np $nt $BIN/pf_track_mt  $ARGS --comm $comm | cut -d, -f$DET)
        if [ -n "$a" ] && [ "$a" = "$b" ]; then r=ok; else r=FAIL; fail=1; fi
        printf "  %-9s %s  %s\n" "$comm" "$layout" "$r   ($(echo "$b" | cut -d, -f9-13))"
        [ $r = ok ] || { echo "    mpi: $a"; echo "    mt:  $b"; }
    done
done

echo "== 2. K = $KT: per-target results vs decomposition (4 ranks x 1 thread) =="
for comm in $COMMS; do
    for R in 4 2 1; do
        mpi 4 1 $BIN/pf_track_mt $ARGS --comm $comm --targets $KT --ranks-per-target $R \
            --targets-csv "$TMP/t_${comm}_$R.csv" > "$TMP/m_${comm}_$R.csv"
    done
    for R in 2 1; do
        res=$(awk -F, 'FNR == 1 { next } NR == FNR { r[$2] = $14; e[$2] = $16; s[$2] = $17; next }
                       { dr = $14 - r[$2]; if (dr < 0) dr = -dr; de = $16 - e[$2]; if (de < 0) de = -de
                         if (dr > 0.05 * r[$2] || de > 0.25 * s[$2]) bad = bad " " $2; n++ }
                       END { print (n == '"$KT"' && bad == "") ? "ok" : "FAIL (targets" bad ", " n " rows)" }' \
                  "$TMP/t_${comm}_4.csv" "$TMP/t_${comm}_$R.csv")
        echo "  $comm R=$R vs R=4: $res"
        [ "$res" = ok ] || fail=1
    done
    # target 0 alone on 1 rank x 1 thread == target 0 of the R = 1 run (rank 0 holds it)
    one=$(mpi 1 1 $BIN/pf_track_mt $ARGS --comm $comm --targets-csv "$TMP/one_$comm.csv" >/dev/null; \
          awk -F, 'NR == 2 { print $13","$14","$15","$16","$17 }' "$TMP/one_$comm.csv")
    t0=$(awk -F, '$2 == "0" { print $13","$14","$15","$16","$17 }' "$TMP/t_${comm}_1.csv")
    if [ -n "$one" ] && [ "$one" = "$t0" ]; then r=ok; else r=FAIL; fail=1; fi
    echo "  $comm target 0 of R=1 run == K=1 alone (1x1): $r  ($t0)"
done

echo "== 3. K > 1 sanity =="
f="$TMP/t_blocking_1.csv"
echo "  per-target rows (blocking, R=1, 4 groups, K=$KT):"
awk -F, 'NR == 1 { next } { printf "    target %s group %s: rmse %7s m  impact err %8s m  spread %8s m  lat mean %7s ms  start alt %s m  speed %s m/s\n", $2, $3, $14, $16, $17, $18, $21, $22 }' "$f"
bad=$(awk -F, 'NR > 1 && ($14 + 0 > 150 || $14 + 0 <= 0) { print $2 }' "$f" | tr '\n' ' ')
[ -z "$bad" ] && echo "  every target tracked (RMSE < 150 m): ok" || { echo "  targets not tracked: $bad FAIL"; fail=1; }
m="$TMP/m_blocking_1.csv"
row=$( { $BIN/pf_track_mt --header; cat "$m"; } )
tmax=$(echo "$row" | col targets_per_group_max); tmin=$(echo "$row" | col targets_per_group_min)
want_max=$(( (KT + 3) / 4 )); want_min=$(( KT / 4 ))
[ "$tmax/$tmin" = "$want_max/$want_min" ] && r=ok || { r=FAIL; fail=1; }
echo "  round robin K=$KT over 4 groups: targets/group $tmin..$tmax (want $want_min..$want_max): $r"
echo "  main row: $(echo "$row" | col groups) groups, cycle p99 $(echo "$row" | col cycle_p99_ms) ms, group imbalance $(echo "$row" | col cycle_group_imbalance), rmse mean/max $(echo "$row" | col rmse_pos_m)/$(echo "$row" | col rmse_pos_max_m)"
ncols_h=$($BIN/pf_track_mt --header | awk -F, '{ print NF }'); ncols_r=$(awk -F, '{ print NF }' "$m")
[ "$ncols_h" = "$ncols_r" ] && echo "  CSV row has $ncols_r columns = header: ok" || { echo "  CSV columns $ncols_r != header $ncols_h: FAIL"; fail=1; }
st=$(mpi 4 1 $BIN/pf_track_mt $ARGS --targets $KT --ranks-per-target 1 --impact-phase staggered)
[ -n "$st" ] && echo "  staggered impact phase: ok (rmse mean $(echo "$st" | cut -d, -f18), p99 $(echo "$st" | cut -d, -f43) ms vs aligned $(echo "$row" | col cycle_p99_ms) ms)" \
    || { echo "  staggered impact phase: FAIL"; fail=1; }
# a load that cannot meet 100 ms on 1 rank: stop after the first miss
mm=$( { $BIN/pf_track_mt --header; mpi 1 1 $BIN/pf_track_mt $ARGS --targets 16 --max-misses 0; } )
sd=$(echo "$mm" | col steps_done); df=$(echo "$mm" | col deadline_frac)
if [ -n "$sd" ] && [ "$sd" -lt "$STEPS" ]; then echo "  --max-misses 0, K=16 on 1 core: stopped after $sd of $STEPS steps (deadline_frac $df): ok"
else echo "  --max-misses 0: did not stop early (steps_done '$sd') -- only a FAIL if the machine met 100 ms for 16 targets"; fi
[ $fail = 0 ] && echo "CHECK_MT: PASS" || echo "CHECK_MT: FAIL"
exit $fail
