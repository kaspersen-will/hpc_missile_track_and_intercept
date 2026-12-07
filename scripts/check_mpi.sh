#!/bin/bash
# Correctness check for the hybrid MPI + OpenMP tracker (run from repo root).
#
#   1. test_resample_mpi at 1..4 ranks: distributed scan + walk + rebalance
#      pick the same particles as the serial kernels.
#   2. 1 rank x 1 thread must be BIT-IDENTICAL to pf_track at 1 thread
#      (n_resample, rmse, final error, impact error, spread) for every seed.
#      (pf_track itself is not run-to-run reproducible at >1 thread: OpenMP
#      reduction combine order and schedule(dynamic) in the impact stage.)
#   3. 2/3/4 ranks (1 and 2 threads per rank) must agree with 1 rank within
#      noise: |d rmse| <= 5% and |d impact_err| <= 0.25 x impact spread.
# Steps 2 and 3 run for every mode in COMMS. --comm blocking must pass 2
# bit-identically. --comm overlap fuses the weight-stage reductions (a
# log-sum-exp merge instead of max -> sum -> moments), so its 1 rank x 1
# thread run may differ from pf_track in the last bits: it must be identical
# OR within the step-3 tolerance of pf_track (the log says which), and its
# multi-rank runs are compared with the BLOCKING 1-rank run.
#
# Env: PARTICLES (default 100000), SEEDS (default "12345 1"), BIN (default build),
#      COMMS (default "blocking overlap"),
#      MPIRUN (default "mpirun"; on the cluster e.g. "srun --cpu-bind=cores").
# Exit status 0 = all checks passed.
set -uo pipefail
PARTICLES=${PARTICLES:-100000}
SEEDS=${SEEDS:-"12345 1"}
MPIRUN=${MPIRUN:-mpirun}
NP_FLAG=${NP_FLAG:--np}          # srun uses -n
BIN=${BIN:-build}                # directory with the binaries (Slurm jobs: build/job_<id>)
COMMS=${COMMS:-"blocking overlap"}
[ -x $BIN/pf_track_mpi ] && [ -x $BIN/pf_track ] && [ -x $BIN/test_resample_mpi ] || { [ "$BIN" = build ] && make -s all; }
fail=0
cols() { cut -d, -f"$1"; }
# within <ref row> <row>: step-3 tolerance (rmse 5%, impact err 0.25 x spread)
within() {
    awk -v a="$(echo "$1" | cols 18,20,21)" -v b="$(echo "$2" | cols 18,20)" 'BEGIN{
        split(a,x,","); split(b,y,",");
        dr=y[1]-x[1]; if(dr<0)dr=-dr; di=y[2]-x[2]; if(di<0)di=-di;
        print (dr<=0.05*x[1] && di<=0.25*x[3]) ? "ok" : "FAIL" }'
}

echo "== 1. test_resample_mpi =="
for np in 1 2 3 4; do
    out=$(OMP_NUM_THREADS=2 $MPIRUN $NP_FLAG $np $BIN/test_resample_mpi 2>&1)
    res=$(echo "$out" | grep RESULT)
    echo "  ranks=$np threads=2: $res"
    [ "$res" = "RESULT: PASS" ] || { echo "$out"; fail=1; }
done

echo "== 2/3. end to end, N=$PARTICLES =="
printf "  %-31s %8s %5s %8s %8s %9s %9s %8s %8s\n" layout t_total n_res rmse final imp_err spread t_comm xchg%
for seed in $SEEDS; do
    args="--particles $PARTICLES --seed $seed"
    ref=$(OMP_NUM_THREADS=1 $BIN/pf_track $args 2>/dev/null)
    r=$(echo "$ref" | cols 9,14,18-21 | tr , ' ')
    printf "  %-31s %8.3f %5d %8.2f %8.2f %9.2f %9.2f\n" "seed $seed omp 1t" $r
    one=""
    for comm in $COMMS; do
    for layout in 1x1 2x1 3x1 4x1 2x2; do
        np=${layout%x*}; nt=${layout#*x}
        row=$(OMP_NUM_THREADS=$nt $MPIRUN $NP_FLAG $np $BIN/pf_track_mpi $args --comm $comm 2>/dev/null)
        r=$(echo "$row" | cols 9,14,18-21,25,31 | tr , ' ')
        set -- $r
        printf "  %-31s %8.3f %5d %8.2f %8.2f %9.2f %9.2f %8.4f %8.2f" \
               "seed $seed mpi ${np}r x ${nt}t $comm" $1 $2 $3 $4 $5 $6 $7 "$(awk -v f="$8" 'BEGIN{print 100*f}')"
        same=no; [ -n "$row" ] && [ "$(echo "$ref" | cols 14,18-21)" = "$(echo "$row" | cols 14,18-21)" ] && same=yes
        if [ "$layout" = 1x1 ] && [ "$comm" = blocking ]; then
            [ -n "$one" ] || one=$row
            if [ $same = yes ]; then echo "   identical to omp: ok"; else echo "   identical to omp: FAIL"; fail=1; fi
        elif [ "$layout" = 1x1 ]; then
            if [ $same = yes ]; then echo "   identical to omp: ok"
            else ok=$(within "$ref" "$row"); echo "   not identical; vs omp: $ok"; [ "$ok" = ok ] || fail=1; fi
            [ -n "$one" ] || one=$row
        else
            ok=$(within "$one" "$row")
            echo "   vs 1 rank: $ok"
            [ "$ok" = ok ] || fail=1
        fi
    done
    done
done
[ $fail = 0 ] && echo "CHECK_MPI: PASS" || echo "CHECK_MPI: FAIL"
exit $fail
