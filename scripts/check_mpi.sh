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
#
# Env: PARTICLES (default 100000), SEEDS (default "12345 1"), BIN (default build),
#      MPIRUN (default "mpirun"; on the cluster e.g. "srun --cpu-bind=cores").
# Exit status 0 = all checks passed.
set -uo pipefail
PARTICLES=${PARTICLES:-100000}
SEEDS=${SEEDS:-"12345 1"}
MPIRUN=${MPIRUN:-mpirun}
NP_FLAG=${NP_FLAG:--np}          # srun uses -n
BIN=${BIN:-build}                # directory with the binaries (Slurm jobs: build/job_<id>)
[ -x $BIN/pf_track_mpi ] && [ -x $BIN/pf_track ] && [ -x $BIN/test_resample_mpi ] || { [ "$BIN" = build ] && make -s all; }
fail=0
cols() { cut -d, -f"$1"; }

echo "== 1. test_resample_mpi =="
for np in 1 2 3 4; do
    out=$(OMP_NUM_THREADS=2 $MPIRUN $NP_FLAG $np $BIN/test_resample_mpi 2>&1)
    res=$(echo "$out" | grep RESULT)
    echo "  ranks=$np threads=2: $res"
    [ "$res" = "RESULT: PASS" ] || { echo "$out"; fail=1; }
done

echo "== 2/3. end to end, N=$PARTICLES =="
printf "  %-22s %8s %5s %8s %8s %9s %9s %8s %8s\n" layout t_total n_res rmse final imp_err spread t_comm xchg%
for seed in $SEEDS; do
    args="--particles $PARTICLES --seed $seed"
    ref=$(OMP_NUM_THREADS=1 $BIN/pf_track $args 2>/dev/null)
    r=$(echo "$ref" | cols 9,14,18-21 | tr , ' ')
    printf "  %-22s %8.3f %5d %8.2f %8.2f %9.2f %9.2f\n" "seed $seed omp 1t" $r
    one=""
    for layout in 1x1 2x1 3x1 4x1 2x2; do
        np=${layout%x*}; nt=${layout#*x}
        row=$(OMP_NUM_THREADS=$nt $MPIRUN $NP_FLAG $np $BIN/pf_track_mpi $args 2>/dev/null)
        r=$(echo "$row" | cols 9,14,18-21,25,31 | tr , ' ')
        set -- $r
        printf "  %-22s %8.3f %5d %8.2f %8.2f %9.2f %9.2f %8.4f %8.2f" \
               "seed $seed mpi ${np}r x ${nt}t" $1 $2 $3 $4 $5 $6 $7 "$(awk -v f="$8" 'BEGIN{print 100*f}')"
        if [ "$layout" = 1x1 ]; then
            one=$row
            if [ "$(echo "$ref" | cols 14,18-21)" = "$(echo "$row" | cols 14,18-21)" ]; then
                echo "   identical to omp: ok"
            else
                echo "   identical to omp: FAIL"; fail=1
            fi
        else
            ok=$(awk -v a="$(echo "$one" | cols 18,20,21)" -v b="$(echo "$row" | cols 18,20)" 'BEGIN{
                    split(a,x,","); split(b,y,",");
                    dr=y[1]-x[1]; if(dr<0)dr=-dr; di=y[2]-x[2]; if(di<0)di=-di;
                    print (dr<=0.05*x[1] && di<=0.25*x[3]) ? "ok" : "FAIL" }')
            echo "   vs 1 rank: $ok"
            [ "$ok" = ok ] || fail=1
        fi
    done
done
[ $fail = 0 ] && echo "CHECK_MPI: PASS" || echo "CHECK_MPI: FAIL"
exit $fail
