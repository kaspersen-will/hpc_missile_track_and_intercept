# Shared helpers for the sensor-placement jobs. SOURCE it, do not run it:
#     source slurm/placement_common.sh
# Used by slurm/placement_scaling.sh, placement_multinode.sh, placement_sweep.sh,
# placement_refine.sh.
#
# Builds on slurm/hybrid_common.sh (same placement policy, launchers, measured
# binding check, reproducibility record, LOCAL mode without SLURM_JOB_ID):
#   * --hint=nomultithread; 32 physical cores per user in total (QOS)
#   * placement_farm is launched as <ranks> x <threads per run>; each rank
#     runs one tracker at a time with OMP_NUM_THREADS=<threads per run>
#   * rank 0 also runs tasks; the farm's master is a thread of rank 0 that
#     sleeps between polls (see the header of src/placement_farm.c), so no
#     core is reserved for it
source slurm/hybrid_common.sh

# Temporary files must be visible from every node: srun --nodes=1 may start a
# step on another node of a multi-node allocation, and TMPDIR (/var/tmp) is
# node-local (job 45332: the farm on haskell could not read files written on
# fortran). Use the shared filesystem; 1-node jobs keep the default.
if [ "${NNODES:-1}" -gt 1 ]; then
    export TMPDIR="$PWD/build/job_${JOBID}/tmp"
    mkdir -p "$TMPDIR"
fi

# Fixed tracker configuration of the study (the project's standard run:
# 1e5 particles, 200 updates = 20 s at 10 Hz, 2000-member impact ensemble).
PARTICLES=${PARTICLES:-100000}
PF_ARGS="--particles $PARTICLES --ensemble $ENSEMBLE --resample $RESAMPLE"

# ---- build on the compute node into a per-job directory ---------------------
pl_build() {
    if [ "$LOCAL" = 1 ]; then
        make -s build/pf_track build/placement_farm
        BUILD=build; MARCH_FLAG=""
        echo "build:       make (LOCAL), binaries in build/"
        return
    fi
    local march=${MARCH:-native}
    if [ "$NNODES" -gt 1 ] && [ -z "${MARCH:-}" ]; then
        local n
        n=$(srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 --cpus-per-task=1 bash -c \
              'gcc -march=native -Q --help=target 2>/dev/null | awk "/^ +-march=/ {print \$2; exit}"' | sort -u | wc -l)
        if [ "$n" -ne 1 ]; then
            march=${MARCH_FALLBACK:-x86-64-v3}
            echo "WARNING: nodes resolve -march=native differently; building with -march=$march"
        fi
    fi
    MARCH_FLAG="-march=$march"
    CFLAGS="-O3 $MARCH_FLAG -fopenmp -std=c11 -Wall"
    BUILD=build/job_$JOBID
    mkdir -p "$BUILD"
    echo "CFLAGS:      $CFLAGS   (binaries in $BUILD/)"
    gcc   $CFLAGS src/pf_track.c       -lm -o "$BUILD/pf_track"
    mpicc $CFLAGS src/placement_farm.c -lm -o "$BUILD/placement_farm"
}

# ---- correctness gate (scripts/check_placement.sh) -----------------------------
pl_check() {
    echo "== correctness: scripts/check_placement.sh =="
    if [ "$LOCAL" = 1 ]; then
        scripts/check_placement.sh "$BUILD"
    else
        if [ "$NNODES" -gt 1 ]; then
            # The same code passed this check in the 1-node jobs (44744, 44747,
            # 45283); in a 2-node allocation a launch inside it failed (45327).
            # Report it and go on to the timed runs, which check their own rows.
            MARCH_FLAG=$MARCH_FLAG MPIRUN="srun --nodes=1 --cpus-per-task=1 --cpu-bind=cores" NP_FLAG=--ntasks \
                scripts/check_placement.sh "$BUILD" \
                || echo "WARNING: check_placement failed in the ${NNODES}-node allocation (see above); continuing"
        else
            MARCH_FLAG=$MARCH_FLAG MPIRUN="srun --nodes=1 --cpus-per-task=1 --cpu-bind=cores" NP_FLAG=--ntasks \
                scripts/check_placement.sh "$BUILD"
        fi
    fi
}

# run_farm <label> <nodes> <ranks> <threads per run> <farm args...>
# The farm's "[farm] ..." summary lines go to the job log (stderr).
run_farm() {
    local label=$1 nn=$2 np=$3 nt=$4; shift 4
    launch "$nn" "$np" "$nt" "$BUILD/placement_farm" --label "$label" --steps "$STEPS" \
        --pf-args "$PF_ARGS" "$@" || echo "FARM FAILED: $label ${nn}n ${np}x${nt}"
}

# pl_pick_tpr <summary csv>: threads per run with the highest median
# runs/hour at the largest core count on one node. Prints nothing on failure.
pl_pick_tpr() {
    [ -r "$1" ] || return 0
    awk -F, 'NR == 1 { for (i = 1; i <= NF; ++i) c[$i] = i; next }
             $c["nodes"] == 1 && $c["label"] ~ /^thr_/ { print $c["cores"], $c["threads_per_run"], $c["runs_per_hour"] }' "$1" \
      | sort -k1,1nr -k2,2n -k3,3g \
      | awk 'NR == 1 { cmax = $1 } $1 == cmax { v[$2, ++n[$2]] = $3 }
             END { for (t in n) { m = n[t]; med = (m % 2) ? v[t, (m + 1) / 2] : (v[t, m / 2] + v[t, m / 2 + 1]) / 2
                                  if (best == "" || med > bm) { best = t; bm = med } }
                   if (best != "") print best }'
}
