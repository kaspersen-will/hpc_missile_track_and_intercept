#!/bin/bash
# Before/after of the communication optimisation (pf_track_mpi --comm):
#     blocking        the reference scheme (3 dependent weight Allreduces,
#                     Exscan x2 + Alltoall + Alltoallv + Allreduce when resampling)
#     overlap         fused weight stage (one Allgather) + Ialltoallv overlapped
#                     with the roughening moments and the self copy, with
#                     MPI_Testall progress calls in the overlapped loops
#     overlap_noprog  same, without the progress calls (--progress none): does
#                     Open MPI move the nonblocking collectives without them?
# All three run from the SAME binary in the SAME allocation, interleaved: for
# every layout the three modes run back to back, the mode order and the
# layout order rotate per repeat (as --resample serial|parallel in
# opt_resample.sh). See the header of src/pf_track_mpi.c for the design.
#
# One script, two allocations (both 32 physical cores = the whole QOS, so
# they run one after the other; the second waits in QOSMaxCpuPerUserLimit):
#   2 nodes x 16 cores (default #SBATCH lines below):
#       sbatch slurm/hybrid_overlap.sh
#     layouts 2x16, 4x8, 8x4, 32x1 over the two nodes (same as "wide" in
#     hybrid_multinode.sh, where the weight Allreduce cost 0.3-0.5 s)
#   1 node x 32 cores:
#       sbatch --nodes=1 --ntasks-per-node=32 --nodelist=julia slurm/hybrid_overlap.sh
#     layouts 1x32, 2x16, 4x8, 8x4, 16x2, 32x1 (as hybrid_layouts.sh), plus
#     check_mpi.sh for both modes on the node.
# Sizes N = 1e6 and 1e5 for every layout, N = 1e7 (deadline stress size) for
# the two extreme layouts (all threads / all ranks). 3 repeats.
#
# Local test of the script itself (no Slurm; mpirun on this machine):
#     NODES=2 PER_NODE=4 SIZES="20000" BIG_SIZES="" STEPS=40 REPEATS=1 bash slurm/hybrid_overlap.sh
#     NODES=1 PER_NODE=4 SIZES="20000" BIG_SIZES="" STEPS=40 REPEATS=1 bash slurm/hybrid_overlap.sh
#
# Produces:
#     results/hybrid_overlap_<jobid>.csv   labels ovl_<N>_n<nodes>; column comm_mode
#                                          = blocking | overlap | overlap_noprog
#     results/hybrid_overlap_<jobid>.out   environment, bindings, checks, run summaries
# Then: python3 scripts/plot_overlap.py results/hybrid_overlap_<id2n>.csv results/hybrid_overlap_<id1n>.csv
#
# Cost per job: 1e6 + 1e5: (4 or 6 layouts) x 3 modes x 3 repeats x ~5 s
# (runs + srun start) ~ 3-5 min; 1e7: 2 layouts x 3 modes x 3 repeats x
# ~22 s ~ 7 min; build + checks ~2 min -> ~12-14 min, limit 30 min.
# 32 cores x ~0.23 h ~ 7.5 core-hours per job (15 CPU-hours as Slurm counts
# hardware threads), ~15 core-hours for both.
#
#SBATCH --job-name=pf-hybrid-overlap
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=results/hybrid_overlap_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/hybrid_common.sh
hc_modules
hc_record
hc_build

# LOCAL mode has one machine: "2 nodes" are simulated by mpirun on it.
NN=$NNODES; [ "$LOCAL" = 1 ] && NN=${NODES:-2}
if [ "$NN" -ge 2 ]; then NN=2; DEF_PER_NODE=16; else DEF_PER_NODE=32; fi
PER_NODE=${PER_NODE:-${SLURM_NTASKS_PER_NODE:-$DEF_PER_NODE}}
REPEATS=${REPEATS:-3}
SIZES=${SIZES-"1000000 100000"}
BIG_SIZES=${BIG_SIZES-"10000000"}
MODES=${MODES:-"blocking overlap overlap_noprog"}
CSV=$OUTDIR/hybrid_overlap_${JOBID}.csv

# configs "<nodes>:<ranks total>x<threads per rank>", 2*PER_NODE or PER_NODE cores
if [ "$NN" = 2 ]; then
    H=$(( PER_NODE / 2 )); Q=$(( PER_NODE / 4 )); [ "$Q" -ge 1 ] || Q=1
    CONFIGS=$(printf '%s\n' "2:2x$PER_NODE" "2:4x$H" "2:8x$Q" "2:$(( 2 * PER_NODE ))x1" | awk '!s[$0]++')
else
    CONFIGS=$(for r in 1 2 4 8 16 32; do if [ $r -le "$PER_NODE" ]; then echo "1:${r}x$(( PER_NODE / r ))"; fi; done)
fi
CONFIGS=$(echo $CONFIGS)
BIG_CONFIGS="${CONFIGS%% *} ${CONFIGS##* }"     # all threads per rank / all ranks
echo "nodes:       $NN x $PER_NODE cores   repeats=$REPEATS   $COMMON_ARGS"
echo "configs:     $CONFIGS   (N: $SIZES)"
echo "big configs: $BIG_CONFIGS   (N: ${BIG_SIZES:-none})"
echo "modes:       $MODES"

mode_args() {
    case "$1" in
      blocking)       echo "--comm blocking" ;;
      overlap)        echo "--comm overlap --progress test" ;;
      overlap_noprog) echo "--comm overlap --progress none" ;;
      *) echo "unknown mode $1" >&2; return 1 ;;
    esac
}

# ---- placement + correctness ----------------------------------------------------
L0=${CONFIGS%% *}; L0=${L0#*:}
hc_pick_launcher "$NN" "${L0%x*}" "${L0#*x}"
echo "== binding check, every config =="
for cfg in $CONFIGS; do
    n=${cfg%%:*}; l=${cfg#*:}; hc_check_binding "$n" "${l%x*}" "${l#*x}" || echo "WARNING: BAD binding for $cfg"
done
echo "== test_resample_mpi (blocking + overlap paths) =="
for cfg in "${CONFIGS%% *}" "${CONFIGS##* }"; do
    n=${cfg%%:*}; l=${cfg#*:}
    launch "$n" "${l%x*}" "${l#*x}" "$BUILD/test_resample_mpi" | grep -E 'RESULT|FAIL' | sed "s/^/  ${n}n $l: /"
done
if [ "$NN" = 1 ]; then
    echo "== check_mpi.sh, both modes (N=1e5, correctness only: unbound, oversubscribed) =="
    BIN=$BUILD MPIRUN="mpirun --oversubscribe --bind-to none" SEEDS="12345" COMMS="blocking overlap" \
        scripts/check_mpi.sh || echo "WARNING: check_mpi.sh FAILED (see above)"
fi

# ---- warm-up (untimed) ------------------------------------------------------------
launch "$NN" "$NN" "$PER_NODE" "$BUILD/pf_track_mpi" --particles 100000 --steps 20 >/dev/null 2>&1 || true

# ---- experiment ---------------------------------------------------------------------
"$BUILD/pf_track_mpi" --header > "$CSV" 2>/dev/null || launch 1 1 1 "$BUILD/pf_track_mpi" --header > "$CSV"
run_cfg() {  # run_cfg <size> <config> <repeat>: every mode, back to back, rotated order
    local N=$1 cfg=$2 r=$3 m S
    S=$(hc_size "$N")
    local n=${cfg%%:*} l=${cfg#*:}
    for m in $(rotate "$r" $MODES); do
        run_mpi "ovl_${S}_n${n}" "$n" "${l%x*}" "${l#*x}" --particles "$N" $(mode_args "$m")
    done
}
for r in $(seq "$REPEATS"); do
    echo "== repeat $r/$REPEATS =="
    for N in $SIZES; do
        for cfg in $(rotate "$r" $CONFIGS); do run_cfg "$N" "$cfg" "$r"; done
    done
    for N in $BIG_SIZES; do
        for cfg in $(rotate "$r" $BIG_CONFIGS); do run_cfg "$N" "$cfg" "$r"; done
    done
done

echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) runs) =="
