#!/bin/bash
# Multi-node runs of the hybrid tracker: 2 nodes x 16 physical cores.
#
# Why 2 x 16 and not 2 x 32: the student QOS caps a user at 64 CPUs, and
# Slurm counts CPUs as HARDWARE THREADS. With --hint=nomultithread (one thread
# per physical core, SMT sibling left idle) each core costs 2 CPUs, so the cap
# is 32 physical cores IN TOTAL, over all nodes of all running jobs (job 34193
# sat in QOSMaxCpuPerUserLimit when it asked for more). A 2-node job can
# therefore have at most 16 cores per node. This also means this job cannot
# run while another 32-core job of yours (layouts/scaling) is running.
#
# Everything below runs inside this ONE 2-node allocation, so 1-node and
# 2-node configurations share the same binary, nodes and time window:
#   samecores  16 cores on 1 node vs the same 16 cores split 8+8 over 2 nodes
#              (1x16 | 2x8 on 1 node; 1+1 ranks x8, 2+2 ranks x4 on 2 nodes):
#              the difference is the price of the inter-node network.
#   wide       32 cores over 2 nodes (1+1 x16, 2+2 x8, 4+4 x4, 16+16 x1).
#   strong     c cores per node, c = 1 2 4 8 16, at the TPR layout, on 1 node
#              (1..16 cores) and on 2 nodes (2..32 cores), N = 1e6 and 1e5.
#              T(1) is the 1-node 1x1 run of this job.
#   weak       31,250 particles per core on 1 and 2 nodes (2 nodes x 16 = 1e6).
#
# Submit from the REPO ROOT (TPR as in hybrid_scaling.sh):
#     sbatch --export=ALL,LAYOUT_CSV=results/hybrid_layouts_<id>.csv slurm/hybrid_multinode.sh
# The two big nodes are shared with the gpu and interactive partitions, so the
# wait can be long: submit early. If the nodes' CPUs differ, the job builds for
# x86-64-v3 instead of -march=native and says so in the log.
#
# Produces:
#     results/hybrid_multinode_<jobid>.csv  labels samecores_<N>_n<nodes>, wide_<N>_n2,
#                                           strong_<N>_n<nodes>, weak_<per-core>pc_n<nodes>
#     results/hybrid_multinode_<jobid>.out  environment of BOTH nodes, bindings, run summaries
#
# Cost per repeat: strong 1e6 ~150 s (1 node 1..16 ~100 s, 2 nodes ~50 s),
# 1e5 ~20 s, samecores + wide ~25 s, weak ~25 s -> ~3.7 min; x 3 ~ 11 min
# + build/checks. Limit 30 min. 32 cores x ~0.22 h ~ 7 core-hours
# (14 CPU-hours as Slurm counts hardware threads).
#
#SBATCH --job-name=pf-hybrid-2node
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=results/hybrid_multinode_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/hybrid_common.sh
hc_modules
hc_record
hc_build

# LOCAL mode has one machine: "2 nodes" are simulated by mpirun on it.
NN=$NNODES; [ "$LOCAL" = 1 ] && NN=2
PER_NODE=${PER_NODE:-16}
REPEATS=${REPEATS:-3}
STRONG_SIZES=${STRONG_SIZES-"1000000 100000"}
SAME_SIZES=${SAME_SIZES-"1000000"}
WEAK_PER_CORE=${WEAK_PER_CORE:-31250}
CSV=$OUTDIR/hybrid_multinode_${JOBID}.csv
[ "$NN" -ge 2 ] || { echo "needs 2 nodes (got $NN)"; exit 1; }

if [ -z "${TPR:-}" ] && [ -n "${LAYOUT_CSV:-}" ]; then
    TPR=$(hc_pick_tpr "$LAYOUT_CSV"); echo "TPR:         $TPR (fastest layout in $LAYOUT_CSV)"
fi
[ -n "${TPR:-}" ] || { TPR=$PER_NODE; echo "WARNING: no TPR and no LAYOUT_CSV; using $TPR threads per rank"; }
[ "$TPR" -le "$PER_NODE" ] || { echo "TPR=$TPR > $PER_NODE cores per node; using $PER_NODE"; TPR=$PER_NODE; }
CS=""; c=1; while [ $c -le "$PER_NODE" ]; do CS="$CS $c"; c=$(( c * 2 )); done
H=$(( PER_NODE / 2 )); Q=$(( PER_NODE / 4 ))

# configs: "<nodes>:<ranks total>x<threads>"
pn() { if [ "$2" -le "$TPR" ]; then echo "$(( $1 )):${1}x$2"; else echo "$1:$(( $1 * $2 / TPR ))x$TPR"; fi; }  # <nodes> <cores/node>
SAME="1:1x$PER_NODE 1:2x$H 2:2x$H 2:4x$Q"
WIDE=$(printf '%s\n' "2:2x$PER_NODE" "2:4x$H" "2:8x$Q" "2:$(( 2 * PER_NODE ))x1" | awk '!s[$0]++')
STRONG=$(for c in $CS; do pn 1 $c; pn 2 $c; done | awk '!s[$0]++')
echo "per node:    $PER_NODE cores   TPR=$TPR   repeats=$REPEATS   $COMMON_ARGS $MPI_ARGS"
echo "samecores:  " $SAME
echo "wide:       " $WIDE
echo "strong/weak:" $STRONG

hc_pick_launcher 2 2 "$PER_NODE"
echo "== binding check, every config =="
for cfg in $(printf '%s\n' $SAME $WIDE $STRONG | awk '!s[$0]++'); do
    n=${cfg%%:*}; l=${cfg#*:}; hc_check_binding "$n" "${l%x*}" "${l#*x}" || echo "WARNING: BAD binding for $cfg"
done
echo "== test_resample_mpi across nodes (2 x $PER_NODE) =="
launch 2 2 "$PER_NODE" "$BUILD/test_resample_mpi" | grep -E 'RESULT|ranks' | sed 's/^/  /'

launch 2 2 "$PER_NODE" "$BUILD/pf_track_mpi" --particles 100000 --steps 20 >/dev/null 2>&1 || true  # warm-up

run_cfg() {  # run_cfg <exp> <size label> <config> <args...>
    local exp=$1 s=$2 cfg=$3; shift 3
    local n=${cfg%%:*} l=${cfg#*:}
    run_mpi "${exp}_${s}_n${n}" "$n" "${l%x*}" "${l#*x}" "$@"
}
"$BUILD/pf_track_mpi" --header > "$CSV" 2>/dev/null || launch 1 1 1 "$BUILD/pf_track_mpi" --header > "$CSV"
for r in $(seq "$REPEATS"); do
    echo "== repeat $r/$REPEATS =="
    for N in $SAME_SIZES; do
        S=$(hc_size "$N")
        for cfg in $(rotate "$r" $SAME); do run_cfg samecores "$S" "$cfg" --particles "$N"; done
        for cfg in $(rotate "$r" $WIDE); do run_cfg wide "$S" "$cfg" --particles "$N"; done
    done
    for N in $STRONG_SIZES; do
        S=$(hc_size "$N")
        for cfg in $(rotate "$r" $STRONG); do run_cfg strong "$S" "$cfg" --particles "$N"; done
    done
    for cfg in $(rotate "$r" $STRONG); do
        l=${cfg#*:}
        run_cfg weak "${WEAK_PER_CORE}pc" "$cfg" --particles $(( WEAK_PER_CORE * ${l%x*} * ${l#*x} ))
    done
done

echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) runs) =="
