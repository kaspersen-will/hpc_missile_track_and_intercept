#!/bin/bash
# Sensor-placement task farm: throughput (runs/hour) vs cores, ONE node.
# The same body runs the 2-node series when submitted through
# slurm/placement_multinode.sh (it adapts to SLURM_NNODES).
#
# Workload: the grid layouts (scripts/placement_layouts.py grid), seed-major,
# the study's standard tracker run (1e5 particles, 200 updates, 2000-member
# impact ensemble). Each configuration runs the first RUNS_PER_CORE x cores
# tasks (weak scaling of a task farm: the work per core is fixed, so ideal
# throughput grows linearly with cores).
#
#   thr_t<t>_c<c>_n<nodes>   c cores as c/t ranks x t OpenMP threads per run,
#                            t = 1 2 4 8, c = t .. 32 (powers of two);
#                            on 2 nodes, c/2 cores per node (c >= 2t), plus the
#                            1-node series on the first node up to 16 cores
#   cost1e6_t<t>_c<c>_n1     N = 1e6 instead of 1e5, 2 runs per worker
#                            (cost per run at the EuroHPC production size)
#
# Measured by the farm (not by srun): makespan from the first task start to
# the last result (startup and MPI_Init excluded, reported separately as
# wall_s), runs/hour, busy fraction = sum of run times / (workers x makespan),
# core-seconds per run.
#
# Submit from the REPO ROOT:
#     mkdir -p results && sbatch slurm/placement_scaling.sh
# Local test (no Slurm):
#     CORES=4 TPRS="1 2" RUNS_PER_CORE=1 PARTICLES=5000 ENSEMBLE=300 COST=0 bash slurm/placement_scaling.sh
#
# Produces:
#     results/placement_scaling_<jobid>.csv        one summary row per configuration and repeat
#     results/placement_scaling_<jobid>_tasks.csv  every task (config, repeat, rank, host, start, end, run time, pf_track row)
#     results/placement_scaling_<jobid>_layouts.csv  the layouts used
#     results/placement_scaling_<jobid>.out        environment, bindings, farm summaries
#   (placement_multinode_<jobid>* for the 2-node job)
#
# Cost (julia, job 34211: 6.9 s per 1e5 run at 1 thread): each configuration
# runs ~4 x 6.9 s ~ 30 s; 18 configurations x 2 repeats ~ 20 min, + 1e6 probe
# ~3 min, + build/check ~2 min. Limit 45 min. 32 cores x ~0.42 h ~ 13 core-hours.
#
#SBATCH --job-name=pf-place-scale
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=results/placement_scaling_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/placement_common.sh
hc_modules
hc_record
pl_build

PER_NODE=${PER_NODE:-$(( ${CORES:-32} / NNODES ))}       # cores per node used
CORES=$(( PER_NODE * NNODES ))
TPRS=${TPRS:-"1 2 4 8"}
REPEATS=${REPEATS:-2}
RUNS_PER_CORE=${RUNS_PER_CORE:-4}
COST=${COST:-1}                    # 1: run the N = 1e6 cost probe (1-node job only)
COST_TPRS=${COST_TPRS:-"1 4"}
NAME=${NAME:-placement_scaling}   # placement_multinode.sh sets placement_multinode
CSV=$OUTDIR/${NAME}_${JOBID}.csv
TASKS=$OUTDIR/${NAME}_${JOBID}_tasks.csv
TMPD=$(mktemp -d "${TMPDIR:-/tmp}/placement_scaling.XXXXXX")
trap 'rm -rf "$TMPD"' EXIT

pl_check
LAYOUTS=$OUTDIR/${NAME}_${JOBID}_layouts.csv
python3 scripts/placement_layouts.py grid > "$LAYOUTS"

# configurations "<nodes>:<ranks>x<threads>"
CFGS=""
for t in $TPRS; do
    c=$t
    while [ $c -le "$CORES" ]; do
        if [ "$NNODES" = 1 ]; then
            CFGS="$CFGS 1:$(( c / t ))x$t"
        else
            [ $c -le "$PER_NODE" ] && CFGS="$CFGS 1:$(( c / t ))x$t"
            [ $c -ge $(( 2 * t )) ] && CFGS="$CFGS 2:$(( c / t ))x$t"
        fi
        c=$(( c * 2 ))
    done
done
echo "configs:     $CFGS"
echo "workload:    $RUNS_PER_CORE runs per core, $PF_ARGS --steps $STEPS, layouts $LAYOUTS"

hc_pick_launcher "$NNODES" "$NNODES" "$PER_NODE"
echo "== binding check, every configuration =="
for cfg in $CFGS; do n=${cfg%%:*}; l=${cfg#*:}; hc_check_binding "$n" "${l%x*}" "${l#*x}" || echo "WARNING: BAD binding for $cfg"; done
launch 1 1 1 "$BUILD/placement_farm" --layouts "$LAYOUTS" --seeds 1 --max-tasks 1 --steps 20 \
    --pf-args "--particles 10000 --ensemble 100" --out "$TMPD/warm.csv" >/dev/null 2>&1 || true   # warm-up

append_tasks() {  # append_tasks <config> <repeat> <farm csv>
    if [ ! -s "$TASKS" ]; then echo "config,repeat,$(head -1 "$3")" > "$TASKS"; fi
    tail -n +2 "$3" | sed "s/^/$1,$2,/" >> "$TASKS"
}

for r in $(seq "$REPEATS"); do
    echo "== repeat $r/$REPEATS =="
    for cfg in $(rotate "$r" $CFGS); do
        n=${cfg%%:*}; l=${cfg#*:}; np=${l%x*}; nt=${l#*x}
        lab="thr_t${nt}_c$(( np * nt ))_n$n"
        run_farm "$lab" "$n" "$np" "$nt" --layouts "$LAYOUTS" --seeds 1-100 \
            --tasks-per-core "$RUNS_PER_CORE" --out "$TMPD/t.csv" --summary "$CSV"
        append_tasks "$lab" "$r" "$TMPD/t.csv"
    done
done

if [ "$COST" = 1 ] && [ "$NNODES" = 1 ]; then
    echo "== cost probe: N = 1e6, 2 runs per worker =="
    for t in $COST_TPRS; do
        np=$(( CORES / t )); lab="cost1e6_t${t}_c${CORES}_n1"
        PF_ARGS="--particles 1000000 --ensemble $ENSEMBLE --resample $RESAMPLE" \
            run_farm "$lab" 1 "$np" "$t" --layouts "$LAYOUTS" --seeds 1-100 \
            --max-tasks $(( 2 * np )) --out "$TMPD/t.csv" --summary "$CSV"
        append_tasks "$lab" 1 "$TMPD/t.csv"
    done
fi

echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) configurations), $TASKS =="
