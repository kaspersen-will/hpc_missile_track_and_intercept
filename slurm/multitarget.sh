#!/bin/bash
# Capacity experiment (decision O2, option B): how many independent targets
# can be tracked within the 100 ms deadline, as a function of cores, nodes and
# how the ranks are split into groups (src/pf_track_mt.c).
#
# For every configuration (cores C, ranks-per-target R, particles per target
# N, impact phase) the job searches K_max = the largest number of targets with
# >= 99% of the frames (all targets' updates) within 100 ms over STEPS
# updates. Layout: C ranks x TPR threads (default TPR = 1, the fastest
# layout in job 43610), split into G = (C/TPR) / R groups of R ranks:
#     R = 1        many small groups: one rank (core) per target, no MPI inside
#                  a target, targets of a rank run one after another
#     R = 4, 16    intermediate
#     R = all      one group: every target distributed over all ranks, the
#                  targets one after another (today's pf_track_mpi per target)
# Search (per configuration): targets per group k, K = k * G (with identical
# groups, one more target on any group is a k + 1 group, so K_max is a
# multiple of G). k = 1 first; then the next k is predicted from the last
# passing run, k_next = floor(k * 100 ms / p99 frame time) (at least k + 1,
# at most 4k), until a run fails; then bisection between the last pass and
# the first fail. A run stops as soon as it cannot reach 99% any more
# (--max-misses floor(0.01 * STEPS)), so failing runs are short. Typically
# 3-4 runs per configuration. Every run is a CSV row; the plot script takes
# K_max = largest passing K, and the first failing K above it as the bracket.
#
# One script, two allocations (each the whole 32-core QOS, so they run one
# after the other; the second waits in QOSMaxCpuPerUserLimit):
#   1 node x 32 cores (default #SBATCH lines):
#       sbatch slurm/multitarget.sh
#     cores C = 1 2 4 8 16 32 on julia, + check_mt.sh (correctness)
#   2 nodes x 16 cores:
#       sbatch --nodes=2 --ntasks-per-node=16 slurm/multitarget.sh
#     C = 32 as 16 + 16 and C = 16 as 8 + 8 over the two nodes, and C = 16 on
#     one node of the same allocation (reference: node speed vs network).
#     Ranks are placed by block, so a group of R <= 16 ranks is node-local
#     (no inter-node traffic inside a target) and R = 32 spans both nodes.
# Both: N = 1e5 and 1e6 particles per target, impact phase aligned (as
# pf_track: all ensembles in the same frame) first, then staggered (target k
# runs its ensemble at (t + k) % 10 == 0). The whole sweep is ONE allocation;
# configurations are skipped (and logged) once BUDGET_MIN minutes are used.
#
# Local test of the script itself (no Slurm; mpirun on this machine):
#     PER_NODE=4 SIZES="20000" STEPS=40 ENSEMBLE=200 bash slurm/multitarget.sh
#     NODES=2 PER_NODE=2 SIZES="20000" STEPS=40 ENSEMBLE=200 PHASES=aligned bash slurm/multitarget.sh
#
# Produces:
#     results/multitarget_<jobid>.csv          one row per run (pf_track_mt --header);
#                                              label mt_<N>_n<nodes>_c<cores>_r<R>_<phase>
#     results/multitarget_<jobid>_targets.csv  one row per target per run (--targets-csv)
#     results/multitarget_<jobid>.out          environment, bindings, checks, search log
# Then: python3 scripts/plot_multitarget.py results/multitarget_<id1n>.csv results/multitarget_<id2n>.csv
#
# Cost (estimate from job 43610's per-update times): a passing run near
# capacity is STEPS frames of 40-95 ms (8-19 s), a failing one stops within
# ~30 frames (1-3 s), srun start ~1 s. 1 node: 13 configurations per (N,
# phase) x 2 N x 2 phases = 52 searches x ~25 s ~ 22 min + build/checks
# ~3 min. 2 nodes: 3 core counts -> 32 searches ~ 15 min. Limit 50 min,
# BUDGET_MIN 40. 32 cores x ~0.45 h ~ 15 core-hours (1 node) + ~9 (2 nodes);
# Slurm counts hardware threads, i.e. twice that.
#
#SBATCH --job-name=pf-multitarget
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --output=results/multitarget_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# Multi-node: UCX segfaults across nodes on this cluster (jobs 45287, 45288).
# Admin-tested workaround: Open MPI's ob1 PML over shared memory + TCP.
if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]; then
    export OMPI_MCA_pml=ob1
    export OMPI_MCA_btl=self,vader,tcp
fi
source slurm/hybrid_common.sh
hc_modules
hc_record
hc_build
if [ "$LOCAL" = 0 ]; then
    mpicc $CFLAGS src/pf_track_mt.c -lm -o "$BUILD/pf_track_mt"
fi

# LOCAL mode has one machine: "2 nodes" are simulated by mpirun on it.
NN=$NNODES; [ "$LOCAL" = 1 ] && NN=${NODES:-1}
if [ "$NN" -ge 2 ]; then NN=2; DEF_PER_NODE=16; else DEF_PER_NODE=32; fi
PER_NODE=${PER_NODE:-$DEF_PER_NODE}
TPR=${TPR:-1}
SIZES=${SIZES-"100000 1000000"}
PHASES=${PHASES:-"aligned staggered"}
RPT=${RPT:-"1 4 16 all"}                  # ranks per target; "all" = one group
BUDGET_MIN=${BUDGET_MIN:-40}
KCAP=${KCAP:-512}                         # never run more targets than this
MEM_CAP_GB=${MEM_CAP_GB:-36}              # ~120 B per particle per target
MAXMISS=$(awk -v s="$STEPS" 'BEGIN { print int(0.01 * s + 1e-9) }')
CSV=$OUTDIR/multitarget_${JOBID}.csv
TCSV=$OUTDIR/multitarget_${JOBID}_targets.csv

# core configurations "<nodes>:<cores>"
if [ -n "${CORE_CONFIGS:-}" ]; then CONFIGS=$CORE_CONFIGS
elif [ "$NN" = 2 ]; then CONFIGS="2:$(( 2 * PER_NODE )) 2:$PER_NODE 1:$PER_NODE"
else CONFIGS=$(for c in 1 2 4 8 16 32 64; do if [ $c -le "$PER_NODE" ]; then echo "1:$c"; fi; done | paste -sd' ' -)
fi
echo "nodes:       $NN x $PER_NODE cores   threads/rank=$TPR   $COMMON_ARGS $MPI_ARGS"
echo "configs:     $CONFIGS   (nodes:cores)"
echo "sizes:       $SIZES   phases: $PHASES   ranks/target: $RPT"
echo "deadline:    >= 99% of $STEPS frames within 100 ms (stop after $MAXMISS + 1 misses)"
echo "budget:      $BUDGET_MIN min for the whole job; KCAP=$KCAP  MEM_CAP=${MEM_CAP_GB} GB"

# ranks-per-target values for P ranks (each must divide P)
r_values() {
    local P=$1 r out=""
    for r in $RPT; do
        [ "$r" = all ] && r=$P
        if [ "$r" -le "$P" ] && [ $(( P % r )) = 0 ]; then out="$out $r"; fi
    done
    echo $out | tr ' ' '\n' | awk '!s[$0]++' | paste -sd' ' -
}

# ---- placement + correctness ------------------------------------------------------
first=${CONFIGS%% *}; fn=${first%%:*}; fc=${first#*:}
hc_pick_launcher "$fn" $(( fc / TPR )) "$TPR"
echo "== binding check, every core configuration =="
for cfg in $CONFIGS; do
    n=${cfg%%:*}; c=${cfg#*:}
    hc_check_binding "$n" $(( c / TPR )) "$TPR" || echo "WARNING: BAD binding for $cfg"
done
if [ "$NN" = 1 ]; then
    echo "== check_mt.sh, both comm modes (correctness only: unbound, oversubscribed) =="
    BIN=$BUILD MPIRUN="mpirun --oversubscribe --bind-to none" COMMS="blocking overlap" \
        scripts/check_mt.sh || echo "WARNING: check_mt.sh FAILED (see above)"
fi
echo "== warm-up (untimed) =="
launch "$fn" $(( fc / TPR )) "$TPR" "$BUILD/pf_track_mt" --particles 100000 --steps 20 \
    --targets $(( fc / TPR )) --ranks-per-target 1 >/dev/null 2>&1 || true

# ---- capacity search --------------------------------------------------------------
"$BUILD/pf_track_mt" --header > "$CSV" 2>/dev/null || launch 1 1 1 "$BUILD/pf_track_mt" --header > "$CSV"
rm -f "$TCSV"
ncol() { awk -F, -v h="$1" 'NR == 1 { for (i = 1; i <= NF; ++i) if ($i == h) print i }' "$CSV"; }
C_DF=$(ncol deadline_frac); C_SD=$(ncol steps_done); C_P99=$(ncol cycle_p99_ms)

# probe <label> <nodes> <ranks> <R> <K> <N> <phase>: one run; sets PASS (1/0) and P99
probe() {
    local label=$1 nn=$2 np=$3 R=$4 K=$5 N=$6 phase=$7 row
    row=$(launch "$nn" "$np" "$TPR" "$BUILD/pf_track_mt" --label "$label" $COMMON_ARGS $MPI_ARGS \
            --particles "$N" --targets "$K" --ranks-per-target "$R" --impact-phase "$phase" \
            --max-misses "$MAXMISS" --targets-csv "$TCSV") || true
    PASS=0; P99=0
    if [ -z "$row" ]; then echo "    K=$K: RUN FAILED"; return; fi
    echo "$row" >> "$CSV"
    read -r df sd P99 <<< "$(echo "$row" | awk -F, -v a="$C_DF" -v b="$C_SD" -v c="$C_P99" '{ print $a, $b, $c }')"
    PASS=$(awk -v df="$df" -v sd="$sd" -v s="$STEPS" 'BEGIN { print (sd == s && df >= 0.99) ? 1 : 0 }')
    printf "    K=%-4d frames %3d/%d  within %5.1f%%  p99 %8.2f ms  %s\n" \
        "$K" "$sd" "$STEPS" "$(awk -v d="$df" 'BEGIN { print 100 * d }')" "$P99" \
        "$([ "$PASS" = 1 ] && echo pass || echo FAIL)"
}

# search <nodes> <cores> <R> <N> <phase>
search() {
    local nn=$1 c=$2 R=$3 N=$4 phase=$5
    local np=$(( c / TPR )) G lo=0 hi=0 k=1 p99lo=0 nprobe=0 kmem label
    G=$(( np / R ))
    label="mt_$(hc_size "$N")_n${nn}_c${c}_r${R}_${phase}"
    kmem=$(awk -v m="$MEM_CAP_GB" -v n="$N" -v g="$G" 'BEGIN { k = int(m * 1e9 / (120 * n * g)); print (k < 1) ? 1 : k }')
    echo "  -- $label: $np ranks x $TPR threads, $G group(s) of $R rank(s)"
    while :; do
        local K=$(( k * G ))
        if [ "$K" -gt "$KCAP" ] || [ "$k" -gt "$kmem" ]; then
            echo "    K=$K exceeds KCAP=$KCAP or the memory cap: stop (K_max >= $(( lo * G )))"; hi=$k; break
        fi
        probe "$label" "$nn" "$np" "$R" "$K" "$N" "$phase"; nprobe=$(( nprobe + 1 ))
        if [ "$PASS" = 1 ]; then lo=$k; p99lo=$P99; else hi=$k; fi
        if [ "$hi" -gt 0 ]; then
            [ $(( hi - lo )) -le 1 ] && break
            k=$(( (lo + hi) / 2 ))
        else
            k=$(awk -v k="$lo" -v p="$p99lo" 'BEGIN { g = (p > 0) ? int(k * 100 / p) : 4 * k
                                                    if (g < k + 1) g = k + 1; if (g > 4 * k) g = 4 * k; print g }')
        fi
    done
    echo "  => $label: K_max = $(( lo * G )) ($lo per group x $G groups; first fail at $(( hi * G ))), $nprobe runs"
}

T_START=$SECONDS
skipped=0
for phase in $PHASES; do
    for N in $SIZES; do
        echo "== phase $phase, N = $(hc_size "$N") per target =="
        for cfg in $CONFIGS; do
            nn=${cfg%%:*}; c=${cfg#*:}; np=$(( c / TPR ))
            for R in $(r_values "$np"); do
                if [ $(( SECONDS / 60 )) -ge "$BUDGET_MIN" ]; then
                    echo "  SKIPPED (time budget): N=$N ${nn}n c=$c R=$R $phase"; skipped=$(( skipped + 1 )); continue
                fi
                search "$nn" "$c" "$R" "$N" "$phase"
            done
        done
    done
done

echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) runs, $skipped configurations skipped); search $(( (SECONDS - T_START) / 60 )) min, job $(( SECONDS / 60 )) min =="
