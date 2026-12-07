#!/bin/bash
# T6 (STREAM + per-stage bandwidth) and O6 (thread binding / NUMA) in ONE
# allocation of 32 physical cores on julia (2 x EPYC 9745, 2 NUMA domains).
#
# The QOS allows only 32 physical cores, so ONE allocation cannot hold both
# "32 cores in one domain" and "16 + 16 cores in two domains". The same
# script is therefore submitted twice, with two core distributions:
#     split      --distribution=block:cyclic  (default here) -> 16 + 16 cores
#     onesocket  --distribution=block:block                  -> 32 + 0 cores
# The script never assumes: it reads its cpuset, maps every core to its NUMA
# node (lscpu) and runs only the configurations the allocation can hold. The
# log line "allocation (cores in A + B)" and the CSV column `alloc` say what
# Slurm actually gave (other jobs on julia can make it differ).
#
# Parts, in order:
#   1. numactl --hardware / --show            -> results/numa_<job>_hardware.txt
#   2. STREAM 5.10 (third_party/stream/stream.c, fetched by
#      scripts/fetch_stream.sh; built here, -O3 -march=native -fopenmp,
#      STREAM_ARRAY_SIZE = 2^28 doubles = 2 GiB per array = 4 x the node's
#      512 MiB of L3, NTIMES 10, unmodified = "standard" result).
#      Threads 1,2,4,..,32 on ONE domain (explicit places, first touch local)
#      and 2,..,32 split evenly over BOTH domains.  -> results/stream_<job>.csv
#   3. pf_track per-stage sweep, N = 1e6, 1/2/4/8 threads (one domain), for
#      the bandwidth table (scripts/stage_bandwidth.py).
#   4. O6 binding experiment, N = 1e6 and 1e7, 3 repeats, configurations
#      interleaved and rotated per repeat:
#        close32 / spread32  OMP_PLACES=cores, 32 threads (identical thread
#                            sets: a control for the close/spread switch)
#        close16 / spread16  OMP_PLACES=cores, 16 of the 32 cores
#        one16               explicit places: 16 cores of domain A
#        split16             explicit places: 8 cores of A + 8 of B (split alloc only)
#      Each configuration's thread->CPU placement is measured once with
#      OMP_DISPLAY_AFFINITY (raw lines in results/numa_<job>_affinity.txt) and
#      its threads per domain ("16/0", "8/8") go into the CSV.
#      32 threads in one domain vs split = close32 of the onesocket job vs
#      close32 of the split job.
#
# Submit from the REPO ROOT (on the login node, which has internet):
#     bash scripts/fetch_stream.sh                  # once: STREAM source + checksum
#     mkdir -p results
#     sbatch slurm/numa_stream.sh                                   # split 16+16
#     sbatch --distribution=block:block slurm/numa_stream.sh        # one socket 32+0
# Local test (no Slurm, fake topology, tiny sizes):
#     STREAM_N=2000000 SIZES="20000" SWEEP_N=20000 STEPS=40 REPEATS=1 bash slurm/numa_stream.sh
#
# Produces (per job):
#     results/numa_<job>.out             environment, topology, STREAM output, run summaries
#     results/numa_<job>.csv             job,alloc,config,proc_bind,places,threads_A_B + pf_track columns
#     results/numa_<job>_affinity.txt    OMP_DISPLAY_AFFINITY of every configuration
#     results/numa_<job>_hardware.txt    numactl --hardware, numactl --show, lscpu
#     results/stream_<job>.csv           job,alloc,layout,threads,threads_A_B,kernel,best_MBps,avg_s,min_s,max_s,validated
#
# Cost (32 cores): STREAM ~3 min, sweep ~1.6 min, O6 ~9.5 min (split; ~8 one
# socket) -> ~15 min; limit 30 min. ~8 core-hours (16 as Slurm counts threads).
#
#SBATCH --job-name=pf-numa-stream
#SBATCH --partition=cpu
#SBATCH --nodelist=julia
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --distribution=block:cyclic
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=results/numa_%j.out
# --ntasks=32 x 1 core (not 1 x 32) is how job 43609 asked and got 16 + 16 cores
# on julia; the batch script itself runs on all 32 allocated cores.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/omp_common.sh
oc_modules
oc_record
oc_build_pf_track
oc_topology

REPEATS=${REPEATS:-3}
STEPS=${STEPS:-200}; ENSEMBLE=${ENSEMBLE:-2000}; SEED=${SEED:-12345}
ARGS="--steps $STEPS --ensemble $ENSEMBLE --seed $SEED --resample parallel"
SIZES=${SIZES:-"1000000 10000000"}
SWEEP_N=${SWEEP_N:-1000000}; SWEEP_THREADS=${SWEEP_THREADS:-"1 2 4 8"}
NA=${#CORES_A[@]}; NB=${#CORES_B[@]}
TMAX=$(( NA + NB )); [ "$TMAX" -gt 32 ] && TMAX=32
THALF=$(( TMAX / 2 ))

# ---- 1. hardware record ----------------------------------------------------------
HW=$OUTDIR/numa_${JOBID}_hardware.txt
{ echo "# numactl --hardware"; numactl --hardware 2>&1 || echo "numactl not available"
  echo; echo "# numactl --show"; numactl --show 2>&1 || true
  echo; echo "# lscpu"; lscpu 2>&1 || true
  echo; echo "# allocation: domain A = node $DOM_A (${CORES_A[*]:-}), domain B = node $DOM_B (${CORES_B[*]:-})"
} > "$HW"
echo "== numactl --hardware =="; sed -n '2,/^$/p' "$HW" | sed 's/^/  /'

# ---- 2. STREAM -------------------------------------------------------------------
SRC=third_party/stream/stream.c
STREAM_N=${STREAM_N:-268435456}            # 2^28 doubles = 2 GiB per array, 6 GiB total
SCSV=$OUTDIR/stream_${JOBID}.csv
echo "job,alloc,layout,threads,threads_A_B,kernel,best_MBps,avg_s,min_s,max_s,validated" > "$SCSV"
if [ ! -r "$SRC" ]; then
    echo "STREAM source missing; trying to fetch it from this node"
    bash scripts/fetch_stream.sh || true
fi
if [ -r "$SRC" ]; then
    echo "== STREAM =="
    echo "source:      $SRC  sha256 $( (sha256sum "$SRC" 2>/dev/null || shasum -a 256 "$SRC") | cut -c1-64)  $(grep -o 'stream.c,v [0-9.]*' "$SRC" | head -1)"
    if [ "$LOCAL" = 1 ]; then
        SFLAGS="-O3 -std=gnu11"
        [ "$(uname -s)" = Darwin ] && SOMP="-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp" || SOMP="-fopenmp"
        SCC=${CC:-cc}
    else
        # -mcmodel=medium: static arrays > 2 GiB
        SFLAGS="-O3 -march=native -mcmodel=medium"; SOMP="-fopenmp"; SCC=gcc
    fi
    mkdir -p "$BUILD"
    $SCC $SFLAGS -DSTREAM_ARRAY_SIZE=$STREAM_N -DNTIMES=10 "$SRC" $SOMP -o "$BUILD/stream"
    echo "build:       $SCC $SFLAGS -DSTREAM_ARRAY_SIZE=$STREAM_N -DNTIMES=10 $SOMP"
    echo "array:       $STREAM_N doubles = $(( STREAM_N * 8 / 1048576 )) MiB per array, 3 arrays; OMP_PROC_BIND=close, explicit OMP_PLACES (one place per core)"
    stream_run() {  # stream_run <layout> <kA> <kB>
        local layout=$1 ka=$2 kb=$3 t=$(( $2 + $3 )) pl out
        pl=$(oc_places "$ka" "$kb") || { echo "  skip STREAM $layout $t threads: allocation has $ALLOC cores"; return 0; }
        out=$(OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES="$pl" "$BUILD/stream" 2>&1) || true
        printf '%s\n' "$out" | sed "s/^/  [$layout $t] /" | grep -E 'Copy|Scale|Add|Triad|Validat|Number of Threads counted|Memory per array'
        printf '%s\n' "$out" | awk -v pre="$JOBID,$ALLOC,$layout,$t,$ka/$kb" '
            /Solution Validates/ { ok = "yes" }
            /^(Copy|Scale|Add|Triad):/ { k = $1; sub(":", "", k); line[++n] = k "," $2 "," $3 "," $4 "," $5 }
            END { for (i = 1; i <= n; ++i) print pre "," line[i] "," (ok ? ok : "no") }' >> "$SCSV"
    }
    for t in 1 2 4 8 16 32; do
        if [ "$t" -le "$NA" ]; then stream_run one "$t" 0; fi
    done
    for t in 2 4 8 16 32; do
        if [ $(( t / 2 )) -le "$NA" ] && [ $(( t / 2 )) -le "$NB" ]; then stream_run both $(( t / 2 )) $(( t / 2 )); fi
    done
else
    echo "WARNING: no STREAM source ($SRC); run scripts/fetch_stream.sh on the login node. STREAM skipped."
fi

# ---- O6 configurations --------------------------------------------------------------
# name threads proc_bind places
CONFIGS=()
CONFIGS+=("close$TMAX $TMAX close cores" "spread$TMAX $TMAX spread cores")
CONFIGS+=("close$THALF $THALF close cores" "spread$THALF $THALF spread cores")
if PL=$(oc_places "$THALF" 0); then CONFIGS+=("one$THALF $THALF close $PL"); fi
if PL=$(oc_places $(( THALF / 2 )) $(( THALF / 2 ))); then CONFIGS+=("split$THALF $THALF close $PL"); fi

AFF=$OUTDIR/numa_${JOBID}_affinity.txt
: > "$AFF"
AB=()   # measured threads on A/B, same index as CONFIGS (bash 3 has no assoc. arrays)
echo "== thread placement per configuration (OMP_DISPLAY_AFFINITY -> $AFF) =="
for i in "${!CONFIGS[@]}"; do
    read -r name nt bind places <<< "${CONFIGS[$i]}"
    echo "# config $name threads=$nt OMP_PROC_BIND=$bind OMP_PLACES=$places" >> "$AFF"
    AB[$i]=$(oc_measure_affinity "$nt" "$bind" "$places" "$BUILD/pf_track" --particles 20000 --steps 2)
    printf '  %-9s %2d threads  %-6s  threads on A/B = %s\n' "$name" "$nt" "$bind" "${AB[$i]}"
done

CSV=$OUTDIR/numa_${JOBID}.csv
echo "job,alloc,config,proc_bind,places,threads_A_B,$("$BUILD/pf_track" --header)" > "$CSV"
run_cfg() {  # run_cfg <name> <threads> <bind> <places> <ab> <pf_track args...>
    local name=$1 nt=$2 bind=$3 places=$4 ab=$5; shift 5
    local kind=cores; [ "$places" = cores ] || kind=explicit
    OMP_NUM_THREADS=$nt OMP_PROC_BIND=$bind OMP_PLACES=$places "$BUILD/pf_track" "$@" \
        | sed "s#^#$JOBID,$ALLOC,$name,$bind,$kind,$ab,#" >> "$CSV" || echo "RUN FAILED: $name $*"
}

# ---- 3. per-stage sweep for the bandwidth table (one domain, close) ----------------------
echo "== stage sweep N=$SWEEP_N threads: $SWEEP_THREADS =="
for t in $SWEEP_THREADS; do
    [ "$t" -le "$TMAX" ] || continue
    pl=$(oc_places "$t" 0) || pl=cores
    ab=$(oc_measure_affinity "$t" close "$pl" "$BUILD/pf_track" --particles 20000 --steps 2)
    # libgomp prints no affinity for a 1-thread team: fall back to the explicit places
    if [ "$ab" = unknown ] && [ "$pl" != cores ]; then ab="$t/0"; fi
    run_cfg "sweep$t" "$t" close "$pl" "$ab" --label "sweep_$(oc_size "$SWEEP_N")" --particles "$SWEEP_N" $ARGS
done

# ---- 4. O6 binding experiment ---------------------------------------------------------
# warm-up (untimed)
OMP_NUM_THREADS=$TMAX "$BUILD/pf_track" --particles 100000 --steps 20 >/dev/null 2>&1 || true
NAMES=(); for c in "${CONFIGS[@]}"; do NAMES+=("${c%% *}"); done
echo "== O6: configs ${NAMES[*]}  sizes $SIZES  repeats $REPEATS =="
for r in $(seq "$REPEATS"); do
    echo "== repeat $r/$REPEATS =="
    for N in $SIZES; do
        for i in $(rotate "$r" $(seq 0 $(( ${#CONFIGS[@]} - 1 )))); do
            read -r name nt bind places <<< "${CONFIGS[$i]}"
            run_cfg "$name" "$nt" "$bind" "$places" "${AB[$i]}" \
                --label "bind_$(oc_size "$N")" --particles "$N" $ARGS
        done
    done
done

rm -f "$TOPO_FILE"
echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) runs), $SCSV ($(( $(wc -l < "$SCSV") - 1 )) kernel rows) =="
