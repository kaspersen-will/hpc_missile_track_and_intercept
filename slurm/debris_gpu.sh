#!/bin/bash
# T5 debris footprint stage on the GPU (src/pf_track_cuda_debris.cu):
# correctness gates, then cost vs fragments K and members M_d (up to ~4M
# fragments per evaluation), FP64 and FP32, against the 100 ms deadline.
# The CPU side of the comparison is slurm/debris_cpu.sh (32 cores, same
# fixed parameters, labels and zones).
#
# Submit from the REPO ROOT, once per GPU node:
#     mkdir -p results
#     sbatch --nodelist=haskell slurm/debris_gpu.sh     # RTX 6000 Ada, sm_89
#     sbatch --nodelist=julia   slurm/debris_gpu.sh     # Blackwell, sm_120
# Then (login node), with the CPU job's CSV:
#     module load matplotlib/3.7.2-gfbf-2023a
#     python3 scripts/plot_debris.py --cpu results/debris_cpu_<job>.csv \
#         --off results/debris_cpu_off_<job>.csv --map results/debris_map_<job>.csv \
#         --gpu results/debris_gpu_haskell_<job>.csv results/debris_gpu_julia_<job>.csv \
#         --out results/debris > results/debris_table.md
# Local dry run (no SLURM_JOB_ID): small sizes into results/local_test/; if
# there is no nvcc the CPU binary stands in for the GPU one, which exercises
# the script, the CSV and the plots, not the GPU.
#
# Knobs (environment): REPEATS=3, FP32=1, K_LIST, M_LIST, BIG (K:M pairs),
#     CUDA_ARCH=native (or e.g. "89;120")
#
# Produces (TAG = <node>_<jobid>):
#     results/debris_gpu_<jobid>.out        log: environment, gates, per-run summaries
#     results/debris_gpu_<TAG>.csv          one row per run (labels k_, m_, big_, *_fp32)
#
#SBATCH --job-name=pf-debris-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=results/debris_gpu_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

LOCAL=0; [ -n "${SLURM_JOB_ID:-}" ] || LOCAL=1
JOB=${SLURM_JOB_ID:-local$(date +%Y%m%d%H%M%S)}
NODE=$(hostname -s)
TAG=${NODE}_${JOB}
if [ "$LOCAL" = 1 ]; then OUTDIR=results/local_test; else OUTDIR=results; fi
mkdir -p "$OUTDIR"
if [ "$LOCAL" = 0 ]; then
    module purge
    module load nvhpc/25.7
fi
CPUS=${SLURM_CPUS_PER_TASK:-8}
REPEATS=${REPEATS:-3}
FP32=${FP32:-1}
CUDA_ARCH=${CUDA_ARCH:-native}
if [ "$LOCAL" = 1 ]; then
    N=${N:-20000}; STEPS=${STEPS:-60}; REPEATS=${REPEATS_LOCAL:-1}
    K_LIST=${K_LIST:-"1 4 16"}; M_LIST=${M_LIST:-"500 2000"}; BIG=${BIG:-"8:4000"}
else
    N=${N:-100000}; STEPS=${STEPS:-200}
    K_LIST=${K_LIST:-"1 2 4 8 16 32 64 128 256 512 1024"}
    M_LIST=${M_LIST:-"250 500 1000 2000 4000 8000 16000 32000 64000"}
    BIG=${BIG:-"64:16000 64:64000 256:16000"}          # K:M_d, ~1M - 4M fragments
fi
ENSEMBLE=2000; SEED=12345; K0=32; M0=2000
ZONES=${ZONES:-"35000,700,1000 30000,1000,2000 25000,0,2000"}
ZARGS=""; for z in $ZONES; do ZARGS="$ZARGS --zone $z"; done

echo "== Reproducibility record (debris, GPU) =="
echo "date:        $(date -Is 2>/dev/null || date)"
echo "node:        $NODE"
echo "job:         $JOB  cpus-per-task=$CPUS  gres=${SLURM_JOB_GRES:-${SLURM_GPUS:-gpu:1}}  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "git commit:  $(git rev-parse --short HEAD 2>/dev/null || echo n/a)  $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ') uncommitted file(s)"
echo "nvcc:        $(nvcc --version 2>/dev/null | tail -1 || echo n/a)"
echo "host cc:     $( (gcc --version 2>/dev/null || cc --version) | head -1)"
if [ "$LOCAL" = 0 ]; then
    module list 2>&1 | sed 's/^/  /'
    lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node\(s\)' | sed 's/^/  /'
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit \
               --format=csv 2>/dev/null \
      || nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
fi
echo "fixed:       N=$N steps=$STEPS ensemble=$ENSEMBLE seed=$SEED repeats=$REPEATS zones: $ZONES"

# ---- build (inside the job, on the GPU node) ---------------------------------
BUILD=build/job_$JOB
mkdir -p "$BUILD"
if [ "$CUDA_ARCH" = native ]; then
    ARCHF="-arch=native"
else
    ARCHF=""; IFS=';' read -ra AS <<< "$CUDA_ARCH"
    for a in "${AS[@]}"; do ARCHF="$ARCHF -gencode arch=compute_$a,code=sm_$a"; done
fi
NVFLAGS="-O3 -std=c++17 $ARCHF -Xcompiler -O3"
build_cuda() {   # build_cuda <out> <extra flags>; falls back to a module GCC as host compiler
    local out=$1; shift
    if nvcc $NVFLAGS "$@" src/pf_track_cuda_debris.cu -o "$out"; then return 0; fi
    echo "WARNING: nvcc failed with the default host compiler ($(gcc -dumpversion)); retrying with GCC/12.3.0"
    ( module load GCC/12.3.0 && nvcc $NVFLAGS -ccbin "$(command -v g++)" "$@" src/pf_track_cuda_debris.cu -o "$out" )
}
BIN=$BUILD/pf_track_cuda_debris
BIN32=$BUILD/pf_track_cuda_debris_fp32
echo
echo "== 0. CPU reference binaries + debris checks (gcc; nvhpc exports CC=nvc) =="
CC=gcc scripts/check_debris.sh "$BUILD" || { echo "CHECK_DEBRIS FAILED: stopping"; exit 1; }
if command -v nvcc >/dev/null 2>&1; then
    echo "NVFLAGS:     $NVFLAGS   (binaries in $BUILD/)"
    time build_cuda "$BIN"
    if [ "$FP32" = 1 ]; then build_cuda "$BIN32" -DPF_FP32; fi
    STANDIN=0
else
    [ "$LOCAL" = 1 ] || { echo "no nvcc on a GPU node: stopping"; exit 1; }
    echo "LOCAL DRY RUN: no nvcc, the CPU binary stands in for $BIN (pipeline test only)"
    BIN=$BUILD/pf_track_ref; BIN32=$BUILD/pf_track_ref_fp32
    STANDIN=1
fi

# ---- 1. correctness, before any timing ---------------------------------------
echo
echo "== 1a. GPU vs CPU back end, every stage incl. debris, same inputs (FP64) =="
"$BIN" --particles 100000 --steps $STEPS --ensemble $ENSEMBLE --selftest 40 --fragments 16 $ZARGS \
  || { echo "FP64 SELFTEST FAILED: stopping before the timings"; exit 1; }
if [ "$FP32" = 1 ]; then
    echo "== 1b. same, FP32 build =="
    "$BIN32" --particles 100000 --steps $STEPS --ensemble $ENSEMBLE --selftest 40 --fragments 16 $ZARGS \
      || echo "WARNING: FP32 selftest outside its tolerances; see table"
fi
echo "== 1c. stage off: same tracker rows as pf_track_cuda would give (CPU vs GPU, seed $SEED) =="
for b in "$BUILD/pf_track_ref" "$BIN"; do
    OMP_NUM_THREADS=$CPUS "$b" --label check --particles 100000 --steps $STEPS --ensemble $ENSEMBLE \
        --seed $SEED 2>/dev/null | cut -d, -f14,18-21,23-25
done

# ---- 2. sweeps -----------------------------------------------------------------
CSV=$OUTDIR/debris_gpu_${TAG}.csv
"$BIN" --fragments 1 --header > "$CSV"
FAILED=0
COMMON="--particles $N --steps $STEPS --ensemble $ENSEMBLE --seed $SEED"
run() {   # run <binary> <label> <args...>
    local bin=$1 label=$2 rc=0; shift 2
    OMP_NUM_THREADS=$CPUS "$bin" --label "$label" $COMMON "$@" >> "$CSV" || rc=$?
    if [ "$rc" != 0 ]; then echo "RUN FAILED: $label exit=$rc $*"; FAILED=$(( FAILED + 1 )); fi
}
deb() { echo "--fragments $1 --debris-members $2 $ZARGS"; }
echo
echo "== 2. sweeps: K [$K_LIST] (M_d=$M0), M_d [$M_LIST] (K=$K0), big [$BIG], $REPEATS repeats =="
for r in $(seq "$REPEATS"); do
    echo "-- repeat $r --"
    for k in $K_LIST; do
        run "$BIN" "k_$k" $(deb "$k" $M0)
        if [ "$FP32" = 1 ]; then run "$BIN32" "k_${k}_fp32" $(deb "$k" $M0); fi
    done
    for m in $M_LIST; do
        run "$BIN" "m_$m" $(deb $K0 "$m")
        if [ "$FP32" = 1 ]; then run "$BIN32" "m_${m}_fp32" $(deb $K0 "$m"); fi
    done
    for km in $BIG; do
        k=${km%%:*}; m=${km#*:}
        run "$BIN" "big_${k}_$m" $(deb "$k" "$m")
        if [ "$FP32" = 1 ]; then run "$BIN32" "big_${k}_${m}_fp32" $(deb "$k" "$m"); fi
    done
done

echo
echo "== done: $CSV ($(( $(wc -l < "$CSV") - 1 )) runs, $FAILED failed)$([ "$STANDIN" = 1 ] && echo ', CPU STAND-IN (dry run)') =="
echo "plot:  module load matplotlib/3.7.2-gfbf-2023a && python3 scripts/plot_debris.py --cpu results/debris_cpu_<job>.csv --gpu $CSV --out results/debris"
