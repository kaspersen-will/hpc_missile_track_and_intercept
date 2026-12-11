#!/bin/bash
# Resampling CDF + systematic selection on the GPU: CUB (as in pf_track_cuda)
# vs hand-written scans (port of the OpenACC 3-level scheme; standard
# reduce-then-scan) vs Thrust. FP64, N = 1e4 ... 1e8, cudaEvent timing,
# every variant checked against a CPU reference before its row is written.
# Source and variant details: src/bench/scan_bench.cu.
#
# Submit from the REPO ROOT, once per GPU node:
#     mkdir -p results
#     sbatch --nodelist=haskell slurm/scan_bench.sh     # RTX 6000 Ada, sm_89
#     sbatch --nodelist=julia   slurm/scan_bench.sh     # Blackwell, sm_120
# Local dry run (no Slurm, needs nvcc + a GPU): bash slurm/scan_bench.sh
#
# Knobs (environment, all optional):
#     SIZES="1e4 3e4 1e5 3e5 1e6 3e6 1e7 3e7 1e8"
#     REPS=20  WARMUP=3  ZERO_FRAC=0.01
#     VARIANTS="cub,cub_walk,acc3,blocked,thrust"
#     NSYS_N=1e7                          size of the nsys run (empty: no nsys)
#     CUDA_ARCH=native                    or e.g. "89;120" for a fat binary
#
# Produces (TAG = <node>_<jobid>):
#     results/scan_bench_<jobid>.out          log: environment, per-variant lines
#     results/scan_bench_<TAG>.csv            one row per (variant, N)
#     results/nsys_scan_bench_<TAG>.nsys-rep  timeline (git-ignored)
#
#SBATCH --job-name=pf-scan-bench
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=results/scan_bench_%j.out

set -euo pipefail
if [ -n "${SLURM_JOB_ID:-}" ]; then
    cd "$SLURM_SUBMIT_DIR"
    module purge
    module load nvhpc/25.7
    JOB=$SLURM_JOB_ID
    OUT=results
else
    cd "$(dirname "$0")/.."
    JOB=local-$(date +%Y%m%d-%H%M%S)
    OUT=results/local_test
    mkdir -p "$OUT"
fi
NODE=$(hostname -s)
TAG=${NODE}_${JOB}
SIZES=${SIZES:-"1e4 3e4 1e5 3e5 1e6 3e6 1e7 3e7 1e8"}
REPS=${REPS:-20}
WARMUP=${WARMUP:-3}
ZERO_FRAC=${ZERO_FRAC:-0.01}
VARIANTS=${VARIANTS:-"cub,cub_walk,acc3,blocked,thrust"}
NSYS_N=${NSYS_N-1e7}
CUDA_ARCH=${CUDA_ARCH:-native}

echo "== Reproducibility record (scan micro-benchmark) =="
echo "date:        $(date -Is)"
echo "node:        $NODE"
echo "job:         $JOB  cpus-per-task=${SLURM_CPUS_PER_TASK:-n/a}  gres=${SLURM_JOB_GRES:-${SLURM_GPUS:-gpu:1}}  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "git commit:  $(git rev-parse --short HEAD 2>/dev/null || echo n/a)  $(git status --porcelain --untracked-files=no | wc -l) uncommitted file(s)"
echo "nvcc:        $(nvcc --version | tail -1)"
echo "host cc:     $(gcc --version | head -1)"
echo "nsys:        $(nsys --version 2>/dev/null || echo n/a)"
type module >/dev/null 2>&1 && module list 2>&1 | sed 's/^/  /'
lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node\(s\)' | sed 's/^/  /'
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.max,pcie.link.width.max \
           --format=csv 2>/dev/null \
  || nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
nvidia-smi --query-gpu=persistence_mode,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu --format=csv 2>/dev/null || true

# ---- build (on the GPU node) ---------------------------------------------------
BUILD=build/job_$JOB
mkdir -p "$BUILD"
if [ "$CUDA_ARCH" = native ]; then
    ARCHF="-arch=native"
else
    ARCHF=""; IFS=';' read -ra AS <<< "$CUDA_ARCH"
    for a in "${AS[@]}"; do ARCHF="$ARCHF -gencode arch=compute_$a,code=sm_$a"; done
fi
NVFLAGS="-O3 -std=c++17 $ARCHF -Xcompiler -O3"
echo "NVFLAGS:     $NVFLAGS   (binary in $BUILD/)"
BIN=$BUILD/scan_bench
if ! nvcc $NVFLAGS src/bench/scan_bench.cu -o "$BIN"; then
    echo "WARNING: nvcc failed with the default host compiler ($(gcc -dumpversion)); retrying with GCC/12.3.0"
    ( module load GCC/12.3.0 && nvcc $NVFLAGS -ccbin "$(command -v g++)" src/bench/scan_bench.cu -o "$BIN" )
fi

# ---- 1. benchmark + correctness (the binary exits 1 if any variant fails) ------
echo
echo "== 1. scan + select: $VARIANTS, N = $SIZES, $REPS reps (+$WARMUP warm-up), zero_frac=$ZERO_FRAC =="
CSV=$OUT/scan_bench_${TAG}.csv
"$BIN" --header > "$CSV"
set +e
"$BIN" --sizes "$SIZES" --reps "$REPS" --warmup "$WARMUP" --zero-frac "$ZERO_FRAC" \
    --variants "$VARIANTS" >> "$CSV"
RC=$?
set -e
[ $RC -eq 0 ] || echo "SCAN_BENCH CORRECTNESS FAILURE (rc=$RC): see the FAIL rows in $CSV"

# ---- 2. nsys: kernel names and device times per variant at one N ----------------
if [ -n "$NSYS_N" ] && command -v nsys >/dev/null; then
    echo
    echo "== 2. nsys profile --stats=true, N=$NSYS_N, 5 reps =="
    nsys profile --stats=true --force-overwrite=true --trace=cuda,osrt \
        -o "$OUT/nsys_scan_bench_${TAG}" \
        "$BIN" --sizes "$NSYS_N" --reps 5 --warmup 1 --zero-frac "$ZERO_FRAC" \
        --variants "$VARIANTS" > /dev/null || echo "WARNING: nsys run failed"
fi

echo
echo "== done: $CSV ($(($(wc -l < "$CSV") - 1)) rows) =="
echo "plot:  module load matplotlib/3.7.2-gfbf-2023a && python3 scripts/plot_scan_bench.py $CSV [other node's CSV]"
exit $RC
