#!/bin/bash
# GPU experiment (CUDA): correctness, break-even sweep, transfer share,
# FP32 vs FP64, Nsight Systems profile, nvidia-smi sampling.
#
# Submit from the REPO ROOT, once per GPU node:
#     mkdir -p results
#     sbatch --nodelist=haskell slurm/gpu_cuda.sh     # RTX 6000 Ada, sm_89
#     sbatch --nodelist=julia   slurm/gpu_cuda.sh     # Blackwell, sm_120
#
# Knobs (environment, all optional):
#     SIZES="10000 30000 ... 10000000"   particle counts of the sweep
#     STEP_SIZES="100000 1000000 10000000"  sizes also run with --transfer step
#     REPEATS=3                          repeats per configuration (median in plots)
#     FP32=1                             also sweep the FP32 build
#     NSYS_N=1000000                     particles for the nsys run
#     NSYS_STEP=0                        1 = second nsys run with --transfer step
#     CUDA_ARCH=native                   or e.g. "89;120" for a fat binary
#
# Produces (TAG = <node>_<jobid>):
#     results/gpu_cuda_<jobid>.out          log: environment, correctness, nsys stats
#     results/gpu_cuda_check_<TAG>.csv      end-to-end CPU vs GPU rows (correctness)
#     results/gpu_cuda_<TAG>.csv            sweep, one row per run (pf_track_cuda --header)
#     results/gpu_cuda_smi_<TAG>.csv        nvidia-smi samples every 100 ms during the sweep
#     results/gpu_cuda_runs_<TAG>.log       start time of every run (to align with the samples)
#     results/nsys_gpu_cuda_<TAG>.nsys-rep  timeline (git-ignored: copy it off by hand)
#
#SBATCH --job-name=pf-gpu-cuda
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=results/gpu_cuda_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load nvhpc/25.7

JOB=${SLURM_JOB_ID}
NODE=$(hostname -s)
TAG=${NODE}_${JOB}
CPUS=${SLURM_CPUS_PER_TASK:-8}
SIZES=${SIZES:-"10000 30000 100000 300000 1000000 3000000 10000000"}
STEP_SIZES=${STEP_SIZES:-"100000 1000000 10000000"}
REPEATS=${REPEATS:-3}
FP32=${FP32:-1}
NSYS_N=${NSYS_N:-1000000}
NSYS_STEP=${NSYS_STEP:-0}
CUDA_ARCH=${CUDA_ARCH:-native}
STEPS=200; ENSEMBLE=2000; SEED=12345
COMMON="--steps $STEPS --ensemble $ENSEMBLE"

echo "== Reproducibility record =="
echo "date:        $(date -Is)"
echo "node:        $NODE"
echo "job:         $JOB  cpus-per-task=$CPUS  gres=${SLURM_JOB_GRES:-${SLURM_GPUS:-gpu:1}}  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "git commit:  $(git rev-parse --short HEAD 2>/dev/null || echo n/a)  $(git status --porcelain --untracked-files=no | wc -l) uncommitted file(s)"
echo "nvcc:        $(nvcc --version | tail -1)"
echo "host cc:     $(gcc --version | head -1)"
echo "nsys:        $(nsys --version 2>/dev/null || echo n/a)"
module list 2>&1 | sed 's/^/  /'
lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node\(s\)' | sed 's/^/  /'
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.max,pcie.link.width.max \
           --format=csv 2>/dev/null \
  || nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
nvidia-smi --query-gpu=persistence_mode,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu --format=csv 2>/dev/null || true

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
CFLAGS="-O3 -march=native -fopenmp -std=c11 -Wall"
echo "NVFLAGS:     $NVFLAGS"
echo "CFLAGS:      $CFLAGS   (binaries in $BUILD/)"
build_cuda() {   # build_cuda <out> <extra flags>; falls back to a module GCC as host compiler
    local out=$1; shift
    if nvcc $NVFLAGS "$@" src/pf_track_cuda.cu -o "$out"; then return 0; fi
    echo "WARNING: nvcc failed with the default host compiler ($(gcc -dumpversion)); retrying with GCC/12.3.0"
    ( module load GCC/12.3.0 && nvcc $NVFLAGS -ccbin "$(command -v g++)" "$@" src/pf_track_cuda.cu -o "$out" )
}
time build_cuda "$BUILD/pf_track_cuda"
if [ "$FP32" = 1 ]; then build_cuda "$BUILD/pf_track_cuda_fp32" -DPF_FP32; fi
gcc $CFLAGS src/pf_track.c     -lm -o "$BUILD/pf_track"
gcc $CFLAGS src/pf_track_ref.c -lm -o "$BUILD/pf_track_ref"
gcc $CFLAGS -DPF_FP32 src/pf_track_ref.c -lm -o "$BUILD/pf_track_ref_fp32"

PY=$(command -v python3 || true)
[ -n "$PY" ] || echo "WARNING: no python3 on PATH; the end-to-end table is skipped (rows are still written)"

# ---- 1. correctness, before any timing ---------------------------------------
echo
echo "== 1a. CPU side: shared code reproduces pf_track =="
scripts/check_ref.sh "$BUILD"

echo
echo "== 1b. GPU vs CPU back end, every stage, same inputs (FP64) =="
"$BUILD/pf_track_cuda" --particles 100000 --selftest 60 $COMMON \
  || { echo "FP64 SELFTEST FAILED: stopping before the timings"; exit 1; }
if [ "$FP32" = 1 ]; then
    echo "== 1c. same, FP32 build (CPU float vs GPU float) =="
    "$BUILD/pf_track_cuda_fp32" --particles 100000 --selftest 60 $COMMON \
      || echo "WARNING: FP32 selftest outside its (guessed) tolerances; see table"
fi

echo
echo "== 1d. end to end: pf_track ($CPUS threads) vs pf_track_cuda, same seed =="
CHK=results/gpu_cuda_check_${TAG}.csv
"$BUILD/pf_track_cuda" --header > "$CHK"
PAD=",pf_track,cpu,fp64,,,,,,,,,,"           # pf_track rows have no back-end columns
for cfg in "100000 12345" "100000 1" "100000 2" "1000000 12345"; do
    set -- $cfg
    OMP_NUM_THREADS=$CPUS OMP_PROC_BIND=close OMP_PLACES=cores \
        "$BUILD/pf_track" --label check_cpu --particles $1 --seed $2 $COMMON 2>/dev/null | sed "s/\$/$PAD/" >> "$CHK"
    "$BUILD/pf_track_cuda" --label check_cuda --particles $1 --seed $2 $COMMON >> "$CHK"
    if [ "$FP32" = 1 ]; then
        "$BUILD/pf_track_cuda_fp32" --label check_cuda_fp32 --particles $1 --seed $2 $COMMON >> "$CHK"
    fi
done
if [ -n "$PY" ]; then
    # Only the FP64 rows gate the job; FP32 rows are reported (precision experiment).
    "$PY" scripts/check_gpu.py --gate fp64 "$CHK" \
      || { echo "FP64 END-TO-END CHECK FAILED: stopping before the timings"; exit 1; }
fi

# ---- 2. sweep: time vs N, GPU (resident / per-step copies, FP64 / FP32) ------
echo
echo "== 2. sweep: N = $SIZES, $REPEATS repeats =="
CSV=results/gpu_cuda_${TAG}.csv
RUNS=results/gpu_cuda_runs_${TAG}.log
SMI=results/gpu_cuda_smi_${TAG}.csv
"$BUILD/pf_track_cuda" --header > "$CSV"
: > "$RUNS"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu \
           --format=csv -lms 100 > "$SMI" &
SMIPID=$!
trap 'kill $SMIPID 2>/dev/null || true' EXIT

run() {   # run <binary> <label> <N> <extra args...>
    local bin=$1 label=$2 n=$3; shift 3
    echo "$(date +%s.%N) $label $n $*" >> "$RUNS"
    "$bin" --label "$label" --particles "$n" --seed $SEED $COMMON "$@" >> "$CSV" \
        || echo "RUN FAILED: $label N=$n $*"
}
for r in $(seq "$REPEATS"); do
    for n in $SIZES; do
        run "$BUILD/pf_track_cuda" gpu_fp64_resident "$n"
        if [ "$FP32" = 1 ]; then run "$BUILD/pf_track_cuda_fp32" gpu_fp32_resident "$n"; fi
        case " $STEP_SIZES " in *" $n "*) run "$BUILD/pf_track_cuda" gpu_fp64_step "$n" --transfer step ;; esac
    done
done
kill $SMIPID 2>/dev/null || true
wait $SMIPID 2>/dev/null || true
echo "== sweep done: $CSV ($(($(wc -l < "$CSV") - 1)) runs), $(($(wc -l < "$SMI") - 1)) nvidia-smi samples =="

# ---- 3. Nsight Systems: one profiled run --------------------------------------
echo
echo "== 3. nsys profile --stats=true, N=$NSYS_N, transfer resident =="
nsys profile --stats=true --force-overwrite=true -o "results/nsys_gpu_cuda_${TAG}" \
    "$BUILD/pf_track_cuda" --label nsys --particles "$NSYS_N" --seed $SEED $COMMON
if [ "$NSYS_STEP" = 1 ]; then
    echo "== 3b. nsys, transfer step (naive port) =="
    nsys profile --stats=true --force-overwrite=true -o "results/nsys_gpu_cuda_step_${TAG}" \
        "$BUILD/pf_track_cuda" --label nsys_step --particles "$NSYS_N" --seed $SEED $COMMON --transfer step
fi

echo
echo "== done: $CSV =="
echo "plot:  module load matplotlib/3.7.2-gfbf-2023a && python3 scripts/plot_gpu.py $CSV"
