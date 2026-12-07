#!/bin/bash
# GPU experiment, OpenACC back end (src/pf_track_acc.c). Same job as the CUDA
# one: this file only sets the Slurm header and MODEL=acc, then runs
# slurm/gpu_cuda.sh, so build / correctness gates / sweep / nsys / nvidia-smi
# are one piece of code for both programming models.
#
# Submit from the REPO ROOT, once per GPU node:
#     mkdir -p results
#     sbatch --nodelist=haskell slurm/gpu_acc.sh     # RTX 6000 Ada, sm_89
#     sbatch --nodelist=julia   slurm/gpu_acc.sh     # Blackwell, sm_120
# Knobs: as in slurm/gpu_cuda.sh (SIZES, STEP_SIZES, REPEATS, FP32, NSYS_N,
# NSYS_STEP) plus ACC_GPU (default ccnative; "cc89,cc120" for one binary
# that runs on both nodes), e.g.
#     sbatch --nodelist=julia --export=ALL,ACC_GPU=cc120 slurm/gpu_acc.sh
#
# Produces results/gpu_acc_<jobid>.out, gpu_acc_{check_,,smi_,runs_}<node>_<job>.*,
# results/gpu_acc_minfo_<node>_<job>.txt (nvc -Minfo=accel) and the nsys report.
#
#SBATCH --job-name=pf-gpu-acc
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=results/gpu_acc_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL=acc exec bash slurm/gpu_cuda.sh
