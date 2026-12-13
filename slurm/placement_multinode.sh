#!/bin/bash
# Sensor-placement task farm on TWO nodes x 16 cores: the body is
# slurm/placement_scaling.sh (same workload, same farm, same CSV format).
#
#   thr_t<t>_c<c>_n2   c cores as c/t ranks x t threads, c/2 per node (c >= 2t)
#   thr_t<t>_c<c>_n1   the same on the first node only, c <= 16 (reference
#                      inside the same allocation: same node, same moment)
#   t = 1 4 (TPRS; the 1-node job covers 1 2 4 8), c = 1 .. 32. No 1e6 probe.
#
# The QOS allows 32 physical cores per user in total, so 2 x 16 is the most
# this job can take; it shares the two big nodes with the gpu/interactive
# partitions and may wait longest (safe to submit early).
#
# Submit from the REPO ROOT:
#     mkdir -p results && sbatch slurm/placement_multinode.sh
# Local test (no Slurm; mpirun on one machine, so "n2" is not 2 nodes):
#     CORES=4 TPRS="1" RUNS_PER_CORE=1 PARTICLES=5000 ENSEMBLE=300 NAME=placement_multinode bash slurm/placement_scaling.sh
#
# Produces results/placement_multinode_<jobid>{.csv,_tasks.csv,_layouts.csv,.out}.
#
# Cost: 16 configurations x ~32 s x 2 repeats ~ 18 min + build/check.
# Limit 45 min. 32 cores x ~0.35 h ~ 11 core-hours.
#
#SBATCH --job-name=pf-place-2node
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=results/placement_multinode_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# Multi-node: UCX segfaults across nodes on this cluster (jobs 45287, 45288).
# Admin-tested workaround: Open MPI's ob1 PML over shared memory + TCP.
if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]; then
    export OMPI_MCA_pml=ob1
    export OMPI_MCA_btl=self,vader,tcp
fi
export NAME=placement_multinode COST=0 TPRS=${TPRS:-"1 4"}
exec bash slurm/placement_scaling.sh
