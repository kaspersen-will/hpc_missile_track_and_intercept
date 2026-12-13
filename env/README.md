# Software environment

Everything below is also written into the header of every job log
(`results/*.out`, section "Reproducibility record"), together with the git
commit, node names, Slurm request and the environment variables that matter.

## Cluster: SciTech HPC (Slurm)

| node | CPU | GPU | used for |
|---|---|---|---|
| julia | 2 x AMD EPYC 9745 (128 cores each, 2 NUMA domains) | NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB) | CPU jobs, GPU jobs |
| fortran | 2 x AMD EPYC 9755 (128 cores each) | - | second node of 2-node MPI jobs |
| haskell | 2 x AMD EPYC 9755 (128 cores each) | NVIDIA RTX 6000 Ada (sm_89, 48 GB) | GPU jobs |

QOS limits: 64 hardware threads = 32 physical cores per user (all jobs use
`--hint=nomultithread`), at most 8 jobs queued or running per user.

## Modules

| purpose | module | version |
|---|---|---|
| C compiler, OpenMP | `GCC/12.3.0` (via OpenMPI) | gcc 12.3.0 |
| MPI | `OpenMPI/4.1.5-GCC-12.3.0` | Open MPI 4.1.5 (EESSI 2023.06) |
| CUDA, OpenACC | `nvhpc/25.7` | nvcc 12.9, nvc 25.7, Nsight Systems 2025.3.1 |
| plots on the cluster | `matplotlib/3.7.2-gfbf-2023a` | Python 3.11, matplotlib 3.7.2, numpy |
| Stone Soup comparison | venv made by `scripts/setup_stonesoup.sh` | stonesoup 1.9.1 |

Multi-node MPI jobs set `OMPI_MCA_pml=ob1` and `OMPI_MCA_btl=self,vader,tcp`
(course announcement: UCX segfaults across nodes on this cluster).

## Compiler flags

| build | flags |
|---|---|
| OpenMP / MPI C code | `-O3 -march=native -fopenmp -std=c11 -Wall` (gcc / mpicc) |
| CUDA | `nvcc -O3 -std=c++17 -arch=native -Xcompiler -O3` |
| OpenACC | `nvc -O3 -acc=gpu -gpu=ccnative -Minfo=accel` |
| gprof profile | `-O3 -march=native -pg -fno-ipa-cp -fno-ipa-sra` (plus `-fno-inline` for the call graph) |

## Laptop (development, plots)

macOS, Apple clang + Homebrew `libomp`, `open-mpi`; Python 3 with matplotlib
and numpy. `make` builds all CPU binaries; `scripts/check_*.sh` are the
correctness checks.
