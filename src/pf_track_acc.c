/*
 * pf_track_acc.c - OpenACC build of the tracker: shared driver
 * (pf_driver.h) + OpenACC back end (pf_backend_acc.h). Same CLI and CSV as
 * pf_track_ref and pf_track_cuda; backend column "openacc".
 *
 * Build (GPU node, nvhpc/25.7):
 *   nvc -O3 -c11 -acc=gpu -gpu=ccnative -Minfo=accel src/pf_track_acc.c -o build/pf_track_acc
 *   add -DPF_FP32 for the FP32 build; -gpu=cc89,cc120 for a binary that runs
 *   on both GPU nodes. -Minfo=accel lists what was offloaded and every
 *   implicit copy: keep that output (slurm/gpu_acc.sh saves it).
 * Host-only check (any C compiler, pragmas ignored, runs serially):
 *   clang -O2 -std=c11 -Wall -Wno-unknown-pragmas src/pf_track_acc.c -lm -o build/pf_track_acc_host
 * Run:
 *   ./build/pf_track_acc --particles 1000000 --steps 200 [--transfer step]
 *   ./build/pf_track_acc --particles 100000 --selftest 60    (vs CPU back end)
 *
 * The self-test reference is the CPU back end compiled into this binary;
 * without -mp its OpenMP pragmas are ignored and it runs serially (as in
 * the CUDA build, where nvcc's host pass has no OpenMP either).
 */
#include "pf_backend_cpu.h"
#include "pf_backend_acc.h"
#include "pf_driver.h"

int main(int argc, char **argv) {
    PfOpts o;
    int r = pf_parse(argc, argv, &o);
    if (r == 2) return 0;
    if (r) return 1;

    static AccCtx actx;
    PfBackend acc;
    pf_backend_acc(&acc, &actx);
    if (o.selftest) {
        static CpuCtx cctx;
        PfBackend cpu;
        pf_backend_cpu(&cpu, &cctx);
        return pf_selftest(&o, &cpu, &acc) ? 1 : 0;
    }
    return pf_run(&o, &acc);
}
