/*
 * pf_track_ref.c - CPU reference build of the shared driver + CPU back end.
 *
 * Same CLI and CSV as pf_track_cuda (and the first 22 columns of pf_track).
 * It exists so that everything except the CUDA kernels can be built and
 * checked on a machine without a GPU:
 *   - FP64 at 1 thread it must reproduce src/pf_track.c bit for bit
 *     (scripts/check_ref.sh), which validates pf_model.h / pf_driver.h;
 *   - --selftest runs the lock-step stage comparison (serial-resample CPU
 *     back end as reference vs parallel-resample CPU back end as "test"),
 *     which exercises the same harness the CUDA build uses;
 *   - -DPF_FP32 gives the CPU side of the FP32 precision experiment;
 *   - --fragments K > 0 adds the debris footprint stage (pf_debris_cpu.h).
 *
 * Build (Linux):  gcc -O3 -march=native -fopenmp -std=c11 -Wall src/pf_track_ref.c -lm -o build/pf_track_ref
 * Build (macOS):  make ref     (clang + Homebrew libomp)
 */
#include "pf_backend_cpu.h"
#include "pf_debris_cpu.h"
#include "pf_driver.h"

int main(int argc, char **argv) {
    PfOpts o;
    int r = pf_parse(argc, argv, &o);
    if (r == 2) return 0;
    if (r) return 1;

    static CpuCtx ctx_a, ctx_b;
    PfBackend a, b;
    static CpuDebris deb_a, deb_b;
    static PfDebrisOps dops_a, dops_b;
    pf_backend_cpu(&a, &ctx_a);
    pf_debris_cpu_attach(&a, &dops_a, &deb_a);    /* used only with --fragments K > 0 */
    if (o.selftest) {
        pf_backend_cpu(&b, &ctx_b);
        pf_debris_cpu_attach(&b, &dops_b, &deb_b);
        ctx_a.par_override = 0;               /* reference: serial resampling  */
        ctx_b.par_override = 1;               /* test: parallel prefix sum     */
        b.name = "cpu-omp(parallel resample)";
        return pf_selftest(&o, &a, &b) ? 1 : 0;
    }
    return pf_run(&o, &a);
}
