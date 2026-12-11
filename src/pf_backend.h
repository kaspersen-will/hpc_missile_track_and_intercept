/*
 * pf_backend.h - the interface between the tracker driver (pf_driver.h)
 * and a compute back end (CPU/OpenMP, CUDA, later OpenACC).
 *
 * The driver owns the world (truth, measurements), the filter's control
 * flow (resample when ESS < N/2, impact every K updates), the clocks for
 * the per-update latency, and the CSV. A back end owns the particle
 * arrays and implements the stages. A new back end only has to fill a
 * PfBackend table; the driver, the CLI and the CSV stay identical, which
 * is what makes CPU / CUDA / OpenACC rows directly comparable.
 *
 * Must compile as C11 (clang, gcc) and as C++17 (nvcc host pass, nvc++):
 * no compound literals, no designated initialisers, casts on malloc.
 */
#ifndef PF_BACKEND_H
#define PF_BACKEND_H

#if !defined(__cplusplus) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#  include <omp.h>
#endif
#include "pf_model.h"

static double pf_wtime(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
#endif
}

/* Everything a back end needs, prepared on the host by the driver. */
typedef struct {
    long N;                     /* particles                               */
    int steps, n_radars;
    long ensemble;              /* impact ensemble size M                  */
    uint64_t seed;
    int par_resample;           /* CPU back end: 0 serial, 1 parallel scan */
    int transfer_step;          /* GPU back ends: 1 = naive port, copy the
                                   particles H->D and D->H every update     */
    Vec3_r radar[MAX_RADARS];
    const Meas_r *meas;         /* host; steps * n_radars, row t-1 = step t */
    real prior[6], psig[6];
    real qp, qv, inv_r2, inv_a2;
    double h_opt;               /* roughening bandwidth factor             */
} PfConfig;

/* Result of the weight stage: what the host needs every update. */
typedef struct { double maxlw, ess, mx, my, mz; } PfWeightOut;
/* Result of the impact stage: sums over the members that hit the ground. */
typedef struct { double sx, sy, sxx, syy, hit; } PfImpactOut;

enum { ST_PREDICT, ST_WEIGHT, ST_RESAMPLE, ST_IMPACT, ST_COUNT };

/* Accumulated since the last reset_times (i.e. over the timed run).
   stage[]: CPU = wall time of the stage; GPU = device time between two
   cudaEvents bracketing the stage's kernels (excludes the transfers below). */
typedef struct {
    double stage[ST_COUNT];     /* s */
    double h2d, d2h;            /* s, event-timed copies inside the run    */
    double h2d_bytes, d2h_bytes;
    double setup_h2d_bytes;     /* one-off upload in setup (measurements)  */
} PfTimes;

struct PfDebrisOps;             /* defined in pf_debris.h                  */

typedef struct PfBackend {
    const char *name;
    void *ctx;
    /* Allocate, upload what is constant, warm up. 0 = ok. */
    int  (*setup)(void *ctx, const PfConfig *cfg);
    void (*init)(void *ctx);                       /* prior draw           */
    void (*predict)(void *ctx, int t);
    void (*weight)(void *ctx, int t, PfWeightOut *out);   /* blocks until out is valid */
    void (*resample)(void *ctx, int t, double u0);        /* may run asynchronously */
    void (*impact)(void *ctx, int t, int weights_uniform, PfImpactOut *out); /* blocks */
    void (*end_step)(void *ctx);                   /* update complete      */
    void (*get_state)(void *ctx, State *p, double *w);
    void (*set_state)(void *ctx, const State *p, const double *w);
    void (*reset_times)(void *ctx);
    void (*times)(void *ctx, PfTimes *out);
    const char *(*device)(void *ctx);
    int  (*host_threads)(void *ctx);
    const char *(*resample_mode)(void *ctx);
    void (*teardown)(void *ctx);
    /* Optional debris footprint stage (src/pf_debris.h); NULL = not
       supported. Zeroed by every back end's memset, so a back end that
       does not attach it is unchanged. */
    const struct PfDebrisOps *debris;
} PfBackend;

#endif /* PF_BACKEND_H */
