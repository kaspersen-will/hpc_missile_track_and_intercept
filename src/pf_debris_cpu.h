/*
 * pf_debris_cpu.h - debris footprint stage for the CPU (OpenMP) back end.
 *
 *   phase 1  parallel for over the M_d members (dynamic: parent legs have
 *            different lengths): pf_debris_parent -> break-up state
 *   phase 2  ONE flat parallel for over the M_d * K fragments (dynamic, 64,
 *            as the impact stage), reductions of the footprint moments,
 *            extremes and zone counts; per-member "any fragment in zone z"
 *            flags (atomic write of 1), counted afterwards.
 *
 * With K = 1 and no spread, phase 2 adds the same values in the same order
 * as cpu_impact (1 thread: bit for bit equal sums, see --debris-verify).
 *
 * Used by pf_track_ref.c, and inside pf_track_cuda_debris.cu as the
 * reference of the self-test (compiled there without OpenMP: serial).
 */
#ifndef PF_DEBRIS_CPU_H
#define PF_DEBRIS_CPU_H

#include "pf_backend_cpu.h"
#include "pf_debris.h"

typedef struct {
    PfDebrisParams P;
    long M;
    int K;
    PfDebrisParent *par;        /* M                                        */
    unsigned char *anyf;        /* M x n_zones                              */
    double *pts;                /* 4 x M x K (x, y, toa, beta) or NULL      */
} CpuDebris;

static int cpu_debris_setup(void *vc, void *vd, const PfConfig *cfg, const PfDebrisCfg *dc,
                            int keep_points) {
    (void)vc; (void)cfg;
    CpuDebris *d = (CpuDebris *)vd;
    pf_debris_params(dc, &d->P);
    d->M = dc->members; d->K = dc->K;
    const int Z = dc->n_zones > 0 ? dc->n_zones : 1;
    d->par  = (PfDebrisParent *)malloc(sizeof(PfDebrisParent) * d->M);
    d->anyf = (unsigned char *)malloc((size_t)d->M * Z);
    d->pts  = keep_points ? (double *)malloc(sizeof(double) * 4 * d->M * d->K) : NULL;
    if (!d->par || !d->anyf || (keep_points && !d->pts)) {
        fprintf(stderr, "cpu debris: out of memory\n");
        return 1;
    }
    return 0;
}

static void cpu_debris_run(void *vc, void *vd, int t, int weights_uniform, int store_points,
                           PfDebrisOut *out) {
    CpuCtx *c = (CpuCtx *)vc;
    CpuDebris *d = (CpuDebris *)vd;
    double c0 = pf_wtime();
    const long N = c->N, M = d->M, MK = d->M * d->K;
    const int K = d->K, Z = d->P.n_zones;
    const State *p = c->p;
    const double *cdf = c->cdf;
    const uint64_t seed = c->cfg.seed;
    const PfDebrisParams *P = &d->P;
    PfDebrisParent *par = d->par;
    unsigned char *anyf = d->anyf;
    double *pts = store_points ? d->pts : NULL;

    /* phase 1: parent legs */
    #pragma omp parallel for schedule(dynamic, 16)
    for (long m = 0; m < M; ++m)
        pf_debris_parent(p, cdf, N, weights_uniform, seed, t, m, P, &par[m]);

    /* phase 2: fragments */
    if (Z > 0) memset(anyf, 0, (size_t)M * Z);
    double hit = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, stoa = 0, stoa2 = 0, nint = 0;
    double zf[PFD_MAX_ZONES];
    for (int z = 0; z < PFD_MAX_ZONES; ++z) zf[z] = 0;
    double xmax = -INFINITY, nxmin = -INFINITY, ymax = -INFINITY, nymin = -INFINITY,
           tmax = -INFINITY, ntmin = -INFINITY;
    #pragma omp parallel for schedule(dynamic, 64) \
        reduction(+:hit, sx, sy, sxx, syy, sxy, stoa, stoa2, nint, zf[:PFD_MAX_ZONES]) \
        reduction(max:xmax, nxmin, ymax, nymin, tmax, ntmin)
    for (long j = 0; j < MK; ++j) {
        long m = j / K;
        int k = (int)(j - m * K);
        double x = 0, y = 0, toa = 0, beta = 0;
        int st = pf_debris_fragment(&par[m], P, seed, t, m, k, &x, &y, &toa, &beta);
        if (pts) {
            pts[4 * j] = st == PFD_LOST ? NAN : x;
            pts[4 * j + 1] = y; pts[4 * j + 2] = toa; pts[4 * j + 3] = beta;
        }
        if (st == PFD_LOST) continue;
        hit += 1; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
        stoa += toa; stoa2 += toa * toa;
        if (st == PFD_INTACT) nint += 1;
        if (x > xmax) xmax = x;
        if (-x > nxmin) nxmin = -x;
        if (y > ymax) ymax = y;
        if (-y > nymin) nymin = -y;
        if (toa > tmax) tmax = toa;
        if (-toa > ntmin) ntmin = -toa;
        if (Z > 0) {
            unsigned zb = pf_debris_zones(x, y, P);
            for (int z = 0; z < Z; ++z)
                if (zb >> z & 1u) {
                    zf[z] += 1;
                    #pragma omp atomic write
                    anyf[m * Z + z] = 1;
                }
        }
    }
    double za[PFD_MAX_ZONES];
    for (int z = 0; z < PFD_MAX_ZONES; ++z) za[z] = 0;
    if (Z > 0) {
        #pragma omp parallel for schedule(static) reduction(+:za[:PFD_MAX_ZONES])
        for (long m = 0; m < M; ++m)
            for (int z = 0; z < Z; ++z) za[z] += anyf[m * Z + z];
    }

    pf_debris_out_init(out);
    out->sum[DS_HIT] = hit; out->sum[DS_SX] = sx; out->sum[DS_SY] = sy;
    out->sum[DS_SXX] = sxx; out->sum[DS_SYY] = syy; out->sum[DS_SXY] = sxy;
    out->sum[DS_ST] = stoa; out->sum[DS_STT] = stoa2; out->sum[DS_INTACT] = nint;
    for (int z = 0; z < PFD_MAX_ZONES; ++z) { out->sum[DS_ZF + z] = zf[z]; out->zany[z] = za[z]; }
    out->mx[DM_XMAX] = xmax; out->mx[DM_NXMIN] = nxmin;
    out->mx[DM_YMAX] = ymax; out->mx[DM_NYMIN] = nymin;
    out->mx[DM_TMAX] = tmax; out->mx[DM_NTMIN] = ntmin;
    out->dev_s = pf_wtime() - c0;
}

static void cpu_debris_points(void *vc, void *vd, double *dst) {
    (void)vc;
    CpuDebris *d = (CpuDebris *)vd;
    if (d->pts) memcpy(dst, d->pts, sizeof(double) * 4 * d->M * d->K);
}

static void cpu_debris_teardown(void *vd) {
    CpuDebris *d = (CpuDebris *)vd;
    free(d->par); free(d->anyf); free(d->pts);
    d->par = NULL; d->anyf = NULL; d->pts = NULL;
}

/* Attach the stage to a CPU back-end table; ops and d must outlive it. */
static void pf_debris_cpu_attach(PfBackend *be, PfDebrisOps *ops, CpuDebris *d) {
    memset(d, 0, sizeof *d);
    memset(ops, 0, sizeof *ops);
    ops->dctx = d;
    ops->setup = cpu_debris_setup; ops->run = cpu_debris_run;
    ops->points = cpu_debris_points; ops->teardown = cpu_debris_teardown;
    be->debris = ops;
}

#endif /* PF_DEBRIS_CPU_H */
