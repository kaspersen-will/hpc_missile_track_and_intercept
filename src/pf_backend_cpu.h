/*
 * pf_backend_cpu.h - CPU (OpenMP) back end: the reference implementation.
 *
 * Same loops, reductions and resampling kernels as src/pf_track.c, written
 * against the shared per-particle bodies in pf_model.h. At 1 thread (FP64)
 * it reproduces pf_track's CSV numbers bit for bit; this is what the local
 * check (scripts/check_ref.sh) verifies.
 *
 * Used by pf_track_ref.c on its own, and inside pf_track_cuda.cu as the
 * reference for the stage-by-stage self-test (there it is compiled by the
 * nvcc host compiler without OpenMP and simply runs serially).
 */
#ifndef PF_BACKEND_CPU_H
#define PF_BACKEND_CPU_H

#include "pf_backend.h"

typedef struct {
    PfConfig cfg;
    long N;
    int threads;
    int par_override;           /* -1: use cfg.par_resample; 0/1: force    */
    State  *p, *pnew;
    double *logw, *w, *cdf, *part;
    double stage[ST_COUNT];
} CpuCtx;

/* ---- resampling kernels (verbatim from src/pf_track.c) -------------- */
static void cpu_build_cdf(const double *w, double *cdf, long N, int parallel,
                          double *part) {
#ifdef _OPENMP
    if (parallel) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            long lo = N * tid / nt, hi = N * (tid + 1) / nt;
            double s = 0;
            for (long i = lo; i < hi; ++i) s += w[i];
            part[tid + 1] = s;
            #pragma omp barrier
            #pragma omp single
            { part[0] = 0; for (int k = 1; k <= nt; ++k) part[k] += part[k - 1]; }
            s = part[tid];
            for (long i = lo; i < hi; ++i) { s += w[i]; cdf[i] = s; }
        }
        cdf[N - 1] = 1.0;
        return;
    }
#else
    (void)parallel; (void)part;
#endif
    cdf[0] = w[0];
    for (long i = 1; i < N; ++i) cdf[i] = cdf[i - 1] + w[i];
    cdf[N - 1] = 1.0;
}

static void cpu_resample_systematic(const State *p, State *pnew, const double *cdf,
                                    long N, double u0, int parallel) {
#ifdef _OPENMP
    if (parallel) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            long lo = N * tid / nt, hi = N * (tid + 1) / nt;
            if (lo < hi) {
                double u = u0 + (double)lo / N;
                long j = pf_lower_bound(cdf, N, u);
                for (long i = lo; i < hi; ++i) {
                    u = u0 + (double)i / N;
                    while (cdf[j] < u) ++j;
                    pnew[i] = p[j];
                }
            }
        }
        return;
    }
#else
    (void)parallel;
#endif
    long j = 0;
    for (long i = 0; i < N; ++i) {
        double u = u0 + (double)i / N;
        while (cdf[j] < u) ++j;
        pnew[i] = p[j];
    }
}

/* ---- back-end functions -------------------------------------------- */
static int cpu_setup(void *vc, const PfConfig *cfg) {
    CpuCtx *c = (CpuCtx *)vc;
    c->cfg = *cfg;
    if (c->par_override >= 0) c->cfg.par_resample = c->par_override;
    c->N = cfg->N;
    c->threads = 1;
#ifdef _OPENMP
    c->threads = omp_get_max_threads();
#endif
    long N = c->N;
    c->p    = (State *)malloc(sizeof(State) * N);
    c->pnew = (State *)malloc(sizeof(State) * N);
    c->logw = (double *)malloc(sizeof(double) * N);
    c->w    = (double *)malloc(sizeof(double) * N);
    c->cdf  = (double *)malloc(sizeof(double) * N);
    c->part = (double *)malloc(sizeof(double) * (c->threads + 1));
    if (!c->p || !c->pnew || !c->logw || !c->w || !c->cdf || !c->part) {
        fprintf(stderr, "cpu backend: out of memory\n");
        return 1;
    }
    memset(c->stage, 0, sizeof c->stage);
    return 0;
}

static void cpu_init(void *vc) {
    CpuCtx *c = (CpuCtx *)vc;
    const long N = c->N;
    State *p = c->p; double *w = c->w;
    const real *prior = c->cfg.prior, *psig = c->cfg.psig;
    const uint64_t seed = c->cfg.seed;
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < N; ++i) {
        pf_init_particle(p[i].s, prior, psig, seed, i);
        w[i] = 1.0 / N;
    }
}

static void cpu_predict(void *vc, int t) {
    CpuCtx *c = (CpuCtx *)vc;
    double c0 = pf_wtime();
    const long N = c->N;
    State *p = c->p;
    const uint64_t seed = c->cfg.seed;
    const real qp = c->cfg.qp, qv = c->cfg.qv;
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < N; ++i) pf_predict_particle(p[i].s, seed, t, i, qp, qv);
    c->stage[ST_PREDICT] += pf_wtime() - c0;
}

static void cpu_weight(void *vc, int t, PfWeightOut *out) {
    CpuCtx *c = (CpuCtx *)vc;
    double c0 = pf_wtime();
    const long N = c->N;
    const State *p = c->p;
    double *w = c->w, *logw = c->logw;
    const int R = c->cfg.n_radars;
    const Vec3_r *radar = c->cfg.radar;
    const Meas_r *mt = c->cfg.meas + (size_t)(t - 1) * R;
    const real inv_r2 = c->cfg.inv_r2, inv_a2 = c->cfg.inv_a2;

    double maxlw = -INFINITY;
    #pragma omp parallel for schedule(static) reduction(max:maxlw)
    for (long i = 0; i < N; ++i) {
        double lw = pf_loglik(p[i].s, w[i], radar, mt, R, inv_r2, inv_a2);
        logw[i] = lw;
        if (lw > maxlw) maxlw = lw;
    }
    out->maxlw = maxlw;
    if (!(maxlw > -INFINITY && maxlw < INFINITY)) {      /* collapsed */
        out->ess = 0; out->mx = out->my = out->mz = 0;
        c->stage[ST_WEIGHT] += pf_wtime() - c0;
        return;
    }
    double wsum = 0;
    #pragma omp parallel for schedule(static) reduction(+:wsum)
    for (long i = 0; i < N; ++i) { w[i] = pf_exp_w(logw[i] - maxlw); wsum += w[i]; }
    double w2 = 0, mx = 0, my = 0, mz = 0;
    #pragma omp parallel for schedule(static) reduction(+:w2,mx,my,mz)
    for (long i = 0; i < N; ++i) {
        w[i] /= wsum;
        w2 += w[i] * w[i];
        mx += w[i] * p[i].s[0]; my += w[i] * p[i].s[1]; mz += w[i] * p[i].s[2];
    }
    out->ess = 1.0 / w2;
    out->mx = mx; out->my = my; out->mz = mz;
    c->stage[ST_WEIGHT] += pf_wtime() - c0;
}

static void cpu_resample(void *vc, int t, double u0) {
    CpuCtx *c = (CpuCtx *)vc;
    double c0 = pf_wtime();
    const long N = c->N;
    const int par = c->cfg.par_resample;
    double *w = c->w;
    cpu_build_cdf(w, c->cdf, N, par, c->part);
    cpu_resample_systematic(c->p, c->pnew, c->cdf, N, u0, par);
    State *sw = c->p; c->p = c->pnew; c->pnew = sw;
    State *p = c->p;
    if (par) {
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < N; ++i) w[i] = 1.0 / N;
    } else {
        for (long i = 0; i < N; ++i) w[i] = 1.0 / N;
    }

    /* Roughening (see src/pf_track.c): diagonal Silverman kernel jitter. */
    double m0=0,m1=0,m2=0,m3=0,m4=0,m5=0, q0=0,q1=0,q2=0,q3=0,q4=0,q5=0;
    #pragma omp parallel for schedule(static) \
        reduction(+:m0,m1,m2,m3,m4,m5,q0,q1,q2,q3,q4,q5)
    for (long i = 0; i < N; ++i) {
        const real *s = p[i].s;
        m0 += s[0]; m1 += s[1]; m2 += s[2]; m3 += s[3]; m4 += s[4]; m5 += s[5];
        q0 += (double)s[0]*s[0]; q1 += (double)s[1]*s[1]; q2 += (double)s[2]*s[2];
        q3 += (double)s[3]*s[3]; q4 += (double)s[4]*s[4]; q5 += (double)s[5]*s[5];
    }
    double mm[6] = {m0,m1,m2,m3,m4,m5}, qq[6] = {q0,q1,q2,q3,q4,q5};
    real sd[6];
    for (int k = 0; k < 6; ++k) {
        double mean = mm[k] / N, var = qq[k] / N - mean * mean;
        sd[k] = (real)(c->cfg.h_opt * sqrt(var > 0 ? var : 0));
    }
    const uint64_t seed = c->cfg.seed;
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < N; ++i) pf_roughen_particle(p[i].s, sd, seed, t, i);
    c->stage[ST_RESAMPLE] += pf_wtime() - c0;
}

static void cpu_impact(void *vc, int t, int weights_uniform, PfImpactOut *out) {
    CpuCtx *c = (CpuCtx *)vc;
    double c0 = pf_wtime();
    const long N = c->N, M = c->cfg.ensemble;
    if (!weights_uniform) cpu_build_cdf(c->w, c->cdf, N, c->cfg.par_resample, c->part);
    const State *p = c->p;
    const double *cdf = c->cdf;
    const uint64_t seed = c->cfg.seed;
    double sx = 0, sy = 0, sxx = 0, syy = 0; long hit = 0;
    #pragma omp parallel for schedule(dynamic, 64) reduction(+:sx,sy,sxx,syy,hit)
    for (long m = 0; m < M; ++m) {
        double ix, iy;
        if (pf_impact_member(p, cdf, N, weights_uniform, seed, t, m, &ix, &iy)) {
            sx += ix; sy += iy; sxx += ix * ix; syy += iy * iy; ++hit;
        }
    }
    out->sx = sx; out->sy = sy; out->sxx = sxx; out->syy = syy; out->hit = (double)hit;
    c->stage[ST_IMPACT] += pf_wtime() - c0;
}

static void cpu_end_step(void *vc) { (void)vc; }

static void cpu_get_state(void *vc, State *p, double *w) {
    CpuCtx *c = (CpuCtx *)vc;
    memcpy(p, c->p, sizeof(State) * c->N);
    memcpy(w, c->w, sizeof(double) * c->N);
}
static void cpu_set_state(void *vc, const State *p, const double *w) {
    CpuCtx *c = (CpuCtx *)vc;
    memcpy(c->p, p, sizeof(State) * c->N);
    memcpy(c->w, w, sizeof(double) * c->N);
}
static void cpu_reset_times(void *vc) {
    CpuCtx *c = (CpuCtx *)vc;
    memset(c->stage, 0, sizeof c->stage);
}
static void cpu_times(void *vc, PfTimes *o) {
    CpuCtx *c = (CpuCtx *)vc;
    memset(o, 0, sizeof *o);
    for (int k = 0; k < ST_COUNT; ++k) o->stage[k] = c->stage[k];
}
static const char *cpu_device(void *vc) { (void)vc; return "cpu"; }
static int cpu_host_threads(void *vc) { return ((CpuCtx *)vc)->threads; }
static const char *cpu_resample_mode(void *vc) {
    return ((CpuCtx *)vc)->cfg.par_resample ? "parallel" : "serial";
}
static void cpu_teardown(void *vc) {
    CpuCtx *c = (CpuCtx *)vc;
    free(c->p); free(c->pnew); free(c->logw); free(c->w); free(c->cdf); free(c->part);
    c->p = c->pnew = NULL; c->logw = c->w = c->cdf = c->part = NULL;
}

/* Fill a back-end table; ctx must outlive it. */
static void pf_backend_cpu(PfBackend *be, CpuCtx *ctx) {
    memset(ctx, 0, sizeof *ctx);
    ctx->par_override = -1;
    memset(be, 0, sizeof *be);
    be->name = "cpu-omp";
    be->ctx = ctx;
    be->setup = cpu_setup;       be->init = cpu_init;
    be->predict = cpu_predict;   be->weight = cpu_weight;
    be->resample = cpu_resample; be->impact = cpu_impact;
    be->end_step = cpu_end_step;
    be->get_state = cpu_get_state; be->set_state = cpu_set_state;
    be->reset_times = cpu_reset_times; be->times = cpu_times;
    be->device = cpu_device; be->host_threads = cpu_host_threads;
    be->resample_mode = cpu_resample_mode; be->teardown = cpu_teardown;
}

#endif /* PF_BACKEND_CPU_H */
