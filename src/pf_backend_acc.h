/*
 * pf_backend_acc.h - OpenACC back end of the particle-filter tracker.
 *
 * Same interface (pf_backend.h), same per-particle bodies (pf_model.h, which
 * marks them "acc routine seq" under _OPENACC) and the same counter-based RNG
 * as the CPU and CUDA back ends, so for the same (seed, step, index) every
 * back end draws the same random numbers. The loops are the CPU back end's
 * loops with "#pragma acc" in front; there is no kernel code.
 *
 * WHAT LIVES ON THE DEVICE (acc enter data in setup, resident for the run)
 *   particles p, pnew, w, logw, cdf, the two levels of scan partials,
 *   radar positions, ALL measurements, prior mean / sd (12 reals).
 *   The host arrays of the same names are only mirrors: in the default
 *   --transfer resident they are never updated during the run.
 *
 * WHAT MOVES EACH UPDATE (--transfer resident)
 *   D2H 48 B   reduction results of the weight stage: maxlw, wsum, sum w^2,
 *              weighted mean x, y, z (same 6 doubles as the CUDA back end).
 *   D2H 96 B   on a resample: the 12 moment sums for the roughening sd.
 *              (CUDA keeps them on the device and computes sd in a 1-thread
 *              kernel; an OpenACC reduction always lands in a host scalar.
 *              The 6 sd values then go back as kernel arguments, not as a
 *              copy.)
 *   D2H 40 B   impact sums (impact updates only).
 *   Scalars (t, seed, u0, maxlw, wsum, sd) travel as kernel arguments
 *   (implicitly firstprivate), never as data copies.
 * --transfer step: the naive port; p and w go H2D ("acc update device")
 *   before predict and D2H ("acc update self") after the update.
 *
 * RESAMPLING SCAN (OpenACC has no scan primitive). Blocked, three levels:
 *   A  one thread per chunk of C1 = 128 weights: s1[b] = sum of the chunk
 *   B  one thread per group of C2 = 128 chunk sums: s2[g] = sum
 *   C  "acc serial": exclusive scan of s2 on one device thread
 *      (N / 16384 values: 61 at N = 1e6, 611 at 1e7)
 *   D  one thread per group: s1 -> exclusive prefix inside the group + s2[g]
 *   E  one thread per chunk: cdf[i] = s1[b] + running sum; cdf[N-1] = 1
 *   This is the CPU back end's two-pass partial-sum scan with many more,
 *   smaller blocks; it reads w twice and writes cdf once, all on the device.
 *   The alternatives were rejected: a host scan would move w D2H and cdf H2D
 *   at every resample (16 B x N: 16 MB at N = 1e6, ~1 update in 3), and
 *   calling CUB through host_data use_device would make this a CUDA port.
 *   Per-thread walks over 1 KB chunks are not coalesced; expect the resample
 *   stage to be the one where CUDA (CUB decoupled look-back) is clearly ahead.
 *   The CDF is summed in a different order than the CPU's running sum, so a
 *   particle exactly at a CDF boundary can pick a neighbouring parent; the
 *   self-test counts those (same allowance as for CUDA).
 *
 * SYNCHRONISATION. Every compute construct is synchronous (no async queues):
 *   reductions have to be on the host before the next kernel anyway, and one
 *   queue keeps the ordering obvious. The cost is one host wait per kernel
 *   (about 9 per update + 5 per scan), visible at small N.
 *
 * TIMING. stage columns = host wall time around the stage's constructs, so
 *   they include launch, implicit synchronisation and the small reduction
 *   copies (CUDA: device time from cudaEvents). h2d_s / d2h_s = wall time of
 *   the explicit "acc update" copies (--transfer step only). The bytes of
 *   the reduction results are counted in d2h_mb.
 *
 * Compiled without OpenACC (plain C, pragmas ignored) the same code runs
 * serially on the host; that is how the host logic is checked on a laptop.
 */
#ifndef PF_BACKEND_ACC_H
#define PF_BACKEND_ACC_H

#include "pf_backend.h"
#ifdef _OPENACC
#  include <openacc.h>
#endif

#define ACC_C1 128L            /* weights per chunk (scan level 1)         */
#define ACC_C2 128L            /* chunk sums per group (scan level 2)      */
#define ACC_IMP_VL 64          /* vector length of the impact ensemble     */

typedef struct {
    PfConfig cfg;
    long N, M, n1, n2;         /* particles, ensemble, chunks, groups      */
    int R;
    long n_meas;
    char devname[160];
    State *p, *pnew;           /* host mirrors of the device arrays        */
    double *w, *logw, *cdf, *s1, *s2;
    Vec3_r *radar;
    Meas_r *meas;
    real *par;                 /* prior[6], psig[6]                        */
    int mapped;
    PfTimes tm;
} AccCtx;

/* ---- scan: cdf = inclusive prefix sum of w, cdf[N-1] = 1 ------------- */
static void pa_build_cdf(AccCtx *c) {
    const long N = c->N, n1 = c->n1, n2 = c->n2;
    const double *w = c->w;
    double *cdf = c->cdf, *s1 = c->s1, *s2 = c->s2;

    /* A: chunk sums */
    #pragma acc parallel loop gang vector present(w[0:N], s1[0:n1])
    for (long b = 0; b < n1; ++b) {
        const long lo = b * ACC_C1, hi = lo + ACC_C1 < N ? lo + ACC_C1 : N;
        double s = 0.0;
        #pragma acc loop seq
        for (long i = lo; i < hi; ++i) s += w[i];
        s1[b] = s;
    }
    /* B: group sums */
    #pragma acc parallel loop gang vector present(s1[0:n1], s2[0:n2])
    for (long g = 0; g < n2; ++g) {
        const long lo = g * ACC_C2, hi = lo + ACC_C2 < n1 ? lo + ACC_C2 : n1;
        double s = 0.0;
        #pragma acc loop seq
        for (long b = lo; b < hi; ++b) s += s1[b];
        s2[g] = s;
    }
    /* C: exclusive scan of the group sums, one device thread */
    #pragma acc serial present(s2[0:n2])
    {
        double run = 0.0;
        for (long g = 0; g < n2; ++g) { const double v = s2[g]; s2[g] = run; run += v; }
    }
    /* D: exclusive offsets of the chunks */
    #pragma acc parallel loop gang vector present(s1[0:n1], s2[0:n2])
    for (long g = 0; g < n2; ++g) {
        const long lo = g * ACC_C2, hi = lo + ACC_C2 < n1 ? lo + ACC_C2 : n1;
        double run = s2[g];
        #pragma acc loop seq
        for (long b = lo; b < hi; ++b) { const double v = s1[b]; s1[b] = run; run += v; }
    }
    /* E: the CDF itself */
    #pragma acc parallel loop gang vector present(w[0:N], cdf[0:N], s1[0:n1])
    for (long b = 0; b < n1; ++b) {
        const long lo = b * ACC_C1, hi = lo + ACC_C1 < N ? lo + ACC_C1 : N;
        double s = s1[b];
        #pragma acc loop seq
        for (long i = lo; i < hi; ++i) { s += w[i]; cdf[i] = s; }
        if (hi == N) cdf[N - 1] = 1.0;
    }
}

/* ---- explicit copies (--transfer step, get/set_state) --------------- */
static void pa_upload_state(AccCtx *c) {
    const long N = c->N;
    State *p = c->p; double *w = c->w;
    (void)p; (void)w; (void)N;
    #pragma acc update device(p[0:N], w[0:N])
}
static void pa_download_state(AccCtx *c) {
    const long N = c->N;
    State *p = c->p; double *w = c->w;
    (void)p; (void)w; (void)N;
    #pragma acc update self(p[0:N], w[0:N])
}
static void pa_step_d2h(AccCtx *c) {         /* timed, --transfer step */
    double c0 = pf_wtime();
    pa_download_state(c);
    c->tm.d2h += pf_wtime() - c0;
    c->tm.d2h_bytes += (double)(sizeof(State) + sizeof(double)) * c->N;
}

/* ---- back-end functions -------------------------------------------- */
static void pa_init(void *vc) {
    AccCtx *c = (AccCtx *)vc;
    const long N = c->N;
    State *p = c->p; double *w = c->w;
    const real *par = c->par;
    const uint64_t seed = c->cfg.seed;
    #pragma acc parallel loop gang vector present(p[0:N], w[0:N], par[0:12])
    for (long i = 0; i < N; ++i) {
        real s[6];
        pf_init_particle(s, par, par + 6, seed, i);
        for (int k = 0; k < 6; ++k) p[i].s[k] = s[k];
        w[i] = 1.0 / N;
    }
    if (c->cfg.transfer_step) pa_step_d2h(c);
}

static void pa_predict(void *vc, int t) {
    AccCtx *c = (AccCtx *)vc;
    const long N = c->N;
    if (c->cfg.transfer_step) {
        double h0 = pf_wtime();
        pa_upload_state(c);
        c->tm.h2d += pf_wtime() - h0;
        c->tm.h2d_bytes += (double)(sizeof(State) + sizeof(double)) * N;
    }
    double c0 = pf_wtime();
    State *p = c->p;
    const uint64_t seed = c->cfg.seed;
    const real qp = c->cfg.qp, qv = c->cfg.qv;
    #pragma acc parallel loop gang vector present(p[0:N])
    for (long i = 0; i < N; ++i) {
        real s[6];                         /* registers, as in the CUDA kernel */
        for (int k = 0; k < 6; ++k) s[k] = p[i].s[k];
        pf_predict_particle(s, seed, t, i, qp, qv);
        for (int k = 0; k < 6; ++k) p[i].s[k] = s[k];
    }
    c->tm.stage[ST_PREDICT] += pf_wtime() - c0;
}

static void pa_weight(void *vc, int t, PfWeightOut *out) {
    AccCtx *c = (AccCtx *)vc;
    double c0 = pf_wtime();
    const long N = c->N, nm = c->n_meas;
    const State *p = c->p;
    double *w = c->w, *logw = c->logw;
    const int R = c->R;
    const Vec3_r *radar = c->radar;
    const Meas_r *meas = c->meas;
    const long off = (long)(t - 1) * R;
    const real inv_r2 = c->cfg.inv_r2, inv_a2 = c->cfg.inv_a2;
    (void)nm;

    double maxlw = -INFINITY;
    #pragma acc parallel loop gang vector reduction(max:maxlw) \
        present(p[0:N], w[0:N], logw[0:N], radar[0:R], meas[0:nm])
    for (long i = 0; i < N; ++i) {
        real s[6];
        for (int k = 0; k < 6; ++k) s[k] = p[i].s[k];
        double lw = pf_loglik(s, w[i], radar, meas + off, R, inv_r2, inv_a2);
        logw[i] = lw;
        if (lw > maxlw) maxlw = lw;
    }
    c->tm.d2h_bytes += sizeof(double);
    out->maxlw = maxlw;
    if (!(maxlw > -INFINITY && maxlw < INFINITY)) {      /* collapsed */
        out->ess = 0; out->mx = out->my = out->mz = 0;
        c->tm.stage[ST_WEIGHT] += pf_wtime() - c0;
        return;
    }
    double wsum = 0;
    #pragma acc parallel loop gang vector reduction(+:wsum) present(w[0:N], logw[0:N])
    for (long i = 0; i < N; ++i) { const double e = pf_exp_w(logw[i] - maxlw); w[i] = e; wsum += e; }
    double w2 = 0, mx = 0, my = 0, mz = 0;
    #pragma acc parallel loop gang vector reduction(+:w2,mx,my,mz) present(w[0:N], p[0:N])
    for (long i = 0; i < N; ++i) {
        const double wi = w[i] / wsum;
        w[i] = wi;
        w2 += wi * wi;
        mx += wi * p[i].s[0]; my += wi * p[i].s[1]; mz += wi * p[i].s[2];
    }
    c->tm.d2h_bytes += 5 * sizeof(double);
    out->ess = 1.0 / w2;
    out->mx = mx; out->my = my; out->mz = mz;
    c->tm.stage[ST_WEIGHT] += pf_wtime() - c0;
}

static void pa_resample(void *vc, int t, double u0) {
    AccCtx *c = (AccCtx *)vc;
    double c0 = pf_wtime();
    const long N = c->N;
    pa_build_cdf(c);
    const State *p = c->p;
    State *pnew = c->pnew;
    double *w = c->w;
    const double *cdf = c->cdf;
    double m0=0,m1=0,m2=0,m3=0,m4=0,m5=0, q0=0,q1=0,q2=0,q3=0,q4=0,q5=0;
    /* Output i takes the parent the serial systematic walk would pick for
       u0 + i/N; the moments of the new cloud are summed on the way. */
    #pragma acc parallel loop gang vector present(p[0:N], pnew[0:N], w[0:N], cdf[0:N]) \
        reduction(+:m0,m1,m2,m3,m4,m5,q0,q1,q2,q3,q4,q5)
    for (long i = 0; i < N; ++i) {
        const double u = u0 + (double)i / N;
        const long j = pf_lower_bound(cdf, N, u);
        real s[6];
        for (int k = 0; k < 6; ++k) { s[k] = p[j].s[k]; pnew[i].s[k] = s[k]; }
        w[i] = 1.0 / N;
        m0 += s[0]; m1 += s[1]; m2 += s[2]; m3 += s[3]; m4 += s[4]; m5 += s[5];
        q0 += (double)s[0]*s[0]; q1 += (double)s[1]*s[1]; q2 += (double)s[2]*s[2];
        q3 += (double)s[3]*s[3]; q4 += (double)s[4]*s[4]; q5 += (double)s[5]*s[5];
    }
    c->tm.d2h_bytes += 12 * sizeof(double);
    State *sw = c->p; c->p = c->pnew; c->pnew = sw;

    /* Roughening bandwidth on the host (12 sums are already here). */
    const double mm[6] = {m0,m1,m2,m3,m4,m5}, qq[6] = {q0,q1,q2,q3,q4,q5};
    real sd[6];
    for (int k = 0; k < 6; ++k) {
        double mean = mm[k] / N, var = qq[k] / N - mean * mean;
        sd[k] = (real)(c->cfg.h_opt * sqrt(var > 0 ? var : 0));
    }
    const real sd0 = sd[0], sd1 = sd[1], sd2 = sd[2], sd3 = sd[3], sd4 = sd[4], sd5 = sd[5];
    State *pr = c->p;
    const uint64_t seed = c->cfg.seed;
    #pragma acc parallel loop gang vector present(pr[0:N])
    for (long i = 0; i < N; ++i) {
        const real sdl[6] = { sd0, sd1, sd2, sd3, sd4, sd5 };   /* kernel args */
        real s[6];
        for (int k = 0; k < 6; ++k) s[k] = pr[i].s[k];
        pf_roughen_particle(s, sdl, seed, t, i);
        for (int k = 0; k < 6; ++k) pr[i].s[k] = s[k];
    }
    c->tm.stage[ST_RESAMPLE] += pf_wtime() - c0;
}

static void pa_impact(void *vc, int t, int weights_uniform, PfImpactOut *out) {
    AccCtx *c = (AccCtx *)vc;
    double c0 = pf_wtime();
    const long N = c->N, M = c->M;
    if (!weights_uniform) pa_build_cdf(c);
    const State *p = c->p;
    const double *cdf = c->cdf;
    const uint64_t seed = c->cfg.seed;
    double sx = 0, sy = 0, sxx = 0, syy = 0, hit = 0;
    /* M = 2000 members is a small grid: short vectors spread it over the SMs */
    #pragma acc parallel loop gang vector vector_length(ACC_IMP_VL) \
        present(p[0:N], cdf[0:N]) reduction(+:sx,sy,sxx,syy,hit)
    for (long m = 0; m < M; ++m) {
        double ix, iy;
        if (pf_impact_member(p, cdf, N, weights_uniform, seed, t, m, &ix, &iy)) {
            sx += ix; sy += iy; sxx += ix * ix; syy += iy * iy; hit += 1.0;
        }
    }
    c->tm.d2h_bytes += 5 * sizeof(double);
    out->sx = sx; out->sy = sy; out->sxx = sxx; out->syy = syy; out->hit = hit;
    c->tm.stage[ST_IMPACT] += pf_wtime() - c0;
}

static void pa_end_step(void *vc) {
    AccCtx *c = (AccCtx *)vc;
    if (c->cfg.transfer_step) pa_step_d2h(c);
}

static void pa_get_state(void *vc, State *p, double *w) {
    AccCtx *c = (AccCtx *)vc;
    pa_download_state(c);
    memcpy(p, c->p, sizeof(State) * c->N);
    memcpy(w, c->w, sizeof(double) * c->N);
}
static void pa_set_state(void *vc, const State *p, const double *w) {
    AccCtx *c = (AccCtx *)vc;
    memcpy(c->p, p, sizeof(State) * c->N);
    memcpy(c->w, w, sizeof(double) * c->N);
    pa_upload_state(c);
}
static void pa_reset_times(void *vc) {
    AccCtx *c = (AccCtx *)vc;
    memset(&c->tm, 0, sizeof c->tm);
}
static void pa_times(void *vc, PfTimes *o) { *o = ((AccCtx *)vc)->tm; }
static const char *pa_device(void *vc) { return ((AccCtx *)vc)->devname; }
static int pa_host_threads(void *vc) { (void)vc; return 1; }
static const char *pa_resample_mode(void *vc) { (void)vc; return "acc-blocked-scan"; }

static void pa_teardown(void *vc) {
    AccCtx *c = (AccCtx *)vc;
    const long N = c->N, n1 = c->n1, n2 = c->n2, nm = c->n_meas;
    const int R = c->R;
    State *p = c->p, *pnew = c->pnew;
    double *w = c->w, *logw = c->logw, *cdf = c->cdf, *s1 = c->s1, *s2 = c->s2;
    Vec3_r *radar = c->radar; Meas_r *meas = c->meas; real *par = c->par;
    if (c->mapped) {
        #pragma acc exit data delete(p[0:N], pnew[0:N], w[0:N], logw[0:N], cdf[0:N], \
                                     s1[0:n1], s2[0:n2], radar[0:R], meas[0:nm], par[0:12])
        c->mapped = 0;
    }
    (void)N; (void)n1; (void)n2; (void)nm; (void)R;
    free(p); free(pnew); free(w); free(logw); free(cdf); free(s1); free(s2);
    free(radar); free(meas); free(par);
    c->p = c->pnew = NULL; c->w = c->logw = c->cdf = c->s1 = c->s2 = NULL;
    c->radar = NULL; c->meas = NULL; c->par = NULL;
}

static int pa_setup(void *vc, const PfConfig *cfg) {
    AccCtx *c = (AccCtx *)vc;
    c->cfg = *cfg;
    const long N = cfg->N;
    c->N = N; c->M = cfg->ensemble; c->R = cfg->n_radars;
    c->n1 = (N + ACC_C1 - 1) / ACC_C1;
    c->n2 = (c->n1 + ACC_C2 - 1) / ACC_C2;
    c->n_meas = (long)cfg->steps * cfg->n_radars;
    const long n1 = c->n1, n2 = c->n2, nm = c->n_meas;
    const int R = c->R;

#ifdef _OPENACC
    acc_init(acc_device_default);
    {
        acc_device_t dt = acc_get_device_type();
        int dn = acc_get_device_num(dt);
        const char *nmv = acc_get_property_string(dn, dt, acc_property_name);
        snprintf(c->devname, sizeof c->devname, "%s", nmv && *nmv ? nmv : "openacc-device");
    }
#else
    snprintf(c->devname, sizeof c->devname, "host (OpenACC pragmas ignored)");
#endif

    c->p    = (State *)malloc(sizeof(State) * N);
    c->pnew = (State *)malloc(sizeof(State) * N);
    c->w    = (double *)malloc(sizeof(double) * N);
    c->logw = (double *)malloc(sizeof(double) * N);
    c->cdf  = (double *)malloc(sizeof(double) * N);
    c->s1   = (double *)malloc(sizeof(double) * n1);
    c->s2   = (double *)malloc(sizeof(double) * n2);
    c->radar = (Vec3_r *)malloc(sizeof(Vec3_r) * R);
    c->meas  = (Meas_r *)malloc(sizeof(Meas_r) * nm);
    c->par   = (real *)malloc(sizeof(real) * 12);
    if (!c->p || !c->pnew || !c->w || !c->logw || !c->cdf || !c->s1 || !c->s2 ||
        !c->radar || !c->meas || !c->par) {
        fprintf(stderr, "openacc backend: out of memory\n");
        return 1;
    }
    memcpy(c->radar, cfg->radar, sizeof(Vec3_r) * R);
    memcpy(c->meas, cfg->meas, sizeof(Meas_r) * nm);
    for (int k = 0; k < 6; ++k) { c->par[k] = cfg->prior[k]; c->par[6 + k] = cfg->psig[k]; }

    State *p = c->p, *pnew = c->pnew;
    double *w = c->w, *logw = c->logw, *cdf = c->cdf, *s1 = c->s1, *s2 = c->s2;
    Vec3_r *radar = c->radar; Meas_r *meas = c->meas; real *par = c->par;
    (void)p; (void)pnew; (void)w; (void)logw; (void)cdf; (void)s1; (void)s2;
    (void)radar; (void)meas; (void)par; (void)n1; (void)n2;
    /* Device allocation + the only bulk upload of the run. */
    #pragma acc enter data create(p[0:N], pnew[0:N], w[0:N], logw[0:N], cdf[0:N], \
                                  s1[0:n1], s2[0:n2]) \
                           copyin(radar[0:R], meas[0:nm], par[0:12])
    c->mapped = 1;
    memset(&c->tm, 0, sizeof c->tm);

    /* Warm-up: one full update, so module loading and first-touch
       allocation do not land in the first timed update. */
    PfWeightOut wo;
    PfImpactOut io;
    pa_init(c);
    pa_predict(c, 1);
    pa_weight(c, 1, &wo);
    pa_resample(c, 1, 0.5 / N);
    pa_impact(c, 1, 0, &io);
    pa_end_step(c);
    memset(&c->tm, 0, sizeof c->tm);
    c->tm.setup_h2d_bytes = (double)sizeof(Vec3_r) * R + (double)sizeof(Meas_r) * nm +
                            sizeof(real) * 12;
    return 0;
}

/* Fill a back-end table; ctx must outlive it. */
static void pf_backend_acc(PfBackend *be, AccCtx *ctx) {
    memset(ctx, 0, sizeof *ctx);
    memset(be, 0, sizeof *be);
    be->name = "openacc";
    be->ctx = ctx;
    be->setup = pa_setup;       be->init = pa_init;
    be->predict = pa_predict;   be->weight = pa_weight;
    be->resample = pa_resample; be->impact = pa_impact;
    be->end_step = pa_end_step;
    be->get_state = pa_get_state; be->set_state = pa_set_state;
    be->reset_times = pa_reset_times; be->times = pa_times;
    be->device = pa_device; be->host_threads = pa_host_threads;
    be->resample_mode = pa_resample_mode; be->teardown = pa_teardown;
}

#endif /* PF_BACKEND_ACC_H */
