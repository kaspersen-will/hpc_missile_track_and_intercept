/*
 * test_debris.c - unit tests of the debris footprint stage (src/pf_debris.h).
 *
 *   1. K = 1, no spread, nominal beta: for every member and several break-up
 *      triggers (immediate, mid-flight altitude, dynamic pressure, never) the
 *      fragment lands exactly (==) where pf_impact_member lands.
 *   2. Drag-free (beta = +inf), immediate break-up: impact point and time of
 *      arrival match the closed-form parabola. RK4 is exact for it; the only
 *      error is the linear interpolation of the ground crossing.
 *   3. Drag-free with an isotropic velocity spread dv: mean and sd of the
 *      landing points and arrival times match the first-order analytic
 *      spread within Monte Carlo error.
 *   4. Triggers: the break-up state is the first RK4 step past the threshold
 *      (altitude and dynamic pressure).
 *   5. Footprint statistics: 95 % ellipse of a known Gaussian cloud; zones.
 *   6. CPU stage, K = 1: sums of cpu_debris_run equal cpu_impact's (1 thread).
 *
 * Build (also in scripts/check_debris.sh):
 *   gcc -O3 -std=c11 -Wall -fopenmp src/test/test_debris.c -lm -o build/test_debris
 *   add -DPF_FP32 for the FP32 instance (exactness checks 1 and 6 still hold:
 *   same float operations; analytic tolerances are scaled up).
 */
#include "../pf_debris_cpu.h"

static int n_fail = 0, n_check = 0;
#define CHECK(cond, ...) do { ++n_check; if (!(cond)) { ++n_fail;                     \
    printf("  FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

#ifdef PF_FP32
#  define TOL_X 2.0      /* m: float state around 1e4..1e5 m                */
#  define TOL_T 2e-3     /* s                                                */
#else
#  define TOL_X 0.1
#  define TOL_T 1e-4
#endif

static void params(PfDebrisParams *P, int K, int mode, double trig, double med, double sig,
                   double dv) {
    PfDebrisCfg dc;
    pf_debris_defaults(&dc);
    dc.K = K; dc.members = 1; dc.mode = mode; dc.trigger = trig;
    dc.beta_median = med; dc.beta_sigma = sig; dc.dv = dv;
    pf_debris_params(&dc, P);
}

/* a particle cloud like the tracker's at the end of a run */
static void make_cloud(State *p, double *cdf, long N) {
    const double s0[6] = { -60e3, 5e3, 50e3, 2500.0, -150.0, -900.0 };
    const double sd[6] = { 200, 200, 200, 30, 30, 30 };
    double acc = 0;
    for (long i = 0; i < N; ++i) {
        uint64_t key = pf_rng_key(99, S_INIT, 0, (uint64_t)i);
        for (int c = 0; c < 6; ++c) p[i].s[c] = (real)(s0[c] + sd[c] * pf_gauss_d(key, (uint64_t)c));
        acc += 0.5 + pf_u01_d(key, 20);          /* non-uniform weights */
        cdf[i] = acc;
    }
    for (long i = 0; i < N; ++i) cdf[i] /= acc;
    cdf[N - 1] = 1.0;
}

static void test_k1_identity(void) {
    printf("1. K = 1, no spread: fragment == impact member (exact)\n");
    enum { N = 500, M = 300 };
    static State p[N];
    static double cdf[N];
    make_cloud(p, cdf, N);
    struct { int mode; double trig; const char *name; } T[] = {
        { PFD_ALT, 1e9,   "alt above (immediate)" }, { PFD_ALT, 20e3, "alt 20 km" },
        { PFD_ALT, 1.0,   "alt 1 m" },               { PFD_ALT, -1.0, "never (intact)" },
        { PFD_Q,   5e4,   "q 50 kPa" },              { PFD_Q,   1e12, "q never (intact)" } };
    for (unsigned k = 0; k < sizeof T / sizeof T[0]; ++k) {
        PfDebrisParams P;
        params(&P, 1, T[k].mode, T[k].trig, 1.0, 0.0, 0.0);
        long bad = 0, n_int = 0;
        for (int wu = 0; wu <= 1; ++wu)
            for (long m = 0; m < M; ++m) {
                double ix = 0, iy = 0, x = 0, y = 0, toa, beta;
                int a = pf_impact_member(p, cdf, N, wu, 7, 3, m, &ix, &iy);
                PfDebrisParent par;
                pf_debris_parent(p, cdf, N, wu, 7, 3, m, &P, &par);
                int b = pf_debris_fragment(&par, &P, 7, 3, m, 0, &x, &y, &toa, &beta);
                n_int += b == PFD_INTACT;
                if (!(a == 1 && b != PFD_LOST && x == ix && y == iy && beta == (double)R_(BETA))) ++bad;
            }
        CHECK(bad == 0, "%s: %ld of %d members differ", T[k].name, bad, 2 * M);
        printf("  %-24s %ld/%d members bit-identical (%ld landed intact)\n", T[k].name,
               2 * M - bad, 2 * M, n_int);
    }
}

/* closed form, no drag: z0 + vz t - g t^2 / 2 = 0 */
static double t_star(const double *s) {
    return (s[5] + sqrt(s[5] * s[5] + 2 * G0 * s[2])) / G0;
}

static void test_dragfree(void) {
    printf("2. drag-free, immediate break-up: impact point and arrival vs closed form\n");
    State p[1];
    const double s0[6] = { -60e3, 5e3, 50e3, 2500.0, -150.0, -900.0 };
    for (int c = 0; c < 6; ++c) p[0].s[c] = (real)s0[c];
    double cdf[1] = { 1.0 };
    PfDebrisParams P;
    params(&P, 1, PFD_ALT, 1e9, INFINITY, 0.0, 0.0);
    PfDebrisParent par;
    pf_debris_parent(p, cdf, 1, 1, 1, 1, 0, &P, &par);
    double x, y, toa, beta;
    int st = pf_debris_fragment(&par, &P, 1, 1, 0, 0, &x, &y, &toa, &beta);
    double s[6];
    for (int c = 0; c < 6; ++c) s[c] = (double)p[0].s[c];
    double ts = t_star(s), xs = s[0] + s[3] * ts, ys = s[1] + s[4] * ts;
    /* interpolation bound: g h^2 / (8 |vz|) in time */
    double vz_end = s[5] - G0 * ts;
    double dt_b = G0 * DT_IMPACT * DT_IMPACT / (8 * fabs(vz_end));
    printf("  closed form t* = %.6f s, (%.3f, %.3f) m | RK4: t = %.6f s, (%.3f, %.3f) m\n",
           ts, xs, ys, toa, x, y);
    printf("  interpolation bound %.2e s (%.3f m along track)\n", dt_b, dt_b * hypot(s[3], s[4]));
    CHECK(st == PFD_BROKE && par.nb == 0, "status %d nb %d", st, par.nb);
    CHECK(fabs(toa - ts) <= dt_b + TOL_T, "toa %.9f vs %.9f", toa, ts);
    CHECK(hypot(x - xs, y - ys) <= dt_b * hypot(s[3], s[4]) + TOL_X, "point off by %.4f m",
          hypot(x - xs, y - ys));
}

static void test_dv_spread(void) {
    printf("3. drag-free, velocity spread: landing mean / sd vs first-order analytic\n");
    const int K = 40000;
    const double sig = 20.0;
    State p[1];
    const double s0[6] = { -60e3, 5e3, 50e3, 2500.0, -150.0, -900.0 };
    for (int c = 0; c < 6; ++c) p[0].s[c] = (real)s0[c];
    double cdf[1] = { 1.0 };
    PfDebrisParams P;
    params(&P, K, PFD_ALT, 1e9, INFINITY, 0.0, sig);
    PfDebrisParent par;
    pf_debris_parent(p, cdf, 1, 1, 5, 2, 0, &P, &par);
    double s[6];
    for (int c = 0; c < 6; ++c) s[c] = (double)p[0].s[c];
    double mx = 0, my = 0, mt = 0, qx = 0, qy = 0, qt = 0;
    for (int k = 0; k < K; ++k) {
        double x, y, toa, beta;
        pf_debris_fragment(&par, &P, 5, 2, 0, k, &x, &y, &toa, &beta);
        mx += x; my += y; mt += toa; qx += x * x; qy += y * y; qt += toa * toa;
    }
    mx /= K; my /= K; mt /= K;
    double sx = sqrt(qx / K - mx * mx), sy = sqrt(qy / K - my * my), st = sqrt(qt / K - mt * mt);
    double ts = t_star(s), D = sqrt(s[5] * s[5] + 2 * G0 * s[2]);
    double ex = sig * sqrt(ts * ts + s[3] * s[3] * ts * ts / (D * D));
    double ey = sig * sqrt(ts * ts + s[4] * s[4] * ts * ts / (D * D));
    double et = sig * ts / D;
    /* second order: E[t*] shifts by sig^2 / 2 * (d2 t* / d vz2) = sig^2 z0 / D^3 */
    double e2t = sig * sig * s[2] / (D * D * D);
    double ext = s[0] + s[3] * (ts + e2t), eyt = s[1] + s[4] * (ts + e2t);
    printf("  sd x %.2f (analytic %.2f), sd y %.2f (%.2f), sd toa %.4f (%.4f) s\n", sx, ex, sy, ey, st, et);
    printf("  mean x %.2f (%.2f), mean y %.2f (%.2f), mean toa %.4f (%.4f)\n", mx, ext, my, eyt, mt, ts + e2t);
    const double se = 1.0 / sqrt((double)K);
    CHECK(fabs(sx / ex - 1) < 0.03 && fabs(sy / ey - 1) < 0.03 && fabs(st / et - 1) < 0.03,
          "sd ratios %.4f %.4f %.4f", sx / ex, sy / ey, st / et);
    CHECK(fabs(mx - ext) < 5 * ex * se + 1 && fabs(my - eyt) < 5 * ey * se + 1 &&
          fabs(mt - (ts + e2t)) < 5 * et * se + 1e-3, "means off");
}

static void test_triggers(void) {
    printf("4. triggers: break-up on the first step past the threshold\n");
    State p[1];
    const double s0[6] = { -60e3, 5e3, 50e3, 2500.0, -150.0, -900.0 };
    for (int c = 0; c < 6; ++c) p[0].s[c] = (real)s0[c];
    double cdf[1] = { 1.0 };
    struct { int mode; double trig; } T[] = { { PFD_ALT, 20e3 }, { PFD_Q, 8e4 } };
    for (int k = 0; k < 2; ++k) {
        PfDebrisParams P;
        params(&P, 1, T[k].mode, T[k].trig, 1.0, 0.0, 0.0);
        PfDebrisParent par;
        pf_debris_parent(p, cdf, 1, 1, 1, 1, 0, &P, &par);
        real s[6], prev[6];
        for (int c = 0; c < 6; ++c) s[c] = p[0].s[c];
        for (int it = 0; it < par.nb; ++it) {
            for (int c = 0; c < 6; ++c) prev[c] = s[c];
            pf_rk4_b_r(s, R_(DT_IMPACT), R_(BETA));
        }
        int same = 1;
        for (int c = 0; c < 6; ++c) same &= s[c] == par.s[c];
        double vb = T[k].mode == PFD_ALT ? (double)s[2] : (double)pf_qdyn_r(s);
        double vp = T[k].mode == PFD_ALT ? (double)prev[2] : (double)pf_qdyn_r(prev);
        int ok = T[k].mode == PFD_ALT ? (vb <= T[k].trig && vp > T[k].trig)
                                      : (vb >= T[k].trig && vp < T[k].trig);
        printf("  %s %.0f: break-up after %d steps (%.1f s), value %.1f, previous step %.1f\n",
               T[k].mode == PFD_ALT ? "alt" : "q", T[k].trig, par.nb, par.nb * DT_IMPACT, vb, vp);
        CHECK(par.status == PFD_BROKE && same && ok, "trigger %d", k);
    }
}

static void test_stats(void) {
    printf("5. footprint statistics: 95%% ellipse of a known cloud, zones\n");
    const long n = 200000;
    const double a = 1000, b = 200, th = 30 * PF_PI / 180, cx = 1e4, cy = -3e3;
    PfDebrisOut o;
    pf_debris_out_init(&o);
    for (long i = 0; i < n; ++i) {
        uint64_t key = pf_rng_key(3, S_DEBRIS, 0, (uint64_t)i);
        double u = a * pf_gauss_d(key, 0), v = b * pf_gauss_d(key, 1);
        double x = cx + u * cos(th) - v * sin(th), y = cy + u * sin(th) + v * cos(th);
        pf_debris_out_add(&o, PFD_BROKE, x, y, 10.0 + pf_gauss_d(key, 2), 0u);
    }
    PfDebrisStats s;
    pf_debris_stats(&o, n, 1, 0, &s);
    double ea = sqrt(PFD_CHI2_95) * a, eb = sqrt(PFD_CHI2_95) * b;
    printf("  a95 %.1f (%.1f), b95 %.1f (%.1f), angle %.2f (30), toa sd %.4f (1)\n",
           s.a95, ea, s.b95, eb, s.angle_deg, s.toa_sd);
    CHECK(fabs(s.a95 / ea - 1) < 0.01 && fabs(s.b95 / eb - 1) < 0.01 &&
          fabs(s.angle_deg - 30) < 0.5 && fabs(s.mx - cx) < 10 && fabs(s.toa_sd - 1) < 0.01,
          "ellipse");
    PfDebrisParams P;
    PfDebrisCfg dc;
    pf_debris_defaults(&dc);
    dc.n_zones = 2;
    dc.zx[0] = 0; dc.zy[0] = 0; dc.zr[0] = 100;
    dc.zx[1] = 50; dc.zy[1] = 0; dc.zr[1] = 10;
    pf_debris_params(&dc, &P);
    CHECK(pf_debris_zones(0, 0, &P) == 1u && pf_debris_zones(55, 0, &P) == 3u &&
          pf_debris_zones(100, 0, &P) == 1u && pf_debris_zones(0, 101, &P) == 0u, "zones");
}

static void test_cpu_stage_k1(void) {
    printf("6. CPU stage, K = 1, no spread: sums == cpu_impact sums\n");
    PfConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.N = 2000; cfg.ensemble = 700; cfg.seed = 11; cfg.par_resample = 1;
    static CpuCtx c;
    static CpuDebris d;
    PfBackend be;
    PfDebrisOps ops;
    pf_backend_cpu(&be, &c);
    pf_debris_cpu_attach(&be, &ops, &d);
    if (be.setup(be.ctx, &cfg)) { ++n_fail; return; }
    make_cloud(c.p, c.cdf, cfg.N);
    for (long i = 0; i < cfg.N; ++i) c.w[i] = (i ? c.cdf[i] - c.cdf[i - 1] : c.cdf[0]);
    PfDebrisCfg dc;
    pf_debris_defaults(&dc);
    dc.K = 1; dc.members = cfg.ensemble; dc.trigger = 20e3;
    dc.beta_median = 1; dc.beta_sigma = 0; dc.dv = 0;
    if (ops.setup(be.ctx, ops.dctx, &cfg, &dc, 0)) { ++n_fail; return; }
#ifdef _OPENMP
    int nt = omp_get_max_threads();
    omp_set_num_threads(1);                  /* reduction order = serial order */
#endif
    for (int wu = 0; wu <= 1; ++wu) {
        PfImpactOut io;
        PfDebrisOut dout;
        be.impact(be.ctx, 4, wu, &io);
        ops.run(be.ctx, ops.dctx, 4, wu, 0, &dout);
        CHECK(dout.sum[DS_HIT] == io.hit && dout.sum[DS_SX] == io.sx && dout.sum[DS_SY] == io.sy &&
              dout.sum[DS_SXX] == io.sxx && dout.sum[DS_SYY] == io.syy,
              "weights_uniform=%d: sums differ", wu);
        printf("  weights_uniform=%d: hits %.0f, sum x %.17g (impact %.17g)\n", wu,
               dout.sum[DS_HIT], dout.sum[DS_SX], io.sx);
    }
#ifdef _OPENMP
    omp_set_num_threads(nt);
#endif
    ops.teardown(ops.dctx);
    be.teardown(be.ctx);
}

int main(void) {
    printf("test_debris (%s)\n", PF_PREC);
    test_k1_identity();
    test_dragfree();
    test_dv_spread();
    test_triggers();
    test_stats();
    test_cpu_stage_k1();
    printf("%d checks, %d failed\n%s\n", n_check, n_fail, n_fail ? "TEST_DEBRIS: FAIL" : "TEST_DEBRIS: PASS");
    return n_fail ? 1 : 0;
}
