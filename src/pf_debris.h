/*
 * pf_debris.h - debris footprint stage: model, per-fragment bodies shared by
 * the CPU (src/pf_debris_cpu.h) and CUDA (src/pf_track_cuda_debris.cu) back
 * ends, the back-end interface of the stage, and the host-side statistics.
 *
 * SCENARIO (ground-hazard analysis)
 *   The tracked object breaks up into fragments at a user-supplied trigger:
 *   an altitude (--breakup-alt H, m) or a dynamic pressure
 *   (--breakup-q Q, Pa). The cause is not modelled. We predict where the
 *   debris lands, the probability of debris in given ground zones, and the
 *   spread of arrival times. No interceptor or engagement is modelled.
 *
 * MODEL (at every impact update, right after the impact stage)
 *   member m = 0..M_d-1: pick a particle exactly as pf_impact_member does
 *     (same S_IMPACT draw, so for m < M the same particle as impact member m),
 *     integrate with RK4 at DT_IMPACT and the nominal BETA. After each FULL
 *     step test the trigger (z <= H, or q >= Q); break up at the end of the
 *     step that crosses it (the step is not split: the break-up instant is
 *     late by at most DT_IMPACT = 0.1 s). A member already past the trigger
 *     breaks up at its current state; one that reaches the ground first lands
 *     intact and all its K "fragments" take its impact point.
 *   fragment k = 0..K-1 of member m, RNG key (seed, S_DEBRIS, t, m*K + k):
 *     beta_k = BETA * beta_median * exp(beta_sigma * g0)   (log-normal)
 *     v     += dv * (g1, g2, g3)                           (isotropic)
 *     then RK4 at DT_IMPACT with beta_k down to z = 0, ground crossing by the
 *     same linear interpolation as the impact stage. Time of arrival counts
 *     from the evaluation update: (parent steps + fragment steps + f) * h.
 *   With K = 1, beta_median = 1, beta_sigma = 0, dv = 0 the RK4 step sequence
 *   is the impact stage's, so member m lands bit for bit where impact member
 *   m lands (--debris-verify checks the sums exactly).
 *
 * COST: phase 1 is O(M_d) parent legs, phase 2 O(M_d K) fragment legs; the
 * parallelism of phase 2 is M_d * K.
 *
 * Must compile as C11 and as C++17 (nvcc host pass): no compound literals,
 * no designated initialisers.
 */
#ifndef PF_DEBRIS_H
#define PF_DEBRIS_H

#include <ctype.h>
#include "pf_backend.h"

#define S_DEBRIS       8        /* RNG stream (after the pf_model.h enum)  */
#define PFD_MAX_ZONES  8
#define PFD_MAX_STEPS  200000   /* same cap as pf_propagate_to_ground       */
#define PFD_CHI2_95    5.991464547107979   /* chi^2_2 quantile, 95 %        */

#ifndef PF_FP32
#  define pf_deriv_b_r pf_deriv_b_d
#  define pf_rk4_b_r   pf_rk4_b_d
#  define pf_qdyn_r    pf_qdyn_d
#endif

enum { PFD_ALT = 0, PFD_Q = 1 };

/* Stage configuration (host). K = 0: stage off. */
typedef struct {
    int K;                      /* fragments per member                     */
    long members;               /* M_d (0 = take --ensemble)                */
    int mode;                   /* PFD_ALT | PFD_Q                          */
    double trigger;             /* m (altitude) or Pa (dynamic pressure)    */
    double beta_median, beta_sigma, dv;
    int n_zones;
    double zx[PFD_MAX_ZONES], zy[PFD_MAX_ZONES], zr[PFD_MAX_ZONES];
} PfDebrisCfg;

/* What the per-fragment bodies need, by value (kernel argument). */
typedef struct {
    int K, mode, n_zones;
    real trigger, beta_nom;
    double beta_median, beta_sigma, dv;
    double zx[PFD_MAX_ZONES], zy[PFD_MAX_ZONES], zr2[PFD_MAX_ZONES];
} PfDebrisParams;

/* Result of phase 1 for one member. */
enum { PFD_LOST = 0, PFD_BROKE = 1, PFD_INTACT = 2 };
typedef struct {
    real s[6];                  /* state at break-up (PFD_BROKE)            */
    real ix, iy;                /* impact point (PFD_INTACT)                */
    double toa;                 /* time of arrival (PFD_INTACT)             */
    int nb;                     /* RK4 steps taken by the parent leg        */
    int status;
} PfDebrisParent;

/* Sums over the fragments of one evaluation (what the host needs). */
enum { DS_HIT, DS_SX, DS_SY, DS_SXX, DS_SYY, DS_SXY, DS_ST, DS_STT, DS_INTACT,
       DS_ZF,                               /* + zone: fragments in zone   */
       DS_NSUM = DS_ZF + PFD_MAX_ZONES };
enum { DM_XMAX, DM_NXMIN, DM_YMAX, DM_NYMIN, DM_TMAX, DM_NTMIN, DM_NMAX };
typedef struct {
    double sum[DS_NSUM];
    double mx[DM_NMAX];         /* maxima; minima stored negated            */
    double zany[PFD_MAX_ZONES]; /* members with >= 1 fragment in the zone   */
    double dev_s;               /* device time of the stage's kernels (GPU);
                                   CPU: same as the wall time               */
} PfDebrisOut;

static inline void pf_debris_params(const PfDebrisCfg *dc, PfDebrisParams *p) {
    memset(p, 0, sizeof *p);
    p->K = dc->K; p->mode = dc->mode; p->n_zones = dc->n_zones;
    p->trigger = (real)dc->trigger; p->beta_nom = R_(BETA);
    p->beta_median = dc->beta_median; p->beta_sigma = dc->beta_sigma; p->dv = dc->dv;
    for (int z = 0; z < dc->n_zones; ++z) {
        p->zx[z] = dc->zx[z]; p->zy[z] = dc->zy[z]; p->zr2[z] = dc->zr[z] * dc->zr[z];
    }
}

/* ------------------------------------------------------------------ */
/* Per-member / per-fragment bodies (every back end calls these)       */
/* ------------------------------------------------------------------ */
PF_HD int pf_debris_triggered(const real *s, const PfDebrisParams *P) {
    if (P->mode == PFD_ALT) return s[2] <= P->trigger;
    return pf_qdyn_r(s) >= P->trigger;
}

/* Phase 1: member m -> break-up state (or intact impact). */
PF_HD void pf_debris_parent(const State *p, const double *cdf, long N, int weights_uniform,
                            uint64_t seed, int t, long m, const PfDebrisParams *P,
                            PfDebrisParent *out) {
    double u = pf_u01_d(pf_rng_key(seed, S_IMPACT, (uint64_t)t, (uint64_t)m), 0);
    long idx;
    if (weights_uniform) { idx = (long)(u * N); if (idx >= N) idx = N - 1; }
    else idx = pf_lower_bound(cdf, N, u);
    real s[6];
    for (int c = 0; c < 6; ++c) s[c] = p[idx].s[c];
    const real h = R_(DT_IMPACT);
    out->status = PFD_LOST; out->nb = 0; out->ix = out->iy = R_(0); out->toa = 0;
    if (pf_debris_triggered(s, P)) {
        for (int c = 0; c < 6; ++c) out->s[c] = s[c];
        out->status = PFD_BROKE;
        return;
    }
    for (int it = 0; it < PFD_MAX_STEPS; ++it) {
        real prev[6];
        for (int c = 0; c < 6; ++c) prev[c] = s[c];
        pf_rk4_b_r(s, h, P->beta_nom);
        if (s[2] <= R_(0.0)) {
            real f = prev[2] / (prev[2] - s[2]);
            out->ix = prev[0] + f * (s[0] - prev[0]);
            out->iy = prev[1] + f * (s[1] - prev[1]);
            out->toa = ((double)it + (double)f) * DT_IMPACT;
            out->nb = it + 1;
            out->status = PFD_INTACT;
            return;
        }
        if (pf_debris_triggered(s, P)) {
            for (int c = 0; c < 6; ++c) out->s[c] = s[c];
            out->nb = it + 1;
            out->status = PFD_BROKE;
            return;
        }
    }
}

/* Phase 2: fragment k of member m. Returns PFD_LOST (no ground within the
   step cap), PFD_BROKE (a fragment landed) or PFD_INTACT (the member landed
   before break-up; the fragment takes its impact point). */
PF_HD int pf_debris_fragment(const PfDebrisParent *par, const PfDebrisParams *P,
                             uint64_t seed, int t, long m, int k,
                             double *x, double *y, double *toa, double *beta_out) {
    if (par->status == PFD_INTACT) {
        *x = par->ix; *y = par->iy; *toa = par->toa; *beta_out = (double)P->beta_nom;
        return PFD_INTACT;
    }
    if (par->status != PFD_BROKE) return PFD_LOST;
    uint64_t key = pf_rng_key(seed, S_DEBRIS, (uint64_t)t, (uint64_t)m * (uint64_t)P->K + (uint64_t)k);
    real s[6];
    for (int c = 0; c < 6; ++c) s[c] = par->s[c];
    double g0 = (double)pf_gauss_r(key, 0);
    real beta = (real)(BETA * P->beta_median * exp(P->beta_sigma * g0));
    for (int c = 0; c < 3; ++c) s[3 + c] += (real)(P->dv * (double)pf_gauss_r(key, (uint64_t)(1 + c)));
    const real h = R_(DT_IMPACT);
    for (int it = par->nb; it < PFD_MAX_STEPS; ++it) {
        real prev[6];
        for (int c = 0; c < 6; ++c) prev[c] = s[c];
        pf_rk4_b_r(s, h, beta);
        if (s[2] <= R_(0.0)) {
            real f = prev[2] / (prev[2] - s[2]);
            real ix = prev[0] + f * (s[0] - prev[0]);
            real iy = prev[1] + f * (s[1] - prev[1]);
            *x = ix; *y = iy;
            *toa = ((double)it + (double)f) * DT_IMPACT;
            *beta_out = (double)beta;
            return PFD_BROKE;
        }
    }
    return PFD_LOST;
}

/* bit z set = fragment lands in zone z */
PF_HD unsigned pf_debris_zones(double x, double y, const PfDebrisParams *P) {
    unsigned b = 0;
    for (int z = 0; z < P->n_zones; ++z) {
        double dx = x - P->zx[z], dy = y - P->zy[z];
        if (dx * dx + dy * dy <= P->zr2[z]) b |= 1u << z;
    }
    return b;
}

/* ------------------------------------------------------------------ */
/* Back-end interface of the stage (PfBackend.debris; NULL = none)     */
/* ------------------------------------------------------------------ */
typedef struct PfDebrisOps {
    void *dctx;
    /* After the back end's setup. keep_points: also allocate the per-
       fragment output (x, y, toa, beta) for --debris-out. 0 = ok. */
    int  (*setup)(void *ctx, void *dctx, const PfConfig *cfg, const PfDebrisCfg *dc,
                  int keep_points);
    /* Called right after impact() of the same update: uses its CDF when the
       weights are not uniform. Blocks until out is valid on the host.
       store_points: also fill the per-fragment output. */
    void (*run)(void *ctx, void *dctx, int t, int weights_uniform, int store_points,
                PfDebrisOut *out);
    /* Copy the per-fragment output of the last store_points run to the host:
       4 doubles per fragment (x, y, toa, beta), NaN x for a lost fragment;
       fragment j = m*K + k. */
    void (*points)(void *ctx, void *dctx, double *dst);
    void (*teardown)(void *dctx);
} PfDebrisOps;

/* ------------------------------------------------------------------ */
/* Host side: CLI, statistics, CSV                                     */
/* ------------------------------------------------------------------ */
static inline void pf_debris_defaults(PfDebrisCfg *dc) {
    memset(dc, 0, sizeof *dc);
    dc->K = 0; dc->members = 0; dc->mode = PFD_ALT; dc->trigger = 20e3;
    dc->beta_median = 0.5; dc->beta_sigma = 0.5; dc->dv = 20.0;
}

/* 1 = consumed argv[*i] (and its value), 0 = not a debris flag, -1 = error */
static inline int pf_debris_parse_arg(int argc, char **argv, int *i, PfDebrisCfg *dc,
                               const char **out_file, int *verify) {
    const char *a = argv[*i];
    if (!strcmp(a, "--debris-verify")) { *verify = 1; return 1; }
    if (strcmp(a, "--fragments") && strcmp(a, "--debris-members") && strcmp(a, "--breakup-alt") &&
        strcmp(a, "--breakup-q") && strcmp(a, "--frag-beta-median") &&
        strcmp(a, "--frag-beta-sigma") && strcmp(a, "--frag-dv") && strcmp(a, "--zone") &&
        strcmp(a, "--debris-out"))
        return 0;
    if (*i + 1 >= argc) return -1;
    const char *v = argv[++*i];
    if      (!strcmp(a, "--fragments"))        dc->K = atoi(v);
    else if (!strcmp(a, "--debris-members"))   dc->members = atol(v);
    else if (!strcmp(a, "--breakup-alt"))      { dc->mode = PFD_ALT; dc->trigger = atof(v); }
    else if (!strcmp(a, "--breakup-q"))        { dc->mode = PFD_Q;   dc->trigger = atof(v); }
    else if (!strcmp(a, "--frag-beta-median")) dc->beta_median = atof(v);
    else if (!strcmp(a, "--frag-beta-sigma"))  dc->beta_sigma = atof(v);
    else if (!strcmp(a, "--frag-dv"))          dc->dv = atof(v);
    else if (!strcmp(a, "--debris-out"))       *out_file = v;
    else if (!strcmp(a, "--zone")) {
        double x, y, r;
        if (dc->n_zones >= PFD_MAX_ZONES || sscanf(v, "%lf,%lf,%lf", &x, &y, &r) != 3 || !(r > 0))
            return -1;
        dc->zx[dc->n_zones] = x; dc->zy[dc->n_zones] = y; dc->zr[dc->n_zones] = r;
        dc->n_zones++;
    }
    return 1;
}

static inline int pf_debris_valid(const PfDebrisCfg *dc) {
    return dc->K >= 0 && dc->members >= 0 && dc->beta_median > 0 && dc->beta_sigma >= 0 &&
           dc->dv >= 0 && (long)dc->K * (dc->members > 0 ? dc->members : 1) < (1L << 40);
}

#define PF_DEBRIS_USAGE \
    "          debris stage (off unless --fragments K > 0):\n" \
    "          [--fragments K] [--debris-members M] [--breakup-alt H | --breakup-q Q]\n" \
    "          [--frag-beta-median F] [--frag-beta-sigma S] [--frag-dv V]\n" \
    "          [--zone cx,cy,r]... [--debris-out FILE] [--debris-verify]\n"

#define PF_DEBRIS_CSV_HEADER \
    ",fragments,debris_members,breakup_mode,breakup_value,frag_beta_median,frag_beta_sigma," \
    "frag_dv,t_debris,t_debris_dev,n_debris,debris_ms_max,deb_hits,deb_intact_frac," \
    "deb_mean_x,deb_mean_y,deb_ell_a95_m,deb_ell_b95_m,deb_ell_angle_deg,deb_ell_area_km2," \
    "deb_xmin,deb_xmax,deb_ymin,deb_ymax,toa_mean_s,toa_sd_s,toa_min_s,toa_max_s," \
    "zones,p_zone_frag,p_zone_any"

/* Footprint statistics of one evaluation. */
typedef struct {
    double hits, intact_frac, mx, my, a95, b95, angle_deg, area_km2;
    double xmin, xmax, ymin, ymax, toa_mean, toa_sd, toa_min, toa_max;
    double p_frag[PFD_MAX_ZONES], p_any[PFD_MAX_ZONES];
} PfDebrisStats;

static inline void pf_debris_stats(const PfDebrisOut *o, long M, int K, int n_zones, PfDebrisStats *s) {
    memset(s, 0, sizeof *s);
    const double n = o->sum[DS_HIT];
    s->hits = n;
    for (int z = 0; z < n_zones; ++z) {
        s->p_frag[z] = o->sum[DS_ZF + z] / ((double)M * K);
        s->p_any[z]  = o->zany[z] / (double)M;
    }
    if (n <= 0) return;
    s->intact_frac = o->sum[DS_INTACT] / n;
    s->mx = o->sum[DS_SX] / n; s->my = o->sum[DS_SY] / n;
    double cxx = o->sum[DS_SXX] / n - s->mx * s->mx;
    double cyy = o->sum[DS_SYY] / n - s->my * s->my;
    double cxy = o->sum[DS_SXY] / n - s->mx * s->my;
    if (cxx < 0) cxx = 0;
    if (cyy < 0) cyy = 0;
    double tr = cxx + cyy, det = cxx * cyy - cxy * cxy;
    double disc = sqrt(fmax(0.0, 0.25 * tr * tr - det));
    double l1 = 0.5 * tr + disc, l2 = 0.5 * tr - disc;
    if (l2 < 0) l2 = 0;
    s->a95 = sqrt(PFD_CHI2_95 * l1); s->b95 = sqrt(PFD_CHI2_95 * l2);
    s->angle_deg = 0.5 * atan2(2 * cxy, cxx - cyy) * 180.0 / PF_PI;   /* major axis from +x */
    s->area_km2 = PF_PI * s->a95 * s->b95 / 1e6;
    s->xmax = o->mx[DM_XMAX]; s->xmin = -o->mx[DM_NXMIN];
    s->ymax = o->mx[DM_YMAX]; s->ymin = -o->mx[DM_NYMIN];
    s->toa_mean = o->sum[DS_ST] / n;
    double vt = o->sum[DS_STT] / n - s->toa_mean * s->toa_mean;
    s->toa_sd = sqrt(vt > 0 ? vt : 0);
    s->toa_max = o->mx[DM_TMAX]; s->toa_min = -o->mx[DM_NTMIN];
}

/* Initial value of an output (sums 0, maxima -inf). */
static inline void pf_debris_out_init(PfDebrisOut *o) {
    memset(o, 0, sizeof *o);
    for (int k = 0; k < DM_NMAX; ++k) o->mx[k] = -INFINITY;
}

/* Accumulate one fragment into an output (CPU back end, tests). */
static inline void pf_debris_out_add(PfDebrisOut *o, int st, double x, double y, double toa,
                              unsigned zb) {
    o->sum[DS_HIT] += 1; o->sum[DS_SX] += x; o->sum[DS_SY] += y;
    o->sum[DS_SXX] += x * x; o->sum[DS_SYY] += y * y; o->sum[DS_SXY] += x * y;
    o->sum[DS_ST] += toa; o->sum[DS_STT] += toa * toa;
    if (st == PFD_INTACT) o->sum[DS_INTACT] += 1;
    for (int z = 0; z < PFD_MAX_ZONES; ++z) if (zb >> z & 1u) o->sum[DS_ZF + z] += 1;
    if (x > o->mx[DM_XMAX]) o->mx[DM_XMAX] = x;
    if (-x > o->mx[DM_NXMIN]) o->mx[DM_NXMIN] = -x;
    if (y > o->mx[DM_YMAX]) o->mx[DM_YMAX] = y;
    if (-y > o->mx[DM_NYMIN]) o->mx[DM_NYMIN] = -y;
    if (toa > o->mx[DM_TMAX]) o->mx[DM_TMAX] = toa;
    if (-toa > o->mx[DM_NTMIN]) o->mx[DM_NTMIN] = -toa;
}

/* Write the zone list ("cx:cy:r;...") or a per-zone value list into buf. */
static inline void pf_debris_zone_field(char *buf, size_t n, const PfDebrisCfg *dc, const double *v) {
    size_t used = 0;
    buf[0] = 0;
    for (int z = 0; z < dc->n_zones && used + 1 < n; ++z) {
        int w;
        if (v) w = snprintf(buf + used, n - used, "%s%.6g", z ? ";" : "", v[z]);
        else   w = snprintf(buf + used, n - used, "%s%.0f:%.0f:%.0f", z ? ";" : "",
                            dc->zx[z], dc->zy[z], dc->zr[z]);
        if (w < 0) break;
        used += (size_t)w;
    }
}

#endif /* PF_DEBRIS_H */
