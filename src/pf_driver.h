/*
 * pf_driver.h - back-end independent tracker driver: CLI, world simulation,
 * filter control flow, per-update latency, CSV, and a stage-by-stage
 * self-test that runs two back ends in lock step.
 *
 * The CLI and the first 22 CSV columns are those of src/pf_track.c, so the
 * rows can be read by the existing scripts. Extra columns (after
 * resample_mode):
 *
 *   backend        cpu-omp | cuda | (openacc)
 *   device         "cpu" or the GPU name
 *   precision      fp64 | fp32
 *   transfer       resident (particles stay on the device) |
 *                  step     (naive port: particles H->D and D->H every update)
 *   t_setup        s, allocation + context + one-off upload + warm-up
 *                  (NOT in t_total, like pf_track which has no setup)
 *   h2d_s, d2h_s   s, event-timed host<->device copies inside t_total
 *   h2d_mb, d2h_mb MB moved inside t_total
 *   cycle_p50_ms, cycle_p99_ms   per-update latency percentiles
 *   impact_x, impact_y           predicted mean impact point (m)
 *
 * With --fragments K > 0 (debris footprint stage, src/pf_debris.h) the
 * columns of PF_DEBRIS_CSV_HEADER follow; `--header` then has to be given
 * together with --fragments to print them. With the stage off (default)
 * the CLI, the rows and the header are exactly those without the stage.
 * The stage runs inside the update, right after the impact stage, so its
 * time is in cycle_*_ms / deadline_frac and t_total (and in t_debris);
 * --debris-out files are written after the clocks have stopped.
 *
 * Stage columns t_predict ... t_impact: CPU = wall time per stage (as in
 * pf_track). GPU = device time between cudaEvents around each stage's
 * kernels; copies are in h2d_s / d2h_s, and the host's share (launch
 * overhead, synchronisation) is t_total - stages - copies.
 * cycle_*_ms and deadline_frac are host wall-clock times per update,
 * measured after the update's results are back on the host.
 */
#ifndef PF_DRIVER_H
#define PF_DRIVER_H

#include "pf_backend.h"
#include "pf_debris.h"

typedef struct {
    long n_particles;
    int steps, n_radars, impact_every;
    long ensemble;
    uint64_t seed;
    const char *label;
    int par_resample;            /* CPU back end only                 */
    int transfer_step;           /* GPU back ends only                */
    int selftest;                /* >0: lock-step self-test, this many updates */
    PfDebrisCfg debris;          /* debris stage; debris.K = 0: off      */
    const char *debris_out;      /* fragment impacts of the last evaluation */
    int debris_verify;           /* compare debris sums with impact sums */
} PfOpts;

static void pf_usage(const char *p) {
    fprintf(stderr,
        "usage: %s [--particles N] [--steps S] [--radars R] [--ensemble M]\n"
        "          [--impact-every K] [--seed X] [--label TEXT]\n"
        "          [--resample serial|parallel] [--transfer resident|step]\n"
        "          [--selftest UPDATES] [--header]\n%s", p, PF_DEBRIS_USAGE);
}

static const char *PF_CSV_HEADER =
    "label,threads,particles,steps,radars,ensemble,impact_every,seed,"
    "t_total,t_predict,t_weight,t_resample,t_impact,n_resample,"
    "cycle_mean_ms,cycle_max_ms,deadline_frac,"
    "rmse_pos_m,final_pos_err_m,impact_err_m,impact_spread_m,resample_mode,"
    "backend,device,precision,transfer,t_setup,h2d_s,d2h_s,h2d_mb,d2h_mb,"
    "cycle_p50_ms,cycle_p99_ms,impact_x,impact_y";

/* 0 = run, 1 = usage error, 2 = header printed */
static int pf_parse(int argc, char **argv, PfOpts *o) {
    o->n_particles = 100000; o->steps = 200; o->n_radars = 3; o->impact_every = 10;
    o->ensemble = 2000; o->seed = 12345; o->label = "run";
    o->par_resample = 1; o->transfer_step = 0; o->selftest = 0;
    pf_debris_defaults(&o->debris); o->debris_out = NULL; o->debris_verify = 0;
    int header = 0;
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (!strcmp(a, "--header")) { header = 1; continue; }
        int dr = pf_debris_parse_arg(argc, argv, &i, &o->debris, &o->debris_out, &o->debris_verify);
        if (dr < 0) { pf_usage(argv[0]); return 1; }
        if (dr > 0) continue;
        if (i + 1 >= argc) { pf_usage(argv[0]); return 1; }
        if      (!strcmp(a, "--particles"))    o->n_particles  = atol(argv[++i]);
        else if (!strcmp(a, "--steps"))        o->steps        = atoi(argv[++i]);
        else if (!strcmp(a, "--radars"))       o->n_radars     = atoi(argv[++i]);
        else if (!strcmp(a, "--ensemble"))     o->ensemble     = atol(argv[++i]);
        else if (!strcmp(a, "--impact-every")) o->impact_every = atoi(argv[++i]);
        else if (!strcmp(a, "--seed"))         o->seed = strtoull(argv[++i], 0, 10);
        else if (!strcmp(a, "--label"))        o->label = argv[++i];
        else if (!strcmp(a, "--selftest"))     o->selftest = atoi(argv[++i]);
        else if (!strcmp(a, "--resample")) {
            const char *v = argv[++i];
            if      (!strcmp(v, "serial"))   o->par_resample = 0;
            else if (!strcmp(v, "parallel")) o->par_resample = 1;
            else { pf_usage(argv[0]); return 1; }
        }
        else if (!strcmp(a, "--transfer")) {
            const char *v = argv[++i];
            if      (!strcmp(v, "resident")) o->transfer_step = 0;
            else if (!strcmp(v, "step"))     o->transfer_step = 1;
            else { pf_usage(argv[0]); return 1; }
        }
        else { pf_usage(argv[0]); return 1; }
    }
    if (o->n_radars < 1 || o->n_radars > MAX_RADARS || o->n_particles < 2 ||
        o->steps < 1 || o->ensemble < 1 || o->impact_every < 1 || o->selftest < 0 ||
        !pf_debris_valid(&o->debris)) {
        pf_usage(argv[0]); return 1;
    }
    if (o->debris.members == 0) o->debris.members = o->ensemble;
    if (o->debris_verify && o->debris.K > 0 &&
        (o->debris.K != 1 || o->debris.members != o->ensemble || o->debris.dv != 0 ||
         o->debris.beta_sigma != 0 || o->debris.beta_median != 1)) {
        fprintf(stderr, "--debris-verify needs --fragments 1 --frag-dv 0 --frag-beta-sigma 0 "
                        "--frag-beta-median 1 and --debris-members = --ensemble\n");
        return 1;
    }
    if (header) {
        printf("%s%s\n", PF_CSV_HEADER, o->debris.K > 0 ? PF_DEBRIS_CSV_HEADER : "");
        return 2;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* World: truth, radars, measurements (always double), as pf_track.c   */
/* ------------------------------------------------------------------ */
typedef struct {
    double truth0[6];
    double *truth;               /* (steps+1) x 6 */
    Vec3_d radar[MAX_RADARS];
    Meas_d *meas;                /* steps x radars */
    Meas_r *meas_r;              /* same, in the tracker's precision */
    double tix, tiy;             /* true impact point */
} PfWorld;

static int pf_world_build(const PfOpts *o, PfWorld *w) {
    const int R = o->n_radars, S = o->steps;
    for (int k = 0; k < R; ++k) {
        double a = 2 * PF_PI * k / R + 0.3;
        w->radar[k].x = 40e3 * cos(a); w->radar[k].y = 40e3 * sin(a); w->radar[k].z = 0.0;
    }
    const double t0[6] = { -120e3, 10e3, 70e3, 2500.0, -150.0, -800.0 };
    memcpy(w->truth0, t0, sizeof t0);
    w->truth  = (double *)malloc(sizeof(double) * 6 * (S + 1));
    w->meas   = (Meas_d *)malloc(sizeof(Meas_d) * S * R);
    w->meas_r = (Meas_r *)malloc(sizeof(Meas_r) * S * R);
    if (!w->truth || !w->meas || !w->meas_r) { fprintf(stderr, "out of memory\n"); return 1; }
    memcpy(w->truth, t0, sizeof t0);
    for (int t = 1; t <= S; ++t) {
        memcpy(w->truth + 6 * t, w->truth + 6 * (t - 1), sizeof t0);
        for (int k = 0; k < 10; ++k) pf_rk4_d(w->truth + 6 * t, DT / 10);
        if (w->truth[6 * t + 2] <= 0) {
            fprintf(stderr, "target hit the ground at step %d; reduce --steps\n", t);
            return 1;
        }
    }
    for (int t = 1; t <= S; ++t)
        for (int k = 0; k < R; ++k) {
            uint64_t key = pf_rng_key(o->seed, S_MEAS, t, k);
            Meas_d m = pf_measure_d(w->truth + 6 * t, w->radar[k]);
            m.r  += SIG_R   * pf_gauss_d(key, 0);
            m.az += SIG_ANG * pf_gauss_d(key, 1);
            m.el += SIG_ANG * pf_gauss_d(key, 2);
            w->meas[(t - 1) * R + k] = m;
            w->meas_r[(t - 1) * R + k].r  = (real)m.r;
            w->meas_r[(t - 1) * R + k].az = (real)m.az;
            w->meas_r[(t - 1) * R + k].el = (real)m.el;
        }
    double tmp[6];
    memcpy(tmp, w->truth + 6 * S, sizeof tmp);
    w->tix = w->tiy = 0;
    pf_propagate_to_ground_d(tmp, DT_IMPACT, &w->tix, &w->tiy);
    return 0;
}

static void pf_world_free(PfWorld *w) {
    free(w->truth); free(w->meas); free(w->meas_r);
    w->truth = NULL; w->meas = NULL; w->meas_r = NULL;
}

static void pf_config_from(const PfOpts *o, const PfWorld *w, PfConfig *c) {
    memset(c, 0, sizeof *c);
    c->N = o->n_particles; c->steps = o->steps; c->n_radars = o->n_radars;
    c->ensemble = o->ensemble; c->seed = o->seed;
    c->par_resample = o->par_resample; c->transfer_step = o->transfer_step;
    for (int k = 0; k < o->n_radars; ++k) {
        c->radar[k].x = (real)w->radar[k].x; c->radar[k].y = (real)w->radar[k].y;
        c->radar[k].z = (real)w->radar[k].z;
    }
    c->meas = w->meas_r;
    /* Prior: cueing track = truth + one random offset, then spread. */
    const double psig[6] = { PRIOR_POS, PRIOR_POS, PRIOR_POS, PRIOR_VEL, PRIOR_VEL, PRIOR_VEL };
    uint64_t key = pf_rng_key(o->seed, S_TRUTHNOISE, 0, 0);
    for (int i = 0; i < 6; ++i) {
        c->prior[i] = (real)(w->truth0[i] + psig[i] * pf_gauss_d(key, i));
        c->psig[i]  = (real)psig[i];
    }
    c->inv_r2 = (real)(1.0 / (SIG_R * SIG_R));
    c->inv_a2 = (real)(1.0 / (SIG_ANG * SIG_ANG));
    c->qv = (real)(SIG_ACC * DT);
    c->qp = (real)(0.5 * SIG_ACC * DT * DT);
    c->h_opt = pow(4.0 / (o->n_particles * (6 + 2.0)), 1.0 / (6 + 4.0));
}

static int pf_cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
/* nearest-rank percentile of a sorted array */
static double pf_pct(const double *s, int n, double q) {
    int k = (int)ceil(q * n) - 1;
    if (k < 0) k = 0;
    if (k >= n) k = n - 1;
    return s[k];
}

static void pf_csv_field(char *dst, size_t n, const char *src) {
    size_t i = 0;
    for (; src[i] && i + 1 < n; ++i) dst[i] = (src[i] == ',' || src[i] == '\n') ? ' ' : src[i];
    dst[i] = 0;
}

/* ------------------------------------------------------------------ */
/* One tracking run -> one CSV row on stdout, summary on stderr.       */
/* ------------------------------------------------------------------ */
static int pf_run(const PfOpts *o, PfBackend *be) {
    PfWorld W;
    if (pf_world_build(o, &W)) return 1;
    PfConfig cfg;
    pf_config_from(o, &W, &cfg);
    const long N = o->n_particles;

    const int deb_on = o->debris.K > 0;
    const PfDebrisOps *dops = be->debris;
    if (deb_on && !dops) {
        fprintf(stderr, "back end %s has no debris stage (--fragments)\n", be->name);
        pf_world_free(&W); return 1;
    }
    double s0 = pf_wtime();
    if (be->setup(be->ctx, &cfg)) { pf_world_free(&W); return 1; }
    if (deb_on && dops->setup(be->ctx, dops->dctx, &cfg, &o->debris, o->debris_out != NULL)) {
        be->teardown(be->ctx); pf_world_free(&W); return 1;
    }
    double t_setup = pf_wtime() - s0;
    be->reset_times(be->ctx);
    PfDebrisOut dout;
    pf_debris_out_init(&dout);
    double t_deb = 0, t_deb_dev = 0, deb_ms_max = 0;
    int n_deb = 0;
    long ver_n = 0, ver_bad = 0;

    double *cyc_ms = (double *)malloc(sizeof(double) * o->steps);
    double cyc_sum = 0, cyc_max = 0, se_sum = 0, final_err = 0;
    double last_ix = 0, last_iy = 0, last_spread = 0;
    int n_res = 0, n_ok = 0, rc = 0;

    double t0 = pf_wtime();
    be->init(be->ctx);
    for (int t = 1; t <= o->steps; ++t) {
        double c0 = pf_wtime();
        be->predict(be->ctx, t);
        PfWeightOut wo;
        be->weight(be->ctx, t, &wo);
        if (!(wo.maxlw > -INFINITY && wo.maxlw < INFINITY)) {
            fprintf(stderr, "filter collapsed at step %d (all weights zero)\n", t);
            rc = 2; break;
        }
        int resampled = wo.ess < 0.5 * N;
        if (resampled) {
            double u0 = pf_u01_d(pf_rng_key(o->seed, S_RESAMPLE, t, 0), 0) / N;
            be->resample(be->ctx, t, u0);
            ++n_res;
        }
        if (t % o->impact_every == 0 || t == o->steps) {
            PfImpactOut io;
            be->impact(be->ctx, t, resampled, &io);
            if (io.hit > 0) {
                last_ix = io.sx / io.hit; last_iy = io.sy / io.hit;
                double vx = io.sxx / io.hit - last_ix * last_ix;
                double vy = io.syy / io.hit - last_iy * last_iy;
                last_spread = sqrt((vx > 0 ? vx : 0) + (vy > 0 ? vy : 0));
            }
            if (deb_on) {
                double d0 = pf_wtime();
                dops->run(be->ctx, dops->dctx, t, resampled,
                          o->debris_out != NULL && t == o->steps, &dout);
                double dt = pf_wtime() - d0;
                t_deb += dt; t_deb_dev += dout.dev_s; ++n_deb;
                if (1e3 * dt > deb_ms_max) deb_ms_max = 1e3 * dt;
                if (o->debris_verify) {      /* exact: K = 1, no spread */
                    ++ver_n;
                    if (!(dout.sum[DS_HIT] == io.hit && dout.sum[DS_SX] == io.sx &&
                          dout.sum[DS_SY] == io.sy && dout.sum[DS_SXX] == io.sxx &&
                          dout.sum[DS_SYY] == io.syy)) ++ver_bad;
                }
            }
        }
        be->end_step(be->ctx);
        double cyc = 1e3 * (pf_wtime() - c0);
        cyc_ms[t - 1] = cyc;
        cyc_sum += cyc; if (cyc > cyc_max) cyc_max = cyc;
        if (cyc <= DEADLINE_MS) ++n_ok;

        const double *tr = W.truth + 6 * t;
        double e2 = (wo.mx - tr[0]) * (wo.mx - tr[0]) + (wo.my - tr[1]) * (wo.my - tr[1]) +
                    (wo.mz - tr[2]) * (wo.mz - tr[2]);
        se_sum += e2;
        if (t == o->steps) final_err = sqrt(e2);
    }
    double t_total = pf_wtime() - t0;

    if (rc == 0) {
        PfTimes tm;
        be->times(be->ctx, &tm);
        qsort(cyc_ms, o->steps, sizeof(double), pf_cmp_double);
        double p50 = pf_pct(cyc_ms, o->steps, 0.50), p99 = pf_pct(cyc_ms, o->steps, 0.99);
        double imp_err = hypot(last_ix - W.tix, last_iy - W.tiy);
        char dev[128];
        pf_csv_field(dev, sizeof dev, be->device(be->ctx));
        printf("%s,%d,%ld,%d,%d,%ld,%d,%llu,"
               "%.6f,%.6f,%.6f,%.6f,%.6f,%d,"
               "%.3f,%.3f,%.4f,%.2f,%.2f,%.2f,%.2f,%s,"
               "%s,%s,%s,%s,%.6f,%.6f,%.6f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f",
               o->label, be->host_threads(be->ctx), N, o->steps, o->n_radars, o->ensemble,
               o->impact_every, (unsigned long long)o->seed,
               t_total, tm.stage[ST_PREDICT], tm.stage[ST_WEIGHT], tm.stage[ST_RESAMPLE],
               tm.stage[ST_IMPACT], n_res,
               cyc_sum / o->steps, cyc_max, (double)n_ok / o->steps,
               sqrt(se_sum / o->steps), final_err, imp_err, last_spread,
               be->resample_mode(be->ctx),
               be->name, dev, PF_PREC, o->transfer_step ? "step" : "resident",
               t_setup, tm.h2d, tm.d2h, tm.h2d_bytes / 1e6, tm.d2h_bytes / 1e6,
               p50, p99, last_ix, last_iy);
        PfDebrisStats ds;
        if (deb_on) {
            const PfDebrisCfg *dc = &o->debris;
            pf_debris_stats(&dout, dc->members, dc->K, dc->n_zones, &ds);
            char zs[512], zf[512], za[512];
            pf_debris_zone_field(zs, sizeof zs, dc, NULL);
            pf_debris_zone_field(zf, sizeof zf, dc, ds.p_frag);
            pf_debris_zone_field(za, sizeof za, dc, ds.p_any);
            printf(",%d,%ld,%s,%.6g,%.6g,%.6g,%.6g,%.6f,%.6f,%d,%.3f,%.0f,%.4f,%.2f,%.2f,"
                   "%.2f,%.2f,%.2f,%.4f,%.1f,%.1f,%.1f,%.1f,%.3f,%.3f,%.3f,%.3f,%s,%s,%s",
                   dc->K, dc->members, dc->mode == PFD_Q ? "q" : "alt", dc->trigger,
                   dc->beta_median, dc->beta_sigma, dc->dv, t_deb, t_deb_dev, n_deb, deb_ms_max,
                   ds.hits, ds.intact_frac, ds.mx, ds.my, ds.a95, ds.b95, ds.angle_deg,
                   ds.area_km2, ds.xmin, ds.xmax, ds.ymin, ds.ymax, ds.toa_mean, ds.toa_sd,
                   ds.toa_min, ds.toa_max, zs, zf, za);
        }
        printf("\n");
        fflush(stdout);
        fprintf(stderr,
            "[%s %s %s] N=%ld steps=%d radars=%d ensemble=%ld transfer=%s resample=%s\n"
            "  total %.3f s (setup %.3f s, not included) | predict %.3f | weight %.3f | "
            "resample %.3f (%d x) | impact %.3f | h2d %.4f | d2h %.4f\n"
            "  cycle mean %.2f ms, p50 %.2f, p99 %.2f, max %.2f ms, %.1f%% within %.0f ms\n"
            "  pos RMSE %.1f m, final %.1f m | impact (%.1f, %.1f) err %.1f m, spread %.1f m "
            "(true impact %.0f, %.0f)\n",
            be->name, dev, PF_PREC, N, o->steps, o->n_radars, o->ensemble,
            o->transfer_step ? "step" : "resident", be->resample_mode(be->ctx),
            t_total, t_setup, tm.stage[0], tm.stage[1], tm.stage[2], n_res, tm.stage[3],
            tm.h2d, tm.d2h,
            cyc_sum / o->steps, p50, p99, cyc_max, 100.0 * n_ok / o->steps, DEADLINE_MS,
            sqrt(se_sum / o->steps), final_err, last_ix, last_iy, imp_err, last_spread,
            W.tix, W.tiy);
        if (deb_on) {
            const PfDebrisCfg *dc = &o->debris;
            fprintf(stderr,
                "  debris: K=%d x M=%ld fragments, break-up at %s %.6g | %d evaluations, %.3f s "
                "(device %.3f s), max %.2f ms\n"
                "  footprint: mean (%.1f, %.1f), 95%% ellipse %.0f x %.0f m at %.1f deg "
                "(%.3f km^2), intact %.1f%% | arrival in %.2f s (sd %.2f, %.2f..%.2f)\n",
                dc->K, dc->members, dc->mode == PFD_Q ? "q" : "alt", dc->trigger, n_deb, t_deb,
                t_deb_dev, deb_ms_max, ds.mx, ds.my, ds.a95, ds.b95, ds.angle_deg, ds.area_km2,
                100 * ds.intact_frac, ds.toa_mean, ds.toa_sd, ds.toa_min, ds.toa_max);
            for (int z = 0; z < dc->n_zones; ++z)
                fprintf(stderr, "  zone %d (%.0f, %.0f, r %.0f m): fragments %.4f%%, "
                        "P(any debris) %.4f\n", z, dc->zx[z], dc->zy[z], dc->zr[z],
                        100 * ds.p_frag[z], ds.p_any[z]);
            if (o->debris_verify) {
                fprintf(stderr, "DEBRIS_VERIFY: %s (%ld of %ld evaluations with sums "
                        "different from the impact stage)\n", ver_bad ? "FAIL" : "PASS",
                        ver_bad, ver_n);
                if (ver_bad) rc = 4;
            }
            if (o->debris_out) {
                const long MK = dc->members * dc->K;
                double *pts = (double *)malloc(sizeof(double) * 4 * MK);
                FILE *fo = pts ? fopen(o->debris_out, "w") : NULL;
                if (!fo) {
                    fprintf(stderr, "cannot write %s\n", o->debris_out);
                    rc = 1;
                } else {
                    dops->points(be->ctx, dops->dctx, pts);
                    fprintf(fo, "# debris fragments, last evaluation (update %d); trigger %s %.6g; "
                            "true impact %.2f %.2f\n", o->steps,
                            dc->mode == PFD_Q ? "q" : "alt", dc->trigger, W.tix, W.tiy);
                    fprintf(fo, "member,k,x,y,toa_s,beta\n");
                    for (long j = 0; j < MK; ++j) {
                        if (pts[4 * j] != pts[4 * j]) continue;      /* lost (NaN) */
                        fprintf(fo, "%ld,%ld,%.3f,%.3f,%.4f,%.2f\n", j / dc->K, j % dc->K,
                                pts[4 * j], pts[4 * j + 1], pts[4 * j + 2], pts[4 * j + 3]);
                    }
                    fclose(fo);
                }
                free(pts);
            }
        }
    }
    if (deb_on) dops->teardown(dops->dctx);
    be->teardown(be->ctx);
    free(cyc_ms);
    pf_world_free(&W);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Self-test: two back ends in lock step, compared after every stage.  */
/* After each comparison the test back end is reset to the reference   */
/* state, so every stage is checked on identical inputs and rounding   */
/* differences cannot accumulate.                                      */
/* ------------------------------------------------------------------ */
typedef struct { double max_err; long n_bad; long n_cmp; } PfDiff;

/* state: per component |a-b| / max(|b|,1); "bad" = above tol */
static void pf_diff_state(const State *a, const State *b, long N, double tol, PfDiff *d) {
    for (long i = 0; i < N; ++i) {
        int bad = 0;
        for (int c = 0; c < 6; ++c) {
            double x = a[i].s[c], y = b[i].s[c];
            double e = fabs(x - y) / (fabs(y) > 1 ? fabs(y) : 1);
            if (!(e <= tol)) bad = 1;              /* also catches NaN */
            if (e > d->max_err || e != e) d->max_err = (e != e) ? INFINITY : e;
        }
        d->n_bad += bad; d->n_cmp++;
    }
}
/* weights: |a-b| / max_i(b) */
static void pf_diff_w(const double *a, const double *b, long N, double tol, PfDiff *d) {
    double mx = 0;
    for (long i = 0; i < N; ++i) if (b[i] > mx) mx = b[i];
    if (mx <= 0) mx = 1;
    for (long i = 0; i < N; ++i) {
        double e = fabs(a[i] - b[i]) / mx;
        if (!(e <= tol)) d->n_bad++;
        if (e > d->max_err || e != e) d->max_err = (e != e) ? INFINITY : e;
        d->n_cmp++;
    }
}
static void pf_diff_scalar(double a, double b, double scale, double tol, PfDiff *d) {
    double e = fabs(a - b) / (fabs(b) > scale ? fabs(b) : scale);
    if (!(e <= tol)) d->n_bad++;
    if (e > d->max_err || e != e) d->max_err = (e != e) ? INFINITY : e;
    d->n_cmp++;
}

static int pf_selftest(const PfOpts *o, PfBackend *ref, PfBackend *tst) {
#ifdef PF_FP32
    const double tol_state = 1e-4, tol_w = 1e-2, tol_imp = 1e-4, tol_rough = 1e-4;
#else
    const double tol_state = 1e-10, tol_w = 1e-9, tol_imp = 1e-9;
    /* Roughening: sd = h * sqrt(E[s^2] - E[s]^2) from 12 sums over the
       cloud. The subtraction cancels (|mean| / sd ~ 1e3 for the velocities),
       so a different summation ORDER of those sums (OpenMP vs serial, GPU
       tree vs serial) changes sd in about the 7th-9th digit and the
       roughened state by up to ~1e-9 relative (measured locally: 5-8e-10
       for serial vs 2-4 threads; 0 for serial vs serial). A wrong parent
       or a wrong RNG stream is ~1e-3 relative, so 1e-8 still separates. */
    const double tol_rough = 1e-8;
#endif
    /* A resampled particle that picked a different parent differs by ~the
       cloud spread. That can only happen where the two CDFs (different
       summation order) straddle a sampling point: allow 1e-4 of N. */
    const double max_mismatch_frac = 1e-4;
    PfOpts so = *o;
    int S = o->selftest < o->steps ? o->selftest : o->steps;
    PfWorld W;
    if (pf_world_build(&so, &W)) return 1;
    PfConfig cfg;
    pf_config_from(&so, &W, &cfg);
    const long N = o->n_particles;
    if (ref->setup(ref->ctx, &cfg) || tst->setup(tst->ctx, &cfg)) { pf_world_free(&W); return 1; }
    const int deb_on = o->debris.K > 0;
    if (deb_on) {
        if (!ref->debris || !tst->debris) {
            fprintf(stderr, "selftest: a back end has no debris stage (--fragments)\n");
            return 1;
        }
        if (ref->debris->setup(ref->ctx, ref->debris->dctx, &cfg, &o->debris, 0) ||
            tst->debris->setup(tst->ctx, tst->debris->dctx, &cfg, &o->debris, 0))
            return 1;
    }

    State *pa = (State *)malloc(sizeof(State) * N), *pb = (State *)malloc(sizeof(State) * N);
    double *wa = (double *)malloc(sizeof(double) * N), *wb = (double *)malloc(sizeof(double) * N);
    if (!pa || !pb || !wa || !wb) { fprintf(stderr, "out of memory\n"); return 1; }

    enum { C_INIT, C_PRED, C_WEIGHT_W, C_WEIGHT_OUT, C_RES_P, C_RES_W, C_IMPACT,
           C_DEBRIS, C_DEBRIS_Z, C_N };
    const char *cname[C_N] = { "init (state)", "predict (state)", "weight (w)",
                               "weight (ESS, mean)", "resample+roughen (state)",
                               "resample (w)", "impact (mean point, hits)",
                               "debris (footprint, toa)", "debris (zone counts)" };
    const int c_shown = deb_on ? C_N : C_DEBRIS;   /* stage off: table as before */
    PfDiff D[C_N];
    memset(D, 0, sizeof D);
    int n_res = 0, n_imp = 0;

    ref->init(ref->ctx); tst->init(tst->ctx);
    ref->get_state(ref->ctx, pa, wa); tst->get_state(tst->ctx, pb, wb);
    pf_diff_state(pb, pa, N, tol_state, &D[C_INIT]);
    tst->set_state(tst->ctx, pa, wa);

    for (int t = 1; t <= S; ++t) {
        ref->predict(ref->ctx, t); tst->predict(tst->ctx, t);
        ref->get_state(ref->ctx, pa, wa); tst->get_state(tst->ctx, pb, wb);
        pf_diff_state(pb, pa, N, tol_state, &D[C_PRED]);
        tst->set_state(tst->ctx, pa, wa);

        PfWeightOut ra, rb;
        ref->weight(ref->ctx, t, &ra); tst->weight(tst->ctx, t, &rb);
        if (!(ra.maxlw > -INFINITY && ra.maxlw < INFINITY)) {
            fprintf(stderr, "selftest: reference filter collapsed at step %d\n", t);
            return 1;
        }
        ref->get_state(ref->ctx, pa, wa); tst->get_state(tst->ctx, pb, wb);
        pf_diff_w(wb, wa, N, tol_w, &D[C_WEIGHT_W]);
        pf_diff_scalar(rb.ess, ra.ess, 1.0, tol_w, &D[C_WEIGHT_OUT]);
        pf_diff_scalar(rb.mx, ra.mx, 1.0, tol_state, &D[C_WEIGHT_OUT]);
        pf_diff_scalar(rb.my, ra.my, 1.0, tol_state, &D[C_WEIGHT_OUT]);
        pf_diff_scalar(rb.mz, ra.mz, 1.0, tol_state, &D[C_WEIGHT_OUT]);
        tst->set_state(tst->ctx, pa, wa);

        int resampled = ra.ess < 0.5 * N;
        if (resampled) {
            double u0 = pf_u01_d(pf_rng_key(o->seed, S_RESAMPLE, t, 0), 0) / N;
            ref->resample(ref->ctx, t, u0); tst->resample(tst->ctx, t, u0);
            ref->get_state(ref->ctx, pa, wa); tst->get_state(tst->ctx, pb, wb);
            pf_diff_state(pb, pa, N, tol_rough, &D[C_RES_P]);
            pf_diff_w(wb, wa, N, tol_w, &D[C_RES_W]);
            tst->set_state(tst->ctx, pa, wa);
            ++n_res;
        }
        if (t % o->impact_every == 0 || t == S) {
            PfImpactOut ia, ib;
            ref->impact(ref->ctx, t, resampled, &ia); tst->impact(tst->ctx, t, resampled, &ib);
            double ha = ia.hit > 0 ? ia.hit : 1, hb = ib.hit > 0 ? ib.hit : 1;
            pf_diff_scalar(ib.sx / hb, ia.sx / ha, 1.0, tol_imp, &D[C_IMPACT]);
            pf_diff_scalar(ib.sy / hb, ia.sy / ha, 1.0, tol_imp, &D[C_IMPACT]);
            pf_diff_scalar(ib.hit, ia.hit, 1.0, 0.0, &D[C_IMPACT]);
            ++n_imp;
            if (deb_on) {
                PfDebrisOut da, db;
                PfDebrisStats sa, sb;
                const PfDebrisCfg *dc = &o->debris;
                ref->debris->run(ref->ctx, ref->debris->dctx, t, resampled, 0, &da);
                tst->debris->run(tst->ctx, tst->debris->dctx, t, resampled, 0, &db);
                pf_debris_stats(&da, dc->members, dc->K, dc->n_zones, &sa);
                pf_debris_stats(&db, dc->members, dc->K, dc->n_zones, &sb);
                pf_diff_scalar(sb.hits, sa.hits, 1.0, 0.0, &D[C_DEBRIS]);
                pf_diff_scalar(sb.mx, sa.mx, 1.0, tol_imp, &D[C_DEBRIS]);
                pf_diff_scalar(sb.my, sa.my, 1.0, tol_imp, &D[C_DEBRIS]);
                pf_diff_scalar(sb.a95, sa.a95, 1.0, tol_imp, &D[C_DEBRIS]);
                pf_diff_scalar(sb.b95, sa.b95, 1.0, tol_imp, &D[C_DEBRIS]);
                pf_diff_scalar(sb.toa_mean, sa.toa_mean, 1.0, tol_imp, &D[C_DEBRIS]);
                pf_diff_scalar(sb.toa_sd, sa.toa_sd, 1.0, tol_imp, &D[C_DEBRIS]);
                pf_diff_scalar(sb.intact_frac, sa.intact_frac, 1.0, tol_imp, &D[C_DEBRIS]);
                /* zone counts (absolute): a fragment within rounding of a zone
                   edge may land on the other side; allow 1e-4 of the fragments */
                const double zlim = max_mismatch_frac * (double)dc->members * dc->K;
                for (int z = 0; z < dc->n_zones; ++z) {
                    double e1 = fabs(db.sum[DS_ZF + z] - da.sum[DS_ZF + z]);
                    double e2 = fabs(db.zany[z] - da.zany[z]);
                    double e = e1 > e2 ? e1 : e2;
                    if (!(e <= zlim)) D[C_DEBRIS_Z].n_bad++;
                    if (e > D[C_DEBRIS_Z].max_err || e != e) D[C_DEBRIS_Z].max_err = e;
                    D[C_DEBRIS_Z].n_cmp++;
                }
            }
        }
        ref->end_step(ref->ctx); tst->end_step(tst->ctx);
    }

    printf("selftest: %s vs %s (%s), N=%ld, %d updates, %d resamples, %d impact ensembles (M=%ld)\n",
           tst->name, ref->name, PF_PREC, N, S, n_res, n_imp, o->ensemble);
    printf("  tolerances: state %.0e (rel), roughened state %.0e (rel), weights %.0e (of max w), "
           "impact %.0e (rel)\n", tol_state, tol_rough, tol_w, tol_imp);
    printf("  %-28s %12s %14s\n", "stage", "max error", "out of tol");
    int fail = 0;
    for (int k = 0; k < c_shown; ++k) {
        int allow = 0;
        long lim = 0;
        if (k == C_RES_P) { lim = (long)(max_mismatch_frac * D[k].n_cmp); allow = 1; }
        int bad = allow ? D[k].n_bad > lim : D[k].n_bad > 0;
        if (k == C_RES_P && D[k].n_cmp == 0) bad = 0;
        printf("  %-28s %12.3e %8ld / %-8ld %s\n", cname[k], D[k].max_err, D[k].n_bad,
               D[k].n_cmp, D[k].n_cmp == 0 ? "(not exercised)" : bad ? "FAIL" : "ok");
        fail |= bad;
    }
    printf("  (resample+roughen allows up to %.0e x N particles with a different parent:\n"
           "   the two CDFs are summed in a different order)\n", max_mismatch_frac);
    if (deb_on)
        printf("  (debris: K=%d x M=%ld fragments; zone counts may differ by up to %.0e of them,\n"
               "   max error = largest count difference)\n", o->debris.K, o->debris.members,
               max_mismatch_frac);
    puts(fail ? "SELFTEST: FAIL" : "SELFTEST: PASS");
    if (deb_on) { ref->debris->teardown(ref->debris->dctx); tst->debris->teardown(tst->debris->dctx); }
    ref->teardown(ref->ctx); tst->teardown(tst->ctx);
    free(pa); free(pb); free(wa); free(wb);
    pf_world_free(&W);
    return fail;
}

#endif /* PF_DRIVER_H */
