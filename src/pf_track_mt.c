/*
 * pf_track_mt.c - several independent targets on rank groups (decision O2,
 * option B): "how many objects can be tracked within the deadline".
 *
 * PROBLEM. K independent ballistic objects fly at the same time. Every radar
 * measures every object at 10 Hz and the measurements arrive already
 * labelled by object (known association, no data-association step). Each
 * object has its own particle filter and impact ensemble, exactly the
 * filter of pf_track_mpi.c.
 *
 * SCENARIO. Target 0 is the pf_track scenario (same initial state, same
 * seed), so --targets 1 reproduces pf_track_mpi. Target k >= 1 gets
 *   - its own RNG seed  rng_key(seed, S_MT_SEED, k, 0): measurements, prior,
 *     particles, process noise, resampling and ensemble draws all differ;
 *   - its own launch state from rng_key(seed, S_MT_SCEN, k, attempt):
 *     bearing uniform in [0, 2pi), ground range 100-140 km from the defended
 *     point, altitude 60-80 km, horizontal speed 2-3 km/s pointing at the
 *     defended point +-10 deg, vertical speed -600..-1000 m/s.
 *     A draw is rejected (attempt + 1) if the object would reach the ground
 *     within --steps or its impact point cannot be computed, so every object
 *     stays airborne for the whole run. Deterministic in (seed, k), so the
 *     objects do not depend on P, R or the thread count.
 *
 * DECOMPOSITION. MPI_COMM_WORLD (P ranks) is split with MPI_Comm_split into
 * G = P / R groups of R consecutive ranks (--ranks-per-target R, default P).
 * Target k belongs to group k mod G (round robin; when G does not divide K
 * some groups hold one target more, reported as targets_per_group_max/min).
 * Inside a group the targets are processed one after the other in each
 * update, each with the distributed filter of pf_track_mpi.c running on the
 * group's sub-communicator (g_comm): particles split over the R ranks of the
 * group, OpenMP threads inside each rank, --comm blocking|overlap as there.
 * R = P, K = 1 is pf_track_mpi: the same collectives on a communicator of
 * the same size, so the deterministic columns are bit-identical
 * (scripts/check_mt.sh). R = 1 means one target per rank, no MPI inside a
 * target. With ranks placed by block, a group is node-local whenever R
 * divides the ranks per node.
 *
 * FRAMES AND THE DEADLINE. Measurements for all targets arrive together every
 * 100 ms, so an update ("frame") is finished when the slowest group has
 * finished all of its targets. After each frame one MPI_Allreduce(MAX) over
 * MPI_COMM_WORLD of the per-rank frame time (outside the timed frame; its
 * cost is the t_frame_sync column) gives every rank the frame latency =
 * max over groups, and starts the next frame together, as the next radar
 * frame would. deadline_frac = share of frames with latency <= 100 ms.
 * Per-target latency (one target's predict -> impact on its group, max over
 * the group's ranks) goes to --targets-csv.
 * --max-misses X stops the run as soon as more than X frames missed the
 * deadline (steps_done < steps then); the capacity search in
 * slurm/multitarget.sh uses X = floor(0.01 * steps): such a run can no longer
 * reach 99%, and stopping it keeps the search cheap.
 *
 * IMPACT PHASE. --impact-phase aligned (default): every target runs its impact
 * ensemble at t % impact_every == 0 and at the last step, as pf_track does,
 * so all targets' ensembles land in the same frame. staggered: target k runs
 * it at (t + k) % impact_every == 0 (target 0 unchanged, no extra final
 * ensemble), spreading the ensembles over the frames.
 *
 * CSV: the 35 columns of pf_track_mpi (aggregated over targets, see
 * CSV_HEADER_MT below and REPRODUCE.md) followed by the multi-target columns.
 *
 * Build:  mpicc -O3 -march=native -fopenmp -std=c11 src/pf_track_mt.c -lm -o build/pf_track_mt
 * Run:    OMP_NUM_THREADS=1 mpirun -np 8 ./build/pf_track_mt --particles 100000 --targets 12 --ranks-per-target 2
 *         ./build/pf_track_mt --header
 */
#define PF_MPI_NO_MAIN
#include "pf_track_mpi.c"
#undef PF_MPI_NO_MAIN

/* RNG stream ids for the multi-target scenario (pf_track.c uses 1..7). */
#define S_MT_SCEN 0x40
#define S_MT_SEED 0x41
#define MT_MAX_ATTEMPTS 1000

/* ------------------------------------------------------------------ */
/* Per-target scenario and filter state                                */
/* ------------------------------------------------------------------ */
typedef struct {
    int id;                          /* global target index k             */
    uint64_t seed;                   /* RNG seed of this target           */
    double truth0[6];
    double *truth;                   /* 6 x (steps + 1)                   */
    Meas *meas;                      /* steps x radars                    */
    double tix, tiy;                 /* true impact point                 */
    /* filter (local share of the particles) */
    State *p, *pnew;
    double *logw, *w, *cdf;
    double *lat;                     /* per-step latency on this rank, ms */
    /* accumulators */
    double t_pred, t_wt, t_res, t_imp;
    double se_sum, final_err, last_ix, last_iy, last_spread;
    long sent_total;
    int n_res;
} Target;

/* Shared by all targets of one rank's group. */
typedef struct {
    const Opts *o;
    const Vec3 *radar;
    int rank, P;                     /* rank / size inside the group       */
    long N, n, g0, M, mn;
    int overlap, staggered;
    double h_opt;
    double *part, *ebuf, *emine, *wsall, *upper_all;
    int *ecnt;
    Xchg x;
} Group;

/* Truth trajectory of target k: launch state, fine RK4 sub-steps (as
   pf_track), true impact point. Returns the number of rejected draws, or -1
   if no draw stays airborne for the whole run. */
static int mt_scenario(const Opts *o, int k, Target *T) {
    static const double base0[6] = { -120e3, 10e3, 70e3, 2500.0, -150.0, -800.0 };
    T->id = k;
    T->seed = k == 0 ? o->seed : rng_key(o->seed, S_MT_SEED, (uint64_t)k, 0);
    for (int attempt = 0; attempt < MT_MAX_ATTEMPTS; ++attempt) {
        if (k == 0) {
            if (attempt) return -1;
            memcpy(T->truth0, base0, sizeof base0);
        } else {
            uint64_t key = rng_key(o->seed, S_MT_SCEN, (uint64_t)k, (uint64_t)attempt);
            double bearing = 2 * M_PI * u01(key, 0);
            double range   = 100e3 + 40e3 * u01(key, 1);
            double alt     = 60e3 + 20e3 * u01(key, 2);
            double speed   = 2000.0 + 1000.0 * u01(key, 3);
            double heading = bearing + M_PI + (u01(key, 4) - 0.5) * (20.0 * M_PI / 180.0);
            double vz      = -(600.0 + 400.0 * u01(key, 5));
            double s0[6] = { range * cos(bearing), range * sin(bearing), alt,
                             speed * cos(heading), speed * sin(heading), vz };
            memcpy(T->truth0, s0, sizeof s0);
        }
        double *tr = T->truth;
        memcpy(tr, T->truth0, sizeof T->truth0);
        int ok = 1;
        for (int t = 1; t <= o->steps && ok; ++t) {
            memcpy(tr + 6 * t, tr + 6 * (t - 1), sizeof T->truth0);
            for (int s = 0; s < 10; ++s) rk4(tr + 6 * t, DT / 10);
            if (tr[6 * t + 2] <= 0) ok = 0;
        }
        if (!ok) continue;
        double tmp[6];
        memcpy(tmp, tr + 6 * o->steps, sizeof tmp);
        if (!propagate_to_ground(tmp, DT_IMPACT, &T->tix, &T->tiy)) continue;
        return attempt;
    }
    return -1;
}

/* Noisy labelled measurements of target T by every radar (pf_track's
   formula with the target's seed). */
static void mt_measure(const Opts *o, const Vec3 *radar, Target *T) {
    for (int t = 1; t <= o->steps; ++t)
        for (int k = 0; k < o->n_radars; ++k) {
            uint64_t key = rng_key(T->seed, S_MEAS, t, k);
            Meas m = measure(T->truth + 6 * t, radar[k]);
            m.r  += SIG_R   * gauss(key, 0);
            m.az += SIG_ANG * gauss(key, 1);
            m.el += SIG_ANG * gauss(key, 2);
            T->meas[(t - 1) * o->n_radars + k] = m;
        }
}

static const double PSIG[6] = { PRIOR_POS, PRIOR_POS, PRIOR_POS,
                                PRIOR_VEL, PRIOR_VEL, PRIOR_VEL };

/* Initial particles of the local share (timed, as in pf_track_mpi). */
static void mt_init_particles(const Group *g, Target *T) {
    double prior[6];
    { uint64_t key = rng_key(T->seed, S_TRUTHNOISE, 0, 0);
      for (int i = 0; i < 6; ++i) prior[i] = T->truth0[i] + PSIG[i] * gauss(key, i); }
    const long n = g->n, g0 = g->g0, N = g->N;
    State *p = T->p; double *w = T->w;
    const uint64_t seed = T->seed;
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) {
        uint64_t key = rng_key(seed, S_INIT, 0, g0 + i);
        for (int c = 0; c < 6; ++c) p[i].s[c] = prior[c] + PSIG[c] * gauss(key, c);
        w[i] = 1.0 / N;
    }
}

static int mt_impact_due(const Group *g, int k, int t) {
    const Opts *o = g->o;
    if (g->staggered) return (t + k) % o->impact_every == 0;
    return t % o->impact_every == 0 || t == o->steps;
}

/* One update of one target on its group: the loop body of pf_track_mpi's
   main with the group communicator, the target's seed and buffers. */
static void mt_update(Group *g, Target *T, int t) {
    const Opts *o = g->o;
    const Vec3 *radar = g->radar;
    const int rank = g->rank, P = g->P, overlap = g->overlap;
    const long N = g->N, n = g->n, g0 = g->g0, M = g->M, mn = g->mn;
    const uint64_t seed = T->seed;
    State *p = T->p, *pnew = T->pnew;
    double *logw = T->logw, *w = T->w, *cdf = T->cdf;
    double *part = g->part, *ebuf = g->ebuf, *emine = g->emine;
    double *wsall = g->wsall, *upper_all = g->upper_all;
    const double inv_r2 = 1.0 / (SIG_R * SIG_R), inv_a2 = 1.0 / (SIG_ANG * SIG_ANG);
    const double qv = SIG_ACC * DT, qp = 0.5 * SIG_ACC * DT * DT;
    const double h_opt = g->h_opt;

    double c0 = MPI_Wtime();

    /* ---- predict (local) -------------------------------------- */
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) {
        uint64_t key = rng_key(seed, S_PROC, t, g0 + i);
        double *s = p[i].s;
        rk4(s, DT);
        for (int c = 0; c < 3; ++c) {
            double nn = gauss(key, c);
            s[c]     += qp * nn;
            s[c + 3] += qv * nn;
        }
    }
    double c1 = MPI_Wtime();

    /* ---- weight: local terms + group normalisation ------------- */
    g_stage = ST_WEIGHT;
    const Meas *mt = T->meas + (t - 1) * o->n_radars;
    double maxlw = -INFINITY;
    #pragma omp parallel for schedule(static) reduction(max:maxlw)
    for (long i = 0; i < n; ++i) {
        double lw = log(w[i]);
        for (int k = 0; k < o->n_radars; ++k) {
            Meas h = measure(p[i].s, radar[k]);
            double dr = h.r - mt[k].r;
            double da = wrap_pi(h.az - mt[k].az);
            double de = h.el - mt[k].el;
            lw += -0.5 * (dr * dr * inv_r2 + (da * da + de * de) * inv_a2);
        }
        logw[i] = lw;
        if (lw > maxlw) maxlw = lw;
    }
    double w2 = 0, mx = 0, my = 0, mz = 0;
    if (overlap) {
        double ws[WS_N] = { maxlw, 0, 0, 0, 0, 0 };
        double S = 0, Q = 0, X = 0, Y = 0, Z = 0;
        if (isfinite(maxlw)) {
            #pragma omp parallel for schedule(static) reduction(+:S,Q,X,Y,Z)
            for (long i = 0; i < n; ++i) {
                double e = exp(logw[i] - maxlw);
                w[i] = e; S += e; Q += e * e;
                X += e * p[i].s[0]; Y += e * p[i].s[1]; Z += e * p[i].s[2];
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (long i = 0; i < n; ++i) w[i] = 0;
        }
        ws[WS_S] = S; ws[WS_Q] = Q; ws[WS_X] = X; ws[WS_Y] = Y; ws[WS_Z] = Z;
        if (P > 1)
            COMM(MPI_Allgather(ws, WS_N, MPI_DOUBLE, wsall, WS_N, MPI_DOUBLE, g_comm));
        else
            memcpy(wsall, ws, sizeof ws);
        double mean[3], W = 1;
        double Mx = ws_merge(wsall, P, &w2, mean, &W, upper_all);
        if (!isfinite(Mx)) {
            fprintf(stderr, "target %d: filter collapsed at step %d (all weights zero)\n", T->id, t);
            MPI_Abort(MPI_COMM_WORLD, 2);
        }
        mx = mean[0]; my = mean[1]; mz = mean[2];
        double c = isfinite(maxlw) ? exp(maxlw - Mx) / W : 0.0;
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) w[i] *= c;
    } else {
        COMM(MPI_Allreduce(MPI_IN_PLACE, &maxlw, 1, MPI_DOUBLE, MPI_MAX, g_comm));
        if (!isfinite(maxlw)) {
            fprintf(stderr, "target %d: filter collapsed at step %d (all weights zero)\n", T->id, t);
            MPI_Abort(MPI_COMM_WORLD, 2);
        }
        double wsum = 0;
        #pragma omp parallel for schedule(static) reduction(+:wsum)
        for (long i = 0; i < n; ++i) { w[i] = exp(logw[i] - maxlw); wsum += w[i]; }
        COMM(MPI_Allreduce(MPI_IN_PLACE, &wsum, 1, MPI_DOUBLE, MPI_SUM, g_comm));
        #pragma omp parallel for schedule(static) reduction(+:w2,mx,my,mz)
        for (long i = 0; i < n; ++i) {
            w[i] /= wsum;
            w2 += w[i] * w[i];
            mx += w[i] * p[i].s[0]; my += w[i] * p[i].s[1]; mz += w[i] * p[i].s[2];
        }
        double red[4] = { w2, mx, my, mz };
        COMM(MPI_Allreduce(MPI_IN_PLACE, red, 4, MPI_DOUBLE, MPI_SUM, g_comm));
        w2 = red[0]; mx = red[1]; my = red[2]; mz = red[3];
    }
    double ess = 1.0 / w2;
    double c2 = MPI_Wtime();

    /* ---- resample: distributed scan, walk, rebalance ------------ */
    g_stage = ST_RESAMPLE;
    int resampled = ess < 0.5 * N;
    double lower = -INFINITY, upper = INFINITY;
    if (resampled && overlap) {
        local_cdf(w, cdf, n, o->par_resample, part, rank ? upper_all[rank - 1] : 0.0);
        if (rank == P - 1) cdf[n - 1] = 1.0;
        double u0 = u01(rng_key(seed, S_RESAMPLE, t, 0), 0) / N;
        double mq[12], sd[6];
        T->sent_total += dist_resample_overlap(p, n, cdf, upper_all, N, u0,
                                               o->par_resample, rank, P, &g->x, pnew, mq);
        State *sw = p; p = pnew; pnew = sw;
        ++T->n_res;
        for (int c = 0; c < 6; ++c) {
            double mean = mq[c] / N, var = mq[6 + c] / N - mean * mean;
            sd[c] = h_opt * sqrt(var > 0 ? var : 0);
        }
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) {
            uint64_t key = rng_key(seed, S_ROUGH, t, g0 + i);
            for (int c = 0; c < 6; ++c) p[i].s[c] += sd[c] * gauss(key, c);
            w[i] = 1.0 / N;
        }
    } else if (resampled) {
        dist_cdf(w, cdf, n, o->par_resample, part, rank, P, &lower, &upper);
        double u0 = u01(rng_key(seed, S_RESAMPLE, t, 0), 0) / N;
        T->sent_total += dist_resample(p, n, cdf, lower, upper, N, u0,
                                       o->par_resample, rank, P, &g->x, pnew);
        State *sw = p; p = pnew; pnew = sw;
        #pragma omp parallel for schedule(static) if (o->par_resample)
        for (long i = 0; i < n; ++i) w[i] = 1.0 / N;
        ++T->n_res;

        double m0_=0,m1=0,m2=0,m3=0,m4=0,m5=0, q0=0,q1=0,q2=0,q3=0,q4=0,q5=0;
        #pragma omp parallel for schedule(static) \
            reduction(+:m0_,m1,m2,m3,m4,m5,q0,q1,q2,q3,q4,q5)
        for (long i = 0; i < n; ++i) {
            const double *s = p[i].s;
            m0_ += s[0]; m1 += s[1]; m2 += s[2]; m3 += s[3]; m4 += s[4]; m5 += s[5];
            q0 += s[0]*s[0]; q1 += s[1]*s[1]; q2 += s[2]*s[2];
            q3 += s[3]*s[3]; q4 += s[4]*s[4]; q5 += s[5]*s[5];
        }
        double mq[12] = { m0_,m1,m2,m3,m4,m5, q0,q1,q2,q3,q4,q5 }, sd[6];
        COMM(MPI_Allreduce(MPI_IN_PLACE, mq, 12, MPI_DOUBLE, MPI_SUM, g_comm));
        for (int c = 0; c < 6; ++c) {
            double mean = mq[c] / N, var = mq[6 + c] / N - mean * mean;
            sd[c] = h_opt * sqrt(var > 0 ? var : 0);
        }
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) {
            uint64_t key = rng_key(seed, S_ROUGH, t, g0 + i);
            for (int c = 0; c < 6; ++c) p[i].s[c] += sd[c] * gauss(key, c);
        }
    }
    T->p = p; T->pnew = pnew;
    double c3 = MPI_Wtime();

    /* ---- impact ensemble: gather drawn states, split propagation -- */
    double c4 = c3;
    if (mt_impact_due(g, T->id, t)) {
        g_stage = ST_IMPACT;
        int weights_uniform = resampled;
        if (!weights_uniform && overlap) {
            local_cdf(w, cdf, n, o->par_resample, part, rank ? upper_all[rank - 1] : 0.0);
            if (rank == P - 1) cdf[n - 1] = 1.0;
            lower = rank ? upper_all[rank - 1] : -INFINITY;
            upper = upper_all[rank];
        } else if (!weights_uniform)
            dist_cdf(w, cdf, n, o->par_resample, part, rank, P, &lower, &upper);
        #pragma omp parallel for schedule(static)
        for (long m = 0; m < M; ++m) {
            double u = u01(rng_key(seed, S_IMPACT, t, m), 0);
            long j = -1;
            if (weights_uniform) {
                long idx = (long)(u * N); if (idx >= N) idx = N - 1;
                if (idx >= g0 && idx < g0 + n) j = idx - g0;
            } else if (u > lower && u <= upper) {
                j = lower_bound(cdf, n, u);
            }
            if (j >= 0) memcpy(ebuf + 6 * m, p[j].s, sizeof(State));
            else        memset(ebuf + 6 * m, 0, sizeof(State));
        }
        COMM(MPI_Reduce_scatter(ebuf, emine, g->ecnt, MPI_DOUBLE, MPI_SUM, g_comm));
        double acc[5] = { 0, 0, 0, 0, 0 };
        double sx = 0, sy = 0, sxx = 0, syy = 0; long hit = 0;
        #pragma omp parallel for schedule(dynamic, 64) reduction(+:sx,sy,sxx,syy,hit)
        for (long m = 0; m < mn; ++m) {
            double s[6], ix, iy;
            memcpy(s, emine + 6 * m, sizeof s);
            if (propagate_to_ground(s, DT_IMPACT, &ix, &iy)) {
                sx += ix; sy += iy; sxx += ix * ix; syy += iy * iy; ++hit;
            }
        }
        acc[0] = sx; acc[1] = sy; acc[2] = sxx; acc[3] = syy; acc[4] = (double)hit;
        COMM(MPI_Allreduce(MPI_IN_PLACE, acc, 5, MPI_DOUBLE, MPI_SUM, g_comm));
        if (acc[4] > 0) {
            double h = acc[4];
            T->last_ix = acc[0] / h; T->last_iy = acc[1] / h;
            double vx = acc[2] / h - T->last_ix * T->last_ix;
            double vy = acc[3] / h - T->last_iy * T->last_iy;
            T->last_spread = sqrt((vx > 0 ? vx : 0) + (vy > 0 ? vy : 0));
        }
        c4 = MPI_Wtime();
    }

    T->t_pred += c1 - c0; T->t_wt += c2 - c1; T->t_res += c3 - c2; T->t_imp += c4 - c3;
    T->lat[t - 1] = 1e3 * (c4 - c0);

    const double *tr = T->truth + 6 * t;
    double e2 = (mx - tr[0]) * (mx - tr[0]) + (my - tr[1]) * (my - tr[1]) +
                (mz - tr[2]) * (mz - tr[2]);
    T->se_sum += e2;
    T->final_err = sqrt(e2);
}

/* ------------------------------------------------------------------ */
/* Report helpers                                                      */
/* ------------------------------------------------------------------ */
static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
/* q-quantile (nearest rank: smallest value with >= q of the samples <= it) */
static double quantile(const double *v, int n, double q) {
    if (n <= 0) return 0;
    double *s = malloc(sizeof(double) * n);
    memcpy(s, v, sizeof(double) * n);
    qsort(s, n, sizeof(double), cmp_dbl);
    int i = (int)ceil(q * n) - 1;
    if (i < 0) i = 0;
    if (i >= n) i = n - 1;
    double r = s[i];
    free(s);
    return r;
}

/* per-target results gathered on world rank 0 */
enum { TR_RMSE, TR_FINAL, TR_IMP, TR_SPREAD, TR_NRES, TR_SENT, TR_TIX, TR_TIY,
       TR_Z0, TR_V0, TR_SEED_REJ, TR_N };

/* The first 35 columns: pf_track_mpi's (CSV_HEADER_MPI is compiled out with
   PF_MPI_NO_MAIN; same names, same order, aggregated over targets). */
static const char *CSV_HEADER_MT_BASE =
    "label,threads,particles,steps,radars,ensemble,impact_every,seed,"
    "t_total,t_predict,t_weight,t_resample,t_impact,n_resample,"
    "cycle_mean_ms,cycle_max_ms,deadline_frac,"
    "rmse_pos_m,final_pos_err_m,impact_err_m,impact_spread_m,resample_mode,"
    "ranks,threads_per_rank,t_comm_max,t_comm_mean,"
    "t_comm_weight,t_comm_resample,t_comm_impact,t_xchg,xchg_frac,t_compute_imbalance,"
    "comm_mode,t_comm_min,t_comm_weight_min";

static const char *CSV_HEADER_MT_EXTRA =
    ",targets,ranks_per_target,groups,targets_per_group_max,targets_per_group_min,"
    "impact_phase,steps_done,cycle_p99_ms,cycle_group_imbalance,"
    "target_lat_mean_ms,target_lat_max_ms,rmse_pos_max_m,final_pos_err_max_m,"
    "impact_err_max_m,t_frame_sync";

static const char *CSV_HEADER_TARGETS =
    "label,target,group,targets,groups,ranks_per_target,threads_per_rank,particles,"
    "impact_phase,comm_mode,seed,steps_done,n_resample,rmse_pos_m,final_pos_err_m,"
    "impact_err_m,impact_spread_m,lat_mean_ms,lat_p99_ms,lat_max_ms,"
    "z0_m,speed0_ms,true_impact_x_m,true_impact_y_m";

static void mt_usage(const char *p) {
    usage(p);
    fprintf(stderr,
        "          [--targets K] [--ranks-per-target R] [--impact-phase aligned|staggered]\n"
        "          [--max-misses X] [--targets-csv FILE]\n"
        "          [--comm blocking|overlap] [--progress test|none]\n"
        "  R must divide the number of ranks; particles >= R, ensemble >= R.\n");
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */
int main(int argc, char **argv) {
    int provided, wrank, WP;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &wrank);
    MPI_Comm_size(MPI_COMM_WORLD, &WP);
    if (provided < MPI_THREAD_FUNNELED) {
        if (!wrank) fprintf(stderr, "MPI_THREAD_FUNNELED not supported\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Type_contiguous(6, MPI_DOUBLE, &T_STATE);
    MPI_Type_commit(&T_STATE);

    Opts o = { 100000, 200, 3, 10, 2000, 12345, "mt", 1 };
    int bad = 0, overlap = 0, K = 1, R = 0, staggered = 0, max_misses = -1;
    const char *tcsv = NULL;
    for (int i = 1; i < argc && !bad; ++i) {
        const char *a = argv[i];
        if (!strcmp(a, "--header")) {
            if (!wrank) printf("%s%s\n", CSV_HEADER_MT_BASE, CSV_HEADER_MT_EXTRA);
            MPI_Finalize(); return 0;
        }
        if (!strcmp(a, "--header-targets")) {
            if (!wrank) puts(CSV_HEADER_TARGETS);
            MPI_Finalize(); return 0;
        }
        if (i + 1 >= argc) { bad = 1; break; }
        if      (!strcmp(a, "--particles"))        o.n_particles  = atol(argv[++i]);
        else if (!strcmp(a, "--steps"))            o.steps        = atoi(argv[++i]);
        else if (!strcmp(a, "--radars"))           o.n_radars     = atoi(argv[++i]);
        else if (!strcmp(a, "--ensemble"))         o.ensemble     = atol(argv[++i]);
        else if (!strcmp(a, "--impact-every"))     o.impact_every = atoi(argv[++i]);
        else if (!strcmp(a, "--seed"))             o.seed = strtoull(argv[++i], 0, 10);
        else if (!strcmp(a, "--label"))            o.label = argv[++i];
        else if (!strcmp(a, "--targets"))          K = atoi(argv[++i]);
        else if (!strcmp(a, "--ranks-per-target")) R = atoi(argv[++i]);
        else if (!strcmp(a, "--max-misses"))       max_misses = atoi(argv[++i]);
        else if (!strcmp(a, "--targets-csv"))      tcsv = argv[++i];
        else if (!strcmp(a, "--resample")) {
            const char *v = argv[++i];
            if      (!strcmp(v, "serial"))   o.par_resample = 0;
            else if (!strcmp(v, "parallel")) o.par_resample = 1;
            else bad = 1;
        }
        else if (!strcmp(a, "--comm")) {
            const char *v = argv[++i];
            if      (!strcmp(v, "blocking")) overlap = 0;
            else if (!strcmp(v, "overlap"))  overlap = 1;
            else bad = 1;
        }
        else if (!strcmp(a, "--progress")) {
            const char *v = argv[++i];
            if      (!strcmp(v, "test")) g_progress = 1;
            else if (!strcmp(v, "none")) g_progress = 0;
            else bad = 1;
        }
        else if (!strcmp(a, "--impact-phase")) {
            const char *v = argv[++i];
            if      (!strcmp(v, "aligned"))   staggered = 0;
            else if (!strcmp(v, "staggered")) staggered = 1;
            else bad = 1;
        }
        else bad = 1;
    }
    if (R == 0) R = WP;
    if (bad || o.n_radars < 1 || o.n_radars > MAX_RADARS || o.n_particles < 2 ||
        o.steps < 1 || o.impact_every < 1 || K < 1 || R < 1 || R > WP || WP % R ||
        o.n_particles < R || o.ensemble < R) {
        if (!wrank) mt_usage(argv[0]);
        MPI_Finalize(); return 1;
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif

    /* ---- rank groups ------------------------------------------------ */
    const int G = WP / R, gid = wrank / R;
    MPI_Comm gcomm;
    MPI_Comm_split(MPI_COMM_WORLD, gid, wrank, &gcomm);
    g_comm = gcomm;
    int rank, P;
    MPI_Comm_rank(gcomm, &rank);
    MPI_Comm_size(gcomm, &P);
    const int nloc = K / G + (gid < K % G ? 1 : 0);     /* targets gid, gid+G, ... */
    const int tpg_max = (K + G - 1) / G, tpg_min = K / G;

    Group g;
    memset(&g, 0, sizeof g);
    g.o = &o; g.rank = rank; g.P = P;
    g.N = o.n_particles; g.g0 = g.N * rank / P; g.n = g.N * (rank + 1) / P - g.g0;
    g.M = o.ensemble;
    { long m0 = g.M * rank / P; g.mn = g.M * (rank + 1) / P - m0; }
    g.overlap = overlap; g.staggered = staggered;
    g.h_opt = pow(4.0 / (g.N * (6 + 2.0)), 1.0 / (6 + 4.0));
    const long N = g.N, n = g.n;

    Vec3 radar[MAX_RADARS];
    for (int k = 0; k < o.n_radars; ++k) {
        double a = 2 * M_PI * k / o.n_radars + 0.3;
        radar[k] = (Vec3){ 40e3 * cos(a), 40e3 * sin(a), 0.0 };
    }
    g.radar = radar;

    g.part      = malloc(sizeof(double) * (threads + 1));
    g.ebuf      = malloc(sizeof(double) * 6 * g.M);
    g.emine     = malloc(sizeof(double) * 6 * g.mn);
    g.ecnt      = malloc(sizeof(int) * P);
    g.wsall     = malloc(sizeof(double) * WS_N * P);
    g.upper_all = malloc(sizeof(double) * P);
    g.x = (Xchg){ NULL, 0, malloc(sizeof(int) * P), malloc(sizeof(int) * P),
                  malloc(sizeof(int) * P), malloc(sizeof(int) * P) };
    double *cyc_loc = malloc(sizeof(double) * o.steps);
    double *cyc     = malloc(sizeof(double) * o.steps);   /* frame latency, all ranks */
    Target *tg = calloc(nloc > 0 ? nloc : 1, sizeof(Target));
    if (!g.part || !g.ebuf || !g.emine || !g.ecnt || !g.wsall || !g.upper_all ||
        !g.x.sc || !g.x.sd || !g.x.rc || !g.x.rd || !cyc_loc || !cyc || !tg) {
        fprintf(stderr, "rank %d: out of memory\n", wrank); MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int q = 0; q < P; ++q) g.ecnt[q] = (int)(6 * (g.M * (q + 1) / P - g.M * q / P));

    /* ---- scenarios + buffers of the local targets (untimed) ---------- */
    int scen_bad = 0;
    for (int j = 0; j < nloc; ++j) {
        Target *T = &tg[j];
        T->truth = malloc(sizeof(double) * 6 * (o.steps + 1));
        T->meas  = malloc(sizeof(Meas) * o.steps * o.n_radars);
        T->p     = malloc(sizeof(State) * n);
        T->pnew  = malloc(sizeof(State) * n);
        T->logw  = malloc(sizeof(double) * n);
        T->w     = malloc(sizeof(double) * n);
        T->cdf   = malloc(sizeof(double) * n);
        T->lat   = calloc(o.steps, sizeof(double));
        if (!T->truth || !T->meas || !T->p || !T->pnew || !T->logw || !T->w || !T->cdf || !T->lat) {
            fprintf(stderr, "rank %d: out of memory (target %d of %d local, N=%ld)\n",
                    wrank, j, nloc, N);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        int k = gid + j * G;
        if (mt_scenario(&o, k, T) < 0) {
            fprintf(stderr, "target %d: no launch state stays airborne for %d steps\n", k, o.steps);
            scen_bad = 1;
        } else {
            mt_measure(&o, radar, T);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &scen_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (scen_bad) {
        if (!wrank) fprintf(stderr, "reduce --steps\n");
        MPI_Finalize(); return 1;
    }

    /* ---- timed run --------------------------------------------------- */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int j = 0; j < nloc; ++j) mt_init_particles(&g, &tg[j]);

    double t_sync = 0;
    int steps_done = 0, misses = 0;
    for (int t = 1; t <= o.steps; ++t) {
        double f0 = MPI_Wtime();
        for (int j = 0; j < nloc; ++j) mt_update(&g, &tg[j], t);
        cyc_loc[t - 1] = 1e3 * (MPI_Wtime() - f0);
        /* frame end: latency = max over all ranks (= over groups) */
        double s0 = MPI_Wtime();
        MPI_Allreduce(&cyc_loc[t - 1], &cyc[t - 1], 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        t_sync += MPI_Wtime() - s0;
        steps_done = t;
        if (cyc[t - 1] > DEADLINE_MS) ++misses;
        if (max_misses >= 0 && misses > max_misses) break;
    }
    double t_total = MPI_Wtime() - t0;

    /* ---- reductions for the report (outside the timed region) ------- */
    double t_pred = 0, t_wt = 0, t_res = 0, t_imp = 0;
    long sent_total = 0;
    for (int j = 0; j < nloc; ++j) {
        t_pred += tg[j].t_pred; t_wt += tg[j].t_wt; t_res += tg[j].t_res; t_imp += tg[j].t_imp;
        sent_total += tg[j].sent_total;
    }
    double tcomm = g_tcomm[ST_INIT] + g_tcomm[ST_WEIGHT] + g_tcomm[ST_RESAMPLE] + g_tcomm[ST_IMPACT];
    double tcompute = t_total - tcomm - t_sync;
    double loc[12] = { t_total, t_pred, t_wt, t_res, t_imp, tcomm,
                       g_tcomm[ST_WEIGHT], g_tcomm[ST_RESAMPLE], g_tcomm[ST_IMPACT],
                       g_txchg, tcompute, t_sync };
    double mxv[12], sumv[12], mnv[2];
    MPI_Reduce(loc, mxv, 12, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(loc, sumv, 12, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(loc + 5, mnv, 2, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    long sent_all = 0;
    MPI_Reduce(&sent_total, &sent_all, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    /* per-target latency (max over the group's ranks), per-group frame time,
       per-target accuracy (from group rank 0; identical on the group's ranks) */
    const int S = steps_done;
    double *lat_all = calloc((size_t)K * S, sizeof(double));
    double *gcyc    = calloc((size_t)G * S, sizeof(double));
    double *res_all = calloc((size_t)K * TR_N, sizeof(double));
    double *lat_r = wrank ? NULL : malloc(sizeof(double) * K * S);
    double *gcyc_r = wrank ? NULL : malloc(sizeof(double) * G * S);
    double *res_r = wrank ? NULL : malloc(sizeof(double) * K * TR_N);
    if (!lat_all || !gcyc || !res_all || (!wrank && (!lat_r || !gcyc_r || !res_r))) {
        fprintf(stderr, "rank %d: out of memory (report)\n", wrank); MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int j = 0; j < nloc; ++j) {
        const Target *T = &tg[j];
        memcpy(lat_all + (size_t)T->id * S, T->lat, sizeof(double) * S);
        if (rank == 0) {
            double *r = res_all + (size_t)T->id * TR_N;
            r[TR_RMSE] = sqrt(T->se_sum / S); r[TR_FINAL] = T->final_err;
            r[TR_IMP] = hypot(T->last_ix - T->tix, T->last_iy - T->tiy);
            r[TR_SPREAD] = T->last_spread; r[TR_NRES] = T->n_res;
            r[TR_TIX] = T->tix; r[TR_TIY] = T->tiy; r[TR_Z0] = T->truth0[2];
            r[TR_V0] = sqrt(T->truth0[3] * T->truth0[3] + T->truth0[4] * T->truth0[4] +
                            T->truth0[5] * T->truth0[5]);
        }
    }
    /* sent counts are per rank: sum over the whole group */
    for (int j = 0; j < nloc; ++j)
        res_all[(size_t)tg[j].id * TR_N + TR_SENT] = (double)tg[j].sent_total;
    {
        double *gmax = malloc(sizeof(double) * S);
        MPI_Allreduce(cyc_loc, gmax, S, MPI_DOUBLE, MPI_MAX, gcomm);
        if (rank == 0) memcpy(gcyc + (size_t)gid * S, gmax, sizeof(double) * S);
        free(gmax);
    }
    MPI_Reduce(lat_all, lat_r, K * S, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(gcyc, gcyc_r, G * S, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    {
        /* TR_SENT must be summed over all ranks; the rest is only set on group
           rank 0, so a SUM is exact for every field. */
        for (int j = 0; j < nloc; ++j) if (rank != 0) {
            double *r = res_all + (size_t)tg[j].id * TR_N;
            double s = r[TR_SENT]; memset(r, 0, sizeof(double) * TR_N); r[TR_SENT] = s;
        }
        MPI_Reduce(res_all, res_r, K * TR_N, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    }

    const char *comm_mode = !overlap ? "blocking" : g_progress ? "overlap" : "overlap_noprog";
    const char *phase = staggered ? "staggered" : "aligned";
    if (wrank == 0) {
        double cyc_sum = 0, cyc_max = 0; int n_ok = 0;
        for (int t = 0; t < S; ++t) {
            cyc_sum += cyc[t]; if (cyc[t] > cyc_max) cyc_max = cyc[t];
            if (cyc[t] <= DEADLINE_MS) ++n_ok;
        }
        double p99 = quantile(cyc, S, 0.99);
        /* group imbalance: per frame max / mean over the groups that hold targets */
        int Gact = K < G ? K : G;
        double gimb = 0;
        for (int t = 0; t < S; ++t) {
            double mxg = 0, sg = 0;
            for (int q = 0; q < Gact; ++q) {
                double v = gcyc_r[(size_t)q * S + t];
                sg += v; if (v > mxg) mxg = v;
            }
            gimb += sg > 0 ? mxg / (sg / Gact) : 1.0;
        }
        gimb /= S;
        double lat_sum = 0, lat_max = 0;
        for (long i = 0; i < (long)K * S; ++i) { lat_sum += lat_r[i]; if (lat_r[i] > lat_max) lat_max = lat_r[i]; }
        double rm = 0, rmx = 0, fe = 0, fex = 0, ie = 0, iex = 0, sp = 0, nres = 0;
        for (int k = 0; k < K; ++k) {
            const double *r = res_r + (size_t)k * TR_N;
            rm += r[TR_RMSE]; fe += r[TR_FINAL]; ie += r[TR_IMP]; sp += r[TR_SPREAD];
            nres += r[TR_NRES];
            if (r[TR_RMSE] > rmx) rmx = r[TR_RMSE];
            if (r[TR_FINAL] > fex) fex = r[TR_FINAL];
            if (r[TR_IMP] > iex) iex = r[TR_IMP];
        }
        int n_res = (int)nres;
        double xfrac = n_res ? (double)sent_all / ((double)N * n_res) : 0.0;
        double imb = mxv[10] / (sumv[10] / WP);
        printf("%s,%d,%ld,%d,%d,%ld,%d,%llu,"
               "%.6f,%.6f,%.6f,%.6f,%.6f,%d,"
               "%.3f,%.3f,%.4f,%.2f,%.2f,%.2f,%.2f,%s,"
               "%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%s,%.6f,%.6f,"
               "%d,%d,%d,%d,%d,%s,%d,%.3f,%.4f,%.3f,%.3f,%.2f,%.2f,%.2f,%.6f\n",
               o.label, WP * threads, N, o.steps, o.n_radars, o.ensemble, o.impact_every,
               (unsigned long long)o.seed,
               mxv[0], mxv[1], mxv[2], mxv[3], mxv[4], n_res,
               cyc_sum / S, cyc_max, (double)n_ok / S,
               rm / K, fe / K, ie / K, sp / K,
               o.par_resample ? "parallel" : "serial",
               WP, threads, mxv[5], sumv[5] / WP, mxv[6], mxv[7], mxv[8], mxv[9], xfrac, imb,
               comm_mode, mnv[0], mnv[1],
               K, R, G, tpg_max, tpg_min, phase, S, p99, gimb,
               lat_sum / ((double)K * S), lat_max, rmx, fex, iex, mxv[11]);
        fflush(stdout);
        fprintf(stderr,
            "[pf_track_mt] targets=%d ranks=%d ranks/target=%d groups=%d (targets/group %d..%d) "
            "threads/rank=%d N=%ld steps=%d/%d impact=%s comm=%s\n"
            "  total %.3f s | predict %.3f | weight %.3f | resample %.3f (%d x) | impact %.3f | frame sync %.3f\n"
            "  comm %.3f s max, %.3f mean (weight %.3f, resample %.3f, impact %.3f; rebalance %.3f)"
            " | compute imbalance %.3f\n"
            "  frame mean %.2f ms, p99 %.2f ms, max %.2f ms, %.1f%% within %.0f ms | group imbalance %.3f\n"
            "  per target: pos RMSE mean %.1f max %.1f m | impact err mean %.1f max %.1f m\n",
            K, WP, R, G, tpg_min, tpg_max, threads, N, S, o.steps, phase, comm_mode,
            mxv[0], mxv[1], mxv[2], mxv[3], n_res, mxv[4], mxv[11],
            mxv[5], sumv[5] / WP, mxv[6], mxv[7], mxv[8], mxv[9], imb,
            cyc_sum / S, p99, cyc_max, 100.0 * n_ok / S, DEADLINE_MS, gimb,
            rm / K, rmx, ie / K, iex);

        FILE *tf = NULL;
        if (tcsv) {
            tf = fopen(tcsv, "a");
            if (!tf) fprintf(stderr, "cannot open %s\n", tcsv);
            else if (ftell(tf) == 0) fprintf(tf, "%s\n", CSV_HEADER_TARGETS);
        }
        for (int k = 0; k < K; ++k) {
            const double *r = res_r + (size_t)k * TR_N, *lk = lat_r + (size_t)k * S;
            double ls = 0, lm = 0;
            for (int t = 0; t < S; ++t) { ls += lk[t]; if (lk[t] > lm) lm = lk[t]; }
            double l99 = quantile(lk, S, 0.99);
            uint64_t sk = k == 0 ? o.seed : rng_key(o.seed, S_MT_SEED, (uint64_t)k, 0);
            if (K <= 16 || k < 4)
                fprintf(stderr, "  target %3d group %3d: RMSE %7.1f m, impact err %7.1f m (spread %6.1f), "
                        "latency mean %.2f / max %.2f ms, start alt %.0f m\n",
                        k, k % G, r[TR_RMSE], r[TR_IMP], r[TR_SPREAD], ls / S, lm, r[TR_Z0]);
            if (tf)
                fprintf(tf, "%s,%d,%d,%d,%d,%d,%d,%ld,%s,%s,%llu,%d,%d,%.2f,%.2f,%.2f,%.2f,"
                        "%.3f,%.3f,%.3f,%.0f,%.1f,%.0f,%.0f\n",
                        o.label, k, k % G, K, G, R, threads, N, phase, comm_mode,
                        (unsigned long long)sk, S, (int)r[TR_NRES], r[TR_RMSE], r[TR_FINAL],
                        r[TR_IMP], r[TR_SPREAD], ls / S, l99, lm,
                        r[TR_Z0], r[TR_V0], r[TR_TIX], r[TR_TIY]);
        }
        if (K > 16) fprintf(stderr, "  (targets 4..%d: see --targets-csv)\n", K - 1);
        if (tf) fclose(tf);
    }

    for (int j = 0; j < nloc; ++j) {
        Target *T = &tg[j];
        free(T->truth); free(T->meas); free(T->p); free(T->pnew); free(T->logw);
        free(T->w); free(T->cdf); free(T->lat);
    }
    free(tg); free(cyc_loc); free(cyc); free(lat_all); free(gcyc); free(res_all);
    free(lat_r); free(gcyc_r); free(res_r);
    free(g.part); free(g.ebuf); free(g.emine); free(g.ecnt); free(g.wsall); free(g.upper_all);
    free(g.x.sbuf); free(g.x.sc); free(g.x.sd); free(g.x.rc); free(g.x.rd);
    g_comm = MPI_COMM_WORLD;
    MPI_Comm_free(&gcomm);
    MPI_Type_free(&T_STATE);
    MPI_Finalize();
    return 0;
}
