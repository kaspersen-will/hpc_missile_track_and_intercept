/*
 * pf_track_mpi.c - hybrid MPI + OpenMP version of pf_track.c.
 *
 * Decomposition (decision O1, option b): ONE target's particle set is split
 * across ranks. Rank r owns the contiguous global index range
 *     [g0, g0 + n) = [N*r/P, N*(r+1)/P)
 * and OpenMP threads split that range inside the rank. Only the master
 * thread calls MPI (MPI_THREAD_FUNNELED).
 *
 * The physics, RNG and constants are reused verbatim from pf_track.c (it is
 * #included below with its main() renamed), so the OpenMP binary and its
 * published results are unchanged.
 *
 * PER UPDATE                         COLLECTIVES
 *   predict   local only             -
 *   weight    local log-likelihood   Allreduce(MAX) max log-weight
 *                                    Allreduce(SUM) weight sum
 *                                    Allreduce(SUM) [sum w^2, w*x, w*y, w*z]
 *                                    -> global ESS and state estimate
 *   resample  (when ESS < N/2)
 *     1. two-level prefix sum: OpenMP block scan inside the rank, rank
 *        offset by MPI_Exscan(SUM) between pass 1 and pass 2 (guide 02);
 *        MPI_Exscan(MAX) of each rank's last CDF value gives every rank
 *        the exact (lower, upper] slice of the global CDF it owns, so the
 *        slices tile [0,1] without gaps or overlaps despite rounding.
 *     2. systematic resampling: the uniform u0 is a counter-based draw,
 *        identical on every rank (no broadcast needed). Each rank produces
 *        the contiguous block of OUTPUT indices whose sampling points fall
 *        in its CDF slice (OpenMP walk, as in pf_track.c).
 *     3. rebalance: output index i belongs to the rank that owns i in the
 *        balanced partition; MPI_Alltoall (counts) + MPI_Alltoallv (states)
 *        moves the copies so each rank again owns exactly N/P (+-1). The
 *        rank's own block is copied by all threads outside MPI (Alltoallv
 *        would copy it on one thread); with 1 rank no collective is called.
 *     4. roughening with GLOBAL mean/variance: Allreduce(SUM) of 12 sums.
 *   impact    (every K updates)
 *     each rank draws all M ensemble indices (counter RNG keyed on the
 *     member index) and fills the states of the draws that land on its own
 *     particles into an M x 6 buffer; MPI_Reduce_scatter(SUM) hands every
 *     rank the states of its M/P members (exactly one rank contributes a
 *     non-zero entry, so the sum is exact). Each rank propagates its block;
 *     Allreduce(SUM) of [sx, sy, sxx, syy, hits] gives mean point + spread.
 *
 * RANDOM NUMBERS: keyed on the GLOBAL particle index (g0 + i) and the global
 * ensemble member index, so the random numbers do not depend on P or on the
 * thread count. With 1 rank the run is bit-identical to pf_track at the
 * same thread count (scripts/check_mpi.sh checks this). With P > 1 results
 * differ only through floating-point summation order (CDF offsets, global
 * sums), which occasionally moves a resampling decision.
 *
 * TIMING: per-stage wall times (as pf_track) plus time spent inside MPI
 * calls, total and per stage, and the rebalance alone (t_xchg: Alltoall +
 * Alltoallv + the threaded copy of the rank's own block). Stage times
 * are reported as the max over ranks, comm time as max and mean. Per-update
 * latency is the max over ranks of each update, so the deadline metric
 * means "the slowest rank finished within 100 ms". Comm time includes time
 * spent waiting for slower ranks at the collective (load imbalance).
 *
 * Build:  mpicc -O3 -march=native -fopenmp -std=c11 src/pf_track_mpi.c -lm -o build/pf_track_mpi
 * Run:    OMP_NUM_THREADS=16 mpirun -np 2 ./build/pf_track_mpi --particles 1000000
 *         ./build/pf_track_mpi --header
 */
#define main pf_track_omp_main
#include "pf_track.c"
#undef main

#include <mpi.h>

/* ------------------------------------------------------------------ */
/* Communication timing                                                */
/* ------------------------------------------------------------------ */
enum { ST_INIT, ST_WEIGHT, ST_RESAMPLE, ST_IMPACT, ST_N };
static double g_tcomm[ST_N];          /* time inside MPI, per stage       */
static double g_txchg;                /* rebalance: counts, self copy, Alltoallv */
static int    g_stage;
#define COMM(call) do { double c0_ = MPI_Wtime(); call;                  \
                        g_tcomm[g_stage] += MPI_Wtime() - c0_; } while (0)

static MPI_Datatype T_STATE;          /* 6 contiguous doubles             */

/* ------------------------------------------------------------------ */
/* Distributed CDF                                                     */
/* ------------------------------------------------------------------ */
/* Global inclusive prefix sum of the (globally normalised) weights for the
   local particles: cdf[i] = sum_{global j <= g0+i} w_j, last global entry
   forced to 1. Two-level scan: OpenMP block sums -> MPI_Exscan offset ->
   OpenMP pass 2 starting at offset + block offset. Returns the slice
   (lower, upper] of [0,1] whose sampling points this rank owns: lower is
   the previous rank's upper, so the slices tile the interval exactly.
   part must hold omp_get_max_threads() + 1 doubles. */
static void dist_cdf(const double *w, double *cdf, long n, int parallel,
                     double *part, int rank, int P,
                     double *lower, double *upper) {
    double off = 0;
#ifdef _OPENMP
    if (parallel) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            long lo = n * tid / nt, hi = n * (tid + 1) / nt;
            double s = 0;
            for (long i = lo; i < hi; ++i) s += w[i];
            part[tid + 1] = s;
            #pragma omp barrier
            #pragma omp master
            {
                part[0] = 0;
                for (int k = 1; k <= nt; ++k) part[k] += part[k - 1];
                double tot = part[nt];
                COMM(MPI_Exscan(&tot, &off, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
                if (rank == 0) off = 0;
            }
            #pragma omp barrier
            s = off + part[tid];   /* off == 0 on rank 0: same as pf_track */
            for (long i = lo; i < hi; ++i) { s += w[i]; cdf[i] = s; }
        }
    } else
#endif
    {
        (void)part;
        cdf[0] = w[0];
        for (long i = 1; i < n; ++i) cdf[i] = cdf[i - 1] + w[i];
        double tot = cdf[n - 1];
        COMM(MPI_Exscan(&tot, &off, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
        if (rank == 0) off = 0;
        if (off != 0) for (long i = 0; i < n; ++i) cdf[i] += off;
    }
    if (rank == P - 1) cdf[n - 1] = 1.0;
    double hi = cdf[n - 1], lo = -INFINITY;
    COMM(MPI_Exscan(&hi, &lo, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD));
    if (rank == 0) lo = -INFINITY;
    *lower = lo;
    *upper = rank == P - 1 ? INFINITY : (hi > lo ? hi : lo);
}

/* first index j in [0, n) with cdf[j] >= u (clamped to n-1) */
static inline long lower_bound(const double *cdf, long n, double u) {
    long a = 0, b = n - 1;
    while (a < b) { long m = (a + b) / 2; if (cdf[m] < u) a = m + 1; else b = m; }
    return a;
}

/* smallest output index i in [0, N] with u0 + i/N > x (same arithmetic as
   the systematic walk, so the boundary is consistent with it) */
static long first_above(double x, double u0, long N) {
    long a = 0, b = N;
    while (a < b) { long m = (a + b) / 2; if (u0 + (double)m / N > x) b = m; else a = m + 1; }
    return a;
}

/* ------------------------------------------------------------------ */
/* Distributed systematic resampling + rebalance                       */
/* ------------------------------------------------------------------ */
typedef struct {
    State *sbuf; long scap;            /* send buffer (grows on demand)  */
    int *sc, *sd, *rc, *rd;            /* Alltoallv counts/displacements */
} Xchg;

/* Copy this rank's own block of the walk output (send offset sd[rank],
   length sc[rank]) to its place in pnew (receive offset rd[rank]); sc[rank]
   == rc[rank]. One contiguous memcpy per thread (static split, so at 1 rank
   the pages of pnew are first touched by the threads that use them later). */
static void copy_self(const State *out, const Xchg *x, int rank, int parallel,
                      State *pnew) {
    const State *src = out + x->sd[rank];
    State *dst = pnew + x->rd[rank];
    long len = x->sc[rank];
    #pragma omp parallel if (parallel)
    {
        int tid = 0, nt = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
        long lo = len * tid / nt, hi = len * (tid + 1) / nt;
        if (hi > lo) memcpy(dst + lo, src + lo, sizeof(State) * (hi - lo));
    }
}

/* Resample the local particles p[0..n) (global cdf slice (lower, upper])
   into pnew, which receives this rank's balanced share n_out = N*(r+1)/P -
   N*r/P. Returns the number of particles this rank sent to OTHER ranks. */
static long dist_resample(const State *p, long n, const double *cdf,
                          double lower, double upper, long N, double u0,
                          int parallel, int rank, int P, Xchg *x, State *pnew) {
    long ilo = rank == 0     ? 0 : first_above(lower, u0, N);
    long ihi = rank == P - 1 ? N : first_above(upper, u0, N);
    if (ihi < ilo) ihi = ilo;
    long m = ihi - ilo;
    if (m > x->scap) {
        free(x->sbuf);
        x->scap = m + m / 8 + 1;
        x->sbuf = malloc(sizeof(State) * x->scap);
        if (!x->sbuf) { fprintf(stderr, "out of memory (send buffer)\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    }
    State *out = x->sbuf;

    /* Walk: output k <-> global output index ilo + k. Split by output index
       (one binary search per thread), exactly as resample_systematic. */
    #pragma omp parallel if (parallel)
    {
        int tid = 0, nt = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
        long lo = m * tid / nt, hi = m * (tid + 1) / nt;
        if (lo < hi) {
            long j = lower_bound(cdf, n, u0 + (double)(ilo + lo) / N);
            for (long k = lo; k < hi; ++k) {
                double u = u0 + (double)(ilo + k) / N;
                while (j < n - 1 && cdf[j] < u) ++j;
                out[k] = p[j];
            }
        }
    }

    /* Rebalance: global output index i goes to the rank owning i. */
    long sent_away = 0;
    for (int q = 0; q < P; ++q) {
        long a = N * q / P, b = N * (q + 1) / P;
        long lo = ilo > a ? ilo : a, hi = ihi < b ? ihi : b;
        x->sc[q] = hi > lo ? (int)(hi - lo) : 0;
        if (q != rank) sent_away += x->sc[q];
    }
    x->sd[0] = 0;
    for (int q = 1; q < P; ++q) x->sd[q] = x->sd[q - 1] + x->sc[q - 1];
    double t0 = MPI_Wtime();
    if (P > 1)
        COMM(MPI_Alltoall(x->sc, 1, MPI_INT, x->rc, 1, MPI_INT, MPI_COMM_WORLD));
    else
        x->rc[0] = x->sc[0];
    x->rd[0] = 0;
    for (int q = 1; q < P; ++q) x->rd[q] = x->rd[q - 1] + x->rc[q - 1];
    long n_out = N * (rank + 1) / P - N * rank / P;
    if (x->rd[P - 1] + x->rc[P - 1] != n_out) {
        fprintf(stderr, "rank %d: rebalance receives %d, expected %ld\n",
                rank, x->rd[P - 1] + x->rc[P - 1], n_out);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    /* The rank's own block does not go through MPI: Alltoallv would copy it
       single-threaded (at 1 rank x 32 threads that copy was 34% of the run
       with 0% of the particles moving). Copy it with all threads and send
       only the off-rank blocks; displacements stay valid. */
    copy_self(out, x, rank, parallel, pnew);
    if (P > 1) {
        int keep = x->sc[rank];
        x->sc[rank] = x->rc[rank] = 0;
        COMM(MPI_Alltoallv(out, x->sc, x->sd, T_STATE, pnew, x->rc, x->rd, T_STATE,
                           MPI_COMM_WORLD));
        x->sc[rank] = x->rc[rank] = keep;
    }
    g_txchg += MPI_Wtime() - t0;
    return sent_away;
}

#ifndef PF_MPI_NO_MAIN
/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */
static const char *CSV_HEADER_MPI =
    "label,threads,particles,steps,radars,ensemble,impact_every,seed,"
    "t_total,t_predict,t_weight,t_resample,t_impact,n_resample,"
    "cycle_mean_ms,cycle_max_ms,deadline_frac,"
    "rmse_pos_m,final_pos_err_m,impact_err_m,impact_spread_m,resample_mode,"
    "ranks,threads_per_rank,t_comm_max,t_comm_mean,"
    "t_comm_weight,t_comm_resample,t_comm_impact,t_xchg,xchg_frac,t_compute_imbalance";

int main(int argc, char **argv) {
    int provided, rank, P;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    if (provided < MPI_THREAD_FUNNELED) {
        if (!rank) fprintf(stderr, "MPI_THREAD_FUNNELED not supported\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Type_contiguous(6, MPI_DOUBLE, &T_STATE);
    MPI_Type_commit(&T_STATE);

    Opts o = { 100000, 200, 3, 10, 2000, 12345, "mpi", 1 };
    int bad = 0;
    for (int i = 1; i < argc && !bad; ++i) {
        const char *a = argv[i];
        if (!strcmp(a, "--header")) { if (!rank) puts(CSV_HEADER_MPI); MPI_Finalize(); return 0; }
        if (i + 1 >= argc) { bad = 1; break; }
        if      (!strcmp(a, "--particles"))    o.n_particles  = atol(argv[++i]);
        else if (!strcmp(a, "--steps"))        o.steps        = atoi(argv[++i]);
        else if (!strcmp(a, "--radars"))       o.n_radars     = atoi(argv[++i]);
        else if (!strcmp(a, "--ensemble"))     o.ensemble     = atol(argv[++i]);
        else if (!strcmp(a, "--impact-every")) o.impact_every = atoi(argv[++i]);
        else if (!strcmp(a, "--seed"))         o.seed = strtoull(argv[++i], 0, 10);
        else if (!strcmp(a, "--label"))        o.label = argv[++i];
        else if (!strcmp(a, "--resample")) {
            const char *v = argv[++i];
            if      (!strcmp(v, "serial"))   o.par_resample = 0;
            else if (!strcmp(v, "parallel")) o.par_resample = 1;
            else bad = 1;
        }
        else bad = 1;
    }
    if (bad || o.n_radars < 1 || o.n_radars > MAX_RADARS || o.n_particles < 2 ||
        o.n_particles < P || o.steps < 1 || o.ensemble < P || o.impact_every < 1) {
        if (!rank) { usage(argv[0]); fprintf(stderr, "(also: particles >= ranks, ensemble >= ranks)\n"); }
        MPI_Finalize(); return 1;
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    const long N = o.n_particles;
    const long g0 = N * rank / P, n = N * (rank + 1) / P - g0;
    const long M = o.ensemble;
    const long m0 = M * rank / P, mn = M * (rank + 1) / P - m0;

    /* Scenario: identical on every rank (cheap, outside the timed region). */
    Vec3 radar[MAX_RADARS];
    for (int k = 0; k < o.n_radars; ++k) {
        double a = 2 * M_PI * k / o.n_radars + 0.3;
        radar[k] = (Vec3){ 40e3 * cos(a), 40e3 * sin(a), 0.0 };
    }
    double truth0[6] = { -120e3, 10e3, 70e3, 2500.0, -150.0, -800.0 };
    double *truth = malloc(sizeof(double) * 6 * (o.steps + 1));
    memcpy(truth, truth0, sizeof truth0);
    for (int t = 1; t <= o.steps; ++t) {
        memcpy(truth + 6 * t, truth + 6 * (t - 1), sizeof truth0);
        for (int k = 0; k < 10; ++k) rk4(truth + 6 * t, DT / 10);
        if (truth[6 * t + 2] <= 0) {
            if (!rank) fprintf(stderr, "target hit the ground at step %d; reduce --steps\n", t);
            MPI_Finalize(); return 1;
        }
    }
    Meas *meas = malloc(sizeof(Meas) * o.steps * o.n_radars);
    for (int t = 1; t <= o.steps; ++t)
        for (int k = 0; k < o.n_radars; ++k) {
            uint64_t key = rng_key(o.seed, S_MEAS, t, k);
            Meas m = measure(truth + 6 * t, radar[k]);
            m.r  += SIG_R   * gauss(key, 0);
            m.az += SIG_ANG * gauss(key, 1);
            m.el += SIG_ANG * gauss(key, 2);
            meas[(t - 1) * o.n_radars + k] = m;
        }
    double tix = 0, tiy = 0, tmp[6];
    memcpy(tmp, truth + 6 * o.steps, sizeof tmp);
    propagate_to_ground(tmp, DT_IMPACT, &tix, &tiy);

    /* Local particle buffers (balanced share after every resample). */
    State  *p    = malloc(sizeof(State) * n);
    State  *pnew = malloc(sizeof(State) * n);
    double *logw = malloc(sizeof(double) * n);
    double *w    = malloc(sizeof(double) * n);
    double *cdf  = malloc(sizeof(double) * n);
    double *part = malloc(sizeof(double) * (threads + 1));
    double *ebuf = malloc(sizeof(double) * 6 * M);      /* ensemble states  */
    double *emine = malloc(sizeof(double) * 6 * mn);
    int    *ecnt = malloc(sizeof(int) * P);
    double *cyc_loc = malloc(sizeof(double) * o.steps);
    Xchg x = { NULL, 0, malloc(sizeof(int) * P), malloc(sizeof(int) * P),
               malloc(sizeof(int) * P), malloc(sizeof(int) * P) };
    if (!p || !pnew || !logw || !w || !cdf || !part || !ebuf || !emine || !ecnt ||
        !cyc_loc || !x.sc || !x.sd || !x.rc || !x.rd) {
        fprintf(stderr, "rank %d: out of memory\n", rank); MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int q = 0; q < P; ++q) ecnt[q] = (int)(6 * (M * (q + 1) / P - M * q / P));

    const double psig[6] = { PRIOR_POS, PRIOR_POS, PRIOR_POS,
                             PRIOR_VEL, PRIOR_VEL, PRIOR_VEL };
    double prior[6];
    { uint64_t key = rng_key(o.seed, S_TRUTHNOISE, 0, 0);
      for (int i = 0; i < 6; ++i) prior[i] = truth0[i] + psig[i] * gauss(key, i); }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) {
        uint64_t key = rng_key(o.seed, S_INIT, 0, g0 + i);
        for (int c = 0; c < 6; ++c) p[i].s[c] = prior[c] + psig[c] * gauss(key, c);
        w[i] = 1.0 / N;
    }

    double t_pred = 0, t_wt = 0, t_res = 0, t_imp = 0;
    double se_sum = 0, final_err = 0;
    double last_ix = 0, last_iy = 0, last_spread = 0;
    long sent_total = 0;
    int n_res = 0;
    const double inv_r2 = 1.0 / (SIG_R * SIG_R), inv_a2 = 1.0 / (SIG_ANG * SIG_ANG);
    const double qv = SIG_ACC * DT, qp = 0.5 * SIG_ACC * DT * DT;
    const double h_opt = pow(4.0 / (N * (6 + 2.0)), 1.0 / (6 + 4.0));

    for (int t = 1; t <= o.steps; ++t) {
        double c0 = MPI_Wtime();

        /* ---- predict (local) -------------------------------------- */
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) {
            uint64_t key = rng_key(o.seed, S_PROC, t, g0 + i);
            double *s = p[i].s;
            rk4(s, DT);
            for (int c = 0; c < 3; ++c) {
                double nn = gauss(key, c);
                s[c]     += qp * nn;
                s[c + 3] += qv * nn;
            }
        }
        double c1 = MPI_Wtime();

        /* ---- weight: local terms + global normalisation ------------ */
        g_stage = ST_WEIGHT;
        const Meas *mt = meas + (t - 1) * o.n_radars;
        double maxlw = -INFINITY;
        #pragma omp parallel for schedule(static) reduction(max:maxlw)
        for (long i = 0; i < n; ++i) {
            double lw = log(w[i]);
            for (int k = 0; k < o.n_radars; ++k) {
                Meas h = measure(p[i].s, radar[k]);
                double dr = h.r - mt[k].r;
                double da = wrap_pi(h.az - mt[k].az);
                double de = h.el - mt[k].el;
                lw += -0.5 * (dr * dr * inv_r2 + (da * da + de * de) * inv_a2);
            }
            logw[i] = lw;
            if (lw > maxlw) maxlw = lw;
        }
        COMM(MPI_Allreduce(MPI_IN_PLACE, &maxlw, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD));
        if (!isfinite(maxlw)) {
            if (!rank) fprintf(stderr, "filter collapsed at step %d (all weights zero)\n", t);
            MPI_Finalize(); return 2;
        }
        double wsum = 0;
        #pragma omp parallel for schedule(static) reduction(+:wsum)
        for (long i = 0; i < n; ++i) { w[i] = exp(logw[i] - maxlw); wsum += w[i]; }
        COMM(MPI_Allreduce(MPI_IN_PLACE, &wsum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
        double w2 = 0, mx = 0, my = 0, mz = 0;
        #pragma omp parallel for schedule(static) reduction(+:w2,mx,my,mz)
        for (long i = 0; i < n; ++i) {
            w[i] /= wsum;
            w2 += w[i] * w[i];
            mx += w[i] * p[i].s[0]; my += w[i] * p[i].s[1]; mz += w[i] * p[i].s[2];
        }
        double red[4] = { w2, mx, my, mz };
        COMM(MPI_Allreduce(MPI_IN_PLACE, red, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
        w2 = red[0]; mx = red[1]; my = red[2]; mz = red[3];
        double ess = 1.0 / w2;
        double c2 = MPI_Wtime();

        /* ---- resample: distributed scan, walk, rebalance ------------ */
        g_stage = ST_RESAMPLE;
        int resampled = ess < 0.5 * N;
        double lower = -INFINITY, upper = INFINITY;
        if (resampled) {
            dist_cdf(w, cdf, n, o.par_resample, part, rank, P, &lower, &upper);
            double u0 = u01(rng_key(o.seed, S_RESAMPLE, t, 0), 0) / N;  /* same on all ranks */
            sent_total += dist_resample(p, n, cdf, lower, upper, N, u0,
                                        o.par_resample, rank, P, &x, pnew);
            State *sw = p; p = pnew; pnew = sw;
            #pragma omp parallel for schedule(static) if (o.par_resample)
            for (long i = 0; i < n; ++i) w[i] = 1.0 / N;
            ++n_res;

            /* Roughening with GLOBAL mean / variance. */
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
            COMM(MPI_Allreduce(MPI_IN_PLACE, mq, 12, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
            for (int c = 0; c < 6; ++c) {
                double mean = mq[c] / N, var = mq[6 + c] / N - mean * mean;
                sd[c] = h_opt * sqrt(var > 0 ? var : 0);
            }
            #pragma omp parallel for schedule(static)
            for (long i = 0; i < n; ++i) {
                uint64_t key = rng_key(o.seed, S_ROUGH, t, g0 + i);
                for (int c = 0; c < 6; ++c) p[i].s[c] += sd[c] * gauss(key, c);
            }
        }
        double c3 = MPI_Wtime();

        /* ---- impact ensemble: gather drawn states, split propagation -- */
        double c4 = c3;
        if (t % o.impact_every == 0 || t == o.steps) {
            g_stage = ST_IMPACT;
            int weights_uniform = resampled;
            if (!weights_uniform)
                dist_cdf(w, cdf, n, o.par_resample, part, rank, P, &lower, &upper);
            #pragma omp parallel for schedule(static)
            for (long m = 0; m < M; ++m) {
                double u = u01(rng_key(o.seed, S_IMPACT, t, m), 0);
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
            COMM(MPI_Reduce_scatter(ebuf, emine, ecnt, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
            double acc[5] = { 0, 0, 0, 0, 0 };   /* sx sy sxx syy hits */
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
            COMM(MPI_Allreduce(MPI_IN_PLACE, acc, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
            if (acc[4] > 0) {
                double h = acc[4];
                last_ix = acc[0] / h; last_iy = acc[1] / h;
                double vx = acc[2] / h - last_ix * last_ix;
                double vy = acc[3] / h - last_iy * last_iy;
                last_spread = sqrt((vx > 0 ? vx : 0) + (vy > 0 ? vy : 0));
            }
            c4 = MPI_Wtime();
        }

        t_pred += c1 - c0; t_wt += c2 - c1; t_res += c3 - c2; t_imp += c4 - c3;
        cyc_loc[t - 1] = 1e3 * (c4 - c0);

        const double *tr = truth + 6 * t;
        double e2 = (mx - tr[0]) * (mx - tr[0]) + (my - tr[1]) * (my - tr[1]) +
                    (mz - tr[2]) * (mz - tr[2]);
        se_sum += e2;
        if (t == o.steps) final_err = sqrt(e2);
    }
    double t_total = MPI_Wtime() - t0;

    /* ---- reductions for the report (outside the timed region) ------- */
    double tcomm = g_tcomm[ST_INIT] + g_tcomm[ST_WEIGHT] + g_tcomm[ST_RESAMPLE] + g_tcomm[ST_IMPACT];
    double tcompute = t_total - tcomm;
    double loc[11] = { t_total, t_pred, t_wt, t_res, t_imp, tcomm,
                       g_tcomm[ST_WEIGHT], g_tcomm[ST_RESAMPLE], g_tcomm[ST_IMPACT],
                       g_txchg, tcompute };
    double mxv[11], sumv[11];
    MPI_Reduce(loc, mxv, 11, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(loc, sumv, 11, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double *cyc = rank == 0 ? malloc(sizeof(double) * o.steps) : NULL;
    MPI_Reduce(cyc_loc, cyc, o.steps, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    long sent_all = 0;
    MPI_Reduce(&sent_total, &sent_all, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double cyc_sum = 0, cyc_max = 0; int n_ok = 0;
        for (int t = 0; t < o.steps; ++t) {
            cyc_sum += cyc[t]; if (cyc[t] > cyc_max) cyc_max = cyc[t];
            if (cyc[t] <= DEADLINE_MS) ++n_ok;
        }
        double xfrac = n_res ? (double)sent_all / ((double)N * n_res) : 0.0;
        double imb = mxv[10] / (sumv[10] / P);
        double imp_err = hypot(last_ix - tix, last_iy - tiy);
        printf("%s,%d,%ld,%d,%d,%ld,%d,%llu,"
               "%.6f,%.6f,%.6f,%.6f,%.6f,%d,"
               "%.3f,%.3f,%.4f,%.2f,%.2f,%.2f,%.2f,%s,"
               "%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f\n",
               o.label, P * threads, N, o.steps, o.n_radars, o.ensemble, o.impact_every,
               (unsigned long long)o.seed,
               mxv[0], mxv[1], mxv[2], mxv[3], mxv[4], n_res,
               cyc_sum / o.steps, cyc_max, (double)n_ok / o.steps,
               sqrt(se_sum / o.steps), final_err, imp_err, last_spread,
               o.par_resample ? "parallel" : "serial",
               P, threads, mxv[5], sumv[5] / P, mxv[6], mxv[7], mxv[8], mxv[9], xfrac, imb);
        fprintf(stderr,
            "[pf_track_mpi] ranks=%d threads/rank=%d N=%ld steps=%d radars=%d ensemble=%ld resample=%s\n"
            "  total %.3f s | predict %.3f | weight %.3f | resample %.3f (%d x) | impact %.3f\n"
            "  comm %.3f s max, %.3f mean (weight %.3f, resample %.3f, impact %.3f; alltoallv %.3f)"
            " | moved %.1f%% of particles per resample | compute imbalance %.3f\n"
            "  cycle mean %.2f ms, max %.2f ms, %.1f%% within %.0f ms\n"
            "  pos RMSE %.1f m, final %.1f m | impact err %.1f m, spread %.1f m "
            "(true impact %.0f, %.0f)\n",
            P, threads, N, o.steps, o.n_radars, o.ensemble,
            o.par_resample ? "parallel" : "serial",
            mxv[0], mxv[1], mxv[2], mxv[3], n_res, mxv[4],
            mxv[5], sumv[5] / P, mxv[6], mxv[7], mxv[8], mxv[9], 100 * xfrac, imb,
            cyc_sum / o.steps, cyc_max, 100.0 * n_ok / o.steps, DEADLINE_MS,
            sqrt(se_sum / o.steps), final_err, imp_err, last_spread, tix, tiy);
        free(cyc);
    }

    free(truth); free(meas); free(p); free(pnew); free(logw); free(w); free(cdf);
    free(part); free(ebuf); free(emine); free(ecnt); free(cyc_loc);
    free(x.sbuf); free(x.sc); free(x.sd); free(x.rc); free(x.rd);
    MPI_Type_free(&T_STATE);
    MPI_Finalize();
    return 0;
}
#endif /* PF_MPI_NO_MAIN */
