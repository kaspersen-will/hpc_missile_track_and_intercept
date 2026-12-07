/*
 * test_resample_mpi.c - correctness check for the distributed resampler
 * (dist_cdf + dist_resample in pf_track_mpi.c).
 *
 * Every rank builds its slice of the same global weights (keyed on the
 * global index) and tags each particle with its global index. After the
 * distributed scan + systematic walk + Alltoallv rebalance, rank 0 gathers
 * the output and checks against the serial pf_track kernels on the full set:
 *   1. every rank holds exactly its balanced share N*(r+1)/P - N*r/P;
 *   2. the gathered output is sorted by source index (systematic resampling
 *      preserves order, so this fails if the rank CDF slices overlap or
 *      leave gaps);
 *   3. picks agree with the serial walk except where rounding of the CDF
 *      offsets moves an entry across a sampling point (reported, must be
 *      < 0.01% of N);
 *   4. impact-stage ownership: each ensemble draw u is owned by exactly one
 *      rank ((lower, upper] slices tile the line).
 * Both communication modes are checked:
 *   blocking  dist_cdf (Exscan) + dist_resample (Alltoall + Alltoallv);
 *   overlap   per-rank log-sum-exp summaries -> Allgather -> ws_merge (slice
 *             bounds, weight sum, weighted mean) + local_cdf +
 *             dist_resample_overlap (Ialltoallv + Iallreduce of the
 *             roughening moments). Extra checks: the merged weight sum is 1
 *             and the merged weighted mean of the tag matches the reference
 *             (rel. 1e-10; one particle more or less
 *             would be ~1e-6), and the 12 moments returned by the overlapped
 *             Iallreduce match the moments of the gathered output (1e-10 of sum |x|).
 * Weights: uniform-ish and very peaked (ESS ~ 1%), N not divisible by P.
 *
 * Build/run:  make build/test_resample_mpi
 *             OMP_NUM_THREADS=2 mpirun -np 3 ./build/test_resample_mpi
 */
#define PF_MPI_NO_MAIN
#include "../pf_track_mpi.c"

int main(int argc, char **argv) {
    int provided, rank, P;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    MPI_Type_contiguous(6, MPI_DOUBLE, &T_STATE);
    MPI_Type_commit(&T_STATE);

    const long N = argc > 1 ? atol(argv[1]) : 1000003;  /* not divisible by 2,3,4 */
    const long g0 = N * rank / P, n = N * (rank + 1) / P - g0;
    int T = 1;
#ifdef _OPENMP
    T = omp_get_max_threads();
#endif
    State *p = malloc(sizeof(State) * n), *pnew = malloc(sizeof(State) * n);
    double *w = malloc(sizeof(double) * n), *cdf = malloc(sizeof(double) * n),
           *part = malloc(sizeof(double) * (T + 1)), *ws = malloc(sizeof(double) * n),
           *wsall = malloc(sizeof(double) * WS_N * P), *upper_all = malloc(sizeof(double) * P);
    Xchg x = { NULL, 0, malloc(sizeof(int) * P), malloc(sizeof(int) * P),
               malloc(sizeof(int) * P), malloc(sizeof(int) * P) };
    for (long i = 0; i < n; ++i) {   /* tag = global index; other components vary */
        memset(&p[i], 0, sizeof(State));
        p[i].s[0] = (double)(g0 + i);
        for (int c = 1; c < 6; ++c) p[i].s[c] = gauss(rng_key(7, 96, 0, g0 + i), c);
    }

    /* rank 0: full arrays for the serial reference */
    State *pa = NULL, *ref = NULL, *got = NULL; double *wa = NULL, *ca = NULL;
    int *cnt = NULL, *dsp = NULL;
    if (!rank) {
        pa = malloc(sizeof(State) * N); ref = malloc(sizeof(State) * N);
        got = malloc(sizeof(State) * N); wa = malloc(sizeof(double) * N);
        ca = malloc(sizeof(double) * N);
        cnt = malloc(sizeof(int) * P); dsp = malloc(sizeof(int) * P);
        for (long i = 0; i < N; ++i) { memset(&pa[i], 0, sizeof(State)); pa[i].s[0] = (double)i; }
        for (int q = 0; q < P; ++q) { dsp[q] = (int)(N * q / P); cnt[q] = (int)(N * (q + 1) / P - N * q / P); }
    }

    int fails = 0;
    const char *name[2] = { "uniform-ish", "peaked (ESS ~ 1%)" };
    const char *mname[2] = { "blocking", "overlap" };
    for (int run = 0; run < 4; ++run) {
        int kind = run / 2, mode = run % 2;
        double ls = 0, gs = 0;
        for (long i = 0; i < n; ++i) {
            double u = u01(rng_key(7, 99, kind, g0 + i), 0);
            w[i] = kind == 0 ? u : exp(-0.5 * pow((u - 0.5) / 0.004, 2));
            ls += w[i];
        }
        MPI_Allreduce(&ls, &gs, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        for (long i = 0; i < n; ++i) w[i] /= gs;
        double u0 = u01(rng_key(7, 98, kind, 0), 0) / N;

        double lower, upper, mq[12], wsum_m = 0, mean_m[3] = { 0, 0, 0 };
        if (mode == 0) {
            dist_cdf(w, cdf, n, 1, part, rank, P, &lower, &upper);
            dist_resample(p, n, cdf, lower, upper, N, u0, 1, rank, P, &x, pnew);
        } else {
            /* as the tracker's weight stage: summary relative to the local
               max log-weight, gathered, merged; then rescale and scan */
            double m = -INFINITY, sum[WS_N] = { 0 };
            for (long i = 0; i < n; ++i) if (log(w[i]) > m) m = log(w[i]);
            sum[WS_M] = m;
            for (long i = 0; i < n; ++i) {
                double e = exp(log(w[i]) - m);
                ws[i] = e; sum[WS_S] += e; sum[WS_Q] += e * e;
                sum[WS_X] += e * p[i].s[0]; sum[WS_Y] += e * p[i].s[1]; sum[WS_Z] += e * p[i].s[2];
            }
            MPI_Allgather(sum, WS_N, MPI_DOUBLE, wsall, WS_N, MPI_DOUBLE, MPI_COMM_WORLD);
            double w2, W, M = ws_merge(wsall, P, &w2, mean_m, &W, upper_all);
            double c = exp(m - M) / W;
            for (long i = 0; i < n; ++i) ws[i] *= c;
            wsum_m = W * exp(M);   /* weights were already normalised: W e^M = 1 */
            local_cdf(ws, cdf, n, 1, part, rank ? upper_all[rank - 1] : 0.0);
            if (rank == P - 1) cdf[n - 1] = 1.0;
            lower = rank ? upper_all[rank - 1] : -INFINITY;
            upper = upper_all[rank];
            dist_resample_overlap(p, n, cdf, upper_all, N, u0, 1, rank, P, &x, pnew, mq);
        }

        /* 4. ensemble-draw ownership */
        long own_bad = 0;
        for (long m = 0; m < 20000; ++m) {
            double u = u01(rng_key(7, 97, kind, m), 0);
            int mine = u > lower && u <= upper, total = 0;
            MPI_Allreduce(&mine, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            own_bad += total != 1;
        }

        if (!rank) {
            MPI_Gatherv(pnew, (int)n, T_STATE, got, cnt, dsp, T_STATE, 0, MPI_COMM_WORLD);
            /* reference: full weights, serial scan + serial walk */
            double s = 0;
            for (long i = 0; i < N; ++i) {
                double u = u01(rng_key(7, 99, kind, i), 0);
                wa[i] = kind == 0 ? u : exp(-0.5 * pow((u - 0.5) / 0.004, 2));
                s += wa[i];
            }
            for (long i = 0; i < N; ++i) wa[i] /= s;
            build_cdf(wa, ca, N, 0, part);
            resample_systematic(pa, ref, ca, N, u0, 0);
            long unsorted = 0, mism = 0;
            for (long i = 0; i < N; ++i) {
                if (i && got[i].s[0] < got[i - 1].s[0]) ++unsorted;
                if (got[i].s[0] != ref[i].s[0]) ++mism;
            }
            int bad = unsorted || own_bad || mism > N / 10000;
            printf("[%s, %s] ranks=%d threads=%d N=%ld\n", name[kind], mname[mode], P, T, N);
            if (mode == 1) {
                /* error relative to sum |x| (the sums of the zero-mean
                   components cancel, so relative-to-result is meaningless) */
                double mref = 0, mom[12] = { 0 }, mabs[12] = { 0 }, merr = 0;
                for (long i = 0; i < N; ++i) mref += wa[i] * pa[i].s[0];
                for (long i = 0; i < N; ++i)
                    for (int c = 0; c < 6; ++c) {
                        double v = got[i].s[c];
                        mom[c] += v; mabs[c] += fabs(v);
                        mom[6 + c] += v * v; mabs[6 + c] += v * v;
                    }
                for (int c = 0; c < 12; ++c) {
                    double e = mabs[c] > 0 ? fabs(mq[c] - mom[c]) / mabs[c] : fabs(mq[c]);
                    if (e > merr) merr = e;
                }
                double serr = fabs(wsum_m - 1), xerr = fabs(mean_m[0] - mref) / mref;
                int mbad = serr > 1e-10 || xerr > 1e-10 || merr > 1e-10;
                printf("  merged weight sum - 1:     %.2e, weighted mean rel. err %.2e  %s\n",
                       serr, xerr, serr > 1e-10 || xerr > 1e-10 ? "FAIL" : "ok");
                printf("  overlapped moments:        max rel. err %.2e  %s\n", merr, merr > 1e-10 ? "FAIL" : "ok");
                bad |= mbad;
            }
            printf("  output sorted by source:   %s (%ld inversions)\n", unsorted ? "FAIL" : "ok", unsorted);
            printf("  picks vs serial reference: %ld mismatches of %ld (%.4f%%)  %s\n",
                   mism, N, 100.0 * mism / N, mism > N / 10000 ? "FAIL" : "ok");
            printf("  ensemble-draw ownership:   %ld draws not owned by exactly one rank  %s\n",
                   own_bad, own_bad ? "FAIL" : "ok");
            fails |= bad;
        } else {
            MPI_Gatherv(pnew, (int)n, T_STATE, NULL, NULL, NULL, T_STATE, 0, MPI_COMM_WORLD);
        }
    }
    MPI_Bcast(&fails, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!rank) puts(fails ? "RESULT: FAIL" : "RESULT: PASS");
    free(p); free(pnew); free(w); free(cdf); free(part); free(ws); free(wsall); free(upper_all);
    free(x.sbuf); free(x.sc); free(x.sd); free(x.rc); free(x.rd);
    free(pa); free(ref); free(got); free(wa); free(ca); free(cnt); free(dsp);
    MPI_Type_free(&T_STATE);
    MPI_Finalize();
    return fails;
}
