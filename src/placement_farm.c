/*
 * placement_farm.c - sensor-placement study: MPI task farm over
 * (radar layout, seed) tracker runs, plus a Cramer-Rao surrogate.
 *
 * WHAT IT DOES
 *   Reads a layouts CSV (scripts/placement_layouts.py), builds the task list
 *   layouts x seeds and runs every task as one complete pf_track run
 *   (particle filter + impact ensemble, OpenMP inside) with the layout's
 *   radar positions. One CSV row per task: farm columns + pf_track's row.
 *
 *   pf_track.c is #included with its main() renamed and called in-process
 *   (--radars-at "x,y,z;..."), so a farm row is the row pf_track itself
 *   prints for the same arguments; nothing about the tracker is duplicated.
 *   Its stdout is captured through a temporary file per run.
 *
 * TASK FARM (dynamic load balancing)
 *   Runs differ in cost (resampling count, weight stage ~ radars), so tasks
 *   are handed out one at a time by a master:
 *     worker -> master   MPI_Send(result row of the previous task, tag RESULT)
 *     master -> worker   MPI_Send(next task index or -1, tag TASK)
 *   Every rank reads the same layouts file, so only the index travels.
 *   The master is a thread of rank 0 that sleeps between MPI_Iprobe polls
 *   (200 us), while rank 0's main thread runs tasks like every other rank:
 *   no core is reserved for the master (MPI_THREAD_SERIALIZED: only the
 *   master thread calls MPI between Init and Finalize). If the MPI library
 *   gives less than SERIALIZED, or with --master-works 0, rank 0 is a
 *   pure master instead. Task order is seed-major (all layouts for seed 1,
 *   then seed 2, ...), so a job cut short still has balanced data.
 *   Rows are written by the master as they arrive and flushed.
 *
 * SURROGATE (--surrogate FILE)
 *   Posterior Cramer-Rao bound along the true trajectory, per layout:
 *     P0 = diag(PRIOR_POS^2 x3, PRIOR_VEL^2 x3)
 *     P- = F P F' + Q                     F = d rk4(s, DT)/ds at the truth
 *     P  = (inv(P-) + sum_k H_k' R^-1 H_k)^-1   H_k = d(range,az,el)/ds
 *   with Q the tracker's process noise (same normal draw on position and
 *   velocity: per axis [[qp^2, qp qv], [qp qv, qv^2]]) and
 *   R = diag(SIG_R^2, SIG_ANG^2, SIG_ANG^2). Reported:
 *     crlb_rmse_m    sqrt(mean_t trace P_pos(t))   (bound on rmse_pos_m)
 *     crlb_final_m   sqrt(trace P_pos(T))
 *     crlb_impact_m  sqrt(trace G P(T) G'),  G = d impact(x,y)/d state(T)
 *                    (linearised footprint spread; cf. impact_spread_m)
 *     gdop_mid       sqrt(trace((H'R^-1H)^-1)) of the position block at
 *                    mid-track, one snapshot without dynamics (a cheaper
 *                    geometry-only metric, for comparison)
 *   F and G do not depend on the layout and are computed once (central
 *   differences). The bound ignores the particle filter's regularisation
 *   jitter and finite N, so the PF sits above it; what matters for pruning
 *   is whether it ranks layouts the same way (scripts/plot_placement.py).
 *   ~1 ms per layout, done on rank 0 before any task is handed out (or
 *   alone with --surrogate-only).
 *
 * usage (any number of ranks; OMP_NUM_THREADS = threads per run):
 *   mpirun -np P ./placement_farm --layouts L.csv --seeds 1-12 --out R.csv
 *        [--pf-args "--particles 100000 --steps 200 --ensemble 2000"]
 *        [--max-tasks M | --tasks-per-core X] [--summary S.csv --label TXT]
 *        [--surrogate SUR.csv [--surrogate-only]] [--master-works 0|1]
 *        [--steps S]   (also used by the surrogate; default 200)
 *
 * Layouts CSV: header row; required columns layout_id and positions
 * ("x,y,z;x,y,z;..." metres). Other columns are carried through to the
 * surrogate output only (the results CSV refers to layouts by layout_id).
 */
#define main pf_track_main
#include "pf_track.c"
#undef main

#include <mpi.h>
#include <pthread.h>
#include <unistd.h>

#define TAG_RESULT 1
#define TAG_TASK   2
#define ROW_MAX    4096
#define MAX_PFARGS 64

typedef struct {
    char id[64];
    char *positions;        /* "x,y,z;..." */
    char *line;             /* full CSV line (for the surrogate output) */
    int n_radars;
    Vec3 radar[MAX_RADARS];
} Layout;

static Layout *lay;
static int n_lay;
static int *seeds, n_seeds;
static long n_tasks;
static char *layouts_header;
static char *pf_argv[MAX_PFARGS];
static int pf_argc;
static double farm_t0;

/* ------------------------------------------------------------------ */
/* Input                                                               */
/* ------------------------------------------------------------------ */
/* Split a CSV line in place (no quoting except "..." around one field). */
static int csv_split(char *s, char **f, int maxf) {
    int n = 0;
    while (n < maxf) {
        if (*s == '"') {
            f[n++] = ++s;
            while (*s && *s != '"') ++s;
            if (*s) *s++ = 0;
        } else {
            f[n++] = s;
            while (*s && *s != ',') ++s;
        }
        if (*s != ',') { *s = 0; break; }
        *s++ = 0;
    }
    return n;
}

static int read_layouts(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    char *line = NULL; size_t cap = 0; ssize_t len;
    int col_id = -1, col_pos = -1, cap_l = 0;
    while ((len = getline(&line, &cap, f)) > 0) {
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (len == 0 || line[0] == '#') continue;
        char *copy = strdup(line), *fld[64];
        int nf = csv_split(line, fld, 64);
        if (col_id < 0) {                         /* header */
            for (int i = 0; i < nf; ++i) {
                if (!strcmp(fld[i], "layout_id")) col_id = i;
                if (!strcmp(fld[i], "positions")) col_pos = i;
            }
            if (col_id < 0 || col_pos < 0) {
                fprintf(stderr, "%s: need columns layout_id and positions\n", path); return -1;
            }
            layouts_header = copy;
            continue;
        }
        if (nf <= col_pos || nf <= col_id) { fprintf(stderr, "%s: short line\n", path); return -1; }
        if (n_lay == cap_l) { cap_l = cap_l ? 2 * cap_l : 256; lay = realloc(lay, sizeof *lay * cap_l); }
        Layout *L = &lay[n_lay];
        snprintf(L->id, sizeof L->id, "%s", fld[col_id]);
        L->positions = strdup(fld[col_pos]);
        L->line = copy;
        L->n_radars = parse_radars(NULL, L->positions, L->radar);
        if (L->n_radars < 1) { fprintf(stderr, "%s: layout %s\n", path, L->id); return -1; }
        ++n_lay;
    }
    free(line); fclose(f);
    return n_lay;
}

/* "1-12" or "3,5,9" or "1-4,10" */
static int parse_seeds(const char *s) {
    int cap = 64; seeds = malloc(sizeof(int) * cap);
    while (*s) {
        char *e; long a = strtol(s, &e, 10), b = a;
        if (e == s) return -1;
        if (*e == '-') { s = e + 1; b = strtol(s, &e, 10); if (e == s) return -1; }
        for (long v = a; v <= b; ++v) {
            if (n_seeds == cap) { cap *= 2; seeds = realloc(seeds, sizeof(int) * cap); }
            seeds[n_seeds++] = (int)v;
        }
        s = e; if (*s == ',') ++s; else if (*s) return -1;
    }
    return n_seeds;
}

/* ------------------------------------------------------------------ */
/* One task = one in-process pf_track run                              */
/* ------------------------------------------------------------------ */
static int run_task(long task, int rank, const char *host, char *row, size_t rowcap) {
    const Layout *L = &lay[task % n_lay];
    int seed = seeds[task / n_lay];
    char seed_s[32], label[96];
    snprintf(seed_s, sizeof seed_s, "%d", seed);
    snprintf(label, sizeof label, "L%s", L->id);
    char *argv[MAX_PFARGS + 10];
    int argc = 0;
    argv[argc++] = "pf_track";
    for (int i = 0; i < pf_argc; ++i) argv[argc++] = pf_argv[i];
    argv[argc++] = "--seed";      argv[argc++] = seed_s;
    argv[argc++] = "--label";     argv[argc++] = label;
    argv[argc++] = "--radars-at"; argv[argc++] = L->positions;
    argv[argc] = NULL;

    /* capture the CSV row (stdout) and the summary/errors (stderr) */
    FILE *out = tmpfile(), *err = tmpfile();
    fflush(stdout); fflush(stderr);
    int so = dup(1), se = dup(2);
    dup2(fileno(out), 1); dup2(fileno(err), 2);
    double t0 = wtime();
    int rc = pf_track_main(argc, argv);
    double t1 = wtime();
    fflush(stdout); fflush(stderr);
    dup2(so, 1); dup2(se, 2); close(so); close(se);

    char pfrow[ROW_MAX] = "";
    rewind(out);
    if (!fgets(pfrow, sizeof pfrow, out)) pfrow[0] = 0;
    pfrow[strcspn(pfrow, "\n")] = 0;
    if (rc != 0 || !pfrow[0]) {
        char msg[512] = "";
        rewind(err);
        size_t m = fread(msg, 1, sizeof msg - 1, err); msg[m] = 0;
        for (char *c = msg; *c; ++c) if (*c == '\n' || *c == ',') *c = ' ';
        fprintf(stderr, "[farm] task %ld (layout %s seed %d) failed rc=%d: %s\n",
                task, L->id, seed, rc, msg);
        pfrow[0] = 0;
    }
    fclose(out); fclose(err);
    snprintf(row, rowcap, "%ld,%s,%d,%d,%s,%.3f,%.3f,%.4f,%d,%s", task, L->id, seed, rank,
             host, t0 - farm_t0, t1 - farm_t0, t1 - t0, rc, pfrow);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Master                                                              */
/* ------------------------------------------------------------------ */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    long task;              /* -2 idle, -1 stop, >= 0 task to run */
    int done;               /* result in row */
    char row[ROW_MAX];
} LocalSlot;
static LocalSlot slot = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, -2, 0, "" };

typedef struct {
    int nranks, local_worker;
    long max_tasks;
    FILE *out;
    long n_done, n_failed;
    double t_last;          /* time of the last result */
    double busy;            /* sum of run wall times */
    long *per_rank;
} Master;

static void record(Master *M, const char *row, int src) {
    if (!row[0]) return;
    fprintf(M->out, "%s\n", row);
    fflush(M->out);
    ++M->n_done; ++M->per_rank[src];
    /* columns: task,layout,seed,rank,host,t_start,t_end,run_s,rc,... */
    char tmp[ROW_MAX]; snprintf(tmp, sizeof tmp, "%s", row);
    char *f[16]; int nf = csv_split(tmp, f, 16);
    if (nf >= 9) {
        M->busy += atof(f[7]);
        double te = atof(f[6]); if (te > M->t_last) M->t_last = te;
        if (atoi(f[8]) != 0) ++M->n_failed;
    }
}

static void *master_loop(void *arg) {
    Master *M = arg;
    long next = 0;
    int active = M->nranks - 1 + (M->local_worker ? 1 : 0);
    int local_busy = 0;
    char buf[ROW_MAX];
    while (active > 0) {
        int progressed = 0;
        if (M->local_worker) {
            pthread_mutex_lock(&slot.mu);
            if (slot.done) { record(M, slot.row, 0); slot.done = 0; local_busy = 0; }
            if (!local_busy && slot.task != -1) {
                slot.task = next < M->max_tasks ? next++ : -1;
                if (slot.task >= 0) local_busy = 1; else --active;
                pthread_cond_signal(&slot.cv);
                progressed = 1;
            }
            pthread_mutex_unlock(&slot.mu);
        }
        int flag = 0; MPI_Status st;
        MPI_Iprobe(MPI_ANY_SOURCE, TAG_RESULT, MPI_COMM_WORLD, &flag, &st);
        if (flag) {
            int n; MPI_Get_count(&st, MPI_CHAR, &n);
            MPI_Recv(buf, ROW_MAX, MPI_CHAR, st.MPI_SOURCE, TAG_RESULT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            buf[n > 0 ? n - 1 : 0] = 0;
            record(M, buf, st.MPI_SOURCE);
            long t = next < M->max_tasks ? next++ : -1;
            MPI_Send(&t, 1, MPI_LONG, st.MPI_SOURCE, TAG_TASK, MPI_COMM_WORLD);
            if (t < 0) --active;
            progressed = 1;
        }
        if (!progressed) {
            struct timespec ts = { 0, 200000 };
            nanosleep(&ts, NULL);
        }
    }
    return NULL;
}

/* rank 0's own worker (main thread) */
static void local_worker(int rank, const char *host) {
    char row[ROW_MAX];
    for (;;) {
        pthread_mutex_lock(&slot.mu);
        while (slot.task == -2 || slot.done) pthread_cond_wait(&slot.cv, &slot.mu);
        long t = slot.task;
        pthread_mutex_unlock(&slot.mu);
        if (t < 0) return;
        run_task(t, rank, host, row, sizeof row);
        pthread_mutex_lock(&slot.mu);
        memcpy(slot.row, row, sizeof row);
        slot.task = -2; slot.done = 1;
        pthread_mutex_unlock(&slot.mu);
    }
}

static void remote_worker(int rank, const char *host) {
    char row[ROW_MAX] = "";
    for (;;) {
        MPI_Send(row, (int)strlen(row) + 1, MPI_CHAR, 0, TAG_RESULT, MPI_COMM_WORLD);
        long t;
        MPI_Recv(&t, 1, MPI_LONG, 0, TAG_TASK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (t < 0) return;
        run_task(t, rank, host, row, sizeof row);
    }
}

/* ------------------------------------------------------------------ */
/* Surrogate: posterior Cramer-Rao bound along the truth               */
/* ------------------------------------------------------------------ */
typedef double M6[6][6];

/* inverse of a symmetric positive definite 6x6 by Cholesky; 0 on success */
static int spd_inv6(const M6 A, M6 X) {
    double L[6][6] = { { 0 } };
    for (int j = 0; j < 6; ++j) {
        double d = A[j][j];
        for (int k = 0; k < j; ++k) d -= L[j][k] * L[j][k];
        if (!(d > 0)) return 1;
        L[j][j] = sqrt(d);
        for (int i = j + 1; i < 6; ++i) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            L[i][j] = s / L[j][j];
        }
    }
    double Li[6][6] = { { 0 } };              /* inverse of L (lower) */
    for (int j = 0; j < 6; ++j) {
        Li[j][j] = 1.0 / L[j][j];
        for (int i = j + 1; i < 6; ++i) {
            double s = 0;
            for (int k = j; k < i; ++k) s -= L[i][k] * Li[k][j];
            Li[i][j] = s / L[i][i];
        }
    }
    for (int i = 0; i < 6; ++i)               /* X = Li' Li */
        for (int j = 0; j < 6; ++j) {
            double s = 0;
            for (int k = (i > j ? i : j); k < 6; ++k) s += Li[k][i] * Li[k][j];
            X[i][j] = s;
        }
    return 0;
}

/* (range, az, el) Jacobian w.r.t. position, accumulated as H' R^-1 H into J */
static void add_meas_info(M6 J, const double *s, Vec3 r) {
    double dx = s[0] - r.x, dy = s[1] - r.y, dz = s[2] - r.z;
    double h2 = dx * dx + dy * dy, h = sqrt(h2), r2 = h2 + dz * dz, rr = sqrt(r2);
    double H[3][3] = {
        { dx / rr, dy / rr, dz / rr },
        { -dy / h2, dx / h2, 0.0 },
        { -dx * dz / (r2 * h), -dy * dz / (r2 * h), h / r2 } };
    const double ri[3] = { 1.0 / (SIG_R * SIG_R), 1.0 / (SIG_ANG * SIG_ANG), 1.0 / (SIG_ANG * SIG_ANG) };
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double v = 0;
            for (int m = 0; m < 3; ++m) v += H[m][i] * ri[m] * H[m][j];
            J[i][j] += v;
        }
}

typedef struct { int steps; double *truth; M6 *F; double G[2][6]; double mid[6]; M6 Q, P0; } SurWorld;

static void sur_world(SurWorld *W, int steps) {
    const double truth0[6] = { -120e3, 10e3, 70e3, 2500.0, -150.0, -800.0 };  /* as pf_track */
    W->steps = steps;
    W->truth = malloc(sizeof(double) * 6 * (steps + 1));
    W->F = malloc(sizeof(M6) * (steps + 1));
    memcpy(W->truth, truth0, sizeof truth0);
    for (int t = 1; t <= steps; ++t) {
        memcpy(W->truth + 6 * t, W->truth + 6 * (t - 1), sizeof truth0);
        for (int k = 0; k < 10; ++k) rk4(W->truth + 6 * t, DT / 10);
    }
    const double eps[6] = { 1.0, 1.0, 1.0, 0.01, 0.01, 0.01 };
    /* F[t] = d rk4(s, DT)/ds at truth[t-1] (the filter's transition model) */
    for (int t = 1; t <= steps; ++t)
        for (int j = 0; j < 6; ++j) {
            double a[6], b[6];
            memcpy(a, W->truth + 6 * (t - 1), sizeof a); memcpy(b, a, sizeof b);
            a[j] += eps[j]; b[j] -= eps[j];
            rk4(a, DT); rk4(b, DT);
            for (int i = 0; i < 6; ++i) W->F[t][i][j] = (a[i] - b[i]) / (2 * eps[j]);
        }
    /* G = d impact(x, y)/d state at truth[steps] */
    const double eg[6] = { 1.0, 1.0, 1.0, 0.1, 0.1, 0.1 };
    for (int j = 0; j < 6; ++j) {
        double a[6], b[6], ax, ay, bx, by;
        memcpy(a, W->truth + 6 * steps, sizeof a); memcpy(b, a, sizeof b);
        a[j] += eg[j]; b[j] -= eg[j];
        propagate_to_ground(a, DT_IMPACT, &ax, &ay);
        propagate_to_ground(b, DT_IMPACT, &bx, &by);
        W->G[0][j] = (ax - bx) / (2 * eg[j]);
        W->G[1][j] = (ay - by) / (2 * eg[j]);
    }
    memcpy(W->mid, W->truth + 6 * (steps / 2), sizeof W->mid);
    const double qv = SIG_ACC * DT, qp = 0.5 * SIG_ACC * DT * DT;
    memset(W->Q, 0, sizeof(M6)); memset(W->P0, 0, sizeof(M6));
    for (int c = 0; c < 3; ++c) {
        W->Q[c][c] = qp * qp; W->Q[c + 3][c + 3] = qv * qv;
        W->Q[c][c + 3] = W->Q[c + 3][c] = qp * qv;
        W->P0[c][c] = PRIOR_POS * PRIOR_POS; W->P0[c + 3][c + 3] = PRIOR_VEL * PRIOR_VEL;
    }
}

/* returns 0 on success; out = { crlb_rmse, crlb_final, crlb_impact, gdop_mid } */
static int sur_layout(const SurWorld *W, const Layout *L, double out[4]) {
    M6 P, Pm, J, T;
    memcpy(P, W->P0, sizeof P);
    double se = 0;
    for (int t = 1; t <= W->steps; ++t) {
        const double (*F)[6] = W->F[t];
        for (int i = 0; i < 6; ++i)                         /* T = F P */
            for (int j = 0; j < 6; ++j) {
                double s = 0; for (int k = 0; k < 6; ++k) s += F[i][k] * P[k][j]; T[i][j] = s;
            }
        for (int i = 0; i < 6; ++i)                         /* Pm = T F' + Q */
            for (int j = 0; j < 6; ++j) {
                double s = 0; for (int k = 0; k < 6; ++k) s += T[i][k] * F[j][k];
                Pm[i][j] = s + W->Q[i][j];
            }
        if (spd_inv6(Pm, J)) return 1;
        for (int k = 0; k < L->n_radars; ++k) add_meas_info(J, W->truth + 6 * t, L->radar[k]);
        if (spd_inv6(J, P)) return 1;
        se += P[0][0] + P[1][1] + P[2][2];
    }
    out[0] = sqrt(se / W->steps);
    out[1] = sqrt(P[0][0] + P[1][1] + P[2][2]);
    double v = 0;
    for (int r = 0; r < 2; ++r)
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) v += W->G[r][i] * P[i][j] * W->G[r][j];
    out[2] = sqrt(v);
    M6 Jg = { { 0 } }, Pg;                                  /* static GDOP */
    for (int k = 0; k < L->n_radars; ++k) add_meas_info(Jg, W->mid, L->radar[k]);
    for (int c = 3; c < 6; ++c) Jg[c][c] = 1.0;             /* velocity block unused */
    out[3] = spd_inv6(Jg, Pg) ? INFINITY : sqrt(Pg[0][0] + Pg[1][1] + Pg[2][2]);
    return 0;
}

static int write_surrogate(const char *path, int steps) {
    SurWorld W;
    sur_world(&W, steps);
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); return 1; }
    double t0 = wtime();
    fprintf(f, "%s,crlb_rmse_m,crlb_final_m,crlb_impact_m,gdop_mid_m\n", layouts_header);
    for (int i = 0; i < n_lay; ++i) {
        double o[4];
        if (sur_layout(&W, &lay[i], o)) o[0] = o[1] = o[2] = o[3] = NAN;
        fprintf(f, "%s,%.3f,%.3f,%.3f,%.3f\n", lay[i].line, o[0], o[1], o[2], o[3]);
    }
    fclose(f);
    fprintf(stderr, "[farm] surrogate: %d layouts in %.2f s -> %s\n", n_lay, wtime() - t0, path);
    free(W.truth); free(W.F);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Driver                                                              */
/* ------------------------------------------------------------------ */
static void farm_usage(void) {
    fprintf(stderr,
        "usage: placement_farm --layouts L.csv [--seeds 1-12] [--out R.csv]\n"
        "         [--pf-args \"--particles 100000 ...\"] [--steps S]\n"
        "         [--max-tasks M | --tasks-per-core X] [--summary S.csv] [--label TXT]\n"
        "         [--surrogate SUR.csv] [--surrogate-only] [--master-works 0|1]\n");
}

int main(int argc, char **argv) {
    int provided, rank, nranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    const char *layouts = NULL, *seeds_s = "1", *out_path = NULL, *pfargs = "";
    const char *sur_path = NULL, *summary = NULL, *label = "farm";
    long max_tasks = -1; double per_core = 0;
    int sur_only = 0, master_works = 1, steps = 200;
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (!strcmp(a, "--surrogate-only")) { sur_only = 1; continue; }
        if (i + 1 >= argc) { if (!rank) farm_usage(); MPI_Abort(MPI_COMM_WORLD, 1); }
        const char *v = argv[++i];
        if      (!strcmp(a, "--layouts"))        layouts = v;
        else if (!strcmp(a, "--seeds"))          seeds_s = v;
        else if (!strcmp(a, "--out"))            out_path = v;
        else if (!strcmp(a, "--pf-args"))        pfargs = v;
        else if (!strcmp(a, "--steps"))          steps = atoi(v);
        else if (!strcmp(a, "--max-tasks"))      max_tasks = atol(v);
        else if (!strcmp(a, "--tasks-per-core")) per_core = atof(v);
        else if (!strcmp(a, "--surrogate"))      sur_path = v;
        else if (!strcmp(a, "--summary"))        summary = v;
        else if (!strcmp(a, "--label"))          label = v;
        else if (!strcmp(a, "--master-works"))   master_works = atoi(v);
        else { if (!rank) farm_usage(); MPI_Abort(MPI_COMM_WORLD, 1); }
    }
    if (!layouts || steps < 1 || (!out_path && !sur_only)) {
        if (!rank) farm_usage();
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (read_layouts(layouts) < 1 || parse_seeds(seeds_s) < 1) {
        if (!rank) fprintf(stderr, "bad --layouts or --seeds\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    /* the pf_track arguments shared by every task (--steps goes to both) */
    static char pfbuf[2048], steps_s[16];
    snprintf(pfbuf, sizeof pfbuf, "%s", pfargs);
    snprintf(steps_s, sizeof steps_s, "%d", steps);
    pf_argv[pf_argc++] = "--steps"; pf_argv[pf_argc++] = steps_s;
    for (char *sv = NULL, *tok = strtok_r(pfbuf, " ", &sv); tok && pf_argc < MAX_PFARGS - 1;
         tok = strtok_r(NULL, " ", &sv)) {
        if (!strcmp(tok, "--steps") || !strcmp(tok, "--seed") || !strcmp(tok, "--label") ||
            !strcmp(tok, "--radars") || !strcmp(tok, "--radars-at") || !strcmp(tok, "--radar-file")) {
            if (!rank) fprintf(stderr, "--pf-args may not contain %s (set by the farm)\n", tok);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        pf_argv[pf_argc++] = tok;
    }

    if (sur_path && rank == 0 && write_surrogate(sur_path, steps)) MPI_Abort(MPI_COMM_WORLD, 1);
    if (sur_only) { MPI_Finalize(); return 0; }

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    char host[256]; gethostname(host, sizeof host); host[sizeof host - 1] = 0;
    for (char *c = host; *c; ++c) if (*c == '.' || *c == ',') { *c = 0; break; }
    int local = master_works && provided >= MPI_THREAD_SERIALIZED;
    if (!local && nranks == 1) {
        if (!rank) fprintf(stderr, "1 rank needs the master thread (MPI_THREAD_SERIALIZED, --master-works 1)\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    n_tasks = (long)n_lay * n_seeds;
    if (per_core > 0) max_tasks = (long)ceil(per_core * nranks * threads);
    if (max_tasks < 0 || max_tasks > n_tasks) max_tasks = n_tasks;

    /* nodes = distinct hosts */
    MPI_Comm shm; int shm_rank, is_leader, nnodes;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm);
    MPI_Comm_rank(shm, &shm_rank);
    is_leader = shm_rank == 0;
    MPI_Allreduce(&is_leader, &nnodes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Comm_free(&shm);

    MPI_Barrier(MPI_COMM_WORLD);
    farm_t0 = wtime();
    if (rank == 0) {
        Master M = { nranks, local, max_tasks, fopen(out_path, "w"), 0, 0, 0, 0, calloc(nranks, sizeof(long)) };
        if (!M.out) { fprintf(stderr, "cannot write %s\n", out_path); MPI_Abort(MPI_COMM_WORLD, 1); }
        fprintf(M.out, "task,layout_id,seed,rank,host,t_start,t_end,run_s,rc,%s\n", CSV_HEADER);
        fprintf(stderr, "[farm] %s: %d layouts x %d seeds = %ld tasks (running %ld), %d ranks x %d threads on %d node(s), "
                "master %s, MPI thread level %d\n", label, n_lay, n_seeds, n_tasks, max_tasks, nranks, threads,
                nnodes, local ? "thread in rank 0 (rank 0 also works)" : "rank 0 only", provided);
        if (local) {
            pthread_t th;
            pthread_create(&th, NULL, master_loop, &M);
            local_worker(rank, host);
            pthread_join(th, NULL);
        } else {
            master_loop(&M);
        }
        double makespan = M.t_last;               /* first task start = 0 */
        double wall = wtime() - farm_t0;
        int workers = nranks - (local ? 0 : 1);
        long mn = -1, mx = 0;
        for (int r = local ? 0 : 1; r < nranks; ++r) {
            if (mn < 0 || M.per_rank[r] < mn) mn = M.per_rank[r];
            if (M.per_rank[r] > mx) mx = M.per_rank[r];
        }
        double rph = makespan > 0 ? 3600.0 * M.n_done / makespan : 0;
        double busy = makespan > 0 ? M.busy / (workers * makespan) : 0;
        fprintf(stderr, "[farm] %s: %ld runs (%ld failed) in %.2f s: %.0f runs/h, %.1f runs/h/core, "
                "busy %.1f%%, mean run %.3f s, tasks per worker %ld..%ld\n",
                label, M.n_done, M.n_failed, makespan, rph, rph / (nranks * threads), 100 * busy,
                M.n_done ? M.busy / M.n_done : 0.0, mn, mx);
        fclose(M.out);
        if (summary) {
            FILE *s = fopen(summary, "a");
            if (s) {
                fseek(s, 0, SEEK_END);
                if (ftell(s) == 0)
                    fprintf(s, "label,nodes,ranks,threads_per_run,cores,workers,master,tasks,failed,"
                               "makespan_s,wall_s,runs_per_hour,runs_per_hour_per_core,busy_frac,"
                               "mean_run_s,core_s_per_run,min_tasks_per_worker,max_tasks_per_worker\n");
                fprintf(s, "%s,%d,%d,%d,%d,%d,%s,%ld,%ld,%.3f,%.3f,%.1f,%.3f,%.4f,%.4f,%.4f,%ld,%ld\n",
                        label, nnodes, nranks, threads, nranks * threads, workers,
                        local ? "thread" : "rank", M.n_done, M.n_failed, makespan, wall, rph,
                        rph / (nranks * threads), busy, M.n_done ? M.busy / M.n_done : 0.0,
                        M.n_done ? 3600.0 * nranks * threads / rph : 0.0, mn, mx);
                fclose(s);
            }
        }
        free(M.per_rank);
    } else {
        remote_worker(rank, host);
    }
    MPI_Finalize();
    return 0;
}
