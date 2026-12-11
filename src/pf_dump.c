/*
 * pf_dump.c - write the tracker's world (truth, radars, measurements, noise
 * and prior parameters) to CSV, for the library comparison (Stone Soup).
 *
 * The world comes from pf_world_build() / pf_config_from() in pf_driver.h,
 * the code pf_track_ref and the GPU back ends use; scripts/check_ref.sh
 * shows that it reproduces src/pf_track.c bit for bit. So for a given
 * --seed / --steps / --radars the files hold exactly the inputs pf_track
 * filters. pf_track itself is not modified.
 *
 * Output (PREFIX given with --out, e.g. results/ss_world/seed1):
 *   PREFIX_truth.csv   t,time_s,x,y,z,vx,vy,vz          t = 0..steps
 *   PREFIX_meas.csv    t,time_s,radar,range_m,az_rad,el_rad   t = 1..steps
 *   PREFIX_radars.csv  radar,x,y,z,sig_range_m,sig_az_rad,sig_el_rad
 *   PREFIX_params.csv  name,value  (seed, steps, dt, physics constants,
 *                      process noise, prior mean / sd, true impact point)
 * All numbers are printed with %.17g (exact double round trip).
 *
 * Conventions (same as pf_measure_d in pf_physics.inc):
 *   frame    flat earth, x east, y north, z up, metres
 *   range    |p - radar|
 *   az       atan2(dy, dx): from +x (east), counter-clockwise, (-pi, pi]
 *   el       atan2(dz, hypot(dx, dy)): from the horizontal plane
 *
 * Build:  gcc -O3 -std=c11 -Wall src/pf_dump.c -lm -o build/pf_dump
 * Run:    ./build/pf_dump --seed 1 --out results/ss_world/seed1 [--steps 200 --radars 3]
 */
#if defined(__GNUC__)
#  pragma GCC diagnostic ignored "-Wunused-function"   /* pf_run, pf_selftest */
#endif
#include "pf_driver.h"

static FILE *open_out(const char *prefix, const char *suffix) {
    char path[4096];
    snprintf(path, sizeof path, "%s_%s.csv", prefix, suffix);
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); exit(1); }
    return f;
}

int main(int argc, char **argv) {
    const char *out = NULL;
    /* strip --out PREFIX, pass the rest to the tracker's own parser */
    char **av = (char **)malloc(sizeof(char *) * (argc + 1));
    int ac = 0;
    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) { out = argv[++i]; continue; }
        av[ac++] = argv[i];
    }
    av[ac] = NULL;
    PfOpts o;
    if (!out) {
        fprintf(stderr, "usage: %s --out PREFIX [--seed X] [--steps S] [--radars R]\n", argv[0]);
        return 1;
    }
    if (pf_parse(ac, av, &o)) return 1;

    PfWorld W;
    if (pf_world_build(&o, &W)) return 1;
    PfConfig c;
    pf_config_from(&o, &W, &c);
    const int R = o.n_radars, S = o.steps;

    FILE *f = open_out(out, "truth");
    fprintf(f, "t,time_s,x,y,z,vx,vy,vz\n");
    for (int t = 0; t <= S; ++t) {
        fprintf(f, "%d,%.17g", t, t * DT);
        for (int k = 0; k < 6; ++k) fprintf(f, ",%.17g", W.truth[6 * t + k]);
        fputc('\n', f);
    }
    fclose(f);

    f = open_out(out, "meas");
    fprintf(f, "t,time_s,radar,range_m,az_rad,el_rad\n");
    for (int t = 1; t <= S; ++t)
        for (int k = 0; k < R; ++k) {
            const Meas_d *m = &W.meas[(t - 1) * R + k];
            fprintf(f, "%d,%.17g,%d,%.17g,%.17g,%.17g\n", t, t * DT, k, m->r, m->az, m->el);
        }
    fclose(f);

    f = open_out(out, "radars");
    fprintf(f, "radar,x,y,z,sig_range_m,sig_az_rad,sig_el_rad\n");
    for (int k = 0; k < R; ++k)
        fprintf(f, "%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", k, W.radar[k].x, W.radar[k].y,
                W.radar[k].z, SIG_R, SIG_ANG, SIG_ANG);
    fclose(f);

    f = open_out(out, "params");
    fprintf(f, "name,value\n");
    fprintf(f, "seed,%llu\nsteps,%d\nradars,%d\n", (unsigned long long)o.seed, S, R);
    fprintf(f, "dt,%.17g\ndt_impact,%.17g\ntruth_substeps,10\n", DT, DT_IMPACT);
    fprintf(f, "g0,%.17g\nrho0,%.17g\nh_scale,%.17g\nbeta,%.17g\n", G0, RHO0, H_SCALE, BETA);
    fprintf(f, "sig_range_m,%.17g\nsig_ang_rad,%.17g\nsig_acc,%.17g\n", SIG_R, SIG_ANG, SIG_ACC);
    /* process noise as the tracker applies it: per axis one N(0,1) draw n,
       position += qp n, velocity += qv n (discrete white-noise acceleration) */
    fprintf(f, "qp,%.17g\nqv,%.17g\n", (double)c.qp, (double)c.qv);
    static const char *nm[6] = { "x", "y", "z", "vx", "vy", "vz" };
    for (int k = 0; k < 6; ++k) fprintf(f, "prior_%s,%.17g\n", nm[k], (double)c.prior[k]);
    for (int k = 0; k < 6; ++k) fprintf(f, "prior_sd_%s,%.17g\n", nm[k], (double)c.psig[k]);
    fprintf(f, "true_impact_x,%.17g\ntrue_impact_y,%.17g\n", W.tix, W.tiy);
    fprintf(f, "resample_ess_frac,0.5\nensemble,%ld\n", o.ensemble);
    fclose(f);

    fprintf(stderr, "[pf_dump] seed=%llu steps=%d radars=%d -> %s_{truth,meas,radars,params}.csv"
            " (true impact %.1f, %.1f)\n", (unsigned long long)o.seed, S, R, out, W.tix, W.tiy);
    pf_world_free(&W);
    free(av);
    return 0;
}
