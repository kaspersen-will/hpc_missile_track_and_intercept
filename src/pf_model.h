/*
 * pf_model.h - the tracker's model, shared by every back end.
 *
 * One copy of the physics, measurement model and counter-based RNG for
 *   - pf_track_ref.c   CPU reference (C11 + OpenMP), runs on a laptop
 *   - pf_track_cuda.cu CUDA back end (functions become __host__ __device__)
 *   - a later OpenACC back end (functions get "acc routine seq")
 * so all back ends draw the same random numbers for the same
 * (seed, stream, step, index) and differ only in floating-point rounding.
 *
 * src/pf_track.c (the published OpenMP program, jobs 34211 / 37988) is left
 * untouched; the double instance of this header uses the same expressions,
 * and pf_track_ref reproduces its CSV rows bit for bit at 1 thread.
 *
 * PRECISION
 *   default      everything in double (FP64)
 *   -DPF_FP32    particle state and per-particle physics in float ("real");
 *                weights, log-weights, CDF, reductions, the true trajectory
 *                and the simulated measurements stay double. The world is
 *                therefore identical in both builds; only the tracker's
 *                arithmetic changes (precision-sensitivity experiment).
 *
 * Naming: *_d = double instance (world: truth, measurements),
 *         *_r = "real" instance (tracker particles). In an FP64 build the
 *         _r names are aliases of the _d ones.
 */
#ifndef PF_MODEL_H
#define PF_MODEL_H

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__)
#  define PF_HD static inline __host__ __device__
#elif defined(_OPENACC)
#  define PF_HD _Pragma("acc routine seq") static inline
#else
#  define PF_HD static inline
#endif

/* ------------------------------------------------------------------ */
/* Constants (identical to src/pf_track.c)                             */
/* ------------------------------------------------------------------ */
#define G0        9.80665     /* m/s^2                                  */
#define RHO0      1.225       /* kg/m^3 sea-level density               */
#define H_SCALE   7200.0      /* m, atmosphere scale height             */
#define BETA      5000.0      /* kg/m^2 ballistic coefficient           */
#define DT        0.1         /* s, radar update period (10 Hz)         */
#define DT_IMPACT 0.1         /* s, integrator step for impact ensemble */
#define SIG_R     50.0        /* m, range noise                         */
#define SIG_ANG   2.0e-3      /* rad, azimuth/elevation noise           */
#define SIG_ACC   3.0         /* m/s^2, process (unmodelled accel) noise*/
#define PRIOR_POS 200.0       /* m, initial position uncertainty        */
#define PRIOR_VEL 30.0        /* m/s, initial velocity uncertainty      */
#define PF_PI     3.14159265358979323846
#define MAX_RADARS 64
#define DEADLINE_MS 100.0

#ifdef PF_FP32
typedef float real;
#  define PF_PREC "fp32"
#else
typedef double real;
#  define PF_PREC "fp64"
#endif
#define R_(x) ((real)(x))

/* ------------------------------------------------------------------ */
/* Counter-based RNG (splitmix64 finaliser), same as src/pf_track.c    */
/* ------------------------------------------------------------------ */
PF_HD uint64_t pf_mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
PF_HD uint64_t pf_rng_key(uint64_t seed, uint64_t stream, uint64_t step, uint64_t idx) {
    return pf_mix64(pf_mix64(pf_mix64(seed ^ (stream << 56)) ^ step) ^ idx);
}
/* uniform in (0,1), 53 random bits. Used for indices / resampling offsets
   in every build, so particle selection does not depend on precision. */
PF_HD double pf_u01_d(uint64_t key, uint64_t c) {
    return ((pf_mix64(key + c) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
#ifdef PF_FP32
/* 24 random bits (the top bits of the same hash), integer + float ops only,
   so FP32 Box-Muller never touches FP64 units. Result in (0, 1]. */
PF_HD float pf_u01_r(uint64_t key, uint64_t c) {
    return (float)(pf_mix64(key + c) >> 40) * 0x1p-24f + 0x1p-25f;
}
#endif
enum { S_TRUTHNOISE = 1, S_INIT, S_PROC, S_RESAMPLE, S_IMPACT, S_MEAS, S_ROUGH };

/* ------------------------------------------------------------------ */
/* Physics instances                                                   */
/* ------------------------------------------------------------------ */
#define PF_T      double
#define PF_FN(x)  x##_d
#define PF_C(x)   ((double)(x))
#define PF_M(f)   f
#include "pf_physics.inc"
#undef PF_T
#undef PF_FN
#undef PF_C
#undef PF_M

#ifdef PF_FP32
#  define PF_T      float
#  define PF_FN(x)  x##_r
#  define PF_C(x)   ((float)(x))
#  define PF_M(fn)  fn##f
#  include "pf_physics.inc"
#  undef PF_T
#  undef PF_FN
#  undef PF_C
#  undef PF_M
#else
#  define pf_u01_r                pf_u01_d
#  define Vec3_r                  Vec3_d
#  define Meas_r                  Meas_d
#  define pf_deriv_r              pf_deriv_d
#  define pf_rk4_r                pf_rk4_d
#  define pf_propagate_to_ground_r pf_propagate_to_ground_d
#  define pf_measure_r            pf_measure_d
#  define pf_wrap_pi_r            pf_wrap_pi_d
#  define pf_gauss_r              pf_gauss_d
#endif

typedef struct { real s[6]; } State;            /* x y z vx vy vz */

/* ------------------------------------------------------------------ */
/* Per-particle stage bodies. Every back end calls exactly these, so   */
/* the back ends differ only in how they loop, reduce and move data.   */
/* ------------------------------------------------------------------ */

/* Initial prior draw for particle i. */
PF_HD void pf_init_particle(real *s, const real *prior, const real *psig,
                            uint64_t seed, long i) {
    uint64_t key = pf_rng_key(seed, S_INIT, 0, (uint64_t)i);
    for (int c = 0; c < 6; ++c) s[c] = prior[c] + psig[c] * pf_gauss_r(key, (uint64_t)c);
}

/* Predict: one RK4 step + process noise (qp on position, qv on velocity). */
PF_HD void pf_predict_particle(real *s, uint64_t seed, int t, long i, real qp, real qv) {
    uint64_t key = pf_rng_key(seed, S_PROC, (uint64_t)t, (uint64_t)i);
    pf_rk4_r(s, R_(DT));
    for (int c = 0; c < 3; ++c) {
        real n = pf_gauss_r(key, (uint64_t)c);
        s[c]     += qp * n;
        s[c + 3] += qv * n;
    }
}

/* log / exp of a weight. Weights are stored in double in every build; in
   the FP32 build the transcendental itself is evaluated in float so the
   weight stage does not fall back to (slow) FP64 units on the GPU. A
   weight below ~1e-38 of the best particle then counts as 0 (FP64: 1e-308);
   it carries no mass either way. */
PF_HD double pf_log_w(double w) {
#ifdef PF_FP32
    return (double)logf((float)w);
#else
    return log(w);
#endif
}
PF_HD double pf_exp_w(double x) {
#ifdef PF_FP32
    return (double)expf((float)x);
#else
    return exp(x);
#endif
}

/* Unnormalised log-weight: log(previous weight) + log-likelihood of all
   radar measurements of this step. Accumulated in double. */
PF_HD double pf_loglik(const real *s, double w_prev, const Vec3_r *radar,
                       const Meas_r *mt, int n_radars, real inv_r2, real inv_a2) {
    double lw = pf_log_w(w_prev);
    for (int k = 0; k < n_radars; ++k) {
        Meas_r h = pf_measure_r(s, radar[k]);
        real dr = h.r - mt[k].r;
        real da = pf_wrap_pi_r(h.az - mt[k].az);
        real de = h.el - mt[k].el;
        lw += R_(-0.5) * (dr * dr * inv_r2 + (da * da + de * de) * inv_a2);
    }
    return lw;
}

/* Regularisation jitter after resampling (sd from the cloud's spread). */
PF_HD void pf_roughen_particle(real *s, const real *sd, uint64_t seed, int t, long i) {
    uint64_t key = pf_rng_key(seed, S_ROUGH, (uint64_t)t, (uint64_t)i);
    for (int c = 0; c < 6; ++c) s[c] += sd[c] * pf_gauss_r(key, (uint64_t)c);
}

/* First j with cdf[j] >= u (cdf non-decreasing, cdf[N-1] = 1). This is
   the particle the serial systematic walk picks for the same u. */
PF_HD long pf_lower_bound(const double *cdf, long N, double u) {
    long a = 0, b = N - 1;
    while (a < b) { long m = (a + b) / 2; if (cdf[m] < u) a = m + 1; else b = m; }
    return a;
}

/* Impact ensemble member m: pick a particle (uniformly after a resample,
   else by weight through the CDF), integrate it to the ground.
   Returns 1 and the impact point on a hit. */
PF_HD int pf_impact_member(const State *p, const double *cdf, long N,
                           int weights_uniform, uint64_t seed, int t, long m,
                           double *ix, double *iy) {
    double u = pf_u01_d(pf_rng_key(seed, S_IMPACT, (uint64_t)t, (uint64_t)m), 0);
    long idx;
    if (weights_uniform) { idx = (long)(u * N); if (idx >= N) idx = N - 1; }
    else idx = pf_lower_bound(cdf, N, u);
    real s[6], x, y;
    for (int c = 0; c < 6; ++c) s[c] = p[idx].s[c];
    if (!pf_propagate_to_ground_r(s, R_(DT_IMPACT), &x, &y)) return 0;
    *ix = x; *iy = y;
    return 1;
}

#endif /* PF_MODEL_H */
