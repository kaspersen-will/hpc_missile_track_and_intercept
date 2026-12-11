/*
 * pf_physics.inc - physics + measurement model, written once for one
 * floating-point type. Included by pf_model.h only, once per precision:
 *
 *   PF_T        the scalar type (double or float)
 *   PF_FN(x)    name with the precision suffix (x##_d or x##_r)
 *   PF_C(x)     a literal / constant in that type
 *   PF_M(f)     the libm function for that type (exp or expf, ...)
 *
 * The expressions are copied token for token from src/pf_track.c, so the
 * double instance compiles to the same arithmetic as the published OpenMP
 * program (checked locally: pf_track_ref reproduces pf_track bit for bit).
 * No memcpy: loops instead, so the same code builds for the GPU.
 */

typedef struct { PF_T x, y, z; } PF_FN(Vec3);
typedef struct { PF_T r, az, el; } PF_FN(Meas);

PF_HD void PF_FN(pf_deriv)(const PF_T *s, PF_T *d) {
    PF_T vx = s[3], vy = s[4], vz = s[5];
    PF_T z = s[2] > PF_C(0.0) ? s[2] : PF_C(0.0);
    PF_T rho = PF_C(RHO0) * PF_M(exp)(-z / PF_C(H_SCALE));
    PF_T v = PF_M(sqrt)(vx * vx + vy * vy + vz * vz);
    PF_T k = PF_C(-0.5) * rho * v / PF_C(BETA);
    d[0] = vx; d[1] = vy; d[2] = vz;
    d[3] = k * vx; d[4] = k * vy; d[5] = k * vz - PF_C(G0);
}

PF_HD void PF_FN(pf_rk4)(PF_T *s, PF_T h) {
    PF_T k1[6], k2[6], k3[6], k4[6], t[6];
    PF_FN(pf_deriv)(s, k1);
    for (int i = 0; i < 6; ++i) t[i] = s[i] + PF_C(0.5) * h * k1[i];
    PF_FN(pf_deriv)(t, k2);
    for (int i = 0; i < 6; ++i) t[i] = s[i] + PF_C(0.5) * h * k2[i];
    PF_FN(pf_deriv)(t, k3);
    for (int i = 0; i < 6; ++i) t[i] = s[i] + h * k3[i];
    PF_FN(pf_deriv)(t, k4);
    for (int i = 0; i < 6; ++i)
        s[i] += h / PF_C(6.0) * (k1[i] + PF_C(2) * k2[i] + PF_C(2) * k3[i] + k4[i]);
}

/* Integrate to z = 0; impact (x,y) by linear interpolation. 1 = hit. */
PF_HD int PF_FN(pf_propagate_to_ground)(PF_T *s, PF_T h, PF_T *ix, PF_T *iy) {
    for (int it = 0; it < 200000; ++it) {
        PF_T prev[6];
        for (int c = 0; c < 6; ++c) prev[c] = s[c];
        PF_FN(pf_rk4)(s, h);
        if (s[2] <= PF_C(0.0)) {
            PF_T f = prev[2] / (prev[2] - s[2]);
            *ix = prev[0] + f * (s[0] - prev[0]);
            *iy = prev[1] + f * (s[1] - prev[1]);
            return 1;
        }
    }
    return 0;
}

/* ---- Variable ballistic coefficient (debris stage, src/pf_debris.h) ----
   pf_deriv / pf_rk4 with BETA replaced by the argument beta, expressions
   otherwise token for token the same (the functions above are unchanged).
   With beta == BETA the result is bit-identical: x / 5000.0 is the same
   IEEE division whether 5000.0 is a literal or a variable. beta = +inf
   gives k = -0 exactly, i.e. a drag-free trajectory (analytic test). */
PF_HD void PF_FN(pf_deriv_b)(const PF_T *s, PF_T *d, PF_T beta) {
    PF_T vx = s[3], vy = s[4], vz = s[5];
    PF_T z = s[2] > PF_C(0.0) ? s[2] : PF_C(0.0);
    PF_T rho = PF_C(RHO0) * PF_M(exp)(-z / PF_C(H_SCALE));
    PF_T v = PF_M(sqrt)(vx * vx + vy * vy + vz * vz);
    PF_T k = PF_C(-0.5) * rho * v / beta;
    d[0] = vx; d[1] = vy; d[2] = vz;
    d[3] = k * vx; d[4] = k * vy; d[5] = k * vz - PF_C(G0);
}

PF_HD void PF_FN(pf_rk4_b)(PF_T *s, PF_T h, PF_T beta) {
    PF_T k1[6], k2[6], k3[6], k4[6], t[6];
    PF_FN(pf_deriv_b)(s, k1, beta);
    for (int i = 0; i < 6; ++i) t[i] = s[i] + PF_C(0.5) * h * k1[i];
    PF_FN(pf_deriv_b)(t, k2, beta);
    for (int i = 0; i < 6; ++i) t[i] = s[i] + PF_C(0.5) * h * k2[i];
    PF_FN(pf_deriv_b)(t, k3, beta);
    for (int i = 0; i < 6; ++i) t[i] = s[i] + h * k3[i];
    PF_FN(pf_deriv_b)(t, k4, beta);
    for (int i = 0; i < 6; ++i)
        s[i] += h / PF_C(6.0) * (k1[i] + PF_C(2) * k2[i] + PF_C(2) * k3[i] + k4[i]);
}

/* Dynamic pressure q = rho(z) v^2 / 2 (Pa), same atmosphere as pf_deriv. */
PF_HD PF_T PF_FN(pf_qdyn)(const PF_T *s) {
    PF_T z = s[2] > PF_C(0.0) ? s[2] : PF_C(0.0);
    PF_T rho = PF_C(RHO0) * PF_M(exp)(-z / PF_C(H_SCALE));
    return PF_C(0.5) * rho * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]);
}

PF_HD PF_FN(Meas) PF_FN(pf_measure)(const PF_T *s, PF_FN(Vec3) r) {
    PF_T dx = s[0] - r.x, dy = s[1] - r.y, dz = s[2] - r.z;
    PF_T h = PF_M(sqrt)(dx * dx + dy * dy);
    PF_FN(Meas) m;
    m.r  = PF_M(sqrt)(h * h + dz * dz);
    m.az = PF_M(atan2)(dy, dx);
    m.el = PF_M(atan2)(dz, h);
    return m;
}

PF_HD PF_T PF_FN(pf_wrap_pi)(PF_T a) {
    while (a > PF_C(PF_PI)) a -= PF_C(2 * PF_PI);
    while (a < -PF_C(PF_PI)) a += PF_C(2 * PF_PI);
    return a;
}

/* Standard normal, Box-Muller; c selects the pair. */
PF_HD PF_T PF_FN(pf_gauss)(uint64_t key, uint64_t c) {
    PF_T u1 = PF_FN(pf_u01)(key, 2 * c), u2 = PF_FN(pf_u01)(key, 2 * c + 1);
    return PF_M(sqrt)(PF_C(-2.0) * PF_M(log)(u1)) * PF_M(cos)(PF_C(6.283185307179586) * u2);
}
