/*
 * pf_track_cuda.cu - CUDA back end of the particle-filter tracker.
 *
 * Same CLI and CSV as pf_track_ref (pf_driver.h); the physics, measurement
 * model and counter-based RNG come from pf_model.h as __host__ __device__
 * functions, so for the same (seed, step, index) the GPU draws exactly the
 * random numbers the CPU draws. Results differ only by rounding (CUDA libm,
 * FMA contraction, reduction / scan order).
 *
 * WHAT LIVES ON THE DEVICE (allocated once, resident for the whole run)
 *   particles p, pnew (State = 6 x real), w, logw, cdf (double),
 *   radar positions, ALL measurements (uploaded once in setup),
 *   reduction partials, a small block of device scalars, CUB scan scratch.
 *   The particles are drawn from the prior ON the device (k_init): the
 *   particle cloud never crosses PCIe in the default --transfer resident.
 *
 * WHAT MOVES EACH UPDATE (--transfer resident)
 *   D2H 48 B   maxlw, wsum, sum w^2, weighted mean (x, y, z) -> the host
 *              needs ESS to decide on resampling, and the estimate is the
 *              tracker's output.
 *   D2H 40 B   impact sums (only on impact updates, every 10th).
 *   Nothing H2D. The resample decision (ESS < N/2) is taken on the host,
 *   the resample offset u0 is a kernel argument.
 * --transfer step is the naive port for comparison: the host owns the
 *   particles, so p and w go H2D before predict and D2H after the update
 *   (2 x 56 B x N per update).
 *
 * KERNELS (BS = 256 threads; reductions are deterministic two-pass:
 * per-block partials, then one block sums the partials in a fixed order,
 * no floating-point atomics)
 *   predict   k_predict           1 thread / particle: RK4 + process noise
 *   weight    k_loglik            log-likelihood, block max     (grid-stride)
 *             k_final_max         -> maxlw
 *             k_exp_sum           w = exp(logw - maxlw), block sums
 *             k_final_sum<1>      -> wsum
 *             k_normalise         w /= wsum; sum w^2, sum w x, w y, w z
 *             k_final_sum<4>      -> ESS, estimate            then D2H 48 B
 *   resample  cub::DeviceScan::InclusiveSum   cdf = prefix sum of w
 *             k_set_last          cdf[N-1] = 1 (as on the CPU)
 *             k_resample          output i -> lower_bound(cdf, u0 + i/N)
 *                                 (the same parent the serial walk picks),
 *                                 w = 1/N, block sums of s and s^2
 *             k_final_sum<12>, k_sd       roughening bandwidth per component
 *             k_roughen           Gaussian jitter
 *   impact    (scan + k_set_last if the weights are not uniform)
 *             k_impact            1 thread / ensemble member: integrate to
 *                                 the ground (64-thread blocks: M = 2000 is
 *                                 a small grid, spread it over the SMs)
 *             k_final_sum<5>      -> sums                     then D2H 40 B
 *
 * Resampling is on the GPU (decision for the report): on the CPU it would
 * need the whole cloud and the weights D2H and the new cloud H2D at every
 * resample (~100 MB at N = 1e6, about 1 in 3 updates). The scan is CUB's
 * (ships with CUDA); its summation order differs from the CPU running sum,
 * so a particle exactly at a CDF boundary can pick a neighbouring parent.
 * The self-test quantifies that (it is 0 in practice).
 *
 * TIMING
 *   stage columns: cudaEvent pairs around each stage's kernels (device time)
 *   h2d_s / d2h_s: cudaEvent pairs around each copy
 *   cycle_*: host wall clock per update, taken after the update's results
 *            are on the host (real latency incl. launch + sync overhead)
 *   setup (context, allocation, upload, one warm-up update that also loads
 *   every kernel module) is reported in t_setup and excluded from t_total.
 *
 * Build (on the GPU node):
 *   nvcc -O3 -std=c++17 -arch=native src/pf_track_cuda.cu -o build/pf_track_cuda
 *   add -DPF_FP32 for the FP32 build; fat binary for both GPU nodes:
 *   -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120
 * Run:
 *   ./build/pf_track_cuda --particles 1000000 --steps 200
 *   ./build/pf_track_cuda --particles 100000 --selftest 50   (vs CPU back end)
 */
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include "pf_backend_cpu.h"
#include "pf_driver.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {                  \
    fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n", __FILE__, __LINE__,     \
            cudaGetErrorString(e_), #x); exit(3); } } while (0)
#define CK_LAUNCH() CK(cudaGetLastError())

#define BS 256                 /* threads per block, particle kernels      */
#define IMP_BS 64              /* threads per block, impact ensemble       */
#define RED_BLOCKS_MAX 1024    /* cap on blocks (= partials) per reduction */
#define RED_NV_MAX 12          /* most values reduced at once (moments)    */

/* device scalar block */
enum { SC_MAXLW = 0, SC_WSUM = 1, SC_W2 = 2, SC_MX = 3, SC_MY = 4, SC_MZ = 5,
       SC_MOM = 6,             /* 6 sums of s, then 6 sums of s^2          */
       SC_IMP = 18,            /* sx, sy, sxx, syy, hit                    */
       SC_COUNT = 24 };

struct Real6 { real v[6]; };

/* ------------------------------------------------------------------ */
/* Block reductions (shared memory tree, NB = blockDim.x)              */
/* ------------------------------------------------------------------ */
/* out[k * stride + blockIdx.x] = sum over the block of v[k] */
template <int NB, int NV>
__device__ __forceinline__ void block_sum_to(const double (&v)[NV], double *out, int stride) {
    __shared__ double sh[NV][NB];
    const int tid = threadIdx.x;
#pragma unroll
    for (int k = 0; k < NV; ++k) sh[k][tid] = v[k];
    __syncthreads();
    for (int o = NB / 2; o > 0; o >>= 1) {
        if (tid < o) {
#pragma unroll
            for (int k = 0; k < NV; ++k) sh[k][tid] += sh[k][tid + o];
        }
        __syncthreads();
    }
    if (tid == 0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) out[(size_t)k * stride + blockIdx.x] = sh[k][0];
    }
}

/* out[blockIdx.x] = max over the block of v */
template <int NB>
__device__ __forceinline__ void block_max_to(double v, double *out) {
    __shared__ double sh[NB];
    const int tid = threadIdx.x;
    sh[tid] = v;
    __syncthreads();
    for (int o = NB / 2; o > 0; o >>= 1) {
        if (tid < o && sh[tid + o] > sh[tid]) sh[tid] = sh[tid + o];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = sh[0];
}

/* One block: out[k] = sum of the n partials of value k (part[k*n + b]). */
template <int NV>
__global__ void k_final_sum(const double *__restrict__ part, int n, double *__restrict__ out) {
    double v[NV];
#pragma unroll
    for (int k = 0; k < NV; ++k) v[k] = 0.0;
    for (int b = threadIdx.x; b < n; b += BS) {
#pragma unroll
        for (int k = 0; k < NV; ++k) v[k] += part[(size_t)k * n + b];
    }
    block_sum_to<BS, NV>(v, out, 1);
}

__global__ void k_final_max(const double *__restrict__ part, int n, double *__restrict__ out) {
    double m = -INFINITY;
    for (int b = threadIdx.x; b < n; b += BS) if (part[b] > m) m = part[b];
    block_max_to<BS>(m, out);
}

/* ------------------------------------------------------------------ */
/* Stage kernels                                                       */
/* ------------------------------------------------------------------ */
__global__ void k_init(State *__restrict__ p, double *__restrict__ w, long N,
                       Real6 prior, Real6 psig, uint64_t seed) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= N) return;
    real s[6];
    pf_init_particle(s, prior.v, psig.v, seed, i);
#pragma unroll
    for (int c = 0; c < 6; ++c) p[i].s[c] = s[c];
    w[i] = 1.0 / N;
}

__global__ void k_predict(State *__restrict__ p, long N, uint64_t seed, int t, real qp, real qv) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= N) return;
    real s[6];
#pragma unroll
    for (int c = 0; c < 6; ++c) s[c] = p[i].s[c];
    pf_predict_particle(s, seed, t, i, qp, qv);
#pragma unroll
    for (int c = 0; c < 6; ++c) p[i].s[c] = s[c];
}

__global__ void k_loglik(const State *__restrict__ p, const double *__restrict__ w,
                         double *__restrict__ logw, long N,
                         const Vec3_r *__restrict__ radar, const Meas_r *__restrict__ mt,
                         int n_radars, real inv_r2, real inv_a2, double *__restrict__ part) {
    double m = -INFINITY;
    for (long i = blockIdx.x * (long)BS + threadIdx.x; i < N; i += (long)gridDim.x * BS) {
        real s[6];
#pragma unroll
        for (int c = 0; c < 6; ++c) s[c] = p[i].s[c];
        double lw = pf_loglik(s, w[i], radar, mt, n_radars, inv_r2, inv_a2);
        logw[i] = lw;
        if (lw > m) m = lw;
    }
    block_max_to<BS>(m, part);
}

__global__ void k_exp_sum(const double *__restrict__ logw, double *__restrict__ w, long N,
                          const double *__restrict__ scal, double *__restrict__ part) {
    const double maxlw = scal[SC_MAXLW];
    double v[1] = { 0.0 };
    for (long i = blockIdx.x * (long)BS + threadIdx.x; i < N; i += (long)gridDim.x * BS) {
        double e = pf_exp_w(logw[i] - maxlw);
        w[i] = e;
        v[0] += e;
    }
    block_sum_to<BS, 1>(v, part, gridDim.x);
}

__global__ void k_normalise(double *__restrict__ w, const State *__restrict__ p, long N,
                            const double *__restrict__ scal, double *__restrict__ part) {
    const double wsum = scal[SC_WSUM];
    double v[4] = { 0.0, 0.0, 0.0, 0.0 };
    for (long i = blockIdx.x * (long)BS + threadIdx.x; i < N; i += (long)gridDim.x * BS) {
        double wi = w[i] / wsum;
        w[i] = wi;
        v[0] += wi * wi;
        v[1] += wi * p[i].s[0]; v[2] += wi * p[i].s[1]; v[3] += wi * p[i].s[2];
    }
    block_sum_to<BS, 4>(v, part, gridDim.x);
}

__global__ void k_set_last(double *cdf, long N) { cdf[N - 1] = 1.0; }

__global__ void k_resample(const State *__restrict__ p, State *__restrict__ pnew,
                           double *__restrict__ w, const double *__restrict__ cdf,
                           long N, double u0, double *__restrict__ part) {
    double v[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) v[k] = 0.0;
    for (long i = blockIdx.x * (long)BS + threadIdx.x; i < N; i += (long)gridDim.x * BS) {
        double u = u0 + (double)i / N;
        long j = pf_lower_bound(cdf, N, u);
        State s = p[j];
        pnew[i] = s;
        w[i] = 1.0 / N;
#pragma unroll
        for (int c = 0; c < 6; ++c) {
            v[c]     += s.s[c];
            v[c + 6] += (double)s.s[c] * s.s[c];
        }
    }
    block_sum_to<BS, 12>(v, part, gridDim.x);
}

__global__ void k_sd(const double *__restrict__ scal, long N, double h_opt, real *__restrict__ sd) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int c = 0; c < 6; ++c) {
        double mean = scal[SC_MOM + c] / N, var = scal[SC_MOM + 6 + c] / N - mean * mean;
        sd[c] = (real)(h_opt * sqrt(var > 0 ? var : 0));
    }
}

__global__ void k_roughen(State *__restrict__ p, long N, const real *__restrict__ sd_g,
                          uint64_t seed, int t) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= N) return;
    real sd[6], s[6];
#pragma unroll
    for (int c = 0; c < 6; ++c) { sd[c] = sd_g[c]; s[c] = p[i].s[c]; }
    pf_roughen_particle(s, sd, seed, t, i);
#pragma unroll
    for (int c = 0; c < 6; ++c) p[i].s[c] = s[c];
}

__global__ void k_impact(const State *__restrict__ p, const double *__restrict__ cdf, long N,
                         int weights_uniform, uint64_t seed, int t, long M,
                         double *__restrict__ part) {
    double v[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
    for (long m = blockIdx.x * (long)IMP_BS + threadIdx.x; m < M; m += (long)gridDim.x * IMP_BS) {
        double ix, iy;
        if (pf_impact_member(p, cdf, N, weights_uniform, seed, t, m, &ix, &iy)) {
            v[0] += ix; v[1] += iy; v[2] += ix * ix; v[3] += iy * iy; v[4] += 1.0;
        }
    }
    block_sum_to<IMP_BS, 5>(v, part, gridDim.x);
}

/* ------------------------------------------------------------------ */
/* Back-end state                                                      */
/* ------------------------------------------------------------------ */
enum { EV_H2D0, EV_H2D1, EV_P0, EV_P1, EV_W0, EV_W1, EV_WD, EV_R0, EV_R1,
       EV_I0, EV_I1, EV_ID, EV_D2H0, EV_D2H1, EV_COUNT };

struct GpuCtx {
    PfConfig cfg;
    long N;
    int grid_n, red_blocks, imp_blocks;
    char devname[160];
    State *d_p, *d_pnew;
    double *d_w, *d_logw, *d_cdf, *d_part, *d_scal;
    real *d_sd;
    Vec3_r *d_radar;
    Meas_r *d_meas;
    void *d_scan_tmp;
    size_t scan_bytes;
    double *h_scal;            /* pinned */
    State *h_p;                /* pinned host mirror (--transfer step) */
    double *h_w;
    cudaEvent_t ev[EV_COUNT];
    int did_h2d, did_res, did_imp, did_d2h;
    PfTimes tm;
};

static float gpu_ms(GpuCtx *g, int a, int b) {
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, g->ev[a], g->ev[b]));
    return ms;
}

static void gpu_scan_cdf(GpuCtx *g) {
    size_t bytes = g->scan_bytes;
    CK(cub::DeviceScan::InclusiveSum(g->d_scan_tmp, bytes, g->d_w, g->d_cdf, (int)g->N));
    k_set_last<<<1, 1>>>(g->d_cdf, g->N);
    CK_LAUNCH();
}

static void gpu_download_state(GpuCtx *g) {    /* --transfer step: device -> host mirror */
    const long N = g->N;
    CK(cudaEventRecord(g->ev[EV_D2H0]));
    CK(cudaMemcpyAsync(g->h_p, g->d_p, sizeof(State) * N, cudaMemcpyDeviceToHost));
    CK(cudaMemcpyAsync(g->h_w, g->d_w, sizeof(double) * N, cudaMemcpyDeviceToHost));
    CK(cudaEventRecord(g->ev[EV_D2H1]));
    g->did_d2h = 1;
    g->tm.d2h_bytes += (double)(sizeof(State) + sizeof(double)) * N;
}

static void gpu_init(void *vc) {
    GpuCtx *g = (GpuCtx *)vc;
    Real6 prior, psig;
    for (int c = 0; c < 6; ++c) { prior.v[c] = g->cfg.prior[c]; psig.v[c] = g->cfg.psig[c]; }
    k_init<<<g->grid_n, BS>>>(g->d_p, g->d_w, g->N, prior, psig, g->cfg.seed);
    CK_LAUNCH();
    if (g->cfg.transfer_step) {
        gpu_download_state(g);
        CK(cudaEventSynchronize(g->ev[EV_D2H1]));
        g->tm.d2h += 1e-3 * gpu_ms(g, EV_D2H0, EV_D2H1);
        g->did_d2h = 0;
    }
}

static void gpu_predict(void *vc, int t) {
    GpuCtx *g = (GpuCtx *)vc;
    const long N = g->N;
    if (g->cfg.transfer_step) {
        CK(cudaEventRecord(g->ev[EV_H2D0]));
        CK(cudaMemcpyAsync(g->d_p, g->h_p, sizeof(State) * N, cudaMemcpyHostToDevice));
        CK(cudaMemcpyAsync(g->d_w, g->h_w, sizeof(double) * N, cudaMemcpyHostToDevice));
        CK(cudaEventRecord(g->ev[EV_H2D1]));
        g->did_h2d = 1;
        g->tm.h2d_bytes += (double)(sizeof(State) + sizeof(double)) * N;
    }
    CK(cudaEventRecord(g->ev[EV_P0]));
    k_predict<<<g->grid_n, BS>>>(g->d_p, N, g->cfg.seed, t, g->cfg.qp, g->cfg.qv);
    CK_LAUNCH();
    CK(cudaEventRecord(g->ev[EV_P1]));
}

static void gpu_weight(void *vc, int t, PfWeightOut *out) {
    GpuCtx *g = (GpuCtx *)vc;
    const long N = g->N;
    const int nb = g->red_blocks, R = g->cfg.n_radars;
    CK(cudaEventRecord(g->ev[EV_W0]));
    k_loglik<<<nb, BS>>>(g->d_p, g->d_w, g->d_logw, N, g->d_radar,
                         g->d_meas + (size_t)(t - 1) * R, R,
                         g->cfg.inv_r2, g->cfg.inv_a2, g->d_part);
    CK_LAUNCH();
    k_final_max<<<1, BS>>>(g->d_part, nb, g->d_scal + SC_MAXLW);
    CK_LAUNCH();
    k_exp_sum<<<nb, BS>>>(g->d_logw, g->d_w, N, g->d_scal, g->d_part);
    CK_LAUNCH();
    k_final_sum<1><<<1, BS>>>(g->d_part, nb, g->d_scal + SC_WSUM);
    CK_LAUNCH();
    k_normalise<<<nb, BS>>>(g->d_w, g->d_p, N, g->d_scal, g->d_part);
    CK_LAUNCH();
    k_final_sum<4><<<1, BS>>>(g->d_part, nb, g->d_scal + SC_W2);
    CK_LAUNCH();
    CK(cudaEventRecord(g->ev[EV_W1]));
    CK(cudaMemcpyAsync(g->h_scal, g->d_scal, sizeof(double) * (SC_MZ + 1), cudaMemcpyDeviceToHost));
    CK(cudaEventRecord(g->ev[EV_WD]));
    CK(cudaEventSynchronize(g->ev[EV_WD]));
    g->tm.d2h_bytes += sizeof(double) * (SC_MZ + 1);

    const double *h = g->h_scal;
    out->maxlw = h[SC_MAXLW];
    if (!(h[SC_MAXLW] > -INFINITY && h[SC_MAXLW] < INFINITY)) {
        out->ess = 0; out->mx = out->my = out->mz = 0;
        return;
    }
    out->ess = 1.0 / h[SC_W2];
    out->mx = h[SC_MX]; out->my = h[SC_MY]; out->mz = h[SC_MZ];
}

static void gpu_resample(void *vc, int t, double u0) {
    GpuCtx *g = (GpuCtx *)vc;
    const long N = g->N;
    const int nb = g->red_blocks;
    CK(cudaEventRecord(g->ev[EV_R0]));
    gpu_scan_cdf(g);
    k_resample<<<nb, BS>>>(g->d_p, g->d_pnew, g->d_w, g->d_cdf, N, u0, g->d_part);
    CK_LAUNCH();
    k_final_sum<12><<<1, BS>>>(g->d_part, nb, g->d_scal + SC_MOM);
    CK_LAUNCH();
    k_sd<<<1, 1>>>(g->d_scal, N, g->cfg.h_opt, g->d_sd);
    CK_LAUNCH();
    State *sw = g->d_p; g->d_p = g->d_pnew; g->d_pnew = sw;
    k_roughen<<<g->grid_n, BS>>>(g->d_p, N, g->d_sd, g->cfg.seed, t);
    CK_LAUNCH();
    CK(cudaEventRecord(g->ev[EV_R1]));
    g->did_res = 1;
}

static void gpu_impact(void *vc, int t, int weights_uniform, PfImpactOut *out) {
    GpuCtx *g = (GpuCtx *)vc;
    CK(cudaEventRecord(g->ev[EV_I0]));
    if (!weights_uniform) gpu_scan_cdf(g);
    k_impact<<<g->imp_blocks, IMP_BS>>>(g->d_p, g->d_cdf, g->N, weights_uniform,
                                        g->cfg.seed, t, g->cfg.ensemble, g->d_part);
    CK_LAUNCH();
    k_final_sum<5><<<1, BS>>>(g->d_part, g->imp_blocks, g->d_scal + SC_IMP);
    CK_LAUNCH();
    CK(cudaEventRecord(g->ev[EV_I1]));
    CK(cudaMemcpyAsync(g->h_scal + SC_IMP, g->d_scal + SC_IMP, sizeof(double) * 5,
                       cudaMemcpyDeviceToHost));
    CK(cudaEventRecord(g->ev[EV_ID]));
    CK(cudaEventSynchronize(g->ev[EV_ID]));
    g->tm.d2h_bytes += sizeof(double) * 5;
    const double *h = g->h_scal + SC_IMP;
    out->sx = h[0]; out->sy = h[1]; out->sxx = h[2]; out->syy = h[3]; out->hit = h[4];
    g->did_imp = 1;
}

static void gpu_end_step(void *vc) {
    GpuCtx *g = (GpuCtx *)vc;
    if (g->cfg.transfer_step) gpu_download_state(g);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    /* every update runs predict + weight */
    g->tm.stage[ST_PREDICT] += 1e-3 * gpu_ms(g, EV_P0, EV_P1);
    g->tm.stage[ST_WEIGHT]  += 1e-3 * gpu_ms(g, EV_W0, EV_W1);
    g->tm.d2h               += 1e-3 * gpu_ms(g, EV_W1, EV_WD);
    if (g->did_res) g->tm.stage[ST_RESAMPLE] += 1e-3 * gpu_ms(g, EV_R0, EV_R1);
    if (g->did_imp) {
        g->tm.stage[ST_IMPACT] += 1e-3 * gpu_ms(g, EV_I0, EV_I1);
        g->tm.d2h              += 1e-3 * gpu_ms(g, EV_I1, EV_ID);
    }
    if (g->did_h2d) g->tm.h2d += 1e-3 * gpu_ms(g, EV_H2D0, EV_H2D1);
    if (g->did_d2h) g->tm.d2h += 1e-3 * gpu_ms(g, EV_D2H0, EV_D2H1);
    g->did_h2d = g->did_res = g->did_imp = g->did_d2h = 0;
}

static void gpu_get_state(void *vc, State *p, double *w) {
    GpuCtx *g = (GpuCtx *)vc;
    CK(cudaMemcpy(p, g->d_p, sizeof(State) * g->N, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(w, g->d_w, sizeof(double) * g->N, cudaMemcpyDeviceToHost));
}
static void gpu_set_state(void *vc, const State *p, const double *w) {
    GpuCtx *g = (GpuCtx *)vc;
    CK(cudaMemcpy(g->d_p, p, sizeof(State) * g->N, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g->d_w, w, sizeof(double) * g->N, cudaMemcpyHostToDevice));
    if (g->cfg.transfer_step) {                    /* the host mirror is the owner */
        memcpy(g->h_p, p, sizeof(State) * g->N);
        memcpy(g->h_w, w, sizeof(double) * g->N);
    }
}
static void gpu_reset_times(void *vc) {
    GpuCtx *g = (GpuCtx *)vc;
    memset(&g->tm, 0, sizeof g->tm);
}
static void gpu_times(void *vc, PfTimes *o) {
    GpuCtx *g = (GpuCtx *)vc;
    *o = g->tm;
}
static const char *gpu_device(void *vc) { return ((GpuCtx *)vc)->devname; }
static int gpu_host_threads(void *vc) { (void)vc; return 1; }
static const char *gpu_resample_mode(void *vc) { (void)vc; return "gpu-scan"; }

static void gpu_teardown(void *vc) {
    GpuCtx *g = (GpuCtx *)vc;
    cudaFree(g->d_p); cudaFree(g->d_pnew); cudaFree(g->d_w); cudaFree(g->d_logw);
    cudaFree(g->d_cdf); cudaFree(g->d_part); cudaFree(g->d_scal); cudaFree(g->d_sd);
    cudaFree(g->d_radar); cudaFree(g->d_meas); cudaFree(g->d_scan_tmp);
    cudaFreeHost(g->h_scal);
    if (g->h_p) cudaFreeHost(g->h_p);
    if (g->h_w) cudaFreeHost(g->h_w);
    for (int k = 0; k < EV_COUNT; ++k) cudaEventDestroy(g->ev[k]);
    g->d_p = g->d_pnew = NULL; g->h_p = NULL; g->h_w = NULL;
}

static int gpu_setup(void *vc, const PfConfig *cfg) {
    GpuCtx *g = (GpuCtx *)vc;
    g->cfg = *cfg;
    g->N = cfg->N;
    const long N = g->N;
    if (N > 2147483647L / 2) { fprintf(stderr, "cuda backend: N too large for int scan\n"); return 1; }

    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    snprintf(g->devname, sizeof g->devname, "%s sm_%d%d", prop.name, prop.major, prop.minor);

    long nb = (N + BS - 1) / BS;
    g->grid_n = (int)nb;
    g->red_blocks = (int)(nb < RED_BLOCKS_MAX ? nb : RED_BLOCKS_MAX);
    long ib = (cfg->ensemble + IMP_BS - 1) / IMP_BS;
    g->imp_blocks = (int)(ib < RED_BLOCKS_MAX ? ib : RED_BLOCKS_MAX);

    const int R = cfg->n_radars;
    CK(cudaMalloc((void **)&g->d_p,    sizeof(State) * N));
    CK(cudaMalloc((void **)&g->d_pnew, sizeof(State) * N));
    CK(cudaMalloc((void **)&g->d_w,    sizeof(double) * N));
    CK(cudaMalloc((void **)&g->d_logw, sizeof(double) * N));
    CK(cudaMalloc((void **)&g->d_cdf,  sizeof(double) * N));
    CK(cudaMalloc((void **)&g->d_part, sizeof(double) * RED_NV_MAX * RED_BLOCKS_MAX));
    CK(cudaMalloc((void **)&g->d_scal, sizeof(double) * SC_COUNT));
    CK(cudaMalloc((void **)&g->d_sd,   sizeof(real) * 6));
    CK(cudaMalloc((void **)&g->d_radar, sizeof(Vec3_r) * R));
    CK(cudaMalloc((void **)&g->d_meas,  sizeof(Meas_r) * (size_t)cfg->steps * R));
    CK(cudaMallocHost((void **)&g->h_scal, sizeof(double) * SC_COUNT));
    g->h_p = NULL; g->h_w = NULL;
    if (cfg->transfer_step) {
        CK(cudaMallocHost((void **)&g->h_p, sizeof(State) * N));
        CK(cudaMallocHost((void **)&g->h_w, sizeof(double) * N));
    }
    g->scan_bytes = 0;
    CK(cub::DeviceScan::InclusiveSum((void *)NULL, g->scan_bytes, g->d_w, g->d_cdf, (int)N));
    CK(cudaMalloc(&g->d_scan_tmp, g->scan_bytes > 0 ? g->scan_bytes : 1));
    for (int k = 0; k < EV_COUNT; ++k) CK(cudaEventCreate(&g->ev[k]));

    /* The only bulk upload of the run: radars + every measurement. */
    CK(cudaMemcpy(g->d_radar, cfg->radar, sizeof(Vec3_r) * R, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g->d_meas, cfg->meas, sizeof(Meas_r) * (size_t)cfg->steps * R,
                  cudaMemcpyHostToDevice));
    memset(&g->tm, 0, sizeof g->tm);
    g->did_h2d = g->did_res = g->did_imp = g->did_d2h = 0;

    /* Warm-up: one full update (loads every kernel module, incl. CUB's, so
       CUDA lazy loading does not land in the first timed update). */
    PfWeightOut wo;
    PfImpactOut io;
    gpu_init(g);
    gpu_predict(g, 1);
    gpu_weight(g, 1, &wo);
    gpu_resample(g, 1, 0.5 / N);
    gpu_impact(g, 1, 0, &io);
    gpu_end_step(g);
    memset(&g->tm, 0, sizeof g->tm);
    g->tm.setup_h2d_bytes = (double)sizeof(Vec3_r) * R + (double)sizeof(Meas_r) * cfg->steps * R;
    return 0;
}

static void pf_backend_cuda(PfBackend *be, GpuCtx *ctx) {
    memset(ctx, 0, sizeof *ctx);
    memset(be, 0, sizeof *be);
    be->name = "cuda";
    be->ctx = ctx;
    be->setup = gpu_setup;       be->init = gpu_init;
    be->predict = gpu_predict;   be->weight = gpu_weight;
    be->resample = gpu_resample; be->impact = gpu_impact;
    be->end_step = gpu_end_step;
    be->get_state = gpu_get_state; be->set_state = gpu_set_state;
    be->reset_times = gpu_reset_times; be->times = gpu_times;
    be->device = gpu_device; be->host_threads = gpu_host_threads;
    be->resample_mode = gpu_resample_mode; be->teardown = gpu_teardown;
}

int main(int argc, char **argv) {
    PfOpts o;
    int r = pf_parse(argc, argv, &o);
    if (r == 2) return 0;
    if (r) return 1;

    static GpuCtx gctx;
    PfBackend gpu;
    pf_backend_cuda(&gpu, &gctx);
    if (o.selftest) {
        static CpuCtx cctx;
        PfBackend cpu;
        pf_backend_cpu(&cpu, &cctx);
        return pf_selftest(&o, &cpu, &gpu) ? 1 : 0;
    }
    return pf_run(&o, &gpu);
}
