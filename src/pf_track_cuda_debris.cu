/*
 * pf_track_cuda_debris.cu - the CUDA tracker (src/pf_track_cuda.cu, included
 * unchanged with its main() renamed, as pf_track_mpi.c does with pf_track.c)
 * plus the debris footprint stage on the GPU (src/pf_debris.h).
 *
 * A separate binary so that pf_track_cuda.cu, its build and its default
 * behaviour stay exactly as they are. Without --fragments this program is
 * pf_track_cuda (same CLI, same CSV, same kernels).
 *
 * DEBRIS KERNELS (after the impact stage, same CDF; reductions deterministic
 * two-pass like the tracker's: block partials, then one block, no atomics)
 *   k_debris_parent    1 thread / member (64-thread blocks): parent leg to
 *                      the break-up trigger -> PfDebrisParent[M]
 *   k_debris_frag      1 thread / fragment (128-thread blocks, grid-stride,
 *                      up to 4096 blocks): fragment leg to the ground, block
 *                      sums of 9 moments + 8 zone counts, block maxima of 6
 *                      extremes, per-member "any fragment in zone" byte flags
 *                      (plain stores of 1: concurrent writers write the same
 *                      value), optional per-fragment output (--debris-out)
 *   k_debris_any       counts the flagged members per zone
 *   k_final_sum / k_final_max_n   one block each -> 31 doubles, D2H 248 B
 * Fragments m*K .. m*K+K-1 of one member are adjacent, so a warp mostly
 * shares one parent state; their flight times differ (different beta), so
 * a warp runs until its slowest fragment lands (divergence, measured).
 *
 * Self-test (--selftest U --fragments K): the CPU back end + CPU debris stage
 * (pf_debris_cpu.h, serial here) is the reference, as for the tracker.
 *
 * Build (on the GPU node):
 *   nvcc -O3 -std=c++17 -arch=native src/pf_track_cuda_debris.cu -o build/pf_track_cuda_debris
 */
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/cub.cuh>
#define main pf_track_cuda_main
#include "pf_track_cuda.cu"
#undef main
#include "pf_debris_cpu.h"

#define DEB_PBS 64             /* threads per block, parent legs          */
#define DEB_BS 128             /* threads per block, fragments            */
#define DEB_BLOCKS_MAX 4096    /* cap on blocks (= partials), fragments   */

/* out[k * stride + blockIdx.x] = max over the block of v[k] */
template <int NB, int NV>
__device__ __forceinline__ void block_max_n_to(const double (&v)[NV], double *out, int stride) {
    __shared__ double sh[NV][NB];
    const int tid = threadIdx.x;
#pragma unroll
    for (int k = 0; k < NV; ++k) sh[k][tid] = v[k];
    __syncthreads();
    for (int o = NB / 2; o > 0; o >>= 1) {
        if (tid < o) {
#pragma unroll
            for (int k = 0; k < NV; ++k) if (sh[k][tid + o] > sh[k][tid]) sh[k][tid] = sh[k][tid + o];
        }
        __syncthreads();
    }
    if (tid == 0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) out[(size_t)k * stride + blockIdx.x] = sh[k][0];
    }
}

template <int NV>
__global__ void k_final_max_n(const double *__restrict__ part, int n, double *__restrict__ out) {
    double v[NV];
#pragma unroll
    for (int k = 0; k < NV; ++k) v[k] = -INFINITY;
    for (int b = threadIdx.x; b < n; b += BS) {
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            double x = part[(size_t)k * n + b];
            if (x > v[k]) v[k] = x;
        }
    }
    block_max_n_to<BS, NV>(v, out, 1);
}

__global__ void k_debris_parent(const State *__restrict__ p, const double *__restrict__ cdf,
                                long N, int weights_uniform, uint64_t seed, int t, long M,
                                PfDebrisParams P, PfDebrisParent *__restrict__ par) {
    long m = blockIdx.x * (long)DEB_PBS + threadIdx.x;
    if (m < M) pf_debris_parent(p, cdf, N, weights_uniform, seed, t, m, &P, &par[m]);
}

__global__ void k_debris_frag(const PfDebrisParent *__restrict__ par, long MK, PfDebrisParams P,
                              uint64_t seed, int t, unsigned char *__restrict__ anyf,
                              double *__restrict__ pts, double *__restrict__ psum,
                              double *__restrict__ pmax) {
    double v[DS_NSUM], mx[DM_NMAX];
#pragma unroll
    for (int k = 0; k < DS_NSUM; ++k) v[k] = 0.0;
#pragma unroll
    for (int k = 0; k < DM_NMAX; ++k) mx[k] = -INFINITY;
    const int K = P.K, Z = P.n_zones;
    for (long j = blockIdx.x * (long)DEB_BS + threadIdx.x; j < MK; j += (long)gridDim.x * DEB_BS) {
        long m = j / K;
        int k = (int)(j - m * K);
        double x = 0, y = 0, toa = 0, beta = 0;
        int st = pf_debris_fragment(&par[m], &P, seed, t, m, k, &x, &y, &toa, &beta);
        if (pts) {
            pts[4 * j] = st == PFD_LOST ? CUDART_NAN : x;
            pts[4 * j + 1] = y; pts[4 * j + 2] = toa; pts[4 * j + 3] = beta;
        }
        if (st == PFD_LOST) continue;
        v[DS_HIT] += 1.0; v[DS_SX] += x; v[DS_SY] += y;
        v[DS_SXX] += x * x; v[DS_SYY] += y * y; v[DS_SXY] += x * y;
        v[DS_ST] += toa; v[DS_STT] += toa * toa;
        if (st == PFD_INTACT) v[DS_INTACT] += 1.0;
        mx[DM_XMAX] = fmax(mx[DM_XMAX], x);   mx[DM_NXMIN] = fmax(mx[DM_NXMIN], -x);
        mx[DM_YMAX] = fmax(mx[DM_YMAX], y);   mx[DM_NYMIN] = fmax(mx[DM_NYMIN], -y);
        mx[DM_TMAX] = fmax(mx[DM_TMAX], toa); mx[DM_NTMIN] = fmax(mx[DM_NTMIN], -toa);
        if (Z > 0) {
            unsigned zb = pf_debris_zones(x, y, &P);
#pragma unroll
            for (int z = 0; z < PFD_MAX_ZONES; ++z)
                if (zb >> z & 1u) { v[DS_ZF + z] += 1.0; anyf[m * Z + z] = 1; }
        }
    }
    block_sum_to<DEB_BS, DS_NSUM>(v, psum, gridDim.x);
    block_max_n_to<DEB_BS, DM_NMAX>(mx, pmax, gridDim.x);
}

__global__ void k_debris_any(const unsigned char *__restrict__ anyf, long M, int Z,
                             double *__restrict__ part) {
    double v[PFD_MAX_ZONES];
#pragma unroll
    for (int z = 0; z < PFD_MAX_ZONES; ++z) v[z] = 0.0;
    for (long m = blockIdx.x * (long)BS + threadIdx.x; m < M; m += (long)gridDim.x * BS) {
#pragma unroll
        for (int z = 0; z < PFD_MAX_ZONES; ++z) if (z < Z) v[z] += anyf[m * Z + z];
    }
    block_sum_to<BS, PFD_MAX_ZONES>(v, part, gridDim.x);
}

/* ------------------------------------------------------------------ */
/* Stage state + PfDebrisOps                                           */
/* ------------------------------------------------------------------ */
enum { DO_SUM = 0, DO_MAX = DS_NSUM, DO_ANY = DS_NSUM + DM_NMAX,
       DO_COUNT = DS_NSUM + DM_NMAX + PFD_MAX_ZONES };

struct GpuDebris {
    PfDebrisParams P;
    long M, MK;
    int par_blocks, frag_blocks, any_blocks;
    PfDebrisParent *d_par;
    unsigned char *d_anyf;
    double *d_pts;             /* 4 x MK, only with --debris-out          */
    double *d_psum, *d_pmax, *d_pany, *d_out;
    double *h_out;             /* pinned, DO_COUNT                        */
    cudaEvent_t e0, e1;
};

static void gpu_debris_run(void *vc, void *vd, int t, int weights_uniform, int store_points,
                           PfDebrisOut *out) {
    GpuCtx *g = (GpuCtx *)vc;
    GpuDebris *d = (GpuDebris *)vd;
    const int Z = d->P.n_zones;
    CK(cudaEventRecord(d->e0));
    k_debris_parent<<<d->par_blocks, DEB_PBS>>>(g->d_p, g->d_cdf, g->N, weights_uniform,
                                                g->cfg.seed, t, d->M, d->P, d->d_par);
    CK_LAUNCH();
    if (Z > 0) CK(cudaMemsetAsync(d->d_anyf, 0, (size_t)d->M * Z));
    k_debris_frag<<<d->frag_blocks, DEB_BS>>>(d->d_par, d->MK, d->P, g->cfg.seed, t, d->d_anyf,
                                              store_points ? d->d_pts : NULL, d->d_psum, d->d_pmax);
    CK_LAUNCH();
    k_final_sum<DS_NSUM><<<1, BS>>>(d->d_psum, d->frag_blocks, d->d_out + DO_SUM);
    CK_LAUNCH();
    k_final_max_n<DM_NMAX><<<1, BS>>>(d->d_pmax, d->frag_blocks, d->d_out + DO_MAX);
    CK_LAUNCH();
    if (Z > 0) {
        k_debris_any<<<d->any_blocks, BS>>>(d->d_anyf, d->M, Z, d->d_pany);
        CK_LAUNCH();
        k_final_sum<PFD_MAX_ZONES><<<1, BS>>>(d->d_pany, d->any_blocks, d->d_out + DO_ANY);
        CK_LAUNCH();
    } else {
        CK(cudaMemsetAsync(d->d_out + DO_ANY, 0, sizeof(double) * PFD_MAX_ZONES));
    }
    CK(cudaEventRecord(d->e1));
    CK(cudaMemcpyAsync(d->h_out, d->d_out, sizeof(double) * DO_COUNT, cudaMemcpyDeviceToHost));
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, d->e0, d->e1));
    g->tm.d2h_bytes += sizeof(double) * DO_COUNT;
    pf_debris_out_init(out);
    for (int k = 0; k < DS_NSUM; ++k) out->sum[k] = d->h_out[DO_SUM + k];
    for (int k = 0; k < DM_NMAX; ++k) out->mx[k] = d->h_out[DO_MAX + k];
    for (int z = 0; z < PFD_MAX_ZONES; ++z) out->zany[z] = d->h_out[DO_ANY + z];
    out->dev_s = 1e-3 * ms;
}

static int gpu_debris_setup(void *vc, void *vd, const PfConfig *cfg, const PfDebrisCfg *dc,
                            int keep_points) {
    (void)cfg;
    GpuCtx *g = (GpuCtx *)vc;
    GpuDebris *d = (GpuDebris *)vd;
    pf_debris_params(dc, &d->P);
    d->M = dc->members; d->MK = dc->members * dc->K;
    d->par_blocks = (int)((d->M + DEB_PBS - 1) / DEB_PBS);
    long fb = (d->MK + DEB_BS - 1) / DEB_BS;
    d->frag_blocks = (int)(fb < DEB_BLOCKS_MAX ? fb : DEB_BLOCKS_MAX);
    long ab = (d->M + BS - 1) / BS;
    d->any_blocks = (int)(ab < RED_BLOCKS_MAX ? ab : RED_BLOCKS_MAX);
    const int Z = dc->n_zones > 0 ? dc->n_zones : 1;
    CK(cudaMalloc((void **)&d->d_par, sizeof(PfDebrisParent) * d->M));
    CK(cudaMalloc((void **)&d->d_anyf, (size_t)d->M * Z));
    CK(cudaMalloc((void **)&d->d_psum, sizeof(double) * DS_NSUM * d->frag_blocks));
    CK(cudaMalloc((void **)&d->d_pmax, sizeof(double) * DM_NMAX * d->frag_blocks));
    CK(cudaMalloc((void **)&d->d_pany, sizeof(double) * PFD_MAX_ZONES * d->any_blocks));
    CK(cudaMalloc((void **)&d->d_out, sizeof(double) * DO_COUNT));
    CK(cudaMallocHost((void **)&d->h_out, sizeof(double) * DO_COUNT));
    d->d_pts = NULL;
    if (keep_points) CK(cudaMalloc((void **)&d->d_pts, sizeof(double) * 4 * d->MK));
    CK(cudaEventCreate(&d->e0));
    CK(cudaEventCreate(&d->e1));
    /* Warm-up on the state the tracker's own warm-up left on the device:
       loads the debris kernels before the first timed update. */
    PfDebrisOut o;
    double d2h = g->tm.d2h_bytes;
    gpu_debris_run(g, d, 1, 1, 0, &o);
    g->tm.d2h_bytes = d2h;
    return 0;
}

static void gpu_debris_points(void *vc, void *vd, double *dst) {
    (void)vc;
    GpuDebris *d = (GpuDebris *)vd;
    if (d->d_pts) CK(cudaMemcpy(dst, d->d_pts, sizeof(double) * 4 * d->MK, cudaMemcpyDeviceToHost));
}

static void gpu_debris_teardown(void *vd) {
    GpuDebris *d = (GpuDebris *)vd;
    cudaFree(d->d_par); cudaFree(d->d_anyf); cudaFree(d->d_psum); cudaFree(d->d_pmax);
    cudaFree(d->d_pany); cudaFree(d->d_out);
    if (d->d_pts) cudaFree(d->d_pts);
    cudaFreeHost(d->h_out);
    cudaEventDestroy(d->e0); cudaEventDestroy(d->e1);
    d->d_par = NULL; d->d_pts = NULL; d->h_out = NULL;
}

static void pf_debris_cuda_attach(PfBackend *be, PfDebrisOps *ops, GpuDebris *d) {
    memset(d, 0, sizeof *d);
    memset(ops, 0, sizeof *ops);
    ops->dctx = d;
    ops->setup = gpu_debris_setup; ops->run = gpu_debris_run;
    ops->points = gpu_debris_points; ops->teardown = gpu_debris_teardown;
    be->debris = ops;
}

int main(int argc, char **argv) {
    PfOpts o;
    int r = pf_parse(argc, argv, &o);
    if (r == 2) return 0;
    if (r) return 1;

    static GpuCtx gctx;
    static GpuDebris gdeb;
    static PfDebrisOps gops;
    PfBackend gpu;
    pf_backend_cuda(&gpu, &gctx);
    pf_debris_cuda_attach(&gpu, &gops, &gdeb);
    if (o.selftest) {
        static CpuCtx cctx;
        static CpuDebris cdeb;
        static PfDebrisOps cops;
        PfBackend cpu;
        pf_backend_cpu(&cpu, &cctx);
        pf_debris_cpu_attach(&cpu, &cops, &cdeb);
        return pf_selftest(&o, &cpu, &gpu) ? 1 : 0;
    }
    return pf_run(&o, &gpu);
}
