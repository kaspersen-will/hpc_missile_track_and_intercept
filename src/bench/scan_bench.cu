/*
 * scan_bench.cu - micro-benchmark of the resampling CDF + systematic
 * selection on the GPU: library scans (CUB, Thrust) vs hand-written scans.
 *
 * Input: N normalised FP64 weights (deterministic, from the tracker's
 * counter-based RNG; a fraction --zero-frac of them exactly 0, as after an
 * underflowing exp in the weight stage). Output: cdf[N] (inclusive prefix
 * sum, cdf[N-1] forced to 1 as in every back end) and idx[N], the parent of
 * output particle i for u_i = u0 + i/N (systematic resampling). The particle
 * copy itself (48 B / particle in the tracker) is left out on purpose: this
 * isolates the scan + search that the libraries provide.
 *
 * VARIANTS
 *   cub       cub::DeviceScan::InclusiveSum (single-pass, decoupled look-back)
 *             + one thread per output: lower_bound(cdf, u_i)
 *             = exactly what src/pf_track_cuda.cu does (k_resample minus the copy)
 *   cub_walk  same CUB scan; one thread per WALK_K = 32 consecutive outputs:
 *             one lower_bound, then the serial systematic walk (the CPU
 *             back end's parallel resampler, src/pf_track.c)
 *   acc3      CUDA port of the OpenACC back end's 3-level blocked scan
 *             (src/pf_backend_acc.h): one thread per chunk of 128 weights,
 *             one thread per group of 128 chunk sums, one device thread
 *             scans the group sums, then offsets and the chunk scans; same
 *             lower_bound selection as cub
 *   blocked   standard hand-written reduce-then-scan: 2048-element tiles
 *             (256 threads x 8), coalesced loads through shared memory,
 *             warp-shuffle block scans; pass 1 tile sums, pass 2 one block
 *             scans the tile sums, pass 3 tile scans + offset (reads w twice,
 *             CUB reads it once); same lower_bound selection
 *   thrust    thrust::inclusive_scan + thrust::upper_bound over a
 *             transform_iterator u_i (vectorised binary search). Default
 *             Thrust allocator: its temporary storage is cudaMalloc'ed and
 *             freed on every call, which is part of what is timed.
 *             upper_bound = first cdf[j] > u, lower_bound = first cdf[j] >= u:
 *             they differ only if u_i equals a CDF value exactly.
 *
 * TIMING: cudaEvents on the default stream around the scan (incl. the
 * cdf[N-1] = 1 fix-up) and around the selection; --warmup untimed reps, then
 * --reps timed reps; median and min reported. ncu counters are locked on the
 * cluster; slurm/scan_bench.sh adds one nsys run for kernel-level times.
 *
 * CORRECTNESS (every variant, every N, before its row is printed):
 *   reference CDF = Kahan-compensated running sum on the CPU (cdf[N-1] = 1);
 *   cdf_err      = max |cdf_gpu - cdf_ref|;
 *   mismatch     = outputs whose parent differs from the serial walk on the
 *                  reference CDF;
 *   unexplained  = mismatches NOT explained by rounding, i.e. the GPU's parent
 *                  j fails  cdf_ref[j-1] - tol < u_i <= cdf_ref[j] + tol  with
 *                  tol = 2 cdf_err + 1e-15;
 *   zero_pick    = parents with weight exactly 0 (must never happen; the
 *                  last particle is exempt because cdf[N-1] is forced to 1).
 *   status "ok" iff unexplained == 0, zero_pick == 0, cdf_err < 1e-9.
 *   The CPU's own plain running sum (what pf_track --resample serial does) is
 *   measured against the same reference: column cpu_cdf_err.
 *
 * Build (GPU node):  module load nvhpc/25.7
 *   nvcc -O3 -std=c++17 -arch=native src/bench/scan_bench.cu -o build/scan_bench
 * Run:  ./build/scan_bench --header
 *       ./build/scan_bench --sizes "1e4 1e6 1e8" --reps 20 >> results/scan_bench.csv
 */
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/binary_search.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

#include "../pf_model.h"     /* pf_rng_key, pf_u01_d, pf_gauss_d, pf_lower_bound */

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {                  \
    fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n", __FILE__, __LINE__,     \
            cudaGetErrorString(e_), #x); exit(3); } } while (0)
#define CK_LAUNCH() CK(cudaGetLastError())

#define SEL_BS 256         /* selection kernels                              */
#define WALK_K 32          /* cub_walk: outputs per thread                    */
#define A3_C1 128L         /* acc3: weights per chunk (= ACC_C1)              */
#define A3_C2 128L         /* acc3: chunk sums per group (= ACC_C2)           */
#define A3_BS 128          /* acc3: threads per block (OpenACC vector length) */
#define BL_BS 256          /* blocked: threads per block                      */
#define BL_IPT 8           /* blocked: items per thread                       */
#define BL_TILE (BL_BS * BL_IPT)

/* ------------------------------------------------------------------ */
/* Common small kernels                                                */
/* ------------------------------------------------------------------ */
__global__ void k_set_last(double *cdf, long N) { cdf[N - 1] = 1.0; }

/* one thread per output (pf_track_cuda's k_resample, index only) */
__global__ void k_select_lb(const double *__restrict__ cdf, int *__restrict__ idx, long N,
                            double u0) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < N;
         i += (long)gridDim.x * blockDim.x)
        idx[i] = (int)pf_lower_bound(cdf, N, u0 + (double)i / N);
}

/* one thread per WALK_K consecutive outputs: binary search, then walk */
__global__ void k_select_walk(const double *__restrict__ cdf, int *__restrict__ idx, long N,
                              double u0) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long lo = t * WALK_K;
    if (lo >= N) return;
    long hi = lo + WALK_K < N ? lo + WALK_K : N;
    long j = pf_lower_bound(cdf, N, u0 + (double)lo / N);
    for (long i = lo; i < hi; ++i) {
        double u = u0 + (double)i / N;
        while (cdf[j] < u) ++j;
        idx[i] = (int)j;
    }
}

/* ------------------------------------------------------------------ */
/* acc3: the OpenACC 3-level scheme, kernel for kernel                 */
/* ------------------------------------------------------------------ */
__global__ void a3_chunk_sums(const double *__restrict__ w, double *__restrict__ s1, long N,
                              long n1) {
    long b = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (b >= n1) return;
    long lo = b * A3_C1, hi = lo + A3_C1 < N ? lo + A3_C1 : N;
    double s = 0.0;
    for (long i = lo; i < hi; ++i) s += w[i];
    s1[b] = s;
}
__global__ void a3_group_sums(const double *__restrict__ s1, double *__restrict__ s2, long n1,
                              long n2) {
    long g = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (g >= n2) return;
    long lo = g * A3_C2, hi = lo + A3_C2 < n1 ? lo + A3_C2 : n1;
    double s = 0.0;
    for (long b = lo; b < hi; ++b) s += s1[b];
    s2[g] = s;
}
__global__ void a3_serial(double *s2, long n2) {          /* "acc serial" */
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double run = 0.0;
    for (long g = 0; g < n2; ++g) { double v = s2[g]; s2[g] = run; run += v; }
}
__global__ void a3_offsets(double *__restrict__ s1, const double *__restrict__ s2, long n1,
                           long n2) {
    long g = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (g >= n2) return;
    long lo = g * A3_C2, hi = lo + A3_C2 < n1 ? lo + A3_C2 : n1;
    double run = s2[g];
    for (long b = lo; b < hi; ++b) { double v = s1[b]; s1[b] = run; run += v; }
}
__global__ void a3_cdf(const double *__restrict__ w, double *__restrict__ cdf,
                       const double *__restrict__ s1, long N, long n1) {
    long b = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (b >= n1) return;
    long lo = b * A3_C1, hi = lo + A3_C1 < N ? lo + A3_C1 : N;
    double s = s1[b];
    for (long i = lo; i < hi; ++i) { s += w[i]; cdf[i] = s; }
    if (hi == N) cdf[N - 1] = 1.0;
}

/* ------------------------------------------------------------------ */
/* blocked: reduce-then-scan with warp-shuffle block scans             */
/* ------------------------------------------------------------------ */
/* Exclusive block scan of one value per thread; *total = block sum.
   Every thread must call it (contains __syncthreads). */
__device__ double block_excl_scan(double v, double *total) {
    __shared__ double ws[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    double x = v;                                   /* inclusive within warp */
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        double y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    double ex = __shfl_up_sync(0xffffffffu, x, 1);  /* exclusive within warp */
    if (lane == 0) ex = 0.0;
    if (lane == 31) ws[wid] = x;
    __syncthreads();
    if (wid == 0) {                                 /* scan of the warp totals */
        double s = lane < nw ? ws[lane] : 0.0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            double y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        if (lane < nw) ws[lane] = s;                /* inclusive */
    }
    __syncthreads();
    double off = wid > 0 ? ws[wid - 1] : 0.0;
    *total = ws[nw - 1];
    __syncthreads();                                /* ws may be reused next call */
    return off + ex;
}

__global__ void bl_tile_sums(const double *__restrict__ w, double *__restrict__ tsum, long N) {
    const long base = (long)blockIdx.x * BL_TILE;
    double s = 0.0;
#pragma unroll
    for (int k = 0; k < BL_IPT; ++k) {              /* coalesced */
        long i = base + k * BL_BS + threadIdx.x;
        if (i < N) s += w[i];
    }
    double tot;
    block_excl_scan(s, &tot);
    if (threadIdx.x == 0) tsum[blockIdx.x] = tot;
}

/* one block: exclusive scan of nt tile sums, in chunks of blockDim.x */
__global__ void bl_scan_sums(double *tsum, long nt) {
    double carry = 0.0;
    for (long c = 0; c < nt; c += blockDim.x) {
        long i = c + threadIdx.x;
        double v = i < nt ? tsum[i] : 0.0, tot;
        double ex = block_excl_scan(v, &tot);
        if (i < nt) tsum[i] = carry + ex;
        carry += tot;
    }
}

__global__ void bl_tile_scan(const double *__restrict__ w, double *__restrict__ cdf,
                             const double *__restrict__ toff, long N) {
    __shared__ double sh[BL_TILE];
    const long base = (long)blockIdx.x * BL_TILE;
#pragma unroll
    for (int k = 0; k < BL_IPT; ++k) {              /* coalesced load -> smem */
        long i = base + k * BL_BS + threadIdx.x;
        sh[k * BL_BS + threadIdx.x] = i < N ? w[i] : 0.0;
    }
    __syncthreads();
    double v[BL_IPT], s = 0.0;                      /* thread owns 8 consecutive items */
#pragma unroll
    for (int k = 0; k < BL_IPT; ++k) { s += sh[threadIdx.x * BL_IPT + k]; v[k] = s; }
    double tot;
    double ex = block_excl_scan(s, &tot) + toff[blockIdx.x];
#pragma unroll
    for (int k = 0; k < BL_IPT; ++k) sh[threadIdx.x * BL_IPT + k] = ex + v[k];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BL_IPT; ++k) {              /* coalesced store */
        long i = base + k * BL_BS + threadIdx.x;
        if (i < N) cdf[i] = sh[k * BL_BS + threadIdx.x];
    }
}

/* ------------------------------------------------------------------ */
/* Thrust                                                              */
/* ------------------------------------------------------------------ */
struct SysU {
    double u0; long N;
    __host__ __device__ double operator()(long i) const { return u0 + (double)i / N; }
};

/* ------------------------------------------------------------------ */
/* Driver                                                              */
/* ------------------------------------------------------------------ */
enum Var { V_CUB, V_CUB_WALK, V_ACC3, V_BLOCKED, V_THRUST, V_COUNT };
static const char *VNAME[V_COUNT] = { "cub", "cub_walk", "acc3", "blocked", "thrust" };

struct Dev {
    long N;
    double *w, *cdf, *s1, *s2, *tsum;
    int *idx;
    void *cub_tmp;
    size_t cub_bytes;
    long n1, n2, nt;
    int sel_grid;
};

static void scan(Dev &d, int v) {
    const long N = d.N;
    switch (v) {
    case V_CUB: case V_CUB_WALK: {
        size_t b = d.cub_bytes;
        CK(cub::DeviceScan::InclusiveSum(d.cub_tmp, b, d.w, d.cdf, (int)N));
        k_set_last<<<1, 1>>>(d.cdf, N);
        break;
    }
    case V_ACC3: {
        const int g1 = (int)((d.n1 + A3_BS - 1) / A3_BS), g2 = (int)((d.n2 + A3_BS - 1) / A3_BS);
        a3_chunk_sums<<<g1, A3_BS>>>(d.w, d.s1, N, d.n1);
        a3_group_sums<<<g2, A3_BS>>>(d.s1, d.s2, d.n1, d.n2);
        a3_serial<<<1, 1>>>(d.s2, d.n2);
        a3_offsets<<<g2, A3_BS>>>(d.s1, d.s2, d.n1, d.n2);
        a3_cdf<<<g1, A3_BS>>>(d.w, d.cdf, d.s1, N, d.n1);
        break;
    }
    case V_BLOCKED:
        bl_tile_sums<<<(int)d.nt, BL_BS>>>(d.w, d.tsum, N);
        bl_scan_sums<<<1, 1024>>>(d.tsum, d.nt);
        bl_tile_scan<<<(int)d.nt, BL_BS>>>(d.w, d.cdf, d.tsum, N);
        k_set_last<<<1, 1>>>(d.cdf, N);
        break;
    case V_THRUST:
        thrust::inclusive_scan(thrust::cuda::par, thrust::device_pointer_cast(d.w),
                               thrust::device_pointer_cast(d.w + N),
                               thrust::device_pointer_cast(d.cdf));
        k_set_last<<<1, 1>>>(d.cdf, N);
        break;
    }
    CK_LAUNCH();
}

static void select_(Dev &d, int v, double u0) {
    const long N = d.N;
    switch (v) {
    case V_CUB_WALK: {
        long nthr = (N + WALK_K - 1) / WALK_K;
        k_select_walk<<<(int)((nthr + SEL_BS - 1) / SEL_BS), SEL_BS>>>(d.cdf, d.idx, N, u0);
        break;
    }
    case V_THRUST: {
        SysU f = { u0, N };
        auto ub = thrust::make_transform_iterator(thrust::counting_iterator<long>(0), f);
        thrust::upper_bound(thrust::cuda::par, thrust::device_pointer_cast(d.cdf),
                            thrust::device_pointer_cast(d.cdf + N), ub, ub + N,
                            thrust::device_pointer_cast(d.idx));
        break;
    }
    default:
        k_select_lb<<<d.sel_grid, SEL_BS>>>(d.cdf, d.idx, N, u0);
    }
    CK_LAUNCH();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static const char *HEADER =
    "node,gpu,variant,N,reps,zero_frac,scan_ms_med,scan_ms_min,select_ms_med,select_ms_min,"
    "total_ms_med,total_ms_min,scan_gbs,cdf_err,cpu_cdf_err,mismatch,unexplained,zero_pick,"
    "cpu_serial_ms,status";

int main(int argc, char **argv) {
    std::vector<long> sizes = { 10000, 30000, 100000, 300000, 1000000, 3000000, 10000000,
                                30000000, 100000000 };
    int reps = 20, warmup = 3;
    double zero_frac = 0.01;
    uint64_t seed = 12345;
    std::string vars = "cub,cub_walk,acc3,blocked,thrust";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--header") { puts(HEADER); return 0; }
        if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); return 1; }
        std::string v = argv[++i];
        if (a == "--sizes") {
            sizes.clear();
            size_t p = 0;
            while (p < v.size()) {
                size_t q = v.find_first_of(" ,", p);
                std::string tok = v.substr(p, q == std::string::npos ? std::string::npos : q - p);
                if (!tok.empty()) sizes.push_back((long)atof(tok.c_str()));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        }
        else if (a == "--reps")      reps = atoi(v.c_str());
        else if (a == "--warmup")    warmup = atoi(v.c_str());
        else if (a == "--zero-frac") zero_frac = atof(v.c_str());
        else if (a == "--seed")      seed = strtoull(v.c_str(), 0, 10);
        else if (a == "--variants")  vars = v;
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    if (reps < 1 || sizes.empty()) return 1;
    bool use[V_COUNT] = {};
    for (int k = 0; k < V_COUNT; ++k) use[k] = ("," + vars + ",").find(std::string(",") + VNAME[k] + ",") != std::string::npos;

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    char node[256] = "unknown";
    gethostname(node, sizeof node - 1);
    for (char *c = node; *c; ++c) if (*c == '.') { *c = 0; break; }
    std::string gpu = prop.name;
    for (auto &ch : gpu) if (ch == ',') ch = ' ';
    fprintf(stderr, "[scan_bench] %s, sm_%d%d, %d SMs, %.1f GB, CUB %d.%d.%d, Thrust %d.%d.%d\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            prop.totalGlobalMem / 1e9, CUB_MAJOR_VERSION, CUB_MINOR_VERSION, CUB_SUBMINOR_VERSION,
            THRUST_MAJOR_VERSION, THRUST_MINOR_VERSION, THRUST_SUBMINOR_VERSION);

    int fail = 0;
    for (long N : sizes) {
        if (N < 2 || N > 2000000000L) { fprintf(stderr, "skip N=%ld\n", N); continue; }
        /* ---- weights (host), reference CDF + walk ---- */
        std::vector<double> w(N), ref(N);
        std::vector<int> ref_idx(N);
        for (long i = 0; i < N; ++i) {
            uint64_t key = pf_rng_key(seed, S_RESAMPLE, 1, (uint64_t)i);
            double g = pf_gauss_d(key, 0);
            w[i] = pf_u01_d(key, 7) < zero_frac ? 0.0 : exp(-0.5 * 9.0 * g * g);
        }
        double s = 0, c = 0;
        for (long i = 0; i < N; ++i) { double y = w[i] - c, t = s + y; c = (t - s) - y; s = t; }
        const double wsum = s;
        for (long i = 0; i < N; ++i) w[i] /= wsum;
        s = 0; c = 0;
        for (long i = 0; i < N; ++i) {
            double y = w[i] - c, t = s + y; c = (t - s) - y; s = t; ref[i] = s;
        }
        ref[N - 1] = 1.0;
        const double u0 = pf_u01_d(pf_rng_key(seed, S_RESAMPLE, 2, 0), 0) / N;
        { long j = 0;
          for (long i = 0; i < N; ++i) { double u = u0 + (double)i / N; while (ref[j] < u) ++j; ref_idx[i] = (int)j; } }
        /* the CPU's plain serial scan + walk (pf_track --resample serial): time + error */
        std::vector<double> cser(N);
        std::vector<int> cidx(N);
        auto t0 = std::chrono::steady_clock::now();
        cser[0] = w[0];
        for (long i = 1; i < N; ++i) cser[i] = cser[i - 1] + w[i];
        cser[N - 1] = 1.0;
        { long j = 0;
          for (long i = 0; i < N; ++i) { double u = u0 + (double)i / N; while (cser[j] < u) ++j; cidx[i] = (int)j; } }
        auto t1 = std::chrono::steady_clock::now();
        const double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double cpu_err = 0;
        for (long i = 0; i < N; ++i) cpu_err = std::max(cpu_err, fabs(cser[i] - ref[i]));
        cser.clear(); cser.shrink_to_fit();

        /* ---- device ---- */
        Dev d;
        memset(&d, 0, sizeof d);
        d.N = N;
        d.n1 = (N + A3_C1 - 1) / A3_C1;
        d.n2 = (d.n1 + A3_C2 - 1) / A3_C2;
        d.nt = (N + BL_TILE - 1) / BL_TILE;
        d.sel_grid = (int)std::min<long>((N + SEL_BS - 1) / SEL_BS, 65535L * 32);
        CK(cudaMalloc(&d.w, sizeof(double) * N));
        CK(cudaMalloc(&d.cdf, sizeof(double) * N));
        CK(cudaMalloc(&d.idx, sizeof(int) * N));
        CK(cudaMalloc(&d.s1, sizeof(double) * d.n1));
        CK(cudaMalloc(&d.s2, sizeof(double) * d.n2));
        CK(cudaMalloc(&d.tsum, sizeof(double) * d.nt));
        CK(cub::DeviceScan::InclusiveSum(nullptr, d.cub_bytes, d.w, d.cdf, (int)N));
        CK(cudaMalloc(&d.cub_tmp, d.cub_bytes));
        CK(cudaMemcpy(d.w, w.data(), sizeof(double) * N, cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1, e2;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2));
        std::vector<double> gcdf(N);
        std::vector<int> gidx(N);

        for (int v = 0; v < V_COUNT; ++v) {
            if (!use[v]) continue;
            CK(cudaMemset(d.cdf, 0, sizeof(double) * N));
            CK(cudaMemset(d.idx, 0xff, sizeof(int) * N));
            std::vector<double> ts, tl, tt;
            for (int r = 0; r < warmup + reps; ++r) {
                CK(cudaEventRecord(e0));
                scan(d, v);
                CK(cudaEventRecord(e1));
                select_(d, v, u0);
                CK(cudaEventRecord(e2));
                CK(cudaEventSynchronize(e2));
                float a, b;
                CK(cudaEventElapsedTime(&a, e0, e1));
                CK(cudaEventElapsedTime(&b, e1, e2));
                if (r >= warmup) { ts.push_back(a); tl.push_back(b); tt.push_back(a + b); }
            }
            CK(cudaMemcpy(gcdf.data(), d.cdf, sizeof(double) * N, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gidx.data(), d.idx, sizeof(int) * N, cudaMemcpyDeviceToHost));
            double err = 0;
            for (long i = 0; i < N; ++i) {
                double e = fabs(gcdf[i] - ref[i]);
                if (!(e <= err)) err = e;                 /* also catches NaN */
            }
            const double tol = 2 * err + 1e-15;
            long mism = 0, unexpl = 0, zpick = 0;
            for (long i = 0; i < N; ++i) {
                long j = gidx[i];
                double u = u0 + (double)i / N;
                if (j < 0 || j >= N) { ++mism; ++unexpl; continue; }
                if (j != ref_idx[i]) {
                    ++mism;
                    double lo = j > 0 ? ref[j - 1] : 0.0;
                    if (!(lo - tol < u && u <= ref[j] + tol)) ++unexpl;
                }
                /* cdf[N-1] is forced to 1: a zero-weight LAST particle can be
                   reached if the scan rounds below 1 (every back end does that) */
                if (w[j] == 0.0 && j != N - 1) ++zpick;
            }
            const bool ok = unexpl == 0 && zpick == 0 && err < 1e-9;
            fail |= !ok;
            const double smed = median(ts);
            printf("%s,%s,%s,%ld,%d,%g,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.1f,%.3e,%.3e,%ld,%ld,%ld,%.3f,%s\n",
                   node, gpu.c_str(), VNAME[v], N, reps, zero_frac, smed,
                   *std::min_element(ts.begin(), ts.end()), median(tl),
                   *std::min_element(tl.begin(), tl.end()), median(tt),
                   *std::min_element(tt.begin(), tt.end()),
                   16.0 * N / (smed * 1e-3) / 1e9, err, cpu_err, mism, unexpl, zpick, cpu_ms,
                   ok ? "ok" : "FAIL");
            fflush(stdout);
            fprintf(stderr, "  N=%-10ld %-9s scan %8.4f ms  select %8.4f ms  total %8.4f ms  "
                    "cdf_err %.1e  mismatch %ld (unexplained %ld, zero-weight picks %ld)  %s\n",
                    N, VNAME[v], smed, median(tl), median(tt), err, mism, unexpl, zpick,
                    ok ? "ok" : "FAIL");
        }
        fprintf(stderr, "  N=%-10ld cpu serial scan + walk %.3f ms, cpu running-sum cdf_err %.1e\n",
                N, cpu_ms, cpu_err);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
        cudaFree(d.w); cudaFree(d.cdf); cudaFree(d.idx); cudaFree(d.s1); cudaFree(d.s2);
        cudaFree(d.tsum); cudaFree(d.cub_tmp);
    }
    if (fail) fprintf(stderr, "SCAN_BENCH: FAIL (a variant disagrees with the CPU reference)\n");
    else      fprintf(stderr, "SCAN_BENCH: all variants agree with the CPU reference\n");
    return fail ? 1 : 0;
}
