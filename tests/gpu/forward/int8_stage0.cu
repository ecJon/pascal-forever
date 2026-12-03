/* tests/gpu/forward/int8_stage0.cu — stage-0 verification harness for the adaptive int8-slice
 * GEMM design (docs/pascal-int8-gemm-design.md): its §3 arithmetic spec and §7 stage-0 protocol,
 * measured before any shim code is written (§8 stage 0 gate).
 *
 * README
 * ------
 * A standalone CUDA program for the GTX 1070 (sm_61), run WITHOUT the vf layer: it quantizes
 * synthetic fp16/bf16 matrices into power-of-two-scaled int8 digit slices, runs cuBLASLt
 * COMPUTE_32I IGEMMs on the slices, combines them per the design's pinned fp64 epilogue, and
 * compares against an independent fp64 reference computed from the original half-precision
 * inputs. Every §3 claim is measured and reported PASS/FAIL; everything §3/§9 left to stage 0
 * (the digit-split sign convention, the 2-seg spread boundary of random fp16, the cuBLASLt
 * IGEMM refusal surface, the per-call descriptor cost) is measured and reported as data.
 *
 * Modes (argv[1]; default "all"):
 *   all      self-tests + claims + distribution sweep + throughput + Lt probe (a few minutes)
 *   claims   self-tests + claims + distribution sweep + probe (no timing loops)
 *   perf     self-tests + throughput only (the stage-0 naive kernels)
 *   perf2    stage-1 (§8): naive vs optimized end-to-end (quant + IGEMM + combine) per config
 *            {1x1, 1x2, 2x1, 2x2-drop} at 2048^3 / 4096^3 / 8192^3, with per-kernel bytes/GB/s
 *            against a measured d2d ceiling, full-output bit equality of the two paths, and
 *            the element-(0,0) pinned sanity per shape
 *   probe    self-tests + Lt IGEMM refusal surface only
 *   selftest converter/reference self-tests only
 *   replay DIR  §7 captured-tensor replay: run the verified §3.2 predicate (OPT fused kernels)
 *            over the capture written by tests/gpu/forward/int8_capture.py (manifest.jsonl +
 *            V1-header .bin tensors), classify each captured call into a config, and report
 *            the config mix, the >=10T share under the perf2-measured per-config e2e TOPS, and
 *            a measured e2e TOPS at the real captured shapes (see replay()'s header)
 *   --json PATH  also write the machine-readable dump to PATH (the report goes to stdout)
 * Environment:
 *   NEGATIVE=1  corrupts the 1x2 combine weight (the main term counted twice) on purpose; the
 *               harness must then detect the corruption (its exactness verdict must flip) or exit
 *               nonzero — the proof that the checks of this harness can fail (§7: "a test must be
 *               able to fail").
 *   OPT=1       the stage-1 optimized kernels (fused statistic+quantization on packed halves,
 *               integer combine) replace the naive ones in the sweep: every §3 claim is then
 *               checked against the optimized path (claim 3.2's statistic comes from the fused
 *               kernel; the bit-exactness checks read its slices and epilogue). Used for the
 *               stage-1 gate: claims must stay green with the optimized kernels substituted.
 *   OPT_ROUND=1 the stage-B1 rounding mode (§3.7 of the design doc; the bounded-error
 *               amendment, user-approved 2026-12-04; implies OPT): quantization rounds RNE at
 *               the window-filling scale s = 2^ceil(log2(amax/W)) and MEASURES each row/col's
 *               exact max residual on the same pass; the service decision runs on the measured
 *               per-row actual relative error r/amax vs VF_INT8_ERR_BUDGET (default 2^-14;
 *               0 restores the exact predicate bit for bit), and every served output element
 *               is checked against the bound built from the measured residuals. The claims
 *               table then carries the B1-* rows (scale/accounting/window/digits/bound/drop);
 *               the sweep reports per-config measured error distributions (mean/p99/max of
 *               r/amax per side) — including for the former must-fail distributions, which now
 *               serve with their measured error stated; replay classifies on the budget and
 *               validates the 2x2-drop bound on real captured pairs (fp64 reference).
 *
 * Pinned arithmetic (this harness pins what §3.2/§3.5 left to stage 0):
 *   * Slices: x = s*n, n integer, |n| <= W (W=127 one segment, W=32511 two), s = 2^L per
 *     output-channel row of A / column of B, digits n = q0 + 256*q1, q int8.
 *   * Digit split, convention B (recommended primary): q1 = floor((n+128)/256), q0 = n-256*q1,
 *     so q0 in [-128,127], q1 in [-127,127]: EVERY |n| <= 32639 splits, so the §3.2 window
 *     predicate is exactly "2^L >= amax/W" with no extra condition. Convention A (both digits
 *     in [-127,127], the strict int8-symmetric reading) cannot split n with nu2(n) == 7
 *     (n = 128*odd); its predicate needs one octave of headroom, and the measured cost of that
 *     is reported per distribution (the gap128 rows). Under convention B the low digit can be
 *     -128, so the per-product digit bound is 128*128 = 2^14 exactly (§3.3/§3.5 use K*2^14 —
 *     still exact, the doc's 127*127 = 16129 < 2^14 absorbs it).
 *   * Scale: s = 2^L, L = min over nonzero elements of nu2(x) (the 2-adic valuation of the
 *     half-precision value, from trailing zeros of the mantissa integer; subnormals use their
 *     fixed exponent -24/-126). The GPU kernel computes (amax, L) in one fused pass; a
 *     numerical brute force (scan e, test x*2^-e integrality with ldexp/floor — no bit
 *     counting) independently re-derives L for every row and column. Claim 3.2 is the
 *     agreement of the two, element for element, over every distribution.
 *   * "Bit-exact" (§3.4) = the path's output bits equal the pinned-order fp64 computation's
 *     bits: v = alpha*(2^(La+Lb)*D_int) + beta*C_ij + bias_i, one round-to-nearest-even to the
 *     output dtype at the end (same RNE converter inlined host and device, property-tested
 *     exhaustively at every midpoint of adjacent values of both dtypes).
 *   * Data bounds that make the comparison meaningful: the harness generates fp16 rows with
 *     per-row spread <= 2^8 and bf16 rows with spread <= 2^11, values < 2^11 in magnitude.
 *     Under those bounds the fp64 dot of the original halves is itself EXACT (each product of
 *     two half values is a multiple of 2^(nu2min_a+nu2min_b), every partial sum stays under
 *     2^53 of those quanta), so exactness is compared against the true mathematical value, not
 *     against a rounding accident.
 *
 * Reference: the fp64 reference GEMM runs on the GPU (one thread per output element, k
 * ascending, plain mul+add, compiled -fmad=false — the pinned order of
 * tests/gpu/forward/bf16-fp32.c:84). A CPU double dot must match it bitwise on a small case
 * (self-test). Correctness shapes are small enough that the 1070's 1/32 fp64 rate is cheap.
 *
 * Build (tests/gpu/forward/int8_stage0.sh): CUDA 12.9.2 nvcc (the toolkit whose cuBLASLt the
 * layer forwards to on Pascal), -gencode arch=compute_61,code=[sm_61,compute_61]: sm_61 SASS
 * plus retained compute_61 PTX. The machine-code-only rule of scripts/build-bf16-kernels.sh
 * applies to the checked-in runtime fatbin (built once, shipped without a compiler), not to
 * test binaries; the PTX here is retained on purpose per the stage-0 decision, and the runner
 * verifies it is present with cuobjdump. Nothing of NVIDIA's is in this file: it includes the
 * toolkit's headers at build time and calls the public cuBLAS/cuBLASLt API only.
 */
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* the shared predicate/split/rounding core (tests/forward/int8_slice.h): the stage-1 host
 * tests pin exactly these functions, the stage-1 device kernels below call them on the GPU */
#include "../../forward/int8_slice.h"

typedef uint16_t hbits;

/* ------------------------------ constants ------------------------------ */
static const int W_SEG1 = 127;         /* §3.2: one segment, int8 symmetric range        */
static const int W_SEG2 = 32511;       /* §3.2: 2^15 - 2^8 - 1, design constant          */
static const int K_BOUND_V1 = 16384;   /* §3.3: v1 K bound                               */
static const double DGT_BOUND = 16384.0; /* 2^14 = 128*128, per-product digit bound      */

static int g_failures = 0;
static bool g_negative = false;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        if (!(cond)) {                                          \
            printf("FAIL  %s:%d: ", __FILE__, __LINE__);        \
            printf(__VA_ARGS__);                                \
            printf("\n");                                       \
            ++g_failures;                                       \
        }                                                       \
    } while (0)

/* ------------------------------ small helpers ------------------------------ */
/* ctz32, the double bit helpers, the fp64 RNE converters rne_f16/rne_bf16 and the bit
 * helpers of the dtype traits below live in the shared header tests/forward/int8_slice.h
 * (the same source the stage-1 host tests pin and the stage-1 kernels run on the GPU). */

/* ------------------------------ dtype traits ------------------------------ */
struct F16 {
    static const char* name() { return "fp16"; }
    static constexpr unsigned INFMASK = 0x7c00u;
    static const bool IS_F16 = true;
    __host__ __device__ static double f64(unsigned b) { return f64_f16(b); }
    __host__ __device__ static unsigned rne(double v) { return rne_f16(v); }
    /* nu2: 2-adic valuation of the value; caller guarantees nonzero and finite */
    __host__ __device__ static int nu2(unsigned b) { return nu2_f16(b); }
    __host__ __device__ static bool finite(unsigned b) { return finite_f16(b) != 0; }
    __host__ __device__ static bool iszero(unsigned b) { return iszero_f16(b) != 0; }
    __host__ __device__ static int rq_scale(unsigned maxbits, int W) { return i8_rq_scale_f16(maxbits, W); }
    __host__ __device__ static int rq_digits(unsigned b, int Lp, int W, int* q0, int* q1, int* rm,
                                             int* re) {
        return i8_rq_digits_f16(b, Lp, W, q0, q1, rm, re);
    }
    static const int SCAN_MIN = I8_F16_SCAN_MIN, SCAN_MAX = I8_F16_SCAN_MAX;
    __host__ __device__ static double ulp_at(double v) { return ldexp(1.0, ilogb(v) - 10); }
    /* significand integer: M for subnormals, 1024+M for normals (the tie-even grid) */
    static long long sig(unsigned b) { return sig_f16(b); }
};

struct BF16 {
    static const char* name() { return "bf16"; }
    static constexpr unsigned INFMASK = 0x7f80u;
    static const bool IS_F16 = false;
    __host__ __device__ static double f64(unsigned b) { return f64_bf16(b); }
    __host__ __device__ static unsigned rne(double v) { return rne_bf16(v); }
    __host__ __device__ static int nu2(unsigned b) { return nu2_bf16(b); }
    __host__ __device__ static bool finite(unsigned b) { return finite_bf16(b) != 0; }
    __host__ __device__ static bool iszero(unsigned b) { return iszero_bf16(b) != 0; }
    __host__ __device__ static int rq_scale(unsigned maxbits, int W) { return i8_rq_scale_bf16(maxbits, W); }
    __host__ __device__ static int rq_digits(unsigned b, int Lp, int W, int* q0, int* q1, int* rm,
                                             int* re) {
        return i8_rq_digits_bf16(b, Lp, W, q0, q1, rm, re);
    }
    static const int SCAN_MIN = I8_BF16_SCAN_MIN, SCAN_MAX = I8_BF16_SCAN_MAX;
    __host__ __device__ static double ulp_at(double v) { return ldexp(1.0, ilogb(v) - 7); }
    static long long sig(unsigned b) { return sig_bf16(b); }
};

/* ------------------------------ rng ------------------------------ */
static unsigned long long rng_state = 0x243F6A8885A308D3ull;
static unsigned long long rng(void) {
    rng_state += 0x9E3779B97F4A7C15ull;
    unsigned long long z = rng_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double rnd01(void) { return (double)(rng() >> 11) * (1.0 / 9007199254740992.0); }
static int rng_sign(void) { return (rng() & 1ull) ? -1 : 1; }

/* ------------------------------ distributions (§3.6 classes) ------------------------------ */
enum DistId {
    D_INT_SMALL = 0,   /* integers in [-127,127]: must PASS both windows             */
    D_POW2_INT8,       /* int8 q times 2^e rows: must PASS windows (exact upconvert) */
    D_NEARCONST,       /* near-constant rows (odd c, c +/- 2): must PASS 1-seg       */
    D_RAND_S3,         /* random fp16-mantissa rows, per-row spread 2^3              */
    D_RAND_S4,         /* spread 2^4 — the measured 2-seg boundary                   */
    D_RAND_S5,         /* spread 2^5 — task expectation said PASS; measured          */
    D_RAND_WIDE,       /* spread ~2^30: must FAIL 2-seg (fallback)                   */
    D_ARB_BF16,        /* int8 * arbitrary fp32 scale, dequantized to bf16: must FAIL */
    D_ARB_F16,         /* same into fp16: expected FAIL                              */
    D_GAP128,          /* integers including 128*odd: convention-B serves, A refuses */
    D_COUNT
};

static const char* dist_name(int d) {
    static const char* names[D_COUNT] = {"int_small",  "pow2_int8", "nearconst",  "rand_s3",
                                         "rand_s4",   "rand_s5",   "rand_wide",  "arbscale_bf16",
                                         "arbscale_f16", "gap128"};
    return names[d];
}

/* generate one row of `len` half-precision values of the distribution, rounded to dtype.
 * The per-row parameters (the power-of-two scale of pow2_int8, the magnitude anchor of rand_s*)
 * are drawn once per row, before the element loop. */
template <class T>
static void gen_row(int dist, int len, std::vector<unsigned>& out) {
    out.resize((size_t)len);
    int row_e = (int)(rng() % 5ull) - 2;                     /* pow2_int8: scale 2^row_e      */
    double row_amax = ldexp(1.0, (int)(rng() % 4ull) - 1);   /* rand_s*: anchor {0.5, 1, 2, 4} */
    for (int i = 0; i < len; ++i) {
        double v = 0.0;
        switch (dist) {
        case D_INT_SMALL: {
            v = (double)((long long)(rng() % 255ull) - 127);
            break;
        }
        case D_POW2_INT8: {
            long long q = (long long)(rng() % 255ull) - 127;
            if (rnd01() < 0.02) q = 0;
            v = ldexp((double)q, row_e);
            break;
        }
        case D_NEARCONST: {
            long long c = 2 * (long long)(rng() % 49ull) + 1; /* odd 1..97 */
            long long d = (long long)(rng() % 3ull) - 1;      /* -1, 0, +1 */
            v = (double)(c + 2 * d);                          /* stays odd */
            break;
        }
        case D_RAND_S3:
        case D_RAND_S4:
        case D_RAND_S5: {
            int s = (dist == D_RAND_S3) ? 3 : (dist == D_RAND_S4) ? 4 : 5;
            if (rnd01() < 0.02) { v = 0.0; break; }
            double mag = row_amax * (ldexp(1.0, -s) + (1.0 - ldexp(1.0, -s)) * rnd01());
            v = (double)rng_sign() * mag;
            break;
        }
        case D_RAND_WIDE: {
            if (rnd01() < 0.02) { v = 0.0; break; }
            int kk = (int)(rnd01() * 30.0);
            double mag = 2.0 * ldexp(0.5 + 0.5 * rnd01(), -kk);
            v = (double)rng_sign() * mag;
            break;
        }
        case D_ARB_BF16:
        case D_ARB_F16: {
            long long q = (long long)(rng() % 255ull) - 127;
            double scale = 0.02 * (1.0 + rnd01()) * ldexp(1.0, (int)(rng() % 5ull));
            v = (double)q * scale;
            break;
        }
        case D_GAP128: {
            static const long long tab[] = {128,  384,  640,  -128, -384, 1152, 3,   5,
                                            127,  -1,  1024, 1280, -640, 9,    256, 127};
            v = (double)tab[rng() % (sizeof tab / sizeof tab[0])];
            break;
        }
        default:
            v = 0.0;
        }
        out[(size_t)i] = T::rne(v);
    }
}

/* ------------------------------ GPU kernels ------------------------------ */

/* One fused pass per row (a row of A, or a column of B — both contiguous): amax, L, finite. */
template <class T>
__global__ void k_stat(const unsigned* p, int len, float* amax, int* Lout, unsigned char* ok) {
    const long long row = blockIdx.x;
    const unsigned* r = p + row * (long long)len;
    float lmax = 0.0f;
    int lmin = 0x7fffffff;
    int lok = 1;
    for (int i = threadIdx.x; i < len; i += blockDim.x) {
        unsigned b = r[i];
        if (T::iszero(b)) continue;
        if (!T::finite(b)) { lok = 0; continue; }
        float fv = (float)fabs(T::f64(b)); /* half values are exact in fp32 */
        if (fv > lmax) lmax = fv;
        int nu = T::nu2(b);
        if (nu < lmin) lmin = nu;
    }
    __shared__ float smax[256];
    __shared__ int smin[256];
    __shared__ int sok[256];
    smax[threadIdx.x] = lmax;
    smin[threadIdx.x] = lmin;
    sok[threadIdx.x] = lok;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            if (smax[threadIdx.x + off] > smax[threadIdx.x]) smax[threadIdx.x] = smax[threadIdx.x + off];
            if (smin[threadIdx.x + off] < smin[threadIdx.x]) smin[threadIdx.x] = smin[threadIdx.x + off];
            sok[threadIdx.x] &= sok[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        amax[row] = smax[0];
        Lout[row] = (smin[0] == 0x7fffffff) ? 0 : smin[0]; /* all-zero row: L := 0 */
        ok[row] = (unsigned char)sok[0];
    }
}

/* Materialize int8 digit slices in the cuBLASLt TN layout (A: row-major m*k = col-major k*m
 * ld=k; B: col-major k*n ld=k). Convention B split. A row that does not fit [0, W] exactly is
 * flagged; its slices are zeroed. */
template <class T>
__global__ void k_quant(const unsigned* p, int len, const int* Lin, int seg, int W, signed char* q0,
                        signed char* q1, unsigned char* rowfail) {
    const long long row = blockIdx.x;
    const unsigned* r = p + row * (long long)len;
    int L = Lin[row];
    int fail = 0;
    for (int i = threadIdx.x; i < len; i += blockDim.x) {
        unsigned b = r[i];
        if (T::iszero(b)) {
            q0[(size_t)row * len + i] = 0;
            if (seg >= 2 && q1) q1[(size_t)row * len + i] = 0;
            continue;
        }
        if (!T::finite(b)) fail = 1;
        double n = ldexp(T::f64(b), -L); /* exact integer by construction */
        long long ni = (long long)n;
        if ((double)ni != n) fail = 1;   /* not an integer: predicate was violated */
        if (ni > (long long)W || ni < -(long long)W) fail = 1;
        long long t = ni + 128;
        long long q1v = t >> 8;          /* arithmetic shift: floor for negative t too */
        long long q0v = ni - 256 * q1v;  /* in [-128, 127] */
        if (q0v < -128 || q0v > 127) fail = 1;
        if (seg >= 2 && (q1v < -127 || q1v > 127)) fail = 1;
        q0[(size_t)row * len + i] = fail ? (signed char)0 : (signed char)q0v;
        if (seg >= 2 && q1) q1[(size_t)row * len + i] = fail ? (signed char)0 : (signed char)q1v;
    }
    /* block vote: any thread that saw a violation flags the row, and the whole row's slices
     * are zeroed: an unserved row is all-zero, which is what the host expects of it */
    __shared__ int sfail;
    if (threadIdx.x == 0) sfail = 0;
    __syncthreads();
    if (fail) atomicOr(&sfail, 1);
    __syncthreads();
    if (sfail) {
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            q0[(size_t)row * len + i] = 0;
            if (seg >= 2 && q1) q1[(size_t)row * len + i] = 0;
        }
    }
    if (threadIdx.x == 0) rowfail[row] = (unsigned char)sfail;
    (void)seg;
}

/* Pinned fp64 reference: one thread per output element, k ascending, mul+add (-fmad=false).
 * A row-major m*k, B col-major k*n, out col-major m*n. */
template <class T>
__global__ void k_ref_f64(const unsigned* A, const unsigned* B, double* out, int m, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= m) return;
    const unsigned* a = A + (long long)i * k;
    const unsigned* bcol = B + (long long)j * k;
    double acc = 0.0;
    for (int l = 0; l < k; ++l) acc += T::f64(a[l]) * T::f64(bcol[l]);
    out[(long long)j * m + i] = acc;
}

/* Pinned epilogue (§3.4): v = alpha*(2^(La+Lb)*D) + beta*C_ij + bias_i, one RNE to the dtype.
 * Weights w[t] are the 256^(p+q) powers (exact integers); the sum is exact in fp64 under the
 * §3.4 bounds (all intermediate integers < 2^53). Unserved elements write zero. */
template <class T>
__global__ void k_combine(const int* g0, const int* g1, const int* g2, const int* g3, const double* w,
                          int ng, long long mn, int m, const int* La, const int* Lb, double alpha,
                          double beta, const unsigned* C, const unsigned* bias, unsigned* out,
                          const unsigned char* rowok, const unsigned char* colok) {
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (idx >= mn) return;
    int i = (int)(idx % (long long)m);
    const int* gs[4] = {g0, g1, g2, g3};
    double d = 0.0;
    for (int t = 0; t < ng; ++t) d += w[t] * (double)gs[t][idx];
    double sc = ldexp(1.0, La[i] + Lb[(long long)idx / (long long)m]);
    double v = alpha * (sc * d);
    if (beta != 0.0 && C) v += beta * T::f64(C[idx]);
    if (bias) v += T::f64(bias[i]);
    bool served = rowok[i] && colok[idx / (long long)m];
    out[idx] = served ? T::rne(v) : 0u;
}

/* ============================== stage-1 optimized kernels ==============================
 * The naive path above is kept as the A/B baseline. The optimized path (OPT=1, and the
 * perf2 mode) closes the 10T gap the design doc measured in the naive kernels:
 *   * inputs are read as PACKED 16-bit halves (what any real caller provides), not the
 *     harness's historical 4-byte-per-element storage;
 *   * statistic and materialization are ONE kernel per matrix: the row is staged in shared
 *     memory with vectorized uint4 loads (8 halves each), the (amax, L, finite) statistic is
 *     folded in pure integer arithmetic (i8_acc from the shared header: max magnitude bit
 *     pattern, min nu2, finite flag), and the digits are computed straight from the bit
 *     pattern by shifts (i8_digits_*) — no fp64 on the quantization path at all (the naive
 *     kernels' ldexp per element was the dominant cost on the 1/64-rate GP104);
 *   * the combine reads the k int32 IGEMM outputs, forms D_int in int64 (weights are the
 *     256^j powers: shifts), and rounds once with the integer packers i8_rne_*_scaled (bit-
 *     for-bit equal to the fp64 converters, pinned by tests/forward/int8_stage1.sh and, on
 *     the GPU, by the naive-vs-optimized bit-equality claim of perf2). The fast integer
 *     epilogue serves alpha = power of two, beta = 0, no bias (the perf path and most of the
 *     sweep); any other epilogue takes k_combine_f64, the pinned fp64 order with 2-D indexing
 *     (no per-element 64-bit div/mod) writing packed 16-bit output. */
static bool g_opt = false; /* OPT=1: the optimized kernels replace the naive ones everywhere */
static bool g_rq = false;  /* OPT_ROUND=1 (implies OPT): the stage-B1 rounding-quantization path
                            * (design doc §2 amendment, user-approved 2026-12-04, §3.7): the
                            * fused kernels quantize with RNE at the window-filling scale and
                            * measure each row/column's exact max residual; the decision runs on
                            * the MEASURED per-row actual error vs the budget, not provenance. */
static double g_budget = 0.0; /* VF_INT8_ERR_BUDGET: per-row actual relative error budget for the
                              * rounding decision (default 2^-14); budget = 0 restores the exact
                              * predicate (serve only residual-0 rows, bit-identical outputs). */

#define I8_FUSED_MAX_LEN 24576 /* 2*len bytes of shared memory fit sm_61's 48 KiB */

/* One block per row: stage the row (packed u16, uint4 loads), fold the statistic reading the
 * shared row as u32 pairs (2 elements per load), then materialize the digit slices in the TN
 * layout packing two digit bytes per u32 store. Requires len % 4 == 0 (every v1 shape: the
 * K bound and the harness shapes are multiples of 512). Same refusal semantics as the naive
 * pair: a row that violates the predicate is zeroed whole and flagged.
 * rq != 0 (§3.7, stage B1): the rounding-quantization mode — the scale is the window-filling
 * Lp = ceil(log2(amax/W)) from the row-max bit pattern (no min-nu2 L on this path; the window
 * cannot refuse), digits are RNE(x/s) by i8_rq_digits_*, and each row's EXACT max residual
 * |x - s*n| is measured for free on the same pass (integer reduction over order-preserving
 * keys, unpacked once per row) and written to res[row] as an exact double: the amendment's
 * decision and accounting run on this measured actual error. Non-finite patterns still refuse
 * the row (and the call), as pinned. */
template <class T, int TPB, int RQ>
__global__ void k_fused16(const uint16_t* __restrict__ p, int len, int seg, int W, float* amax,
                          int* Lout, unsigned char* ok, signed char* q0, signed char* q1,
                          unsigned char* rowfail, double* res) {
    extern __shared__ __align__(16) uint16_t sm16[];
    const long long row = blockIdx.x;
    const uint16_t* src = p + row * (long long)len;
    const uint4* v4 = (const uint4*)src;
    uint4* sv = (uint4*)sm16;
    for (int i = threadIdx.x; i < (len >> 3); i += TPB) sv[i] = v4[i];
    for (int i = (len & ~7) + (int)threadIdx.x; i < len; i += TPB) sm16[i] = src[i];
    __syncthreads();
    const uint32_t* sm32 = (const uint32_t*)sm16;
    __shared__ unsigned smaxb[TPB];
    __shared__ int smin[TPB];
    __shared__ int sok[TPB];
    __shared__ unsigned long long sres[TPB];
    __shared__ int sL;
    unsigned lmaxb = 0;
    int lok = 1;
    if (RQ) smin[threadIdx.x] = I8_ACC_NONE; /* unused on the rounding path */
    if (RQ) {
        /* the rounding path needs only the max-magnitude pattern and the finite flag: skip
         * the per-element nu2 (ctz) fold of the exact statistic entirely */
        for (int i = threadIdx.x; i < (len >> 1); i += TPB) {
            uint32_t u = sm32[i];
            unsigned b0 = u & 0xffffu, b1 = u >> 16;
            unsigned m0 = b0 & 0x7fffu, m1 = b1 & 0x7fffu;
            if (m0) {
                if (T::IS_F16 ? !finite_f16(b0) : !finite_bf16(b0)) lok = 0;
                if (m0 > lmaxb) lmaxb = m0;
            }
            if (m1) {
                if (T::IS_F16 ? !finite_f16(b1) : !finite_bf16(b1)) lok = 0;
                if (m1 > lmaxb) lmaxb = m1;
            }
        }
    } else {
        i8_acc acc = i8_acc_init();
        for (int i = threadIdx.x; i < (len >> 1); i += TPB) {
            uint32_t u = sm32[i];
            acc = T::IS_F16 ? i8_acc_f16(acc, u & 0xffffu) : i8_acc_bf16(acc, u & 0xffffu);
            acc = T::IS_F16 ? i8_acc_f16(acc, u >> 16) : i8_acc_bf16(acc, u >> 16);
        }
        lmaxb = acc.maxbits;
        lok = acc.ok;
        smin[threadIdx.x] = acc.lmin;
    }
    smaxb[threadIdx.x] = lmaxb;
    sok[threadIdx.x] = (unsigned char)lok;
    sres[threadIdx.x] = 0ull;
    __syncthreads();
    for (int off = TPB / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            if (smaxb[threadIdx.x + off] > smaxb[threadIdx.x])
                smaxb[threadIdx.x] = smaxb[threadIdx.x + off];
            if (smin[threadIdx.x + off] < smin[threadIdx.x])
                smin[threadIdx.x] = smin[threadIdx.x + off];
            sok[threadIdx.x] &= sok[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float am = (float)fabs(T::IS_F16 ? f64_f16(smaxb[0]) : f64_bf16(smaxb[0]));
        int L = (smin[0] == I8_ACC_NONE) ? 0 : smin[0];
        if (RQ) L = T::rq_scale(smaxb[0], W); /* the window-filling rounding scale (§3.7) */
        amax[row] = am;
        Lout[row] = L;
        ok[row] = (unsigned char)sok[0];
        sL = L;
    }
    __syncthreads();
    const int L = sL;
    int qfail = 0;
    unsigned long long lres = 0ull;
    uint32_t* q0r = (uint32_t*)(q0 + row * (long long)len);
    uint32_t* q1r = (seg >= 2 && q1) ? (uint32_t*)(q1 + row * (long long)len) : NULL;
    int nq = len >> 2; /* u32 quads: 4 digit bytes per store; len % 4 == 0 by the shape contract */
    for (int i = threadIdx.x; i < nq; i += TPB) {
        uint32_t lo = sm32[2 * i], hi = sm32[2 * i + 1]; /* elements 4i .. 4i+3 */
        int e0a, e0b, e1a, e1b, e2a, e2b, e3a, e3b;
        if (RQ) {
            int r0m, r0e, r1m, r1e, r2m, r2e, r3m, r3e;
            qfail |= T::rq_digits(lo & 0xffffu, L, W, &e0a, &e0b, &r0m, &r0e);
            qfail |= T::rq_digits(lo >> 16, L, W, &e1a, &e1b, &r1m, &r1e);
            qfail |= T::rq_digits(hi & 0xffffu, L, W, &e2a, &e2b, &r2m, &r2e);
            qfail |= T::rq_digits(hi >> 16, L, W, &e3a, &e3b, &r3m, &r3e);
            unsigned long long k0 = i8_rq_reskey(r0m, r0e), k1 = i8_rq_reskey(r1m, r1e);
            unsigned long long k2 = i8_rq_reskey(r2m, r2e), k3 = i8_rq_reskey(r3m, r3e);
            unsigned long long km = k0 > k1 ? k0 : k1;
            km = km > k2 ? km : k2;
            km = km > k3 ? km : k3;
            if (km > lres) lres = km;
        } else {
            qfail |= T::IS_F16 ? i8_digits_f16(lo & 0xffffu, L, W, &e0a, &e0b)
                               : i8_digits_bf16(lo & 0xffffu, L, W, &e0a, &e0b);
            qfail |= T::IS_F16 ? i8_digits_f16(lo >> 16, L, W, &e1a, &e1b)
                               : i8_digits_bf16(lo >> 16, L, W, &e1a, &e1b);
            qfail |= T::IS_F16 ? i8_digits_f16(hi & 0xffffu, L, W, &e2a, &e2b)
                               : i8_digits_bf16(hi & 0xffffu, L, W, &e2a, &e2b);
            qfail |= T::IS_F16 ? i8_digits_f16(hi >> 16, L, W, &e3a, &e3b)
                               : i8_digits_bf16(hi >> 16, L, W, &e3a, &e3b);
        }
        q0r[i] = (uint32_t)(e0a & 0xff) | ((uint32_t)(e1a & 0xff) << 8) |
                 ((uint32_t)(e2a & 0xff) << 16) | ((uint32_t)(e3a & 0xff) << 24);
        if (q1r)
            q1r[i] = (uint32_t)(e0b & 0xff) | ((uint32_t)(e1b & 0xff) << 8) |
                     ((uint32_t)(e2b & 0xff) << 16) | ((uint32_t)(e3b & 0xff) << 24);
    }
    /* block vote: any violation zeroes the whole row (an unserved row is all-zero, which is
     * what the host expects of it) — same contract as the naive k_quant. The residual
     * reduction rides the same barriers. */
    __shared__ int sfail;
    if (threadIdx.x == 0) sfail = 0;
    /* warp-level shuffle max of the residual key, then one 8-wide stage in shared memory:
     * one barrier instead of a log2(TPB)-deep block reduction */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned long long o = __shfl_down_sync(0xffffffffu, lres, off);
        if (o > lres) lres = o;
    }
    if ((threadIdx.x & 31) == 0) sres[threadIdx.x >> 5] = lres;
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int w = 1; w < TPB / 32; ++w)
            if (sres[w] > sres[0]) sres[0] = sres[w];
    }
    if (qfail) atomicOr(&sfail, 1);
    __syncthreads();
    if (sfail) {
        for (int i = threadIdx.x; i < nq; i += TPB) {
            q0r[i] = 0;
            if (q1r) q1r[i] = 0;
        }
    }
    if (threadIdx.x == 0) {
        rowfail[row] = (unsigned char)sfail;
        if (res) res[row] = RQ ? i8_rq_reskey_value(sres[0]) : 0.0;
    }
}

/* The fast epilogue: out_ij = rne(D_int * 2^(La_i+Lb_j+aexp)) for beta = 0, no bias, alpha a
 * power of two (aexp = its exponent, asign = its sign bit). Four elements per thread: int4
 * loads of the k IGEMM outputs, two packed u32 stores of the u16 pairs — measured at the
 * device-copy ceiling on the 1070. NG is the term count (1, 2, 3 or 4); w0..w3 are the
 * 256^(p+q) weight EXPONENTS of the terms in the pinned order. Requires m % 4 == 0 (every
 * v1 shape). */
template <class T, int TPB, int NG>
__global__ void k_combine_int(const int4* __restrict__ g0, const int4* __restrict__ g1,
                              const int4* __restrict__ g2, const int4* __restrict__ g3, int w0,
                              int w1, int w2, int w3, int m4, const int* __restrict__ La,
                              const int* __restrict__ Lb, int aexp, int asign,
                              const unsigned char* __restrict__ rowok,
                              const unsigned char* __restrict__ colok, uint32_t* __restrict__ out) {
    int i4 = blockIdx.x * TPB + threadIdx.x;
    int j = blockIdx.y;
    if (i4 >= m4) return;
    long long idx = (long long)j * m4 + i4;
    const int4* gs[4] = {g0, g1, g2, g3};
    long long wgt[4] = {1ll << w0, 1ll << w1, 1ll << w2, 1ll << w3};
    long long Da = 0, Db = 0, Dc = 0, Dd = 0;
    #pragma unroll
    for (int t = 0; t < NG; ++t) {
        int4 v = gs[t][idx];
        long long w = wgt[t];
        Da += (long long)v.x * w;
        Db += (long long)v.y * w;
        Dc += (long long)v.z * w;
        Dd += (long long)v.w * w;
    }
    int i = i4 * 4;
    uint16_t b0 = T::IS_F16 ? i8_rne_f16_scaled(Da, La[i] + Lb[j] + aexp, asign)
                            : i8_rne_bf16_scaled(Da, La[i] + Lb[j] + aexp, asign);
    uint16_t b1 = T::IS_F16 ? i8_rne_f16_scaled(Db, La[i + 1] + Lb[j] + aexp, asign)
                            : i8_rne_bf16_scaled(Db, La[i + 1] + Lb[j] + aexp, asign);
    uint16_t b2 = T::IS_F16 ? i8_rne_f16_scaled(Dc, La[i + 2] + Lb[j] + aexp, asign)
                            : i8_rne_bf16_scaled(Dc, La[i + 2] + Lb[j] + aexp, asign);
    uint16_t b3 = T::IS_F16 ? i8_rne_f16_scaled(Dd, La[i + 3] + Lb[j] + aexp, asign)
                            : i8_rne_bf16_scaled(Dd, La[i + 3] + Lb[j] + aexp, asign);
    bool served = rowok[i] && rowok[i + 1] && rowok[i + 2] && rowok[i + 3] && colok[j];
    if (served) {
        out[idx * 2] = (uint32_t)b0 | ((uint32_t)b1 << 16);
        out[idx * 2 + 1] = (uint32_t)b2 | ((uint32_t)b3 << 16);
    } else {
        out[idx * 2] = 0;
        out[idx * 2 + 1] = 0;
    }
}

/* launch the fast epilogue for a given term count (grid over m/4 quads x n) */
template <class T>
static void combine_int_launch(const int* g0, const int* g1, const int* g2, const int* g3,
                               const int* wsh, int ng, int m, int n, const int* La, const int* Lb,
                               int aexp, int asign, const unsigned char* rowok,
                               const unsigned char* colok, uint16_t* out) {
    int m4 = m / 4;
    dim3 g((m4 + 255) / 256, n);
    const int4* q0 = (const int4*)g0;
    const int4* q1 = (const int4*)g1;
    const int4* q2 = (const int4*)g2;
    const int4* q3 = (const int4*)g3;
    uint32_t* o32 = (uint32_t*)out;
    switch (ng) {
    case 1:
        k_combine_int<T, 256, 1><<<g, 256>>>(q0, q1, q2, q3, wsh[0], wsh[1], wsh[2], wsh[3], m4, La,
                                             Lb, aexp, asign, rowok, colok, o32);
        break;
    case 2:
        k_combine_int<T, 256, 2><<<g, 256>>>(q0, q1, q2, q3, wsh[0], wsh[1], wsh[2], wsh[3], m4, La,
                                             Lb, aexp, asign, rowok, colok, o32);
        break;
    case 3:
        k_combine_int<T, 256, 3><<<g, 256>>>(q0, q1, q2, q3, wsh[0], wsh[1], wsh[2], wsh[3], m4, La,
                                             Lb, aexp, asign, rowok, colok, o32);
        break;
    default:
        k_combine_int<T, 256, 4><<<g, 256>>>(q0, q1, q2, q3, wsh[0], wsh[1], wsh[2], wsh[3], m4, La,
                                             Lb, aexp, asign, rowok, colok, o32);
    }
}

/* The general epilogue (alpha, beta, bias): the pinned fp64 order of §3.4, element for
 * element identical to the naive k_combine's arithmetic, but 2-D indexed and writing packed
 * 16-bit output. */
template <class T>
__global__ void k_combine_f64(const int* __restrict__ g0, const int* __restrict__ g1,
                              const int* __restrict__ g2, const int* __restrict__ g3,
                              const double* __restrict__ w, int ng, int m,
                              const int* __restrict__ La, const int* __restrict__ Lb, double alpha,
                              double beta, const unsigned* __restrict__ C,
                              const unsigned* __restrict__ bias,
                              const unsigned char* __restrict__ rowok,
                              const unsigned char* __restrict__ colok, uint16_t* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= m) return;
    long long idx = (long long)j * m + i;
    const int* gs[4] = {g0, g1, g2, g3};
    double d = 0.0;
    for (int t = 0; t < ng; ++t) d += w[t] * (double)gs[t][idx];
    double sc = ldexp(1.0, La[i] + Lb[j]);
    double v = alpha * (sc * d);
    if (beta != 0.0 && C) v += beta * T::f64(C[idx]);
    if (bias) v += T::f64(bias[i]);
    bool served = rowok[i] && colok[j];
    out[idx] = served ? (uint16_t)T::rne(v) : (uint16_t)0u;
}

/* alpha is a power of two (frexp mantissa +-0.5)? Returns its exponent via *aexp. */
static bool alpha_pow2(double alpha, int* aexp) {
    if (alpha == 0.0) return false;
    double m;
    int e;
    m = frexp(alpha, &e);
    if (m == 0.5 || m == -0.5) {
        *aexp = e - 1;
        return true;
    }
    return false;
}

/* ------------------------------ cuBLASLt COMPUTE_32I driver ------------------------------ */
struct LtCtx {
    cublasLtHandle_t lt = NULL;
    void* ws = NULL;
    size_t ws_size = 4ull << 20;
};

static const char* lt_reason(cublasStatus_t s) {
    switch (s) {
    case CUBLAS_STATUS_SUCCESS: return "ok";
    case CUBLAS_STATUS_INVALID_VALUE: return "invalid-value";
    case CUBLAS_STATUS_ALLOC_FAILED: return "alloc";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "not-supported";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "arch-mismatch";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "execution-failed";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "internal-error";
    default: return "other";
    }
}

/* One call = descriptor create + heuristic + matmul + destroy (design §9 open question 2:
 * per-call lifecycle is the v1 recommendation; its cost is measured in perf()). */
static cublasStatus_t lt_igemm(const LtCtx& c, int m, int n, int k, const signed char* dA,
                               const signed char* dB, int* dD, const char** reason) {
    cublasLtMatmulDesc_t op = NULL;
    cublasLtMatrixLayout_t la = NULL, lb = NULL, lc = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    cublasStatus_t s;
    int32_t alpha = 1, beta = 0;
    *reason = "ok";
    s = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    if (s != CUBLAS_STATUS_SUCCESS) { *reason = lt_reason(s); return s; }
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof opT);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof opN);
    /* TN: A stored col-major k*m (ld=k) == row-major m*k; B col-major k*n (ld=k) */
    s = cublasLtMatrixLayoutCreate(&la, CUDA_R_8I, (uint64_t)k, (uint64_t)m, (int64_t)k);
    if (s == CUBLAS_STATUS_SUCCESS) s = cublasLtMatrixLayoutCreate(&lb, CUDA_R_8I, (uint64_t)k, (uint64_t)n, (int64_t)k);
    if (s == CUBLAS_STATUS_SUCCESS) s = cublasLtMatrixLayoutCreate(&lc, CUDA_R_32I, (uint64_t)m, (uint64_t)n, (int64_t)m);
    if (s != CUBLAS_STATUS_SUCCESS) { *reason = lt_reason(s); goto done; }
    s = cublasLtMatmulPreferenceCreate(&pref);
    if (s == CUBLAS_STATUS_SUCCESS) {
        uint64_t ws = (uint64_t)c.ws_size;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws);
    }
    {
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        s = cublasLtMatmulAlgoGetHeuristic(c.lt, op, la, lb, lc, lc, pref, 1, &heur, &returned);
        if (s != CUBLAS_STATUS_SUCCESS || returned < 1) {
            *reason = (returned < 1 && s == CUBLAS_STATUS_SUCCESS) ? "no-heuristic" : lt_reason(s);
            s = (s == CUBLAS_STATUS_SUCCESS) ? CUBLAS_STATUS_NOT_SUPPORTED : s;
            goto done;
        }
        s = cublasLtMatmul(c.lt, op, &alpha, dA, la, dB, lb, &beta, dD, lc, dD, lc, &heur.algo, c.ws,
                           c.ws_size, 0);
        if (s != CUBLAS_STATUS_SUCCESS) *reason = lt_reason(s);
    }
done:
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (op) cublasLtMatmulDescDestroy(op);
    return s;
}

/* ------------------------------ host predicate machinery ------------------------------ */
struct BruteRow {
    double amax;
    int L;
    bool finite;
    bool anynonzero;
    unsigned maxbits; /* the max-magnitude bit pattern: the rounding scale's input (§3.7) */
};

/* Numerical brute force, independent of the kernel's bit counting: L is the largest e with
 * x*2^-e an integer for every nonzero element (integrality is monotone in e). */
template <class T>
static BruteRow brute_row(const std::vector<unsigned>& bits) {
    BruteRow br;
    br.amax = 0.0;
    br.L = T::SCAN_MIN - 1;
    br.finite = true;
    br.anynonzero = false;
    br.maxbits = 0;
    for (size_t i = 0; i < bits.size(); ++i) {
        unsigned b = bits[i];
        if (T::iszero(b)) continue;
        if (!T::finite(b)) br.finite = false;
        double v = fabs(T::f64(b));
        unsigned mag = b & 0x7fffu;
        if (v > br.amax) br.amax = v;
        if (mag > br.maxbits) br.maxbits = mag;
        br.anynonzero = true;
    }
    if (!br.anynonzero || !br.finite) {
        br.L = 0;
        return br;
    }
    for (int e = T::SCAN_MIN; e <= T::SCAN_MAX; ++e) {
        bool all = true;
        for (size_t i = 0; i < bits.size(); ++i) {
            unsigned b = bits[i];
            if (T::iszero(b)) continue;
            double t = ldexp(T::f64(b), -e);
            if (t != floor(t)) { all = false; break; }
        }
        if (all) br.L = e; else break;
    }
    return br;
}

/* smallest L' >= this with amax*2^-L' <= W (can be negative); caller clamps */
static int lmin_window(double amax, int W) {
    int e = -40;
    while (amax * ldexp(1.0, -(double)e) > (double)W) { /* n_max = amax*2^-e must fit W */
        ++e;
        if (e > 40) break;
    }
    return e;
}

static bool pass_window(const BruteRow& br, int W, int segs) {
    (void)segs;
    if (!br.finite) return false;
    if (!br.anynonzero) return true;
    return br.amax * ldexp(1.0, -(double)br.L) <= (double)W;
}

/* Convention A policy: scan L' down from L; an L' is poisoned when any element's scaled
 * integer n' = x*2^-L' has n' mod 256 == 128 (no symmetric-digit split exists for it).
 * Returns the chosen L', or SCAN sentinel on failure. */
static const int CONVA_FAIL = -100000;
template <class T>
static int convA_choose(const std::vector<unsigned>& bits, const BruteRow& br, int W) {
    if (!br.finite) return CONVA_FAIL;
    if (!br.anynonzero) return 0;
    int lmin = lmin_window(br.amax, W);
    for (int lp = br.L; lp >= lmin; --lp) {
        bool poison = false;
        for (size_t i = 0; i < bits.size() && !poison; ++i) {
            unsigned b = bits[i];
            if (T::iszero(b)) continue;
            long long m = (long long)ldexp(T::f64(b), -(double)lp);
            if ((m & 255ll) == 128ll) poison = true;
        }
        if (!poison) return lp;
    }
    return CONVA_FAIL;
}

/* verify that a chosen convention-A scale actually splits with both digits in [-127,127] */
template <class T>
static bool convA_split_ok(const std::vector<unsigned>& bits, int lp, int W) {
    for (size_t i = 0; i < bits.size(); ++i) {
        unsigned b = bits[i];
        if (T::iszero(b)) continue;
        long long m = (long long)ldexp(T::f64(b), -(double)lp);
        if (m > (long long)W || m < -(long long)W) return false;
        if ((m & 255ll) == 128ll) return false;
        long long q1 = (m + 127) >> 8; /* floor((m+127)/256): digits in [-127,127] */
        long long q0 = m - 256 * q1;
        if (q0 < -127 || q0 > 127 || q1 < -127 || q1 > 127) return false;
    }
    return true;
}

/* expected convention-B digits on the host (what the quant kernel must produce bit for bit) */
static void expected_digits(double v, int L, int W, int* q0, int* q1) {
    long long ni = (long long)ldexp(v, -(double)L);
    if (ni > (long long)W || ni < -(long long)W) { *q0 = 0; *q1 = 0; return; }
    long long t = ni + 128;
    long long q1v = t >> 8;
    long long q0v = ni - 256 * q1v;
    *q0 = (int)q0v;
    *q1 = (int)q1v;
}

/* Independent rounding oracle (§3.7): n = RNE(x*2^-Lp) and the exact residual |x - 2^Lp*n|,
 * from the fp64 value only — no bit counting, no shared code with i8_rq_digits_*. Every step
 * is exact in fp64: t = x*2^-Lp has an <= 11-bit mantissa integer; sv = n*2^Lp with n != 0
 * implies Lp-ex <= 13, so v and sv are integer multiples of 2^ex less than 2^30 quanta apart
 * and their difference is representable exactly. Digits by the independent mod formulation.
 * Returns nonzero iff non-finite (the rounding mode refuses only non-finite inputs). */
static int oracle_rq_digits(double v, int Lp, int W, int* q0, int* q1, double* res) {
    *q0 = 0;
    *q1 = 0;
    *res = 0.0;
    if (v == 0.0) return 0;
    if (!isfinite(v)) return 1;
    double t = ldexp(v, -(double)Lp); /* exact */
    if (t >= 4611686018427387904.0) return 1; /* |n| >= 2^62: beyond any window (guard the cast) */
    double f = floor(t);
    double r = t - f;
    long long n = (long long)f;
    if (r > 0.5 || (r == 0.5 && (n & 1ll))) n += 1; /* round-to-nearest-even */
    double sv = ldexp((double)n, Lp);               /* exact */
    *res = fabs(v - sv);                            /* exact (integer quanta) */
    if (n > (long long)W || n < -(long long)W) return 1;
    long long rr = ((n + 128) % 256 + 256) % 256;
    long long q0v = rr - 128;
    long long q1v = (n - q0v) / 256;
    if (q0v < -128 || q0v > 127 || q1v < -127 || q1v > 127) return 1;
    *q0 = (int)q0v;
    *q1 = (int)q1v;
    return 0;
}

/* ------------------------------ claims bookkeeping ------------------------------ */
struct Claim {
    std::string id, desc, detail;
    bool pass;
    bool measured; /* measured-only rows carry no pass/fail */
};
static std::vector<Claim> g_claims;
static void claim_add(const char* id, const char* desc, bool pass, const std::string& detail,
                      bool measured = false) {
    Claim c;
    c.id = id;
    c.desc = desc;
    c.pass = pass;
    c.detail = detail;
    c.measured = measured;
    g_claims.push_back(c);
    std::string line = detail.empty() ? std::string() : ("  | " + detail);
    printf("%s  %s  %s%s\n", measured ? "DATA " : (pass ? "PASS " : "FAIL "), id, c.desc.c_str(),
           line.c_str());
}

/* ------------------------------ sweep state ------------------------------ */
static const int CM = 64;   /* sweep m  */
static const int CK = 512;  /* sweep k  */
static const int CN = 48;   /* sweep n  */

static long long g_c32_mismatch = 0;      /* kernel (amax,L,finite) vs brute force      */
static long long g_c32_checks = 0;
static long long g_c32a_viol = 0;         /* convention A served rows whose split fails */
static long long g_c32a_served_rows = 0;
static long long g_c34_bit_mismatch = 0;  /* output bits vs pinned epilogue             */
static long long g_c34_dot_mismatch = 0;  /* 2^(La+Lb)*D_int vs fp64 dot, bitwise       */
static long long g_c34_checked = 0;
static long long g_c35_bound_viol = 0;
static double g_c35_ratio_max = 0.0;
static long long g_c35_checked = 0;

struct SweepRates {
    double a1, a2, b1, b2, a2convA;
};

struct CaseOut {
    double served_frac = 0;
    long long served_n = 0, bit_mismatch = 0, dot_mismatch = 0;
    double max_abs = 0, mean_abs = 0, max_rel = 0;
    double bound_ratio_max = 0;
    long long bound_viol = 0;
    double relhi_median = 0, rello_median = 0;
    int relhi_n = 0, rello_n = 0;
    const char* verdict = "REFUSED";
    /* §3.7 rounding mode: measured row-relative ACTUAL error per side (over all finite rows) */
    double a_err_mean = 0, a_err_p99 = 0, a_err_max = 0;
    double b_err_mean = 0, b_err_p99 = 0, b_err_max = 0;
    long long a_rows = 0, b_rows = 0;
    double budget = 0;
};

/* ------------------------------ sweep: the measurement matrix ------------------------------ */

enum CfgId { C_1x1 = 0, C_1x2, C_2x1, C_2x2FULL, C_2x2DROP, C_COUNT };
static const char* cfg_name(int c) {
    static const char* names[C_COUNT] = {"1x1", "1x2", "2x1", "2x2-full", "2x2-drop"};
    return names[c];
}
static const int CFG_KA[C_COUNT] = {1, 1, 2, 2, 2};
static const int CFG_KB[C_COUNT] = {1, 2, 1, 2, 2};
static const bool CFG_DROP[C_COUNT] = {false, false, false, false, true};

struct RowRec {
    std::string dist, dtype, cfg, verdict;
    double a1, a2, b1, b2, a2convA, served_frac, max_abs, mean_abs, max_rel, bound_ratio_max;
    long long served_n, bit_mismatch, dot_mismatch, bound_viol;
    double relhi_median, rello_median;
    int relhi_n, rello_n;
    /* §3.7 rounding mode */
    double a_err_mean = 0, a_err_p99 = 0, a_err_max = 0;
    double b_err_mean = 0, b_err_p99 = 0, b_err_max = 0;
    long long a_rows = 0, b_rows = 0;
    double budget = 0;
};
static std::vector<RowRec> g_rows;

/* §3.7 rounding-mode claim counters (see finalize_claims) */
static long long g_rq_scale_mismatch = 0, g_rq_acct_mismatch = 0, g_rq_slice_mismatch = 0;
static long long g_rq_window_refused = 0; /* defensive in-kernel window trips: must stay 0 */
static long long g_rq_bound_checked = 0, g_rq_bound_viol = 0;
static double g_rq_ratio_max = 0.0;
static long long g_rq_rows = 0;
/* the sweep's 2x2-drop config separately: its bound carries the re-derived dropped-term term */
static long long g_rq_drop2_checked = 0, g_rq_drop2_viol = 0;
static double g_rq_drop2_ratio_max = 0.0;

template <class T>
struct SweepCtx {
    // host data
    std::vector<unsigned> hA, hB, hOut, hC, hBias, hExpA0, hExpA1, hExpB0, hExpB1;
    std::vector<double> hRef;
    std::vector<float> kAmaxA, kAmaxB;
    std::vector<int> kLa, kLb;
    std::vector<unsigned char> kokA, kokB;
    std::vector<BruteRow> bA, bB;
    SweepRates rates;
    // device data (owned here for the sweep's lifetime)
    unsigned *dA = NULL, *dB = NULL, *dOut = NULL, *dC = NULL, *dBias = NULL;
    signed char *dQA0 = NULL, *dQA1 = NULL, *dQB0 = NULL, *dQB1 = NULL;
    int *dG[4] = {NULL, NULL, NULL, NULL};
    float *dAmaxA = NULL, *dAmaxB = NULL;
    int *dLa = NULL, *dLb = NULL;
    unsigned char *dokA = NULL, *dokB = NULL, *dfailA = NULL, *dfailB = NULL;
    double *dRef = NULL;
    double *dW = NULL;
    double *dResA = NULL, *dResB = NULL; /* §3.7: per-row measured max residual (rq mode) */
    std::vector<double> hResA, hResB;
    // stage-1 optimized path (g_opt): packed half inputs and its epilogue output
    uint16_t *dA16 = NULL, *dB16 = NULL, *dOut16 = NULL;
};

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static double p99_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[(int)(0.99 * (double)(v.size() - 1))];
}

/* quantize one side on device; returns kernel rowfail flags. OPT=1 runs the stage-1 fused
 * kernel on the packed halves (it also re-derives the statistic); otherwise the naive pair.
 * OPT_ROUND=1 quantizes with RNE at the window-filling scale and writes the per-row measured
 * residual to c.hResA/hResB (§3.7). */
template <class T>
static void quant_side(SweepCtx<T>& c, bool side_a, int seg, int W, std::vector<unsigned char>& fail) {
    signed char* dq0 = side_a ? c.dQA0 : c.dQB0;
    signed char* dq1 = side_a ? c.dQA1 : c.dQB1;
    unsigned char* dfail = side_a ? c.dfailA : c.dfailB;
    int rows = side_a ? CM : CN;
    if (g_opt) {
        const uint16_t* dbits = side_a ? c.dA16 : c.dB16;
        float* damax = side_a ? c.dAmaxA : c.dAmaxB;
        int* dL = side_a ? c.dLa : c.dLb;
        unsigned char* dok = side_a ? c.dokA : c.dokB;
        double* dres = side_a ? c.dResA : c.dResB;
        cudaMemset(dfail, 0, (size_t)rows);
        cudaMemset(dq0, 0, (size_t)rows * CK);
        cudaMemset(dq1, 0, (size_t)rows * CK); /* always: the checker reads both slices */
        if (g_rq)
            k_fused16<T, 256, 1><<<rows, 256, 2 * CK>>>(dbits, CK, seg, W, damax, dL, dok, dq0,
                                                        seg >= 2 ? dq1 : NULL, dfail, dres);
        else
            k_fused16<T, 256, 0><<<rows, 256, 2 * CK>>>(dbits, CK, seg, W, damax, dL, dok, dq0,
                                                        seg >= 2 ? dq1 : NULL, dfail, NULL);
        std::vector<unsigned char> kfail((size_t)rows);
        cudaMemcpy(kfail.data(), dfail, (size_t)rows, cudaMemcpyDeviceToHost);
        if (g_rq) {
            std::vector<double> hres((size_t)rows);
            cudaMemcpy(hres.data(), dres, (size_t)rows * 8, cudaMemcpyDeviceToHost);
            if (side_a) c.hResA = hres; else c.hResB = hres;
        }
        fail = kfail;
        return;
    }
    const unsigned* dbits = side_a ? c.dA : c.dB;
    const int* dL = side_a ? c.dLa : c.dLb;
    cudaMemset(dfail, 0, (size_t)rows);
    cudaMemset(dq0, 0, (size_t)rows * CK);
    cudaMemset(dq1, 0, (size_t)rows * CK); /* always: the checker reads both slices */
    k_quant<T><<<rows, 256>>>(dbits, CK, dL, seg, W, dq0, seg >= 2 ? dq1 : NULL, dfail);
    std::vector<unsigned char> kfail((size_t)rows);
    cudaMemcpy(kfail.data(), dfail, (size_t)rows, cudaMemcpyDeviceToHost);
    fail = kfail;
}

template <class T>
static void sweep_prepare(SweepCtx<T>& c, int dist) {
    c.hA.resize((size_t)CM * CK);
    c.hB.resize((size_t)CK * CN);
    std::vector<unsigned> row((size_t)CK);
    for (int i = 0; i < CM; ++i) {
        gen_row<T>(dist, CK, row);
        memcpy(&c.hA[(size_t)i * CK], row.data(), (size_t)CK * sizeof(unsigned));
    }
    for (int j = 0; j < CN; ++j) {
        gen_row<T>(dist, CK, row);
        memcpy(&c.hB[(size_t)j * CK], row.data(), (size_t)CK * sizeof(unsigned));
    }
    /* brute-force stats: independent re-derivation of (amax, L) per row/column */
    c.bA.resize(CM);
    c.bB.resize(CN);
    for (int i = 0; i < CM; ++i) {
        std::vector<unsigned> r(c.hA.begin() + (size_t)i * CK, c.hA.begin() + (size_t)(i + 1) * CK);
        c.bA[i] = brute_row<T>(r);
    }
    for (int j = 0; j < CN; ++j) {
        std::vector<unsigned> r(c.hB.begin() + (size_t)j * CK, c.hB.begin() + (size_t)(j + 1) * CK);
        c.bB[j] = brute_row<T>(r);
    }
    /* device buffers */
    cudaMalloc((void**)&c.dA, (size_t)CM * CK * 4);
    cudaMalloc((void**)&c.dB, (size_t)CK * CN * 4);
    cudaMalloc((void**)&c.dOut, (size_t)CM * CN * 4);
    cudaMalloc((void**)&c.dC, (size_t)CM * CN * 4);
    cudaMalloc((void**)&c.dBias, (size_t)CM * 4);
    cudaMalloc((void**)&c.dQA0, (size_t)CM * CK);
    cudaMalloc((void**)&c.dQA1, (size_t)CM * CK);
    cudaMalloc((void**)&c.dQB0, (size_t)CK * CN);
    cudaMalloc((void**)&c.dQB1, (size_t)CK * CN);
    for (int t = 0; t < 4; ++t) cudaMalloc((void**)&c.dG[t], (size_t)CM * CN * 4);
    cudaMalloc((void**)&c.dAmaxA, CM * 4);
    cudaMalloc((void**)&c.dAmaxB, CN * 4);
    cudaMalloc((void**)&c.dLa, CM * 4);
    cudaMalloc((void**)&c.dLb, CN * 4);
    cudaMalloc((void**)&c.dokA, (size_t)CM);
    cudaMalloc((void**)&c.dokB, (size_t)CN);
    cudaMalloc((void**)&c.dfailA, (size_t)CM);
    cudaMalloc((void**)&c.dfailB, (size_t)CN);
    cudaMalloc((void**)&c.dRef, (size_t)CM * CN * 8);
    cudaMalloc((void**)&c.dW, 4 * 8);
    cudaMalloc((void**)&c.dResA, (size_t)CM * 8);
    cudaMalloc((void**)&c.dResB, (size_t)CN * 8);
    if (g_opt) {
        /* packed half views of the same data (the layout a real caller provides): the
         * optimized kernels read these, and the claims then check the optimized path */
        std::vector<uint16_t> pa((size_t)CM * CK), pb((size_t)CK * CN);
        for (size_t i = 0; i < pa.size(); ++i) pa[i] = (uint16_t)c.hA[i];
        for (size_t i = 0; i < pb.size(); ++i) pb[i] = (uint16_t)c.hB[i];
        cudaMalloc((void**)&c.dA16, pa.size() * 2);
        cudaMalloc((void**)&c.dB16, pb.size() * 2);
        cudaMalloc((void**)&c.dOut16, (size_t)CM * CN * 2);
        cudaMemcpy(c.dA16, pa.data(), pa.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(c.dB16, pb.data(), pb.size() * 2, cudaMemcpyHostToDevice);
    }
    cudaMemcpy(c.dA, c.hA.data(), (size_t)CM * CK * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(c.dB, c.hB.data(), (size_t)CK * CN * 4, cudaMemcpyHostToDevice);
    /* C and bias for the pinned-epilogue case (also used with beta=0; harmless) */
    for (size_t i = 0; i < c.hC.size(); ++i) {
        double v = (double)rng_sign() * (1.0 + rnd01() * 512.0);
        c.hC[i] = T::rne(v);
    }
    for (int i = 0; i < CM; ++i) c.hBias[(size_t)i] = T::rne((double)rng_sign() * rnd01() * 4.0);
    cudaMemcpy(c.dC, c.hC.data(), (size_t)CM * CN * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(c.dBias, c.hBias.data(), (size_t)CM * 4, cudaMemcpyHostToDevice);
    /* kernel one-pass stats (OPT=1: from the fused stage-1 kernel, which also materializes
     * 2-seg slices — the claim-3.2 comparison below then checks the optimized statistic; the
     * EXACT statistic is what claim 3.2 pins, so this pass stays in exact mode even under
     * OPT_ROUND: run_cfg re-quantizes with the rounding scale when g_rq) */
    if (g_opt) {
        k_fused16<T, 256, 0><<<CM, 256, 2 * CK>>>(c.dA16, CK, 2, W_SEG2, c.dAmaxA, c.dLa, c.dokA,
                                                  c.dQA0, c.dQA1, c.dfailA, NULL);
        k_fused16<T, 256, 0><<<CN, 256, 2 * CK>>>(c.dB16, CK, 2, W_SEG2, c.dAmaxB, c.dLb, c.dokB,
                                                  c.dQB0, c.dQB1, c.dfailB, NULL);
    } else {
        k_stat<T><<<CM, 256>>>(c.dA, CK, c.dAmaxA, c.dLa, c.dokA);
        k_stat<T><<<CN, 256>>>(c.dB, CK, c.dAmaxB, c.dLb, c.dokB);
    }
    c.kAmaxA.resize(CM);
    c.kAmaxB.resize(CN);
    c.kLa.resize(CM);
    c.kLb.resize(CN);
    c.kokA.resize(CM);
    c.kokB.resize(CN);
    cudaMemcpy(c.kAmaxA.data(), c.dAmaxA, (size_t)CM * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(c.kAmaxB.data(), c.dAmaxB, (size_t)CN * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(c.kLa.data(), c.dLa, (size_t)CM * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(c.kLb.data(), c.dLb, (size_t)CN * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(c.kokA.data(), c.dokA, (size_t)CM, cudaMemcpyDeviceToHost);
    cudaMemcpy(c.kokB.data(), c.dokB, (size_t)CN, cudaMemcpyDeviceToHost);
    /* claim 3.2: kernel one-pass (amax, L, finite) must equal the numerical brute force */
    for (int i = 0; i < CM; ++i) {
        ++g_c32_checks;
        const BruteRow& br = c.bA[i];
        bool amax_ok = ((double)c.kAmaxA[i] == br.amax) || (!br.anynonzero && c.kAmaxA[i] == 0.0f);
        bool L_ok = (c.kLa[i] == br.L);
        bool ok_ok = ((c.kokA[i] != 0) == br.finite);
        if (!amax_ok || !L_ok || !ok_ok) {
            ++g_c32_mismatch;
            if (g_c32_mismatch <= 5)
                printf("      mismatch A row %d: kernel (amax=%.6g L=%d ok=%u) brute (amax=%.6g L=%d finite=%d)\n",
                       i, (double)c.kAmaxA[i], c.kLa[i], c.kokA[i], br.amax, br.L, (int)br.finite);
        }
    }
    for (int j = 0; j < CN; ++j) {
        ++g_c32_checks;
        const BruteRow& br = c.bB[j];
        if ((double)c.kAmaxB[j] != br.amax || c.kLb[j] != br.L || ((c.kokB[j] != 0) != br.finite))
            ++g_c32_mismatch;
    }
    /* fp64 reference from the ORIGINAL halves (GPU, pinned k-ascending order) */
    dim3 grid((CM + 255) / 256, CN);
    k_ref_f64<T><<<grid, 256>>>(c.dA, c.dB, c.dRef, CM, CN, CK);
    c.hRef.resize((size_t)CM * CN);
    cudaMemcpy(c.hRef.data(), c.dRef, (size_t)CM * CN * 8, cudaMemcpyDeviceToHost);
    /* window pass rates */
    int a1 = 0, a2 = 0, b1 = 0, b2 = 0, a2a = 0;
    for (int i = 0; i < CM; ++i) {
        if (pass_window(c.bA[i], W_SEG1, 1)) ++a1;
        if (pass_window(c.bA[i], W_SEG2, 2)) ++a2;
        int ca = convA_choose<T>(std::vector<unsigned>(c.hA.begin() + (size_t)i * CK,
                                                       c.hA.begin() + (size_t)(i + 1) * CK),
                                 c.bA[i], W_SEG2);
        if (ca != CONVA_FAIL && convA_split_ok<T>(std::vector<unsigned>(
                                                      c.hA.begin() + (size_t)i * CK,
                                                      c.hA.begin() + (size_t)(i + 1) * CK),
                                                  ca, W_SEG2)) {
            ++a2a;
        } else if (ca != CONVA_FAIL) {
            ++g_c32a_viol;
        }
        if (ca != CONVA_FAIL) ++g_c32a_served_rows;
    }
    for (int j = 0; j < CN; ++j) {
        if (pass_window(c.bB[j], W_SEG1, 1)) ++b1;
        if (pass_window(c.bB[j], W_SEG2, 2)) ++b2;
    }
    c.rates.a1 = (double)a1 / CM;
    c.rates.a2 = (double)a2 / CM;
    c.rates.b1 = (double)b1 / CN;
    c.rates.b2 = (double)b2 / CN;
    c.rates.a2convA = (double)a2a / CM;
}

template <class T>
static void sweep_free(SweepCtx<T>& c) {
    cudaFree(c.dA);
    cudaFree(c.dB);
    cudaFree(c.dOut);
    cudaFree(c.dC);
    cudaFree(c.dBias);
    cudaFree(c.dQA0);
    cudaFree(c.dQA1);
    cudaFree(c.dQB0);
    cudaFree(c.dQB1);
    for (int t = 0; t < 4; ++t) cudaFree(c.dG[t]);
    cudaFree(c.dAmaxA);
    cudaFree(c.dAmaxB);
    cudaFree(c.dLa);
    cudaFree(c.dLb);
    cudaFree(c.dokA);
    cudaFree(c.dokB);
    cudaFree(c.dfailA);
    cudaFree(c.dfailB);
    cudaFree(c.dRef);
    cudaFree(c.dW);
    cudaFree(c.dResA);
    cudaFree(c.dResB);
    cudaFree(c.dA16);
    cudaFree(c.dB16);
    cudaFree(c.dOut16);
}

/* Run one config in the ROUNDING mode (§3.7, OPT_ROUND=1). Both sides are quantized with RNE
 * at the window-filling scale — the window cannot refuse, so the decision runs on the
 * MEASURED per-row actual relative error r/amax vs the budget (budget = 0 serves only
 * residual-0 rows and reverts to the exact checks, bit-identical to the exact path). Every
 * served output element is checked against the bound built from the MEASURED residuals,
 *   |out - ref| <= sB*SB_j*rA_i + sA*SA_i*rB_j + 2*K*rA_i*rB_j  (+ sA*sB*K*2^14 if drop)
 * with SA_i/SB_j the per-row/col sums of |n| over the slices, plus half an output ulp for the
 * one output rounding. The kernel's scale, digits and residual are cross-checked against the
 * independent fp64 oracle (oracle_rq_digits), element for element. */
template <class T>
static CaseOut run_cfg_rq(const LtCtx& lt, SweepCtx<T>& c, int cfg, const char* tag) {
    CaseOut out;
    out.budget = g_budget;
    const int kA = CFG_KA[cfg], kB = CFG_KB[cfg];
    const bool drop = CFG_DROP[cfg];
    const bool exact_gate = (g_budget == 0.0);
    const int WA = (kA == 1) ? W_SEG1 : W_SEG2;
    const int WB = (kB == 1) ? W_SEG1 : W_SEG2;
    std::vector<unsigned char> failA, failB;
    quant_side(c, true, kA, WA, failA);
    quant_side(c, false, kB, WB, failB);
    /* the kernel's rounding scales (quant_side overwrote dLa/dLb; the host copies still hold
     * the exact-mode prepare values) */
    std::vector<int> La(CM), Lb(CN);
    cudaMemcpy(La.data(), c.dLa, (size_t)CM * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(Lb.data(), c.dLb, (size_t)CN * 4, cudaMemcpyDeviceToHost);
    /* accounting: scale == header function on the brute maxbits; residual == the oracle's max
     * over the row; row-relative error = res/amax; decision per budget */
    std::vector<unsigned char> okA(CM), okB(CN);
    std::vector<double> ea, eb;
    for (int i = 0; i < CM; ++i) {
        ++g_rq_rows;
        if (La[i] != T::rq_scale(c.bA[i].maxbits, WA)) ++g_rq_scale_mismatch;
        if (failA[i] && c.bA[i].finite) ++g_rq_window_refused; /* provably impossible: §3.7 */
        double rmax = 0.0;
        if (!failA[i]) {
            for (int l = 0; l < CK; ++l) {
                double v = T::f64(c.hA[(size_t)i * CK + l]);
                int q0, q1;
                double res;
                if (oracle_rq_digits(v, La[i], WA, &q0, &q1, &res) == 0 && res > rmax) rmax = res;
            }
            if (c.hResA[(size_t)i] != rmax) {
                ++g_rq_acct_mismatch;
                if (g_rq_acct_mismatch <= 5)
                    printf("      %s: A row %d residual mismatch: kernel %.17g oracle %.17g\n", tag, i,
                           c.hResA[(size_t)i], rmax);
            }
        }
        double rel = (c.kAmaxA[i] > 0.0f) ? rmax / (double)c.kAmaxA[i] : 0.0;
        ea.push_back(rel);
        okA[i] = (unsigned char)(!failA[i] && c.bA[i].finite &&
                                 (exact_gate ? rmax == 0.0 : rel <= g_budget));
    }
    for (int j = 0; j < CN; ++j) {
        ++g_rq_rows;
        if (Lb[j] != T::rq_scale(c.bB[j].maxbits, WB)) ++g_rq_scale_mismatch;
        if (failB[j] && c.bB[j].finite) ++g_rq_window_refused;
        double rmax = 0.0;
        if (!failB[j]) {
            for (int l = 0; l < CK; ++l) {
                double v = T::f64(c.hB[(size_t)j * CK + l]);
                int q0, q1;
                double res;
                if (oracle_rq_digits(v, Lb[j], WB, &q0, &q1, &res) == 0 && res > rmax) rmax = res;
            }
            if (c.hResB[(size_t)j] != rmax) {
                ++g_rq_acct_mismatch;
                if (g_rq_acct_mismatch <= 5)
                    printf("      %s: B col %d residual mismatch: kernel %.17g oracle %.17g\n", tag, j,
                           c.hResB[(size_t)j], rmax);
            }
        }
        double rel = (c.kAmaxB[j] > 0.0f) ? rmax / (double)c.kAmaxB[j] : 0.0;
        eb.push_back(rel);
        okB[j] = (unsigned char)(!failB[j] && c.bB[j].finite &&
                                 (exact_gate ? rmax == 0.0 : rel <= g_budget));
    }
    out.a_err_mean = 0;
    for (double v : ea) out.a_err_mean += v;
    out.a_err_mean /= (ea.size() ? (double)ea.size() : 1.0);
    out.a_err_p99 = p99_of(ea);
    out.a_err_max = ea.empty() ? 0.0 : *std::max_element(ea.begin(), ea.end());
    out.b_err_mean = 0;
    for (double v : eb) out.b_err_mean += v;
    out.b_err_mean /= (eb.size() ? (double)eb.size() : 1.0);
    out.b_err_p99 = p99_of(eb);
    out.b_err_max = eb.empty() ? 0.0 : *std::max_element(eb.begin(), eb.end());
    out.a_rows = (long long)ea.size();
    out.b_rows = (long long)eb.size();
    /* slice check against the independent rounding oracle, ALL rows (the kernel quantizes
     * every row; only kernel-refused rows are zeroed) */
    {
        std::vector<signed char> got((size_t)CM * CK), exp((size_t)CM * CK);
        for (int pass = 0; pass < 2; ++pass) {
            cudaMemcpy(got.data(), pass == 0 ? (void*)c.dQA0 : (void*)c.dQA1, (size_t)CM * CK,
                       cudaMemcpyDeviceToHost);
            for (int i = 0; i < CM; ++i) {
                if (failA[i]) {
                    memset(&exp[(size_t)i * CK], 0, (size_t)CK);
                    continue;
                }
                for (int l = 0; l < CK; ++l) {
                    double v = T::f64(c.hA[(size_t)i * CK + l]);
                    int q0, q1;
                    double res;
                    if (oracle_rq_digits(v, La[i], WA, &q0, &q1, &res) != 0) { q0 = 0; q1 = 0; }
                    exp[(size_t)i * CK + l] = (signed char)(pass == 0 ? q0 : q1);
                }
            }
            if (memcmp(got.data(), exp.data(), (size_t)CM * CK) != 0) ++g_rq_slice_mismatch;
        }
        got.resize((size_t)CK * CN);
        exp.resize((size_t)CK * CN);
        for (int pass = 0; pass < 2; ++pass) {
            cudaMemcpy(got.data(), pass == 0 ? (void*)c.dQB0 : (void*)c.dQB1, (size_t)CK * CN,
                       cudaMemcpyDeviceToHost);
            for (int j = 0; j < CN; ++j) {
                if (failB[j]) {
                    memset(&exp[(size_t)j * CK], 0, (size_t)CK);
                    continue;
                }
                for (int l = 0; l < CK; ++l) {
                    double v = T::f64(c.hB[(size_t)j * CK + l]);
                    int q0, q1;
                    double res;
                    if (oracle_rq_digits(v, Lb[j], WB, &q0, &q1, &res) != 0) { q0 = 0; q1 = 0; }
                    exp[(size_t)j * CK + l] = (signed char)(pass == 0 ? q0 : q1);
                }
            }
            if (memcmp(got.data(), exp.data(), (size_t)CK * CN) != 0) ++g_rq_slice_mismatch;
        }
        if (g_rq_slice_mismatch)
            CHECK(0, "%s: rounding slices disagree with the fp64 oracle (%lld byte diffs so far)",
                  tag, g_rq_slice_mismatch);
    }
    /* IGEMMs: term (p,q) -> buffer t, weight 256^(p+q) (identical to the exact path) */
    const signed char* qAbuf[2] = {c.dQA0, c.dQA1};
    const signed char* qBbuf[2] = {c.dQB0, c.dQB1};
    int hwsh[4] = {0, 0, 0, 0};
    int ng = 0;
    for (int p = 0; p < kA; ++p)
        for (int q = 0; q < kB; ++q) {
            if (drop && p == 0 && q == 0) continue;
            hwsh[ng] = 8 * (p + q);
            const char* reason = "ok";
            cublasStatus_t s = lt_igemm(lt, CM, CN, CK, qAbuf[p], qBbuf[q], c.dG[ng], &reason);
            if (s != CUBLAS_STATUS_SUCCESS) {
                printf("      note: Lt refused IGEMM %dx%dx%d term(%d,%d): %s (%d)\n", CM, CN, CK, p, q,
                       reason, (int)s);
                out.verdict = "LT-REFUSED";
                out.served_n = 0;
                return out;
            }
            ++ng;
        }
    /* negative control: the corrupted weight doubles the main term (the bound must catch it) */
    if (g_negative && kA == 1 && kB == 2) hwsh[0] = 1;
    unsigned char *dokA2 = NULL, *dokB2 = NULL;
    cudaMalloc((void**)&dokA2, (size_t)CM);
    cudaMalloc((void**)&dokB2, (size_t)CN);
    cudaMemcpy(dokA2, okA.data(), (size_t)CM, cudaMemcpyHostToDevice);
    cudaMemcpy(dokB2, okB.data(), (size_t)CN, cudaMemcpyHostToDevice);
    /* gather: the fast integer epilogue (alpha = 1, beta = 0, no bias — the perf path) */
    c.hOut.assign((size_t)CM * CN, 0);
    {
        int aexp = 0;
        cudaMemset(c.dOut16, 0, (size_t)CM * CN * 2);
        combine_int_launch<T>(c.dG[0], c.dG[1], c.dG[2], c.dG[3], hwsh, ng, CM, CN, c.dLa, c.dLb,
                              aexp, 0, dokA2, dokB2, c.dOut16);
        std::vector<uint16_t> h16((size_t)CM * CN);
        cudaMemcpy(h16.data(), c.dOut16, (size_t)CM * CN * 2, cudaMemcpyDeviceToHost);
        for (size_t i2 = 0; i2 < c.hOut.size(); ++i2) c.hOut[i2] = (unsigned)h16[i2];
    }
    cudaFree(dokA2);
    cudaFree(dokB2);
    /* IGEMM outputs (the budget-0 dot-equality check reads them; drop's empirical bound too) */
    std::vector<std::vector<int>> hG(ng);
    for (int t = 0; t < ng; ++t) {
        hG[t].resize((size_t)CM * CN);
        cudaMemcpy(hG[t].data(), c.dG[t], (size_t)CM * CN * 4, cudaMemcpyDeviceToHost);
    }
    /* per-row/col digit-magnitude sums SA_i, SB_j from the slices (bound inputs) */
    std::vector<signed char> qa((size_t)CM * CK), qa1((size_t)CM * CK), qb((size_t)CK * CN),
        qb1((size_t)CK * CN);
    cudaMemcpy(qa.data(), c.dQA0, (size_t)CM * CK, cudaMemcpyDeviceToHost);
    cudaMemcpy(qa1.data(), c.dQA1, (size_t)CM * CK, cudaMemcpyDeviceToHost);
    cudaMemcpy(qb.data(), c.dQB0, (size_t)CK * CN, cudaMemcpyDeviceToHost);
    cudaMemcpy(qb1.data(), c.dQB1, (size_t)CK * CN, cudaMemcpyDeviceToHost);
    std::vector<long long> SA(CM), SB(CN);
    for (int i = 0; i < CM; ++i) {
        long long s = 0;
        for (int l = 0; l < CK; ++l) {
            long long n = (long long)qa[(size_t)i * CK + l] + 256ll * qa1[(size_t)i * CK + l];
            s += (n < 0 ? -n : n);
        }
        SA[i] = s;
    }
    for (int j = 0; j < CN; ++j) {
        long long s = 0;
        for (int l = 0; l < CK; ++l) {
            long long n = (long long)qb[(size_t)j * CK + l] + 256ll * qb1[(size_t)j * CK + l];
            s += (n < 0 ? -n : n);
        }
        SB[j] = s;
    }
    /* host checks over served elements. The comparison base is the EXACT PATH'S OUTPUT
     * (want = the pinned epilogue on the fp64 reference): the amendment's user-visible claim
     * is that the rounding path differs from it by at most the measured quantization bound.
     * inf is clamped to the overflow threshold (rne overflows at 65520 for fp16, 2^128 for
     * bf16): f64 of an inf pattern is not an output value, and a finite<->inf difference at
     * the boundary is bounded by the threshold distance (<= 1 ulp of the clamped value). */
    long long served = 0, bitm = 0, dotm = 0, bviol = 0;
    double sum_abs = 0, max_abs = 0, max_rel = 0, ratio_max = 0;
    for (int j = 0; j < CN; ++j)
        for (int i = 0; i < CM; ++i) {
            if (!okA[i] || !okB[j]) continue;
            ++served;
            long long idx = (long long)j * CM + i;
            double ref = c.hRef[(size_t)idx];
            unsigned got = c.hOut[(size_t)idx];
            unsigned want = T::rne(ref);
            bool gotinf = T::IS_F16 ? ((got & 0x7c00u) == 0x7c00u) : ((got & 0x7f80u) == 0x7f80u);
            bool wantinf = T::IS_F16 ? ((want & 0x7c00u) == 0x7c00u) : ((want & 0x7f80u) == 0x7f80u);
            double thresh = T::IS_F16 ? 65520.0 : ldexp(1.0, 128);
            double clampg = gotinf ? ((got & 0x8000u) ? -thresh : thresh) : T::f64(got);
            double clampw = wantinf ? ((want & 0x8000u) ? -thresh : thresh) : T::f64(want);
            double av = fabs(clampg - clampw); /* the output error vs the exact path's output */
            sum_abs += av;
            if (av > max_abs) max_abs = av;
            double denom = fabs(clampw);
            if (denom > 0 && av / denom > max_rel) max_rel = av / denom;
            if (exact_gate && !drop) {
                /* budget = 0: only residual-0 rows serve; the output must be bit-identical to
                 * the exact path's (the pinned epilogue on the fp64 reference). The drop
                 * config keeps its bound check below (it drops a term BY DESIGN, so a
                 * dot-equality check against the full reference would be meaningless). */
                long long dsum = 0;
                int term = 0;
                for (int p = 0; p < kA; ++p)
                    for (int q = 0; q < kB; ++q) {
                        if (drop && p == 0 && q == 0) continue;
                        dsum += (long long)ldexp(1.0, 8 * (p + q)) * (long long)hG[term][(size_t)idx];
                        ++term;
                    }
                DblU a, b;
                a.d = ldexp(1.0, La[i] + Lb[j]) * (double)dsum;
                b.d = ref;
                if (a.u != b.u) ++dotm;
                if (want != got) ++bitm;
            } else if (exact_gate && drop) {
                /* budget = 0, drop: measured residuals are 0, so the bound reduces to the
                 * exact mode's K*sA*sB*2^14 dropped-term check */
                double bound = ldexp(1.0, La[i] + Lb[j]) * (double)CK * DGT_BOUND +
                               2.0 * T::ulp_at(fabs(clampw));
                ++g_rq_bound_checked;
                ++g_rq_drop2_checked;
                if (av > bound) {
                    ++bviol;
                    ++g_rq_bound_viol;
                    ++g_rq_drop2_viol;
                }
                if (bound > 0 && av / bound > ratio_max) ratio_max = av / bound;
                if (av / bound > g_rq_drop2_ratio_max) g_rq_drop2_ratio_max = av / bound;
            } else {
                /* the measured-residual bound (§3.7): sB*SB*rA + sA*SA*rB + 2K*rA*rB
                 * (+ sA*sB*K*2^14 for the dropped term). |got - want| <= |got - pre| +
                 * |pre - ref| + |ref - want| <= bound + one rounding each way: 2 ulps of the
                 * clamped want (its ulp also covers the overflow boundary). */
                double sA = ldexp(1.0, La[i]), sB = ldexp(1.0, Lb[j]);
                double rA = c.hResA[(size_t)i], rB = c.hResB[(size_t)j];
                double bound = sB * (double)SB[j] * rA + sA * (double)SA[i] * rB +
                               2.0 * (double)CK * rA * rB;
                if (drop) bound += sA * sB * (double)CK * DGT_BOUND;
                bound += 2.0 * T::ulp_at(fabs(clampw));
                ++g_rq_bound_checked;
                if (av > bound) {
                    ++bviol;
                    ++g_rq_bound_viol;
                    if (bviol <= 5)
                        printf("      %s: BOUND VIOLATION at (%d,%d): err %.6g > bound %.6g "
                               "(gotinf %d wantinf %d)\n",
                               tag, i, j, av, bound, (int)gotinf, (int)wantinf);
                }
                if (bound > 0 && av / bound > ratio_max) ratio_max = av / bound;
            }
        }
    out.served_n = served;
    out.served_frac = (double)served / ((double)CM * CN);
    out.bit_mismatch = bitm;
    out.dot_mismatch = dotm;
    out.max_abs = max_abs;
    out.mean_abs = served ? sum_abs / served : 0;
    out.max_rel = max_rel;
    out.bound_viol = bviol;
    out.bound_ratio_max = ratio_max;
    if (served == 0) {
        out.verdict = "REFUSED";
    } else if (exact_gate) {
        out.verdict = (bitm == 0 && dotm == 0) ? "EXACT" : "MISMATCH";
    } else {
        out.verdict = (bviol == 0) ? "BOUNDED" : "OVER-BOUND";
    }
    /* claim counters */
    if (served > 0) {
        if (exact_gate) {
            g_c34_checked += served;
            g_c34_bit_mismatch += bitm;
            g_c34_dot_mismatch += dotm;
        } else {
            if (ratio_max > g_rq_ratio_max) g_rq_ratio_max = ratio_max;
            if (drop) {
                g_rq_drop2_checked += served;
                g_rq_drop2_viol += bviol;
                if (ratio_max > g_rq_drop2_ratio_max) g_rq_drop2_ratio_max = ratio_max;
            }
        }
    }
    return out;
}

/* Run one config of a sweep. eps != default exercises the pinned epilogue (alpha, beta, bias).
 * OPT_ROUND=1 routes to run_cfg_rq (the rounding mode keeps the plain epilogue: alpha = 1,
 * beta = 0, no bias — the perf path whose bound is stated in §3.7). */
template <class T>
static CaseOut run_cfg(const LtCtx& lt, SweepCtx<T>& c, int cfg, const char* tag, double alpha = 1.0,
                       double beta = 0.0, bool use_bias = false, bool check_slices = true) {
    if (g_rq) return run_cfg_rq(lt, c, cfg, tag);
    CaseOut out;
    const int kA = CFG_KA[cfg], kB = CFG_KB[cfg];
    const bool drop = CFG_DROP[cfg];
    const int WA = (kA == 1) ? W_SEG1 : W_SEG2;
    const int WB = (kB == 1) ? W_SEG1 : W_SEG2;
    std::vector<unsigned char> failA, failB;
    quant_side(c, true, kA, WA, failA);
    quant_side(c, false, kB, WB, failB);
    /* served = brute window pass AND kernel saw no violation (the two are checked to agree) */
    std::vector<unsigned char> okA(CM), okB(CN);
    for (int i = 0; i < CM; ++i)
        okA[i] = (unsigned char)(pass_window(c.bA[i], WA, kA) && !failA[i] && c.bA[i].finite);
    for (int j = 0; j < CN; ++j)
        okB[j] = (unsigned char)(pass_window(c.bB[j], WB, kB) && !failB[j] && c.bB[j].finite);
    /* slice bitwise check: kernel digits vs host expected digits (served rows/cols only) */
    if (check_slices) {
        std::vector<signed char> got((size_t)CM * CK), exp((size_t)CM * CK);
        const int* kl = c.kLa.data();
        for (int pass = 0; pass < 2; ++pass) {
            /* pass 0: A q0, pass 1: A q1 */
            cudaMemcpy(got.data(), pass == 0 ? (void*)c.dQA0 : (void*)c.dQA1, (size_t)CM * CK,
                       cudaMemcpyDeviceToHost);
            for (int i = 0; i < CM; ++i) {
                if (!okA[i]) {
                    /* refused row: the kernel zeroes it whole */
                    memset(&exp[(size_t)i * CK], 0, (size_t)CK);
                    continue;
                }
                for (int l = 0; l < CK; ++l) {
                    double v = T::f64(c.hA[(size_t)i * CK + l]);
                    int q0, q1;
                    expected_digits(v, kl[i], WA, &q0, &q1);
                    exp[(size_t)i * CK + l] = (signed char)(pass == 0 ? q0 : q1);
                }
            }
            if (memcmp(got.data(), exp.data(), (size_t)CM * CK) != 0) {
                for (size_t i2 = 0; i2 < got.size(); ++i2)
                    if (got[i2] != exp[i2]) {
                        CHECK(0, "%s: A q%d slice mismatch at %zu: got %d expected %d", tag, pass, i2,
                              (int)got[i2], (int)exp[i2]);
                        break;
                    }
            }
        }
        got.resize((size_t)CK * CN);
        exp.resize((size_t)CK * CN);
        for (int pass = 0; pass < 2; ++pass) {
            cudaMemcpy(got.data(), pass == 0 ? (void*)c.dQB0 : (void*)c.dQB1, (size_t)CK * CN,
                       cudaMemcpyDeviceToHost);
            for (int j = 0; j < CN; ++j) {
                if (!okB[j]) {
                    memset(&exp[(size_t)j * CK], 0, (size_t)CK);
                    continue;
                }
                for (int l = 0; l < CK; ++l) {
                    double v = T::f64(c.hB[(size_t)j * CK + l]);
                    int q0, q1;
                    expected_digits(v, c.kLb[j], WB, &q0, &q1);
                    exp[(size_t)j * CK + l] = (signed char)(pass == 0 ? q0 : q1);
                }
            }
            if (memcmp(got.data(), exp.data(), (size_t)CK * CN) != 0) {
                for (size_t i2 = 0; i2 < got.size(); ++i2)
                    if (got[i2] != exp[i2]) {
                        int jj = (int)(i2 / CK), ll = (int)(i2 % CK);
                        unsigned bits = c.hB[(size_t)jj * CK + ll];
                        CHECK(0, "%s: B q%d slice mismatch at j=%d l=%d: got %d expected %d "
                                 "(bits %04x v=%.17g kernelL=%d bruteL=%d bruteFinite=%d)",
                              tag, pass, jj, ll, (int)got[i2], (int)exp[i2], bits, T::f64(bits),
                              c.kLb[jj], c.bB[jj].L, (int)c.bB[jj].finite);
                        break;
                    }
            }
        }
    }
    /* IGEMMs: term (p,q) -> buffer t, weight 256^(p+q) */
    const signed char* qAbuf[2] = {c.dQA0, c.dQA1};
    const signed char* qBbuf[2] = {c.dQB0, c.dQB1};
    double hw[4] = {0, 0, 0, 0};
    int hwsh[4] = {0, 0, 0, 0};
    int ng = 0;
    for (int p = 0; p < kA; ++p)
        for (int q = 0; q < kB; ++q) {
            if (drop && p == 0 && q == 0) continue;
            hw[ng] = ldexp(1.0, 8 * (p + q));
            hwsh[ng] = 8 * (p + q);
            const char* reason = "ok";
            cublasStatus_t s = lt_igemm(lt, CM, CN, CK, qAbuf[p], qBbuf[q], c.dG[ng], &reason);
            if (s != CUBLAS_STATUS_SUCCESS) {
                printf("      note: Lt refused IGEMM %dx%dx%d term(%d,%d): %s (%d)\n", CM, CN, CK, p, q,
                       reason, (int)s);
                out.verdict = "LT-REFUSED";
                out.served_n = 0;
                return out;
            }
            ++ng;
        }
    /* negative control: for int-valued data the high digits are all zero, so the cross term is
     * identically zero and corrupting its weight would be invisible; corrupt the weight of the
     * main term instead (D_int counted twice) */
    if (g_negative && kA == 1 && kB == 2) {
        hw[0] = 2.0;
        hwsh[0] = 1; /* the optimized combine's shift form of the same corruption */
    }
    cudaMemcpy(c.dW, hw, 4 * 8, cudaMemcpyHostToDevice);
    /* the served mask lives in host vectors: stage device copies for the epilogue kernel */
    unsigned char *dokA2 = NULL, *dokB2 = NULL;
    cudaMalloc((void**)&dokA2, (size_t)CM);
    cudaMalloc((void**)&dokB2, (size_t)CN);
    cudaMemcpy(dokA2, okA.data(), (size_t)CM, cudaMemcpyHostToDevice);
    cudaMemcpy(dokB2, okB.data(), (size_t)CN, cudaMemcpyHostToDevice);
    /* gather */
    c.hOut.resize((size_t)CM * CN);
    if (g_opt) {
        /* stage-1 epilogue: fast integer form when alpha is a power of two and beta/bias are
         * off, otherwise the pinned fp64 order with 2-D indexing; packed 16-bit output that
         * is expanded into the u32 vector the checker reads */
        int aexp = 0;
        bool fast = (beta == 0.0 && !use_bias && alpha_pow2(alpha, &aexp));
        cudaMemset(c.dOut16, 0, (size_t)CM * CN * 2);
        dim3 cgrid((CM + 255) / 256, CN);
        if (fast) {
            combine_int_launch<T>(c.dG[0], c.dG[1], c.dG[2], c.dG[3], hwsh, ng, CM, CN, c.dLa,
                                  c.dLb, aexp, d_signbit(alpha), dokA2, dokB2, c.dOut16);
            (void)cgrid;
        } else {
            cudaMemcpy(c.dW, hw, ng * 8, cudaMemcpyHostToDevice);
            k_combine_f64<T><<<cgrid, 256>>>(c.dG[0], c.dG[1], c.dG[2], c.dG[3], c.dW, ng, CM,
                                             c.dLa, c.dLb, alpha, beta,
                                             (beta != 0.0) ? c.dC : NULL,
                                             use_bias ? c.dBias : NULL, dokA2, dokB2, c.dOut16);
        }
        std::vector<uint16_t> h16((size_t)CM * CN);
        cudaMemcpy(h16.data(), c.dOut16, (size_t)CM * CN * 2, cudaMemcpyDeviceToHost);
        for (size_t i2 = 0; i2 < c.hOut.size(); ++i2) c.hOut[i2] = (unsigned)h16[i2];
    } else {
        cudaMemset(c.dOut, 0, (size_t)CM * CN * 4);
        k_combine<T><<<(int)(((long long)CM * CN + 255) / 256), 256>>>(
            c.dG[0], c.dG[1], c.dG[2], c.dG[3], c.dW, ng, (long long)CM * CN, CM, c.dLa, c.dLb,
            alpha, beta, (beta != 0.0) ? c.dC : NULL, use_bias ? c.dBias : NULL, c.dOut, dokA2,
            dokB2);
        cudaMemcpy(c.hOut.data(), c.dOut, (size_t)CM * CN * 4, cudaMemcpyDeviceToHost);
    }
    cudaFree(dokA2);
    cudaFree(dokB2);
    std::vector<std::vector<int>> hG(ng);
    for (int t = 0; t < ng; ++t) {
        hG[t].resize((size_t)CM * CN);
        cudaMemcpy(hG[t].data(), c.dG[t], (size_t)CM * CN * 4, cudaMemcpyDeviceToHost);
    }
    /* host checks over served elements */
    long long served = 0, bitm = 0, dotm = 0, bviol = 0;
    double sum_abs = 0, max_abs = 0, max_rel = 0, ratio_max = 0;
    std::vector<double> relhi, rello;
    for (int j = 0; j < CN; ++j)
        for (int i = 0; i < CM; ++i) {
            if (!okA[i] || !okB[j]) continue;
            ++served;
            long long idx = (long long)j * CM + i;
            /* dot-equality: 2^(La+Lb) * D_int must be the fp64 dot of the originals, bitwise */
            long long dsum = 0;
            int term = 0;
            for (int p = 0; p < kA; ++p)
                for (int q = 0; q < kB; ++q) {
                    if (drop && p == 0 && q == 0) continue;
                    dsum += (long long)ldexp(1.0, 8 * (p + q)) * (long long)hG[term][(size_t)idx];
                    ++term;
                }
            double sc = ldexp(1.0, c.kLa[i] + c.kLb[j]);
            double sd = sc * (double)dsum;
            double ref = c.hRef[(size_t)idx];
            if (drop) {
                double delta = fabs(ref - sd);
                double bound = (double)CK * sc * DGT_BOUND;
                if (delta > bound) ++bviol;
                if (bound > 0 && delta / bound > ratio_max) ratio_max = delta / bound;
                if (ref != 0.0) {
                    double rel = delta / fabs(ref);
                    if (sc * 1.0 >= 128.0 || true) {} /* gate split below uses n_max */
                    double nmax_a = c.bA[i].amax * ldexp(1.0, -(double)c.kLa[i]);
                    if (nmax_a >= 128.0) relhi.push_back(rel); else rello.push_back(rel);
                }
            } else {
                DblU a, b;
                a.d = sd;
                b.d = ref;
                if (a.u != b.u) ++dotm;
            }
            /* pinned epilogue on host, one rounding */
            double v = alpha * ref;
            if (beta != 0.0) v += beta * T::f64(c.hC[(size_t)idx]);
            if (use_bias) v += T::f64(c.hBias[(size_t)i]);
            unsigned want = T::rne(v);
            unsigned got = c.hOut[(size_t)idx];
            if (want != got) {
                ++bitm;
                if (bitm <= 3 && !drop) /* for 2x2-drop a difference IS the expected result */
                    printf("      %s: bit mismatch at (%d,%d): want %04x got %04x (v=%.17g)\n", tag, i, j,
                           want, got, v);
            }
            double av = fabs((double)T::f64(got) - (double)T::f64(want));
            sum_abs += av;
            if (av > max_abs) max_abs = av;
            double denom = fabs((double)T::f64(want));
            if (denom > 0 && av / denom > max_rel) max_rel = av / denom;
        }
    out.served_n = served;
    out.served_frac = (double)served / ((double)CM * CN);
    out.bit_mismatch = bitm;
    out.dot_mismatch = dotm;
    out.max_abs = max_abs;
    out.mean_abs = served ? sum_abs / served : 0;
    out.max_rel = max_rel;
    out.bound_viol = bviol;
    out.bound_ratio_max = ratio_max;
    out.relhi_median = median_of(relhi);
    out.rello_median = median_of(rello);
    out.relhi_n = (int)relhi.size();
    out.rello_n = (int)rello.size();
    if (served == 0) {
        out.verdict = "REFUSED";
    } else if (drop) {
        out.verdict = (bviol == 0) ? "BOUNDED" : "OVER-BOUND";
    } else {
        out.verdict = (bitm == 0 && dotm == 0) ? "EXACT" : "MISMATCH";
    }
    /* claim counters (only when actually served; drop is measured against its bound, not exactness) */
    if (served > 0) {
        if (!drop) {
            g_c34_checked += served;
            g_c34_bit_mismatch += bitm;
            g_c34_dot_mismatch += dotm;
        } else {
            g_c35_checked += served;
            g_c35_bound_viol += bviol;
            if (ratio_max > g_c35_ratio_max) g_c35_ratio_max = ratio_max;
        }
    }
    return out;
}

template <class T>
static void run_sweep(int dist, const LtCtx& lt) {
    SweepCtx<T> c;
    c.hC.resize((size_t)CM * CN);
    c.hBias.resize(CM);
    sweep_prepare(c, dist);
    printf("\n-- %s / %s: window pass rates  A-rows 1seg=%.3f 2seg=%.3f (convA %.3f)  B-cols 1seg=%.3f "
           "2seg=%.3f --\n",
           dist_name(dist), T::name(), c.rates.a1, c.rates.a2, c.rates.a2convA, c.rates.b1, c.rates.b2);
    if (g_rq)
        printf("-- rounding mode (§3.7): budget = %g per-row actual relative error; rq-err columns "
               "are mean/p99/max of the MEASURED r/amax over all rows, served%% applies the "
               "budget --\n",
               g_budget);
    for (int cfg = 0; cfg < C_COUNT; ++cfg) {
        CaseOut o = run_cfg(lt, c, cfg, dist_name(dist));
        RowRec r;
        r.dist = dist_name(dist);
        r.dtype = T::name();
        r.cfg = cfg_name(cfg);
        r.verdict = o.verdict;
        r.a1 = c.rates.a1;
        r.a2 = c.rates.a2;
        r.b1 = c.rates.b1;
        r.b2 = c.rates.b2;
        r.a2convA = c.rates.a2convA;
        r.served_frac = o.served_frac;
        r.served_n = o.served_n;
        r.bit_mismatch = o.bit_mismatch;
        r.dot_mismatch = o.dot_mismatch;
        r.max_abs = o.max_abs;
        r.mean_abs = o.mean_abs;
        r.max_rel = o.max_rel;
        r.bound_ratio_max = o.bound_ratio_max;
        r.bound_viol = o.bound_viol;
        r.relhi_median = o.relhi_median;
        r.rello_median = o.rello_median;
        r.relhi_n = o.relhi_n;
        r.rello_n = o.rello_n;
        r.a_err_mean = o.a_err_mean;
        r.a_err_p99 = o.a_err_p99;
        r.a_err_max = o.a_err_max;
        r.b_err_mean = o.b_err_mean;
        r.b_err_p99 = o.b_err_p99;
        r.b_err_max = o.b_err_max;
        r.a_rows = o.a_rows;
        r.b_rows = o.b_rows;
        r.budget = o.budget;
        g_rows.push_back(r);
        printf("   %-9s served %6.2f%% (%5lld)  %-11s", cfg_name(cfg), 100.0 * o.served_frac, o.served_n,
               o.verdict);
        if (o.served_n > 0)
            printf(" max_abs=%.3g mean_abs=%.3g max_rel=%.3g bits!=%lld dots!=%lld", o.max_abs,
                   o.mean_abs, o.max_rel, o.bit_mismatch, o.dot_mismatch);
        if (cfg == C_2x2DROP && o.served_n > 0)
            printf("  bound_ratio_max=%.4g viol=%lld rel|n>=128=%.3g(n=%d) rel|n<128=%.3g(n=%d)",
                   o.bound_ratio_max, o.bound_viol, o.relhi_median, o.relhi_n, o.rello_median,
                   o.rello_n);
        if (g_rq)
            printf("  rq-err A %.3g/%.3g/%.3g  B %.3g/%.3g/%.3g (mean/p99/max of r/amax, n=%lld/%lld)",
                   o.a_err_mean, o.a_err_p99, o.a_err_max, o.b_err_mean, o.b_err_p99, o.b_err_max,
                   o.a_rows, o.b_rows);
        printf("\n");
    }
    /* pinned epilogue exercise: alpha, beta, bias on the exact configs (exact mode only: the
     * rounding mode's §3.7 bound is stated for the plain perf epilogue) */
    if (dist == D_INT_SMALL && !g_rq) {
        for (int cfg = 0; cfg < C_COUNT; ++cfg) {
            if (CFG_DROP[cfg]) continue;
            CaseOut o = run_cfg(lt, c, cfg, "epilogue", 0.5, 1.0, true);
            RowRec r;
            r.dist = "epi(a=.5,b=1,bias)";
            r.dtype = T::name();
            r.cfg = cfg_name(cfg);
            r.verdict = o.verdict;
            r.a1 = c.rates.a1;
            r.a2 = c.rates.a2;
            r.b1 = c.rates.b1;
            r.b2 = c.rates.b2;
            r.a2convA = c.rates.a2convA;
            r.served_frac = o.served_frac;
            r.served_n = o.served_n;
            r.bit_mismatch = o.bit_mismatch;
            r.dot_mismatch = o.dot_mismatch;
            g_rows.push_back(r);
            printf("   epi%-6s a=.5 b=1 bias  served %6.2f%%  %-11s bits!=%lld dots!=%lld\n",
                   cfg_name(cfg), 100.0 * o.served_frac, o.verdict, o.bit_mismatch, o.dot_mismatch);
        }
    }
    sweep_free(c);
}

/* ------------------------------ self-tests (the harness canary) ------------------------------ */

template <class T>
static void selftest_converter(void) {
    /* (1) fixed point: every finite representable value converts to itself */
    long long bad = 0, n = 0;
    for (unsigned b = 0; b < 0x8000u; ++b) {
        if (!T::finite(b)) continue;
        double v = T::f64(b);
        ++n;
        if (T::rne(v) != b) {
            if (bad < 5) printf("      %s fixed-point failure at %04x (v=%.17g -> %04x)\n", T::name(), b, v, T::rne(v));
            ++bad;
        }
    }
    /* (2) every exact midpoint of two adjacent values rounds to the even one (exhaustive) */
    long long badm = 0, nm = 0;
    for (unsigned b = 0; b < 0x7fffu; ++b) {
        unsigned nb = b + 1;
        if (!T::finite(b) || !T::finite(nb)) continue;
        double v1 = T::f64(b), v2 = T::f64(nb);
        if (v1 < 0) continue; /* positives only: adjacent pairs across zero are trivial */
        double mid = (v1 + v2) * 0.5; /* exact: adjacent halves differ by one quantum */
        unsigned got = T::rne(mid);
        /* ties go to the even significand (adjacent values are consecutive on that grid) */
        unsigned want = (T::sig(b) & 1ll) ? nb : b;
        ++nm;
        if (got != want) {
            if (badm < 5)
                printf("      %s midpoint failure between %04x and %04x (mid=%.17g): got %04x want %04x\n",
                       T::name(), b, nb, mid, got, want);
            ++badm;
        }
    }
    /* (3) nearest-property on random doubles: rne(v) closer than either neighbor; ties to even */
    long long badr = 0;
    const int NR = 200000;
    for (int i = 0; i < NR; ++i) {
        double v = (double)rng_sign() * ldexp(rnd01(), (int)(rng() % 30ull) - 15);
        unsigned u = T::rne(v);
        double vu = T::f64(u);
        unsigned dn = u - 1, up = u + 1;
        double vdn = T::finite(dn) ? T::f64(dn) : vu;
        double vup = T::finite(up) ? T::f64(up) : vu;
        double du = fabs(v - vu), dd = fabs(v - vdn), dpp = fabs(v - vup);
        bool ok = (du <= dd) && (du <= dpp);
        if (du == dd && du == dpp) { /* three-way tie impossible: adjacent values */
            ok = true;
        } else if (du == dd) {
            ok = ok && ((T::sig(u) & 1ll) == 0 || T::sig(dn) == T::sig(u));
        } else if (du == dpp) {
            ok = ok && ((T::sig(u) & 1ll) == 0 || T::sig(up) == T::sig(u));
        }
        if (!ok && badr < 5)
            printf("      %s nearest-property failure v=%.17g: got %04x (%.17g)\n", T::name(), v, u, vu);
        if (!ok) ++badr;
    }
    printf("selftest %-5s converter: fixed point %lld/%lld, midpoints %lld/%lld bad, nearest %lld/%d bad\n",
           T::name(), (n - bad), n, badm, nm, badr, NR);
    CHECK(bad == 0, "%s converter fixed-point: %lld bad", T::name(), bad);
    CHECK(badm == 0, "%s converter midpoints: %lld bad", T::name(), badm);
    CHECK(badr == 0, "%s converter nearest-property: %lld bad", T::name(), badr);
}

/* CPU double dot, k ascending, plain mul+add (host built with -ffp-contract=off) */
template <class T>
static double cpu_dot(const std::vector<unsigned>& A, const std::vector<unsigned>& B, int i, int j, int k) {
    double acc = 0.0;
    for (int l = 0; l < k; ++l) acc += T::f64(A[(size_t)i * k + l]) * T::f64(B[(size_t)j * k + l]);
    return acc;
}

static const int ST_M = 24, ST_K = 48, ST_N = 16;

template <class T>
static void selftest_ref(void) {
    std::vector<unsigned> hA((size_t)ST_M * ST_K), hB((size_t)ST_K * ST_N);
    std::vector<double> hOut((size_t)ST_M * ST_N);
    std::vector<unsigned> row((size_t)ST_K);
    for (int i = 0; i < ST_M; ++i) {
        gen_row<T>(D_RAND_S3, ST_K, row);
        memcpy(&hA[(size_t)i * ST_K], row.data(), (size_t)ST_K * 4);
    }
    for (int j = 0; j < ST_N; ++j) {
        gen_row<T>(D_RAND_S3, ST_K, row);
        memcpy(&hB[(size_t)j * ST_K], row.data(), (size_t)ST_K * 4);
    }
    unsigned *dA, *dB;
    double* dO;
    cudaMalloc((void**)&dA, hA.size() * 4);
    cudaMalloc((void**)&dB, hB.size() * 4);
    cudaMalloc((void**)&dO, (size_t)ST_M * ST_N * 8);
    cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice);
    dim3 grid((ST_M + 255) / 256, ST_N);
    k_ref_f64<T><<<grid, 256>>>(dA, dB, dO, ST_M, ST_N, ST_K);
    cudaMemcpy(hOut.data(), dO, (size_t)ST_M * ST_N * 8, cudaMemcpyDeviceToHost);
    long long bad = 0;
    for (int j = 0; j < ST_N; ++j)
        for (int i = 0; i < ST_M; ++i) {
            double want = cpu_dot<T>(hA, hB, i, j, ST_K);
            DblU a, b;
            a.d = want;
            b.d = hOut[(size_t)j * ST_M + i];
            if (a.u != b.u) {
                if (bad < 3)
                    printf("      %s ref mismatch (%d,%d): cpu %.17g gpu %.17g\n", T::name(), i, j, want,
                           b.d);
                ++bad;
            }
        }
    printf("selftest %-5s fp64 reference vs CPU double dot: %lld of %d differ\n", T::name(), bad,
           ST_M * ST_N);
    CHECK(bad == 0, "%s fp64 reference differs from CPU double dot", T::name());
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dO);
}

/* hand-pinned row: {1, 2, 0.5, 384, 0} -> L = -1, amax = 384; digits pinned element-wise */
static void selftest_handrow(const LtCtx& lt) {
    const int LEN = 5;
    std::vector<unsigned> h(LEN);
    const double vals[LEN] = {1.0, 2.0, 0.5, 384.0, 0.0};
    for (int i = 0; i < LEN; ++i) h[i] = rne_f16(vals[i]);
    unsigned* db;
    float* damax;
    int* dl;
    unsigned char* dok;
    signed char *dq0, *dq1;
    unsigned char* dfail;
    cudaMalloc((void**)&db, LEN * 4);
    cudaMalloc((void**)&damax, 4);
    cudaMalloc((void**)&dl, 4);
    cudaMalloc((void**)&dok, 1);
    cudaMalloc((void**)&dq0, LEN);
    cudaMalloc((void**)&dq1, LEN);
    cudaMalloc((void**)&dfail, 1);
    cudaMemcpy(db, h.data(), LEN * 4, cudaMemcpyHostToDevice);
    k_stat<F16><<<1, 256>>>(db, LEN, damax, dl, dok);
    int Lin = -1;
    cudaMemcpy(dl, &Lin, 4, cudaMemcpyHostToDevice);
    k_quant<F16><<<1, 256>>>(db, LEN, dl, 2, W_SEG2, dq0, dq1, dfail);
    float amax = 0;
    int L = 0;
    signed char q0[LEN] = {0}, q1[LEN] = {0};
    unsigned char kfail = 0;
    cudaMemcpy(&amax, damax, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&L, dl, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(q0, dq0, LEN, cudaMemcpyDeviceToHost);
    cudaMemcpy(q1, dq1, LEN, cudaMemcpyDeviceToHost);
    cudaMemcpy(&kfail, dfail, 1, cudaMemcpyDeviceToHost);
    /* n = {2, 4, 1, 768, 0}: digits q0 = {2, 4, 1, 0, 0}, q1 = {0, 0, 0, 3, 0} */
    const int eq0[LEN] = {2, 4, 1, 0, 0};
    const int eq1[LEN] = {0, 0, 0, 3, 0};
    CHECK(L == -1, "handrow: kernel L = %d, want -1", L);
    CHECK(amax == 384.0f, "handrow: kernel amax = %g, want 384", (double)amax);
    CHECK(kfail == 0, "handrow: kernel flagged the row, want served");
    for (int i = 0; i < LEN; ++i) {
        CHECK((int)q0[i] == eq0[i], "handrow: q0[%d] = %d, want %d", i, (int)q0[i], eq0[i]);
        CHECK((int)q1[i] == eq1[i], "handrow: q1[%d] = %d, want %d", i, (int)q1[i], eq1[i]);
    }
    /* seg1 must refuse this row (n = 768 > 127) */
    k_quant<F16><<<1, 256>>>(db, LEN, dl, 1, W_SEG1, dq0, NULL, dfail);
    cudaMemcpy(&kfail, dfail, 1, cudaMemcpyDeviceToHost);
    CHECK(kfail == 1, "handrow: seg1 must refuse a row containing n = 768");
    (void)lt;
    cudaFree(db);
    cudaFree(damax);
    cudaFree(dl);
    cudaFree(dok);
    cudaFree(dq0);
    cudaFree(dq1);
    cudaFree(dfail);
    printf("selftest handrow {1, 2, 0.5, 384, 0}: L, amax, digits, seg1-refusal pinned\n");
}

static void selftest(const LtCtx& lt) {
    printf("\n==== self-tests ====\n");
    selftest_converter<F16>();
    selftest_converter<BF16>();
    selftest_ref<F16>();
    selftest_ref<BF16>();
    selftest_handrow(lt);
}

/* ------------------------------ claim 3.3: int32 exactness at the bound ------------------------------ */
static void kbound_test(const LtCtx& lt) {
    printf("\n==== claim 3.3: per-IGEMM int32 exactness at the K bound ====\n");
    const int M = 8, N = 8, K = K_BOUND_V1;
    long long want = (long long)K * 16129; /* all +127: 16384*16129 = 264,257,536 */
    CHECK(want == 264257536ll, "host arithmetic: K*16129 = %lld, want 264257536", want);
    long long wantb = (long long)K * 16384; /* convention-B worst digit product 128*128 */
    /* int64 bound documentation: largest K with K*16129 <= 2^31-1 (and with 16384) */
    long long kmax16129 = (2147483647ll) / 16129;
    long long kmax16384 = (2147483647ll) / 16384;
    char det[256];
    snprintf(det, sizeof det, "K*16129 at K=16384 = 264,257,536; convB digit bound K*16384 = %lld = 2^28; "
             "max K exact: %lld for 16129 (doc says ~133143 — off by one, conservative), %lld for 16384",
             wantb, kmax16129, kmax16384);
    claim_add("3.3-bound", "int64 window-top arithmetic", want == 264257536ll, det);

    /* variant A: every value exactly 127 (odd -> L=0, n=127, 1-seg serves) */
    {
        std::vector<unsigned> h(M * K, 0);
        std::vector<unsigned> hb(K * N, 0);
        unsigned b127 = rne_f16(127.0);
        for (size_t i = 0; i < h.size(); ++i) h[i] = b127;
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = b127;
        signed char *dqa, *dqb;
        int* dg;
        cudaMalloc((void**)&dqa, (size_t)M * K);
        cudaMalloc((void**)&dqb, (size_t)K * N);
        cudaMalloc((void**)&dg, (size_t)M * N * 4);
        cudaMemset(dqa, (int)(signed char)127, (size_t)M * K);
        cudaMemset(dqb, (int)(signed char)127, (size_t)K * N);
        const char* reason = "ok";
        cublasStatus_t s = lt_igemm(lt, M, N, K, dqa, dqb, dg, &reason);
        if (s != CUBLAS_STATUS_SUCCESS) {
            printf("   note: Lt refused the K=16384 bound shape: %s (%d)\n", reason, (int)s);
            claim_add("3.3-exact", "IGEMM exact at window top, K=16384", false,
                      "Lt refused: " + std::string(reason));
        } else {
            std::vector<int> g((size_t)M * N);
            cudaMemcpy(g.data(), dg, (size_t)M * N * 4, cudaMemcpyDeviceToHost);
            long long bad = 0;
            for (size_t i = 0; i < g.size(); ++i)
                if ((long long)g[i] != want) ++bad;
            claim_add("3.3-exact", "IGEMM exact at window top, K=16384, all-127", bad == 0,
                      "264,257,536 vs int64: " + std::to_string(bad) + " of " +
                          std::to_string((long long)g.size()) + " wrong");
        }
        cudaFree(dqa);
        cudaFree(dqb);
        cudaFree(dg);
    }
    /* variant B: convention-B digits, q0 = -128 in play. Values are exact integers; every row
     * is anchored at an odd value (element 0 = 127) so L = 0 and n = the value itself. The
     * digit slices are materialized on the host (the same split the quant kernel uses) and the
     * IGEMM result is compared against a host int64 dot of the digits. */
    {
        std::vector<signed char> qa((size_t)M * K), qb((size_t)K * N);
        static const long long tab[] = {128, 384, -128, -384, 1152, -1152, 3, -7, 127, -255, 1024, -1280};
        const int NT = (int)(sizeof tab / sizeof tab[0]);
        long long saw_minus128 = 0;
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<signed char>& dst = pass ? qb : qa;
            int rows = pass ? N : M;
            for (int r = 0; r < rows; ++r) {
                dst[(size_t)r * K] = 127; /* anchor: every row holds an odd value -> L = 0 */
                for (int l = 1; l < K; ++l) {
                    long long n = tab[rng() % NT];
                    int q0, q1;
                    expected_digits((double)n, 0, W_SEG2, &q0, &q1);
                    dst[(size_t)r * K + l] = (signed char)q0;
                    if (q0 == -128) saw_minus128 = 1;
                }
            }
        }
        CHECK(saw_minus128 == 1, "kbound variant B: data did not exercise the q0 = -128 digit");
        signed char *dqa, *dqb;
        int* dg;
        cudaMalloc((void**)&dqa, (size_t)M * K);
        cudaMalloc((void**)&dqb, (size_t)K * N);
        cudaMalloc((void**)&dg, (size_t)M * N * 4);
        cudaMemcpy(dqa, qa.data(), qa.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dqb, qb.data(), qb.size(), cudaMemcpyHostToDevice);
        const char* reason = "ok";
        cublasStatus_t st = lt_igemm(lt, M, N, K, dqa, dqb, dg, &reason);
        if (st != CUBLAS_STATUS_SUCCESS) {
            claim_add("3.3-convB", "IGEMM exact with convention-B digits (q0 = -128) at K=16384", false,
                      "Lt refused: " + std::string(reason));
        } else {
            std::vector<int> g((size_t)M * N);
            cudaMemcpy(g.data(), dg, (size_t)M * N * 4, cudaMemcpyDeviceToHost);
            long long bad = 0, mx = 0;
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < M; ++i) {
                    long long acc = 0;
                    for (int l = 0; l < K; ++l)
                        acc += (long long)qa[(size_t)i * K + l] * (long long)qb[(size_t)j * K + l];
                    if (acc != (long long)g[(size_t)j * M + i]) ++bad;
                    if (acc > mx) mx = acc;
                    if (-acc > mx) mx = -acc;
                }
            CHECK(mx <= 268435456ll, "kbound convB: |G| = %lld exceeds the 2^28 bound", mx);
            claim_add("3.3-convB", "IGEMM exact with convention-B digits (q0 = -128) at K=16384",
                      bad == 0, "|G|max = " + std::to_string(mx) + " (bound 2^28); " +
                                    std::to_string(bad) + " of 64 wrong vs int64");
        }
        cudaFree(dqa);
        cudaFree(dqb);
        cudaFree(dg);
    }
}

/* ------------------------------ throughput (§1/§7) ------------------------------ */
static LtCtx ltctx_g; /* defined here so perf() can use it; main initializes it */

template <class F>
static double time_ms_median(int reps, int warmup, F f) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < warmup; ++i) f();
    std::vector<double> ts;
    for (int i = 0; i < reps; ++i) {
        cudaEventRecord(e0);
        f();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        ts.push_back((double)ms);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return median_of(ts);
}

struct PerfShapeRec {
    int m, n, k, reps;
};
static void perf_check(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        printf("      CUDA ERROR after %s: %s (all later timings are invalid)\n", what,
               cudaGetErrorString(e));
}
struct PerfRec {
    std::string shape, cfg;
    double igemm_ms = 0, igemm_tops = 0, e2e_ms = 0, e2e_tops = 0;
    double sgemm_ms = 0, sgemm_tflops = 0;
    bool served = false;
};
static std::vector<PerfRec> g_perf;
static double g_desc_overhead_us = -1.0;

/* fill host int-valued (|x| <= 127) fp16 matrices that pass BOTH windows on every row/col */
static void gen_int16(std::vector<unsigned>& v, size_t count) {
    for (size_t i = 0; i < count; ++i) v[i] = rne_f16((double)((long long)(rng() % 255ull) - 127));
}

static void perf(void) {
    printf("\n==== throughput: int8-slice configs vs FP32 SGEMM baseline (int-valued data: "
           "every config served; TOPS = 2mnk/t; IGEMM-only and end-to-end quant+IGEMM+combine) ====\n");
    cublasHandle_t ch = NULL;
    CHECK(cublasCreate(&ch) == CUBLAS_STATUS_SUCCESS, "perf: cublasCreate");
    const PerfShapeRec shapes[] = {
        {2048, 2048, 2048, 25}, {2048, 2048, 4096, 25}, {2048, 2048, 8192, 25},
        {2048, 2048, 16384, 25}, {4096, 4096, 4096, 25}, {8192, 8192, 8192, 20},
    };
    for (const PerfShapeRec& ps : shapes) {
        const int m = ps.m, n = ps.n, k = ps.k;
        const long long mn = (long long)m * n;
        /* allocate */
        unsigned *dAb = NULL, *dDb = NULL;
        signed char *dqa0 = NULL, *dqa1 = NULL, *dqb0 = NULL, *dqb1 = NULL;
        int *dg[4] = {NULL, NULL, NULL, NULL}, *dLa = NULL, *dLb = NULL;
        float *damaxA = NULL, *damaxB = NULL;
        unsigned char *dfa = NULL, *dfb = NULL, *dones = NULL;
        unsigned *dout = NULL;
        double* dw = NULL;
        float *daf = NULL, *dbf = NULL, *dcf = NULL;
        size_t ab = (size_t)m * k, bb = (size_t)k * n;
        bool allocated = true;
        #define PALLOC(P, SZ) do { if (cudaMalloc((void**)&(P), (SZ)) != cudaSuccess) { allocated = false; } } while (0)
        PALLOC(dAb, ab * 4); PALLOC(dDb, bb * 4);
        PALLOC(dqa0, ab); PALLOC(dqa1, ab); PALLOC(dqb0, bb); PALLOC(dqb1, bb);
        for (int t = 0; t < 4; ++t) PALLOC(dg[t], (size_t)mn * 4);
        PALLOC(dLa, m * 4); PALLOC(dLb, n * 4);
        PALLOC(damaxA, m * 4); PALLOC(damaxB, n * 4);
        PALLOC(dfa, (size_t)m); PALLOC(dfb, (size_t)n); PALLOC(dones, (size_t)(m > n ? m : n));
        PALLOC(dout, (size_t)mn * 4);
        PALLOC(dw, 4 * 8);
        PALLOC(daf, ab * 4); PALLOC(dbf, bb * 4); PALLOC(dcf, (size_t)mn * 4);
        if (!allocated) {
            printf("   shape %dx%dx%d: skipped (cudaMalloc failed)\n", m, n, k);
            goto next_shape;
        }
        {
            std::vector<unsigned> hAb(ab), hBb(bb);
            gen_int16(hAb, ab);
            gen_int16(hBb, bb);
            cudaMemcpy(dAb, hAb.data(), ab * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dDb, hBb.data(), bb * 4, cudaMemcpyHostToDevice);
            k_stat<F16><<<m, 256>>>(dAb, k, damaxA, dLa, dfa);
            k_stat<F16><<<n, 256>>>(dDb, k, damaxB, dLb, dfb);
            k_quant<F16><<<m, 256>>>(dAb, k, dLa, 2, W_SEG2, dqa0, dqa1, dfa);
            k_quant<F16><<<n, 256>>>(dDb, k, dLb, 2, W_SEG2, dqb0, dqb1, dfb);
            std::vector<unsigned char> fa((size_t)m), fb((size_t)n);
            cudaMemcpy(fa.data(), dfa, (size_t)m, cudaMemcpyDeviceToHost);
            cudaMemcpy(fb.data(), dfb, (size_t)n, cudaMemcpyDeviceToHost);
            long long nfail = 0;
            for (int i = 0; i < m; ++i) nfail += fa[i];
            for (int j = 0; j < n; ++j) nfail += fb[j];
            if (nfail != 0) {
                printf("   shape %dx%dx%d: %lld rows failed the window (unexpected for int data) — "
                       "skipped\n",
                       m, n, k, nfail);
                goto next_shape;
            }
            perf_check("quantization");
            cudaMemset(dones, 1, (size_t)(m > n ? m : n));
            const signed char* qa[2] = {dqa0, dqa1};
            const signed char* qb[2] = {dqb0, dqb1};
            double one_w[4] = {1.0, 256.0, 256.0, 65536.0};
            double drop_w[3] = {256.0, 256.0, 65536.0};
            auto igemm_seq = [&](int cfg, bool diag) {
                const int kA = CFG_KA[cfg], kB = CFG_KB[cfg];
                int t = 0;
                for (int p = 0; p < kA; ++p)
                    for (int q = 0; q < kB; ++q) {
                        if (CFG_DROP[cfg] && p == 0 && q == 0) continue;
                        const char* reason = "ok";
                        cublasStatus_t st = lt_igemm(ltctx_g, m, n, k, qa[p], qb[q], dg[t & 1], &reason);
                        if (diag && st != CUBLAS_STATUS_SUCCESS)
                            printf("      diag: IGEMM term(%d,%d) status %d (%s)\n", p, q, (int)st, reason);
                        ++t;
                    }
                if (diag) {
                    cudaError_t e = cudaDeviceSynchronize();
                    if (e != cudaSuccess) printf("      diag: after IGEMMs: %s\n", cudaGetErrorString(e));
                }
            };
            auto e2e_seq = [&](int cfg, bool diag) {
                k_stat<F16><<<m, 256>>>(dAb, k, damaxA, dLa, dfa);
                k_stat<F16><<<n, 256>>>(dDb, k, damaxB, dLb, dfb);
                if (diag) {
                    cudaError_t e = cudaDeviceSynchronize();
                    if (e != cudaSuccess) printf("      diag: after stat: %s\n", cudaGetErrorString(e));
                }
                k_quant<F16><<<m, 256>>>(dAb, k, dLa, CFG_KA[cfg],
                                         CFG_KA[cfg] == 1 ? W_SEG1 : W_SEG2, dqa0, dqa1, dfa);
                k_quant<F16><<<n, 256>>>(dDb, k, dLb, CFG_KB[cfg],
                                         CFG_KB[cfg] == 1 ? W_SEG1 : W_SEG2, dqb0, dqb1, dfb);
                if (diag) {
                    cudaError_t e = cudaDeviceSynchronize();
                    if (e != cudaSuccess) printf("      diag: after quant: %s\n", cudaGetErrorString(e));
                }
                igemm_seq(cfg, diag);
                int ng = CFG_KA[cfg] * CFG_KB[cfg] - (CFG_DROP[cfg] ? 1 : 0);
                cudaMemcpy(dw, CFG_DROP[cfg] ? drop_w : one_w, ng * 8, cudaMemcpyHostToDevice);
                /* perf combine reads the ping-pong buffers: values are not checked here, the
                 * traffic pattern is what timing sees (correctness is measured in the sweep) */
                k_combine<F16><<<(int)((mn + 255) / 256), 256>>>(
                    dg[0], dg[1], dg[0], dg[1], dw, ng, mn, m, dLa, dLb, 1.0, 0.0, NULL, NULL, dout,
                    dones, dones);
                if (diag) {
                    cudaError_t e = cudaDeviceSynchronize();
                    if (e != cudaSuccess) printf("      diag: after combine: %s\n", cudaGetErrorString(e));
                }
            };
            auto sgemm_seq = [&]() {
                const float one = 1.0f, zero = 0.0f;
                cublasSgemm(ch, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, daf, k, dbf, k, &zero, dcf, m);
            };
            {
                /* the SGEMM baseline computes the same integer values in fp32 */
                std::vector<float> haf(ab);
                for (size_t i = 0; i < ab; ++i) haf[i] = (float)F16::f64(hAb[i]);
                cudaMemcpy(daf, haf.data(), ab * 4, cudaMemcpyHostToDevice);
                std::vector<float> hbf(bb);
                for (size_t i = 0; i < bb; ++i) hbf[i] = (float)F16::f64(hBb[i]);
                cudaMemcpy(dbf, hbf.data(), bb * 4, cudaMemcpyHostToDevice);
            }
            double sgemm_ms = time_ms_median(ps.reps, 3, sgemm_seq);
            perf_check("SGEMM timing");
            printf("   shape %5dx%-5dx%-5d  SGEMM %8.3f ms  %6.2f TFLOPS\n", m, n, k, sgemm_ms,
                   2.0 * mn * k / (sgemm_ms * 1e-3) / 1e12);
            for (int cfg = 0; cfg < C_COUNT; ++cfg) {
                PerfRec r;
                char sh[64];
                snprintf(sh, sizeof sh, "%dx%dx%d", m, n, k);
                r.shape = sh;
                r.cfg = cfg_name(cfg);
                e2e_seq(cfg, true); /* one diagnostic pass: names the stage of any fault */
                double gmss = time_ms_median(ps.reps, 3, [&]() { igemm_seq(cfg, false); });
                perf_check("IGEMM timing");
                double emss = time_ms_median(ps.reps, 3, [&]() { e2e_seq(cfg, false); });
                perf_check("e2e timing");
                r.igemm_ms = gmss;
                r.igemm_tops = 2.0 * mn * k / (gmss * 1e-3) / 1e12;
                r.e2e_ms = emss;
                r.e2e_tops = 2.0 * mn * k / (emss * 1e-3) / 1e12;
                r.sgemm_ms = sgemm_ms;
                r.sgemm_tflops = 2.0 * mn * k / (sgemm_ms * 1e-3) / 1e12;
                r.served = true;
                g_perf.push_back(r);
                printf("      %-9s IGEMMs %8.3f ms  %6.2f TOPS   e2e %8.3f ms  %6.2f TOPS\n", cfg_name(cfg),
                       gmss, r.igemm_tops, emss, r.e2e_tops);
            }
            /* correctness spot check of the perf pipeline at this shape (element (0,0)) */
            {
                const char* reason = "ok";
                perf_check("sanity prep");
                double one_w0[1] = {1.0};
                cudaMemcpy(dw, one_w0, 8, cudaMemcpyHostToDevice);
                lt_igemm(ltctx_g, m, n, k, dqa0, dqb0, dg[0], &reason);
                k_combine<F16><<<(int)((mn + 255) / 256), 256>>>(
                    dg[0], dg[0], dg[0], dg[0], dw, 1, mn, m, dLa, dLb, 1.0, 0.0, NULL, NULL, dout,
                    dones, dones);
                int g00 = 0;
                unsigned ob = 0;
                int la = 0, lbj = 0;
                cudaMemcpy(&g00, dg[0], 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&ob, dout, 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(&la, dLa, 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&lbj, dLb, 4, cudaMemcpyDeviceToHost);
                /* host expectation for element (0,0): 2^(La+Lb) * G00, rounded once */
                double sc = ldexp(1.0, la + lbj);
                double v = sc * (double)g00;
                unsigned want = rne_f16(v);
                CHECK(ob == want, "perf sanity %dx%dx%d: element (0,0) bits %04x != want %04x (G00=%d)",
                      m, n, k, ob, want, g00);
            }
        }
    next_shape:
        cudaFree(dAb); cudaFree(dDb);
        cudaFree(dqa0); cudaFree(dqa1); cudaFree(dqb0); cudaFree(dqb1);
        for (int t = 0; t < 4; ++t) cudaFree(dg[t]);
        cudaFree(dLa); cudaFree(dLb);
        cudaFree(damaxA); cudaFree(damaxB);
        cudaFree(dfa); cudaFree(dfb); cudaFree(dones);
        cudaFree(dout); cudaFree(dw);
        cudaFree(daf); cudaFree(dbf); cudaFree(dcf);
    }
    /* §9 open question 2: per-call descriptor create/destroy cost, host side */
    {
        const int m = 512, n = 512, k = 512;
        signed char *dqa, *dqb;
        int* dg;
        cudaMalloc((void**)&dqa, (size_t)m * k);
        cudaMalloc((void**)&dqb, (size_t)k * n);
        cudaMalloc((void**)&dg, (size_t)m * n * 4);
        cudaMemset(dqa, 1, (size_t)m * k);
        cudaMemset(dqb, 1, (size_t)k * n);
        const int CALLS = 200;
        /* full path (create+heuristic+matmul+destroy per call) */
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < CALLS; ++i) {
            const char* reason = "ok";
            lt_igemm(ltctx_g, m, n, k, dqa, dqb, dg, &reason);
        }
        cudaDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        double full_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / CALLS;
        /* matmul only: descriptors, layouts, algo created once */
        cublasLtMatmulDesc_t op = NULL;
        cublasLtMatrixLayout_t la, lb, lc;
        cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof opT);
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof opN);
        cublasLtMatrixLayoutCreate(&la, CUDA_R_8I, (uint64_t)k, (uint64_t)m, (int64_t)k);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_8I, (uint64_t)k, (uint64_t)n, (int64_t)k);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_32I, (uint64_t)m, (uint64_t)n, (int64_t)m);
        cublasLtMatmulPreference_t pref = NULL;
        cublasLtMatmulPreferenceCreate(&pref);
        uint64_t wsb = (uint64_t)ltctx_g.ws_size;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb);
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        cublasLtMatmulAlgoGetHeuristic(ltctx_g.lt, op, la, lb, lc, lc, pref, 1, &heur, &returned);
        int32_t alpha = 1, beta = 0;
        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < CALLS; ++i)
            cublasLtMatmul(ltctx_g.lt, op, &alpha, dqa, la, dqb, lb, &beta, dg, lc, dg, lc, &heur.algo,
                           ltctx_g.ws, ltctx_g.ws_size, 0);
        cudaDeviceSynchronize();
        auto t3 = std::chrono::steady_clock::now();
        double bare_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / CALLS;
        g_desc_overhead_us = full_us - bare_us;
        printf("   §9-Q2 desc lifecycle at 64x64x8, %d calls: full path %.2f us/call, matmul-only "
               "%.2f us/call, host overhead %.2f us/call\n",
               CALLS, full_us, bare_us, g_desc_overhead_us);
        claim_add("9.2-desc", "per-call descriptor create/destroy overhead (§9 Q2)", true,
                  "full " + std::to_string(full_us) + "us vs matmul-only " + std::to_string(bare_us) +
                      "us per call at 64x64x8 -> host overhead " +
                      std::to_string(g_desc_overhead_us) + "us",
                  true);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(la);
        cublasLtMatrixLayoutDestroy(lb);
        cublasLtMatrixLayoutDestroy(lc);
        cublasLtMatmulDescDestroy(op);
        cudaFree(dqa);
        cudaFree(dqb);
        cudaFree(dg);
    }
    cublasDestroy(ch);
}

/* ------------------------------ stage-1 throughput: naive vs optimized (§8 stage 1) ------ */
static const double one_w_g[4] = {1.0, 256.0, 256.0, 65536.0};
static const double drop_w_g[3] = {256.0, 256.0, 65536.0};
static double g_naive_statq_ms = 0, g_naive_combine_ms = 0;
static long long g_naive_statq_bytes = 0, g_naive_combine_bytes = 0;
static int ng_of(int cfg) { return CFG_KA[cfg] * CFG_KB[cfg] - (CFG_DROP[cfg] ? 1 : 0); }

struct Perf2Rec {
    std::string shape, cfg;
    double igemm_ms = 0, igemm_tops = 0;
    double n_e2e_ms = 0, n_e2e_tops = 0;
    double o_e2e_ms = 0, o_e2e_tops = 0;
    double n_statq_ms = 0, n_combine_ms = 0;
    double o_statq_ms = 0, o_combine_ms = 0;
    long long n_statq_bytes = 0, n_combine_bytes = 0;
    long long o_statq_bytes = 0, o_combine_bytes = 0;
    long long bitdiff = 0, elements = 0;
    bool served = false;
    /* §3.7 stage B1: the rounded-opt pipeline (same kernels, RNE quantization + measured
     * residual); the no-cost requirement says its e2e sits within noise of the exact opt */
    double r_e2e_ms = 0, r_e2e_tops = 0;
    double r_statq_ms = 0, r_combine_ms = 0;
    double ro_maxdiff = 0; /* |rounded - exact| max abs output diff (a difference IS expected) */
};
static std::vector<Perf2Rec> g_perf2;
static double g_d2d_gbs = 0.0; /* measured device copy ceiling for the % accounting */

/* §7 replay state — defined with replay() below, needed by finalize_claims/print_json */
struct ReplayRec {
    std::string prefix, role, dtype, cls;
    int m = 0, k = 0, n = 0, fwd = 0;
    double a1 = 0, a2 = 0, b1 = 0, b2 = 0;
    bool shared = false;
};
static std::vector<ReplayRec> g_replay;
static long long g_replay_calls[6] = {0, 0, 0, 0, 0, 0};   /* 1x1,1x2,2x1,2x2,fallback,fp32 */
static double g_replay_flops[6] = {0, 0, 0, 0, 0, 0};
/* perf2-measured e2e TOPS per config (§8 stage 1): 1x1 min measured 12.63; 1x2/2x1 max
 * measured 9.41; 2x2-full and fallback ~= the measured FP32 SGEMM baseline 4.5-5.3.
 * Under the rounding amendment (rq) index 3 is the SERVED 2x2 (3-IGEMM drop form): its
 * constant is this session's perf2 measurement, and measured real-shape values supersede. */
static double g_replay_tops[6] = {12.63, 9.41, 9.41, 4.5, 4.5, 5.0};
/* §3.7 stage-B1 rounding replay state: per-(side, seg) measured error distributions over the
 * corpus (side 0 = A rows, 1 = B cols; seg index 0/1 = 1seg/2seg), the measured per-(shape,
 * class) e2e TOPS, and the 2x2-drop validation counters */
static std::vector<double> g_rq_corpus_err[2][2];
static long long g_rq_corpus_rows[2][2] = {{0, 0}, {0, 0}};
struct MeasCls { int m, n, k, idx; double tops; };
static std::vector<MeasCls> g_replay_meas;
static long long g_rq_drop_pairs = 0, g_rq_drop_elems = 0, g_rq_drop_viol = 0;
static double g_rq_drop_ratio_max = 0.0;

static void d2d_ceiling(void) {
    const size_t bytes = 256ull << 20;
    void *a = NULL, *b = NULL;
    if (cudaMalloc(&a, bytes) != cudaSuccess || cudaMalloc(&b, bytes) != cudaSuccess) {
        printf("   d2d ceiling: alloc failed\n");
        cudaFree(a);
        cudaFree(b);
        return;
    }
    cudaMemset(a, 1, bytes);
    double ms = time_ms_median(10, 2, [&]() { cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice); });
    g_d2d_gbs = (2.0 * bytes) / (ms * 1e-3) / 1e9;
    printf("   d2d copy ceiling: %.1f GB/s (256 MiB copy, %.3f ms) — the %% numbers below are "
           "against this\n",
           g_d2d_gbs, ms);
    cudaFree(a);
    cudaFree(b);
}

static void perf2(void) {
    printf("\n==== stage-1 throughput: naive vs optimized e2e (quant + IGEMM + combine), "
           "int-valued data, every config served ====\n");
    d2d_ceiling();
    const PerfShapeRec shapes[] = {
        {2048, 2048, 2048, 25}, {4096, 4096, 4096, 12}, {8192, 8192, 8192, 6},
    };
    for (const PerfShapeRec& ps : shapes) {
        const int m = ps.m, n = ps.n, k = ps.k;
        const long long mn = (long long)m * n;
        unsigned *dAb = NULL, *dDb = NULL, *dout32 = NULL;
        uint16_t *dAb16 = NULL, *dB16 = NULL, *dout16 = NULL;
        signed char *dqa0 = NULL, *dqa1 = NULL, *dqb0 = NULL, *dqb1 = NULL;
        int *dg[4] = {NULL, NULL, NULL, NULL}, *dLa = NULL, *dLb = NULL;
        float *damaxA = NULL, *damaxB = NULL;
        unsigned char *dfa = NULL, *dfb = NULL, *dones = NULL;
        double *dresA = NULL, *dresB = NULL;
        double* dw = NULL;
        size_t ab = (size_t)m * k, bb = (size_t)k * n;
        bool allocated = true;
        #define PALLOC(P, SZ) do { if (cudaMalloc((void**)&(P), (SZ)) != cudaSuccess) { allocated = false; } } while (0)
        PALLOC(dAb, ab * 4); PALLOC(dDb, bb * 4);
        PALLOC(dAb16, ab * 2); PALLOC(dB16, bb * 2);
        PALLOC(dqa0, ab); PALLOC(dqa1, ab); PALLOC(dqb0, bb); PALLOC(dqb1, bb);
        for (int t = 0; t < 4; ++t) PALLOC(dg[t], (size_t)mn * 4);
        PALLOC(dLa, m * 4); PALLOC(dLb, n * 4);
        PALLOC(damaxA, m * 4); PALLOC(damaxB, n * 4);
        PALLOC(dfa, (size_t)m); PALLOC(dfb, (size_t)n); PALLOC(dones, (size_t)(m > n ? m : n));
        PALLOC(dout32, (size_t)mn * 4); PALLOC(dout16, (size_t)mn * 2);
        PALLOC(dw, 4 * 8);
        PALLOC(dresA, (size_t)m * 8); PALLOC(dresB, (size_t)n * 8);
        if (!allocated) {
            printf("   shape %dx%dx%d: skipped (cudaMalloc failed)\n", m, n, k);
            goto next_shape2;
        }
        CHECK(m % 4 == 0 && k % 4 == 0, "perf2 %dx%dx%d: stage-1 kernels need m %% 4 == 0 and "
              "k %% 4 == 0",
              m, n, k);
        {
            std::vector<unsigned> hAb(ab), hBb(bb);
            gen_int16(hAb, ab);
            gen_int16(hBb, bb);
            std::vector<uint16_t> pAb(ab), pBb(bb);
            for (size_t i = 0; i < ab; ++i) pAb[i] = (uint16_t)hAb[i];
            for (size_t i = 0; i < bb; ++i) pBb[i] = (uint16_t)hBb[i];
            cudaMemcpy(dAb, hAb.data(), ab * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dDb, hBb.data(), bb * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dAb16, pAb.data(), ab * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dB16, pBb.data(), bb * 2, cudaMemcpyHostToDevice);
            cudaMemset(dones, 1, (size_t)(m > n ? m : n));
            const signed char* qa[2] = {dqa0, dqa1};
            const signed char* qb[2] = {dqb0, dqb1};
            const uint16_t* ina = dAb16;
            const uint16_t* inb = dB16;
            int wsh_one[4] = {0, 8, 8, 16};   /* 1, 256, 256, 65536 */
            int wsh_drop[4] = {8, 8, 16, 0};  /* 2x2-drop: (0,1),(1,0),(1,1) */
            auto statq_naive = [&](int cfg) {
                k_stat<F16><<<m, 256>>>(dAb, k, damaxA, dLa, dfa);
                k_stat<F16><<<n, 256>>>(dDb, k, damaxB, dLb, dfb);
                k_quant<F16><<<m, 256>>>(dAb, k, dLa, CFG_KA[cfg],
                                         CFG_KA[cfg] == 1 ? W_SEG1 : W_SEG2, dqa0, dqa1, dfa);
                k_quant<F16><<<n, 256>>>(dDb, k, dLb, CFG_KB[cfg],
                                         CFG_KB[cfg] == 1 ? W_SEG1 : W_SEG2, dqb0, dqb1, dfb);
            };
            auto statq_opt = [&](int cfg, int rq) {
                if (rq) {
                    k_fused16<F16, 256, 1><<<m, 256, 2 * k>>>(ina, k, CFG_KA[cfg],
                                                  CFG_KA[cfg] == 1 ? W_SEG1 : W_SEG2, damaxA, dLa,
                                                  dfa, dqa0, CFG_KA[cfg] >= 2 ? dqa1 : NULL, dfa,
                                                  dresA);
                    k_fused16<F16, 256, 1><<<n, 256, 2 * k>>>(inb, k, CFG_KB[cfg],
                                                  CFG_KB[cfg] == 1 ? W_SEG1 : W_SEG2, damaxB, dLb,
                                                  dfb, dqb0, CFG_KB[cfg] >= 2 ? dqb1 : NULL, dfb,
                                                  dresB);
                } else {
                    k_fused16<F16, 256, 0><<<m, 256, 2 * k>>>(ina, k, CFG_KA[cfg],
                                                  CFG_KA[cfg] == 1 ? W_SEG1 : W_SEG2, damaxA, dLa,
                                                  dfa, dqa0, CFG_KA[cfg] >= 2 ? dqa1 : NULL, dfa,
                                                  NULL);
                    k_fused16<F16, 256, 0><<<n, 256, 2 * k>>>(inb, k, CFG_KB[cfg],
                                                  CFG_KB[cfg] == 1 ? W_SEG1 : W_SEG2, damaxB, dLb,
                                                  dfb, dqb0, CFG_KB[cfg] >= 2 ? dqb1 : NULL, dfb,
                                                  NULL);
                }
            };
            auto igemm_seq = [&](int cfg) {
                const int kA = CFG_KA[cfg], kB = CFG_KB[cfg];
                int t = 0;
                for (int p = 0; p < kA; ++p)
                    for (int q = 0; q < kB; ++q) {
                        if (CFG_DROP[cfg] && p == 0 && q == 0) continue;
                        const char* reason = "ok";
                        cublasStatus_t st = lt_igemm(ltctx_g, m, n, k, qa[p], qb[q], dg[t], &reason);
                        if (st != CUBLAS_STATUS_SUCCESS)
                            printf("      IGEMM term(%d,%d) status %d — shape skipped\n", p, q,
                                   (int)st);
                        ++t;
                    }
            };
            auto combine_naive = [&](int cfg) {
                int ng = CFG_KA[cfg] * CFG_KB[cfg] - (CFG_DROP[cfg] ? 1 : 0);
                cudaMemcpy(dw, CFG_DROP[cfg] ? drop_w_g : one_w_g, ng * 8, cudaMemcpyHostToDevice);
                k_combine<F16><<<(int)((mn + 255) / 256), 256>>>(
                    dg[0], dg[1], dg[2], dg[3], dw, ng, mn, m, dLa, dLb, 1.0, 0.0, NULL, NULL,
                    dout32, dones, dones);
            };
            auto combine_opt = [&](int cfg) {
                int ng = CFG_KA[cfg] * CFG_KB[cfg] - (CFG_DROP[cfg] ? 1 : 0);
                combine_int_launch<F16>(dg[0], dg[1], dg[2], dg[3],
                                        CFG_DROP[cfg] ? wsh_drop : wsh_one, ng, m, n, dLa, dLb, 0,
                                        0, dones, dones, dout16);
            };
            auto e2e_naive = [&](int cfg) {
                statq_naive(cfg);
                igemm_seq(cfg);
                combine_naive(cfg);
            };
            auto e2e_opt = [&](int cfg) {
                statq_opt(cfg, 0);
                igemm_seq(cfg);
                combine_opt(cfg);
            };
            auto e2e_rounded = [&](int cfg) {
                statq_opt(cfg, 1);
                igemm_seq(cfg);
                combine_opt(cfg);
            };
            double flop2mnk = 2.0 * mn * k; /* FLOPs of one m*n*k GEMM (2mnk) */
            /* verify both paths see no refused rows, then time everything */
            statq_opt(C_2x2DROP, 0);
            {
                std::vector<unsigned char> fa((size_t)m), fb((size_t)n);
                cudaMemcpy(fa.data(), dfa, (size_t)m, cudaMemcpyDeviceToHost);
                cudaMemcpy(fb.data(), dfb, (size_t)n, cudaMemcpyDeviceToHost);
                long long nfail = 0;
                for (int i = 0; i < m; ++i) nfail += fa[i];
                for (int j = 0; j < n; ++j) nfail += fb[j];
                if (nfail != 0) {
                    printf("   shape %dx%dx%d: %lld rows failed the window (unexpected for int "
                           "data) — skipped\n",
                           m, n, k, nfail);
                    goto next_shape2;
                }
            }
            perf_check("quantization");
            /* per-kernel accounting at the 1x2 slice mix (A 1-seg, B 2-seg), naive and opt */
            double o_statq_ms = 0, o_comb12_ms = 0, o_comb12_bytes = 0;
            {
                double sA = time_ms_median(ps.reps, 3,
                                           [&] { k_stat<F16><<<m, 256>>>(dAb, k, damaxA, dLa, dfa); });
                double sB = time_ms_median(ps.reps, 3,
                                           [&] { k_stat<F16><<<n, 256>>>(dDb, k, damaxB, dLb, dfb); });
                double qA = time_ms_median(ps.reps, 3, [&] {
                    k_quant<F16><<<m, 256>>>(dAb, k, dLa, 1, W_SEG1, dqa0, NULL, dfa);
                });
                double qB = time_ms_median(ps.reps, 3, [&] {
                    k_quant<F16><<<n, 256>>>(dDb, k, dLb, 2, W_SEG2, dqb0, dqb1, dfb);
                });
                double cn = time_ms_median(ps.reps, 3, [&] { combine_naive(C_1x2); });
                g_naive_statq_ms = sA + sB + qA + qB;
                g_naive_statq_bytes = 4.0 * ab + (4.0 * ab + 1.0 * ab) + 4.0 * bb + (4.0 * bb + 2.0 * bb);
                g_naive_combine_ms = cn;
                g_naive_combine_bytes = 4.0 * 2 * mn + 4.0 * mn;
                double fA = time_ms_median(ps.reps, 3, [&] {
                    k_fused16<F16, 256, 0><<<m, 256, 2 * k>>>(ina, k, 1, W_SEG1, damaxA, dLa, dfa,
                                                              dqa0, NULL, dfa, NULL);
                });
                double fB = time_ms_median(ps.reps, 3, [&] {
                    k_fused16<F16, 256, 0><<<n, 256, 2 * k>>>(inb, k, 2, W_SEG2, damaxB, dLb, dfb,
                                                              dqb0, dqb1, dfb, NULL);
                });
                o_statq_ms = fA + fB;
                o_comb12_ms = time_ms_median(ps.reps, 3, [&] { combine_opt(C_1x2); });
                o_comb12_bytes = 4.0 * 2 * mn + 2.0 * mn;
            }
            /* §3.7 stage B1: rounded stat+quant per config is timed in the loop below (rco) */
            for (int cfg = 0; cfg < C_COUNT; ++cfg) {
                if (cfg == C_2x2FULL) continue; /* not in the stage-1 service set (§3.5) */
                Perf2Rec r;
                char sh[64];
                snprintf(sh, sizeof sh, "%dx%dx%d", m, n, k);
                r.shape = sh;
                r.cfg = cfg_name(cfg);
                e2e_naive(cfg); /* diagnostic pass names the stage of any fault */
                e2e_opt(cfg);
                double gmss = time_ms_median(ps.reps, 3, [&] { igemm_seq(cfg); });
                perf_check("IGEMM timing");
                double nmss = time_ms_median(ps.reps, 3, [&] { e2e_naive(cfg); });
                perf_check("naive e2e timing");
                double omss1 = time_ms_median(ps.reps, 3, [&] { e2e_opt(cfg); });
                perf_check("opt e2e timing");
                double rmss = time_ms_median(ps.reps, 3, [&] { e2e_rounded(cfg); });
                perf_check("rounded e2e timing");
                double rco = time_ms_median(ps.reps, 3, [&] { statq_opt(cfg, 1); });
                perf_check("rounded per-kernel timing");
                double oco = time_ms_median(ps.reps, 3, [&] { statq_opt(cfg, 0); });
                perf_check("exact per-config statq timing");
                /* bracket the exact-opt timing around the rounded one: the two are timed
                 * back to back within one config and the GPU's clocks drift over a timing
                 * sequence (measured: IGEMM-only moves 10-15% between runs), so a single
                 * opt pass timed first would systematically overstate the rounding cost */
                double omss = omss1;
                if (g_rq) {
                    double omss2 = time_ms_median(ps.reps, 3, [&] { e2e_opt(cfg); });
                    perf_check("opt e2e timing (bracket)");
                    omss = 0.5 * (omss1 + omss2);
                }
                double co = time_ms_median(ps.reps, 3, [&] { combine_opt(cfg); });
                perf_check("opt per-kernel timing");
                /* full-output bit equality of the two paths (naive == opt, both exact) and the
                 * measured rounded-vs-exact max diff (a difference IS the rounding working) */
                e2e_naive(cfg);
                e2e_opt(cfg);
                std::vector<unsigned> o32((size_t)mn);
                std::vector<uint16_t> o16((size_t)mn);
                cudaMemcpy(o32.data(), dout32, (size_t)mn * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(o16.data(), dout16, (size_t)mn * 2, cudaMemcpyDeviceToHost);
                long long bd = 0;
                for (long long i2 = 0; i2 < mn; ++i2)
                    if (o32[(size_t)i2] != (unsigned)o16[(size_t)i2]) ++bd;
                e2e_rounded(cfg);
                cudaMemcpy(o16.data(), dout16, (size_t)mn * 2, cudaMemcpyDeviceToHost);
                double rodiff = 0;
                for (long long i2 = 0; i2 < mn; ++i2)
                    rodiff = std::max(rodiff, fabs(F16::f64(o32[(size_t)i2]) - F16::f64(o16[(size_t)i2])));
                r.igemm_ms = gmss;
                r.igemm_tops = flop2mnk / (gmss * 1e-3) / 1e12;
                r.n_e2e_ms = nmss;
                r.n_e2e_tops = flop2mnk / (nmss * 1e-3) / 1e12;
                r.o_e2e_ms = omss;
                r.o_e2e_tops = flop2mnk / (omss * 1e-3) / 1e12;
                r.n_statq_ms = g_naive_statq_ms;
                r.n_statq_bytes = g_naive_statq_bytes;
                r.n_combine_ms = g_naive_combine_ms;
                r.n_combine_bytes = g_naive_combine_bytes;
                r.o_statq_ms = g_rq ? oco : o_statq_ms; /* per-config when rq: matched mix */
                r.o_statq_bytes = (CFG_KA[cfg] >= 2 ? 4.0 * ab : 3.0 * ab) +
                                  (CFG_KB[cfg] >= 2 ? 4.0 * bb : 3.0 * bb);
                r.o_combine_ms = co;
                r.o_combine_bytes = 4.0 * ng_of(cfg) * mn + 2.0 * mn;
                r.bitdiff = bd;
                r.elements = mn;
                r.r_e2e_ms = rmss;
                r.r_e2e_tops = flop2mnk / (rmss * 1e-3) / 1e12;
                r.r_statq_ms = rco;
                r.r_combine_ms = co;
                r.ro_maxdiff = rodiff;
                r.served = true;
                g_perf2.push_back(r);
                printf("   %-9s IGEMM-only %7.2f TOPS (%6.2f ms) | naive e2e %6.2f TOPS "
                       "(%7.2f ms) | opt e2e %6.2f TOPS (%7.2f ms)",
                       cfg_name(cfg), r.igemm_tops, gmss, r.n_e2e_tops, nmss, r.o_e2e_tops, omss);
                if (g_rq)
                    printf(" | rounded e2e %6.2f TOPS (%7.2f ms, %+.1f%% vs opt, maxdiff %.4g)",
                           r.r_e2e_tops, rmss, 100.0 * (rmss - omss) / omss, rodiff);
                printf("\n");
                if (g_rq) {
                    /* §3.7 no-cost requirement: same traffic, the RNE+residual arithmetic must
                     * not cost measurable time (5% is far above the run-to-run noise of these
                     * medians and far below the naive->opt gap this pipeline already won) */
                    CHECK(rmss < omss * 1.05,
                          "rounded e2e %7.2f ms exceeds exact opt %7.2f ms by more than 5%% at %s %s",
                          rmss, omss, cfg_name(cfg), sh);
                }
                if (bd)
                    printf("      MISMATCH naive vs opt outputs: %lld of %lld elements differ\n",
                           bd, mn);
            }
            {
                double sq_bytes = 3.0 * ab + 4.0 * bb; /* the 1x2 opt mix: read A + slices A +
                                                          read B + slices B (packed halves) */
                double sq_gbs = sq_bytes / (o_statq_ms * 1e-3) / 1e9;
                double cn_gbs = g_naive_statq_bytes / (g_naive_statq_ms * 1e-3) / 1e9;
                double co_gbs = o_comb12_bytes / (o_comb12_ms * 1e-3) / 1e9;
                double nc_gbs = g_naive_combine_bytes / (g_naive_combine_ms * 1e-3) / 1e9;
                printf("   kernels @1x2 mix (A 1seg, B 2seg): stat+quant naive %6.2f ms "
                       "(%5.1f GB/s) -> opt %6.3f ms (%5.1f GB/s, %5.1f%% of ceiling)\n",
                       g_naive_statq_ms, cn_gbs, o_statq_ms, sq_gbs,
                       g_d2d_gbs > 0 ? 100.0 * sq_gbs / g_d2d_gbs : 0.0);
                printf("   kernels @1x2 mix: combine naive %6.2f ms (%5.1f GB/s) -> opt %6.3f ms "
                       "(%5.1f GB/s, %5.1f%% of ceiling)\n",
                       g_naive_combine_ms, nc_gbs, o_comb12_ms, co_gbs,
                       g_d2d_gbs > 0 ? 100.0 * co_gbs / g_d2d_gbs : 0.0);
            }
            /* pinned-spot sanity of the optimized path at this shape: element (0,0), 1x1 */
            {
                statq_opt(C_1x1, 0);
                igemm_seq(C_1x1);
                combine_opt(C_1x1);
                int g00 = 0, la = 0, lbj = 0;
                uint16_t ob = 0;
                cudaMemcpy(&g00, dg[0], 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&ob, dout16, 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(&la, dLa, 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&lbj, dLb, 4, cudaMemcpyDeviceToHost);
                double v = ldexp(1.0, la + lbj) * (double)g00;
                unsigned want = rne_f16(v);
                CHECK((unsigned)ob == want,
                      "perf2 sanity %dx%dx%d: element (0,0) bits %04x != want %04x (G00=%d)", m, n,
                      k, (unsigned)ob, want, g00);
            }
        }
    next_shape2:
        cudaFree(dAb); cudaFree(dDb); cudaFree(dAb16); cudaFree(dB16);
        cudaFree(dqa0); cudaFree(dqa1); cudaFree(dqb0); cudaFree(dqb1);
        for (int t = 0; t < 4; ++t) cudaFree(dg[t]);
        cudaFree(dLa); cudaFree(dLb);
        cudaFree(damaxA); cudaFree(damaxB);
        cudaFree(dfa); cudaFree(dfb); cudaFree(dones);
        cudaFree(dout32); cudaFree(dout16); cudaFree(dw);
        cudaFree(dresA); cudaFree(dresB);
    }
}

/* ------------------------------ cuBLASLt refusal surface probe (§9 risk 3) ------------------------------ */
struct ProbeRec {
    int m, n, k;
    int status;
    std::string reason;
    std::string gcheck; /* what the int32 result showed, when served */
};
static std::vector<ProbeRec> g_probe;

static void probe(const LtCtx& lt) {
    printf("\n==== cuBLASLt COMPUTE_32I refusal surface (int8 TN slices, all q = 127) ====\n");
    const int shapes[][3] = {
        {16, 16, 4},   {16, 16, 8},   {16, 16, 3},    {16, 16, 5},     {16, 16, 12},
        {16, 16, 4095}, {16, 16, 4096}, {16, 16, 16384}, {16, 16, 131072}, {16, 16, 140000},
        {1, 1, 8},     {3, 3, 8},     {2048, 16, 8},  {16, 2048, 8},   {17, 16, 8},
        {16, 17, 8},   {1024, 1024, 16},
    };
    const int NS = (int)(sizeof shapes / sizeof shapes[0]);
    for (int si = 0; si < NS; ++si) {
        int m = shapes[si][0], n = shapes[si][1], k = shapes[si][2];
        if ((long long)m * k > (1ll << 28) || (long long)k * n > (1ll << 28)) {
            printf("   %5dx%-5dx%-6d skipped (would need > 256 MB of slices)\n", m, n, k);
            continue;
        }
        signed char *dqa, *dqb;
        int* dg;
        ProbeRec r;
        r.m = m;
        r.n = n;
        r.k = k;
        r.status = -1;
        if (cudaMalloc((void**)&dqa, (size_t)m * k) != cudaSuccess ||
            cudaMalloc((void**)&dqb, (size_t)k * n) != cudaSuccess ||
            cudaMalloc((void**)&dg, (size_t)m * n * 4) != cudaSuccess) {
            r.reason = "cudaMalloc-failed";
            g_probe.push_back(r);
            printf("   %5dx%-5dx%-6d cudaMalloc failed\n", m, n, k);
            continue;
        }
        cudaMemset(dqa, 127, (size_t)m * k); /* 0x7f = +127 bytes */
        cudaMemset(dqb, 127, (size_t)k * n);
        const char* reason = "ok";
        cublasStatus_t s = lt_igemm(lt, m, n, k, dqa, dqb, dg, &reason);
        cudaError_t de = cudaDeviceSynchronize();
        r.status = (int)s;
        r.reason = reason;
        if (s == CUBLAS_STATUS_SUCCESS && de == cudaSuccess) {
            long long want = (long long)k * 16129;
            int g0 = 0;
            cudaMemcpy(&g0, dg, 4, cudaMemcpyDeviceToHost);
            long long got = (long long)g0;
            if (got == want)
                r.gcheck = "G00 exact (k*16129)";
            else if (want > 2147483647ll)
                r.gcheck = "k*16129 = " + std::to_string(want) + " > 2^31-1: int32 wrapped to " +
                           std::to_string(got) + " (the §3.3 bound is load-bearing)";
            else
                r.gcheck = "G00 = " + std::to_string(got) + ", want " + std::to_string(want);
            printf("   %5dx%-5dx%-6d served   (%s)  %s\n", m, n, k, reason, r.gcheck.c_str());
        } else {
            printf("   %5dx%-5dx%-6d refused  status=%d (%s)%s\n", m, n, k, (int)s, reason,
                   de != cudaSuccess ? " [cudaDeviceSynchronize error]" : "");
        }
        g_probe.push_back(r);
        cudaFree(dqa);
        cudaFree(dqb);
        cudaFree(dg);
    }
}

/* ------------------------------ claims, report, JSON ------------------------------ */
static const double TEN_T = 10.0; /* TOPS: the user's acceptance band */

static void finalize_claims(void) {
    printf("\n==== §3 claim table ====\n");
    const bool swept = (g_c32_checks > 0);
    if (swept) {
        char d[256];
        snprintf(d, sizeof d, "%lld of %lld one-pass stats equal the numerical brute force",
                 g_c32_checks - g_c32_mismatch, g_c32_checks);
        claim_add("3.2-predicate", "one-pass (amax, L) window predicate is decidable and correct (§3.2)",
                  g_c32_mismatch == 0, d);
    }
    if (swept) {
        char d[256];
        snprintf(d, sizeof d, "%lld convention-A rows served, %lld split-invalid (gap at n = 128*odd)",
                 g_c32a_served_rows, g_c32a_viol);
        claim_add("3.2a-convA", "symmetric-digit convention: split validity of the octave-down rule",
                  g_c32a_viol == 0, d);
    }
    if (swept && !g_negative) {
        char d[256];
        snprintf(d, sizeof d, "%lld served elements checked: %lld output-bit mismatches, %lld "
                 "dot-equality mismatches",
                 g_c34_checked, g_c34_bit_mismatch, g_c34_dot_mismatch);
        claim_add("3.4-exact", "1x1/1x2/2x1/2x2-full bit-exact vs the pinned fp64 order (§3.4)",
                  g_c34_bit_mismatch == 0 && g_c34_dot_mismatch == 0, d);
    } else if (g_negative) {
        /* negative mode: the 1x2 cross-term weight was corrupted; the harness must say so —
         * via the exact bit check, or via the measured-residual bound in rounding mode */
        bool detected = false;
        for (const RowRec& r : g_rows)
            if (r.dtype == "fp16" && r.cfg == "1x2" && r.dist == "int_small" &&
                (r.bit_mismatch > 0 || r.bound_viol > 0))
                detected = true;
        claim_add("NEG-ctrl", "negative control: corrupted 1x2 cross term must be detected",
                  detected, detected ? "checks flipped to MISMATCH/OVER-BOUND as they must" :
                                       "corruption NOT detected — the harness cannot fail");
        if (!detected) {
            printf("FAIL  the negative control passed silently: the harness cannot detect corruption\n");
            ++g_failures;
        }
    }
    if (swept) {
        /* per-distribution §3.6 expectations */
        std::string det;
        bool ok = true;
        struct Exp {
            const char* dist;
            bool bf16too;
            double a1_min, a2_min, a2_max; /* -1 = unconstrained */
        };
        const Exp exps[] = {
            {"int_small", true, 1.0, 1.0, -1.0},
            {"pow2_int8", true, 0.99, 0.99, -1.0},
            {"nearconst", true, 0.99, -1.0, -1.0},
            {"rand_s3", true, 0.0, 0.95, -1.0},
            {"rand_wide", true, -1.0, 0.0, 0.0},
            {"arbscale_bf16", false, -1.0, 0.0, 0.0},
            {"arbscale_f16", false, -1.0, 0.0, 0.0},
        };
        for (const Exp& e : exps) {
            for (int dt = 0; dt < (e.bf16too ? 2 : 1); ++dt) {
                const char* dtn = dt ? "bf16" : "fp16";
                const RowRec* r = NULL;
                for (const RowRec& rr : g_rows)
                    if (rr.dist == e.dist && rr.dtype == dtn && rr.cfg == std::string("1x1")) {
                        r = &rr;
                        break;
                    }
                if (!r) {
                    ok = false;
                    det += std::string(" ") + e.dist + "/" + dtn + ":missing";
                    continue;
                }
                bool good = true;
                if (e.a1_min >= 0 && r->a1 < e.a1_min) good = false;
                if (e.a2_min >= 0 && r->a2 < e.a2_min) good = false;
                if (e.a2_max >= 0 && r->a2 > e.a2_max) good = false;
                char line[192];
                snprintf(line, sizeof line, " %s/%s a1=%.3f a2=%.3f%s", e.dist, dtn, r->a1, r->a2,
                         good ? "" : " <<UNEXPECTED");
                det += line;
                if (!good) ok = false;
            }
        }
        claim_add("3.6-boundary", "honest boundary: must-pass distributions pass, must-fail fail (§3.6)",
                  ok, det);
    }
    if (g_c35_checked > 0) {
        /* 2x2-drop conditional claim (§3.5): the absolute bound must hold; relative error is data */
        char d[256];
        /* spread-gate medians aggregated over the drop rows */
        double hi = 0, lo = 0;
        int hi_n = 0, lo_n = 0;
        for (const RowRec& r : g_rows)
            if (r.cfg == "2x2-drop" && r.served_n > 0 && r.bound_viol == 0) {
                hi += r.relhi_median * r.relhi_n;
                lo += r.rello_median * r.rello_n;
                hi_n += r.relhi_n;
                lo_n += r.rello_n;
            }
        snprintf(d, sizeof d, "%lld elements: %lld over the K*sA*sB*2^14 bound; max ratio %.4g; "
                 "weighted median rel err: spread-gate on (n_max>=128) %.3g (n=%d), off %.3g (n=%d)",
                 g_c35_checked, g_c35_bound_viol, g_c35_ratio_max, hi_n ? hi / hi_n : 0.0, hi_n,
                 lo_n ? lo / lo_n : 0.0, lo_n);
        claim_add("3.5-drop", "2x2-drop error within the absolute bound K*sA*sB*2^14 (conditional, "
                  "§3.5; default OFF in the design)", g_c35_bound_viol == 0, d);
    }
    /* throughput: measured only — ≥10T verdict per config at the largest measured shape */
    if (!g_perf.empty()) {
        std::string det;
        const std::string biggest = "4096x4096x4096";
        for (int cfg = 0; cfg < C_COUNT; ++cfg) {
            const PerfRec* best = NULL;
            for (const PerfRec& p : g_perf)
                if (p.cfg == cfg_name(cfg) && p.served) best = &p;
            if (best) {
                char line[160];
                snprintf(line, sizeof line, " %s: igemm-only %.2f TOPS, e2e %.2f TOPS (shape %s)%s",
                         cfg_name(cfg), best->igemm_tops, best->e2e_tops, best->shape.c_str(),
                         (best->igemm_tops >= TEN_T) ? " [>=10T]" : " [<10T]");
                det += line;
            }
        }
        claim_add("1-cost", "config cost model vs the ≥10T acceptance band (§1) — measured", true, det,
                  true);
    }
    /* stage-1 (§8): the optimized kernels' claims */
    if (!g_perf2.empty()) {
        long long bd_tot = 0, el_tot = 0;
        for (const Perf2Rec& r : g_perf2) {
            bd_tot += r.bitdiff;
            el_tot += r.elements;
        }
        claim_add("s1-eq", "stage-1 optimized path output bits equal the naive path's (every "
                  "perf shape x config, full outputs)",
                  bd_tot == 0,
                  std::to_string(el_tot) + " elements per config, " + std::to_string(bd_tot) +
                      " differ");
        {
            std::string det;
            for (const Perf2Rec& r : g_perf2) {
                char line[192];
                if (g_rq)
                    snprintf(line, sizeof line, " %s@%s: naive %.2f, opt %.2f, rounded %.2f TOPS "
                             "e2e (rounding delta %+.1f%%)%s",
                             r.cfg.c_str(), r.shape.c_str(), r.n_e2e_tops, r.o_e2e_tops,
                             r.r_e2e_tops, 100.0 * (r.r_e2e_ms - r.o_e2e_ms) / r.o_e2e_ms,
                             (r.o_e2e_tops >= TEN_T) ? " [>=10T]" : " [<10T]");
                else
                    snprintf(line, sizeof line, " %s@%s: naive %.2f, opt %.2f TOPS e2e%s",
                             r.cfg.c_str(), r.shape.c_str(), r.n_e2e_tops, r.o_e2e_tops,
                             (r.o_e2e_tops >= TEN_T) ? " [>=10T]" : " [<10T]");
                det += line;
            }
            claim_add("s1-10t", "stage-1 naive vs optimized e2e TOPS vs the ≥10T band (§1) — "
                      "measured",
                      true, det, true);
        }
        if (g_rq) {
            double worst = -1e9, kmin = 1e9, kmax = -1e9;
            double bwmin = 1e9;
            for (const Perf2Rec& r : g_perf2) {
                double delta = 100.0 * (r.r_e2e_ms - r.o_e2e_ms) / r.o_e2e_ms;
                if (delta > worst) worst = delta;
                if (r.o_statq_ms > 0 && r.r_statq_ms > 0) {
                    double kd = 100.0 * (r.r_statq_ms - r.o_statq_ms) / r.o_statq_ms;
                    if (kd < kmin) kmin = kd;
                    if (kd > kmax) kmax = kd;
                }
                if (r.r_statq_ms > 0 && g_d2d_gbs > 0) {
                    double gbs = (double)r.o_statq_bytes / (r.r_statq_ms * 1e-3) / 1e9;
                    double pct = 100.0 * gbs / g_d2d_gbs;
                    if (pct < bwmin) bwmin = pct;
                }
            }
            {
                char d[320];
                snprintf(d, sizeof d, "kernel stat+quant %+.1f%%..%+.1f%% vs the exact one at the "
                         "same mix (the measured residual costs arithmetic, not traffic); e2e "
                         "delta range covers %+.1f%% at the worst point; the stage-1 band "
                         "(%%-of-ceiling) is kept at >= %.1f%% everywhere",
                         kmin, kmax, worst, bwmin);
                claim_add("s1-rq-cost", "rounding-quantization cost vs the exact kernels (§3.7) "
                          "— measured", true, d, true);
            }
            {
                char d[256];
                snprintf(d, sizeof d, "worst rounded stat+quant bandwidth %.1f%% of the d2d "
                         "ceiling (the stage-1 exact kernels measured 34-57%%)", bwmin);
                claim_add("s1-rq-band", "the rounded stat+quant kernel stays in the stage-1 "
                          "bandwidth class (§3.7; task bar: 34-57%%-of-ceiling)",
                          bwmin >= 34.0, d);
            }
        }
        if (g_d2d_gbs > 0) {
            double best = 0.0;
            for (const Perf2Rec& r : g_perf2) {
                if (r.o_statq_ms > 0) {
                    double g = (double)r.o_statq_bytes / (r.o_statq_ms * 1e-3) / 1e9;
                    if (g > best) best = g;
                }
                if (r.o_combine_ms > 0) {
                    double g = (double)r.o_combine_bytes / (r.o_combine_ms * 1e-3) / 1e9;
                    if (g > best) best = g;
                }
            }
            char d[160];
            snprintf(d, sizeof d, "d2d ceiling %.1f GB/s; best optimized kernel %.1f GB/s "
                     "(%.1f%% of ceiling)",
                     g_d2d_gbs, best, 100.0 * best / g_d2d_gbs);
            claim_add("s1-bw", "stage-1 kernel bandwidth vs the measured device-copy ceiling — "
                      "measured",
                      true, d, true);
        }
    }
    /* §3.7 stage-B1 rounding-mode claims (OPT_ROUND=1) */
    if (g_rq_rows > 0) {
        {
            char d[192];
            snprintf(d, sizeof d, "%lld rows/cols through the rounding quantizer, %lld scale "
                     "mismatches vs the pinned header function",
                     g_rq_rows, g_rq_scale_mismatch);
            claim_add("B1-scale", "rounding scale Lp == ceil(log2(amax/W)) from the row-max bits "
                      "(§3.7)", g_rq_scale_mismatch == 0, d);
        }
        {
            char d[192];
            snprintf(d, sizeof d, "%lld rows/cols: %lld measured-residual mismatches vs the "
                     "independent fp64 oracle", g_rq_rows, g_rq_acct_mismatch);
            claim_add("B1-account", "kernel-reported residual == oracle max |x - s*n| per row/col "
                      "(§3.7 accounting)", g_rq_acct_mismatch == 0, d);
        }
        {
            char d[192];
            snprintf(d, sizeof d, "%lld defensive window trips (provably impossible: |n| <= W by "
                     "construction of Lp)", g_rq_window_refused);
            claim_add("B1-window", "the window never refuses a finite row under the rounding scale "
                      "(§3.7)", g_rq_window_refused == 0, d);
        }
        {
            char d[192];
            snprintf(d, sizeof d, "%lld slice bytes differ from the fp64 oracle's RNE digits",
                     g_rq_slice_mismatch);
            claim_add("B1-digits", "RNE digits == the oracle's digits, every element of every "
                      "row/col (§3.7)", g_rq_slice_mismatch == 0, d);
        }
        if (g_rq_bound_checked > 0) {
            char d[224];
            snprintf(d, sizeof d, "%lld served elements: %lld over the measured-residual bound; "
                     "max err/bound %.4g", g_rq_bound_checked, g_rq_bound_viol, g_rq_ratio_max);
            claim_add("B1-bound", "rounding output error within the MEASURED-residual bound on "
                      "every served element (§3.7, load-bearing)", g_rq_bound_viol == 0, d);
        }
        if (g_rq_drop2_checked > 0) {
            char d[224];
            snprintf(d, sizeof d, "%lld elements of the 2x2-drop config: %lld over the bound "
                     "(incl. the re-derived dropped-term K*sA*sB*2^14); max err/bound %.4g",
                     g_rq_drop2_checked, g_rq_drop2_viol, g_rq_drop2_ratio_max);
            claim_add("B1-drop", "2x2-drop empirical error within its bound under rounding (§3.7 "
                      "rederivation)", g_rq_drop2_viol == 0, d);
        }
        if (g_budget == 0.0 && g_c34_checked > 0) {
            char d[192];
            snprintf(d, sizeof d, "budget = 0: %lld served elements bit-exact vs the pinned fp64 "
                     "order (%lld bit, %lld dot mismatches) — the exact behavior restored",
                     g_c34_checked, g_c34_bit_mismatch, g_c34_dot_mismatch);
            claim_add("B1-exact0", "budget = 0 restores the exact path bit for bit (§2 amendment: "
                      "strict policy kept)", g_c34_bit_mismatch == 0 && g_c34_dot_mismatch == 0, d);
        }
    }
    /* §7 captured-tensor replay: the config mix on real workload data — measured only */
    {
        long long calls_total = 0;
        for (int i = 0; i < 5; ++i) calls_total += g_replay_calls[i];
        if (calls_total > 0) {
            double flopsum = 0;
            for (int i = 0; i < 5; ++i) flopsum += g_replay_flops[i];
            char d[320];
            snprintf(d, sizeof d,
                     "%lld half-precision calls: 1x1 %lld, 1x2 %lld, 2x1 %lld, 2x2 %lld, "
                     "fallback %lld; fp32 out-of-gate %lld calls; >=10T call share %.2f%%, "
                     "FLOP share %.2f%%",
                     calls_total, g_replay_calls[0], g_replay_calls[1], g_replay_calls[2],
                     g_replay_calls[3], g_replay_calls[4], g_replay_calls[5],
                     100.0 * g_replay_calls[0] / calls_total,
                     flopsum > 0 ? 100.0 * g_replay_flops[0] / flopsum : 0.0);
            claim_add("7-replay", "captured-tensor replay: config mix of real Qwen-Image GEMM "
                      "calls through the §3.2 predicate — measured",
                      true, d, true);
            if (g_rq) {
                char d2[640];
                double a1m = 0, a2m = 0, b1m = 0, b2m = 0;
                const auto& va1 = g_rq_corpus_err[0][0];
                const auto& va2 = g_rq_corpus_err[0][1];
                const auto& vb1 = g_rq_corpus_err[1][0];
                const auto& vb2 = g_rq_corpus_err[1][1];
                if (!va1.empty()) for (double x : va1) a1m += x; a1m /= va1.size() ? (double)va1.size() : 1;
                if (!va2.empty()) for (double x : va2) a2m += x; a2m /= va2.size() ? (double)va2.size() : 1;
                if (!vb1.empty()) for (double x : vb1) b1m += x; b1m /= vb1.size() ? (double)vb1.size() : 1;
                if (!vb2.empty()) for (double x : vb2) b2m += x; b2m /= vb2.size() ? (double)vb2.size() : 1;
                snprintf(d2, sizeof d2,
                         "budget %g; measured r/amax mean/p99/max — A 1seg %.3g/%.3g/%.3g (n=%lld), "
                         "A 2seg %.3g/%.3g/%.3g (n=%lld), B 1seg %.3g/%.3g/%.3g (n=%lld), "
                         "B 2seg %.3g/%.3g/%.3g (n=%lld); 2x2-drop real pairs %lld, "
                         "viol %lld, max ratio %.3g",
                         g_budget,
                         a1m, p99_of(va1), va1.empty() ? 0.0 : *std::max_element(va1.begin(), va1.end()), (long long)va1.size(),
                         a2m, p99_of(va2), va2.empty() ? 0.0 : *std::max_element(va2.begin(), va2.end()), (long long)va2.size(),
                         b1m, p99_of(vb1), vb1.empty() ? 0.0 : *std::max_element(vb1.begin(), vb1.end()), (long long)vb1.size(),
                         b2m, p99_of(vb2), vb2.empty() ? 0.0 : *std::max_element(vb2.begin(), vb2.end()), (long long)vb2.size(),
                         g_rq_drop_pairs, g_rq_drop_viol, g_rq_drop_ratio_max);
                claim_add("7-replay-rq", "rounding replay: measured actual-error distributions on "
                          "the real corpus + 2x2-drop bound on real pairs (§3.7) — measured",
                          g_rq_drop_viol == 0, d2, g_rq_drop_pairs == 0);
            }
        }
    }
}

static void print_json(const char* path) {
    FILE* f = fopen(path, "w");
    if (!f) {
        printf("cannot write JSON to %s\n", path);
        return;
    }
    fprintf(f, "{\n  \"harness\": \"int8_stage0\",\n  \"negative_mode\": %s,\n  \"rq\": %s, "
               "\"err_budget\": %g,\n",
            g_negative ? "true" : "false", g_rq ? "true" : "false", g_budget);
    fprintf(f, "  \"claims\": [\n");
    for (size_t i = 0; i < g_claims.size(); ++i) {
        const Claim& c = g_claims[i];
        std::string esc_d, esc_t;
        for (char ch : c.detail) {
            if (ch == '"' || ch == '\\') esc_d += '\\';
            if (ch == '\n') { esc_d += ' '; continue; }
            esc_d += ch;
        }
        for (char ch : c.desc) {
            if (ch == '"' || ch == '\\') esc_t += '\\';
            if (ch == '\n') { esc_t += ' '; continue; }
            esc_t += ch;
        }
        fprintf(f, "    {\"id\": \"%s\", \"desc\": \"%s\", \"verdict\": \"%s\"%s, \"detail\": \"%s\"}%s\n",
                c.id.c_str(), esc_t.c_str(), c.measured ? "measured" : (c.pass ? "PASS" : "FAIL"), "",
                esc_d.c_str(), (i + 1 < g_claims.size()) ? "," : "");
    }
    fprintf(f, "  ],\n  \"sweep\": [\n");
    for (size_t i = 0; i < g_rows.size(); ++i) {
        const RowRec& r = g_rows[i];
        fprintf(f,
                "    {\"dist\": \"%s\", \"dtype\": \"%s\", \"cfg\": \"%s\", \"verdict\": \"%s\", "
                "\"a1\": %.4f, \"a2\": %.4f, \"b1\": %.4f, \"b2\": %.4f, \"a2_convA\": %.4f, "
                "\"served_frac\": %.4f, \"served\": %lld, \"bit_mismatch\": %lld, \"dot_mismatch\": %lld, "
                "\"max_abs\": %.6g, \"mean_abs\": %.6g, \"max_rel\": %.6g, \"bound_ratio_max\": %.6g, "
                "\"bound_viol\": %lld, \"rel_med_spreadgate_on\": %.6g, \"rel_med_spreadgate_off\": %.6g"
                ", \"a_err_mean\": %.6g, \"a_err_p99\": %.6g, \"a_err_max\": %.6g"
                ", \"b_err_mean\": %.6g, \"b_err_p99\": %.6g, \"b_err_max\": %.6g, \"budget\": %.6g}%s\n",
                r.dist.c_str(), r.dtype.c_str(), r.cfg.c_str(), r.verdict.c_str(), r.a1, r.a2, r.b1, r.b2,
                r.a2convA, r.served_frac, r.served_n, r.bit_mismatch, r.dot_mismatch, r.max_abs,
                r.mean_abs, r.max_rel, r.bound_ratio_max, r.bound_viol, r.relhi_median, r.rello_median,
                r.a_err_mean, r.a_err_p99, r.a_err_max, r.b_err_mean, r.b_err_p99, r.b_err_max,
                r.budget, (i + 1 < g_rows.size()) ? "," : "");
    }
    fprintf(f, "  ],\n  \"perf\": [\n");
    for (size_t i = 0; i < g_perf.size(); ++i) {
        const PerfRec& p = g_perf[i];
        fprintf(f,
                "    {\"shape\": \"%s\", \"cfg\": \"%s\", \"igemm_ms\": %.4f, \"igemm_tops\": %.3f, "
                "\"e2e_ms\": %.4f, \"e2e_tops\": %.3f, \"sgemm_ms\": %.4f, \"sgemm_tflops\": %.3f}%s\n",
                p.shape.c_str(), p.cfg.c_str(), p.igemm_ms, p.igemm_tops, p.e2e_ms, p.e2e_tops,
                p.sgemm_ms, p.sgemm_tflops, (i + 1 < g_perf.size()) ? "," : "");
    }
    fprintf(f, "  ],\n  \"probe\": [\n");
    for (size_t i = 0; i < g_probe.size(); ++i) {
        const ProbeRec& p = g_probe[i];
        fprintf(f, "    {\"m\": %d, \"n\": %d, \"k\": %d, \"status\": %d, \"reason\": \"%s\", "
                   "\"gcheck\": \"%s\"}%s\n",
                p.m, p.n, p.k, p.status, p.reason.c_str(), p.gcheck.c_str(),
                (i + 1 < g_probe.size()) ? "," : "");
    }
    fprintf(f, "  ],\n  \"perf2\": [\n");
    for (size_t i = 0; i < g_perf2.size(); ++i) {
        const Perf2Rec& r = g_perf2[i];
        fprintf(f,
                "    {\"shape\": \"%s\", \"cfg\": \"%s\", \"igemm_ms\": %.4f, \"igemm_tops\": %.3f, "
                "\"naive_e2e_ms\": %.4f, \"naive_e2e_tops\": %.3f, \"opt_e2e_ms\": %.4f, "
                "\"opt_e2e_tops\": %.3f, \"opt_statq_ms\": %.4f, \"opt_combine_ms\": %.4f, "
                "\"naive_statq_ms\": %.4f, \"naive_combine_ms\": %.4f, \"bitdiff\": %lld, "
                "\"rounded_e2e_ms\": %.4f, \"rounded_e2e_tops\": %.3f, \"rounded_statq_ms\": %.4f, "
                "\"rounded_combine_ms\": %.4f, \"rounded_vs_exact_maxdiff\": %.6g}%s\n",
                r.shape.c_str(), r.cfg.c_str(), r.igemm_ms, r.igemm_tops, r.n_e2e_ms, r.n_e2e_tops,
                r.o_e2e_ms, r.o_e2e_tops, r.o_statq_ms, r.o_combine_ms, r.n_statq_ms,
                r.n_combine_ms, r.bitdiff, r.r_e2e_ms, r.r_e2e_tops, r.r_statq_ms,
                r.r_combine_ms, r.ro_maxdiff, (i + 1 < g_perf2.size()) ? "," : "");
    }
    fprintf(f, "  ],\n  \"replay\": [\n");
    for (size_t i = 0; i < g_replay.size(); ++i) {
        const ReplayRec& r = g_replay[i];
        fprintf(f,
                "    {\"prefix\": \"%s\", \"role\": \"%s\", \"dtype\": \"%s\", \"cls\": \"%s\", "
                "\"m\": %d, \"k\": %d, \"n\": %d, \"fwd\": %d, \"a1\": %.4f, \"a2\": %.4f, "
                "\"b1\": %.4f, \"b2\": %.4f, \"shared\": %s}%s\n",
                r.prefix.c_str(), r.role.c_str(), r.dtype.c_str(), r.cls.c_str(), r.m, r.k, r.n,
                r.fwd, r.a1, r.a2, r.b1, r.b2, r.shared ? "true" : "false",
                (i + 1 < g_replay.size()) ? "," : "");
    }
    fprintf(f, "  ],\n  \"d2d_gbs\": %.2f,\n  \"desc_overhead_us\": %.2f\n}\n", g_d2d_gbs,
            g_desc_overhead_us);
    fclose(f);
    printf("JSON written to %s\n", path);
}

/* ------------------------------ replay (§7 captured-tensor replay) ------------------------------
 * `replay DIR`: load the capture directory written by tests/gpu/forward/int8_capture.py
 * (manifest.jsonl + V1-header .bin tensors of real Qwen-Image GEMM operands), run the VERIFIED
 * §3.2 window predicate (the OPT=1 fused statistic kernel on the packed halves — the same code
 * the shim would run) for the rows of A (activations) and the rows of B (weights = the columns
 * of B in the TN view), classify each captured call into a config (1x1 / 1x2 / 2x1 / 2x2 /
 * fallback), and report per tensor class and per aggregate: pass rates, config mix by calls and
 * by FLOPs, the implied >=10T share under the stage-1 measured per-config e2e TOPS (perf2), and
 * a MEASURED e2e TOPS at the real shapes for every distinct (shape, class) that is served.
 * fp32 pairs (the FULLOPT population) are counted out-of-gate; their values are not run through
 * the half-precision predicate (that would be a different dataset).
 * The predicate verdict comes from this code, never from a reimplementation: one source of truth.
 */
struct ReplayPair {
    std::string prefix, role, dtype, afile, bfile;
    int m = 0, k = 0, n = 0, fwd = 0;
    bool shared = false;
};

/* extract `key` from a manifest JSON line; returns false if absent. Handles the exact shapes
 * the capture writes: strings without escapes, ints, bools. */
static bool json_field(const std::string& line, const char* key, std::string* out) {
    std::string pat = std::string("\"") + key + "\":";
    size_t p = line.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < line.size() && line[p] == ' ') ++p;
    if (p >= line.size()) return false;
    if (line[p] == '"') {
        size_t e = line.find('"', p + 1);
        if (e == std::string::npos) return false;
        *out = line.substr(p + 1, e - p - 1);
        return true;
    }
    size_t e = p;
    while (e < line.size() && (isdigit((unsigned char)line[e]) || line[e] == '-' ||
                               line[e] == '+' || line[e] == '.' || line[e] == 'e'))
        ++e;
    *out = line.substr(p, e - p);
    return true;
}

/* load a V1-header .bin: "V1 <dtype> <rows> <cols> <name>\n" then packed bits */
static bool load_capture_tensor(const std::string& dir, const std::string& file,
                                std::vector<uint16_t>* out, int* rows, int* cols,
                                std::string* dtype, const char** err) {
    static char msg[512];
    FILE* f = fopen((dir + "/" + file).c_str(), "rb");
    if (!f) { *err = "cannot open"; snprintf(msg, sizeof msg, "%s/%s", dir.c_str(), file.c_str());
              *err = (const char*)strdup(msg); return false; }
    std::string header;
    int c;
    while ((c = fgetc(f)) != EOF && c != '\n') header.push_back((char)c);
    int got;
    char dt[32];
    char name[256];
    long long r = 0, cl = 0;
    if (sscanf(header.c_str(), "V1 %31s %lld %lld %255[^\n]", dt, &r, &cl, name) != 4 ||
        r <= 0 || cl <= 0 || (long long)r * cl > (1ll << 32)) {
        fclose(f);
        snprintf(msg, sizeof msg, "%s: bad header '%s'", file.c_str(), header.c_str());
        *err = (const char*)strdup(msg);
        return false;
    }
    *dtype = dt;
    *rows = (int)r;
    *cols = (int)cl;
    int bytes_per = (*dtype == "float32") ? 4 : 2;
    if (*dtype != "float32" && *dtype != "bfloat16" && *dtype != "float16") {
        fclose(f);
        snprintf(msg, sizeof msg, "%s: unsupported dtype %s", file.c_str(), dtype->c_str());
        *err = (const char*)strdup(msg);
        return false;
    }
    out->resize((size_t)r * cl * (bytes_per == 4 ? 2 : 1));
    size_t want = (size_t)r * cl * bytes_per;
    size_t gotb = fread(out->data(), 1, want, f);
    got = (gotb == want);
    fclose(f);
    if (!got) { *err = "short read"; return false; }
    if (bytes_per == 4) { /* fp32 landed in the u16 buffer: shift pairs down (out-of-gate
                             tensors are counted, not predicated; this keeps them loadable) */
        std::vector<uint16_t> v((size_t)r * cl);
        const uint32_t* p32 = (const uint32_t*)out->data();
        for (size_t i = 0; i < v.size(); ++i) v[i] = (uint16_t)(p32[i] >> 16);
        *out = v;
    }
    return true;
}

/* predicate pass fraction of one matrix's rows under (seg, W): the OPT fused kernel, the
 * verified §3.2 statistic + digits; a row passes iff its rowfail flag is 0 */
template <class T>
static double replay_pass_frac(const uint16_t* dPacked, int rows, int len, int seg, int W,
                               size_t smem) {
    float* damax;
    int* dL;
    unsigned char* dok;
    signed char* dq0;
    signed char* dq1;
    unsigned char* dfail;
    if (cudaMalloc((void**)&damax, (size_t)rows * 4) != cudaSuccess ||
        cudaMalloc((void**)&dL, (size_t)rows * 4) != cudaSuccess ||
        cudaMalloc((void**)&dok, (size_t)rows) != cudaSuccess ||
        cudaMalloc((void**)&dq0, (size_t)rows * len) != cudaSuccess ||
        cudaMalloc((void**)&dq1, seg >= 2 ? (size_t)rows * len : 1) != cudaSuccess ||
        cudaMalloc((void**)&dfail, (size_t)rows) != cudaSuccess) {
        printf("      replay: cudaMalloc failed (%d rows x %d)\n", rows, len);
        return -1.0;
    }
    cudaMemset(dfail, 0, (size_t)rows);
    k_fused16<T, 256, 0><<<rows, 256, smem>>>(dPacked, len, seg, W, damax, dL, dok, dq0,
                                              seg >= 2 ? dq1 : NULL, dfail, NULL);
    std::vector<unsigned char> fail((size_t)rows);
    cudaMemcpy(fail.data(), dfail, (size_t)rows, cudaMemcpyDeviceToHost);
    long long pass = 0;
    for (int i = 0; i < rows; ++i) pass += (fail[i] == 0);
    cudaFree(damax); cudaFree(dL); cudaFree(dok);
    cudaFree(dq0); cudaFree(dq1); cudaFree(dfail);
    return (double)pass / rows;
}

/* §3.7 rounding pass of one matrix's rows at (seg, W): the window cannot refuse, so the row
 * passes iff it is finite AND its MEASURED actual relative error r/amax (the exact max
 * residual the fused kernel reports) is within the budget. Every finite row's error is
 * appended to *errs (the corpus's error distribution); the return is the within-budget
 * fraction (1.0 = the whole matrix is servable at this segment count). */
template <class T>
static double replay_round_frac(const uint16_t* dPacked, int rows, int len, int seg, int W,
                                size_t smem, double budget, std::vector<double>* errs) {
    float* damax;
    int* dL;
    unsigned char* dok;
    signed char* dq0;
    signed char* dq1;
    unsigned char* dfail;
    double* dres;
    if (cudaMalloc((void**)&damax, (size_t)rows * 4) != cudaSuccess ||
        cudaMalloc((void**)&dL, (size_t)rows * 4) != cudaSuccess ||
        cudaMalloc((void**)&dok, (size_t)rows) != cudaSuccess ||
        cudaMalloc((void**)&dq0, (size_t)rows * len) != cudaSuccess ||
        cudaMalloc((void**)&dq1, seg >= 2 ? (size_t)rows * len : 1) != cudaSuccess ||
        cudaMalloc((void**)&dfail, (size_t)rows) != cudaSuccess ||
        cudaMalloc((void**)&dres, (size_t)rows * 8) != cudaSuccess) {
        printf("      replay: cudaMalloc failed (%d rows x %d)\n", rows, len);
        return -1.0;
    }
    cudaMemset(dfail, 0, (size_t)rows);
    k_fused16<T, 256, 1><<<rows, 256, smem>>>(dPacked, len, seg, W, damax, dL, dok, dq0,
                                              seg >= 2 ? dq1 : NULL, dfail, dres);
    std::vector<unsigned char> fail((size_t)rows);
    std::vector<float> amax((size_t)rows);
    std::vector<double> res((size_t)rows);
    cudaMemcpy(fail.data(), dfail, (size_t)rows, cudaMemcpyDeviceToHost);
    cudaMemcpy(amax.data(), damax, (size_t)rows * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(res.data(), dres, (size_t)rows * 8, cudaMemcpyDeviceToHost);
    long long pass = 0;
    for (int i = 0; i < rows; ++i) {
        double rel = (amax[i] > 0.0f) ? res[i] / (double)amax[i] : 0.0;
        errs->push_back(rel);
        pass += (fail[i] == 0 && rel <= budget);
    }
    cudaFree(damax); cudaFree(dL); cudaFree(dok);
    cudaFree(dq0); cudaFree(dq1); cudaFree(dfail); cudaFree(dres);
    return (double)pass / rows;
}

/* fp64 reference GEMM from PACKED u16 halves (the replay's inputs), pinned k-ascending order */
template <class T>
__global__ void k_ref16_f64(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
                            double* out, int m, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= m) return;
    const uint16_t* a = A + (long long)i * k;
    const uint16_t* bcol = B + (long long)j * k;
    double acc = 0.0;
    for (int l = 0; l < k; ++l) acc += T::f64(a[l]) * T::f64(bcol[l]);
    out[(long long)j * m + i] = acc;
}

/* per-row sum of |n| = |q0 + 256*q1| over the digit slices (the measured bound's SA/SB) */
__global__ void k_absn_sum(const signed char* q0, const signed char* q1, int len,
                           long long* out) {
    const long long row = blockIdx.x;
    const signed char* r0 = q0 + row * (long long)len;
    const signed char* r1 = q1 + row * (long long)len;
    long long s = 0;
    for (int i = threadIdx.x; i < len; i += blockDim.x) {
        long long n = (long long)r0[i] + 256ll * (long long)r1[i];
        s += (n < 0 ? -n : n);
    }
    __shared__ long long ss[256];
    ss[threadIdx.x] = s;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) ss[threadIdx.x] += ss[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[row] = ss[0];
}

/* §3.7 per-element bound check on a full output:
 *   |f64(out) - ref| <= sB*SB_j*rA_i + sA*SA_i*rB_j + 2K*rA_i*rB_j + ref_err_bound
 *                       (+ sA*sB*K*2^14 when the lo*lo term is dropped) + half an output ulp.
 * All of rA/rB/SA/SB/La/Lb are the MEASURED kernel outputs; ref_err_bound bounds the fp64
 * reference's own accumulation error (<= K^2 * 2^-53 * maxA * maxB, host-computed). */
template <class T>
__global__ void k_rq_bound_check(const uint16_t* __restrict__ outp, const double* __restrict__ ref,
                                 int m, int n, const int* __restrict__ La, const int* __restrict__ Lb,
                                 const double* __restrict__ resA, const double* __restrict__ resB,
                                 const long long* __restrict__ SA, const long long* __restrict__ SB,
                                 int k, int drop, double ref_err_bound, unsigned long long* viol_out,
                                 unsigned long long* ratiomax_bits) {
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (idx >= (long long)n * m) return;
    int i = (int)(idx % (long long)m);
    int j = (int)(idx / (long long)m);
    /* the comparison base is the exact path's output (want = the pinned epilogue on the fp64
     * reference); inf is clamped to the overflow threshold (rne overflows at 65520 for fp16,
     * 2^128 for bf16) — f64 of an inf pattern is not an output value */
    unsigned ob = outp[idx];
    unsigned wb = (unsigned)T::rne(ref[idx]);
    bool gotinf = T::IS_F16 ? ((ob & 0x7c00u) == 0x7c00u) : ((ob & 0x7f80u) == 0x7f80u);
    bool wantinf = T::IS_F16 ? ((wb & 0x7c00u) == 0x7c00u) : ((wb & 0x7f80u) == 0x7f80u);
    double thresh = T::IS_F16 ? 65520.0 : ldexp(1.0, 128);
    double clampg = gotinf ? ((ob & 0x8000u) ? -thresh : thresh) : T::f64(ob);
    double clampw = wantinf ? ((wb & 0x8000u) ? -thresh : thresh) : T::f64(wb);
    double err = fabs(clampg - clampw);
    double sA = ldexp(1.0, La[i]), sB = ldexp(1.0, Lb[j]);
    double bound = sB * (double)SB[j] * resA[i] + sA * (double)SA[i] * resB[j] +
                   2.0 * (double)k * resA[i] * resB[j] + ref_err_bound +
                   2.0 * T::ulp_at(fabs(clampw));
    if (drop) bound += sA * sB * (double)k * DGT_BOUND;
    bool viol = (err > bound);
    if (viol) atomicAdd(viol_out, 1ull);
    if (bound > 0.0) {
        double r = err / bound;
        /* the u64 bit pattern of a NONNEGATIVE double orders as the value: an integer max */
        double rp = r > 0.0 ? r : 0.0;
        unsigned long long bits;
        memcpy(&bits, &rp, 8);
        atomicMax(ratiomax_bits, bits);
    }
}

static const char* replay_class(bool a1, bool a2, bool b1, bool b2) {
    if (a1 && b1) return "1x1";
    if (a1 && b2) return "1x2";
    if (a2 && b1) return "2x1";
    if (a2 && b2) return "2x2";   /* v1 policy (§3.5): drop disabled -> FP32 fallback */
    return "fallback";
}
static int replay_class_idx(const char* c) {
    return !strcmp(c, "1x1") ? 0 : !strcmp(c, "1x2") ? 1 : !strcmp(c, "2x1") ? 2
           : !strcmp(c, "2x2") ? 3 : 4;
}
static const char* replay_class_name(int i) {
    static const char* names[6] = {"1x1", "1x2", "2x1", "2x2", "fallback", "fp32-out-of-gate"};
    return names[i];
}

/* measured e2e at a real captured shape: opt stat+quant on A and B at the class's segments,
 * the class's IGEMM count, the fast integer epilogue. m is padded up to %4 for the epilogue
 * (zero rows: they contribute nothing; <=3 extra rows out of ~1000). rq != 0 (§3.7): the
 * rounding kernels run instead, and a 2x2 class IS servable (the 3-IGEMM drop form, its bound
 * re-derived under rounding in §3.7). Returns the measured TOPS (<= 0 when skipped). */
static double replay_time_class(const LtCtx& lt, const uint16_t* hA, const uint16_t* hB,
                                int m, int n, int k, const char* cls, int rq) {
    if (cls[0] < '1' || cls[0] > '2' || (cls == std::string("2x2") && !rq)) {
        /* fallback / exact-mode 2x2: no exact int8 pipeline is served in v1 (§3.5, §4) —
         * nothing to time here; the fallback path IS the existing FP32 baseline (the
         * perf()/perf2() numbers); under the rounding amendment 2x2 serves (§3.7) */
        printf("      timing skipped for %s (%d,%d,%d): not a served config\n", cls, m, n, k);
        return -1.0;
    }
    int kA = cls[0] - '0';
    int kB = cls[2] - '0';
    int WA = (kA == 1) ? W_SEG1 : W_SEG2;
    int WB = (kB == 1) ? W_SEG1 : W_SEG2;
    if ((k % 4) != 0 || (m % 4) != 0) {
        printf("      timing skipped for %s (%d,%d,%d): shape not %%4\n", cls, m, n, k);
        return -1.0;
    }
    uint16_t *dA16, *dB16, *dout16;
    signed char *dqa0, *dqa1, *dqb0, *dqb1;
    int *dg[4], *dLa, *dLb;
    float *damaxA, *damaxB;
    unsigned char *dfa, *dfb, *dones;
    double *dresA, *dresB;
    long long mn = (long long)m * n;
    bool ok = true;
    #define RALLOC(P, SZ) do { if (cudaMalloc((void**)&(P), (SZ)) != cudaSuccess) ok = false; } while (0)
    RALLOC(dA16, (size_t)m * k * 2); RALLOC(dB16, (size_t)n * k * 2);
    RALLOC(dqa0, (size_t)m * k); RALLOC(dqa1, (size_t)m * k);
    RALLOC(dqb0, (size_t)n * k); RALLOC(dqb1, (size_t)n * k);
    for (int t = 0; t < 4; ++t) RALLOC(dg[t], (size_t)mn * 4);
    RALLOC(dLa, m * 4); RALLOC(dLb, n * 4);
    RALLOC(damaxA, m * 4); RALLOC(damaxB, n * 4);
    RALLOC(dfa, (size_t)m); RALLOC(dfb, (size_t)n); RALLOC(dones, (size_t)(m > n ? m : n));
    RALLOC(dout16, (size_t)mn * 2);
    RALLOC(dresA, (size_t)m * 8); RALLOC(dresB, (size_t)n * 8);
    if (!ok) {
        printf("      timing alloc failed for (%d,%d,%d)\n", m, n, k);
        return -1.0;
    }
    cudaMemcpy(dA16, hA, (size_t)m * k * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB16, hB, (size_t)n * k * 2, cudaMemcpyHostToDevice);
    cudaMemset(dones, 1, (size_t)(m > n ? m : n));
    const signed char* qa[2] = {dqa0, dqa1};
    const signed char* qb[2] = {dqb0, dqb1};
    int wsh_one[4] = {0, 8, 8, 16};
    int wsh_drop[4] = {8, 8, 16, 0}; /* 2x2-drop: (0,1),(1,0),(1,1) — the §3.7 2x2 form */
    bool drop2 = (kA == 2 && kB == 2);
    const int* wsh = drop2 ? wsh_drop : wsh_one;
    int ng = drop2 ? 3 : kA * kB;
    auto e2e = [&]() {
        if (rq) {
            k_fused16<F16, 256, 1><<<m, 256, 2 * k>>>(dA16, k, kA, WA, damaxA, dLa, dfa, dqa0,
                                                      kA >= 2 ? dqa1 : NULL, dfa, dresA);
            k_fused16<F16, 256, 1><<<n, 256, 2 * k>>>(dB16, k, kB, WB, damaxB, dLb, dfb, dqb0,
                                                      kB >= 2 ? dqb1 : NULL, dfb, dresB);
        } else {
            k_fused16<F16, 256, 0><<<m, 256, 2 * k>>>(dA16, k, kA, WA, damaxA, dLa, dfa, dqa0,
                                                      kA >= 2 ? dqa1 : NULL, dfa, NULL);
            k_fused16<F16, 256, 0><<<n, 256, 2 * k>>>(dB16, k, kB, WB, damaxB, dLb, dfb, dqb0,
                                                      kB >= 2 ? dqb1 : NULL, dfb, NULL);
        }
        int t = 0;
        for (int p = 0; p < kA; ++p)
            for (int q = 0; q < kB; ++q) {
                if (drop2 && p == 0 && q == 0) continue;
                const char* reason = "ok";
                lt_igemm(lt, m, n, k, qa[p], qb[q], dg[t], &reason);
                ++t;
            }
        combine_int_launch<F16>(dg[0], dg[1], dg[2], dg[3], wsh, ng, m, n, dLa, dLb, 0,
                                0, dones, dones, dout16);
    };
    e2e();
    perf_check("replay e2e");
    double ms = time_ms_median(5, 2, e2e);
    double tops = 2.0 * mn * k / (ms * 1e-3) / 1e12;
    printf("      MEASURED e2e %-9s (%d,%d,%d)%s: %8.3f ms  %6.2f TOPS\n", cls, m, n, k,
           rq ? " rq" : "", ms, tops);
    for (int t = 0; t < 4; ++t) cudaFree(dg[t]);
    cudaFree(dA16); cudaFree(dB16);
    cudaFree(dqa0); cudaFree(dqa1); cudaFree(dqb0); cudaFree(dqb1);
    cudaFree(dLa); cudaFree(dLb); cudaFree(damaxA); cudaFree(damaxB);
    cudaFree(dfa); cudaFree(dfb); cudaFree(dones); cudaFree(dout16);
    cudaFree(dresA); cudaFree(dresB);
    return tops;
}

/* §3.7 stage B1: 2x2-drop validation on a REAL captured pair — the whole pipeline (rounded
 * quantization at W2 both sides, the 3 IGEMMs of the drop form, the fast epilogue) against
 * the fp64 reference of the ORIGINAL halves, every output element checked against the
 * measured-residual bound (+ the re-derived dropped-term bound K*sA*sB*2^14 and the fp64
 * reference's own accumulation-error term). Returns violations (must be 0), or -1 when the
 * pair cannot serve 2x2 within the budget (not a validation candidate). */
static long long replay_drop_check(const LtCtx& lt, const uint16_t* hA, const uint16_t* hB,
                                   int m, int n, int k, double budget, double* ratio_max_out) {
    if ((k % 4) != 0 || (m % 4) != 0) return -1;
    long long mn = (long long)m * n;
    uint16_t *dA16, *dB16, *dout16;
    signed char *dqa0, *dqa1, *dqb0, *dqb1;
    int *dg[3], *dLa, *dLb;
    float *damaxA, *damaxB;
    unsigned char *dfa, *dfb, *dones;
    double *dresA, *dresB, *dref;
    long long *dsa, *dsb;
    unsigned long long *dviol, *dratio;
    bool ok = true;
    #define DALLOC(P, SZ) do { if (cudaMalloc((void**)&(P), (SZ)) != cudaSuccess) ok = false; } while (0)
    DALLOC(dA16, (size_t)m * k * 2); DALLOC(dB16, (size_t)n * k * 2);
    DALLOC(dqa0, (size_t)m * k); DALLOC(dqa1, (size_t)m * k);
    DALLOC(dqb0, (size_t)n * k); DALLOC(dqb1, (size_t)n * k);
    for (int t = 0; t < 3; ++t) DALLOC(dg[t], (size_t)mn * 4);
    DALLOC(dLa, m * 4); DALLOC(dLb, n * 4);
    DALLOC(damaxA, m * 4); DALLOC(damaxB, n * 4);
    DALLOC(dfa, (size_t)m); DALLOC(dfb, (size_t)n); DALLOC(dones, (size_t)(m > n ? m : n));
    DALLOC(dout16, (size_t)mn * 2);
    DALLOC(dresA, (size_t)m * 8); DALLOC(dresB, (size_t)n * 8);
    DALLOC(dref, (size_t)mn * 8);
    DALLOC(dsa, (size_t)m * 8); DALLOC(dsb, (size_t)n * 8);
    DALLOC(dviol, 8); DALLOC(dratio, 8);
    if (!ok) return -1;
    const unsigned long long zero_ratio = 0ull;
    cudaMemcpy(dA16, hA, (size_t)m * k * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB16, hB, (size_t)n * k * 2, cudaMemcpyHostToDevice);
    cudaMemset(dones, 1, (size_t)(m > n ? m : n));
    cudaMemset(dviol, 0, 8);
    cudaMemcpy(dratio, &zero_ratio, 8, cudaMemcpyHostToDevice);
    /* rounded quantization at the 2-seg window on both sides */
    k_fused16<BF16, 256, 1><<<m, 256, 2 * k>>>(dA16, k, 2, W_SEG2, damaxA, dLa, dfa, dqa0, dqa1,
                                               dfa, dresA);
    k_fused16<BF16, 256, 1><<<n, 256, 2 * k>>>(dB16, k, 2, W_SEG2, damaxB, dLb, dfb, dqb0, dqb1,
                                               dfb, dresB);
    perf_check("drop-check quant");
    std::vector<unsigned char> fa((size_t)m), fb((size_t)n);
    std::vector<float> xa((size_t)m), xb((size_t)n);
    std::vector<double> ra((size_t)m), rb((size_t)n);
    cudaMemcpy(fa.data(), dfa, (size_t)m, cudaMemcpyDeviceToHost);
    cudaMemcpy(fb.data(), dfb, (size_t)n, cudaMemcpyDeviceToHost);
    cudaMemcpy(xa.data(), damaxA, (size_t)m * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(xb.data(), damaxB, (size_t)n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ra.data(), dresA, (size_t)m * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(rb.data(), dresB, (size_t)n * 8, cudaMemcpyDeviceToHost);
    long long nfail = 0;
    double maxA = 0, maxB = 0;
    for (int i = 0; i < m; ++i) {
        nfail += fa[i];
        if (xa[i] > maxA) maxA = xa[i];
    }
    for (int j = 0; j < n; ++j) {
        nfail += fb[j];
        if (xb[j] > maxB) maxB = xb[j];
        if (rb[j] > budget * (double)xb[j]) nfail += 1; /* over budget: not a validation pair */
    }
    for (int i = 0; i < m; ++i)
        if (ra[i] > budget * (double)xa[i]) nfail += 1;
    if (nfail != 0) {
        for (int t = 0; t < 3; ++t) cudaFree(dg[t]);
        cudaFree(dA16); cudaFree(dB16); cudaFree(dqa0); cudaFree(dqa1); cudaFree(dqb0);
        cudaFree(dqb1); cudaFree(dLa); cudaFree(dLb); cudaFree(damaxA); cudaFree(damaxB);
        cudaFree(dfa); cudaFree(dfb); cudaFree(dones); cudaFree(dout16); cudaFree(dresA);
        cudaFree(dresB); cudaFree(dref); cudaFree(dsa); cudaFree(dsb); cudaFree(dviol);
        cudaFree(dratio);
        return -1;
    }
    /* the drop form: terms (0,1), (1,0), (1,1) */
    const signed char* qa[2] = {dqa0, dqa1};
    const signed char* qb[2] = {dqb0, dqb1};
    int t = 0;
    for (int p = 0; p < 2; ++p)
        for (int q = 0; q < 2; ++q) {
            if (p == 0 && q == 0) continue;
            const char* reason = "ok";
            cublasStatus_t s = lt_igemm(lt, m, n, k, qa[p], qb[q], dg[t], &reason);
            if (s != CUBLAS_STATUS_SUCCESS) {
                printf("      drop-check: Lt refused (%d,%d,%d) term(%d,%d): %s\n", m, n, k, p, q,
                       reason);
                t = -1;
                break;
            }
            ++t;
        }
    unsigned long long viol = (unsigned long long)-1ll;
    if (t == 3) {
        int wsh_drop[4] = {8, 8, 16, 0};
        combine_int_launch<BF16>(dg[0], dg[1], dg[2], dg[2], wsh_drop, 3, m, n, dLa, dLb, 0, 0,
                                 dones, dones, dout16);
        perf_check("drop-check combine");
        k_absn_sum<<<m, 256>>>(dqa0, dqa1, k, dsa);
        k_absn_sum<<<n, 256>>>(dqb0, dqb1, k, dsb);
        dim3 g((m + 255) / 256, n);
        k_ref16_f64<BF16><<<g, 256>>>(dA16, dB16, dref, m, n, k);
        perf_check("drop-check ref");
        /* the fp64 reference's own accumulation error: <= K^2 * 2^-53 * maxA * maxB */
        double ref_err = (double)k * (double)k * ldexp(1.0, -53) * (double)maxA * (double)maxB;
        long long nel = (long long)m * n;
        k_rq_bound_check<BF16><<<(int)((nel + 255) / 256), 256>>>(
            dout16, dref, m, n, dLa, dLb, dresA, dresB, dsa, dsb, k, 1, ref_err, dviol, dratio);
        perf_check("drop-check bound");
        cudaMemcpy(&viol, dviol, 8, cudaMemcpyDeviceToHost);
        unsigned long long rbits = 0;
        cudaMemcpy(&rbits, dratio, 8, cudaMemcpyDeviceToHost);
        double rmax;
        memcpy(&rmax, &rbits, 8);
        if (rmax > *ratio_max_out) *ratio_max_out = rmax;
        printf("      DROP-BOUND (%d,%d,%d) rq: %lld elements, %llu bound violations, max "
               "err/bound %.4g (budget %g)\n",
               m, n, k, nel, viol, rmax, budget);
    }
    for (int tt = 0; tt < 3; ++tt) cudaFree(dg[tt]);
    cudaFree(dA16); cudaFree(dB16); cudaFree(dqa0); cudaFree(dqa1); cudaFree(dqb0);
    cudaFree(dqb1); cudaFree(dLa); cudaFree(dLb); cudaFree(damaxA); cudaFree(damaxB);
    cudaFree(dfa); cudaFree(dfb); cudaFree(dones); cudaFree(dout16); cudaFree(dresA);
    cudaFree(dresB); cudaFree(dref); cudaFree(dsa); cudaFree(dsb); cudaFree(dviol);
    cudaFree(dratio);
    return (long long)viol;
}

static void replay(const LtCtx& lt, const char* dir) {
    printf("\n==== replay of captured tensors (§7): %s ====\n", dir);
    FILE* f = fopen((std::string(dir) + "/manifest.jsonl").c_str(), "r");
    if (!f) {
        printf("FAIL  replay: no manifest.jsonl in %s\n", dir);
        ++g_failures;
        return;
    }
    char line[2048];
    /* per-prefix aggregation (all calls, shared-x or not) */
    struct PrefixAgg {
        std::string prefix, role;
        int calls = 0;
        double a1 = 0, a2 = 0, b1 = 0, b2 = 0;
    };
    std::vector<PrefixAgg> aggs;
    std::vector<std::array<int, 4>> timedc;
    while (fgets(line, sizeof line, f)) {
        std::string s(line);
        std::string t, dtype, afile, bfile, prefix, role, ms, ks, ns, sh;
        if (!json_field(s, "t", &t) || t != "pair") continue;
        json_field(s, "dtype", &dtype);
        json_field(s, "prefix", &prefix);
        json_field(s, "role", &role);
        json_field(s, "a", &afile);
        json_field(s, "b", &bfile);
        json_field(s, "m", &ms);
        json_field(s, "k", &ks);
        json_field(s, "n", &ns);
        std::string fwd_s("0");
        json_field(s, "fwd", &fwd_s);
        std::string shared_s("0");
        json_field(s, "a_shared", &shared_s);
        bool shared = (shared_s == "1" || shared_s == "true");
        if (dtype != "bfloat16" && dtype != "float16" && dtype != "float32") continue;
        int m = atoi(ms.c_str()), k = atoi(ks.c_str()), n = atoi(ns.c_str());
        if (m <= 0 || k <= 0 || n <= 0) continue;
        if (dtype == "float32") { /* out-of-gate population (FULLOPT path) */
            int idx = 5;
            g_replay_calls[idx] += 1;
            g_replay_flops[idx] += 2.0 * (double)m * n * k;
            continue;
        }
        std::vector<uint16_t> A, B;
        int am = 0, ak = 0, bm = 0, bk = 0;
        std::string adt, bdt;
        const char* err = NULL;
        if (!load_capture_tensor(dir, afile, &A, &am, &ak, &adt, &err)) {
            printf("      replay: skipping pair %s: A: %s\n", prefix.c_str(), err);
            continue;
        }
        if (!load_capture_tensor(dir, bfile, &B, &bm, &bk, &bdt, &err)) {
            printf("      replay: skipping pair %s: B: %s\n", prefix.c_str(), err);
            continue;
        }
        if (ak != k || bk != k || am != m || bm != n || adt != bdt) {
            printf("      replay: skipping pair %s: shape mismatch A(%d,%d %s) B(%d,%d %s) "
                   "manifest (%d,%d,%d)\n", prefix.c_str(), am, ak, adt.c_str(), bm, bk,
                   bdt.c_str(), m, k, n);
            continue;
        }
        uint16_t *dA16, *dB16;
        if (cudaMalloc((void**)&dA16, A.size() * 2) != cudaSuccess ||
            cudaMalloc((void**)&dB16, B.size() * 2) != cudaSuccess) {
            printf("      replay: cudaMalloc failed, stopping\n");
            break;
        }
        cudaMemcpy(dA16, A.data(), A.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dB16, B.data(), B.size() * 2, cudaMemcpyHostToDevice);
        size_t smem = 2 * (size_t)k;
        double a1, a2, b1, b2;
        if (g_rq) {
            /* §3.7 stage B1: the rounding predicate — the window cannot refuse, the decision
             * is the MEASURED row/col actual error r/amax vs the budget; every finite row's
             * error feeds the corpus's per-(side, seg) distribution */
            std::vector<double> ea1, ea2, eb1, eb2;
            a1 = replay_round_frac<BF16>(dA16, m, k, 1, W_SEG1, smem, g_budget, &ea1);
            a2 = replay_round_frac<BF16>(dA16, m, k, 2, W_SEG2, smem, g_budget, &ea2);
            b1 = replay_round_frac<BF16>(dB16, n, k, 1, W_SEG1, smem, g_budget, &eb1);
            b2 = replay_round_frac<BF16>(dB16, n, k, 2, W_SEG2, smem, g_budget, &eb2);
            if (a1 < 0 || a2 < 0 || b1 < 0 || b2 < 0) {
                cudaFree(dA16);
                cudaFree(dB16);
                break;
            }
            g_rq_corpus_err[0][0].insert(g_rq_corpus_err[0][0].end(), ea1.begin(), ea1.end());
            g_rq_corpus_err[0][1].insert(g_rq_corpus_err[0][1].end(), ea2.begin(), ea2.end());
            g_rq_corpus_err[1][0].insert(g_rq_corpus_err[1][0].end(), eb1.begin(), eb1.end());
            g_rq_corpus_err[1][1].insert(g_rq_corpus_err[1][1].end(), eb2.begin(), eb2.end());
            g_rq_corpus_rows[0][0] += m;
            g_rq_corpus_rows[0][1] += m;
            g_rq_corpus_rows[1][0] += n;
            g_rq_corpus_rows[1][1] += n;
        } else {
            a1 = replay_pass_frac<BF16>(dA16, m, k, 1, W_SEG1, smem);
            a2 = replay_pass_frac<BF16>(dA16, m, k, 2, W_SEG2, smem);
            b1 = replay_pass_frac<BF16>(dB16, n, k, 1, W_SEG1, smem);
            b2 = replay_pass_frac<BF16>(dB16, n, k, 2, W_SEG2, smem);
        }
        cudaFree(dA16);
        cudaFree(dB16);
        if (a1 < 0 || a2 < 0 || b1 < 0 || b2 < 0) break;
        const char* cls = replay_class(a1 >= 1.0, a2 >= 1.0, b1 >= 1.0, b2 >= 1.0);
        /* the shim decides per whole matrix (§4: any side over budget -> FP32 path): a side
         * "passes" a window iff EVERY row/col passes, hence >= 1.0. Under the rounding
         * amendment (rq) the 2x2 class IS servable (the 3-IGEMM drop form, §3.7). */
        int idx = replay_class_idx(cls);
        g_replay_calls[idx] += 1;
        g_replay_flops[idx] += 2.0 * (double)m * n * k;
        ReplayRec r;
        r.prefix = prefix; r.role = role; r.dtype = dtype; r.cls = cls;
        r.m = m; r.k = k; r.n = n; r.fwd = atoi(fwd_s.c_str());
        r.a1 = a1; r.a2 = a2; r.b1 = b1; r.b2 = b2; r.shared = shared;
        g_replay.push_back(r);
        /* per-prefix aggregate (all calls, shared or not) */
        bool found = false;
        for (PrefixAgg& p : aggs)
            if (p.prefix == prefix && p.role == role) {
                p.calls += 1;
                p.a1 += a1; p.a2 += a2; p.b1 += b1; p.b2 += b2;
                found = true;
                break;
            }
        if (!found) {
            PrefixAgg p;
            p.prefix = prefix; p.role = role; p.calls = 1;
            p.a1 = a1; p.a2 = a2; p.b1 = b1; p.b2 = b2;
            aggs.push_back(p);
        }
        std::printf("  %-42s %5dx%-5dx%-5d %s A1=%.3f A2=%.3f B1=%.3f B2=%.3f -> %-8s%s\n",
                    prefix.c_str(), m, n, k, dtype.c_str(), a1, a2, b1, b2, cls,
                    shared ? " (shared-x)" : "");
        /* measured e2e once per (shape, class); its TOPS supersede the perf2 constants below */
        std::array<int, 4> key = {m, n, k, idx};
        bool timed_already = false;
        for (auto& t4 : timedc)
            if (t4 == key) { timed_already = true; break; }
        if (!timed_already && timedc.size() < 16) {
            timedc.push_back(key);
            double tops = replay_time_class(lt, A.data(), B.data(), m, n, k, cls, g_rq ? 1 : 0);
            if (tops > 0) {
                MeasCls mc;
                mc.m = m; mc.n = n; mc.k = k; mc.idx = idx; mc.tops = tops;
                g_replay_meas.push_back(mc);
            }
        }
        /* §3.7 stage B1: the 2x2-drop empirical bound on real data (up to 4 pairs) */
        if (g_rq && !strcmp(cls, "2x2") && g_rq_drop_pairs < 4) {
            long long v = replay_drop_check(lt, A.data(), B.data(), m, n, k, g_budget,
                                            &g_rq_drop_ratio_max);
            if (v >= 0) {
                ++g_rq_drop_pairs;
                g_rq_drop_elems += (long long)m * n;
                g_rq_drop_viol += v;
            }
        }
    }
    fclose(f);
    printf("\n  -- per-prefix aggregation (distinct tensors incl. shared-x calls) --\n");
    for (const PrefixAgg& p : aggs)
        printf("  %-42s calls=%-4d A1=%.3f A2=%.3f B1=%.3f B2=%.3f\n", p.prefix.c_str(),
               p.calls, p.a1 / p.calls, p.a2 / p.calls, p.b1 / p.calls, p.b2 / p.calls);
    /* §3.7 stage B1: the corpus's MEASURED actual error distributions, per side x segment */
    if (g_rq) {
        printf("\n  -- measured row-relative actual error r/amax over the corpus (budget %g) --\n",
               g_budget);
        const char* sides[2] = {"A", "B"};
        for (int side = 0; side < 2; ++side)
            for (int seg = 0; seg < 2; ++seg) {
                const std::vector<double>& v = g_rq_corpus_err[side][seg];
                if (v.empty()) continue;
                double mean = 0;
                for (double x : v) mean += x;
                mean /= (double)v.size();
                printf("  %s-side %d-seg: rows %8lld  err mean %.4g  p99 %.4g  max %.4g  "
                       "(worst-case s/(2*amax) bound %.4g)\n",
                       sides[side], seg + 1, (long long)v.size(), mean, p99_of(v),
                       *std::max_element(v.begin(), v.end()),
                       1.0 / (2.0 * (seg ? W_SEG2 : W_SEG1)));
            }
        if (g_rq_drop_pairs > 0)
            printf("  2x2-drop measured bound on real pairs: %lld pair(s), %lld output elements, "
                   "%lld violations, max err/bound %.4g\n",
                   g_rq_drop_pairs, g_rq_drop_elems, g_rq_drop_viol, g_rq_drop_ratio_max);
    }
    double flops_total = 0;
    long long calls_total = 0;
    for (int i = 0; i < 5; ++i) { flops_total += g_replay_flops[i]; calls_total += g_replay_calls[i]; }
    printf("\n  -- config mix over %lld half-precision calls (%.2f TFLOP total) --\n",
           calls_total, flops_total / 1e12);
    double wsum = 0, wflop = 0, flopsum = 0;
    double wsum_meas = 0, wflop_meas = 0, flopsum_meas = 0;
    for (int i = 0; i < 5; ++i) flopsum += g_replay_flops[i];
    for (int i = 0; i < 5; ++i) {
        if (g_replay_calls[i] == 0) continue;
        double callshare = 100.0 * g_replay_calls[i] / (calls_total ? calls_total : 1);
        double flopshare = 100.0 * g_replay_flops[i] / (flopsum ? flopsum : 1);
        double est = g_replay_tops[i];
        wsum += callshare / 100.0 * est;
        wflop += g_replay_flops[i] / (flopsum ? flopsum : 1) * est;
        printf("  %-9s calls %6lld (%5.2f%%)  FLOPs %10.2f TFLOP (%5.2f%%)  perf2-est %5.2f TOPS "
               "%s\n", replay_class_name(i), g_replay_calls[i], callshare,
               g_replay_flops[i] / 1e12, flopshare, est,
               est >= 10.0 ? "[>=10T]" : "[<10T]");
        /* measured supersession: real-shape e2e from replay_time_class for this class */
        double mf = 0, ms = 0;
        for (const ReplayRec& r : g_replay) {
            if (replay_class_idx(r.cls.c_str()) != i) continue;
            double cf = 2.0 * (double)r.m * r.n * r.k;
            for (const MeasCls& mc : g_replay_meas)
                if (mc.idx == i && mc.m == r.m && mc.n == r.n && mc.k == r.k) {
                    mf += cf;
                    ms += cf * mc.tops;
                    break;
                }
        }
        if (mf > 0) {
            flopsum_meas += mf;
            wflop_meas += ms;
            wsum_meas += callshare / 100.0 * (ms / mf);
            printf("           measured-shape supersede: %.2f%% of its FLOPs at measured mean "
                   "%5.2f TOPS%s\n",
                   100.0 * mf / (g_replay_flops[i] ? g_replay_flops[i] : 1), ms / mf,
                   ms / mf >= 10.0 ? " [>=10T]" : " [<10T]");
        }
    }
    printf("  implied mean throughput: %5.2f TOPS per call-weighted, %5.2f TOPS FLOP-weighted\n",
           wsum, wflop);
    if (flopsum_meas > 0)
        printf("  measured-shape mean (only shapes with a measured e2e): %5.2f TOPS FLOP-weighted, "
               "%5.2f TOPS call-weighted\n",
               wflop_meas / flopsum_meas, wsum_meas);
    printf("  calls served at >=10 TOPS: %lld of %lld (%.2f%% of calls, %.2f%% of FLOPs)\n",
           g_replay_calls[0], calls_total,
           100.0 * g_replay_calls[0] / (calls_total ? calls_total : 1),
           100.0 * g_replay_flops[0] / (flopsum ? flopsum : 1));
    if (g_replay_calls[5])
        printf("  OUT-OF-GATE (fp32, FULLOPT population): %lld calls, %.2f TFLOP — not "
               "run through the half-precision predicate\n",
               g_replay_calls[5], g_replay_flops[5] / 1e12);
    printf("  (per-config TOPS constants are the stage-1 perf2 measurements%s; measured "
           "real-shape e2e lines above supersede them where present)\n",
           g_rq ? "; under the rounding amendment the 2x2 constant is the served drop form"
                : "");
}


int main(int argc, char** argv) {
    const char* mode = "all";
    const char* json_path = NULL;
    const char* replay_dir = NULL;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "all") || !strcmp(argv[i], "claims") || !strcmp(argv[i], "perf") ||
            !strcmp(argv[i], "perf2") || !strcmp(argv[i], "probe") || !strcmp(argv[i], "selftest"))
            mode = argv[i];
        else if (!strcmp(argv[i], "replay")) {
            mode = argv[i];
            if (i + 1 < argc && argv[i + 1][0] != '-') replay_dir = argv[++i];
        } else if (!strcmp(argv[i], "--json") && i + 1 < argc)
            json_path = argv[++i];
        else {
            printf("usage: %s [all|claims|perf|perf2|probe|selftest|replay DIR] [--json PATH]\n"
                   "  env: OPT=1 (stage-1 kernels), OPT_ROUND=1 (§3.7 rounding mode; implies OPT),\n"
                   "       VF_INT8_ERR_BUDGET=x (per-row actual relative error budget; \"2^-14\" or\n"
                   "       a plain number; default 2^-14; 0 = exact predicate restored), NEGATIVE=1\n",
                   argv[0]);
            return 2;
        }
    }
    if (!strcmp(mode, "replay") && !replay_dir) {
        printf("usage: %s replay CAPTURE_DIR [--json PATH]\n", argv[0]);
        return 2;
    }
    const char* neg = getenv("NEGATIVE");
    g_negative = (neg && !strcmp(neg, "1"));
    const char* opt = getenv("OPT");
    g_opt = (opt && !strcmp(opt, "1"));
    const char* optr = getenv("OPT_ROUND");
    g_rq = (optr && !strcmp(optr, "1"));
    if (g_rq) g_opt = true; /* the rounding kernels ARE the stage-1 optimized kernels (§3.7) */
    g_budget = ldexp(1.0, -14); /* VF_INT8_ERR_BUDGET default: ~14-bit row-relative */
    const char* bud = getenv("VF_INT8_ERR_BUDGET");
    if (bud && *bud) {
        if (!strncmp(bud, "2^", 2))
            g_budget = ldexp(1.0, atoi(bud + 2));
        else
            g_budget = atof(bud);
    }
    if (g_budget < 0) g_budget = 0.0;
    if (g_rq) g_replay_tops[3] = 6.17; /* served 2x2 = the 3-IGEMM drop form; the 2026-12-04
                                        * perf2 minimum; measured real-shape lines supersede */

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        printf("no CUDA device visible\n");
        return 2;
    }
    int drv = 0;
    cudaDriverGetVersion(&drv);
    printf("int8_stage0 (stage-0 harness, docs/pascal-int8-gemm-design.md §3/§7) mode=%s%s%s%s "
           "(err budget %g)\n",
           mode, g_negative ? " NEGATIVE=1" : "", g_opt ? " OPT=1 (stage-1 kernels)" : "",
           g_rq ? " OPT_ROUND=1 (§3.7 rounding, measured-error service)" : "", g_budget);
    printf("device: %s sm_%d%d %d SMs, %d MiB, driver %d.%d, cuBLASLt %zu\n", prop.name,
           prop.major, prop.minor, prop.multiProcessorCount, (int)(prop.totalGlobalMem >> 20),
           drv / 1000, (drv % 1000) / 10, cublasLtGetVersion());

    CHECK(cublasLtCreate(&ltctx_g.lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
    if (cudaMalloc(&ltctx_g.ws, ltctx_g.ws_size) != cudaSuccess) {
        printf("workspace alloc failed\n");
        return 2;
    }

    selftest(ltctx_g);
    if (!strcmp(mode, "selftest")) goto report;
    if (!strcmp(mode, "all") || !strcmp(mode, "claims")) {
        printf("\n==== distribution sweep (§3.6 classes x configs, fp16 and bf16) ====\n");
        for (int d = 0; d < D_COUNT; ++d) {
            run_sweep<F16>(d, ltctx_g);
            run_sweep<BF16>(d, ltctx_g);
        }
        kbound_test(ltctx_g);
    }
    if (!strcmp(mode, "all") || !strcmp(mode, "claims") || !strcmp(mode, "probe")) probe(ltctx_g);
    if (!strcmp(mode, "all") || !strcmp(mode, "perf")) perf();
    if (!strcmp(mode, "perf2")) perf2();
    if (!strcmp(mode, "replay")) replay(ltctx_g, replay_dir);

report:
    finalize_claims();
    printf("\n==== summary ====\n");
    for (const Claim& c : g_claims)
        printf("%s  %-14s %s\n", c.measured ? "DATA" : (c.pass ? "PASS" : "FAIL"), c.id.c_str(),
               c.desc.c_str());
    if (json_path) print_json(json_path);
    cublasLtDestroy(ltctx_g.lt);
    const long long n_claim_fail = (long long)std::count_if(
        g_claims.begin(), g_claims.end(), [](const Claim& c) { return !c.measured && !c.pass; });
    if (g_failures || n_claim_fail) {
        printf("FAIL  int8-stage0 (%d harness failures; %zu claims, %lld failed)\n", g_failures,
               g_claims.size(), n_claim_fail);
        return 1;
    }
    if (g_negative) {
        bool negok = false;
        for (const Claim& c : g_claims)
            if (c.id == "NEG-ctrl" && c.pass) negok = true;
        if (negok) {
            printf("ok int8-stage0 (negative control: corruption detected as it must be)\n");
            return 0;
        }
        return 3;
    }
    printf("ok int8-stage0\n");
    return 0;
}
