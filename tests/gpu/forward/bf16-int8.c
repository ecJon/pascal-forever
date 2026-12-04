/* GPU correctness test of the Pascal (sm_61) adaptive int8-slice path (VF_INT8_GEMM=adaptive,
 * crates/vf-fwdgen/bf16tc/runtime.c).
 *
 * Every call the path serves is compared BIT FOR BIT against a host replica of its arithmetic:
 * int8_slice.h's rounding quantization (the same file the runtime's kernels compile), the exact
 * int64 sums of the digit slices that the int32 IGEMM computes (K <= VF_I8_MAX_K keeps them exact,
 * design doc section 3.3), and the pinned fp64 epilogue (design doc section 3.4). The replica
 * makes the same decision the runtime makes (k in {1, 2} per side, from the measured per-vector
 * error against VF_INT8_ERR_BUDGET), so a mismatch anywhere — digits, scales, configuration,
 * weights, epilogue order, rounding — is a FAIL. Calls served over the exact product are also
 * checked against the amendment's per-element bound (design doc section 3.7).
 *
 * With EXPECT_SERVED=0 (or under VF_SAFE=1) the run verifies the path serves nothing: every call
 * it would serve is forwarded (counted, reason R_SAFE) or taken by the fp32 path, and no output is
 * checked here (the fp32 path's correctness is bf16-fp32.c's). With VF_INT8_ERR_BUDGET=0 the
 * exact policy runs: only residual-0 vectors serve, and their output is the exact path's bit for
 * bit (which the replica checks).
 *
 * Skipped (prints ok) on a GPU that is not sm_61: the path is Pascal's.
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../forward/int8_slice.h"
#include "../../../crates/vf-fwdgen/bf16tc/abi.h" /* VF_I8_HIST */

enum {
    R_TYPES, R_ALGO, R_BATCH, R_RANGE, R_SHAPE, R_ARGS, R_DOMAIN, R_SEQ, R_BUILD, R_K, R_SHORT_K, R_SAFE, R_LAYOUT,
    R_TALL, R_WIDE, R_HANDLE, R_CONTEXT, R_MATH, R_POINTER, R_ALPHA0, R_ALIAS, R_LTATTR, R_PLAN, R_CAPTURED, R_ALLOC,
    R_LAUNCH, R_I8_DATA, R_I8_LT, R_I8_SHAPE, R_N
};
enum { API_GEMMEX, API_GEMMEX64, API_SB, API_SB64, API_LT };

static int failures;
#define CHECK(cond, ...)                                        \
    do {                                                        \
        if (!(cond)) {                                          \
            printf("FAIL  %s:%d: ", __FILE__, __LINE__);        \
            printf(__VA_ARGS__);                                \
            printf("\n");                                       \
            ++failures;                                         \
        }                                                       \
    } while (0)

static int (*rt_counters)(int api, unsigned long long *out, int n);
static int (*rt_i8)(long long *out, int n);
static int counters; /* the runtime exports the test counters (the test build does; the release does not) */

static void find_runtime(void)
{
    void *rt = dlopen("libvf_cublas_bf16.so", RTLD_NOW | RTLD_NOLOAD);
    if (rt) {
        *(void **)&rt_counters = dlsym(rt, "vf_bf16_test_counters");
        *(void **)&rt_i8 = dlsym(rt, "vf_bf16_test_i8");
    }
}

typedef struct {
    unsigned long long v[8 + R_N];
} Counts;

static Counts get_counts(int api)
{
    Counts c;
    memset(&c, 0, sizeof c);
    if (rt_counters) rt_counters(api, c.v, 8 + R_N);
    return c;
}
static unsigned long long i8_delta(const Counts *a, const Counts *b) { return b->v[7 + R_N] - a->v[7 + R_N]; }
static unsigned long long fp32_delta(const Counts *a, const Counts *b) { return b->v[6 + R_N] - a->v[6 + R_N]; }
static unsigned long long fwd_delta(const Counts *a, const Counts *b, int r) { return b->v[4 + r] - a->v[4 + r]; }

static long long g_cfg0[4], g_cfg1[4]; /* the configuration histogram around a case */
static long long g_budget;             /* the runtime's budget (log2, or -1000) as the test reads it */

static void read_i8(long long *out)
{
    memset(out, 0, 16 * sizeof *out);
    if (rt_i8) rt_i8(out, 9 + VF_I8_HIST);
}

/* The budget as the environment says it (the same grammar the runtime accepts): the replica of a
 * release runtime (no test exports) reads it here, since it cannot read the runtime's own. */
static int budget_from_env(void)
{
    const char *v = getenv("VF_INT8_ERR_BUDGET");
    if (!v || !*v || !strcmp(v, "adaptive") || !strcmp(v, "1")) return -14;
    if (!strcmp(v, "0")) return -1000;
    if (!strncmp(v, "2^-", 3)) {
        const long k = atol(v + 3);
        if (k >= 1 && k <= 60) return -(int)k;
    }
    return -14;
}

/* ---- the host replica of the path's arithmetic ------------------------------------------- */

typedef struct {
    int is_f16;
    int R, k;
    long long vstride, lstride;
    const uint16_t *x; /* bits; element l of vector v at x[v * vstride + l * lstride] */
    /* both windows, every vector */
    signed char *q0, *q1, *r0;
    int *L2, *L1;
    unsigned long long *key1, *key2; /* the max residual key per vector, both windows */
    unsigned char *fin;              /* the finite flag per vector */
    int fail1, fail2;                /* the vectors over the budget, both windows (the kernel's counts) */
} Side;

static void side_make(Side *s, int is_f16, int R, int k, long long vstride, long long lstride, const uint16_t *x)
{
    memset(s, 0, sizeof *s);
    s->is_f16 = is_f16;
    s->R = R;
    s->k = k;
    s->vstride = vstride;
    s->lstride = lstride;
    s->x = x;
    s->q0 = calloc((size_t)R * k, 1);
    s->q1 = calloc((size_t)R * k, 1);
    s->r0 = calloc((size_t)R * k, 1);
    s->L2 = calloc((size_t)R, sizeof(int));
    s->L1 = calloc((size_t)R, sizeof(int));
    s->key1 = calloc((size_t)R, sizeof(unsigned long long));
    s->key2 = calloc((size_t)R, sizeof(unsigned long long));
    s->fin = calloc((size_t)R, 1);
}

static void side_free(Side *s)
{
    free(s->q0);
    free(s->q1);
    free(s->r0);
    free(s->L2);
    free(s->L1);
    free(s->key1);
    free(s->key2);
    free(s->fin);
}

/* The budget's limit for one vector: key(amax) - (|budget| << 30), as the kernel computes it. */
static unsigned long long budget_limit(unsigned long long amaxkey, int budget)
{
    return amaxkey - ((unsigned long long)(unsigned)(-budget) << 30);
}

/* The quantization of every vector, both windows, and the measured residual keys: the kernel's
 * i8_quant_seg on the host (int8_slice.h's functions directly). */
static void side_quant(Side *s, int budget)
{
    const int is_f16 = s->is_f16;
    s->fail1 = s->fail2 = 0;
    for (int v = 0; v < s->R; ++v) {
        unsigned maxbits = 0;
        unsigned fin = 1;
        for (int l = 0; l < s->k; ++l) {
            const unsigned b = s->x[(long long)v * s->vstride + (long long)l * s->lstride];
            const unsigned m = b & 0x7fffu;
            if (!m) continue;
            fin &= is_f16 ? (unsigned)finite_f16(b) : (unsigned)finite_bf16(b);
            if (m > maxbits) maxbits = m;
        }
        s->fin[v] = (unsigned char)fin;
        const int L2 = maxbits ? (is_f16 ? i8_rq_scale_f16(maxbits, I8_W_SEG2) : i8_rq_scale_bf16(maxbits, I8_W_SEG2))
                               : 0;
        const int L1 = maxbits ? (is_f16 ? i8_rq_scale_f16(maxbits, I8_W_SEG1) : i8_rq_scale_bf16(maxbits, I8_W_SEG1))
                               : 0;
        s->L2[v] = L2;
        s->L1[v] = L1;
        /* amax's key (the kernels' i8_amax_key) */
        unsigned M = 0;
        int ex = 0;
        if (is_f16) {
            const unsigned e = (maxbits >> 10) & 0x1fu;
            M = e ? (1024u | (maxbits & 0x3ffu)) : (maxbits & 0x3ffu);
            ex = e ? (int)e - 25 : -24;
        } else {
            const unsigned e = (maxbits >> 7) & 0xffu;
            M = e ? (128u | (maxbits & 0x7fu)) : (maxbits & 0x7fu);
            ex = e ? (int)e - 134 : -133;
        }
        const unsigned long long amaxk = M ? i8_rq_reskey((int)M, ex) : 0ull;
        unsigned long long k1 = 0, k2 = 0;
        unsigned qfail = 0;
        for (int l = 0; l < s->k; ++l) {
            const unsigned b = s->x[(long long)v * s->vstride + (long long)l * s->lstride];
            int d0, d1, rm2, re2, s0, s1, rm1, re1;
            qfail |= (unsigned)(is_f16 ? i8_rq_digits_f16(b, L2, I8_W_SEG2, &d0, &d1, &rm2, &re2)
                                       : i8_rq_digits_bf16(b, L2, I8_W_SEG2, &d0, &d1, &rm2, &re2));
            (void)(is_f16 ? i8_rq_digits_f16(b, L1, I8_W_SEG1, &s0, &s1, &rm1, &re1)
                          : i8_rq_digits_bf16(b, L1, I8_W_SEG1, &s0, &s1, &rm1, &re1));
            s->q0[(long long)v * s->k + l] = (signed char)d0;
            s->q1[(long long)v * s->k + l] = (signed char)d1;
            s->r0[(long long)v * s->k + l] = (signed char)s0;
            const unsigned long long kk2 = i8_rq_reskey(rm2, re2);
            const unsigned long long kk1 = i8_rq_reskey(rm1, re1);
            if (kk2 > k2) k2 = kk2;
            if (kk1 > k1) k1 = kk1;
        }
        s->key1[v] = k1;
        s->key2[v] = k2;
        const int served1 = (int)fin && (budget <= -1000 ? k1 == 0ull : k1 <= budget_limit(amaxk, budget));
        const int served2 = (int)fin && !qfail && (budget <= -1000 ? k2 == 0ull : k2 <= budget_limit(amaxk, budget));
        if (!served1) ++s->fail1;
        if (!served2) ++s->fail2;
        /* a refused vector's slices are zero, as the kernel zeroes them */
        if (!served2)
            for (int l = 0; l < s->k; ++l) s->q0[(long long)v * s->k + l] = s->q1[(long long)v * s->k + l] = 0;
        if (!served1)
            for (int l = 0; l < s->k; ++l) s->r0[(long long)v * s->k + l] = 0;
    }
}

/* The runtime's decision on this data: 0 when the side refuses (the call goes back). */
static int side_k(const Side *s)
{
    return s->fail1 == 0 ? 1 : s->fail2 == 0 ? 2 : 0;
}

/* The value of one half bit pattern, exact in fp64. */
static double bits_val(int is_f16, unsigned b)
{
    return is_f16 ? f64_f16(b) : f64_bf16(b);
}

/* The pinned fp64 epilogue (design doc 3.4): v = alpha * (sc * D) (+ 0 without a bias), then
 * beta * C, then the bias, one rounding to the output dtype. */
static unsigned short pinned_epi(double D, double sc, float alpha, float beta, int readc, double cval,
                                 int has_bias, double bias, int out_f16)
{
    double v = (double)alpha * (sc * D);
    if (!has_bias) v += 0.0;
    if (readc) v += (double)beta * cval;
    if (has_bias) v += bias;
    return out_f16 ? (unsigned short)rne_f16(v) : (unsigned short)rne_bf16(v);
}

/* The bound of design doc 3.7 for one output element of a served configuration (the dropped term
 * of 2x2 included), without the 2 ulp of the epilogue's rounding, which the caller adds. */
static double i8_bound(const Side *A, const Side *B, int kA, int kB, int i, int j, long long K)
{
    const int winA = kA == 1, winB = kB == 1; /* window 0: one segment (r0/L1), 1: two (q0q1/L2) */
    double SA = 0.0, SB = 0.0;
    for (int l = 0; l < A->k; ++l) {
        const int qa = winA ? A->r0[(long long)i * A->k + l]
                            : (A->q0[(long long)i * A->k + l] + 256 * A->q1[(long long)i * A->k + l]);
        SA += fabs((double)qa);
    }
    for (int l = 0; l < B->k; ++l) {
        const int qb = winB ? B->r0[(long long)j * B->k + l]
                            : (B->q0[(long long)j * B->k + l] + 256 * B->q1[(long long)j * B->k + l]);
        SB += fabs((double)qb);
    }
    const unsigned long long keyA = winA ? A->key1[i] : A->key2[i];
    const unsigned long long keyB = winB ? B->key1[j] : B->key2[j];
    const double rA = keyA ? i8_rq_reskey_value(keyA) : 0.0;
    const double rB = keyB ? i8_rq_reskey_value(keyB) : 0.0;
    const double sA = ldexp(1.0, winA ? A->L1[i] : A->L2[i]);
    const double sB = ldexp(1.0, winB ? B->L1[j] : B->L2[j]);
    double bound = sB * SB * rA + sA * SA * rB + 2.0 * (double)K * rA * rB;
    if (kA == 2 && kB == 2) bound += sA * sB * (double)K * 16384.0; /* the dropped lo-lo product's bound */
    return bound;
}

/* One ulp of the output dtype at v (0 when v is 0: any bound covers it). */
static double half_ulp(int out_f16, double v)
{
    if (v == 0.0) return 0.0;
    int e = 0;
    frexp(fabs(v), &e);
    return ldexp(1.0, e - (out_f16 ? 11 : 8));
}

/* The operands and the expectation of one case. */
typedef struct {
    int ta, tb;
    int m, n, k;
    int f16;          /* the operands; C/D are fp16 when out_f16, bf16 when not */
    int out_f16;
    float alpha, beta;
    int has_bias, bias_f32;
    int exact_data;   /* 1: the operands sit on the one-segment grid (k = 1, residual 0);
                       * 2: gaussian data with sparse 12x outliers - the shape of the real
                       * activations whose acceptance run caught the 2x2 drop form */
    int check;        /* 1: served and bit-checked against the replica; 0: counters only */
    int expect_cfg;   /* 0: no assertion, 11/12/21/22 */
    const char *tag;
} Case;

static uint16_t rand_bits(uint32_t *st, int is_f16, float scale)
{
    *st = *st * 1664525u + 1013904223u;
    const float f = ((float)(int32_t)(*st >> 8) / 8388608.0f) * scale;
    if (is_f16) return (uint16_t)rne_f16((double)f);
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/* The device buffers of a case (freed by case_free). */
typedef struct {
    uint16_t *hA, *hB;
    void *hC, *hOut, *hBias;
    void *dA, *dB, *dC, *dD, *dBias;
    size_t szA, szB, szC;
} Bufs;

static void case_make(const Case *c, Bufs *b)
{
    const int is_f16 = c->f16;
    b->szA = (size_t)c->m * c->k * 2;
    b->szB = (size_t)c->n * c->k * 2;
    b->szC = (size_t)c->m * c->n * (c->out_f16 ? 2 : 2);
    b->hA = calloc(1, b->szA);
    b->hB = calloc(1, b->szB);
    b->hC = calloc(1, b->szC);
    b->hOut = calloc(1, b->szC);
    b->hBias = NULL;
    uint32_t st = 777u + (uint32_t)(c->m * 31 + c->n * 17 + c->k * 7 + c->exact_data * 3 + c->ta + 5 * c->tb);
    for (long long i = 0; i < (long long)c->m * c->k; ++i) {
        if (c->exact_data == 1) {
            /* small integers: on every vector's rounding grid in both windows (residual 0), so
             * the exact policy serves and both windows' digits agree; |q| <= 9 also keeps every
             * exact product of k = 640 inside the fp16 range, so the amendment's bound (which
             * compares against the exact product, not the served output) is representable */
            const int q = (int)(st % 19u) - 9;
            st = st * 1664525u + 1013904223u;
            b->hA[i] = (uint16_t)rne_bf16((double)q);
        } else if (c->exact_data == 2) {
            /* gaussian with sparse 64x outliers: the two-segment scale is set by the outliers
             * (~128x the typical element), so typical digits straddle the 256-boundary of the
             * signed split - the shape of real activations that made the 3-IGEMM drop form's
             * error comparable to the signal (the live run's structured garbage) */
            double g = (double)(int32_t)(st >> 9) / 1048576.0 - 1.0; /* [-1, 1) */
            st = st * 1664525u + 1013904223u;
            if ((st >> 4) % 512u == 0) g *= 64.0;
            g *= 0.25;
            b->hA[i] = is_f16 ? (uint16_t)rne_f16(g) : (uint16_t)rne_bf16(g);
        } else {
            b->hA[i] = rand_bits(&st, is_f16, 0.2f);
        }
    }
    for (long long i = 0; i < (long long)c->n * c->k; ++i) {
        if (c->exact_data == 1) {
            const int q = (int)(st % 19u) - 9;
            st = st * 1664525u + 1013904223u;
            b->hB[i] = (uint16_t)rne_bf16((double)q);
        } else if (c->exact_data == 2) {
            double g = (double)(int32_t)(st >> 9) / 1048576.0 - 1.0;
            st = st * 1664525u + 1013904223u;
            if ((st >> 4) % 512u == 0) g *= 12.0;
            g *= 0.5;
            b->hB[i] = is_f16 ? (uint16_t)rne_f16(g) : (uint16_t)rne_bf16(g);
        } else {
            b->hB[i] = rand_bits(&st, is_f16, 0.2f);
        }
    }
    /* C and the default-type bias hold bits of the OUTPUT's type (what the calls and the runtime
     * read), whatever the operands' type is */
    if (c->beta != 0.0f)
        for (long long i = 0; i < (long long)c->m * c->n; ++i)
            ((uint16_t *)b->hC)[i] = rand_bits(&st, c->out_f16, 0.5f);
    if (c->has_bias) {
        b->hBias = calloc((size_t)c->m, c->bias_f32 ? 4 : 2);
        for (int i = 0; i < c->m; ++i) {
            if (c->bias_f32)
                ((float *)b->hBias)[i] = (float)bits_val(c->out_f16, rand_bits(&st, c->out_f16, 0.5f));
            else
                ((uint16_t *)b->hBias)[i] = rand_bits(&st, c->out_f16, 0.5f);
        }
    }
    CHECK(cudaMalloc(&b->dA, b->szA) == cudaSuccess, "%s: malloc A", c->tag);
    CHECK(cudaMalloc(&b->dB, b->szB) == cudaSuccess, "%s: malloc B", c->tag);
    CHECK(cudaMalloc(&b->dC, b->szC) == cudaSuccess, "%s: malloc C", c->tag);
    CHECK(cudaMalloc(&b->dD, b->szC) == cudaSuccess, "%s: malloc D", c->tag);
    if (c->beta != 0.0f) {
        /* a GemmEx call with beta != 0 reads its C argument, which IS the output buffer: the
         * output's prior content is the C pattern (12.9 computes D = alpha*op(A)*op(B) + beta*C
         * in place). cublasLt cases keep dC separate; dC is copied for them below */
        CHECK(cudaMemcpy(b->dD, b->hC, b->szC, cudaMemcpyHostToDevice) == cudaSuccess, "%s: seed D", c->tag);
    } else {
        CHECK(cudaMemset(b->dD, 0xae, b->szC) == cudaSuccess, "%s: poison D", c->tag);
    }
    if (c->has_bias) CHECK(cudaMalloc(&b->dBias, (size_t)c->m * (c->bias_f32 ? 4 : 2)) == cudaSuccess, "%s: bias", c->tag);
    cudaMemcpy(b->dA, b->hA, b->szA, cudaMemcpyHostToDevice);
    cudaMemcpy(b->dB, b->hB, b->szB, cudaMemcpyHostToDevice);
    cudaMemcpy(b->dC, b->hC, b->szC, cudaMemcpyHostToDevice);
    if (c->has_bias) cudaMemcpy(b->dBias, b->hBias, (size_t)c->m * (c->bias_f32 ? 4 : 2), cudaMemcpyHostToDevice);
}

static void case_free(const Case *c, Bufs *b)
{
    cudaFree(b->dA);
    cudaFree(b->dB);
    cudaFree(b->dC);
    cudaFree(b->dD);
    if (c->has_bias) cudaFree(b->dBias);
    free(b->hA);
    free(b->hB);
    free(b->hC);
    free(b->hOut);
    free(b->hBias);
}

/* The call itself (outside any graph capture). */
static void case_call(cublasHandle_t h, cublasLtHandle_t lth, cudaStream_t stream, const Case *c, const Bufs *b,
                      cublasStatus_t *status)
{
    const int is_f16 = c->f16;
    const long long ar = c->ta ? c->k : c->m;  /* op(A): lda = ar */
    const long long br = c->tb ? c->n : c->k;  /* op(B): ldb = br */
    const cudaDataType_t htype = is_f16 ? CUDA_R_16F : CUDA_R_16BF;
    const cudaDataType_t otype = c->out_f16 ? CUDA_R_16F : CUDA_R_16BF;
    if (c->has_bias) {
        cublasLtMatmulDesc_t desc;
        cublasLtMatrixLayout_t la, lb, lc;
        CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "%s: desc",
              c->tag);
        cublasOperation_t opT = c->ta ? CUBLAS_OP_T : CUBLAS_OP_N, opN = c->tb ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof opT);
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof opN);
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof epi);
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &b->dBias, sizeof b->dBias);
        if (c->bias_f32) { /* an fp32 bias is only one when the descriptor says so */
            const cudaDataType_t bdt = CUDA_R_32F;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof bdt);
        }
        CHECK(cublasLtMatrixLayoutCreate(&la, htype, ar, c->ta ? c->m : c->k, ar) == CUBLAS_STATUS_SUCCESS, "%s: la",
              c->tag);
        CHECK(cublasLtMatrixLayoutCreate(&lb, htype, br, c->tb ? c->k : c->n, br) == CUBLAS_STATUS_SUCCESS, "%s: lb",
              c->tag);
        CHECK(cublasLtMatrixLayoutCreate(&lc, otype, c->m, c->n, c->m) == CUBLAS_STATUS_SUCCESS, "%s: lc", c->tag);
        const float one = 1.0f, zero = 0.0f;
        *status = cublasLtMatmul(lth, desc, &one, b->dA, la, b->dB, lb, &zero, b->dC, lc, b->dD, lc, NULL, NULL, 0,
                                 stream);
        cublasLtMatrixLayoutDestroy(la);
        cublasLtMatrixLayoutDestroy(lb);
        cublasLtMatrixLayoutDestroy(lc);
        cublasLtMatmulDescDestroy(desc);
    } else {
        const float beta = c->beta;
        *status = cublasGemmEx(h, c->ta ? CUBLAS_OP_T : CUBLAS_OP_N, c->tb ? CUBLAS_OP_T : CUBLAS_OP_N, c->m, c->n,
                               c->k, &c->alpha, b->dA, htype, (int)ar, b->dB, htype, (int)br, &beta, b->dD, otype,
                               (int)c->m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        /* op(A) = A^T over the ra x m matrix A (ld = ar = k); op(B) = B over the rb x n matrix B
         * (ld = br = k), the layouts the runtime's linear layers give it */
    }
}

/* One case: the call, the counters, and (when c->check) the replica's bit-exact expectation and
 * the amendment's bound. */
static void run_case(cublasHandle_t h, cublasLtHandle_t lth, cudaStream_t stream, const Case *c)
{
    Bufs b;
    memset(&b, 0, sizeof b);
    case_make(c, &b);
    const Counts c0 = get_counts(API_GEMMEX), l0 = get_counts(API_LT);
    long long before[16];
    read_i8(before);
    memcpy(g_cfg0, before + 1, 4 * sizeof(long long));
    cublasStatus_t status = CUBLAS_STATUS_INTERNAL_ERROR;
    case_call(h, lth, stream, c, &b, &status);
    CHECK(status == CUBLAS_STATUS_SUCCESS, "%s: status %d", c->tag, (int)status);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "%s: sync", c->tag);
    const Counts c1 = get_counts(API_GEMMEX), l1 = get_counts(API_LT);
    long long after[16];
    read_i8(after);
    memcpy(g_cfg1, after + 1, 4 * sizeof(long long));
    const unsigned long long served = i8_delta(&c0, &c1) + i8_delta(&l0, &l1);
    if (!c->check) {
        case_free(c, &b);
        return;
    }
    /* the per-call counter deltas exist only against the test runtime; a run against the release
     * runtime checks the served bits and statuses */
    if (counters) {
        CHECK(served == 1, "%s: the int8 path served %llu calls, expected 1", c->tag, served);
        if (c->expect_cfg) {
            const int idx = c->expect_cfg == 11 ? 0 : c->expect_cfg == 12 ? 1 : c->expect_cfg == 21 ? 2 : 3;
            CHECK(g_cfg1[idx] - g_cfg0[idx] == 1, "%s: configuration %d served %lld times, expected 1", c->tag,
                  c->expect_cfg, g_cfg1[idx] - g_cfg0[idx]);
        }
    }

    /* the replica */
    const int is_f16 = c->f16;
    /* the STORED matrices: op(A) = A^T over A (k x m, ld = ar = k) when ta, A (m x k, ld = m)
     * otherwise; op(B) = B (k x n, ld = br = k) when not tb, B (n x k, ld = n) when tb */
    const long long ar = c->ta ? c->k : c->m, br = c->tb ? c->n : c->k;
    Side sa, sb;
    /* op(A)(i, l) = A[i * ar + l] when ta (A column-major k x m, ld = ar = k), else A[l * ar + i]
     * (A column-major m x k, ld = ar = m); the B side symmetric. */
    side_make(&sa, is_f16, c->m, c->k, c->ta ? ar : 1, c->ta ? 1 : ar, b.hA);
    side_make(&sb, is_f16, c->n, c->k, c->tb ? 1 : br, c->tb ? br : 1, b.hB);
    const int budget = g_budget == -1000 ? -1000 : (int)g_budget;
    side_quant(&sa, budget);
    side_quant(&sb, budget);
    /* the runtime's policy: at a 2^-k budget down to -14 the sides serve at the static grade
     * (the unconditional bound of the grade covers the worst vector, so the measured residuals
     * are never read back); the measured decision below applies only to the exact policy. */
    const int grade = budget == -1000 ? 0 : budget >= -6 ? 1 : budget >= -14 ? 2 : 0;
    int kA, kB;
    if (grade) {
        kA = kB = grade;
    } else {
        kA = side_k(&sa);
        kB = side_k(&sb);
        CHECK(kA > 0 && kB > 0, "%s: the replica refuses the call (A fail %d/%d, B fail %d/%d) but the runtime served",
              c->tag, sa.fail1, sa.fail2, sb.fail1, sb.fail2);
    }
    cudaMemcpy(b.hOut, b.dD, b.szC, cudaMemcpyDeviceToHost);

    const signed char *sa_d[2] = {kA == 1 ? sa.r0 : sa.q0, kA == 2 ? sa.q1 : sa.r0};
    const signed char *sb_d[2] = {kB == 1 ? sb.r0 : sb.q0, kB == 2 ? sb.q1 : sb.r0};
    const int *sa_L[2] = {kA == 1 ? sa.L1 : sa.L2, sa.L1};
    const int *sb_L[2] = {kB == 1 ? sb.L1 : sb.L2, sb.L1};
    int terms[4][2], wexp[4], ng;
    if (kA == 1 && kB == 1) {
        ng = 1;
        terms[0][0] = 0, terms[0][1] = 0, wexp[0] = 0;
    } else if (kA == 1) {
        ng = 2;
        terms[0][0] = 0, terms[0][1] = 0, wexp[0] = 0;
        terms[1][0] = 0, terms[1][1] = 1, wexp[1] = 8;
    } else if (kB == 1) {
        ng = 2;
        terms[0][0] = 0, terms[0][1] = 0, wexp[0] = 0;
        terms[1][0] = 1, terms[1][1] = 0, wexp[1] = 8;
    } else {
        /* 2x2 is served as the exact full form (4 IGEMMs): the 3-IGEMM drop form's per-element
         * bound (section 3.5's K*16384 term) is vacuous on outlier-carrying real data, where
         * most elements' digits sit in the low segment and the dropped lo.lo product is their
         * whole value (the live acceptance run of 2026-12-04 produced structured garbage) */
        ng = 4;
        terms[0][0] = 0, terms[0][1] = 0, wexp[0] = 0;
        terms[1][0] = 0, terms[1][1] = 1, wexp[1] = 8;
        terms[2][0] = 1, terms[2][1] = 0, wexp[2] = 8;
        terms[3][0] = 1, terms[3][1] = 1, wexp[3] = 16;
    }
    int mismatch = 0, bound_fail = 0;
    double worst_ratio = 0.0;
    for (int j = 0; j < c->n; ++j)
        for (int i = 0; i < c->m; ++i) {
            long long D = 0;
            for (int t = 0; t < ng; ++t) {
                long long G = 0;
                for (int l = 0; l < c->k; ++l)
                    G += (long long)sa_d[terms[t][0]][(long long)i * c->k + l] *
                         (long long)sb_d[terms[t][1]][(long long)j * c->k + l];
                D += G << wexp[t];
            }
            const double sc = ldexp(1.0, sa_L[0][i] + sb_L[0][j]);
            double cval = 0.0, bval = 0.0;
            const int readc = c->beta != 0.0f;
            /* C holds the output's type; a bias without CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE is read
             * in the output's type too (cublasLt.h: the bias's elements are the output's type
             * unless the attribute says otherwise) */
            if (readc) cval = bits_val(c->out_f16, ((const uint16_t *)b.hC)[(long long)j * c->m + i]);
            if (c->has_bias)
                bval = c->bias_f32 ? (double)((const float *)b.hBias)[i]
                                   : bits_val(c->out_f16, ((const uint16_t *)b.hBias)[i]);
            const unsigned short want =
                pinned_epi((double)D, sc, c->alpha, c->beta, readc, cval, c->has_bias, bval, c->out_f16);
            const unsigned short got = ((const uint16_t *)b.hOut)[(long long)j * c->m + i];
            if (got != want) {
                if (mismatch < 5) printf("  %s: (%d,%d) got %04x want %04x\n", c->tag, i, j, got, want);
                if (mismatch == 0 && c->out_f16) {
                    /* one-shot diagnosis of the first mismatching element: which recomputation
                     * of the served value matches got names the term that differs */
                    const double scD = sc * (double)D;
                    const double cb = (double)c->beta * cval;
                    const uint16_t cT = ((const uint16_t *)b.hC)[(long long)i * c->n + j];
                    const double scL1 = ldexp(1.0, sa.L1[i] + sb.L1[j]);
                    unsigned short v_noc = (unsigned short)rne_f16((double)c->alpha * scD);
                    unsigned short v_noa = (unsigned short)rne_f16(scD + cb);
                    unsigned short v_nei = (unsigned short)rne_f16(scD);
                    unsigned short v_cbf = (unsigned short)rne_f16((double)c->alpha * scD +
                                                                   (double)c->beta * bits_val(0, ((const uint16_t *)b.hC)[(long long)j * c->m + i]));
                    unsigned short v_ct = (unsigned short)rne_f16((double)c->alpha * scD +
                                                                  (double)c->beta * bits_val(c->out_f16, cT));
                    unsigned short v_l1 = (unsigned short)rne_f16((double)c->alpha * (scL1 * (double)D) + cb);
                    printf("  %s: (%d,%d) diag: got %04x want %04x noc %04x noalpha %04x neither %04x cbf16 %04x "
                           "cT %04x l1 %04x (D %lld sc %.4e cval %.6g cT %.6g)\n",
                           c->tag, i, j, got, want, v_noc, v_noa, v_nei, v_cbf, v_ct, v_l1, D, sc, cval,
                           bits_val(c->out_f16, cT));
                }
                ++mismatch;
            }
            /* the exact product of the input bits, then the amendment's bound. B col-major with
             * ld = br: op(B)(l, j) = B[j * br + l] when tb (B is n x k), B[l * br + j] when not
             * (B is k x n) */
            double exact = 0.0;
            for (int l = 0; l < c->k; ++l) {
                const unsigned ab = c->ta ? b.hA[(long long)i * ar + l] : b.hA[(long long)l * ar + i];
                const unsigned bb = c->tb ? b.hB[(long long)l * br + j] : b.hB[(long long)j * br + l];
                exact += bits_val(is_f16, ab) * bits_val(is_f16, bb);
            }
            exact *= (double)c->alpha;
            if (readc) exact += (double)c->beta * cval;
            if (c->has_bias) exact += bval;
            const double got_v = bits_val(c->out_f16, got);
            const double bound = i8_bound(&sa, &sb, kA, kB, i, j, c->k) + 2.0 * half_ulp(c->out_f16, exact);
            const double err = fabs(got_v - exact);
            if (err > bound) ++bound_fail;
            if (bound > 0.0 && err / bound > worst_ratio) worst_ratio = err / bound;
        }
    CHECK(mismatch == 0, "%s: %d of %d elements differ from the replica", c->tag, mismatch, c->m * c->n);
    CHECK(bound_fail == 0, "%s: %d elements outside the amendment's bound (worst err/bound %.3f)", c->tag,
          bound_fail, worst_ratio);
    side_free(&sa);
    side_free(&sb);
    case_free(c, &b);
}

int main(void)
{
    int major = 0, minor = 0;
    CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess, "device major");
    CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess, "device minor");
    if (major * 10 + minor != 61) {
        printf("ok bf16-int8 (skipped: the GPU is sm_%d%d, the int8-slice path is Pascal's)\n", major, minor);
        return 0;
    }
    cublasHandle_t h = NULL;
    cublasLtHandle_t lth = NULL;
    CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    CHECK(cublasLtCreate(&lth) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
    /* the forwarding library loads the runtime on its first call (cublasCreate counts): the
     * runtime's exports are reachable only after it (tests/forward/bf16/host_test.c loads it
     * itself, which is why it can look earlier) */
    find_runtime();
    cudaStream_t stream = NULL;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess, "stream");
    CHECK(cublasSetStream(h, stream) == CUBLAS_STATUS_SUCCESS, "set stream");

    const int expect_served = !((getenv("EXPECT_SERVED") && !strcmp(getenv("EXPECT_SERVED"), "0")) ||
                               (getenv("VF_SAFE") && !strcmp(getenv("VF_SAFE"), "1")));
    /* the test runtime (-DVF_BF16_TEST) exports the counters; the release runtime does not, and a
     * run against it (the plain-vf end-to-end) checks values and statuses only */
    counters = rt_counters != NULL && rt_i8 != NULL;
    if (expect_served && getenv("EXPECT_COUNTERS") && !counters)
        CHECK(0, "the runtime's counters were not found");
    long long st8[16];
    read_i8(st8);
    g_budget = rt_i8 ? st8[0] : budget_from_env();

    if (!expect_served) {
        /* the path serves nothing: what it would serve goes to the fp32 path (bf16) or is
         * forwarded (fp16); no int8 configuration moves. Every case's output type matches its
         * operands', so the forwarded calls are ones 12.9 accepts on this GPU (a bf16-in,
         * fp16-out GemmEx is refused with NOT_SUPPORTED) */
        Case cases[] = {
            {1, 0, 384, 256, 512, 1, 1, 1.0f, 0.0f, 0, 0, 0, 0, 0, "safe: TN random fp16"},
            {1, 0, 384, 256, 512, 0, 0, 1.0f, 0.0f, 0, 0, 0, 0, 0, "safe: TN random bf16"},
            {1, 0, 256, 256, 256, 0, 0, 1.0f, 0.0f, 0, 0, 1, 0, 0, "safe: exact data"},
        };
        for (size_t t = 0; t < sizeof cases / sizeof cases[0]; ++t) run_case(h, lth, stream, &cases[t]);
        long long end[16];
        read_i8(end);
        if (counters)
            CHECK(end[1] == st8[1] && end[2] == st8[2] && end[3] == st8[3] && end[4] == st8[4],
                  "safe: the configuration histogram moved");
    } else if (g_budget == -1000) {
        /* the exact policy: exact data serves (1x1, bit-exact), random data is declined */
        Case cases[] = {
            {1, 0, 640, 640, 640, 0, 1, 1.0f, 0.0f, 0, 0, 1, 1, 11, "exact: TN exact data"},
            {1, 0, 642, 644, 636, 0, 1, 1.0f, 0.0f, 0, 0, 1, 1, 11, "exact: ragged exact data"},
            {1, 0, 640, 640, 640, 0, 1, 0.5f, 0.0f, 0, 0, 1, 1, 11, "exact: alpha 2^-1"},
            {0, 0, 640, 640, 640, 0, 1, 1.0f, 0.0f, 0, 0, 1, 1, 11, "exact: NN exact data"},
            {1, 0, 640, 640, 640, 0, 1, 1.3f, 1.0f, 0, 0, 1, 1, 11, "exact: alpha beta C"},
            {1, 0, 640, 640, 640, 0, 1, 1.0f, 0.0f, 1, 1, 1, 1, 11, "exact: bias fp32"},
            {1, 0, 640, 640, 640, 1, 1, 1.0f, 0.0f, 0, 0, 1, 1, 11, "exact: fp16 operands"},
        };
        for (size_t t = 0; t < sizeof cases / sizeof cases[0]; ++t) run_case(h, lth, stream, &cases[t]);
        /* random data under the exact policy: the fp32 path takes the bf16 call, no int8 (a bf16
         * output: the fp32 path writes fp32 and bf16 only, so a fp16 output would forward to
         * 12.9, which refuses the mixed types on this GPU) */
        {
            const Counts c0 = get_counts(API_GEMMEX);
            long long b4[16];
            read_i8(b4);
            Case c = {1, 0, 640, 640, 640, 0, 0, 1.0f, 0.0f, 0, 0, 0, 0, 0, "exact: random data declined"};
            run_case(h, lth, stream, &c);
            const Counts c1 = get_counts(API_GEMMEX);
            long long a4[16];
            read_i8(a4);
            if (counters) {
                CHECK(fp32_delta(&c0, &c1) == 1, "exact: the declined bf16 call did not go to the fp32 path");
                CHECK(i8_delta(&c0, &c1) == 0, "exact: the declined call was served by the int8 path");
                CHECK(a4[1] == b4[1] && a4[2] == b4[2] && a4[3] == b4[3] && a4[4] == b4[4],
                      "exact: the declined call moved the configuration histogram");
            } else {
                (void)c0;
                (void)c1;
                (void)b4;
                (void)a4;
            }
        }
    } else {
        /* the rounding policy at the run's budget: at 2^-14 or tighter, random data serves as 2x2
         * (the two-segment measured error is under 2^-14, the one-segment error over it) and exact
         * data as 1x1; at a looser budget the replica's decision is checked whatever it is */
        /* the static grade's configuration, asserted on the random bf16 cases: 2x2 while the
         * budget admits the two-segment bound (2^-14 and looser, under 2^-6), 1x1 from 2^-6
         * looser (the unconditional one-segment bound 1/127 is under 2^-6); between (2^-7) the
         * two-segment bound 1/32511 is met but 1/127 is not, so the grade is 2x2 and no
         * assertion is made (the measured decision would coincide anyway) */
        const int expect_static = g_budget <= -14 ? 22 : g_budget >= -6 ? 11 : 0;
        Case cases[] = {
            {1, 0, 640, 640, 640, 0, 1, 1.0f, 0.0f, 0, 0, 0, 1, expect_static, "round: TN random"},
            {1, 0, 642, 644, 636, 0, 1, 1.0f, 0.0f, 0, 0, 0, 1, expect_static, "round: ragged"},
            {1, 0, 640, 640, 640, 0, 1, 0.5f, 0.0f, 0, 0, 0, 1, expect_static, "round: alpha 2^-1"},
            {1, 0, 640, 640, 640, 0, 1, 1.3f, 1.0f, 0, 0, 0, 1, expect_static, "round: alpha beta C"},
            {0, 0, 640, 640, 640, 0, 1, 1.0f, 0.0f, 0, 0, 0, 1, expect_static, "round: NN"},
            {0, 1, 640, 640, 640, 0, 1, 1.0f, 0.0f, 0, 0, 0, 1, expect_static, "round: NT"},
            {1, 1, 640, 640, 640, 0, 1, 1.0f, 0.0f, 0, 0, 0, 1, expect_static, "round: TT"},
            {1, 0, 640, 640, 640, 0, 1, 1.0f, 0.0f, 1, 1, 0, 1, expect_static, "round: bias fp32 (BIAS_DATA_TYPE)"},
            {1, 0, 640, 640, 640, 0, 0, 1.0f, 0.0f, 1, 0, 0, 1, expect_static, "round: bias in D's type, bf16 out"},
            {1, 0, 640, 640, 640, 1, 1, 1.0f, 0.0f, 0, 0, 0, 1, expect_static, "round: fp16 in and out"},
            {1, 0, 640, 640, 640, 1, 0, 1.0f, 0.0f, 0, 0, 0, 1, expect_static, "round: fp16 in, bf16 out"},
            {1, 0, 640, 640, 640, 0, 1, 1.0f, 0.0f, 0, 0, 1, 1, expect_static, "round: exact data (the grade's config)"},
            {1, 0, 640, 640, 640, 0, 1, 1.0f, 0.0f, 0, 0, 2, 1, expect_static, "round: outlier data (2x2 full)"},
            /* the live engine's VAE-decode class, whose acceptance failure caught the combine's C
             * read: beta != 0 (the epilogue reads C) and m past the chunk size (3640 at n = 1152
             * and the 64 MiB G budget: mch = 2, the last chunk 456 rows) - the chunk-tight C index
             * read the wrong element of the in-place C == D and, with it, one another block's
             * already-written output, which made every such call nondeterministic */
            {0, 0, 4096, 1152, 512, 0, 1, 1.0f, 1.0f, 0, 0, 0, 1, expect_static, "round: beta C chunked (mch 2)"},
            {1, 0, 640, 640, 640, 0, 1, 1.0f, 0.0f, 0, 0, 0, 0, 0, "round: a second fp16 call (no assertion)"},
        };
        for (size_t t = 0; t < sizeof cases / sizeof cases[0]; ++t) run_case(h, lth, stream, &cases[t]);
        /* the shape gates: k % 4 != 0 and k beyond the path's limit are not the int8 path's (the
         * fp32 path takes the bf16 calls; the counter deltas need the test runtime) */
        {
            const Counts c0 = get_counts(API_GEMMEX);
            Case c = {1, 0, 640, 1024, 514, 0, 0, 1.0f, 0.0f, 0, 0, 0, 0, 0, "gate: k % 4 != 0"};
            run_case(h, lth, stream, &c);
            const Counts c1 = get_counts(API_GEMMEX);
            if (counters) {
                CHECK(fp32_delta(&c0, &c1) == 1, "gate: k %% 4 != 0 did not go to the fp32 path");
                CHECK(i8_delta(&c0, &c1) == 0, "gate: k %% 4 != 0 served by the int8 path");
                CHECK(fwd_delta(&c0, &c1, R_I8_SHAPE) == 0, "gate: k %% 4 != 0 counted as the int8 path's shape (the "
                                                            "fp32 path took the call)");
            }
        }
        {
            const Counts c0 = get_counts(API_GEMMEX);
            Case c = {1, 0, 640, 512, 16640, 0, 0, 1.0f, 0.0f, 0, 0, 0, 0, 0, "gate: k over the limit"};
            run_case(h, lth, stream, &c);
            const Counts c1 = get_counts(API_GEMMEX);
            if (counters) {
                CHECK(fp32_delta(&c0, &c1) == 1, "gate: k over the limit did not go to the fp32 path");
                CHECK(i8_delta(&c0, &c1) == 0, "gate: k over the limit served by the int8 path");
            }
        }
        /* a fp16 call of the int8 path's class whose k refuses: forwarded, with the path's shape reason */
        {
            const Counts c0 = get_counts(API_GEMMEX);
            Case c = {1, 0, 640, 1024, 514, 1, 1, 1.0f, 0.0f, 0, 0, 0, 0, 0, "gate: fp16, k % 4 != 0"};
            run_case(h, lth, stream, &c);
            const Counts c1 = get_counts(API_GEMMEX);
            if (counters)
                CHECK(fwd_delta(&c0, &c1, R_I8_SHAPE) == 1, "gate: fp16 with k %% 4 != 0 not counted as the int8 path's "
                                                            "shape");
        }
        /* a graph capture: forwarded (its workspace and its readback would be nodes of the graph) */
        {
            Bufs b;
            memset(&b, 0, sizeof b);
            Case c = {1, 0, 640, 640, 640, 0, 0, 1.0f, 0.0f, 0, 0, 0, 0, 0, "capture: a graph capture"};
            case_make(&c, &b);
            const Counts c0 = get_counts(API_GEMMEX);
            cublasStatus_t status;
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "capture: begin");
            case_call(h, lth, stream, &c, &b, &status);
            cudaGraph_t graph = NULL;
            CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "capture: end");
            CHECK(graph != NULL, "capture: no graph");
            if (graph) cudaGraphDestroy(graph);
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "capture: sync");
            const Counts c1 = get_counts(API_GEMMEX);
            CHECK(status == CUBLAS_STATUS_SUCCESS, "capture: status %d", (int)status);
            if (counters) {
                CHECK(fwd_delta(&c0, &c1, R_CAPTURED) == 1, "capture: not forwarded as captured");
                CHECK(i8_delta(&c0, &c1) == 0, "capture: served inside a graph capture");
            }
            case_free(&c, &b);
        }
    }
    cublasDestroy(h);
    cublasLtDestroy(lth);
    cudaStreamDestroy(stream);
    if (failures) {
        printf("%d checks failed\n", failures);
        return 1;
    }
    printf("ok bf16-int8\n");
    return 0;
}
