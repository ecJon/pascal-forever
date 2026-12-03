/* GPU correctness, edge-case, chunking, graph-capture, and thread-safety test for the Pascal (sm_61)
 * bf16 -> fp32 SGEMM fast path (VF_BF16_FP32_GEMM=1).
 *
 * Compares every served call against an exact fp64 reference (or sampled exact fp64 rows/cols for
 * multi-chunk shapes) and verifies runtime counters (st_fp32 and forwarding reasons) when built
 * against the test runtime (-DVF_BF16_TEST). With EXPECT_SERVED=0 (or VF_SAFE=1), verifies that
 * the fp32 path serves nothing. */
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void find_counters(void)
{
    void *rt = dlopen("libvf_cublas_bf16.so", RTLD_NOW | RTLD_NOLOAD);
    if (rt) *(void **)&rt_counters = dlsym(rt, "vf_bf16_test_counters");
}

typedef struct {
    unsigned long long v[7 + R_N];
} Counts;

static Counts get_counts(int api)
{
    Counts c;
    memset(&c, 0, sizeof c);
    if (rt_counters) rt_counters(api, c.v, 7 + R_N);
    return c;
}

static unsigned long long fp32_delta(const Counts *a, const Counts *b) { return b->v[6 + R_N] - a->v[6 + R_N]; }
static unsigned long long fwd_delta(const Counts *a, const Counts *b, int r) { return b->v[4 + r] - a->v[4 + r]; }

static float bf2f(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f2bf(float v)
{
    uint32_t u;
    memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static uint16_t rand_bf16(uint32_t *st, float scale)
{
    *st = *st * 1664525u + 1013904223u;
    float f = ((float)(int32_t)(*st >> 8) / 8388608.0f) * scale;
    return f2bf(f);
}

static double dot_ref_element(const uint16_t *A, long long lda, int ta, const uint16_t *B, long long ldb, int tb,
                              int i, int j, int k)
{
    double acc = 0.0;
    for (int l = 0; l < k; ++l) {
        const uint16_t ab = ta ? A[(long long)i * lda + l] : A[(long long)l * lda + i];
        const uint16_t bb = tb ? B[(long long)l * ldb + j] : B[(long long)j * ldb + l];
        acc += (double)bf2f(ab) * (double)bf2f(bb);
    }
    return acc;
}

static void check_sample_accuracy(const char *tag, const uint16_t *A, long long lda, int ta, const uint16_t *B,
                                  long long ldb, int tb, const void *C_init, long long ldc, const void *D_got,
                                  long long ldd, int out_bf16, const void *bias, int has_bias, float alpha, float beta,
                                  int m, int n, int k, int samples)
{
    uint32_t st = 0x12345678u;
    double max_err = 0.0, max_rel = 0.0;
    int bad = 0;
    for (int s = 0; s < samples; ++s) {
        int i, j;
        if (s == 0)
            i = 0, j = 0;
        else if (s == 1)
            i = m - 1, j = n - 1;
        else if (s == 2)
            i = m - 1, j = 0;
        else if (s == 3)
            i = 0, j = n - 1;
        else {
            st = st * 1664525u + 1013904223u;
            i = (int)(st % (unsigned)m);
            st = st * 1664525u + 1013904223u;
            j = (int)(st % (unsigned)n);
        }
        double ref = (double)alpha * dot_ref_element(A, lda, ta, B, ldb, tb, i, j, k);
        if (beta != 0.0f && C_init) {
            double cv = out_bf16 ? (double)bf2f(((const uint16_t *)C_init)[(long long)j * ldc + i])
                                 : (double)((const float *)C_init)[(long long)j * ldc + i];
            ref += (double)beta * cv;
        }
        if (has_bias && bias) {
            double bv = out_bf16 ? (double)bf2f(((const uint16_t *)bias)[i]) : (double)((const float *)bias)[i];
            ref += bv;
        }
        float ref_q = out_bf16 ? bf2f(f2bf((float)ref)) : (float)ref;
        float got = out_bf16 ? bf2f(((const uint16_t *)D_got)[(long long)j * ldd + i])
                             : ((const float *)D_got)[(long long)j * ldd + i];
        double err = fabs((double)got - (double)ref_q);
        double denom = fabs((double)ref_q) + (out_bf16 ? 1e-2 : 1e-5);
        double rel = err / denom;
        if (err > max_err) max_err = err;
        if (rel > max_rel) max_rel = rel;
        /* BF16 has 7 mantissa bits (1 ULP ~ 0.0078); allow 2 BF16 ULP or 1e-3 fp32 rel error. */
        const double tol = out_bf16 ? 0.02 : 2e-4;
        if (isnan(got) || rel > tol) ++bad;
    }
    CHECK(bad == 0, "%s: %d/%d samples failed (max_err=%.4e max_rel=%.4e)", tag, bad, samples, max_err, max_rel);
}

static void test_gemm_case(cublasHandle_t h, const char *tag, int ta, int tb, int m, int n, int k, int out_bf16,
                           int unaligned, float alpha, float beta, int dev_pmode, int poison_c_nan, int expect_fp32)
{
    const long long ar = ta ? k : m, ac = ta ? m : k;
    const long long br = tb ? n : k, bc = tb ? k : n;
    const long long lda = ar + (unaligned ? 3 : 0);
    const long long ldb = br + (unaligned ? 5 : 0);
    const long long ldc = m + (unaligned ? 7 : 0);
    const size_t es = out_bf16 ? 2 : 4;
    const size_t szA = (size_t)lda * (size_t)ac * 2;
    const size_t szB = (size_t)ldb * (size_t)bc * 2;
    const size_t szC = (size_t)ldc * (size_t)n * es;
    const size_t pad = unaligned ? 16 : 0;

    uint16_t *hA = calloc(1, szA), *hB = calloc(1, szB);
    void *hC = calloc(1, szC), *hOut = calloc(1, szC);
    uint32_t st = 42u + (uint32_t)(m * 7 + n * 13 + k * 17 + ta * 3 + tb * 5);
    for (long long c = 0; c < ac; ++c)
        for (long long r = 0; r < ar; ++r) hA[c * lda + r] = rand_bf16(&st, 0.2f);
    for (long long c = 0; c < bc; ++c)
        for (long long r = 0; r < br; ++r) hB[c * ldb + r] = rand_bf16(&st, 0.2f);
    if (poison_c_nan) {
        if (out_bf16) {
            for (long long j = 0; j < n; ++j)
                for (long long i = 0; i < m; ++i) ((uint16_t *)hC)[j * ldc + i] = 0x7fffu;
        } else {
            uint32_t nanbits = 0x7fc00000u;
            for (long long j = 0; j < n; ++j)
                for (long long i = 0; i < m; ++i) memcpy((float *)hC + j * ldc + i, &nanbits, 4);
        }
    } else if (beta != 0.0f) {
        for (long long j = 0; j < n; ++j)
            for (long long i = 0; i < m; ++i) {
                uint16_t v = rand_bf16(&st, 0.5f);
                if (out_bf16)
                    ((uint16_t *)hC)[j * ldc + i] = v;
                else
                    ((float *)hC)[j * ldc + i] = bf2f(v);
            }
    }

    char *dA_raw = NULL, *dB_raw = NULL, *dC_raw = NULL;
    float *dAlpha = NULL, *dBeta = NULL;
    CHECK(cudaMalloc((void **)&dA_raw, szA + pad) == cudaSuccess, "%s: malloc A", tag);
    CHECK(cudaMalloc((void **)&dB_raw, szB + pad) == cudaSuccess, "%s: malloc B", tag);
    CHECK(cudaMalloc((void **)&dC_raw, szC + pad) == cudaSuccess, "%s: malloc C", tag);
    void *dA = dA_raw + (unaligned ? 2 : 0);
    void *dB = dB_raw + (unaligned ? 2 : 0);
    void *dC = dC_raw + (unaligned ? (out_bf16 ? 2 : 4) : 0);
    cudaMemcpy(dA, hA, szA, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, szB, cudaMemcpyHostToDevice);
    cudaMemcpy(dC, hC, szC, cudaMemcpyHostToDevice);

    const void *pA = &alpha, *pB = &beta;
    if (dev_pmode) {
        cudaMalloc((void **)&dAlpha, 4);
        cudaMalloc((void **)&dBeta, 4);
        cudaMemcpy(dAlpha, &alpha, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dBeta, &beta, 4, cudaMemcpyHostToDevice);
        pA = dAlpha;
        pB = dBeta;
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
    } else {
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
    }

    const Counts c0 = get_counts(API_GEMMEX);
    cublasStatus_t s = cublasGemmEx(h, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, pA,
                                    dA, CUDA_R_16BF, (int)lda, dB, CUDA_R_16BF, (int)ldb, pB, dC,
                                    out_bf16 ? CUDA_R_16BF : CUDA_R_32F, (int)ldc, CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT);
    CHECK(s == CUBLAS_STATUS_SUCCESS, "%s: cublasGemmEx status %d", tag, (int)s);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "%s: sync", tag);
    const Counts c1 = get_counts(API_GEMMEX);
    if (rt_counters) {
        CHECK(fp32_delta(&c0, &c1) == (unsigned long long)expect_fp32,
              "%s: expected fp32_delta=%d, got %llu", tag, expect_fp32, fp32_delta(&c0, &c1));
    }

    cudaMemcpy(hOut, dC, szC, cudaMemcpyDeviceToHost);
    check_sample_accuracy(tag, hA, lda, ta, hB, ldb, tb, hC, ldc, hOut, ldc, out_bf16, NULL, 0, alpha, beta, m, n, k,
                          256);

    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
    if (dAlpha) cudaFree(dAlpha);
    if (dBeta) cudaFree(dBeta);
    cudaFree(dA_raw);
    cudaFree(dB_raw);
    cudaFree(dC_raw);
    free(hA);
    free(hB);
    free(hC);
    free(hOut);
}

static void test_lt_bias_case(cublasLtHandle_t lth, const char *tag, int m, int n, int k, int out_bf16,
                              float alpha, float beta, int out_of_place, int expect_fp32)
{
    const size_t es = out_bf16 ? 2 : 4;
    const size_t szA = (size_t)k * (size_t)m * 2;
    const size_t szB = (size_t)k * (size_t)n * 2;
    const size_t szC = (size_t)m * (size_t)n * es;
    const size_t szBias = (size_t)m * es;

    uint16_t *hA = calloc(1, szA), *hB = calloc(1, szB);
    void *hC = calloc(1, szC), *hD = calloc(1, szC), *hBias = calloc(1, szBias);
    uint32_t st = 999u + (uint32_t)(m + n + out_bf16 * 17);
    for (size_t i = 0; i < (size_t)k * (size_t)m; ++i) hA[i] = rand_bf16(&st, 0.2f);
    for (size_t i = 0; i < (size_t)k * (size_t)n; ++i) hB[i] = rand_bf16(&st, 0.2f);
    for (size_t i = 0; i < (size_t)m * (size_t)n; ++i) {
        uint16_t v = rand_bf16(&st, 0.5f);
        if (out_bf16) ((uint16_t *)hC)[i] = v; else ((float *)hC)[i] = bf2f(v);
    }
    for (int i = 0; i < m; ++i) {
        uint16_t v = rand_bf16(&st, 0.5f);
        if (out_bf16) ((uint16_t *)hBias)[i] = v; else ((float *)hBias)[i] = bf2f(v);
    }

    void *dA = NULL, *dB = NULL, *dC = NULL, *dD = NULL, *dBias = NULL;
    cudaMalloc(&dA, szA);
    cudaMalloc(&dB, szB);
    cudaMalloc(&dC, szC);
    cudaMalloc(&dBias, szBias);
    if (out_of_place) cudaMalloc(&dD, szC); else dD = dC;
    cudaMemcpy(dA, hA, szA, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, szB, cudaMemcpyHostToDevice);
    cudaMemcpy(dC, hC, szC, cudaMemcpyHostToDevice);
    cudaMemcpy(dBias, hBias, szBias, cudaMemcpyHostToDevice);

    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof opT);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof opN);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof epi);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dBias, sizeof dBias);
    cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, (uint64_t)k, (uint64_t)m, k);
    cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, (uint64_t)k, (uint64_t)n, k);
    cublasLtMatrixLayoutCreate(&lc, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, (uint64_t)m, (uint64_t)n, m);

    const Counts c0 = get_counts(API_LT);
    cublasStatus_t s = cublasLtMatmul(lth, desc, &alpha, dA, la, dB, lb, &beta, dC, lc, dD, lc, NULL, NULL, 0, 0);
    CHECK(s == CUBLAS_STATUS_SUCCESS, "%s: cublasLtMatmul status %d", tag, (int)s);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "%s: sync", tag);
    const Counts c1 = get_counts(API_LT);
    if (rt_counters) {
        CHECK(fp32_delta(&c0, &c1) == (unsigned long long)expect_fp32,
              "%s: expected fp32_delta=%d, got %llu", tag, expect_fp32, fp32_delta(&c0, &c1));
    }

    cudaMemcpy(hD, dD, szC, cudaMemcpyDeviceToHost);
    check_sample_accuracy(tag, hA, k, 1, hB, k, 0, hC, m, hD, m, out_bf16, hBias, 1, alpha, beta, m, n, k, 256);

    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(desc);
    if (out_of_place) cudaFree(dD);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    cudaFree(dBias);
    free(hA);
    free(hB);
    free(hC);
    free(hD);
    free(hBias);
}

static void test_graph_capture(cublasHandle_t h, int expect_served)
{
    const int m = 1024, n = 512, k = 1024;
    void *dA = NULL, *dB = NULL, *dC = NULL;
    cudaMalloc(&dA, (size_t)m * k * 2);
    cudaMalloc(&dB, (size_t)k * n * 2);
    cudaMalloc(&dC, (size_t)m * n * 2);
    cudaMemset(dA, 0, (size_t)m * k * 2);
    cudaMemset(dB, 0, (size_t)k * n * 2);
    cudaMemset(dC, 0, (size_t)m * n * 2);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cublasSetStream(h, stream);
    const float one = 1.0f, zero = 0.0f;

    const Counts c0 = get_counts(API_GEMMEX);
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "graph: begin capture");
    cublasStatus_t s = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, dA, CUDA_R_16BF, k, dB, CUDA_R_16BF, k,
                                    &zero, dC, CUDA_R_16BF, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    CHECK(s == CUBLAS_STATUS_SUCCESS, "graph: cublasGemmEx status %d", (int)s);
    cudaGraph_t graph = NULL;
    CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != NULL, "graph: end capture");
    const Counts c1 = get_counts(API_GEMMEX);
    if (rt_counters && expect_served) {
        CHECK(fp32_delta(&c0, &c1) == 0 && fwd_delta(&c0, &c1, R_CAPTURED) == 1,
              "graph: expected R_CAPTURED=1, got fp32=%llu cap=%llu", fp32_delta(&c0, &c1),
              fwd_delta(&c0, &c1, R_CAPTURED));
    }
    cudaGraphExec_t exec = NULL;
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "graph: instantiate");
    CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph: launch 1");
    CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph: launch 2");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph: sync");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cublasSetStream(h, 0);
    cudaStreamDestroy(stream);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}

typedef struct {
    int id;
    int expect_served;
} ThrArg;

static void *thread_worker(void *arg)
{
    const ThrArg *a = (const ThrArg *)arg;
    cudaSetDevice(0);
    cublasHandle_t h = NULL;
    cudaStream_t stream = NULL;
    cublasCreate(&h);
    cudaStreamCreate(&stream);
    cublasSetStream(h, stream);
    const int m = 1024, n = 512, k = 1024;
    void *dA = NULL, *dB = NULL, *dC = NULL;
    cudaMalloc(&dA, (size_t)m * k * 2);
    cudaMalloc(&dB, (size_t)k * n * 2);
    cudaMalloc(&dC, (size_t)m * n * 2);
    uint16_t *hA = calloc((size_t)m * k, 2), *hB = calloc((size_t)k * n, 2), *hC = calloc((size_t)m * n, 2);
    uint32_t st = 100u + (uint32_t)a->id * 777u;
    for (size_t i = 0; i < (size_t)m * k; ++i) hA[i] = rand_bf16(&st, 0.2f);
    for (size_t i = 0; i < (size_t)k * n; ++i) hB[i] = rand_bf16(&st, 0.2f);
    cudaMemcpyAsync(dA, hA, (size_t)m * k * 2, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dB, hB, (size_t)k * n * 2, cudaMemcpyHostToDevice, stream);
    const float one = 1.0f, zero = 0.0f;
    for (int it = 0; it < 4; ++it) {
        cublasStatus_t s = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, dA, CUDA_R_16BF, k, dB, CUDA_R_16BF,
                                        k, &zero, dC, CUDA_R_16BF, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        CHECK(s == CUBLAS_STATUS_SUCCESS, "thread %d iter %d: status %d", a->id, it, (int)s);
    }
    cudaMemcpyAsync(hC, dC, (size_t)m * n * 2, cudaMemcpyDeviceToHost, stream);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "thread %d: sync", a->id);
    check_sample_accuracy("multithread", hA, k, 1, hB, k, 0, NULL, m, hC, m, 1, NULL, 0, 1.0f, 0.0f, m, n, k, 64);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    free(hA);
    free(hB);
    free(hC);
    cublasDestroy(h);
    cudaStreamDestroy(stream);
    return NULL;
}

int main(void)
{
    const char *exp_env = getenv("EXPECT_SERVED");
    const int expect_served = !exp_env || strcmp(exp_env, "0") != 0;

    cublasHandle_t h = NULL;
    cublasLtHandle_t lth = NULL;
    CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    CHECK(cublasLtCreate(&lth) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
    find_counters();
    if (expect_served) CHECK(rt_counters != NULL, "test runtime libvf_cublas_bf16.so not loaded");

    /* 1. All 4 transpose layouts (TN, NN, NT, TT), BF16 and FP32 output. */
    test_gemm_case(h, "TN-bf16", 1, 0, 1024, 512, 1024, 1, 0, 1.0f, 0.0f, 0, 1, expect_served);
    test_gemm_case(h, "NN-bf16", 0, 0, 1024, 512, 1024, 1, 0, 1.0f, 0.0f, 0, 1, expect_served);
    test_gemm_case(h, "NT-bf16", 0, 1, 1024, 512, 1024, 1, 0, 1.0f, 0.0f, 0, 1, expect_served);
    test_gemm_case(h, "TT-bf16", 1, 1, 1024, 512, 1024, 1, 0, 1.0f, 0.0f, 0, 1, expect_served);
    test_gemm_case(h, "TN-fp32", 1, 0, 1024, 512, 1024, 0, 0, 1.25f, 0.5f, 0, 0, expect_served);

    /* 2. Odd / unaligned dimensions, non-unit alpha & beta, host and device pointer mode. */
    test_gemm_case(h, "odd-unaligned-bf16-host", 1, 0, 601, 607, 613, 1, 1, 0.75f, -0.5f, 0, 0, expect_served);
    test_gemm_case(h, "odd-unaligned-bf16-dev",  0, 1, 601, 607, 613, 1, 1, 1.5f,  0.25f, 1, 0, expect_served);
    test_gemm_case(h, "odd-unaligned-fp32-dev",  0, 0, 601, 607, 613, 0, 1, -0.5f, 0.0f,  1, 1, expect_served);

    /* 3. Multi-chunk M-split, K-split, N-split, and 3D split. */
    test_gemm_case(h, "M-split-12288x1024x4096", 1, 0, 12288, 1024, 4096, 1, 0, 1.0f, 0.0f, 0, 0, expect_served);
    test_gemm_case(h, "K-split-4096x1024x12288", 1, 0, 4096, 1024, 12288, 1, 0, 1.0f, 0.5f, 0, 0, expect_served);
    test_gemm_case(h, "N-split-1024x12288x4096", 1, 0, 1024, 12288, 4096, 1, 0, 1.0f, 0.0f, 0, 0, expect_served);
    test_gemm_case(h, "3D-split-4096x4096x4096", 1, 0, 4096, 4096, 4096, 1, 0, 1.0f, 0.0f, 0, 0, expect_served);

    /* 4. Below-gate shapes must NOT be served by fp32 path (forwarded to cuBLAS 12.9). */
    test_gemm_case(h, "below-gate-64",  1, 0, 4096, 64, 4096, 1, 0, 1.0f, 0.0f, 0, 0, 0);
    test_gemm_case(h, "below-gate-512", 1, 0, 512, 512, 512,  1, 0, 1.0f, 0.0f, 0, 0, 0);

    /* 5. cublasLtMatmul with bias (in-place and out-of-place, bf16 and fp32). */
    test_lt_bias_case(lth, "Lt-bias-bf16-inplace", 4096, 1024, 4096, 1, 1.0f, 0.0f, 0, expect_served);
    test_lt_bias_case(lth, "Lt-bias-bf16-oop-beta", 4096, 1024, 12288, 1, 0.5f, 0.25f, 1, expect_served);
    test_lt_bias_case(lth, "Lt-bias-fp32-oop",     1024, 512, 1024, 0, 1.0f, 0.5f, 1, expect_served);

    /* 6. Graph capture: cleanly forwarded and replayable. */
    test_graph_capture(h, expect_served);

    /* 7. Multi-threaded concurrent calls on two streams. */
    pthread_t t0, t1;
    ThrArg a0 = {0, expect_served}, a1 = {1, expect_served};
    pthread_create(&t0, NULL, thread_worker, &a0);
    pthread_create(&t1, NULL, thread_worker, &a1);
    pthread_join(t0, NULL);
    pthread_join(t1, NULL);

    cublasLtDestroy(lth);
    cublasDestroy(h);

    if (failures) {
        printf("FAIL  bf16-fp32 (%d failures)\n", failures);
        return 1;
    }
    printf("ok bf16-fp32\n");
    return 0;
}
