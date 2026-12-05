/* GPU test for cuBLAS bf16 GEMMs in one process that has the GPU the layer targets (Pascal,
 * compute capability 6.1) and a later card (another architecture) beside it, through the bf16tc
 * forwarding libraries (libcublas.so.13, linked by SONAME; under `vf` it serves what its paths
 * cover and forwards the rest to CUDA 12.9's cuBLAS).
 *
 * Each device gets its own handle and the same TN products: bf16 operands, fp32 accumulation, the
 * output bf16 or fp32 (a caller that keeps its fp32 accumulator makes the fp32-output call), shapes
 * the Pascal fp32 path serves (every side at least 256 and deep enough) and shapes below that rule
 * (few tokens: what a server's first request brings, which CUDA 12.9's own bf16 kernels then have
 * to answer), each with the default algo and the tensor-op algo. On the Pascal GPU the fp32 SGEMM
 * path serves the in-bounds calls (the operands exactly widened, the sum in fp32); every forwarded
 * call, on either card, must come back from CUDA 12.9's kernels — the module images of those
 * kernels are adapted for the Pascal GPU, and the later card has to keep running its own code
 * beside that. Every result is checked against an fp64 reference on the host.
 * ARGV[1] (default target-first): which GPU runs first — the loads and the state the first call
 * leaves behind differ with the order.
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static double dot_ref_element(const uint16_t *A, int lda, const uint16_t *B, int ldb, int i, int j, int k)
{
    /* A is column-major k x m with lda = k (op(A) = A^T of the m x k product): op(A)(i, l) at
     * A[i * lda + l]. B is column-major k x n with ldb = k: op(B)(l, j) at B[j * ldb + l]. */
    double acc = 0.0;
    for (int l = 0; l < k; ++l) acc += (double)bf2f(A[(long long)i * lda + l]) * (double)bf2f(B[(long long)j * ldb + l]);
    return acc;
}

/* Sampled fp64 reference. out_bf16 compares the bf16-rounded reference within 2 bf16 ULP of
 * relative error; out fp32 compares the fp64 reference within the fp32 sum's own error. */
static void check_accuracy(const char *tag, const uint16_t *A, const uint16_t *B, const void *got_v, int m, int n, int k,
                           int out_bf16)
{
    const uint16_t *got_b = got_v;
    const float *got_f = got_v;
    uint32_t st = 0x9e3779b9u;
    int bad = 0;
    double max_rel = 0.0;
    for (int s = 0; s < 256; ++s) {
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
        double ref = dot_ref_element(A, k, B, k, i, j, k);
        double ref_q = out_bf16 ? (double)bf2f(f2bf((float)ref)) : ref;
        double g = out_bf16 ? (double)bf2f(got_b[(long long)j * m + i]) : (double)got_f[(long long)j * m + i];
        double rel = fabs(g - ref_q) / (fabs(ref_q) + 1e-2);
        if (rel > max_rel) max_rel = rel;
        if (isnan(g) || rel > (out_bf16 ? 0.02 : 2e-3)) ++bad;
    }
    CHECK(bad == 0, "%s: %d/256 samples off (max_rel=%.4e)", tag, bad, max_rel);
}

/* One TN product on `dev`, checked. Returns nonzero when the call itself failed. */
static int device_case(int dev, int major, int minor, int round, int m, int n, int k, int out_bf16,
                       cublasGemmAlgo_t algo, const char *algo_name)
{
    char tag[112];
    snprintf(tag, sizeof tag, "device %d (cc %d.%d) round %d TN %dx%dx%d %s out=%s", dev, major, minor, round, m, n, k,
             algo_name, out_bf16 ? "bf16" : "fp32");
    CHECK(cudaSetDevice(dev) == cudaSuccess, "%s: cudaSetDevice", tag);
    cublasHandle_t h = NULL;
    CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "%s: cublasCreate", tag);

    const size_t es = out_bf16 ? 2 : 4;
    const size_t szA = (size_t)k * m * 2, szB = (size_t)k * n * 2, szC = (size_t)m * n * es;
    uint16_t *hA = calloc(1, szA), *hB = calloc(1, szB);
    void *hOut = calloc(1, szC);
    uint32_t st = 42u + (uint32_t)(dev * 1000 + round * 77 + n + out_bf16 * 31);
    for (size_t i = 0; i < szA / 2; ++i) hA[i] = rand_bf16(&st, 0.2f);
    for (size_t i = 0; i < szB / 2; ++i) hB[i] = rand_bf16(&st, 0.2f);

    void *dA = NULL, *dB = NULL, *dC = NULL;
    CHECK(cudaMalloc(&dA, szA) == cudaSuccess, "%s: malloc A", tag);
    CHECK(cudaMalloc(&dB, szB) == cudaSuccess, "%s: malloc B", tag);
    CHECK(cudaMalloc(&dC, szC) == cudaSuccess, "%s: malloc C", tag);
    CHECK(cudaMemcpy(dA, hA, szA, cudaMemcpyHostToDevice) == cudaSuccess, "%s: copy A", tag);
    CHECK(cudaMemcpy(dB, hB, szB, cudaMemcpyHostToDevice) == cudaSuccess, "%s: copy B", tag);
    CHECK(cudaMemset(dC, 0, szC) == cudaSuccess, "%s: zero C", tag);

    const float one = 1.0f, zero = 0.0f;
    cublasStatus_t s = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, dA, CUDA_R_16BF, k, dB, CUDA_R_16BF, k,
                                    &zero, dC, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, m, CUBLAS_COMPUTE_32F, algo);
    cudaError_t last = cudaGetLastError();
    CHECK(s == CUBLAS_STATUS_SUCCESS, "%s: cublasGemmEx status %d (%s)", tag, (int)s, cublasGetStatusString(s));
    CHECK(last == cudaSuccess, "%s: pending CUDA error %s", tag, cudaGetErrorString(last));
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "%s: sync", tag);
    CHECK(cudaMemcpy(hOut, dC, szC, cudaMemcpyDeviceToHost) == cudaSuccess, "%s: copy back", tag);
    int called = s == CUBLAS_STATUS_SUCCESS;
    if (called) check_accuracy(tag, hA, hB, hOut, m, n, k, out_bf16);
    printf("%s: cublasGemmEx %s\n", tag, called ? "returned success" : "FAILED");

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    free(hA);
    free(hB);
    free(hOut);
    cublasDestroy(h);
    return !called;
}

int main(int argc, char **argv)
{
    /* 1024x512x1024: in the fp32 path's bounds. 2048x14x2048 and 512x14x2048 (a token dim of a
     * server's first request, the hidden and the kv dims of a 2k-embedding model): below it,
     * forwarded on the Pascal. fp32 out is what a caller with an fp32 accumulator makes. */
    static const struct {
        int m, n, k, out_bf16;
        cublasGemmAlgo_t algo;
        const char *algo_name;
    } cases[] = {
        {1024, 512, 1024, 1, CUBLAS_GEMM_DEFAULT, "default"},
        {1024, 512, 1024, 0, CUBLAS_GEMM_DEFAULT, "default"},
        {2048, 14, 2048, 0, CUBLAS_GEMM_DEFAULT_TENSOR_OP, "tensor-op"},
        {512, 14, 2048, 0, CUBLAS_GEMM_DEFAULT_TENSOR_OP, "tensor-op"},
        {512, 14, 2048, 0, CUBLAS_GEMM_DEFAULT, "default"},
        {512, 512, 512, 0, CUBLAS_GEMM_DEFAULT_TENSOR_OP, "tensor-op"},
    };
    int count = 0;
    CHECK(cudaGetDeviceCount(&count) == cudaSuccess && count >= 1, "needs GPUs, driver says %d", count);
    if (count == 0) return 2;
    /* A build with -DVF_PROBE_ONE may run the cases on one newer card alone: it is the control
     * that says what CUDA 12.9 does there without the layer. The committed test still needs the
     * pair, and says so. */
#if VF_PROBE_ONE
    int only = -1;
    for (int d = 0; d < count; ++d) {
        struct cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, d) == cudaSuccess && p.major * 10 + p.minor != 61) only = d;
    }
    if (only >= 0) {
        int bad = 0;
        for (unsigned c = 0; c < sizeof cases / sizeof cases[0]; ++c)
            bad += device_case(only, 0, 0, 1, cases[c].m, cases[c].n, cases[c].k, cases[c].out_bf16, cases[c].algo,
                               cases[c].algo_name);
        printf("%s bf16-dual-one (%d failed calls)\n", bad ? "FAIL" : "ok", bad);
        return bad != 0;
    }
#endif
    CHECK(count >= 2, "needs two GPUs, driver says %d", count);
    if (count < 2) return 2;
    int target = -1, other = -1, omajor = 0, ominor = 0;
    for (int d = 0; d < count; ++d) {
        struct cudaDeviceProp p;
        CHECK(cudaGetDeviceProperties(&p, d) == cudaSuccess, "props of device %d", d);
        if (p.major * 10 + p.minor == 61) {
            if (target < 0) target = d;
        } else if (other < 0) {
            other = d, omajor = p.major, ominor = p.minor;
        }
    }
    if (target < 0 || other < 0) {
        printf("missing: a GPU of cc 6.1 and one of another beside it (found %d GPUs)\n", count);
        return 2;
    }
    const char *order = argc > 1 ? argv[1] : "target-first";
    int first, second;
    if (!strcmp(order, "other-first"))
        first = other, second = target;
    else
        first = target, second = other;
    printf("order: %s (first device %d, second device %d)\n", order, first, second);

    for (int round = 1; round <= 2; ++round) {
        for (unsigned c = 0; c < sizeof cases / sizeof cases[0]; ++c) {
            device_case(first, first == target ? 6 : omajor, first == target ? 1 : ominor, round, cases[c].m,
                        cases[c].n, cases[c].k, cases[c].out_bf16, cases[c].algo, cases[c].algo_name);
            device_case(second, second == target ? 6 : omajor, second == target ? 1 : ominor, round, cases[c].m,
                        cases[c].n, cases[c].k, cases[c].out_bf16, cases[c].algo, cases[c].algo_name);
        }
    }

    if (failures) {
        printf("FAIL  bf16-dual (%d failures)\n", failures);
        return 1;
    }
    printf("ok bf16-dual\n");
    return 0;
}
