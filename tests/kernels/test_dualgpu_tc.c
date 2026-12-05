/*
 * test_dualgpu_tc.c: a library with a tensor-core product (tests/kernels/k_tc_dualgpu.cu, compressed
 * as `nvcc -compress-mode=size` compresses the entries of a CUDA 13 wheel's library) in one process
 * on two GPUs, where the layer adapts code for the Pascal GPU alone (VF_DEVICE_SM=61, a GTX 1070)
 * and the machine also has a later card (an RTX 3060, sm_86). What must hold:
 *
 * - the later card runs its own code for both kernels, refused by nothing: `scale_all` writes the
 *   host's exact values, and `tc_product` -- whose A is four 1.0 halves, B two 2.0 halves, k 8, so
 *   every accumulator of every thread is 16.0f exactly -- writes 16.0f to each word.
 * - the Pascal GPU has no tensor cores: `tc_product` is refused there at the lookup (218, NULL, one
 *   line that says why), and `scale_all` runs and writes the host's values. The refusal is the
 *   layer's own; the module the driver compiles for the context holds no function it refuses, so
 *   the whole library is usable on the GPU the layer targets (a launch of `scale_all` after the
 *   refusal succeeds).
 *
 *   test_dualgpu_tc IMAGE library
 *
 * Build: gcc -O2 -Wall -o test_dualgpu_tc test_dualgpu_tc.c -ldl
 * Run:   DRVRUN_LIBCUDA=<proxy> ./test_dualgpu_tc tests/kernels/k_tc_dualgpu.135.sm75-sm86.compressed.fatbin
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef unsigned long long CUdeviceptr;
typedef unsigned c_uint;

#define CUDA_SUCCESS 0
#define CAPABILITY_MAJOR 75
#define CAPABILITY_MINOR 76

static void *cuda;
#define API(name) dlsym(cuda, name)
static int failed;
static char line[300];

static void check(const char *what, int ok) {
    printf("  %s  %s\n", ok ? "ok    " : "WRONG ", what);
    failed |= !ok;
}

typedef CUresult (*launch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *,
                             void **, void **);

static launch_t launch;
static CUresult (*set_current)(void *);
static CUresult (*synchronize)(void);
static CUresult (*to_host)(void *, CUdeviceptr, size_t);

static char *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *data = calloc(1, n + 1);
    if (data && fread(data, 1, n, f) != (size_t)n) {
        free(data);
        data = NULL;
    }
    fclose(f);
    *size = n;
    return data;
}

#define KERNELS 2
static const char *names[KERNELS] = {"scale_all", "tc_product"};

/* One context's story. `later`: the card whose own sm_86 code runs both kernels; on the GPU the
   layer targets `tc_product` is refused at the lookup. */
static void run_context(void *loaded, void *context, int device, int later) {
    CUresult r;
    printf("device %d (sm_%s):\n", device, later ? "86" : "61");
    snprintf(line, sizeof line, "the context of device %d is current", device);
    check(line, set_current(context) == CUDA_SUCCESS);

    void *handles[KERNELS] = {0};
    for (int i = 0; i < KERNELS; ++i) {
        CUresult (*get)(void **, void *, const char *) = API("cuLibraryGetKernel");
        CUresult (*as_function)(void **, void *) = API("cuKernelGetFunction");
        r = get(&handles[i], loaded, names[i]);
        if (!r) r = as_function(&handles[i], handles[i]);
        snprintf(line, sizeof line, "%s is given at the lookup on device %d (got %d)", names[i], device, r);
        check(line, later ? r == CUDA_SUCCESS && handles[i] != NULL : (i == 0 ? r == CUDA_SUCCESS : r == 218));
    }

    CUresult (*allocate)(CUdeviceptr *, size_t) = API("cuMemAlloc_v2");
    CUresult (*memset_d32)(CUdeviceptr, unsigned, size_t) = API("cuMemsetD32_v2");
    CUresult (*free_mem)(CUdeviceptr) = API("cuMemFree_v2");
    CUdeviceptr out = 0;
    enum { WORDS = 128 }; /* 32 threads x 4 accumulators of tc_product */
    if (allocate(&out, WORDS * sizeof(int)) || memset_d32(out, 0, WORDS)) {
        snprintf(line, sizeof line, "a buffer on device %d", device);
        check(line, 0);
        return;
    }

    /* scale_all: out[i] = i*3 + 5, the host's values exactly. */
    int got[WORDS] = {0};
    int n = WORDS, a = 5;
    void *args_scale[] = {&out, &n, &a};
    r = launch(handles[0], 1, 1, 1, WORDS, 1, 1, 0, NULL, args_scale, NULL);
    int right = 0;
    if (r == CUDA_SUCCESS && synchronize() == CUDA_SUCCESS && to_host(got, out, sizeof got) == CUDA_SUCCESS) {
        right = 1;
        for (int i = 0; i < WORDS; ++i) right &= got[i] == i * 3 + 5;
    }
    snprintf(line, sizeof line, "scale_all runs on device %d and writes the host's values (launch got %d)", device, r);
    check(line, right);

    /* tc_product: 128 words of 16.0f, exactly, on the card whose code has the product. */
    r = 0;
    if (handles[1]) {
        void *args_tc[] = {&out};
        r = launch(handles[1], 1, 1, 1, 32, 1, 1, 0, NULL, args_tc, NULL);
        if (r == CUDA_SUCCESS) {
            memset(got, 0, sizeof got);
            int ok = synchronize() == CUDA_SUCCESS && to_host(got, out, sizeof got) == CUDA_SUCCESS;
            for (int i = 0; i < WORDS; ++i) {
                unsigned word = (unsigned)got[i];
                ok &= word == 0x41800000u; /* 16.0f */
            }
            snprintf(line, sizeof line, "tc_product runs on device %d and writes 16.0f everywhere (launch got %d)",
                     device, r);
            check(line, later && ok);
        }
    }
    if (!later) {
        snprintf(line, sizeof line, "the context of device %d goes on after the refusal", device);
        check(line, synchronize() == CUDA_SUCCESS);
    }
    free_mem(out);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: test_dualgpu_tc IMAGE\n");
        return 2;
    }
    const char *path = getenv("DRVRUN_LIBCUDA");
    cuda = dlopen(path ? path : "libcuda.so.1", RTLD_NOW);
    if (!cuda) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    size_t size = 0;
    char *image = read_file(argv[1], &size);
    if (!image) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 2;
    }
    CUresult (*init)(unsigned) = API("cuInit");
    CUresult (*get_count)(int *) = API("cuDeviceGetCount");
    CUresult (*attribute)(int *, int, int) = API("cuDeviceGetAttribute");
    CUresult (*retain)(void **, int) = API("cuDevicePrimaryCtxRetain");
    set_current = API("cuCtxSetCurrent");
    synchronize = API("cuCtxSynchronize");
    launch = API("cuLaunchKernel");
    to_host = API("cuMemcpyDtoH_v2");
    int devices = 0;
    if (init(0) || get_count(&devices) || devices < 1) {
        fprintf(stderr, "no CUDA device\n");
        return 2;
    }
    int target = -1, other = -1;
    for (int d = 0; d < devices; ++d) {
        int major = 0, minor = 0;
        if (attribute(&major, CAPABILITY_MAJOR, d) || attribute(&minor, CAPABILITY_MINOR, d)) continue;
        if (major * 10 + minor == 61) {
            if (target < 0) target = d;
        } else if (other < 0) {
            other = d;
        }
    }
    if (target < 0 || other < 0) {
        fprintf(stderr,
                "missing: a device of sm_61 and one of another architecture (found sm_61 at %d, other at %d)\n",
                target, other);
        return 2;
    }

    void *context_target = NULL, *context_other = NULL;
    if (retain(&context_target, target) || retain(&context_other, other)) {
        fprintf(stderr, "no primary context\n");
        return 2;
    }
    printf("%s, one process on devices %d (sm_61) and %d (the other card)\n", argv[1], target, other);

    CUresult (*load)(void **, const void *, int *, void **, unsigned, int *, void **, unsigned) =
        API("cuLibraryLoadData");
    void *loaded = NULL;
    set_current(NULL); /* with no context current, as a runtime loads a library */
    CUresult r = load(&loaded, image, NULL, NULL, 0, NULL, NULL, 0);
    check("the library loads once for the process", r == CUDA_SUCCESS);
    if (r) return 1;

    /* The later card first, as a program that read its capability would. */
    run_context(loaded, context_other, other, 1);
    run_context(loaded, context_target, target, 0);

    puts(failed ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
    return failed;
}
