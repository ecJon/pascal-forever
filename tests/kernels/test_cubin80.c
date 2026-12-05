/*
 * test_cubin80.c: a library whose image is machine code alone (a bare sm_80 cubin, what CUDA
 * 12.9's cuBLAS loads for a bf16 kernel family), in one process that has the GPU the layer targets
 * (a GTX 1070, VF_DEVICE_SM=61) and a later card (an RTX 3060, sm_86) beside it. The image is
 * tests/kernels/k_tc80.135.sm80.cubin, k_tc_dualgpu.cu compiled for sm_80: `scale_all`, whose
 * machine code lifts to PTX for the Pascal, and `tc_product`, whose tensor-core product has no
 * sm_61 sequence and is refused there. One cuLibraryLoadData with no context current (the shape of
 * a library), then the lookups in each context; then the same image loaded per context with
 * cuModuleLoadData, which the layer gives each context as its own, for the reference of what the
 * later card's own machine code writes. What must hold:
 *
 * - the later card runs its own machine code from the library: both kernels are given at the
 *   lookup in its context (where the machine code is dropped, the lookup of `tc_product` fails
 *   with 500, and a caller the size of cuBLAS answers an internal error to the program), both
 *   launch, `scale_all` writes the host's exact values, and `tc_product` writes the very floats
 *   the module interface's launch of the same machine code writes (the m16n8k8 fragments of the
 *   sm_80 build have no figure the host can predict, but its own code is deterministic; what the
 *   layer must not do is answer the lookup with something else's).
 * - the Pascal GPU is served by the lift: `scale_all` is given, launches, and writes the host's
 *   values; `tc_product` is refused at the lookup (218, NULL), the context goes on, and
 *   `scale_all` runs after the refusal.
 * - enumerations: two kernels on the later card; on the Pascal, whose module holds no code the
 *   lift refused, one.
 *
 *   test_cubin80 IMAGE
 *
 * Build: gcc -O2 -Wall -o test_cubin80 test_cubin80.c -ldl
 * Run:   DRVRUN_LIBCUDA=<proxy> ./test_cubin80 tests/kernels/k_tc80.135.sm80.cubin
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef unsigned long long CUdeviceptr;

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

/* tc_product's output of one launch, 16 threads of 4 accumulators. */
enum { TC_WORDS = 64 };

/* One launch of `scale_all` and, where `tc` is not NULL, one of `tc_product` on the current
   context; `tc` takes what `tc_product` wrote. Returns nonzero when a launch failed. */
static int run_kernels(void **handles, CUdeviceptr out, float *tc) {
    CUresult (*memset_d32)(CUdeviceptr, unsigned, size_t) = API("cuMemsetD32_v2");
    int n = TC_WORDS, a = 5;
    int got[TC_WORDS] = {0};
    void *args_scale[] = {&out, &n, &a};
    CUresult r = launch(handles[0], 1, 1, 1, TC_WORDS, 1, 1, 0, NULL, args_scale, NULL);
    int right = 0;
    if (r == CUDA_SUCCESS && synchronize() == CUDA_SUCCESS && to_host(got, out, sizeof got) == CUDA_SUCCESS) {
        right = 1;
        for (int i = 0; i < TC_WORDS; ++i) right &= got[i] == i * 3 + a;
    }
    snprintf(line, sizeof line, "scale_all runs and writes the host's values (launch got %d)", r);
    check(line, right);
    if (!tc) return r != CUDA_SUCCESS;
    void *args_tc[] = {&out};
    memset_d32(out, 0, TC_WORDS);
    r = launch(handles[1], 1, 1, 1, TC_WORDS / 4, 1, 1, 0, NULL, args_tc, NULL);
    int wrote = 0;
    if (r == CUDA_SUCCESS && synchronize() == CUDA_SUCCESS && to_host(tc, out, TC_WORDS * sizeof(float)) == CUDA_SUCCESS) {
        wrote = 1;
        for (int i = 0; i < TC_WORDS; ++i) wrote &= !isnan(tc[i]);
    }
    snprintf(line, sizeof line, "tc_product launches and writes (launch got %d)", r);
    check(line, r == CUDA_SUCCESS && wrote);
    return r != CUDA_SUCCESS;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: test_cubin80 IMAGE\n");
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
        fprintf(stderr, "missing: a device of sm_61 and one of another architecture (found sm_61 at %d, other at %d)\n",
                target, other);
        return 2;
    }

    void *context_target = NULL, *context_other = NULL;
    if (retain(&context_target, target) || retain(&context_other, other)) {
        fprintf(stderr, "no primary context\n");
        return 2;
    }
    printf("%s, one process on devices %d (sm_61) and %d (the other card)\n", argv[1], target, other);

    CUresult (*allocate)(CUdeviceptr *, size_t) = API("cuMemAlloc_v2");
    CUresult (*free_mem)(CUdeviceptr) = API("cuMemFree_v2");

    /* The library interface: one load for the process, no context current. The later card first,
       as a program that read its capability would. */
    CUresult (*load)(void **, const void *, int *, void **, unsigned, int *, void **, unsigned) =
        API("cuLibraryLoadData");
    void *loaded = NULL;
    set_current(NULL);
    CUresult lr = load(&loaded, image, NULL, NULL, 0, NULL, NULL, 0);
    check("the library loads once for the process", lr == CUDA_SUCCESS);
    if (lr) return 1;

    set_current(context_other);
    printf("device %d (the later card), library interface:\n", other);
    void *handles[KERNELS] = {0};
    for (int i = 0; i < KERNELS; ++i) {
        CUresult (*get)(void **, void *, const char *) = API("cuLibraryGetKernel");
        CUresult r = get(&handles[i], loaded, names[i]);
        if (!r) {
            CUresult (*as_function)(void **, void *) = API("cuKernelGetFunction");
            r = as_function(&handles[i], handles[i]);
        }
        snprintf(line, sizeof line, "%s is given at the lookup on device %d (got %d)", names[i], other, r);
        check(line, r == CUDA_SUCCESS && handles[i] != NULL);
    }
    CUdeviceptr out = 0;
    if (allocate(&out, TC_WORDS * sizeof(float))) {
        check("a buffer on the later card", 0);
        return 1;
    }
    float tc_library[TC_WORDS] = {0}, tc_again[TC_WORDS] = {0};
    if (!run_kernels(handles, out, tc_library)) {
        run_kernels(handles, out, tc_again);
        snprintf(line, sizeof line, "tc_product on device %d writes the same of every launch", other);
        check(line, !memcmp(tc_library, tc_again, sizeof tc_again));
    }
    free_mem(out);

    /* The GPU the layer targets: the lift serves `scale_all`, `tc_product` is refused at the
       lookup (218), and the context goes on. */
    set_current(context_target);
    printf("device %d (sm_61), library interface:\n", target);
    for (int i = 0; i < KERNELS; ++i) {
        CUresult (*get)(void **, void *, const char *) = API("cuLibraryGetKernel");
        void *handle = NULL;
        CUresult gr = get(&handle, loaded, names[i]);
        snprintf(line, sizeof line, "%s on device %d at the lookup (got %d)", names[i], target, gr);
        if (i == 0)
            check(line, gr == CUDA_SUCCESS && handle != NULL);
        else
            check(line, gr == 218 && handle == NULL);
        handles[i] = handle;
    }
    if (allocate(&out, TC_WORDS * sizeof(float))) {
        check("a buffer on the Pascal", 0);
        return 1;
    }
    run_kernels(handles, out, NULL);
    snprintf(line, sizeof line, "the context of device %d goes on after the refusal", target);
    check(line, synchronize() == CUDA_SUCCESS);
    free_mem(out);

    /* Enumeration: two kernels on the later card; on the Pascal, whose module holds no code the
       lift refused, one. */
    for (int pass = 0; pass < 2; ++pass) {
        int device = pass ? target : other;
        void *context = pass ? context_target : context_other;
        set_current(context);
        CUresult (*count_of)(unsigned *, void *) = API("cuLibraryGetKernelCount");
        unsigned count = 0;
        CUresult cr = count_of(&count, loaded);
        snprintf(line, sizeof line, "cuLibraryGetKernelCount on device %d says %d (got %d, %u)", device,
                 pass ? 1 : 2, cr, count);
        check(line, cr == CUDA_SUCCESS && count == (pass ? 1u : 2u));
        void *kernels[2] = {0};
        CUresult (*enumerate)(void **, unsigned, void *) = API("cuLibraryEnumerateKernels");
        CUresult er = enumerate(kernels, count, loaded);
        snprintf(line, sizeof line, "cuLibraryEnumerateKernels on device %d gives %u kernels (got %d)", device, count,
                 er);
        check(line, er == CUDA_SUCCESS && (count == 0 || (kernels[0] && (count < 2 || kernels[1]))));
    }

    /* The module interface: each context loads the image as its own. On the later card that is
       the machine code as it was, and its tc_product is the reference the library's launch must
       have matched. */
    CUresult (*mload)(void **, const void *) = API("cuModuleLoadData");
    CUresult (*munload)(void *) = API("cuModuleUnload");
    set_current(context_other);
    printf("device %d (the later card), module interface:\n", other);
    void *mod = NULL;
    if (mload(&mod, image) || !mod) {
        check("the image loads in the later card's context", 0);
        return 1;
    }
    for (int i = 0; i < KERNELS; ++i) {
        CUresult (*get)(void **, void *, const char *) = API("cuModuleGetFunction");
        CUresult r = get(&handles[i], mod, names[i]);
        snprintf(line, sizeof line, "%s is given at the lookup on device %d (got %d)", names[i], other, r);
        check(line, r == CUDA_SUCCESS && handles[i] != NULL);
    }
    if (allocate(&out, TC_WORDS * sizeof(float))) {
        check("a buffer on the later card", 0);
        return 1;
    }
    float tc_module[TC_WORDS] = {0};
    run_kernels(handles, out, tc_module);
    snprintf(line, sizeof line, "the library's tc_product on device %d wrote the module's machine code's floats", other);
    check(line, !memcmp(tc_library, tc_module, sizeof tc_module));
    free_mem(out);
    munload(mod);

    set_current(context_target);
    printf("device %d (sm_61), module interface:\n", target);
    mod = NULL;
    if (mload(&mod, image) || !mod) {
        check("the image loads in the Pascal's context", 0);
        return 1;
    }
    for (int i = 0; i < KERNELS; ++i) {
        CUresult (*get)(void **, void *, const char *) = API("cuModuleGetFunction");
        void *handle = NULL;
        CUresult gr = get(&handle, mod, names[i]);
        snprintf(line, sizeof line, "%s on device %d at the lookup (got %d)", names[i], target, gr);
        if (i == 0)
            check(line, gr == CUDA_SUCCESS && handle != NULL);
        else
            check(line, gr == 218 && handle == NULL);
        handles[i] = handle;
    }
    if (allocate(&out, TC_WORDS * sizeof(float))) {
        check("a buffer on the Pascal", 0);
        return 1;
    }
    run_kernels(handles, out, NULL);
    check("the Pascal's context goes on", synchronize() == CUDA_SUCCESS);
    free_mem(out);
    munload(mod);

    puts(failed ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
    return failed;
}
