/*
 * test_memmodel.c: a library whose kernels hold the instructions that came with the
 * memory-consistency model of the PTX ISA (tests/kernels/k_memmodel.cu, compressed as
 * `nvcc -compress-mode=size` compresses the entries of a CUDA 13 wheel's library) in one process
 * on two GPUs, where the layer adapts code for the Pascal GPU alone (VF_DEVICE_SM=61, a GTX 1070)
 * and the machine also has a later card (an RTX 3060, sm_86). The instructions (`st.relaxed.gpu`,
 * `ld.relaxed.gpu`, `atom.add.release.gpu`, `ld.acquire.gpu`, `nanosleep`) are of sm_70 and later:
 * where the driver compiles the module after the load, one of them left in makes the whole module
 * fail ("a PTX JIT compilation failed", every kernel of it gone). The layer lowers them: `.relaxed`
 * is no ordering, which an unqualified statement is on this GPU; the acquire and release semantics
 * become the fence the GPU has (`membar`, as nvcc's own sm_61 output fences them); `nanosleep`, only
 * a hint, goes. What must hold:
 *
 * - both kernels are given at the lookup and run on both GPUs, refused by nothing: on the later
 *   card their own sm_86 code, on the Pascal GPU the lowered PTX -- and the values are the host's
 *   exact ones on both (`relaxed_flags`: tag 0xabc0000000000000 | (i*7+1), then i*7+1;
 *   `gated_add`: old + seen + i = i + 1, the cell of one thread having no other writer).
 *
 *   test_memmodel IMAGE
 *
 * Build: gcc -O2 -Wall -o test_memmodel test_memmodel.c -ldl
 * Run:   DRVRUN_LIBCUDA=<proxy> ./test_memmodel tests/kernels/k_memmodel.135.sm75-sm86.compressed.fatbin
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef unsigned long long CUdeviceptr;

#define CUDA_SUCCESS 0
#define CAPABILITY_MAJOR 75
#define CAPABILITY_MINOR 76
#define THREADS 64
#define TAG_HIGH 0xabc0000000000000ull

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
static CUresult (*memset_d32)(CUdeviceptr, unsigned, size_t);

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

static void *get_kernel(void *loaded, const char *name, CUresult *got) {
    CUresult (*get)(void **, void *, const char *) = API("cuLibraryGetKernel");
    CUresult (*as_function)(void **, void *) = API("cuKernelGetFunction");
    void *kernel = NULL, *function = NULL;
    *got = get(&kernel, loaded, name);
    if (!*got) *got = as_function(&function, kernel);
    return *got ? NULL : function;
}

/* One context's story: both kernels run on every GPU, the host's exact values. */
static void run_context(void *loaded, void *context, int device, int later) {
    CUresult r;
    (void)later;
    printf("device %d (sm_%s):\n", device, later ? "86" : "61");
    snprintf(line, sizeof line, "the context of device %d is current", device);
    check(line, set_current(context) == CUDA_SUCCESS);

    CUresult (*allocate)(CUdeviceptr *, size_t) = API("cuMemAlloc_v2");
    CUresult (*free_mem)(CUdeviceptr) = API("cuMemFree_v2");
    void *flags_kernel = get_kernel(loaded, "relaxed_flags", &r);
    snprintf(line, sizeof line, "relaxed_flags is given at the lookup on device %d (got %d)", device, r);
    check(line, r == CUDA_SUCCESS && flags_kernel);
    void *gated_kernel = get_kernel(loaded, "gated_add", &r);
    snprintf(line, sizeof line, "gated_add is given at the lookup on device %d (got %d)", device, r);
    check(line, r == CUDA_SUCCESS && gated_kernel);

    /* relaxed_flags: the even results are the tag, the odd ones the value of the thread. */
    CUdeviceptr flags = 0;
    enum { FLAG_WORDS = 4 * THREADS };
    if (allocate(&flags, FLAG_WORDS * 8) || memset_d32(flags, 0, FLAG_WORDS * 2)) {
        snprintf(line, sizeof line, "a buffer on device %d", device);
        check(line, 0);
        return;
    }
    unsigned long long got_flags[FLAG_WORDS];
    memset(got_flags, 0, sizeof got_flags);
    void *args_flags[] = {&flags};
    r = launch(flags_kernel, 1, 1, 1, THREADS, 1, 1, 0, NULL, args_flags, NULL);
    int right = 0;
    if (r == CUDA_SUCCESS && synchronize() == CUDA_SUCCESS && to_host(got_flags, flags, sizeof got_flags) == CUDA_SUCCESS) {
        right = 1;
        for (int i = 0; i < THREADS; ++i) {
            unsigned long long value = (unsigned long long)(unsigned)(i * 7 + 1);
            right &= got_flags[2 * THREADS + 2 * i] == (TAG_HIGH | value) && got_flags[2 * THREADS + 2 * i + 1] == value;
        }
    }
    snprintf(line, sizeof line, "relaxed_flags runs on device %d and writes the tags and values of the host (launch got %d)",
             device, r);
    check(line, right);
    free_mem(flags);

    /* gated_add: the cell of one thread has no other writer: old is 0, seen 1, result i + 1.
       The kernel writes its cells at [0, THREADS) and its results at [2 * THREADS, 3 * THREADS). */
    CUdeviceptr gates = 0;
    enum { GATE_WORDS = 3 * THREADS };
    if (allocate(&gates, GATE_WORDS * 4) || memset_d32(gates, 0, GATE_WORDS)) {
        snprintf(line, sizeof line, "a buffer on device %d", device);
        check(line, 0);
        return;
    }
    unsigned got_gates[GATE_WORDS];
    memset(got_gates, 0, sizeof got_gates);
    void *args_gated[] = {&gates};
    r = launch(gated_kernel, 1, 1, 1, THREADS, 1, 1, 0, NULL, args_gated, NULL);
    right = 0;
    if (r == CUDA_SUCCESS && synchronize() == CUDA_SUCCESS && to_host(got_gates, gates, sizeof got_gates) == CUDA_SUCCESS) {
        right = 1;
        for (int i = 0; i < THREADS; ++i) right &= got_gates[2 * THREADS + i] == (unsigned)(i + 1);
    }
    snprintf(line, sizeof line, "gated_add runs on device %d and writes the sums of the host (launch got %d)", device, r);
    check(line, right);
    free_mem(gates);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: test_memmodel IMAGE\n");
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
    memset_d32 = API("cuMemsetD32_v2");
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
