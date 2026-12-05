/*
 * test_dualgpu.c: kernel lookups of one process on two GPUs, where the layer adapts code for the
 * Pascal GPU alone (VF_DEVICE_SM=61, a GTX 1070) and the machine also has a later card (an RTX
 * 3060, sm_86). The image is tests/kernels/k_dualgpu.cu in one fat binary with machine code for
 * sm_75 and sm_86 and the PTX for compute_75: a CUDA 13 wheel's library. What must hold:
 *
 * - the later card runs its own sm_86 code. A library is loaded once for the whole process
 *   (cuLibraryLoadData with no context current, the shape of a CUDA 13 runtime), and the same-name
 *   lookup is made in each context: in the 3060's, every kernel is given, and `later_only` and
 *   `later_trap` — whose sm_75 entries are the diagnostic stub and the trap — launch and write the
 *   values the host computes exactly; the layer refuses nothing there.
 * - the Pascal GPU is given what the layer adapts for it. In the 1070's context the stubs are
 *   given at the lookup and their launches are refused with 218 ("its body prints a diagnostic
 *   and then traps", "its body is a trap and nothing else"), the context goes on, and `scale_all`
 *   runs after the refusals and writes the host's values.
 * - enumerations say three kernels on both GPUs.
 * - the module path keeps its own behaviour: each context loads the image (cuModuleLoadData is
 *   per context), and the same lookups and launches are answered the same way.
 *
 *   test_dualgpu IMAGE library|module
 *
 * library loads IMAGE once with cuLibraryLoadData and looks up with cuLibraryGetKernel and
 * cuKernelGetFunction; module loads it in each context with cuModuleLoadData and looks up with
 * cuModuleGetFunction.
 *
 * Build: gcc -O2 -Wall -o test_dualgpu test_dualgpu.c -ldl
 * Run:   DRVRUN_LIBCUDA=<proxy> ./test_dualgpu tests/kernels/k_dualgpu.135.sm75-sm86.fatbin library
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
    char *data = calloc(1, n + 1); /* PTX text is given with its terminating zero */
    if (data && fread(data, 1, n, f) != (size_t)n) {
        free(data);
        data = NULL;
    }
    fclose(f);
    *size = n;
    return data;
}

#define KERNELS 3
static const char *names[KERNELS] = {"scale_all", "later_only", "later_trap"};

/* One context's story: the lookups, the launches, the values, compared with the host's. `later`
   is 0 for the GPU the layer targets (whose stub launches are refused) and 1 for the other card,
   whose own code runs them. */
static void run_context(int library_mode, void *loaded, void *context, int device, int later) {
    CUresult r;
    printf("device %d (sm_%s), %s interface:\n", device, later ? "86" : "61", library_mode ? "library" : "module");
    snprintf(line, sizeof line, "the context of device %d is current", device);
    check(line, set_current(context) == CUDA_SUCCESS);

    /* The lookups: every kernel of the image is given on both GPUs (a stub is given; its launch
       is what is refused). */
    void *handles[KERNELS] = {0};
    for (int i = 0; i < KERNELS; ++i) {
        if (library_mode) {
            CUresult (*get)(void **, void *, const char *) = API("cuLibraryGetKernel");
            CUresult (*as_function)(void **, void *) = API("cuKernelGetFunction");
            r = get(&handles[i], loaded, names[i]);
            if (!r) r = as_function(&handles[i], handles[i]);
        } else {
            CUresult (*get)(void **, void *, const char *) = API("cuModuleGetFunction");
            r = get(&handles[i], loaded, names[i]);
        }
        snprintf(line, sizeof line, "%s is given at the lookup on device %d (got %d)", names[i], device, r);
        check(line, r == CUDA_SUCCESS && handles[i] != NULL);
    }

    /* The output buffer of this device, zeroed. */
    CUresult (*allocate)(CUdeviceptr *, size_t) = API("cuMemAlloc_v2");
    CUresult (*memset_d32)(CUdeviceptr, unsigned, size_t) = API("cuMemsetD32_v2");
    CUresult (*free_mem)(CUdeviceptr) = API("cuMemFree_v2");
    CUdeviceptr out = 0;
    enum { WORDS = 64 };
    if (allocate(&out, WORDS * sizeof(int)) || memset_d32(out, 0, WORDS)) {
        snprintf(line, sizeof line, "a buffer on device %d", device);
        check(line, 0);
        return;
    }

    /* scale_all on both GPUs: out[i] = i*3 + 5, the host's values exactly. */
    int got[WORDS] = {0};
    int n = WORDS, a = 5;
    void *args_scale[] = {&out, &n, &a};
    r = launch(handles[0], 1, 1, 1, WORDS, 1, 1, 0, NULL, args_scale, NULL);
    int launch_r = r;
    int right = 0;
    if (launch_r == CUDA_SUCCESS && synchronize() == CUDA_SUCCESS && to_host(got, out, sizeof got) == CUDA_SUCCESS) {
        right = 1;
        for (int i = 0; i < WORDS; ++i) right &= got[i] == i * 3 + 5;
    }
    snprintf(line, sizeof line, "scale_all runs on device %d and writes the host's values (launch got %d)", device,
             launch_r);
    check(line, right);

    /* The stubs of the sm_75 code: refused where the layer adapts (218, the context goes on),
       run with their own values on the later card (out[i] = v*7+1, out[i] = v*9-2). */
    for (int i = 1; i < KERNELS; ++i) {
        int v = i == 1 ? 6 : 9;
        void *args[] = {&out, &v};
        r = launch(handles[i], 1, 1, 1, 32, 1, 1, 0, NULL, args, NULL);
        snprintf(line, sizeof line, "%s on device %d (launch got %d)", names[i], device, r);
        if (!later) {
            check(line, r == 218);
            continue;
        }
        if (r != CUDA_SUCCESS) {
            check(line, 0);
            continue;
        }
        memset(got, 0, sizeof got);
        int ok = synchronize() == CUDA_SUCCESS && to_host(got, out, 32 * sizeof(int)) == CUDA_SUCCESS;
        int want = i == 1 ? 6 * 7 + 1 : 9 * 9 - 2;
        for (int j = 0; j < 32; ++j) ok &= got[j] == want;
        snprintf(line, sizeof line, "%s runs on device %d and writes %d (launch got %d)", names[i], device, want, r);
        check(line, ok);
    }
    if (!later) {
        snprintf(line, sizeof line, "the context of device %d goes on after the refusals", device);
        check(line, synchronize() == CUDA_SUCCESS);
    }
    free_mem(out);
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[2], "module") && strcmp(argv[2], "library"))) {
        fprintf(stderr, "usage: test_dualgpu IMAGE module|library\n");
        return 2;
    }
    int library_mode = !strcmp(argv[2], "library");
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

    /* The GPU the layer targets (sm_61: a GTX 1070) and one other card of the process. */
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

    if (library_mode) {
        CUresult (*load)(void **, const void *, int *, void **, unsigned, int *, void **, unsigned) =
            API("cuLibraryLoadData");
        void *loaded = NULL;
        set_current(NULL); /* with no context current, as a runtime loads a library */
        CUresult r = load(&loaded, image, NULL, NULL, 0, NULL, NULL, 0);
        check("the library loads once for the process", r == CUDA_SUCCESS);
        if (r) return 1;

        /* The later card first, as a program that read its capability would: it must run its own
           code, refused by nothing. */
        run_context(library_mode, loaded, context_other, other, 1);
        run_context(library_mode, loaded, context_target, target, 0);

        /* Enumeration says the three kernels on both GPUs. */
        for (int pass = 0; pass < 2; ++pass) {
            int device = pass ? target : other;
            void *context = pass ? context_target : context_other;
            set_current(context);
            CUresult (*count_of)(unsigned *, void *) = API("cuLibraryGetKernelCount");
            unsigned count = 0;
            CUresult cr = count_of(&count, loaded);
            snprintf(line, sizeof line, "cuLibraryGetKernelCount on device %d says 3 (got %d, %u)", device, cr, count);
            check(line, cr == CUDA_SUCCESS && count == 3);
            void *kernels[3] = {0};
            CUresult (*enumerate)(void **, unsigned, void *) = API("cuLibraryEnumerateKernels");
            CUresult er = enumerate(kernels, 3, loaded);
            snprintf(line, sizeof line, "cuLibraryEnumerateKernels on device %d gives 3 kernels (got %d)", device, er);
            check(line, er == CUDA_SUCCESS && kernels[0] && kernels[1] && kernels[2]);
        }
    } else {
        CUresult (*load)(void **, const void *) = API("cuModuleLoadData");
        CUresult (*unload)(void *) = API("cuModuleUnload");
        /* Each context loads the image for itself; the later card first. */
        set_current(context_other);
        void *loaded = NULL;
        CUresult r = load(&loaded, image);
        check("the image loads in the other card's context", r == CUDA_SUCCESS);
        if (r) return 1;
        run_context(library_mode, loaded, context_other, other, 1);
        unload(loaded);

        set_current(context_target);
        loaded = NULL;
        r = load(&loaded, image);
        check("the image loads in the target's context", r == CUDA_SUCCESS);
        if (r) return 1;
        run_context(library_mode, loaded, context_target, target, 0);
        unload(loaded);
    }

    puts(failed ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
    return failed;
}
