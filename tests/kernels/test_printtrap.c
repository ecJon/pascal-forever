/*
 * test_printtrap.c: the stub that prints and traps (a kernel whose instructions no GPU of the
 * image's code runs, emitted for them as a diagnostic print and then __trap(); the body of
 * `print_trap` of tests/kernels/k_printtrap.cu, machine code for sm_75 or the PTX of it) is given
 * at the lookup and answered about, as NVIDIA's driver does, but not launched: a launch returns
 * 218, the context survives, and the kernels that are code run — the one that traps only behind a
 * test writes its result after the refusal, the one that prints and comes back runs, and an empty
 * one runs. The same holds of the kernel whose body is a trap and nothing else (`trap_only`
 * beside them) and not of the empty one.
 *
 * Where the machine code of the image cannot be translated for the device at all (the sm_61 word
 * translator and the lift have no forms for the local store and the trap of the stub), the kernels
 * are refused at the lookup instead (218, "cannot run on this GPU"): the `lookup-refused` mode
 * expects that, and that the empty kernel is given and runs.
 *
 *   test_printtrap IMAGE module|library given
 *   test_printtrap IMAGE module|library lookup-refused
 *
 * module loads IMAGE with cuModuleLoadData; library with cuLibraryLoadData (a deferred library
 * unless VF_LAZY=0).
 *
 * Build: gcc -O2 -Wall -o test_printtrap test_printtrap.c -ldl
 * Run:   DRVRUN_LIBCUDA=<proxy> CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> \
 *            ./test_printtrap tests/kernels/k_printtrap.135.sm75.ptx module given
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef unsigned long long CUdeviceptr;

static void *cuda;
#define API(name) dlsym(cuda, name)
static int failed;

static void check(const char *what, int ok) {
    printf("  %s  %s\n", ok ? "ok    " : "WRONG ", what);
    failed |= !ok;
}

typedef CUresult (*launch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *,
                             void **, void **);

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

int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[2], "module") && strcmp(argv[2], "library")) ||
        (strcmp(argv[3], "given") && strcmp(argv[3], "lookup-refused"))) {
        fprintf(stderr, "usage: test_printtrap IMAGE module|library given|lookup-refused\n");
        return 2;
    }
    int library_mode = !strcmp(argv[2], "library");
    int lookup_refused = !strcmp(argv[3], "lookup-refused");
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
    CUresult (*retain)(void **, int) = API("cuDevicePrimaryCtxRetain");
    CUresult (*set_current)(void *) = API("cuCtxSetCurrent");
    CUresult (*allocate)(CUdeviceptr *, size_t) = API("cuMemAlloc_v2");
    CUresult (*to_host)(void *, CUdeviceptr, size_t) = API("cuMemcpyDtoH_v2");
    CUresult (*memset_d32)(CUdeviceptr, unsigned, size_t) = API("cuMemsetD32_v2");
    CUresult (*synchronize)(void) = API("cuCtxSynchronize");
    launch_t launch = API("cuLaunchKernel");
    void *context = NULL;
    CUdeviceptr out = 0;
    if (init(0) || retain(&context, 0) || set_current(context) || allocate(&out, 32 * sizeof(int))) {
        fprintf(stderr, "no CUDA context\n");
        return 2;
    }
    printf("%s through the %s interface (%s)\n", argv[1], argv[2], argv[3]);

    void *loaded = NULL;
    CUresult r;
    if (library_mode) {
        CUresult (*load)(void **, const void *, int *, void **, unsigned, int *, void **, unsigned) =
            API("cuLibraryLoadData");
        r = load(&loaded, image, NULL, NULL, 0, NULL, NULL, 0);
    } else {
        CUresult (*load)(void **, const void *) = API("cuModuleLoadData");
        r = load(&loaded, image);
    }
    check("the image loads", r == 0);
    if (r) return 1;

    /* The functions, as a program takes them: from the module, or the library's kernel and its
       function in this context. In the lookup-refused mode, the four whose machine code no sm_61
       route translates (the stub's local store and its trap, the trap of `trap_only` and of
       `store_then_trap`, the trap behind `guarded_trap`'s test) are refused at the lookup with
       their reason, and the two that translate (print_ret, empty) are given. */
    void *kernels[6] = {0}, *functions[6] = {0};
    const char *names[6] = {"print_trap", "print_ret", "guarded_trap", "trap_only", "empty", "store_then_trap"};
    const int refused_lookup[6] = {1, 0, 1, 1, 0, 1};
    char line[300];
    for (int i = 0; i < 6; ++i) {
        if (library_mode) {
            CUresult (*get)(void **, void *, const char *) = API("cuLibraryGetKernel");
            CUresult (*as_function)(void **, void *) = API("cuKernelGetFunction");
            r = get(&kernels[i], loaded, names[i]);
            if (!r) r = as_function(&functions[i], kernels[i]);
        } else {
            CUresult (*get)(void **, void *, const char *) = API("cuModuleGetFunction");
            r = get(&functions[i], loaded, names[i]);
        }
        snprintf(line, sizeof line, "%s is given at the lookup (got %d)", names[i], r);
        int given = !refused_lookup[i] || !lookup_refused;
        check(line, given ? (r == 0 && functions[i] != NULL) : (r == 218 && functions[i] == NULL));
    }
    void *print_trap = functions[0], *print_ret = functions[1], *guarded_trap = functions[2],
         *trap_only = functions[3], *empty = functions[4];

    if (lookup_refused) {
        /* Given all the same: the empty kernel, which the word translation serves. (print_ret is
           given too, by the lift; its launch is not made here: the lift's PTX for a kernel that
           calls vprintf faults on this GPU — a matter of the lift, not of the stubs this test is
           of. The PTX cases, which take the program's own PTX, run it.) */
        r = launch(empty, 1, 1, 1, 32, 1, 1, 0, NULL, NULL, NULL);
        if (!r) r = synchronize();
        snprintf(line, sizeof line, "empty runs (got %d)", r);
        check(line, r == 0);
        puts(failed ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
        return failed;
    }

    /* Asked about: answered. */
    int value = 0;
    CUresult (*attribute)(int *, int, void *) = API("cuFuncGetAttribute");
    r = attribute(&value, 0 /* CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK */, print_trap);
    snprintf(line, sizeof line, "cuFuncGetAttribute(print_trap) is answered (got %d, %d threads)", r, value);
    check(line, r == 0 && value > 0);

    /* Launched: refused, and the driver not called. */
    r = launch(print_trap, 1, 1, 1, 32, 1, 1, 0, NULL, NULL, NULL);
    snprintf(line, sizeof line, "cuLaunchKernel(print_trap) is refused with 218 (got %d)", r);
    check(line, r == 218);
    if (library_mode) {
        r = launch(kernels[0], 1, 1, 1, 32, 1, 1, 0, NULL, NULL, NULL);
        snprintf(line, sizeof line,
                 "cuLaunchKernel with the library's kernel print_trap is refused with 218 (got %d)", r);
        check(line, r == 218);
    }
    r = synchronize();
    snprintf(line, sizeof line, "the context goes on (cuCtxSynchronize %d)", r);
    check(line, r == 0);

    /* The kernel whose body is a trap and nothing else: refused the same way. */
    r = launch(trap_only, 1, 1, 1, 32, 1, 1, 0, NULL, NULL, NULL);
    snprintf(line, sizeof line, "cuLaunchKernel(trap_only) is refused with 218 (got %d)", r);
    check(line, r == 218);

    /* Code runs after the refusals, with a result read back: the one that traps behind its test
       (v = 0) writes 7, the one that prints and comes back runs, the empty one runs. */
    int got[32] = {0};
    int v = 0;
    void *args[] = {&out, &v};
    r = launch(guarded_trap, 1, 1, 1, 32, 1, 1, 0, NULL, args, NULL);
    if (!r) r = synchronize();
    if (!r) r = to_host(got, out, sizeof got);
    snprintf(line, sizeof line, "guarded_trap(0) runs after the refusals and writes 7: %d (got %d)", got[5], r);
    check(line, r == 0 && got[5] == 7);
    r = launch(print_ret, 1, 1, 1, 32, 1, 1, 0, NULL, NULL, NULL);
    if (!r) r = synchronize();
    snprintf(line, sizeof line, "print_ret runs (got %d)", r);
    check(line, r == 0);
    r = launch(empty, 1, 1, 1, 32, 1, 1, 0, NULL, NULL, NULL);
    if (!r) r = synchronize();
    snprintf(line, sizeof line, "empty runs (got %d)", r);
    check(line, r == 0);

    /* (store_then_trap is code, and is not refused at its lookup; it is never launched here: its
       trap would end the context, as it does without the layer.) */

    puts(failed ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
    return failed;
}
