// The dynamic shared memory a program gives a kernel past what the device can be asked for,
// without a GPU.
//
// A stand-in for the driver (fit_mock_driver.c) plays a device whose opt-in limit for a block is
// 49152 bytes (fit_mock_optin_limit): a setting of
// CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES (8) past it is refused with
// CUDA_ERROR_INVALID_VALUE (1), as the driver refuses one on a Pascal GPU. What each case
// checks: the layer gives the driver's call as it is and its refusal as it is — the program gets
// 1, and nothing is invented in its place — and the layer says once of each refused setting
// which kernel asked how much and what the device gives, with what follows (read from the file
// of VF_LOG by the script). A setting within the limit, at it included, is taken: 49152 is a
// legal setting, and must stay one.
//
// usage: shared_smem PROXY MOCK CUBIN
// PROXY is the layer's libcuda.so.1, MOCK the stand-in, CUBIN an sm_75 cubin with the kernel
// k_fit_regs (tests/kernels/k_fit_test.135.sm75.cubin).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;

static void *lib, *mock;
static int checks = 0, wrong = 0;

static void *sym(const char *n) {
    void *p = dlsym(lib, n);
    if (!p) { fprintf(stderr, "missing symbol in proxy: %s\n", n); exit(2); }
    return p;
}

#define SYM(ret, name, ...) static ret (*name)(__VA_ARGS__)
SYM(CUresult, cuModuleLoadData, void**, const void*);
SYM(CUresult, cuModuleGetFunction, void**, void*, const char*);
SYM(CUresult, cuLibraryLoadData, void**, const void*, int*, void**, unsigned, int*, void**, unsigned);
SYM(CUresult, cuLibraryGetKernel, void**, void*, const char*);
SYM(CUresult, cuFuncSetAttribute, void*, int, int);
SYM(CUresult, cuKernelSetAttribute, int, int, void*, int);

#define LOAD(name) *(void**)&name = sym(#name)

#define FUNCTION_DYNAMIC 8
#define BLOCK_LIMIT 49152

static void check(const char *name, CUresult result, CUresult expect) {
    checks++;
    int ok = result == expect;
    if (!ok) wrong++;
    printf("%s  %-58s result=%d (want %d)\n", ok ? "ok   " : "WRONG", name, result, expect);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: shared_smem PROXY_PATH MOCK_PATH CUBIN_PATH\n");
        return 2;
    }
    const char *proxy_path = argv[1], *mock_path = argv[2], *cubin_path = argv[3];

    mock = dlopen(mock_path, RTLD_NOW);
    if (!mock) { fprintf(stderr, "cannot open mock: %s\n", dlerror()); return 2; }
    lib = dlopen(proxy_path, RTLD_NOW);
    if (!lib) { fprintf(stderr, "cannot open proxy: %s\n", dlerror()); return 2; }

    LOAD(cuModuleLoadData); LOAD(cuModuleGetFunction);
    LOAD(cuLibraryLoadData); LOAD(cuLibraryGetKernel);
    LOAD(cuFuncSetAttribute); LOAD(cuKernelSetAttribute);

    // The device plays a Pascal GPU: 49152 bytes a block with opt-in.
    *(int*)dlsym(mock, "fit_mock_optin_limit") = BLOCK_LIMIT;

    FILE *f = fopen(cubin_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", cubin_path); return 2; }
    fseek(f, 0, SEEK_END); size_t size = ftell(f); fseek(f, 0, SEEK_SET);
    void *image = malloc(size);
    if (fread(image, 1, size, f) != size) { fprintf(stderr, "read error\n"); return 2; }
    fclose(f);

    CUresult r;
    void *module = NULL, *function = NULL, *library = NULL, *kernel = NULL;

    r = cuModuleLoadData(&module, image);
    if (r) { fprintf(stderr, "load failed: %d\n", r); return 1; }
    r = cuModuleGetFunction(&function, module, "k_fit_regs");
    if (r) { fprintf(stderr, "getfunc failed: %d\n", r); return 1; }
    r = cuLibraryLoadData(&library, image, NULL, NULL, 0, NULL, NULL, 0);
    if (r) { fprintf(stderr, "library load failed: %d\n", r); return 1; }
    r = cuLibraryGetKernel(&kernel, library, "k_fit_regs");
    if (r) { fprintf(stderr, "getkernel failed: %d\n", r); return 1; }

    // Within the limit: the driver takes it, and so the program gets 0.
    check("function dynamic 32768 of 49152", cuFuncSetAttribute(function, FUNCTION_DYNAMIC, 32768), 0);
    // At the limit exactly: taken too.
    check("function dynamic 49152 of 49152", cuFuncSetAttribute(function, FUNCTION_DYNAMIC, BLOCK_LIMIT), 0);
    // Past it: the driver's refusal, as it is.
    check("function dynamic 65536 of 49152", cuFuncSetAttribute(function, FUNCTION_DYNAMIC, 65536), 1);

    // The same by the kernel form (cuKernelSetAttribute).
    check("kernel dynamic 49152 of 49152", cuKernelSetAttribute(FUNCTION_DYNAMIC, BLOCK_LIMIT, kernel, 0), 0);
    check("kernel dynamic 65536 of 49152", cuKernelSetAttribute(FUNCTION_DYNAMIC, 65536, kernel, 0), 1);

    printf("%d checks, %d wrong\n", checks, wrong);
    return wrong ? 1 : 0;
}
