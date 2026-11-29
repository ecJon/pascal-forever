// pascal_g1_matrix: run the kernel `k` of a module (a cubin, or PTX text) on a GTX 1070 for the PTX
// feature matrix of gate G1 (tests/gpu/pascal_g1_ptx.sh): one block of 32 threads, one argument, the
// address of 4096 bytes set to zero before the launch. What the kernel left there is printed word by
// word, the words that are zero left out, so that two runs can be compared (cmp). Every answer of the
// driver is printed with its code, and the JIT's logs in full. Nothing is compared here.
//
// usage: pascal_g1_matrix [-d ORDINAL] MODULE_FILE
//
// Only libcuda.so.1 is needed (dlopen): with the layer's library first in the path, or DRVRUN_LIBCUDA
// naming one, the load goes through the layer. The device must be named "GTX 1070" (status 3 otherwise).
// Exit status: 0 the kernel ran, 1 a call failed, 2 cannot do what was asked, 3 not the GTX 1070,
// 4 the kernel was not given.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef struct CUmod_st* CUmodule;
typedef struct CUfunc_st* CUfunction;
typedef unsigned long long CUdeviceptr;
enum {  // CUjit_option
    CU_JIT_INFO_LOG_BUFFER = 3,
    CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4,
    CU_JIT_ERROR_LOG_BUFFER = 5,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6,
    CU_JIT_LOG_VERBOSE = 12,
};
enum { CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0, CU_FUNC_ATTRIBUTE_NUM_REGS = 4, CU_FUNC_ATTRIBUTE_PTX_VERSION = 5,
       CU_FUNC_ATTRIBUTE_BINARY_VERSION = 6 };

static void* lib;
#define SYM(ret, name, ...) static ret (*name)(__VA_ARGS__)
SYM(CUresult, cuInit, unsigned);
SYM(CUresult, cuDeviceGet, CUdevice*, int);
SYM(CUresult, cuDeviceGetName, char*, int, CUdevice);
SYM(CUresult, cuDeviceComputeCapability, int*, int*, CUdevice);
SYM(CUresult, cuCtxCreate_v2, CUcontext*, unsigned, CUdevice);
SYM(CUresult, cuCtxDestroy_v2, CUcontext);
SYM(CUresult, cuCtxSynchronize, void);
SYM(CUresult, cuModuleLoadDataEx, CUmodule*, const void*, unsigned, int*, void**);
SYM(CUresult, cuModuleGetFunction, CUfunction*, CUmodule, const char*);
SYM(CUresult, cuFuncGetAttribute, int*, int, CUfunction);
SYM(CUresult, cuMemAlloc_v2, CUdeviceptr*, size_t);
SYM(CUresult, cuMemFree_v2, CUdeviceptr);
SYM(CUresult, cuMemcpyDtoH_v2, void*, CUdeviceptr, size_t);
SYM(CUresult, cuMemsetD8_v2, CUdeviceptr, unsigned char, size_t);
SYM(CUresult, cuLaunchKernel, CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
    void*, void**, void**);
SYM(CUresult, cuGetErrorName, CUresult, const char**);

static void* sym(const char* name) {
    void* p = dlsym(lib, name);
    if (!p) { fprintf(stderr, "missing symbol %s\n", name); exit(2); }
    return p;
}
static const char* ename(CUresult r) {
    const char* s = "?";
    cuGetErrorName(r, &s);
    return s ? s : "?";
}
#define CK(call) do { CUresult r_ = (call); if (r_) { printf("FAIL %s -> %d %s\n", #call, r_, ename(r_)); exit(1); } } while (0)

#define WORDS 1024

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);  // a line at a time: a line of the layer's log on standard error cuts none of ours in a log holding both
    int ordinal = 0, a = 1;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "-d") && a + 1 < argc) ordinal = atoi(argv[++a]);
        else { fprintf(stderr, "usage: pascal_g1_matrix [-d ORDINAL] MODULE_FILE\n"); return 2; }
    }
    if (a >= argc) { fprintf(stderr, "usage: pascal_g1_matrix [-d ORDINAL] MODULE_FILE\n"); return 2; }
    const char* path = argv[a];
    FILE* fp = fopen(path, "rb");
    if (!fp) { perror(path); return 2; }
    fseek(fp, 0, SEEK_END); long size = ftell(fp); fseek(fp, 0, SEEK_SET);
    char* image = calloc((size_t)size + 1, 1);
    if (!image || fread(image, 1, (size_t)size, fp) != (size_t)size) { perror("read"); return 2; }
    fclose(fp);

    const char* libname = getenv("DRVRUN_LIBCUDA") ? getenv("DRVRUN_LIBCUDA") : "libcuda.so.1";
    lib = dlopen(libname, RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "dlopen %s: %s\n", libname, dlerror()); return 2; }
    struct link_map* map = NULL;
    if (!dlinfo(lib, RTLD_DI_LINKMAP, &map) && map && map->l_name[0]) printf("libcuda: %s\n", map->l_name);
#define LOAD(name) name = sym(#name)
    LOAD(cuInit); LOAD(cuDeviceGet); LOAD(cuDeviceGetName); LOAD(cuDeviceComputeCapability); LOAD(cuCtxCreate_v2);
    LOAD(cuCtxDestroy_v2); LOAD(cuCtxSynchronize); LOAD(cuModuleLoadDataEx); LOAD(cuModuleGetFunction);
    LOAD(cuFuncGetAttribute); LOAD(cuMemAlloc_v2); LOAD(cuMemFree_v2); LOAD(cuMemcpyDtoH_v2); LOAD(cuMemsetD8_v2);
    LOAD(cuLaunchKernel); LOAD(cuGetErrorName);

    CUdevice dev; CUcontext ctx; char name[128]; int major = 0, minor = 0;
    CK(cuInit(0));
    CK(cuDeviceGet(&dev, ordinal));
    CK(cuDeviceGetName(name, sizeof name, dev));
    const char* want = getenv("G1_REQUIRE_NAME") ? getenv("G1_REQUIRE_NAME") : "GTX 1070";
    if (!strstr(name, want)) {
        printf("REFUSING: device %d is \"%s\", not a \"%s\": nothing is loaded, nothing is launched\n", ordinal, name, want);
        return 3;
    }
    CK(cuDeviceComputeCapability(&major, &minor, dev));
    printf("device %d: %s, compute capability %d.%d\n", ordinal, name, major, minor);
    CUresult r = cuCtxCreate_v2(&ctx, 0, dev);
    printf("context -> %d %s\n", r, ename(r));
    if (r) return 1;

    static char info[1 << 18], err[1 << 18];
    int opts[] = {CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, CU_JIT_ERROR_LOG_BUFFER,
                  CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_LOG_VERBOSE};
    void* vals[] = {info, (void*)(uintptr_t)sizeof info, err, (void*)(uintptr_t)sizeof err, (void*)(uintptr_t)1};
    CUmodule mod;
    r = cuModuleLoadDataEx(&mod, image, 5, opts, vals);
    printf("load %s (%ld bytes) -> %d %s\n", path, size, r, r ? ename(r) : "CUDA_SUCCESS");
    if (err[0]) printf("jit error log:\n%s\n", err);
    if (info[0]) printf("jit info log:\n%s\n", info);
    if (r) { CK(cuCtxDestroy_v2(ctx)); return 1; }

    CUfunction f = NULL;
    r = cuModuleGetFunction(&f, mod, "k");
    printf("lookup k -> %d %s\n", r, ename(r));
    if (r || !f) { CK(cuCtxDestroy_v2(ctx)); return 4; }
    int v = -1;
    if (!cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_BINARY_VERSION, f)) printf("  binary version=%d", v);
    if (!cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_PTX_VERSION, f)) printf(" ptx version=%d", v);
    if (!cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_NUM_REGS, f)) printf(" registers=%d", v);
    if (!cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f)) printf(" max threads=%d", v);
    printf("\n");

    CUdeviceptr d = 0;
    CK(cuMemAlloc_v2(&d, WORDS * 4));
    CK(cuMemsetD8_v2(d, 0, WORDS * 4));
    void* args[] = {&d};
    r = cuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, NULL, args, NULL);
    printf("launch k (grid 1 x block 32) -> %d %s\n", r, ename(r));
    if (r) { CK(cuCtxDestroy_v2(ctx)); return 1; }
    r = cuCtxSynchronize();
    printf("sync -> %d %s\n", r, ename(r));
    static uint32_t words[WORDS];
    CUresult c = r ? 999 : cuMemcpyDtoH_v2(words, d, sizeof words);
    size_t nonzero = 0;
    if (!c) {
        for (int i = 0; i < WORDS; i++) {
            if (!words[i]) continue;
            nonzero++;
            printf("word %d = 0x%08x\n", i, words[i]);
        }
    }
    printf("%zu words are not zero\n", nonzero);
    CK(cuMemFree_v2(d));
    r = cuCtxDestroy_v2(ctx);
    printf("context destroyed -> %d %s\n", r, ename(r));
    return r ? 1 : 0;
}
