// pascal_g1run: gate G1 of docs/pascal-plan.md, the kernels of tests/kernels/k_basic.cu on a GTX 1070
// (sm_61). A module (a cubin, or PTX text) is loaded through the driver API and either looked up
// (-p lookup) or one kernel of it is run on fixed inputs (-p launch): what the kernel wrote is written
// to a directory (-o), or compared bit for bit with what a native sm_61 build wrote there (-c).
//
// usage: pascal_g1run [-d ORDINAL] -p lookup MODULE_FILE
//        pascal_g1run [-d ORDINAL] -p launch -k KERNEL (-o DIR | -c DIR) MODULE_FILE
//
// The inputs are the same at every run (a fixed table of special values and a fixed congruential
// sequence): signs, zeros, denormals, the largest magnitudes, infinities and NaNs among the first
// elements. Every buffer is allocated 64 bytes longer than the kernel may use, filled with 0xa5
// before the launch, and read back whole: a kernel that writes past its output, or into its input,
// is seen.
//
// Only libcuda.so.1 is needed (dlopen): with the layer's library first in the path, or DRVRUN_LIBCUDA
// naming one, the load goes through the layer. The device must be named "GTX 1070": this program is
// for that GPU and refuses any other (status 3), so that nothing of it runs on another card.
//
// Exit status: 0 all compared outputs identical (or written), 1 one differs or a call failed,
// 2 cannot do what was asked, 3 not the GTX 1070, 4 the kernel was not given (its lookup failed):
// not launched, so nothing to compare.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <math.h>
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
enum {  // CUdevice_attribute
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK = 12,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR = 82,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR = 106,
};
enum {  // CUfunction_attribute
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3,
    CU_FUNC_ATTRIBUTE_NUM_REGS = 4,
    CU_FUNC_ATTRIBUTE_PTX_VERSION = 5,
    CU_FUNC_ATTRIBUTE_BINARY_VERSION = 6,
};

static void* lib;
#define SYM(ret, name, ...) static ret (*name)(__VA_ARGS__)
SYM(CUresult, cuInit, unsigned);
SYM(CUresult, cuDriverGetVersion, int*);
SYM(CUresult, cuDeviceGet, CUdevice*, int);
SYM(CUresult, cuDeviceGetName, char*, int, CUdevice);
SYM(CUresult, cuDeviceComputeCapability, int*, int*, CUdevice);
SYM(CUresult, cuDeviceGetAttribute, int*, int, CUdevice);
SYM(CUresult, cuCtxCreate_v2, CUcontext*, unsigned, CUdevice);
SYM(CUresult, cuCtxDestroy_v2, CUcontext);
SYM(CUresult, cuCtxSynchronize, void);
SYM(CUresult, cuModuleLoadDataEx, CUmodule*, const void*, unsigned, int*, void**);
SYM(CUresult, cuModuleGetFunction, CUfunction*, CUmodule, const char*);
SYM(CUresult, cuFuncGetAttribute, int*, int, CUfunction);
SYM(CUresult, cuMemAlloc_v2, CUdeviceptr*, size_t);
SYM(CUresult, cuMemFree_v2, CUdeviceptr);
SYM(CUresult, cuMemcpyHtoD_v2, CUdeviceptr, const void*, size_t);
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

#define N 2000
#define BLOCK 256
#define GRID ((N + BLOCK - 1) / BLOCK)
#define GUARD 64
#define FILL 0xa5

static uint32_t seed = 20261129u;
static uint32_t rnd(void) { seed = seed * 1664525u + 1013904223u; return seed; }
static uint32_t rnd_f32(void) {  // a finite float of any magnitude (denormals included), either sign
    uint32_t b = rnd();
    if (((b >> 23) & 0xff) == 0xff) b ^= 0x00800000;
    return b;
}
static uint64_t rnd_f64(void) {
    uint64_t b = ((uint64_t)rnd() << 32) | rnd();
    if (((b >> 52) & 0x7ff) == 0x7ff) b ^= 0x0008000000000000ull;
    return b;
}

// A device buffer. host holds what was sent to it, then after readback what the device holds, the
// guard bytes included.
typedef struct { CUdeviceptr dev; size_t bytes; unsigned char* host; const char* what; } buf;
static buf make(const void* init, size_t bytes, const char* what) {
    buf b = {0, bytes, calloc(1, bytes + GUARD), what};
    CK(cuMemAlloc_v2(&b.dev, bytes + GUARD));
    CK(cuMemsetD8_v2(b.dev, FILL, bytes + GUARD));
    if (init) {
        memcpy(b.host, init, bytes);
        CK(cuMemcpyHtoD_v2(b.dev, init, bytes));
    }
    return b;
}
static void readback(buf* b) { CK(cuMemcpyDtoH_v2(b->host, b->dev, b->bytes + GUARD)); }

// What a kernel may write: its buffer, how many bytes are its output, and the kind of an element
// ('f' float32, 'u' uint32, 'd' float64).
typedef struct { buf* b; size_t bytes; char kind; } out;
static size_t width_of(char kind) { return kind == 'd' ? 8 : 4; }
static const char* name_of(char kind) { return kind == 'f' ? "float32" : kind == 'u' ? "uint32" : "float64"; }

static void fmt_val(char* dst, size_t size, char kind, const unsigned char* p) {
    uint32_t u;
    uint64_t d;
    switch (kind) {
    case 'f': memcpy(&u, p, 4); { float v; memcpy(&v, p, 4); snprintf(dst, size, "0x%08x (%.9g)", u, v); } break;
    case 'u': memcpy(&u, p, 4); snprintf(dst, size, "0x%08x (%u)", u, u); break;
    default: memcpy(&d, p, 8); { double v; memcpy(&v, p, 8); snprintf(dst, size, "0x%016llx (%.17g)", (unsigned long long)d, v); }
    }
}
static size_t guard_changed(const out* o) {
    size_t changed = 0;
    for (size_t i = o->bytes; i < o->b->bytes + GUARD; i++) changed += o->b->host[i] != FILL;
    return changed;
}

static int identical = 1;
// Compares one output with DIR/<kernel>.out<N>.bin, or writes it there (compare 0).
static void keep_or_compare(const char* kernel, const out* o, const char* dir, int compare) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s.out.bin", dir, kernel);
    size_t width = width_of(o->kind), total = o->bytes / width;
    const unsigned char* mine = o->b->host;
    if (!compare) {
        FILE* fp = fopen(path, "wb");
        if (!fp || fwrite(mine, 1, o->bytes, fp) != o->bytes) { printf("FAIL cannot write %s\n", path); exit(2); }
        fclose(fp);
        printf("  %-9s %zu x %s written (%zu guard bytes changed)\n", kernel, total, name_of(o->kind), guard_changed(o));
        return;
    }
    unsigned char* ref = malloc(o->bytes);
    FILE* fp = fopen(path, "rb");
    if (!fp || fread(ref, 1, o->bytes, fp) != o->bytes) {
        printf("  %-9s MISSING %s (the native run wrote none of that size)\n", kernel, path);
        exit(2);
    }
    fclose(fp);
    size_t changed = guard_changed(o);
    if (!memcmp(ref, mine, o->bytes)) {
        printf("  %-9s %zu x %s: IDENTICAL to the native sm_61 run%s\n", kernel, total, name_of(o->kind),
               changed ? " (but its guard bytes changed)" : "");
        if (changed) identical = 0;
        free(ref);
        return;
    }
    identical = 0;
    size_t same = 0, lead = 0, trail = 0, zeros = 1, fills = 1;
    unsigned char fill[8];
    memset(fill, FILL, sizeof fill);
    for (size_t i = 0; i < total; i++) {
        const unsigned char* r = ref + i * width, *m = mine + i * width;
        int eq = !memcmp(r, m, width);
        same += eq;
        if (eq && same == i + 1) lead = i + 1;
        zeros &= !memcmp(m, (unsigned char[8]){0}, width);
        fills &= !memcmp(m, fill, width);
    }
    for (size_t i = total; i > 0 && !memcmp(ref + (i - 1) * width, mine + (i - 1) * width, width); i--) trail++;
    size_t first = 0;
    while (first < total && !memcmp(ref + first * width, mine + first * width, width)) first++;
    char a[64], b[64];
    fmt_val(a, sizeof a, o->kind, ref + first * width);
    fmt_val(b, sizeof b, o->kind, mine + first * width);
    printf("  %-9s %zu x %s: DIFFERENT, %zu of %zu elements; first differing index %zu: native %s, here %s\n",
           kernel, total, name_of(o->kind), total - same, total, first, a, b);
    if (fills) printf("    pattern: NOTHING WRITTEN (every element is still the 0xa5 fill)\n");
    else if (zeros) printf("    pattern: ALL ZERO\n");
    else if (!same) printf("    pattern: NO ELEMENT RIGHT\n");
    else if (lead == same) printf("    pattern: ONLY A PREFIX RIGHT (the first %zu of %zu)\n", lead, total);
    else printf("    pattern: PARTIALLY RIGHT (%zu of %zu equal; the first %zu are equal, the last %zu are equal)\n", same, total, lead, trail);
    size_t shown = 0;
    for (size_t i = first; i < total && shown < 8; i++) {
        if (!memcmp(ref + i * width, mine + i * width, width)) continue;
        fmt_val(a, sizeof a, o->kind, ref + i * width);
        fmt_val(b, sizeof b, o->kind, mine + i * width);
        printf("    [%zu] native %s, here %s\n", i, a, b);
        shown++;
    }
    if (changed) printf("    WROTE PAST ITS OUTPUT: %zu of the %d guard bytes are changed\n", changed, GUARD);
    free(ref);
}

// The fixed inputs: a table of the special values (as bits) for the first elements, then the sequence.
static const uint32_t special_f32[] = {
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x40000000, 0xc0000000,  // +0 -0 1 -1 2 -2
    0x3f000000, 0xbf000000, 0x7f7fffff, 0xff7fffff, 0x4f000000, 0xcf000000,  // .5 -.5 FLT_MAX -FLT_MAX 2^31 -2^31
    0x00800000, 0x80800000, 0x00000001, 0x80000001, 0x00012345, 0x80012345,  // FLT_MIN -FLT_MIN smallest denormal, a denormal
    0x33800000, 0xb3800000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,  // 2^-24 -2^-24 inf -inf NaN -NaN
};
static float f32_at(size_t i) {
    uint32_t b = i < sizeof special_f32 / sizeof *special_f32 ? special_f32[i] : rnd_f32();
    float v; memcpy(&v, &b, 4);
    return v;
}
static const double special_f64[] = { 0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1e300, -1e300, 1e-300, -1e-300, 5e-324, -5e-324,
                                      INFINITY, -INFINITY, NAN, 1048576.0 };
static double f64_at(size_t i) {
    if (i < sizeof special_f64 / sizeof *special_f64) return special_f64[i];
    uint64_t b = rnd_f64();
    double v; memcpy(&v, &b, 8);
    return v;
}
static const uint16_t special_f16[] = { 0x0000, 0x8000, 0x3c00, 0xbc00, 0x3800, 0xb800, 0x7bff, 0xfbff,
                                        0x0001, 0x8001, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x4248, 0x0400 };
static uint16_t f16_at(size_t i) {
    if (i < sizeof special_f16 / sizeof *special_f16) return special_f16[i];
    return (uint16_t)((rnd() & 0x7bffu) | (rnd() & 0x8000u));
}
static const uint32_t special_u32[] = { 0, 1, 63, 64, 0x80000000u, 0x7fffffffu, 0xffffffffu, 0x40 };
static uint32_t u32_at(size_t i) { return i < sizeof special_u32 / sizeof *special_u32 ? special_u32[i] : rnd(); }

static void launch(CUfunction f, const char* kernel, int grid, int block, void** args) {
    CUresult r = cuLaunchKernel(f, (unsigned)grid, 1, 1, (unsigned)block, 1, 1, 0, NULL, args, NULL);
    printf("launch %s (grid %d x block %d) -> %d %s\n", kernel, grid, block, r, r ? ename(r) : "CUDA_SUCCESS");
    if (r) exit(1);
    r = cuCtxSynchronize();
    printf("sync -> %d %s\n", r, r ? ename(r) : "CUDA_SUCCESS");
    if (r) { fflush(stdout); exit(1); }
}
// An input buffer after the launch: what was sent is compared with what the device holds now.
static void unchanged(buf* b) {
    unsigned char* now = malloc(b->bytes);
    CK(cuMemcpyDtoH_v2(now, b->dev, b->bytes));
    printf("  input %s after the launch: %s\n", b->what, memcmp(now, b->host, b->bytes) ? "CHANGED" : "unchanged");
    free(now);
}

static void print_device(CUdevice dev, int ordinal) {
    char name[128]; int major = 0, minor = 0, drv = 0, v = 0;
    CK(cuDeviceGetName(name, sizeof name, dev));
    CK(cuDeviceComputeCapability(&major, &minor, dev));
    CK(cuDriverGetVersion(&drv));
    printf("device %d: %s, cuDeviceComputeCapability %d.%d, driver API %d\n", ordinal, name, major, minor, drv);
    int maj = -1, min = -1;
    CUresult r1 = cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    CUresult r2 = cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    printf("cuDeviceGetAttribute(compute capability major, minor) -> %d %s / %d %s: %d.%d\n", r1, ename(r1), r2, ename(r2), maj, min);
    static const struct { int id; const char* what; } attrs[] = {
        { CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, "multiprocessor count" },
        { CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, "shared memory per block" },
        { CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, "shared memory per multiprocessor" },
        { CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, "registers per block" },
        { CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, "registers per multiprocessor" },
        { CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, "threads per multiprocessor" },
        { CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, "blocks per multiprocessor" },
    };
    for (size_t i = 0; i < sizeof attrs / sizeof *attrs; i++) {
        v = -1;
        CUresult r = cuDeviceGetAttribute(&v, attrs[i].id, dev);
        printf("cuDeviceGetAttribute(%s) -> %d %s: %d\n", attrs[i].what, r, ename(r), v);
    }
}

static void print_function(const char* kernel, CUfunction f) {
    static const int id[6] = { CU_FUNC_ATTRIBUTE_BINARY_VERSION, CU_FUNC_ATTRIBUTE_PTX_VERSION, CU_FUNC_ATTRIBUTE_NUM_REGS,
                               CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK };
    static const char* what[6] = { "binary version", "ptx version", "registers", "shared bytes", "local bytes", "max threads" };
    printf("  %-9s", kernel);
    for (int i = 0; i < 6; i++) {
        int v = -1;
        CUresult r = cuFuncGetAttribute(&v, id[i], f);
        printf(" %s=%d", what[i], v);
        if (r) printf("(%d %s)", r, ename(r));
    }
    printf("\n");
}

static const char* const names[] = {"saxpy", "histo", "half_dot", "warp_sum", "block_sum", "dbl", "mathk"};

static void run_kernel(const char* kernel, CUmodule mod, const char* dir, int compare) {
    CUfunction f = NULL;
    CUresult q = cuModuleGetFunction(&f, mod, kernel);
    printf("lookup %-9s -> %d %s\n", kernel, q, q ? ename(q) : "CUDA_SUCCESS");
    if (q || !f) {
        // 218 is how the layer refuses a kernel; anything else is the driver's answer at the lookup.
        printf("  %-9s NOT GIVEN (%d %s%s): not launched, nothing to compare\n", kernel, q, ename(q),
               q == 218 ? "; refused by the layer" : q == 801 ? "; refused by the driver" : "");
        exit(4);
    }
    print_function(kernel, f);
    int n = N;
    seed = 20261129u;
    if (!strcmp(kernel, "saxpy")) {
        float a = -1.5f, x[N], y[N];
        for (int i = 0; i < N; i++) { x[i] = f32_at((size_t)i); y[i] = f32_at((size_t)i); }
        buf bx = make(x, sizeof x, "x"), by = make(y, sizeof y, "y");
        void* args[] = {&a, &bx.dev, &by.dev, &n};
        launch(f, kernel, GRID, BLOCK, args);
        readback(&by); unchanged(&bx);
        out o = {&by, sizeof y, 'f'};
        keep_or_compare(kernel, &o, dir, compare);
        // What the host computes in single precision, as the compiler contracts it (one fma). Two NaNs
        // count as equal whatever their bits.
        size_t bad = 0;
        for (int i = 0; i < N; i++) {
            float got; memcpy(&got, by.host + (size_t)i * 4, 4);
            float ref = fmaf(a, x[i], y[i]);
            bad += !((ref != ref && got != got) || !memcmp(&ref, &got, 4));
        }
        printf("  host check (fmaf(a, x, y) in float): %zu of %d differ\n", bad, N);
        cuMemFree_v2(bx.dev); cuMemFree_v2(by.dev);
    } else if (!strcmp(kernel, "mathk")) {
        float x[N];
        float y[N];
        for (int i = 0; i < N; i++) x[i] = i < 24 ? f32_at((size_t)i) : ((float)(int)(i % 251) - 125.0f) * 0.03125f;
        memset(y, 0, sizeof y);
        buf bx = make(x, sizeof x, "x"), by = make(NULL, sizeof y, "y");
        void* args[] = {&bx.dev, &by.dev, &n};
        launch(f, kernel, GRID, BLOCK, args);
        readback(&by); unchanged(&bx);
        out o = {&by, sizeof y, 'f'};
        keep_or_compare(kernel, &o, dir, compare);
        cuMemFree_v2(bx.dev); cuMemFree_v2(by.dev);
    } else if (!strcmp(kernel, "block_sum")) {
        float x[N];
        for (int i = 0; i < N; i++) x[i] = (float)((i * 7) % 13) - 6.0f;  // integers -6..6: every order of adding gives the same bits
        buf bx = make(x, sizeof x, "x"), bo = make(NULL, GRID * 4, "out");
        void* args[] = {&bx.dev, &bo.dev, &n};
        launch(f, kernel, GRID, BLOCK, args);
        readback(&bo); unchanged(&bx);
        out o = {&bo, GRID * 4, 'f'};
        keep_or_compare(kernel, &o, dir, compare);
        size_t bad = 0;
        for (int b = 0; b < GRID; b++) {
            float ref = 0;
            for (int t = 0; t < BLOCK; t++) if (b * BLOCK + t < N) ref += x[b * BLOCK + t];
            bad += memcmp(&ref, bo.host + (size_t)b * 4, 4) != 0;
        }
        printf("  host check (the sum of each block's integers): %zu of %d blocks differ\n", bad, GRID);
        cuMemFree_v2(bx.dev); cuMemFree_v2(bo.dev);
    } else if (!strcmp(kernel, "warp_sum")) {
        float x[N];
        for (int i = 0; i < N; i++) x[i] = (float)(i % 7) - 3.0f;  // integers -3..3: the atomics' order cannot change the bits
        buf bx = make(x, sizeof x, "x"), bo = make(NULL, 4, "out");
        CK(cuMemsetD8_v2(bo.dev, 0, 4));  // the kernel adds to *out: it starts at 0
        memset(bo.host, 0, 4);
        void* args[] = {&bx.dev, &bo.dev, &n};
        launch(f, kernel, GRID, BLOCK, args);
        readback(&bo); unchanged(&bx);
        out o = {&bo, 4, 'f'};
        keep_or_compare(kernel, &o, dir, compare);
        float ref = 0, got; memcpy(&got, bo.host, 4);
        for (int i = 0; i < N; i++) ref += x[i];
        printf("  host check (the sum of all %d integers): %s (expected %.9g, got %.9g)\n", N, memcmp(&ref, &got, 4) ? "DIFFERENT" : "same bits", ref, got);
        cuMemFree_v2(bx.dev); cuMemFree_v2(bo.dev);
    } else if (!strcmp(kernel, "histo")) {
        uint32_t x[N], ref[64] = {0};
        for (int i = 0; i < N; i++) { x[i] = u32_at((size_t)i); ref[x[i] & 63]++; }
        buf bx = make(x, sizeof x, "x"), bb = make(NULL, 64 * 4, "bins");
        CK(cuMemsetD8_v2(bb.dev, 0, 64 * 4));
        memset(bb.host, 0, 64 * 4);
        void* args[] = {&bx.dev, &bb.dev, &n};
        launch(f, kernel, GRID, BLOCK, args);
        readback(&bb); unchanged(&bx);
        out o = {&bb, 64 * 4, 'u'};
        keep_or_compare(kernel, &o, dir, compare);
        size_t bad = 0;
        for (int b = 0; b < 64; b++) bad += memcmp(&ref[b], bb.host + (size_t)b * 4, 4) != 0;
        printf("  host check (the counts by hand): %zu of 64 bins differ\n", bad);
        cuMemFree_v2(bx.dev); cuMemFree_v2(bb.dev);
    } else if (!strcmp(kernel, "half_dot")) {
        uint16_t a[N], b[N];
        for (int i = 0; i < N; i++) { a[i] = f16_at((size_t)i); b[i] = f16_at((size_t)i); }
        buf ba = make(a, sizeof a, "a"), bb = make(b, sizeof b, "b"), bo = make(NULL, N * 4, "out");
        void* args[] = {&ba.dev, &bb.dev, &bo.dev, &n};
        launch(f, kernel, GRID, BLOCK, args);
        readback(&bo); unchanged(&ba); unchanged(&bb);
        out o = {&bo, (size_t)N * 4, 'f'};
        keep_or_compare(kernel, &o, dir, compare);
        cuMemFree_v2(ba.dev); cuMemFree_v2(bb.dev); cuMemFree_v2(bo.dev);
    } else if (!strcmp(kernel, "dbl")) {
        double x[N];
        for (int i = 0; i < N; i++) x[i] = f64_at((size_t)i);
        buf bx = make(x, sizeof x, "x"), bo = make(NULL, (size_t)N * 8, "y");
        void* args[] = {&bx.dev, &bo.dev, &n};
        launch(f, kernel, GRID, BLOCK, args);
        readback(&bo); unchanged(&bx);
        out o = {&bo, (size_t)N * 8, 'd'};
        keep_or_compare(kernel, &o, dir, compare);
        cuMemFree_v2(bx.dev); cuMemFree_v2(bo.dev);
    } else {
        fprintf(stderr, "pascal_g1run: unknown kernel %s\n", kernel);
        exit(2);
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);  // a line at a time: a line of the layer's log on standard error cuts none of ours in a log holding both
    int ordinal = 0, a = 1, phase = 0;  // phase: 1 lookup, 2 launch
    const char *kernel = NULL, *dir = NULL, *compare_dir = NULL;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "-d")) ordinal = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-p") && a + 1 < argc) {
            phase = !strcmp(argv[a + 1], "lookup") ? 1 : !strcmp(argv[a + 1], "launch") ? 2 : 0;
            a++;
        } else if (!strcmp(argv[a], "-k") && a + 1 < argc) kernel = argv[++a];
        else if (!strcmp(argv[a], "-o") && a + 1 < argc) dir = argv[++a];
        else if (!strcmp(argv[a], "-c") && a + 1 < argc) compare_dir = argv[++a];
        else { fprintf(stderr, "pascal_g1run: unknown or incomplete option %s\n", argv[a]); return 2; }
    }
    if (!phase || a >= argc || (phase == 2 && (!kernel || (!dir && !compare_dir) || (dir && compare_dir)))) {
        fprintf(stderr, "usage: pascal_g1run [-d ORDINAL] -p lookup MODULE_FILE\n"
                        "       pascal_g1run [-d ORDINAL] -p launch -k KERNEL (-o DIR | -c DIR) MODULE_FILE\n");
        return 2;
    }
    int compare = compare_dir != NULL;
    if (compare) dir = compare_dir;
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
    else printf("libcuda: %s (loaded from the default paths)\n", libname);
#define LOAD(name) name = sym(#name)
    LOAD(cuInit); LOAD(cuDriverGetVersion); LOAD(cuDeviceGet); LOAD(cuDeviceGetName); LOAD(cuDeviceComputeCapability);
    LOAD(cuDeviceGetAttribute); LOAD(cuCtxCreate_v2); LOAD(cuCtxDestroy_v2); LOAD(cuCtxSynchronize); LOAD(cuModuleLoadDataEx);
    LOAD(cuModuleGetFunction); LOAD(cuFuncGetAttribute); LOAD(cuMemAlloc_v2); LOAD(cuMemFree_v2); LOAD(cuMemcpyHtoD_v2);
    LOAD(cuMemcpyDtoH_v2); LOAD(cuMemsetD8_v2); LOAD(cuLaunchKernel); LOAD(cuGetErrorName);

    CUdevice dev; CUcontext ctx; char name[128];
    CK(cuInit(0));
    CK(cuDeviceGet(&dev, ordinal));
    CK(cuDeviceGetName(name, sizeof name, dev));
    const char* want = getenv("G1_REQUIRE_NAME") ? getenv("G1_REQUIRE_NAME") : "GTX 1070";
    if (!strstr(name, want)) {
        printf("REFUSING: device %d is \"%s\", not a \"%s\": nothing is loaded, nothing is launched\n", ordinal, name, want);
        return 3;
    }
    print_device(dev, ordinal);
    CUresult rc = cuCtxCreate_v2(&ctx, 0, dev);
    printf("context on device %d -> %d %s\n", ordinal, rc, rc ? ename(rc) : "CUDA_SUCCESS");
    if (rc) return 1;

    static char info[1 << 16], err[1 << 16];
    int opts[] = {CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, CU_JIT_ERROR_LOG_BUFFER,
                  CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_LOG_VERBOSE};
    void* vals[] = {info, (void*)(uintptr_t)sizeof info, err, (void*)(uintptr_t)sizeof err, (void*)(uintptr_t)1};
    CUmodule mod;
    CUresult r = cuModuleLoadDataEx(&mod, image, 5, opts, vals);
    printf("load %s (%ld bytes) -> %d %s\n", path, size, r, r ? ename(r) : "CUDA_SUCCESS");
    if (err[0]) printf("  jit error log: %s\n", err);
    if (info[0]) printf("  jit info log: %s\n", info);

    if (phase == 1) {
        if (r) { cuCtxDestroy_v2(ctx); return 1; }
        for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
            CUfunction f = NULL;
            CUresult q = cuModuleGetFunction(&f, mod, names[i]);
            printf("lookup %-9s -> %d %s\n", names[i], q, q ? ename(q) : "CUDA_SUCCESS");
            if (!q && f) print_function(names[i], f);
            else printf("  %-9s NOT GIVEN (%d %s%s): never launched, never compared\n", names[i], q, ename(q),
                        q == 218 ? "; refused by the layer" : q == 801 ? "; refused by the driver" : "");
        }
        cuCtxDestroy_v2(ctx);
        return 0;
    }
    if (r) { cuCtxDestroy_v2(ctx); return 1; }
    run_kernel(kernel, mod, dir, compare);
    cuCtxDestroy_v2(ctx);
    return identical ? 0 : 1;
}
