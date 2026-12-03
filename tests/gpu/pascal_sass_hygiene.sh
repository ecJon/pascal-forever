#!/bin/bash
# GPU micro-tests for the sm_61 word-level translator hygiene items on a GTX 1070:
#   - Item 2: lower_wide_shift when lo_dest == ra at indices >= 2^29 (s32, u32, pointer load),
#     bit-identical to native nvcc 12.9 -arch=sm_61.
#   - Item 3: inverted-guard findings (Finding 1: @!P0 RED.E.ADD [UR4]; Finding 2: @!P0 BAR.SYNC),
#     bit-identical to native nvcc 12.9 -arch=sm_61.
#   - Item 4: refused sm_61 function stub stops loudly (lookup refusal 218 via vf; direct launch
#     returns 719 CUDA_ERROR_LAUNCH_FAILED with nothing after it in the stream executed; subsequent
#     fresh process runs native kernel cleanly).
#   - Item 5: LDC widths (U8/S8/U16/S16/32/64) + bank-0 indexed/static rebasing, I2F unsignedness
#     (u32 >= 2^31 + RN/RM/RP/RZ vs s32, u64/s64, f64), ISETP !P0, IMNMX U32/S32, FRND rounding,
#     bit-identical to native nvcc 12.9 -arch=sm_61.
#
# Usage: tests/gpu/pascal_sass_hygiene.sh [UUID-OR-PCI-INDEX]
# Exit status: 0 PASS, 1 FAIL, 2 missing prerequisite or wrong GPU.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
. "$W/tests/gpu/env.sh"
vf_clear_settings
export VF_TRANSLATE=sass
T=$W/toolkits
nvcc=$T/cuda-12.9.2/bin/nvcc
out=${VF_OUT:-$VF_TEST_ROOT}
work=$out/pascal-sass-hygiene
missing() { echo "missing: $*"; exit 2; }

command -v nvidia-smi >/dev/null 2>&1 || missing "nvidia-smi"
gpu=${1:-}
if [ -z "$gpu" ]; then
    line=$(nvidia-smi --query-gpu=index,name,uuid --format=csv,noheader 2>/dev/null | grep -i "GTX 1070" | head -1)
    gpu=${line##*, }
fi
[ -n "$gpu" ] || missing "a GTX 1070"
name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader 2>/dev/null)
case $name in
    *"GTX 1070"*) ;;
    *) echo "REFUSING: GPU '$gpu' is '$(echo "$name" | tr -d '\r')', not a GTX 1070"; exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu

[ -x "$W/dist/lib/libcuda.so.1" ] && [ -x "$W/dist/bin/vf-translate" ] || missing "dist/ build (scripts/build.sh)"
[ -x "$nvcc" ] || missing "$nvcc"
for tool in gcc timeout; do command -v "$tool" >/dev/null 2>&1 || missing "$tool"; done

mkdir -p "$work"
. "$W/scripts/nvcc-host.sh"
caches=()
cleanup() { rm -rf -- "${caches[@]}"; }
trap cleanup EXIT

# ---- Item 2: wide_shift lo_dest == ra at indices >= 2^29 ----------------------------------------
cat <<'EOF' > "$work/k_wide_shift.cu"
#include <stdint.h>

extern "C" __global__ void wide_shift_s32_alias(
    uint64_t *out, int32_t idx_base, uint64_t base, int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    int32_t big = tid + idx_base;
    out[tid] = base + (int64_t)big * 8LL;
}

extern "C" __global__ void wide_shift_u32_alias(
    uint64_t *out, uint32_t idx_base, uint64_t base, int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    uint32_t big = (uint32_t)tid + idx_base;
    out[tid] = base + (uint64_t)big * 8ULL;
}

extern "C" __global__ void wide_shift_ptr_alias(
    const float *x_shifted, float *y, int32_t idx_base, int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    int32_t big = tid + idx_base;
    y[tid] = x_shifted[big];
}
EOF

cat <<'EOF' > "$work/run_item2.c"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;

#define CHECK(expr) do { CUresult _r = (expr); if (_r != 0) { fprintf(stderr, "FAIL %s -> %d\n", #expr, _r); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int compare = strcmp(argv[3], "compare") == 0;
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) return 2;
    CUresult (*cuInit)(unsigned) = dlsym(lib, "cuInit");
    CUresult (*cuDeviceGet)(CUdevice *, int) = dlsym(lib, "cuDeviceGet");
    CUresult (*cuDeviceGetName)(char *, int, CUdevice) = dlsym(lib, "cuDeviceGetName");
    CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = dlsym(lib, "cuCtxCreate_v2");
    CUresult (*cuModuleLoad)(CUmodule *, const char *) = dlsym(lib, "cuModuleLoad");
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = dlsym(lib, "cuModuleGetFunction");
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t) = dlsym(lib, "cuMemAlloc_v2");
    CUresult (*cuMemFree)(CUdeviceptr) = dlsym(lib, "cuMemFree_v2");
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = dlsym(lib, "cuMemcpyHtoD_v2");
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = dlsym(lib, "cuMemcpyDtoH_v2");
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) = dlsym(lib, "cuLaunchKernel");
    CUresult (*cuCtxSynchronize)(void) = dlsym(lib, "cuCtxSynchronize");

    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    char name[128] = {0};
    CHECK(cuDeviceGetName(name, sizeof(name), dev));
    if (!strstr(name, "GTX 1070")) return 3;

    CUcontext ctx;
    CHECK(cuCtxCreate(&ctx, 0, dev));
    CUmodule mod;
    CHECK(cuModuleLoad(&mod, argv[1]));
    CUfunction f_s32, f_u32, f_ptr;
    CHECK(cuModuleGetFunction(&f_s32, mod, "wide_shift_s32_alias"));
    CHECK(cuModuleGetFunction(&f_u32, mod, "wide_shift_u32_alias"));
    CHECK(cuModuleGetFunction(&f_ptr, mod, "wide_shift_ptr_alias"));

    const int n = 256;
    CUdeviceptr d_out, d_x, d_y;
    CHECK(cuMemAlloc(&d_out, (size_t)n * sizeof(uint64_t)));
    CHECK(cuMemAlloc(&d_x, (size_t)n * sizeof(float)));
    CHECK(cuMemAlloc(&d_y, (size_t)n * sizeof(float)));

    float h_x[256];
    for (int i = 0; i < n; i++) h_x[i] = (float)(i * 3 - 100) * 0.25f;
    CHECK(cuMemcpyHtoD(d_x, h_x, sizeof(h_x)));

    int32_t s32_bases[4] = { 0x20000000, 0x3fffff00, 0x7fffff00, -0x20000100 };
    uint32_t u32_bases[4] = { 0x20000000u, 0x40000000u, 0x80000000u, 0xffffff00u };
    uint64_t base_addr = 0x0000123456789ab0ULL;
    struct { uint64_t s32[4][256]; uint64_t u32[4][256]; float ptr[256]; } got;
    memset(&got, 0, sizeof(got));

    for (int b = 0; b < 4; b++) {
        int32_t ib = s32_bases[b];
        int nn = n;
        void *args[] = { &d_out, &ib, &base_addr, &nn };
        CHECK(cuLaunchKernel(f_s32, 1, 1, 1, (unsigned)n, 1, 1, 0, NULL, args, NULL));
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(got.s32[b], d_out, (size_t)n * sizeof(uint64_t)));
    }
    for (int b = 0; b < 4; b++) {
        uint32_t ib = u32_bases[b];
        int nn = n;
        void *args[] = { &d_out, &ib, &base_addr, &nn };
        CHECK(cuLaunchKernel(f_u32, 1, 1, 1, (unsigned)n, 1, 1, 0, NULL, args, NULL));
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(got.u32[b], d_out, (size_t)n * sizeof(uint64_t)));
    }
    {
        int32_t ib = 0x20000000;
        CUdeviceptr x_shifted = d_x - (uint64_t)((int64_t)ib * 4LL);
        int nn = n;
        void *args[] = { &x_shifted, &d_y, &ib, &nn };
        CHECK(cuLaunchKernel(f_ptr, 1, 1, 1, (unsigned)n, 1, 1, 0, NULL, args, NULL));
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(got.ptr, d_y, (size_t)n * sizeof(float)));
    }
    cuMemFree(d_out); cuMemFree(d_x); cuMemFree(d_y);

    if (!compare) {
        FILE *fp = fopen(argv[2], "wb");
        if (!fp || fwrite(&got, sizeof(got), 1, fp) != 1) return 2;
        fclose(fp);
    } else {
        char *ref = malloc(sizeof(got));
        FILE *fp = fopen(argv[2], "rb");
        if (!fp || fread(ref, sizeof(got), 1, fp) != 1) return 2;
        fclose(fp);
        int diff = memcmp(ref, &got, sizeof(got));
        free(ref);
        if (diff != 0) { fprintf(stderr, "Item 2 DIFFERENT from native sm_61\n"); return 1; }
        printf("PASS item2: wide_shift_{s32,u32,ptr}_alias at idx >= 2^29 IDENTICAL to native sm_61 (%zu bytes)\n", sizeof(got));
    }
    return 0;
}
EOF

# ---- Item 3: inverted-guard findings (RED [URn] and BAR.SYNC) -----------------------------------
cat <<'EOF' > "$work/k_guard_inv.cu"
#include <stdint.h>

extern "C" __global__ void finding1_red_uniform_inv(
    unsigned int *acc, const unsigned int *in, const int *mask, unsigned int *out, int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    unsigned int v = in[tid];
    int m = mask[tid];
    unsigned int prev = *acc;
    asm volatile(
        "{\n\t"
        ".reg .pred %%p;\n\t"
        "setp.ne.s32 %%p, %0, 0;\n\t"
        "@!%%p red.global.add.u32 [%1], %2;\n\t"
        "}\n\t"
        : : "r"(m), "l"(acc), "r"(v) : "memory"
    );
    out[tid] = v + (prev & 0u);
}

extern "C" __global__ void finding2_bar_sync_inv(const int *in, int *out, int flag) {
    __shared__ int smem[256];
    int tid = threadIdx.x;
    smem[tid] = in[tid];
    asm volatile(
        "{\n\t"
        ".reg .pred %%p;\n\t"
        "setp.ne.s32 %%p, %0, 0;\n\t"
        "@!%%p bar.sync 0;\n\t"
        "}\n\t"
        : : "r"(flag) : "memory"
    );
    out[tid] = smem[tid ^ 1] + smem[(tid + 37) & 255];
}
EOF

cat <<'EOF' > "$work/run_item3.c"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;

#define CHECK(expr) do { CUresult _r = (expr); if (_r != 0) { fprintf(stderr, "FAIL %s -> %d\n", #expr, _r); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int compare = strcmp(argv[3], "compare") == 0;
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) return 2;
    CUresult (*cuInit)(unsigned) = dlsym(lib, "cuInit");
    CUresult (*cuDeviceGet)(CUdevice *, int) = dlsym(lib, "cuDeviceGet");
    CUresult (*cuDeviceGetName)(char *, int, CUdevice) = dlsym(lib, "cuDeviceGetName");
    CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = dlsym(lib, "cuCtxCreate_v2");
    CUresult (*cuModuleLoad)(CUmodule *, const char *) = dlsym(lib, "cuModuleLoad");
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = dlsym(lib, "cuModuleGetFunction");
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t) = dlsym(lib, "cuMemAlloc_v2");
    CUresult (*cuMemFree)(CUdeviceptr) = dlsym(lib, "cuMemFree_v2");
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = dlsym(lib, "cuMemcpyHtoD_v2");
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = dlsym(lib, "cuMemcpyDtoH_v2");
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) = dlsym(lib, "cuLaunchKernel");
    CUresult (*cuCtxSynchronize)(void) = dlsym(lib, "cuCtxSynchronize");

    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    char name[128] = {0};
    CHECK(cuDeviceGetName(name, sizeof(name), dev));
    if (!strstr(name, "GTX 1070")) return 3;

    CUcontext ctx;
    CHECK(cuCtxCreate(&ctx, 0, dev));
    CUmodule mod;
    CHECK(cuModuleLoad(&mod, argv[1]));
    CUfunction f_red, f_bar;
    CHECK(cuModuleGetFunction(&f_red, mod, "finding1_red_uniform_inv"));
    CHECK(cuModuleGetFunction(&f_bar, mod, "finding2_bar_sync_inv"));

    const int n = 256;
    CUdeviceptr d_acc, d_in, d_mask, d_out;
    CHECK(cuMemAlloc(&d_acc, sizeof(uint32_t)));
    CHECK(cuMemAlloc(&d_in, (size_t)n * sizeof(uint32_t)));
    CHECK(cuMemAlloc(&d_mask, (size_t)n * sizeof(int)));
    CHECK(cuMemAlloc(&d_out, (size_t)n * sizeof(uint32_t)));

    uint32_t h_in[256];
    int h_mask[256];
    for (int i = 0; i < n; i++) { h_in[i] = (uint32_t)(i * 7 + 3); h_mask[i] = (i & 1); }
    uint32_t zero = 0;
    CHECK(cuMemcpyHtoD(d_acc, &zero, sizeof(zero)));
    CHECK(cuMemcpyHtoD(d_in, h_in, sizeof(h_in)));
    CHECK(cuMemcpyHtoD(d_mask, h_mask, sizeof(h_mask)));

    struct { uint32_t red_acc; uint32_t red_out[256]; int bar_out[256]; } got;
    memset(&got, 0, sizeof(got));

    {
        int nn = n;
        void *args[] = { &d_acc, &d_in, &d_mask, &d_out, &nn };
        CHECK(cuLaunchKernel(f_red, 1, 1, 1, (unsigned)n, 1, 1, 0, NULL, args, NULL));
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(&got.red_acc, d_acc, sizeof(uint32_t)));
        CHECK(cuMemcpyDtoH(got.red_out, d_out, sizeof(got.red_out)));
    }
    {
        int flag = 0;
        void *args[] = { &d_in, &d_out, &flag };
        for (int iter = 0; iter < 16; iter++) {
            CHECK(cuLaunchKernel(f_bar, 1, 1, 1, (unsigned)n, 1, 1, 0, NULL, args, NULL));
            CHECK(cuCtxSynchronize());
            CHECK(cuMemcpyDtoH(got.bar_out, d_out, sizeof(got.bar_out)));
        }
    }
    cuMemFree(d_acc); cuMemFree(d_in); cuMemFree(d_mask); cuMemFree(d_out);

    if (!compare) {
        FILE *fp = fopen(argv[2], "wb");
        if (!fp || fwrite(&got, sizeof(got), 1, fp) != 1) return 2;
        fclose(fp);
    } else {
        char *ref = malloc(sizeof(got));
        FILE *fp = fopen(argv[2], "rb");
        if (!fp || fread(ref, sizeof(got), 1, fp) != 1) return 2;
        fclose(fp);
        int diff = memcmp(ref, &got, sizeof(got));
        free(ref);
        if (diff != 0) { fprintf(stderr, "Item 3 DIFFERENT from native sm_61\n"); return 1; }
        printf("PASS item3: finding1_red_uniform_inv (acc=%u) + finding2_bar_sync_inv (16/16) IDENTICAL to native sm_61 (%zu bytes)\n", got.red_acc, sizeof(got));
    }
    return 0;
}
EOF

# ---- Item 4: refused sm_61 stub stops loudly (719) + stream stop + clean next process -----------
cat <<'EOF' > "$work/k_stub_trap.cu"
#include <stdint.h>

extern "C" __global__ void stub_refused(uint32_t *out) {
#if __CUDA_ARCH__ >= 700
    uint32_t m = __match_any_sync(0xffffffffu, threadIdx.x);
    if (threadIdx.x == 0) *out = m;
#else
    if (threadIdx.x == 0) *out = 0xdeadbeefu;
#endif
}

extern "C" __global__ void after_write(uint32_t *out) {
    if (threadIdx.x == 0) *out = 0x12345678u;
}
EOF

cat <<'EOF' > "$work/run_item4.c"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef unsigned long long CUdeviceptr;

#define CHECK(expr) do { CUresult _r = (expr); if (_r != 0) { fprintf(stderr, "FAIL %s -> %d\n", #expr, _r); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const char *cubin = argv[1], *mode = argv[2];
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) return 2;
    CUresult (*cuInit)(unsigned) = dlsym(lib, "cuInit");
    CUresult (*cuDeviceGet)(CUdevice *, int) = dlsym(lib, "cuDeviceGet");
    CUresult (*cuDeviceGetName)(char *, int, CUdevice) = dlsym(lib, "cuDeviceGetName");
    CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = dlsym(lib, "cuCtxCreate_v2");
    CUresult (*cuModuleLoad)(CUmodule *, const char *) = dlsym(lib, "cuModuleLoad");
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = dlsym(lib, "cuModuleGetFunction");
    CUresult (*cuMemHostAlloc)(void **, size_t, unsigned) = dlsym(lib, "cuMemHostAlloc");
    CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr *, void *, unsigned) = dlsym(lib, "cuMemHostGetDevicePointer_v2");
    CUresult (*cuStreamCreate)(CUstream *, unsigned) = dlsym(lib, "cuStreamCreate");
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **) = dlsym(lib, "cuLaunchKernel");
    CUresult (*cuCtxSynchronize)(void) = dlsym(lib, "cuCtxSynchronize");

    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    char name[128] = {0};
    CHECK(cuDeviceGetName(name, sizeof(name), dev));
    if (!strstr(name, "GTX 1070")) return 3;

    CUcontext ctx;
    CHECK(cuCtxCreate(&ctx, 0x08, dev));
    CUmodule mod;
    CHECK(cuModuleLoad(&mod, cubin));

    void *h_mem = NULL;
    CHECK(cuMemHostAlloc(&h_mem, 64, 0x02));
    volatile uint32_t *h_flag = (volatile uint32_t *)h_mem;
    *h_flag = 0;
    CUdeviceptr d_flag = 0;
    CHECK(cuMemHostGetDevicePointer(&d_flag, h_mem, 0));

    if (strcmp(mode, "lookup_refuse") == 0) {
        CUfunction f_stub = NULL, f_after = NULL;
        CUresult r = cuModuleGetFunction(&f_stub, mod, "stub_refused");
        if (r != 218 || f_stub != NULL) {
            fprintf(stderr, "Item 4 lookup_refuse: expected 218+NULL, got %d %p\n", r, f_stub);
            return 1;
        }
        CHECK(cuModuleGetFunction(&f_after, mod, "after_write"));
        void *args[] = { &d_flag };
        CHECK(cuLaunchKernel(f_after, 1, 1, 1, 32, 1, 1, 0, NULL, args, NULL));
        CHECK(cuCtxSynchronize());
        if (*h_flag != 0x12345678u) return 1;
        printf("PASS item4/lookup: stub_refused -> 218 (NULL); after_write -> 0 (0x%08x)\n", *h_flag);
        return 0;
    }
    if (strcmp(mode, "launch_trap") == 0) {
        CUfunction f_stub = NULL, f_after = NULL;
        CHECK(cuModuleGetFunction(&f_stub, mod, "stub_refused"));
        CHECK(cuModuleGetFunction(&f_after, mod, "after_write"));
        CUstream stream = NULL;
        CHECK(cuStreamCreate(&stream, 0));
        void *args[] = { &d_flag };
        CHECK(cuLaunchKernel(f_stub, 1, 1, 1, 32, 1, 1, 0, stream, args, NULL));
        CHECK(cuLaunchKernel(f_after, 1, 1, 1, 32, 1, 1, 0, stream, args, NULL));
        CUresult rs = cuCtxSynchronize();
        if (rs != 719 || *h_flag != 0) {
            fprintf(stderr, "Item 4 launch_trap: expected sync=719 and h_flag=0, got sync=%d h_flag=0x%08x\n", rs, *h_flag);
            return 1;
        }
        printf("PASS item4/trap: sync=719 (CUDA_ERROR_LAUNCH_FAILED), h_flag=0x00000000 (stream stopped)\n");
        return 0;
    }
    if (strcmp(mode, "native_after") == 0) {
        CUfunction f_after = NULL;
        CHECK(cuModuleGetFunction(&f_after, mod, "after_write"));
        void *args[] = { &d_flag };
        CHECK(cuLaunchKernel(f_after, 1, 1, 1, 32, 1, 1, 0, NULL, args, NULL));
        CHECK(cuCtxSynchronize());
        if (*h_flag != 0x12345678u) return 1;
        printf("PASS item4/recovery: fresh process native_after -> sync=0 (0x%08x)\n", *h_flag);
        return 0;
    }
    return 2;
}
EOF

# ---- Item 5: LDC widths & bank-0 rebase, I2F signedness/rounding, ISETP !P, IMNMX, FRND ---------
cat <<'EOF' > "$work/k_ldc_i2f_audit.cu"
#include <stdint.h>

struct ParamBankTable {
    uint64_t ptrs[16];
    uint32_t u32s[16];
    uint16_t u16s[16];
    int16_t  s16s[16];
    uint8_t  u8s[16];
    int8_t   s8s[16];
};

extern "C" __global__ void test_ldc_widths_and_rebase(
    uint64_t *out_ptrs,
    int32_t  *out_vals,
    uint8_t  *out_bool,
    bool      fill_val,
    ParamBankTable tbl,
    int n
) {
    int tid = threadIdx.x;
    if (tid >= n) return;
    int idx = tid & 15;
    // Indexed LDC.64 into bank-0 parameter table + dereference pointer (exact CatArrayBatchedCopy shape)
    const uint32_t *p = (const uint32_t *)tbl.ptrs[idx];
    uint32_t loaded = p[tid & 3];
    out_ptrs[tid] = tbl.ptrs[idx] ^ (uint64_t)loaded;
    // Indexed LDC.{32,U16,S16,U8,S8} into bank-0 parameter table (stored separately so every width is checked directly)
    int b = tid * 5;
    out_vals[b + 0] = (int32_t)tbl.u32s[idx];
    out_vals[b + 1] = (int32_t)tbl.u16s[idx];
    out_vals[b + 2] = (int32_t)tbl.s16s[idx];
    out_vals[b + 3] = (int32_t)tbl.u8s[idx];
    out_vals[b + 4] = (int32_t)tbl.s8s[idx];
    // Static scalar bool parameter (exact FillFunctor<bool> LDC.U8 c[0x0][0x164..] shape)
    out_bool[tid] = fill_val ? 1u : 0u;
}

extern "C" __global__ void test_i2f_and_audit_ops(
    const uint32_t *in_u32,
    const uint64_t *in_u64,
    const float    *in_f32,
    float          *out_f32,
    double         *out_f64,
    uint32_t       *out_u32,
    int n
) {
    int tid = threadIdx.x;
    if (tid >= n) return;
    uint32_t u = in_u32[tid];
    int32_t  s = (int32_t)u;
    uint64_t u64 = in_u64[tid];
    int64_t  s64 = (int64_t)u64;
    float f = in_f32[tid];

    float fu_rn, fu_rm, fu_rp, fu_rz, fs_rn, fs_rp, fu64, fs64;
    double du_rn, ds_rn;
    asm("cvt.rn.f32.u32 %0, %1;" : "=f"(fu_rn) : "r"(u));
    asm("cvt.rm.f32.u32 %0, %1;" : "=f"(fu_rm) : "r"(u));
    asm("cvt.rp.f32.u32 %0, %1;" : "=f"(fu_rp) : "r"(u));
    asm("cvt.rz.f32.u32 %0, %1;" : "=f"(fu_rz) : "r"(u));
    asm("cvt.rn.f32.s32 %0, %1;" : "=f"(fs_rn) : "r"(s));
    asm("cvt.rp.f32.s32 %0, %1;" : "=f"(fs_rp) : "r"(s));
    asm("cvt.rn.f32.u64 %0, %1;" : "=f"(fu64)  : "l"(u64));
    asm("cvt.rn.f32.s64 %0, %1;" : "=f"(fs64)  : "l"(s64));
    asm("cvt.rn.f64.u32 %0, %1;" : "=d"(du_rn) : "r"(u));
    asm("cvt.rn.f64.s32 %0, %1;" : "=d"(ds_rn) : "r"(s));

    // FRND: ROUND, FLOOR, CEIL, TRUNC
    float fr_rn, fr_fl, fr_cl, fr_tr;
    asm("cvt.rni.f32.f32 %0, %1;" : "=f"(fr_rn) : "f"(f));
    asm("cvt.rmi.f32.f32 %0, %1;" : "=f"(fr_fl) : "f"(f));
    asm("cvt.rpi.f32.f32 %0, %1;" : "=f"(fr_cl) : "f"(f));
    asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(fr_tr) : "f"(f));

    // F2I: U32, S32, U64, S64 + F2F: F16.F32, F64.F32, F32.F64
    uint32_t f2i_u32;
    int32_t  f2i_s32;
    uint64_t f2i_u64;
    int64_t  f2i_s64;
    uint16_t h16;
    double   f64_from_f32;
    float    f32_from_f64;
    float    f_pos = f * 100.0f + 500.25f;
    asm("cvt.rzi.u32.f32 %0, %1;" : "=r"(f2i_u32)      : "f"(f_pos));
    asm("cvt.rzi.s32.f32 %0, %1;" : "=r"(f2i_s32)      : "f"(f * 100.0f));
    asm("cvt.rzi.u64.f32 %0, %1;" : "=l"(f2i_u64)      : "f"(f_pos));
    asm("cvt.rzi.s64.f32 %0, %1;" : "=l"(f2i_s64)      : "f"(f * 100.0f));
    asm("cvt.rn.f16.f32 %0, %1;"  : "=h"(h16)          : "f"(f));
    asm("cvt.f64.f32 %0, %1;"     : "=d"(f64_from_f32) : "f"(f));
    asm("cvt.rn.f32.f64 %0, %1;"  : "=f"(f32_from_f64) : "d"(du_rn));

    int base = tid * 13;
    out_f32[base + 0]  = fu_rn;
    out_f32[base + 1]  = fu_rm;
    out_f32[base + 2]  = fu_rp;
    out_f32[base + 3]  = fu_rz;
    out_f32[base + 4]  = fs_rn;
    out_f32[base + 5]  = fs_rp;
    out_f32[base + 6]  = fu64;
    out_f32[base + 7]  = fs64;
    out_f32[base + 8]  = fr_rn;
    out_f32[base + 9]  = fr_fl;
    out_f32[base + 10] = fr_cl;
    out_f32[base + 11] = fr_tr;
    out_f32[base + 12] = f32_from_f64;

    out_f64[tid * 3 + 0] = du_rn;
    out_f64[tid * 3 + 1] = ds_rn;
    out_f64[tid * 3 + 2] = f64_from_f32;

    // IMNMX U32 vs S32 + ISETP chained !P0 (exact BitwiseAndFunctor<bool> !Pp pattern)
    uint32_t partner = in_u32[(tid + 1) & 63];
    uint32_t umin = (u < partner) ? u : partner;
    uint32_t umax = (u > partner) ? u : partner;
    int32_t  smin = (s < (int32_t)partner) ? s : (int32_t)partner;
    int32_t  smax = (s > (int32_t)partner) ? s : (int32_t)partner;
    uint32_t p_and_not;
    asm("{\n\t"
        ".reg .pred %%pa, %%pb, %%pc;\n\t"
        ".reg .u32 %%rb, %%rc;\n\t"
        "setp.ne.u32 %%pa, %1, 0;\n\t"
        "setp.ne.and.u32 %%pb, %2, 0, %%pa;\n\t"
        "setp.ne.and.u32 %%pc, %3, 0, !%%pa;\n\t"
        "selp.u32 %%rb, 2, 0, %%pb;\n\t"
        "selp.u32 %%rc, 1, 0, %%pc;\n\t"
        "or.b32 %0, %%rb, %%rc;\n\t"
        "}" : "=r"(p_and_not) : "r"(u & 1u), "r"(partner & 1u), "r"((u >> 1) & 1u));
    out_u32[tid * 12 + 0]  = umin;
    out_u32[tid * 12 + 1]  = umax;
    out_u32[tid * 12 + 2]  = (uint32_t)smin;
    out_u32[tid * 12 + 3]  = (uint32_t)smax;
    out_u32[tid * 12 + 4]  = p_and_not;
    out_u32[tid * 12 + 5]  = f2i_u32;
    out_u32[tid * 12 + 6]  = (uint32_t)f2i_s32;
    out_u32[tid * 12 + 7]  = (uint32_t)(f2i_u64 & 0xffffffffu);
    out_u32[tid * 12 + 8]  = (uint32_t)(f2i_u64 >> 32);
    out_u32[tid * 12 + 9]  = (uint32_t)((uint64_t)f2i_s64 & 0xffffffffu);
    out_u32[tid * 12 + 10] = (uint32_t)((uint64_t)f2i_s64 >> 32);
    out_u32[tid * 12 + 11] = (uint32_t)h16;
}
EOF

cat <<'EOF' > "$work/run_item5.c"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;

#define CHECK(expr) do { CUresult _r = (expr); if (_r != 0) { fprintf(stderr, "FAIL %s -> %d\n", #expr, _r); return 1; } } while (0)

struct ParamBankTable {
    uint64_t ptrs[16];
    uint32_t u32s[16];
    uint16_t u16s[16];
    int16_t  s16s[16];
    uint8_t  u8s[16];
    int8_t   s8s[16];
};

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int compare = strcmp(argv[3], "compare") == 0;
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) return 2;
    CUresult (*cuInit)(unsigned) = dlsym(lib, "cuInit");
    CUresult (*cuDeviceGet)(CUdevice *, int) = dlsym(lib, "cuDeviceGet");
    CUresult (*cuDeviceGetName)(char *, int, CUdevice) = dlsym(lib, "cuDeviceGetName");
    CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = dlsym(lib, "cuCtxCreate_v2");
    CUresult (*cuModuleLoad)(CUmodule *, const char *) = dlsym(lib, "cuModuleLoad");
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = dlsym(lib, "cuModuleGetFunction");
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t) = dlsym(lib, "cuMemAlloc_v2");
    CUresult (*cuMemFree)(CUdeviceptr) = dlsym(lib, "cuMemFree_v2");
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = dlsym(lib, "cuMemcpyHtoD_v2");
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = dlsym(lib, "cuMemcpyDtoH_v2");
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) = dlsym(lib, "cuLaunchKernel");
    CUresult (*cuCtxSynchronize)(void) = dlsym(lib, "cuCtxSynchronize");

    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    char name[128] = {0};
    CHECK(cuDeviceGetName(name, sizeof(name), dev));
    if (!strstr(name, "GTX 1070")) return 3;

    CUcontext ctx;
    CHECK(cuCtxCreate(&ctx, 0, dev));
    CUmodule mod;
    CHECK(cuModuleLoad(&mod, argv[1]));
    CUfunction f_ldc, f_i2f;
    CHECK(cuModuleGetFunction(&f_ldc, mod, "test_ldc_widths_and_rebase"));
    CHECK(cuModuleGetFunction(&f_i2f, mod, "test_i2f_and_audit_ops"));

    const int n = 64;
    CUdeviceptr d_pool, d_out_ptrs, d_out_vals, d_out_bool;
    CHECK(cuMemAlloc(&d_pool, 64 * sizeof(uint32_t)));
    CHECK(cuMemAlloc(&d_out_ptrs, (size_t)n * sizeof(uint64_t)));
    CHECK(cuMemAlloc(&d_out_vals, (size_t)(n * 5) * sizeof(int32_t)));
    CHECK(cuMemAlloc(&d_out_bool, (size_t)n * sizeof(uint8_t)));

    uint32_t h_pool[64];
    for (int i = 0; i < 64; i++) h_pool[i] = 0xa5000000u ^ (uint32_t)(i * 0x10101u + 17);
    CHECK(cuMemcpyHtoD(d_pool, h_pool, sizeof(h_pool)));

    struct ParamBankTable tbl;
    memset(&tbl, 0, sizeof(tbl));
    for (int i = 0; i < 16; i++) {
        tbl.ptrs[i] = (uint64_t)(d_pool + (size_t)(i * 4) * sizeof(uint32_t));
        tbl.u32s[i] = 0x10000000u + (uint32_t)i * 0x1111u;
        tbl.u16s[i] = (uint16_t)(0x8000u + (uint16_t)(i * 137));
        tbl.s16s[i] = (int16_t)((i & 1) ? -(i * 211 + 5) : (i * 173 + 3));
        tbl.u8s[i]  = (uint8_t)(0x80u + (uint8_t)(i * 7));
        tbl.s8s[i]  = (int8_t)((i & 1) ? -(i * 5 + 3) : (i * 6 + 1));
    }

    struct {
        uint64_t ptr_xor[64];
        int32_t  vals[64 * 5];
        uint8_t  b_true[64];
        uint8_t  b_false[64];
        uint32_t f32_bits[64 * 13];
        uint64_t f64_bits[64 * 3];
        uint32_t u32_out[64 * 12];
    } got;
    memset(&got, 0, sizeof(got));

    // Launch 1: fill_val = 1 (true) — check LDC.64 pointer deref, LDC.{32,U16,S16,U8,S8}, scalar bool=true
    {
        uint8_t fill_true = 1;
        int nn = n;
        void *args[] = { &d_out_ptrs, &d_out_vals, &d_out_bool, &fill_true, &tbl, &nn };
        CHECK(cuLaunchKernel(f_ldc, 1, 1, 1, (unsigned)n, 1, 1, 0, NULL, args, NULL));
        CHECK(cuCtxSynchronize());
        uint64_t raw_ptrs[64];
        CHECK(cuMemcpyDtoH(raw_ptrs, d_out_ptrs, sizeof(raw_ptrs)));
        // Normalize device address base so cross-process comparison is deterministic
        for (int i = 0; i < n; i++) got.ptr_xor[i] = raw_ptrs[i] ^ tbl.ptrs[i & 15];
        CHECK(cuMemcpyDtoH(got.vals, d_out_vals, sizeof(got.vals)));
        CHECK(cuMemcpyDtoH(got.b_true, d_out_bool, sizeof(got.b_true)));
    }
    // Launch 2: fill_val = 0 (false)
    {
        uint8_t fill_false = 0;
        int nn = n;
        void *args[] = { &d_out_ptrs, &d_out_vals, &d_out_bool, &fill_false, &tbl, &nn };
        CHECK(cuLaunchKernel(f_ldc, 1, 1, 1, (unsigned)n, 1, 1, 0, NULL, args, NULL));
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(got.b_false, d_out_bool, sizeof(got.b_false)));
    }

    // Launch 3: I2F (u32 >= 2^31 + rounding, u64/s64, f64), FRND, IMNMX U32/S32, ISETP !P0
    CUdeviceptr d_in_u32, d_in_u64, d_in_f32, d_out_f32, d_out_f64, d_out_u32;
    CHECK(cuMemAlloc(&d_in_u32, (size_t)n * sizeof(uint32_t)));
    CHECK(cuMemAlloc(&d_in_u64, (size_t)n * sizeof(uint64_t)));
    CHECK(cuMemAlloc(&d_in_f32, (size_t)n * sizeof(float)));
    CHECK(cuMemAlloc(&d_out_f32, (size_t)(n * 13) * sizeof(float)));
    CHECK(cuMemAlloc(&d_out_f64, (size_t)(n * 3) * sizeof(double)));
    CHECK(cuMemAlloc(&d_out_u32, (size_t)(n * 12) * sizeof(uint32_t)));

    uint32_t h_u32[64];
    uint64_t h_u64[64];
    float h_f32[64];
    uint32_t special_u32[16] = {
        0x00000000u, 0x00000001u, 0x00ffffffu, 0x01000001u,
        0x7fffff00u, 0x7fffffffu, 0x80000000u, 0x80000001u,
        0x8000007fu, 0x80000080u, 0x80000081u, 0xc0000001u,
        0xdeadbeefu, 0xffffff00u, 0xfffffffeu, 0xffffffffu,
    };
    float special_f32[16] = {
        -3.5f, -2.5f, -1.5f, -0.5f, -0.25f, -0.0f, 0.0f, 0.25f,
         0.5f,  1.5f,  2.5f,  3.5f, -2.75f, 2.75f, -1.25f, 1.25f,
    };
    for (int i = 0; i < n; i++) {
        h_u32[i] = (i < 16) ? special_u32[i] : (0x80000000u ^ (uint32_t)(i * 0x04010003u));
        h_u64[i] = ((uint64_t)h_u32[i] << 32) | (uint64_t)(h_u32[(i + 7) & 63]);
        h_f32[i] = special_f32[i & 15] + (float)(i / 16) * 10.0f;
    }
    CHECK(cuMemcpyHtoD(d_in_u32, h_u32, sizeof(h_u32)));
    CHECK(cuMemcpyHtoD(d_in_u64, h_u64, sizeof(h_u64)));
    CHECK(cuMemcpyHtoD(d_in_f32, h_f32, sizeof(h_f32)));

    {
        int nn = n;
        void *args[] = { &d_in_u32, &d_in_u64, &d_in_f32, &d_out_f32, &d_out_f64, &d_out_u32, &nn };
        CHECK(cuLaunchKernel(f_i2f, 1, 1, 1, (unsigned)n, 1, 1, 0, NULL, args, NULL));
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(got.f32_bits, d_out_f32, sizeof(got.f32_bits)));
        CHECK(cuMemcpyDtoH(got.f64_bits, d_out_f64, sizeof(got.f64_bits)));
        CHECK(cuMemcpyDtoH(got.u32_out, d_out_u32, sizeof(got.u32_out)));
    }

    // Sanity check FillFunctor<bool> outputs directly (true->1, false->0)
    int sum_true = 0, sum_false = 0;
    for (int i = 0; i < n; i++) { sum_true += got.b_true[i]; sum_false += got.b_false[i]; }
    if (sum_true != n || sum_false != 0) {
        fprintf(stderr, "Item 5 bool fill mismatch: sum_true=%d (want %d), sum_false=%d (want 0)\n", sum_true, n, sum_false);
        return 1;
    }

    cuMemFree(d_pool); cuMemFree(d_out_ptrs); cuMemFree(d_out_vals); cuMemFree(d_out_bool);
    cuMemFree(d_in_u32); cuMemFree(d_in_u64); cuMemFree(d_in_f32);
    cuMemFree(d_out_f32); cuMemFree(d_out_f64); cuMemFree(d_out_u32);

    if (!compare) {
        FILE *fp = fopen(argv[2], "wb");
        if (!fp || fwrite(&got, sizeof(got), 1, fp) != 1) return 2;
        fclose(fp);
    } else {
        char *ref = malloc(sizeof(got));
        FILE *fp = fopen(argv[2], "rb");
        if (!fp || fread(ref, sizeof(got), 1, fp) != 1) return 2;
        fclose(fp);
        int diff = memcmp(ref, &got, sizeof(got));
        free(ref);
        if (diff != 0) { fprintf(stderr, "Item 5 DIFFERENT from native sm_61\n"); return 1; }
        printf("PASS item5: LDC(U8/S8/U16/S16/32/64 + bank0 rebase) + I2F(U32>=2^31/S32/U64/S64/F64 + RN/RM/RP/RZ) + FRND + IMNMX + ISETP!P IDENTICAL to native sm_61 (%zu bytes)\n", sizeof(got));
    }
    return 0;
}
EOF

# ---- Build everything ---------------------------------------------------------------------------
{
    gcc -O2 -Wall -Wextra -o "$work/run_item2" "$work/run_item2.c" -ldl &&
    gcc -O2 -Wall -Wextra -o "$work/run_item3" "$work/run_item3.c" -ldl &&
    gcc -O2 -Wall -Wextra -o "$work/run_item4" "$work/run_item4.c" -ldl &&
    gcc -O2 -Wall -Wextra -o "$work/run_item5" "$work/run_item5.c" -ldl &&
    nvcc_host "$nvcc" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -o "$work/k_wide_shift.sm61.cubin" "$work/k_wide_shift.cu" &&
    nvcc_host "$nvcc" -arch=sm_75 -cubin -Wno-deprecated-gpu-targets -o "$work/k_wide_shift.sm75.cubin" "$work/k_wide_shift.cu" &&
    nvcc_host "$nvcc" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -o "$work/k_guard_inv.sm61.cubin" "$work/k_guard_inv.cu" &&
    nvcc_host "$nvcc" -arch=sm_75 -cubin -Wno-deprecated-gpu-targets -o "$work/k_guard_inv.sm75.cubin" "$work/k_guard_inv.cu" &&
    nvcc_host "$nvcc" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -o "$work/k_stub_trap.sm61.cubin" "$work/k_stub_trap.cu" &&
    nvcc_host "$nvcc" -arch=sm_75 -cubin -Wno-deprecated-gpu-targets -o "$work/k_stub_trap.sm75.cubin" "$work/k_stub_trap.cu" &&
    nvcc_host "$nvcc" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -o "$work/k_ldc_i2f_audit.sm61.cubin" "$work/k_ldc_i2f_audit.cu" &&
    nvcc_host "$nvcc" -arch=sm_75 -cubin -Wno-deprecated-gpu-targets -o "$work/k_ldc_i2f_audit.sm75.cubin" "$work/k_ldc_i2f_audit.cu" &&
    VF_DEVICE_SM=61 "$W/dist/bin/vf-translate" adapt "$work/k_stub_trap.sm75.cubin" "$work/k_stub_trap.trans61.cubin"
} > "$work/build.log" 2>&1 || { echo "build failed ($work/build.log):"; cat "$work/build.log"; exit 2; }

# Verify k_ldc_i2f_audit.sm75.cubin actually exercises LDC.64, LDC.U8, I2F.U32.RP, and FRND.FLOOR
nvdisasm=$T/cuda-12.9.2/bin/nvdisasm
if [ -x "$nvdisasm" ]; then
    dis=$("$nvdisasm" "$work/k_ldc_i2f_audit.sm75.cubin" 2>/dev/null)
    for pat in "LDC\.64" "LDC\.U8" "I2F\.U32\.RP" "FRND\.FLOOR" "ISETP\..*!P[0-6]"; do
        echo "$dis" | grep -qE "$pat" || { echo "FAIL item5: sm75 cubin missing expected instruction /$pat/"; exit 1; }
    done
fi

# ---- Run Item 2, Item 3, Item 4, Item 5 ---------------------------------------------------------
c2=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hygiene-c2-XXXXXXXX") && caches+=("$c2")
c3=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hygiene-c3-XXXXXXXX") && caches+=("$c3")
c4=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hygiene-c4-XXXXXXXX") && caches+=("$c4")
c5=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hygiene-c5-XXXXXXXX") && caches+=("$c5")

env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_item2" "$work/k_wide_shift.sm61.cubin" "$work/item2.ref" write || exit 1
VF_PROXY_CACHE="$c2" timeout 60 "$W/scripts/vf" "$work/run_item2" "$work/k_wide_shift.sm75.cubin" "$work/item2.ref" compare || exit 1

env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_item3" "$work/k_guard_inv.sm61.cubin" "$work/item3.ref" write || exit 1
VF_PROXY_CACHE="$c3" timeout 60 "$W/scripts/vf" "$work/run_item3" "$work/k_guard_inv.sm75.cubin" "$work/item3.ref" compare || exit 1

VF_PROXY_CACHE="$c4" timeout 60 "$W/scripts/vf" "$work/run_item4" "$work/k_stub_trap.sm75.cubin" lookup_refuse || exit 1
env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_item4" "$work/k_stub_trap.trans61.cubin" launch_trap || exit 1
env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_item4" "$work/k_stub_trap.sm61.cubin" native_after || exit 1

env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_item5" "$work/k_ldc_i2f_audit.sm61.cubin" "$work/item5.ref" write || exit 1
VF_PROXY_CACHE="$c5" timeout 60 "$W/scripts/vf" "$work/run_item5" "$work/k_ldc_i2f_audit.sm75.cubin" "$work/item5.ref" compare || exit 1

echo "PASS pascal_sass_hygiene: items 2, 3, 4, and 5 verified on GTX 1070"
