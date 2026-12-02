#!/bin/bash
# GPU micro-tests for the sm_61 word-level translator hygiene items on a GTX 1070:
#   - Item 2: lower_wide_shift when lo_dest == ra at indices >= 2^29 (s32, u32, pointer load),
#     bit-identical to native nvcc 12.9 -arch=sm_61.
#   - Item 3: inverted-guard findings (Finding 1: @!P0 RED.E.ADD [UR4]; Finding 2: @!P0 BAR.SYNC),
#     bit-identical to native nvcc 12.9 -arch=sm_61.
#   - Item 4: refused sm_61 function stub stops loudly (lookup refusal 218 via vf; direct launch
#     returns 719 CUDA_ERROR_LAUNCH_FAILED with nothing after it in the stream executed; subsequent
#     fresh process runs native kernel cleanly).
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

# ---- Build everything ---------------------------------------------------------------------------
{
    gcc -O2 -Wall -Wextra -o "$work/run_item2" "$work/run_item2.c" -ldl &&
    gcc -O2 -Wall -Wextra -o "$work/run_item3" "$work/run_item3.c" -ldl &&
    gcc -O2 -Wall -Wextra -o "$work/run_item4" "$work/run_item4.c" -ldl &&
    nvcc_host "$nvcc" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -o "$work/k_wide_shift.sm61.cubin" "$work/k_wide_shift.cu" &&
    nvcc_host "$nvcc" -arch=sm_75 -cubin -Wno-deprecated-gpu-targets -o "$work/k_wide_shift.sm75.cubin" "$work/k_wide_shift.cu" &&
    nvcc_host "$nvcc" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -o "$work/k_guard_inv.sm61.cubin" "$work/k_guard_inv.cu" &&
    nvcc_host "$nvcc" -arch=sm_75 -cubin -Wno-deprecated-gpu-targets -o "$work/k_guard_inv.sm75.cubin" "$work/k_guard_inv.cu" &&
    nvcc_host "$nvcc" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -o "$work/k_stub_trap.sm61.cubin" "$work/k_stub_trap.cu" &&
    nvcc_host "$nvcc" -arch=sm_75 -cubin -Wno-deprecated-gpu-targets -o "$work/k_stub_trap.sm75.cubin" "$work/k_stub_trap.cu" &&
    VF_DEVICE_SM=61 "$W/dist/bin/vf-translate" adapt "$work/k_stub_trap.sm75.cubin" "$work/k_stub_trap.trans61.cubin"
} > "$work/build.log" 2>&1 || { echo "build failed ($work/build.log):"; cat "$work/build.log"; exit 2; }

# ---- Run Item 2, Item 3, Item 4 -----------------------------------------------------------------
c2=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hygiene-c2-XXXXXXXX") && caches+=("$c2")
c3=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hygiene-c3-XXXXXXXX") && caches+=("$c3")
c4=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hygiene-c4-XXXXXXXX") && caches+=("$c4")

env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_item2" "$work/k_wide_shift.sm61.cubin" "$work/item2.ref" write || exit 1
VF_PROXY_CACHE="$c2" timeout 60 "$W/scripts/vf" "$work/run_item2" "$work/k_wide_shift.sm75.cubin" "$work/item2.ref" compare || exit 1

env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_item3" "$work/k_guard_inv.sm61.cubin" "$work/item3.ref" write || exit 1
VF_PROXY_CACHE="$c3" timeout 60 "$W/scripts/vf" "$work/run_item3" "$work/k_guard_inv.sm75.cubin" "$work/item3.ref" compare || exit 1

VF_PROXY_CACHE="$c4" timeout 60 "$W/scripts/vf" "$work/run_item4" "$work/k_stub_trap.sm75.cubin" lookup_refuse || exit 1
env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_item4" "$work/k_stub_trap.trans61.cubin" launch_trap || exit 1
env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_item4" "$work/k_stub_trap.sm61.cubin" native_after || exit 1

echo "PASS pascal_sass_hygiene: items 2, 3, and 4 verified on GTX 1070"
