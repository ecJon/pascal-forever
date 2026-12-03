#!/bin/bash
# End-to-end GPU test for per-kernel SASS-first hybrid routing on Pascal (GTX 1070, sm_61).
#
# Builds a single sm_75 cubin holding three kernels:
#   1. k_sass_ok      - SASS-translatable on sm_61 (also liftable); compared bit-exact with native sm_61
#   2. k_lift_only    - refused by vf-sass on sm_61 (BREV), lifted cleanly by vf-lift; compared bit-exact
#                       with native sm_61
#   3. k_both_refused - refused by both vf-sass and vf-lift (PMTRIG); must refuse with 218 naming both
#
# Exercises BOTH cuModuleLoadData and cuLibraryLoadData (including enumeration, cuLibraryGetModule
# derived lookup, and clean unload) across:
#   - default (hybrid), cold cache (.h written) and warm cache (.h hit)
#   - VF_TRANSLATE=sass (pure SASS: k_sass_ok ok, k_lift_only + k_both_refused -> 218)
#   - VF_TRANSLATE=lift, cold and warm cache (.l for cuModuleLoadData and VF_LAZY=0 library; .m for lazy
#     cuLibraryLoadData): k_sass_ok + k_lift_only via lift, k_both_refused -> 218
#   - VF_SAFE=1 (forces pure lift on sm_61): k_sass_ok + k_lift_only via lift, k_both_refused -> 218
#   - VF_CAPTURE_SM61 on vs off: routing split matches (capture never flips routes)
#
# Usage: tests/gpu/pascal_hybrid.sh [UUID-OR-PCI-INDEX]
# Exit status: 0 PASS, 1 FAIL, 2 missing prerequisite or wrong GPU.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
. "$W/tests/gpu/env.sh"
vf_clear_settings
T=$W/toolkits
nvcc=$T/cuda-12.9.2/bin/nvcc
out=${VF_OUT:-$VF_TEST_ROOT}
work=$out/pascal-hybrid
logs=$out/logs/pascal-hybrid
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
for tool in gcc timeout find grep; do command -v "$tool" >/dev/null 2>&1 || missing "$tool"; done

mkdir -p "$work" "$logs"
. "$W/scripts/nvcc-host.sh"
tmps=()
cleanup() { rm -rf -- "${tmps[@]}"; }
trap cleanup EXIT

# ---- test kernels --------------------------------------------------------------------------------
cat <<'EOF' > "$work/k_hybrid.cu"
#include <stdint.h>

extern "C" __global__ void k_sass_ok(float a, const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

extern "C" __global__ void k_lift_only(const uint32_t *a, const uint32_t *b, uint32_t *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t x = __brev(a[i]);
        uint32_t y;
        asm("bfi.b32 %0, %1, %2, 4, 12;" : "=r"(y) : "r"(x), "r"(b[i]));
        out[i] = y ^ (uint32_t)(i * 2654435761u);
    }
}

extern "C" __global__ void k_both_refused(uint32_t *out, uint32_t x) {
    asm volatile("pmevent 1;");
    out[threadIdx.x] = x;
}
EOF

# ---- driver harness ------------------------------------------------------------------------------
cat <<'EOF' > "$work/run_hybrid.c"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUlibrary;
typedef void *CUkernel;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;

#define CUDA_ERROR_INVALID_PTX 218

#define CHECK(expr) do { \
    CUresult _r = (expr); \
    if (_r != 0) { \
        fprintf(stderr, "FAIL %s -> %d\n", #expr, _r); \
        return 1; \
    } \
} while (0)

static unsigned char *read_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    unsigned char *buf = malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return NULL; }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

int main(int argc, char **argv) {
    /* Usage:
     *   run_hybrid ref <sm61.cubin> <ref.bin>
     *   run_hybrid run <module|library> <sm75.cubin> <ref.bin> <k2_ok:0|1>
     */
    if (argc < 4) return 2;
    int is_ref = strcmp(argv[1], "ref") == 0;
    int is_lib = 0;
    const char *cubin_path = NULL;
    const char *ref_path = NULL;
    int expect_k2_ok = 1;

    if (is_ref) {
        if (argc != 4) return 2;
        cubin_path = argv[2];
        ref_path = argv[3];
    } else if (strcmp(argv[1], "run") == 0) {
        if (argc != 6) return 2;
        is_lib = strcmp(argv[2], "library") == 0;
        if (!is_lib && strcmp(argv[2], "module") != 0) return 2;
        cubin_path = argv[3];
        ref_path = argv[4];
        expect_k2_ok = atoi(argv[5]);
    } else {
        return 2;
    }

    size_t img_len = 0;
    unsigned char *img = read_file(cubin_path, &img_len);
    if (!img) { fprintf(stderr, "cannot read %s\n", cubin_path); return 2; }

    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "dlopen libcuda.so.1 failed\n"); return 2; }

    CUresult (*cuInit)(unsigned) = dlsym(lib, "cuInit");
    CUresult (*cuDeviceGet)(CUdevice *, int) = dlsym(lib, "cuDeviceGet");
    CUresult (*cuDeviceGetName)(char *, int, CUdevice) = dlsym(lib, "cuDeviceGetName");
    CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = dlsym(lib, "cuCtxCreate_v2");
    CUresult (*cuModuleLoadData)(CUmodule *, const void *) = dlsym(lib, "cuModuleLoadData");
    CUresult (*cuModuleUnload)(CUmodule) = dlsym(lib, "cuModuleUnload");
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = dlsym(lib, "cuModuleGetFunction");
    CUresult (*cuModuleEnumerateFunctions)(CUfunction *, unsigned, CUmodule) = dlsym(lib, "cuModuleEnumerateFunctions");
    CUresult (*cuModuleGetFunctionCount)(unsigned *, CUmodule) = dlsym(lib, "cuModuleGetFunctionCount");
    CUresult (*cuLibraryLoadData)(CUlibrary *, const void *, void *, void **, unsigned, void *, void **, unsigned) = dlsym(lib, "cuLibraryLoadData");
    CUresult (*cuLibraryUnload)(CUlibrary) = dlsym(lib, "cuLibraryUnload");
    CUresult (*cuLibraryGetKernel)(CUkernel *, CUlibrary, const char *) = dlsym(lib, "cuLibraryGetKernel");
    CUresult (*cuLibraryGetKernelCount)(unsigned *, CUlibrary) = dlsym(lib, "cuLibraryGetKernelCount");
    CUresult (*cuLibraryEnumerateKernels)(CUkernel *, unsigned, CUlibrary) = dlsym(lib, "cuLibraryEnumerateKernels");
    CUresult (*cuLibraryGetModule)(CUmodule *, CUlibrary) = dlsym(lib, "cuLibraryGetModule");
    CUresult (*cuKernelGetFunction)(CUfunction *, CUkernel) = dlsym(lib, "cuKernelGetFunction");
    CUresult (*cuKernelGetName)(const char **, CUkernel) = dlsym(lib, "cuKernelGetName");
    CUresult (*cuFuncGetName)(const char **, CUfunction) = dlsym(lib, "cuFuncGetName");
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
    if (!strstr(name, "GTX 1070")) {
        fprintf(stderr, "wrong GPU: %s\n", name);
        return 3;
    }

    CUcontext ctx;
    CHECK(cuCtxCreate(&ctx, 0, dev));

    CUmodule mod = NULL;
    CUlibrary culib = NULL;
    CUfunction f_k1 = NULL, f_k2 = NULL, f_k3 = NULL;
    CUkernel k_k1 = NULL, k_k2 = NULL, k_k3 = NULL;
    CUresult r_k2 = 0, r_k3 = 0;

    if (!is_lib) {
        CHECK(cuModuleLoadData(&mod, img));
        CHECK(cuModuleGetFunction(&f_k1, mod, "k_sass_ok"));
        if (!f_k1) { fprintf(stderr, "FAIL k_sass_ok returned NULL\n"); return 1; }
        r_k2 = cuModuleGetFunction(&f_k2, mod, "k_lift_only");
        if (!is_ref) {
            r_k3 = cuModuleGetFunction(&f_k3, mod, "k_both_refused");
        }
    } else {
        CHECK(cuLibraryLoadData(&culib, img, NULL, NULL, 0, NULL, NULL, 0));
        CHECK(cuLibraryGetKernel(&k_k1, culib, "k_sass_ok"));
        if (!k_k1) { fprintf(stderr, "FAIL library k_sass_ok returned NULL\n"); return 1; }
        CHECK(cuKernelGetFunction(&f_k1, k_k1));
        if (!f_k1) { fprintf(stderr, "FAIL cuKernelGetFunction(k_sass_ok) returned NULL\n"); return 1; }
        r_k2 = cuLibraryGetKernel(&k_k2, culib, "k_lift_only");
        if (r_k2 == 0) {
            CHECK(cuKernelGetFunction(&f_k2, k_k2));
        }
        r_k3 = cuLibraryGetKernel(&k_k3, culib, "k_both_refused");
    }

    if (expect_k2_ok) {
        if (r_k2 != 0 || !f_k2) {
            fprintf(stderr, "FAIL k_lift_only expected ok (0), got %d (fn=%p)\n", r_k2, f_k2);
            return 1;
        }
    } else {
        if (r_k2 != CUDA_ERROR_INVALID_PTX || f_k2 != NULL || k_k2 != NULL) {
            fprintf(stderr, "FAIL k_lift_only expected 218+NULL, got %d (fn=%p, k=%p)\n", r_k2, f_k2, k_k2);
            return 1;
        }
    }

    if (!is_ref) {
        if (r_k3 != CUDA_ERROR_INVALID_PTX || f_k3 != NULL || k_k3 != NULL) {
            fprintf(stderr, "FAIL k_both_refused expected 218+NULL, got %d (fn=%p, k=%p)\n", r_k3, f_k3, k_k3);
            return 1;
        }

        /* Check enumeration returns only live kernels (never stubs or refused). */
        unsigned expected_live = expect_k2_ok ? 2u : 1u;
        if (!is_lib && cuModuleGetFunctionCount && cuModuleEnumerateFunctions) {
            unsigned cnt = 0;
            CHECK(cuModuleGetFunctionCount(&cnt, mod));
            if (cnt != expected_live) {
                fprintf(stderr, "FAIL cuModuleGetFunctionCount expected %u, got %u\n", expected_live, cnt);
                return 1;
            }
            CUfunction list[8] = {0};
            CHECK(cuModuleEnumerateFunctions(list, cnt, mod));
            int saw_k1 = 0, saw_k2 = 0;
            for (unsigned i = 0; i < cnt; i++) {
                const char *fname = NULL;
                if (list[i] == f_k1) {
                    saw_k1 = 1;
                } else if (expect_k2_ok && list[i] == f_k2) {
                    saw_k2 = 1;
                } else if (cuFuncGetName && cuFuncGetName(&fname, list[i]) == 0 && fname) {
                    if (strcmp(fname, "k_sass_ok") == 0) saw_k1 = 1;
                    else if (expect_k2_ok && strcmp(fname, "k_lift_only") == 0) saw_k2 = 1;
                    else {
                        fprintf(stderr, "FAIL cuModuleEnumerateFunctions[%u]=%p (%s) unexpected\n", i, list[i], fname);
                        return 1;
                    }
                } else {
                    fprintf(stderr, "FAIL cuModuleEnumerateFunctions[%u]=%p unexpected handle\n", i, list[i]);
                    return 1;
                }
            }
            if (!saw_k1 || (expect_k2_ok && !saw_k2)) {
                fprintf(stderr, "FAIL cuModuleEnumerateFunctions missing live handle (k1=%d k2=%d)\n", saw_k1, saw_k2);
                return 1;
            }
        } else if (is_lib && cuLibraryGetKernelCount && cuLibraryEnumerateKernels) {
            unsigned cnt = 0;
            CHECK(cuLibraryGetKernelCount(&cnt, culib));
            if (cnt != expected_live) {
                fprintf(stderr, "FAIL cuLibraryGetKernelCount expected %u, got %u\n", expected_live, cnt);
                return 1;
            }
            CUkernel list[8] = {0};
            CHECK(cuLibraryEnumerateKernels(list, cnt, culib));
            int saw_k1 = 0, saw_k2 = 0;
            for (unsigned i = 0; i < cnt; i++) {
                const char *kname = NULL;
                if (list[i] == k_k1) {
                    saw_k1 = 1;
                } else if (expect_k2_ok && list[i] == k_k2) {
                    saw_k2 = 1;
                } else if (cuKernelGetName && cuKernelGetName(&kname, list[i]) == 0 && kname) {
                    if (strcmp(kname, "k_sass_ok") == 0) saw_k1 = 1;
                    else if (expect_k2_ok && strcmp(kname, "k_lift_only") == 0) saw_k2 = 1;
                    else {
                        fprintf(stderr, "FAIL cuLibraryEnumerateKernels[%u]=%p (%s) unexpected\n", i, list[i], kname);
                        return 1;
                    }
                } else {
                    fprintf(stderr, "FAIL cuLibraryEnumerateKernels[%u]=%p unexpected handle\n", i, list[i]);
                    return 1;
                }
            }
            if (!saw_k1 || (expect_k2_ok && !saw_k2)) {
                fprintf(stderr, "FAIL cuLibraryEnumerateKernels missing live handle (k1=%d k2=%d)\n", saw_k1, saw_k2);
                return 1;
            }
        }

        /* For library API, also check derived module via cuLibraryGetModule. */
        if (is_lib && cuLibraryGetModule) {
            CUmodule derived = NULL;
            CHECK(cuLibraryGetModule(&derived, culib));
            CUfunction df1 = NULL, df2 = NULL, df3 = NULL;
            CHECK(cuModuleGetFunction(&df1, derived, "k_sass_ok"));
            if (!df1) { fprintf(stderr, "FAIL derived k_sass_ok NULL\n"); return 1; }
            CUresult dr2 = cuModuleGetFunction(&df2, derived, "k_lift_only");
            if (expect_k2_ok) {
                if (dr2 != 0 || !df2) {
                    fprintf(stderr, "FAIL derived k_lift_only expected 0, got %d (fn=%p)\n", dr2, df2);
                    return 1;
                }
            } else {
                if (dr2 != CUDA_ERROR_INVALID_PTX || df2 != NULL) {
                    fprintf(stderr, "FAIL derived k_lift_only expected 218+NULL, got %d (fn=%p)\n", dr2, df2);
                    return 1;
                }
            }
            CUresult dr3 = cuModuleGetFunction(&df3, derived, "k_both_refused");
            if (dr3 != CUDA_ERROR_INVALID_PTX || df3 != NULL) {
                fprintf(stderr, "FAIL derived k_both_refused expected 218+NULL, got %d (fn=%p)\n", dr3, df3);
                return 1;
            }
        }
    }

    const int n = 1024;
    float h_x[1024], h_y[1024];
    uint32_t h_a[1024], h_b[1024];
    for (int i = 0; i < n; i++) {
        h_x[i] = (float)(i - 512) * 0.125f;
        h_y[i] = (float)((i * 7) % 101 - 50) * 0.5f;
        h_a[i] = (uint32_t)(i * 0x9e3779b9u) ^ 0xa5a55a5au;
        h_b[i] = (uint32_t)(i * 0x85ebca6bu) + 0x12345678u;
    }

    CUdeviceptr d_x, d_y, d_a, d_b, d_out;
    CHECK(cuMemAlloc(&d_x, sizeof(h_x)));
    CHECK(cuMemAlloc(&d_y, sizeof(h_y)));
    CHECK(cuMemAlloc(&d_a, sizeof(h_a)));
    CHECK(cuMemAlloc(&d_b, sizeof(h_b)));
    CHECK(cuMemAlloc(&d_out, sizeof(h_a)));
    CHECK(cuMemcpyHtoD(d_x, h_x, sizeof(h_x)));
    CHECK(cuMemcpyHtoD(d_y, h_y, sizeof(h_y)));
    CHECK(cuMemcpyHtoD(d_a, h_a, sizeof(h_a)));
    CHECK(cuMemcpyHtoD(d_b, h_b, sizeof(h_b)));

    struct { float k1[1024]; uint32_t k2[1024]; } got;
    memset(&got, 0, sizeof(got));

    float alpha = 1.75f;
    int nn = n;
    void *args1[] = { &alpha, &d_x, &d_y, &nn };
    CHECK(cuLaunchKernel(f_k1, 4, 1, 1, 256, 1, 1, 0, NULL, args1, NULL));
    CHECK(cuCtxSynchronize());
    CHECK(cuMemcpyDtoH(got.k1, d_y, sizeof(got.k1)));

    if (expect_k2_ok) {
        void *args2[] = { &d_a, &d_b, &d_out, &nn };
        CHECK(cuLaunchKernel(f_k2, 4, 1, 1, 256, 1, 1, 0, NULL, args2, NULL));
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(got.k2, d_out, sizeof(got.k2)));
    }

    cuMemFree(d_x); cuMemFree(d_y); cuMemFree(d_a); cuMemFree(d_b); cuMemFree(d_out);

    if (!is_lib) {
        CHECK(cuModuleUnload(mod));
    } else {
        CHECK(cuLibraryUnload(culib));
    }
    free(img);

    if (is_ref) {
        FILE *fp = fopen(ref_path, "wb");
        if (!fp || fwrite(&got, sizeof(got), 1, fp) != 1) return 2;
        fclose(fp);
        printf("REF written (%zu bytes)\n", sizeof(got));
    } else {
        struct { float k1[1024]; uint32_t k2[1024]; } ref;
        FILE *fp = fopen(ref_path, "rb");
        if (!fp || fread(&ref, sizeof(ref), 1, fp) != 1) return 2;
        fclose(fp);
        if (memcmp(ref.k1, got.k1, sizeof(got.k1)) != 0) {
            fprintf(stderr, "FAIL k_sass_ok output DIFFERS from native sm_61\n");
            return 1;
        }
        if (expect_k2_ok && memcmp(ref.k2, got.k2, sizeof(got.k2)) != 0) {
            fprintf(stderr, "FAIL k_lift_only output DIFFERS from native sm_61\n");
            return 1;
        }
        printf("OK api=%s k_sass_ok=IDENTICAL k_lift_only=%s k_both_refused=218\n",
               is_lib ? "library" : "module",
               expect_k2_ok ? "IDENTICAL" : "218");
    }
    return 0;
}
EOF

echo "== building k_hybrid (sm_61 ref + sm_75 target) and run_hybrid"
{
    gcc -O2 -Wall -Wextra -o "$work/run_hybrid" "$work/run_hybrid.c" -ldl &&
    nvcc_host "$nvcc" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -o "$work/k_hybrid.sm61.cubin" "$work/k_hybrid.cu" &&
    nvcc_host "$nvcc" -arch=sm_75 -cubin -Wno-deprecated-gpu-targets -o "$work/k_hybrid.sm75.cubin" "$work/k_hybrid.cu"
} > "$logs/build.log" 2>&1 || { echo "FAIL build ($logs/build.log)"; cat "$logs/build.log"; exit 2; }

echo "== generating native sm_61 reference"
env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_hybrid" ref "$work/k_hybrid.sm61.cubin" "$work/ref.bin" > "$logs/ref.log" 2>&1 \
    || { echo "FAIL native reference"; cat "$logs/ref.log"; exit 1; }
cat "$logs/ref.log"

fail=0
assert_grep() {
    local label=$1 pattern=$2 file=$3
    if ! grep -Eq "$pattern" "$file"; then
        echo "FAIL [$label]: expected pattern '$pattern' in $file"
        fail=1
    fi
}

run_case() {
    local label=$1 api=$2 k2_ok=$3 cache=$4 log=$logs/$1.log
    shift 4
    echo "== $label (api=$api)"
    timeout 60 env VF_LOG_LEVEL=2 VF_TIMING=1 VF_PROXY_CACHE="$cache" "$@" \
        "$W/scripts/vf" "$work/run_hybrid" run "$api" "$work/k_hybrid.sm75.cubin" "$work/ref.bin" "$k2_ok" \
        > "$log" 2>&1
    local rc=$?
    if [ "$rc" != 0 ]; then
        echo "FAIL [$label]: exit=$rc (see $log)"
        tail -n 30 "$log"
        fail=1
        return 1
    fi
    grep -E '^OK |^\[volta-forever\] (kernel |routes |timing: |cu(Module|Library)LoadData|VF_SAFE|.*cache)' "$log" | head -n 18
    return 0
}

for api in module library; do
    # 1. Default (hybrid), COLD cache (.h written)
    c_hyb=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hyb-h-XXXXXXXX") && tmps+=("$c_hyb")
    if run_case "hybrid-cold-$api" "$api" 1 "$c_hyb" env -u VF_TRANSLATE -u VF_SAFE -u VF_CAPTURE_SM61; then
        log=$logs/hybrid-cold-$api.log
        assert_grep "hybrid-cold-$api cold adapt" 'timing:.*machine code adapted \(hybrid\) in' "$log"
        assert_grep "hybrid-cold-$api k1 route sass" 'kernel k_sass_ok: route sass' "$log"
        assert_grep "hybrid-cold-$api k2 route lift" 'kernel k_lift_only: route lift' "$log"
        assert_grep "hybrid-cold-$api k3 sass+lift reason" 'kernel k_both_refused cannot run.*not translated.*cannot be lifted to PTX' "$log"
        assert_grep "hybrid-cold-$api routes summary" 'routes \(sm_61\): 1 kernels given by SASS \(1 launches\), 1 by lift \(1 launches\), 1 refused' "$log"
        h_count=$(find "$c_hyb" -type f -name '*.h' | wc -l)
        if [ "$h_count" -lt 1 ]; then
            echo "FAIL [hybrid-cold-$api]: expected .h cache file in $c_hyb, found $h_count"
            fail=1
        else
            echo "  cache check: $h_count .h file(s) written"
        fi
    fi

    # 2. Default (hybrid), WARM cache (.h hit)
    if run_case "hybrid-warm-$api" "$api" 1 "$c_hyb" env -u VF_TRANSLATE -u VF_SAFE -u VF_CAPTURE_SM61; then
        log=$logs/hybrid-warm-$api.log
        assert_grep "hybrid-warm-$api cache hit" 'timing:.*hybrid adaptation from the cache' "$log"
        assert_grep "hybrid-warm-$api k1 route sass" 'kernel k_sass_ok: route sass' "$log"
        assert_grep "hybrid-warm-$api k2 route lift" 'kernel k_lift_only: route lift' "$log"
        assert_grep "hybrid-warm-$api k3 sass+lift reason" 'kernel k_both_refused cannot run.*not translated.*cannot be lifted to PTX' "$log"
    fi

    # 3. VF_TRANSLATE=sass (pure SASS)
    c_sass=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hyb-sass-XXXXXXXX") && tmps+=("$c_sass")
    if run_case "sass-$api" "$api" 0 "$c_sass" env -u VF_SAFE VF_TRANSLATE=sass; then
        log=$logs/sass-$api.log
        assert_grep "sass-$api k1 route sass" 'kernel k_sass_ok: route sass' "$log"
        assert_grep "sass-$api k2 refused" 'kernel k_lift_only cannot run.*not translated' "$log"
        assert_grep "sass-$api k3 refused" 'kernel k_both_refused cannot run.*not translated' "$log"
        assert_grep "sass-$api routes summary" 'routes \(sm_61\): 1 kernels given by SASS \(1 launches\), 0 by lift \(0 launches\), 2 refused' "$log"
    fi

    # 4. VF_TRANSLATE=lift, COLD + WARM cache (.l written and hit for both module and library)
    c_lift=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hyb-l-XXXXXXXX") && tmps+=("$c_lift")
    if run_case "lift-cold-$api" "$api" 1 "$c_lift" env -u VF_SAFE VF_TRANSLATE=lift; then
        log=$logs/lift-cold-$api.log
        assert_grep "lift-cold-$api k1 route lift" 'kernel k_sass_ok: route lift' "$log"
        assert_grep "lift-cold-$api k2 route lift" 'kernel k_lift_only: route lift' "$log"
        assert_grep "lift-cold-$api k3 refused lift" 'kernel k_both_refused cannot run.*cannot be lifted to PTX' "$log"
        assert_grep "lift-cold-$api routes summary" 'routes \(sm_61\): 0 kernels given by SASS \(0 launches\), 2 by lift \(2 launches\), 1 refused' "$log"
        l_count=$(find "$c_lift" -type f -name '*.l' | wc -l)
        if [ "$l_count" -lt 1 ]; then
            echo "FAIL [lift-cold-$api]: expected .l cache file in $c_lift, found $l_count"
            fail=1
        else
            echo "  cache check: $l_count .l file(s) written"
        fi
    fi
    if run_case "lift-warm-$api" "$api" 1 "$c_lift" env -u VF_SAFE VF_TRANSLATE=lift; then
        log=$logs/lift-warm-$api.log
        assert_grep "lift-warm-$api cache hit" 'timing:.*lifted from the cache|set up from the layer.s cache|from cache' "$log"
        assert_grep "lift-warm-$api k1 route lift" 'kernel k_sass_ok: route lift' "$log"
        assert_grep "lift-warm-$api k2 route lift" 'kernel k_lift_only: route lift' "$log"
        assert_grep "lift-warm-$api k3 refused lift" 'kernel k_both_refused cannot run.*cannot be lifted to PTX' "$log"
    fi

    # 4b. For library with VF_LAZY=0, also exercise .l cache cold + warm directly
    if [ "$api" = library ]; then
        c_lift_eager=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hyb-le-XXXXXXXX") && tmps+=("$c_lift_eager")
        if run_case "lift-eager-cold-library" library 1 "$c_lift_eager" env -u VF_SAFE VF_TRANSLATE=lift VF_LAZY=0; then
            l_count=$(find "$c_lift_eager" -type f -name '*.l' | wc -l)
            if [ "$l_count" -lt 1 ]; then
                echo "FAIL [lift-eager-cold-library]: expected .l cache file in $c_lift_eager, found $l_count"
                fail=1
            else
                echo "  cache check: $l_count .l file(s) written"
            fi
        fi
        if run_case "lift-eager-warm-library" library 1 "$c_lift_eager" env -u VF_SAFE VF_TRANSLATE=lift VF_LAZY=0; then
            assert_grep "lift-eager-warm-library cache hit" 'timing:.*lifted from the cache' "$logs/lift-eager-warm-library.log"
            assert_grep "lift-eager-warm-library k1 route lift" 'kernel k_sass_ok: route lift' "$logs/lift-eager-warm-library.log"
            assert_grep "lift-eager-warm-library k2 route lift" 'kernel k_lift_only: route lift' "$logs/lift-eager-warm-library.log"
        fi
    fi

    # 5. VF_SAFE=1 (forces pure lift on sm_61)
    c_safe=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hyb-safe-XXXXXXXX") && tmps+=("$c_safe")
    if run_case "safe-$api" "$api" 1 "$c_safe" env -u VF_TRANSLATE VF_SAFE=1; then
        log=$logs/safe-$api.log
        assert_grep "safe-$api VF_SAFE notice" 'VF_SAFE=1' "$log"
        assert_grep "safe-$api k1 route lift" 'kernel k_sass_ok: route lift' "$log"
        assert_grep "safe-$api k2 route lift" 'kernel k_lift_only: route lift' "$log"
        assert_grep "safe-$api k3 refused" 'kernel k_both_refused cannot run' "$log"
    fi

    # 6. VF_CAPTURE_SM61 ON vs OFF under default hybrid (routing must match)
    c_cap=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hyb-capcache-XXXXXXXX") && tmps+=("$c_cap")
    capdir=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hyb-cap-XXXXXXXX") && tmps+=("$capdir")
    if run_case "capture-on-$api" "$api" 1 "$c_cap" env -u VF_TRANSLATE -u VF_SAFE VF_CAPTURE_SM61="$capdir"; then
        log=$logs/capture-on-$api.log
        assert_grep "capture-on-$api k1 route sass" 'kernel k_sass_ok: route sass' "$log"
        assert_grep "capture-on-$api k2 route lift" 'kernel k_lift_only: route lift' "$log"
        assert_grep "capture-on-$api k3 refused" 'kernel k_both_refused cannot run.*not translated.*cannot be lifted to PTX' "$log"
        assert_grep "capture-on-$api routes match off" 'routes \(sm_61\): 1 kernels given by SASS \(1 launches\), 1 by lift \(1 launches\), 1 refused' "$log"
        cap_files=$(find "$capdir" -type f | wc -l)
        if [ "$cap_files" -lt 1 ]; then
            echo "FAIL [capture-on-$api]: expected captured files in $capdir, found $cap_files"
            fail=1
        else
            echo "  capture check: $cap_files file(s) recorded in $capdir, routes unchanged"
        fi
    fi

    # 7. VF_SASS_LIMIT=0 / 1 / bogus + cache safety (fresh cache and pre-warmed .h cache)
    c_lim0=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hyb-lim0-XXXXXXXX") && tmps+=("$c_lim0")
    if run_case "sass-limit0-fresh-$api" "$api" 1 "$c_lim0" env -u VF_TRANSLATE -u VF_SAFE VF_SASS_LIMIT=0; then
        log=$logs/sass-limit0-fresh-$api.log
        assert_grep "sass-limit0-fresh-$api active notice" 'VF_SASS_LIMIT=0 active on sm_61' "$log"
        assert_grep "sass-limit0-fresh-$api ordinal line" 'VF_SASS_LIMIT: #1 k_sass_ok -> lift \(exceeds limit 0\)' "$log"
        assert_grep "sass-limit0-fresh-$api k1 route lift" 'kernel k_sass_ok: route lift \(sm_75 -> PTX -> sm_61; VF_SASS_LIMIT=0 \(#1\)\)' "$log"
        assert_grep "sass-limit0-fresh-$api routes summary" 'routes \(sm_61\): 0 kernels given by SASS \(0 launches\), 2 by lift \(2 launches\), 1 refused' "$log"
        ht_count=$(find "$c_lim0" -type f \( -name '*.h' -o -name '*.t' \) | wc -l)
        if [ "$ht_count" != 0 ]; then
            echo "FAIL [sass-limit0-fresh-$api]: expected 0 .h/.t cache files under VF_SASS_LIMIT=0, found $ht_count"
            fail=1
        else
            echo "  cache check: 0 .h/.t files written under VF_SASS_LIMIT=0"
        fi
    fi

    # 7b. VF_SASS_LIMIT=0 against pre-warmed .h cache ($c_hyb): bypasses cache and does not poison it.
    if run_case "sass-limit0-warmcache-$api" "$api" 1 "$c_hyb" env -u VF_TRANSLATE -u VF_SAFE VF_SASS_LIMIT=0; then
        log=$logs/sass-limit0-warmcache-$api.log
        assert_grep "sass-limit0-warmcache-$api k1 route lift" 'kernel k_sass_ok: route lift \(sm_75 -> PTX -> sm_61; VF_SASS_LIMIT=0 \(#1\)\)' "$log"
        assert_grep "sass-limit0-warmcache-$api routes summary" 'routes \(sm_61\): 0 kernels given by SASS \(0 launches\), 2 by lift \(2 launches\), 1 refused' "$log"
    fi
    if run_case "hybrid-after-limit-$api" "$api" 1 "$c_hyb" env -u VF_TRANSLATE -u VF_SAFE -u VF_SASS_LIMIT; then
        log=$logs/hybrid-after-limit-$api.log
        assert_grep "hybrid-after-limit-$api cache intact" 'timing:.*hybrid adaptation from the cache' "$log"
        assert_grep "hybrid-after-limit-$api k1 back on sass" 'kernel k_sass_ok: route sass' "$log"
    fi

    # 7c. VF_SASS_LIMIT=1 allows #1 k_sass_ok on SASS.
    c_lim1=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hyb-lim1-XXXXXXXX") && tmps+=("$c_lim1")
    if run_case "sass-limit1-$api" "$api" 1 "$c_lim1" env -u VF_TRANSLATE -u VF_SAFE VF_SASS_LIMIT=1; then
        log=$logs/sass-limit1-$api.log
        assert_grep "sass-limit1-$api ordinal line" 'VF_SASS_LIMIT: #1 k_sass_ok -> sass \(limit 1\)' "$log"
        assert_grep "sass-limit1-$api k1 route sass" 'kernel k_sass_ok: route sass' "$log"
        assert_grep "sass-limit1-$api routes summary" 'routes \(sm_61\): 1 kernels given by SASS \(1 launches\), 1 by lift \(1 launches\), 1 refused' "$log"
    fi

    # 7d. Invalid VF_SASS_LIMIT warns and is ignored (not treated as 0).
    c_limbad=$(mktemp -d "${TMPDIR:-/tmp}/pascal-hyb-limbad-XXXXXXXX") && tmps+=("$c_limbad")
    if run_case "sass-limit-invalid-$api" "$api" 1 "$c_limbad" env -u VF_TRANSLATE -u VF_SAFE VF_SASS_LIMIT=bogus; then
        log=$logs/sass-limit-invalid-$api.log
        assert_grep "sass-limit-invalid-$api warning" 'warning: ignoring unrecognised VF_SASS_LIMIT="bogus"' "$log"
        assert_grep "sass-limit-invalid-$api k1 stays sass" 'kernel k_sass_ok: route sass' "$log"
    fi
done

if [ "$fail" = 0 ]; then
    echo "PASS pascal_hybrid: mixed sm_75 cubin verified across cuModuleLoadData & cuLibraryLoadData (hybrid cold/warm .h, sass, lift cold/warm .l/.m, VF_SAFE=1, VF_CAPTURE_SM61, VF_SASS_LIMIT)"
else
    echo "FAIL pascal_hybrid: one or more checks failed (logs in $logs)"
fi
exit $fail
