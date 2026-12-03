#!/bin/bash
# GPU test for VF_VERIFY_SASS on Pascal (GTX 1070, sm_61): in-proxy bit-exact differential
# verification of SASS-routed launches against on-demand lifted PTX twins.
#
# Builds a single sm_75 cubin holding four kernels:
#   1. k_sass_ok          - SASS-translatable and liftable, bit-exact with native sm_61
#   2. k_lift_only        - SASS-refused (BREV), runs via lift fallback (must not trigger verify)
#   3. k_seeded_mismatch  - SASS-translatable and liftable; writes deterministic values everywhere
#                           except element target_idx where it reads and increments an auxiliary
#                           device counter passed via two 32-bit halves (ctr_lo, ctr_hi) so the
#                           verifier snapshots only `out` and not the counter, guaranteeing a
#                           deterministic mismatch (0x11110000 vs 0x11110001) between the SASS
#                           launch and the lifted twin launch at exact byte offset target_idx * 4
#                           (no test-only hooks in production code)
#   4. k_unliftable       - SASS-translatable (__dp4a / IDP4A) but refused by vf-lift; verifies
#                           honest skip reporting rather than false "verified"
#
# Tests BOTH cuModuleLoadData and cuLibraryLoadData across:
#   - Positive case: VF_VERIFY_SASS=1 on k_sass_ok + k_lift_only -> 1 verified (0 mismatches), 0 skipped
#   - Seeded mismatch (VF_VERIFY_SASS=1): detects exact param #0 +0x34 mismatch, restores live GPU
#     buffer to the SASS output (verified by comparing live out[13] to logged sass=0x...), and
#     reports 1 verified (1 mismatches across 1 kernel(s))
#   - Fail-fast mismatch (VF_VERIFY_SASS=fail): returns 218 (CUDA_ERROR_INVALID_PTX) on launch
#   - Honest skip cases: k_unliftable reports "cannot lift twin" skip; stream graph capture of
#     k_sass_ok reports "stream is capturing a CUDA graph" skip and executes cleanly
#
# Usage: tests/gpu/pascal_verify_sass.sh [UUID-OR-PCI-INDEX]
# Exit status: 0 PASS, 1 FAIL, 2 missing prerequisite or wrong GPU.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
. "$W/tests/gpu/env.sh"
vf_clear_settings
T=$W/toolkits
nvcc=$T/cuda-12.9.2/bin/nvcc
out=${VF_OUT:-$VF_TEST_ROOT}
work=$out/pascal-verify-sass
logs=$out/logs/pascal-verify-sass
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
for tool in gcc timeout grep; do command -v "$tool" >/dev/null 2>&1 || missing "$tool"; done

mkdir -p "$work" "$logs"
. "$W/scripts/nvcc-host.sh"
tmps=()
cleanup() { rm -rf -- "${tmps[@]}"; }
trap cleanup EXIT

# ---- test kernels --------------------------------------------------------------------------------
cat <<'EOF' > "$work/k_verify.cu"
#include <stdint.h>
#include <sm_61_intrinsics.h>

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

extern "C" __global__ void k_seeded_mismatch(
    uint32_t *out, int target_idx, int n, uint32_t ctr_lo, uint32_t ctr_hi
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t v = (uint32_t)i;
        if (i == target_idx) {
            uint64_t addr = ((uint64_t)ctr_hi << 32) | (uint64_t)ctr_lo;
            uint32_t *ctr = (uint32_t *)addr + (i - target_idx);
            uint32_t cur = *ctr;
            *ctr = cur + 1u;
            v = cur;
        }
        out[i] = v;
    }
}

extern "C" __global__ void k_unliftable(const int *a, const int *b, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __dp4a(a[i], b[i], i);
}
EOF

# ---- driver harness ------------------------------------------------------------------------------
cat <<'EOF' > "$work/run_verify.c"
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
typedef void *CUstream;
typedef void *CUgraph;
typedef void *CUgraphExec;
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
     *   run_verify ref      <sm61.cubin> <ref.bin>
     *   run_verify positive <module|library> <sm75.cubin> <ref.bin>
     *   run_verify mismatch <module|library> <sm75.cubin> <expect_rc:0|218>
     *   run_verify skip     <module|library> <sm75.cubin> <ref.bin>
     */
    if (argc < 4) return 2;
    const char *mode = argv[1];
    int is_ref = strcmp(mode, "ref") == 0;
    int is_lib = 0;
    const char *cubin_path = NULL;
    const char *ref_path = NULL;
    int expect_rc = 0;

    if (is_ref) {
        cubin_path = argv[2];
        ref_path = argv[3];
    } else {
        if (argc < 5) return 2;
        is_lib = strcmp(argv[2], "library") == 0;
        if (!is_lib && strcmp(argv[2], "module") != 0) return 2;
        cubin_path = argv[3];
        if (strcmp(mode, "mismatch") == 0) {
            expect_rc = atoi(argv[4]);
        } else {
            ref_path = argv[4];
        }
    }

    size_t img_len = 0;
    unsigned char *img = read_file(cubin_path, &img_len);
    if (!img) { fprintf(stderr, "cannot read %s\n", cubin_path); return 2; }

    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) return 2;

    CUresult (*cuInit)(unsigned) = dlsym(lib, "cuInit");
    CUresult (*cuDeviceGet)(CUdevice *, int) = dlsym(lib, "cuDeviceGet");
    CUresult (*cuDeviceGetName)(char *, int, CUdevice) = dlsym(lib, "cuDeviceGetName");
    CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = dlsym(lib, "cuCtxCreate_v2");
    CUresult (*cuModuleLoadData)(CUmodule *, const void *) = dlsym(lib, "cuModuleLoadData");
    CUresult (*cuModuleUnload)(CUmodule) = dlsym(lib, "cuModuleUnload");
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = dlsym(lib, "cuModuleGetFunction");
    CUresult (*cuLibraryLoadData)(CUlibrary *, const void *, void *, void **, unsigned, void *, void **, unsigned) = dlsym(lib, "cuLibraryLoadData");
    CUresult (*cuLibraryUnload)(CUlibrary) = dlsym(lib, "cuLibraryUnload");
    CUresult (*cuLibraryGetKernel)(CUkernel *, CUlibrary, const char *) = dlsym(lib, "cuLibraryGetKernel");
    CUresult (*cuKernelGetFunction)(CUfunction *, CUkernel) = dlsym(lib, "cuKernelGetFunction");
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t) = dlsym(lib, "cuMemAlloc_v2");
    CUresult (*cuMemFree)(CUdeviceptr) = dlsym(lib, "cuMemFree_v2");
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = dlsym(lib, "cuMemcpyHtoD_v2");
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = dlsym(lib, "cuMemcpyDtoH_v2");
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **) = dlsym(lib, "cuLaunchKernel");
    CUresult (*cuCtxSynchronize)(void) = dlsym(lib, "cuCtxSynchronize");
    CUresult (*cuStreamCreate)(CUstream *, unsigned) = dlsym(lib, "cuStreamCreate");
    CUresult (*cuStreamDestroy)(CUstream) = dlsym(lib, "cuStreamDestroy_v2");
    CUresult (*cuStreamSynchronize)(CUstream) = dlsym(lib, "cuStreamSynchronize");
    CUresult (*cuStreamBeginCapture)(CUstream, int) = dlsym(lib, "cuStreamBeginCapture_v2");
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph *) = dlsym(lib, "cuStreamEndCapture");
    CUresult (*cuGraphInstantiate)(CUgraphExec *, CUgraph, unsigned long long) = dlsym(lib, "cuGraphInstantiateWithFlags");
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream) = dlsym(lib, "cuGraphLaunch");
    CUresult (*cuGraphExecDestroy)(CUgraphExec) = dlsym(lib, "cuGraphExecDestroy");
    CUresult (*cuGraphDestroy)(CUgraph) = dlsym(lib, "cuGraphDestroy");

    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    char dname[128] = {0};
    CHECK(cuDeviceGetName(dname, sizeof(dname), dev));
    if (!strstr(dname, "GTX 1070")) return 3;

    CUcontext ctx;
    CHECK(cuCtxCreate(&ctx, 0, dev));

    CUmodule mod = NULL;
    CUlibrary culib = NULL;
    if (!is_lib) {
        CHECK(cuModuleLoadData(&mod, img));
    } else {
        CHECK(cuLibraryLoadData(&culib, img, NULL, NULL, 0, NULL, NULL, 0));
    }

    auto_fn:;
    #define GET_FN(dst, kname) do { \
        if (!is_lib) { \
            CHECK(cuModuleGetFunction(&(dst), mod, (kname))); \
        } else { \
            CUkernel _k = NULL; \
            CHECK(cuLibraryGetKernel(&_k, culib, (kname))); \
            CHECK(cuKernelGetFunction(&(dst), _k)); \
        } \
    } while (0)
    (void)&&auto_fn;

    const int n = 256;
    float h_x[256], h_y[256];
    uint32_t h_a[256], h_b[256];
    int h_ia[256], h_ib[256];
    for (int i = 0; i < n; i++) {
        h_x[i] = (float)(i - 128) * 0.25f;
        h_y[i] = (float)((i * 5) % 41 - 20) * 0.5f;
        h_a[i] = (uint32_t)(i * 0x9e3779b9u) ^ 0x5a5aa5a5u;
        h_b[i] = (uint32_t)(i * 0x85ebca6bu) + 0x11223344u;
        h_ia[i] = (i * 0x01020304) ^ 0x05060708;
        h_ib[i] = (i * 0x02010403) + 0x01010101;
    }

    struct { float k1[256]; uint32_t k2[256]; int k4[256]; } got, ref;
    memset(&got, 0, sizeof(got));

    if (is_ref || strcmp(mode, "positive") == 0 || strcmp(mode, "skip") == 0) {
        if (!is_ref) {
            FILE *fp = fopen(ref_path, "rb");
            if (!fp || fread(&ref, sizeof(ref), 1, fp) != 1) return 2;
            fclose(fp);
        }
        CUdeviceptr d_x, d_y, d_a, d_b, d_out, d_ia, d_ib, d_iout;
        CHECK(cuMemAlloc(&d_x, sizeof(h_x)));
        CHECK(cuMemAlloc(&d_y, sizeof(h_y)));
        CHECK(cuMemAlloc(&d_a, sizeof(h_a)));
        CHECK(cuMemAlloc(&d_b, sizeof(h_b)));
        CHECK(cuMemAlloc(&d_out, sizeof(h_a)));
        CHECK(cuMemAlloc(&d_ia, sizeof(h_ia)));
        CHECK(cuMemAlloc(&d_ib, sizeof(h_ib)));
        CHECK(cuMemAlloc(&d_iout, sizeof(h_ia)));
        CHECK(cuMemcpyHtoD(d_x, h_x, sizeof(h_x)));
        CHECK(cuMemcpyHtoD(d_y, h_y, sizeof(h_y)));
        CHECK(cuMemcpyHtoD(d_a, h_a, sizeof(h_a)));
        CHECK(cuMemcpyHtoD(d_b, h_b, sizeof(h_b)));
        CHECK(cuMemcpyHtoD(d_ia, h_ia, sizeof(h_ia)));
        CHECK(cuMemcpyHtoD(d_ib, h_ib, sizeof(h_ib)));

        if (is_ref || strcmp(mode, "positive") == 0) {
            CUfunction f1 = NULL, f2 = NULL;
            GET_FN(f1, "k_sass_ok");
            GET_FN(f2, "k_lift_only");
            float alpha = 2.5f;
            int nn = n;
            void *a1[] = { &alpha, &d_x, &d_y, &nn };
            CHECK(cuLaunchKernel(f1, 1, 1, 1, 256, 1, 1, 0, NULL, a1, NULL));
            CHECK(cuCtxSynchronize());
            CHECK(cuMemcpyDtoH(got.k1, d_y, sizeof(got.k1)));

            void *a2[] = { &d_a, &d_b, &d_out, &nn };
            CHECK(cuLaunchKernel(f2, 1, 1, 1, 256, 1, 1, 0, NULL, a2, NULL));
            CHECK(cuCtxSynchronize());
            CHECK(cuMemcpyDtoH(got.k2, d_out, sizeof(got.k2)));
        }
        if (is_ref || strcmp(mode, "skip") == 0) {
            CUfunction f4 = NULL;
            GET_FN(f4, "k_unliftable");
            int nn = n;
            void *a4[] = { &d_ia, &d_ib, &d_iout, &nn };
            CHECK(cuLaunchKernel(f4, 1, 1, 1, 256, 1, 1, 0, NULL, a4, NULL));
            CHECK(cuCtxSynchronize());
            CHECK(cuMemcpyDtoH(got.k4, d_iout, sizeof(got.k4)));
        }
        if (strcmp(mode, "skip") == 0) {
            /* Also test graph capture skip on k_sass_ok. */
            CUfunction f1 = NULL;
            GET_FN(f1, "k_sass_ok");
            CUstream st = NULL;
            CHECK(cuStreamCreate(&st, 0));
            CHECK(cuStreamBeginCapture(st, 0));
            float alpha = 2.5f;
            int nn = n;
            void *a1[] = { &alpha, &d_x, &d_y, &nn };
            CHECK(cuLaunchKernel(f1, 1, 1, 1, 256, 1, 1, 0, st, a1, NULL));
            CUgraph g = NULL;
            CUgraphExec ge = NULL;
            CHECK(cuStreamEndCapture(st, &g));
            CHECK(cuGraphInstantiate(&ge, g, 0));
            CHECK(cuGraphLaunch(ge, st));
            CHECK(cuStreamSynchronize(st));
            CHECK(cuMemcpyDtoH(got.k1, d_y, sizeof(got.k1)));
            cuGraphExecDestroy(ge);
            cuGraphDestroy(g);
            cuStreamDestroy(st);
        }

        cuMemFree(d_x); cuMemFree(d_y); cuMemFree(d_a); cuMemFree(d_b); cuMemFree(d_out);
        cuMemFree(d_ia); cuMemFree(d_ib); cuMemFree(d_iout);

        if (is_ref) {
            FILE *fp = fopen(ref_path, "wb");
            if (!fp || fwrite(&got, sizeof(got), 1, fp) != 1) return 2;
            fclose(fp);
            printf("REF written (%zu bytes)\n", sizeof(got));
        } else if (strcmp(mode, "positive") == 0) {
            if (memcmp(ref.k1, got.k1, sizeof(got.k1)) != 0) {
                fprintf(stderr, "FAIL k_sass_ok output differs from native sm_61\n");
                return 1;
            }
            if (memcmp(ref.k2, got.k2, sizeof(got.k2)) != 0) {
                fprintf(stderr, "FAIL k_lift_only output differs from native sm_61\n");
                return 1;
            }
            printf("OK positive api=%s k_sass_ok=IDENTICAL k_lift_only=IDENTICAL\n",
                   is_lib ? "library" : "module");
        } else {
            if (memcmp(ref.k4, got.k4, sizeof(got.k4)) != 0) {
                fprintf(stderr, "FAIL k_unliftable output differs from native sm_61\n");
                return 1;
            }
            if (memcmp(ref.k1, got.k1, sizeof(got.k1)) != 0) {
                fprintf(stderr, "FAIL graph-captured k_sass_ok output differs from native sm_61\n");
                return 1;
            }
            printf("OK skip api=%s k_unliftable=IDENTICAL graph_k_sass_ok=IDENTICAL\n",
                   is_lib ? "library" : "module");
        }
    } else if (strcmp(mode, "mismatch") == 0) {
        CUfunction f3 = NULL;
        GET_FN(f3, "k_seeded_mismatch");
        CUdeviceptr d_out, d_ctr;
        uint32_t h_out[256];
        uint32_t init_ctr = 0x11110000u;
        memset(h_out, 0, sizeof(h_out));
        CHECK(cuMemAlloc(&d_out, sizeof(h_out)));
        CHECK(cuMemcpyHtoD(d_out, h_out, sizeof(h_out)));
        CHECK(cuMemAlloc(&d_ctr, sizeof(init_ctr)));
        CHECK(cuMemcpyHtoD(d_ctr, &init_ctr, sizeof(init_ctr)));
        int target_idx = 13;
        int nn = n;
        uint32_t ctr_lo = (uint32_t)(d_ctr & 0xffffffffu);
        uint32_t ctr_hi = (uint32_t)(d_ctr >> 32);
        void *a3[] = { &d_out, &target_idx, &nn, &ctr_lo, &ctr_hi };
        CUresult lrc = cuLaunchKernel(f3, 1, 1, 1, 256, 1, 1, 0, NULL, a3, NULL);
        if (lrc != expect_rc) {
            fprintf(stderr, "FAIL k_seeded_mismatch launch expected rc=%d, got %d\n", expect_rc, lrc);
            return 1;
        }
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(h_out, d_out, sizeof(h_out)));
        for (int i = 0; i < n; i++) {
            if (i != target_idx && h_out[i] != (uint32_t)i) {
                fprintf(stderr, "FAIL non-target element [%d] corrupted: got 0x%08x\n", i, h_out[i]);
                return 1;
            }
        }
        printf("OK mismatch api=%s launch_rc=%d live_target=0x%08x\n",
               is_lib ? "library" : "module", lrc, h_out[target_idx]);
        cuMemFree(d_ctr);
        cuMemFree(d_out);
    } else {
        return 2;
    }

    if (!is_lib) CHECK(cuModuleUnload(mod));
    else CHECK(cuLibraryUnload(culib));
    free(img);
    return 0;
}
EOF

echo "== building k_verify (sm_61 ref + sm_75 target) and run_verify"
{
    gcc -O2 -Wall -Wextra -o "$work/run_verify" "$work/run_verify.c" -ldl &&
    nvcc_host "$nvcc" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -o "$work/k_verify.sm61.cubin" "$work/k_verify.cu" &&
    nvcc_host "$nvcc" -arch=sm_75 -cubin -Wno-deprecated-gpu-targets -o "$work/k_verify.sm75.cubin" "$work/k_verify.cu"
} > "$logs/build.log" 2>&1 || { echo "FAIL build ($logs/build.log)"; cat "$logs/build.log"; exit 2; }

echo "== generating native sm_61 reference"
env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$work/run_verify" ref "$work/k_verify.sm61.cubin" "$work/ref.bin" > "$logs/ref.log" 2>&1 \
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

for api in module library; do
    # 1. Positive case: k_sass_ok passes bit-exact verification, k_lift_only runs via lift cleanly
    cdir=$(mktemp -d "${TMPDIR:-/tmp}/pascal-ver-pos-XXXXXXXX") && tmps+=("$cdir")
    log=$logs/positive-$api.log
    echo "== positive-$api (VF_VERIFY_SASS=1)"
    if ! timeout 60 env -u VF_TRANSLATE -u VF_SAFE VF_LOG_LEVEL=2 VF_VERIFY_SASS=1 VF_PROXY_CACHE="$cdir" \
        "$W/scripts/vf" "$work/run_verify" positive "$api" "$work/k_verify.sm75.cubin" "$work/ref.bin" > "$log" 2>&1; then
        echo "FAIL [positive-$api]: nonzero exit (see $log)"
        tail -n 25 "$log"
        fail=1
    else
        grep -E '^OK |VF_VERIFY_SASS|verify_sass \(sm_61\)|routes \(sm_61\)' "$log"
        assert_grep "positive-$api active" 'VF_VERIFY_SASS=1 active on sm_61' "$log"
        assert_grep "positive-$api pass line" 'VF_VERIFY_SASS: launch #1 of k_sass_ok PASS' "$log"
        assert_grep "positive-$api summary" 'verify_sass \(sm_61\): 1 verified \(0 mismatches\), 0 skipped' "$log"
    fi

    # 2. Seeded mismatch (VF_VERIFY_SASS=1): catches exact offset +0x34 and preserves live SASS output
    cdir=$(mktemp -d "${TMPDIR:-/tmp}/pascal-ver-mis-XXXXXXXX") && tmps+=("$cdir")
    log=$logs/mismatch-report-$api.log
    echo "== mismatch-report-$api (VF_VERIFY_SASS=1, seeded mismatch at param #0 +0x34)"
    if ! timeout 60 env -u VF_TRANSLATE -u VF_SAFE VF_LOG_LEVEL=1 VF_VERIFY_SASS=1 VF_PROXY_CACHE="$cdir" \
        "$W/scripts/vf" "$work/run_verify" mismatch "$api" "$work/k_verify.sm75.cubin" 0 > "$log" 2>&1; then
        echo "FAIL [mismatch-report-$api]: nonzero exit (see $log)"
        tail -n 25 "$log"
        fail=1
    else
        grep -E '^OK |VF_VERIFY_SASS|verify_sass \(sm_61\)' "$log"
        assert_grep "mismatch-report-$api detected" 'VF_VERIFY_SASS MISMATCH: launch #1 of k_seeded_mismatch \(param #0 \+0x3[4567]' "$log"
        assert_grep "mismatch-report-$api summary" 'verify_sass \(sm_61\): 1 verified \(1 mismatches across 1 kernel\(s\)\), 0 skipped' "$log"
        # Verify non-interference: live GPU output at target_idx equals logged sass=0x... word!
        live_word=$(grep -m1 '^OK mismatch' "$log" | sed -n 's/.*live_target=\(0x[0-9a-f]*\).*/\1/p')
        sass_word=$(grep -m1 'VF_VERIFY_SASS MISMATCH:' "$log" | sed -n 's/.*u32 at +0x34 sass=\(0x[0-9a-f]*\).*/\1/p')
        lift_word=$(grep -m1 'VF_VERIFY_SASS MISMATCH:' "$log" | sed -n 's/.*lift=\(0x[0-9a-f]*\).*/\1/p')
        if [ -z "$live_word" ] || [ "$live_word" != "$sass_word" ] || [ "$sass_word" = "$lift_word" ]; then
            echo "FAIL [mismatch-report-$api]: non-interference check failed (live=$live_word sass=$sass_word lift=$lift_word)"
            fail=1
        else
            echo "  non-interference verified: live=$live_word == sass=$sass_word != lift=$lift_word"
        fi
    fi

    # 3. Fail-fast mismatch (VF_VERIFY_SASS=fail): returns 218 on launch and still restores live SASS output
    cdir=$(mktemp -d "${TMPDIR:-/tmp}/pascal-ver-fail-XXXXXXXX") && tmps+=("$cdir")
    log=$logs/mismatch-fail-$api.log
    echo "== mismatch-fail-$api (VF_VERIFY_SASS=fail -> expect launch_rc=218)"
    if ! timeout 60 env -u VF_TRANSLATE -u VF_SAFE VF_LOG_LEVEL=1 VF_VERIFY_SASS=fail VF_PROXY_CACHE="$cdir" \
        "$W/scripts/vf" "$work/run_verify" mismatch "$api" "$work/k_verify.sm75.cubin" 218 > "$log" 2>&1; then
        echo "FAIL [mismatch-fail-$api]: nonzero exit (see $log)"
        tail -n 25 "$log"
        fail=1
    else
        grep -E '^OK |VF_VERIFY_SASS|verify_sass \(sm_61\)' "$log"
        assert_grep "mismatch-fail-$api detected" 'VF_VERIFY_SASS MISMATCH: launch #1 of k_seeded_mismatch' "$log"
        assert_grep "mismatch-fail-$api summary" 'verify_sass \(sm_61\): 1 verified \(1 mismatches across 1 kernel\(s\)\), 0 skipped' "$log"
    fi

    # 4. Honest skip cases: unliftable kernel (__dp4a) and CUDA graph capture
    cdir=$(mktemp -d "${TMPDIR:-/tmp}/pascal-ver-skip-XXXXXXXX") && tmps+=("$cdir")
    log=$logs/skip-$api.log
    echo "== skip-$api (unliftable __dp4a + stream graph capture)"
    if ! timeout 60 env -u VF_TRANSLATE -u VF_SAFE VF_LOG_LEVEL=2 VF_VERIFY_SASS=1 VF_PROXY_CACHE="$cdir" \
        "$W/scripts/vf" "$work/run_verify" skip "$api" "$work/k_verify.sm75.cubin" "$work/ref.bin" > "$log" 2>&1; then
        echo "FAIL [skip-$api]: nonzero exit (see $log)"
        tail -n 25 "$log"
        fail=1
    else
        grep -E '^OK |VF_VERIFY_SASS|verify_sass \(sm_61\)' "$log"
        assert_grep "skip-$api unliftable" 'VF_VERIFY_SASS: skipped k_unliftable: cannot lift twin' "$log"
        assert_grep "skip-$api graph capture" 'VF_VERIFY_SASS: skipped k_sass_ok: stream is capturing a CUDA graph' "$log"
        assert_grep "skip-$api summary" 'verify_sass \(sm_61\): 0 verified \(0 mismatches\), 2 skipped' "$log"
    fi
done

if [ "$fail" = 0 ]; then
    echo "PASS pascal_verify_sass: positive, seeded mismatch (report + fail-fast + live-state restoration), and honest skips verified across cuModuleLoadData & cuLibraryLoadData"
else
    echo "FAIL pascal_verify_sass: one or more checks failed (logs in $logs)"
fi
exit $fail
