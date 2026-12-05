// The cross-GPU copy probe of the layer's window pipeline (P1b): one program, four modes, host
// code only (no kernels are loaded in any of them; the only GPU work is memory traffic).
//
//   trace    make one copy of each kind -- the runtime API's cudaMemcpyPeerAsync both ways, the
//            sync cudaMemcpyPeer, the sync cudaMemcpy, cudaMemcpyAsync across the devices and on
//            each device alone, and the same copies through the driver API's own entries -- each
//            announced on stdout before it is made. With VF_TRACE_MEMCPY=1 the layer's log
//            answers which driver entries each reached: the facts the hook list is grounded in.
//            What arrives is verified (one whole pattern), so a trace of a broken layer cannot
//            look like a trace of a working one.
//   check    byte-exact assertions of every cross-device copy form, both directions, under the
//            layer or without it; one CHECK line per form, and a rate for a 100 MiB
//            cudaMemcpyPeerAsync (two windows of the pool's 64 MiB: the chunk loop's remainder
//            path runs).
//   ctx      the UVA question the pipeline's legs live on: allocations of a NON-primary context,
//            read and written by the driver's carries in the primary contexts vf-xgpu's pipeline
//            runs in, on both cards; then a cuMemcpyPeerAsync whose source lives in the
//            non-primary context (through the layer, the hook's end-to-end path). A refusal of
//            the driver is reported and is a finding, not a failure of this program; what
//            succeeds must be byte-exact.
//   capture  a cross-device cudaMemcpyAsync on a capturing stream: the layer's hook forwards it
//            (it has to become a graph node; the pipeline has none to offer, P1c's), the graph
//            is instantiated and launched, and the copy must land byte-exact.
//   bench N  N same-device 4 KiB cudaMemcpyAsync calls in batches of 1000 (a synchronisation
//            between batches keeps the queue from filling, so the per-call time is the cost of
//            submitting one, not of draining it): median, tails and mean in ns/call. Only device
//            0 is touched, so the same run answers for vf-off and vf-on.
//
// Built by tests/gpu/vf_xgpu.sh: gcc with the CUDA 12.9.2 toolkit of toolkits/ (the runtime
// library), the driver library taken at run time from the library path (the layer's where it is
// first). The caller pins both GPUs with CUDA_DEVICE_ORDER=PCI_BUS_ID and
// CUDA_VISIBLE_DEVICES=0,1; with fewer than two devices visible the program exits 2.

#define _POSIX_C_SOURCE 200809L

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BYTES (size_t)(8 << 20)
#define BIG_BYTES (size_t)(100 << 20)
#define BENCH_BYTES 4096
#define BENCH_BATCH 1000

#define RT(call) do {                                                           \
    cudaError_t rc = (call);                                                    \
    if (rc != cudaSuccess) {                                                    \
        fprintf(stderr, "%s: %s (%d)\n", #call, cudaGetErrorString(rc), (int)rc); \
        exit(1);                                                                \
    }                                                                           \
} while (0)

#define DRV(call) do {                                                          \
    CUresult rc = (call);                                                       \
    if (rc != CUDA_SUCCESS) {                                                   \
        const char *name = "unknown";                                           \
        cuGetErrorName(rc, &name);                                              \
        fprintf(stderr, "%s: %s (%d)\n", #call, name, (int)rc);                 \
        exit(1);                                                                \
    }                                                                           \
} while (0)

// The pattern the probe fills with: elementwise xor, multiply, add, so a copy that arrives at a
// wrong offset cannot pass as the right data (the probe's pdp_word).
static uint32_t word(size_t i, uint32_t seed) {
    return ((uint32_t)i ^ seed) * 2654435761u + seed;
}

static void fill_host(uint32_t *host, size_t bytes, uint32_t seed) {
    for (size_t i = 0; i < bytes / 4; ++i) host[i] = word(i, seed);
}

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

// Whether what a runtime-API device buffer holds is the host's words, said through `what` on a
// difference (the first word that differs, so an offset error names itself).
static int rt_matches(void *dev, const uint32_t *expected, size_t bytes, uint32_t *scratch,
                      const char *what) {
    RT(cudaMemcpy(scratch, dev, bytes, cudaMemcpyDeviceToHost));
    if (!memcmp(scratch, expected, bytes)) return 1;
    for (size_t i = 0; i < bytes / 4; ++i) {
        if (scratch[i] != expected[i]) {
            fprintf(stderr, "MISMATCH %s: word %zu is 0x%08x, the host's is 0x%08x\n", what, i,
                    scratch[i], expected[i]);
            return 0;
        }
    }
    return 0; // unreachable: memcmp found a difference, the loop names one
}

// The same, for a driver-API pointer read in `ctx` (which is made current and left current: the
// callers set what they need next themselves).
static int drv_matches(CUcontext ctx, CUdeviceptr dev, const uint32_t *expected, size_t bytes,
                       uint32_t *scratch, const char *what) {
    DRV(cuCtxSetCurrent(ctx));
    DRV(cuMemcpyDtoH(scratch, dev, bytes));
    if (!memcmp(scratch, expected, bytes)) return 1;
    for (size_t i = 0; i < bytes / 4; ++i) {
        if (scratch[i] != expected[i]) {
            fprintf(stderr, "MISMATCH %s: word %zu is 0x%08x, the host's is 0x%08x\n", what, i,
                    scratch[i], expected[i]);
            return 0;
        }
    }
    return 0;
}

// Zeroes a device buffer, whatever device it belongs to (cudaMemset runs in the current
// device's context, and answers "invalid argument" for another device's pointer).
static void zero_dev(void *dev, int device, size_t bytes) {
    int was;
    RT(cudaGetDevice(&was));
    RT(cudaSetDevice(device));
    RT(cudaMemset(dev, 0, bytes));
    RT(cudaSetDevice(was));
}

static int two_devices(void) {
    int count = 0;
    RT(cudaGetDeviceCount(&count));
    if (count != 2) {
        fprintf(stderr,
                "this mode needs exactly two devices visible (CUDA_VISIBLE_DEVICES), found %d\n",
                count);
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xgpu_memcpy trace|check|ctx|capture|bench [N]\n");
        return 2;
    }
    const char *mode = argv[1];

    if (!strcmp(mode, "bench")) {
        size_t n = argc > 2 ? strtoul(argv[2], NULL, 10) : 2000000;
        if (!two_devices()) return 2;
        // Same-device on purpose (the hook's hot path): only device 0 is touched, so the same
        // run answers for vf-off and vf-on on a machine that has both GPUs visible anyway.
        RT(cudaSetDevice(0));
        void *a, *b;
        RT(cudaMalloc(&a, BENCH_BYTES));
        RT(cudaMalloc(&b, BENCH_BYTES));
        RT(cudaMemset(a, 1, BENCH_BYTES));
        cudaStream_t stream;
        RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        uint32_t *times = malloc(n * sizeof(uint32_t));
        if (!times) return 1;
        double sync_ns = 0;
        size_t batches = (n + BENCH_BATCH - 1) / BENCH_BATCH;
        for (size_t batch = 0; batch < batches; ++batch) {
            size_t first = batch * BENCH_BATCH;
            size_t last = first + BENCH_BATCH < n ? first + BENCH_BATCH : n;
            for (size_t i = first; i < last; ++i) {
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                RT(cudaMemcpyAsync(b, a, BENCH_BYTES, cudaMemcpyDeviceToDevice, stream));
                clock_gettime(CLOCK_MONOTONIC, &t1);
                double ns = (t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec);
                times[i] = ns < 4e9 ? (uint32_t)ns : UINT32_MAX;
            }
            double s0 = seconds();
            RT(cudaStreamSynchronize(stream));
            sync_ns += (seconds() - s0) * 1e9;
        }
        qsort(times, n, sizeof(uint32_t), cmp_u32);
        printf("bench same-device cudaMemcpyAsync %d bytes: median=%u p10=%u p90=%u ns/call, "
               "sync adds %.0f ns/call outside the per-call times, over %zu calls in batches "
               "of %d\n",
               BENCH_BYTES, times[n / 2], times[n / 10], times[n - n / 10],
               sync_ns / (double)n, n, BENCH_BATCH);
        RT(cudaStreamDestroy(stream));
        RT(cudaFree(a));
        RT(cudaFree(b));
        free(times);
        return 0;
    }

    if (!strcmp(mode, "capture")) {
        // A cross-device copy on a capturing stream: the layer's hook is to forward it (it has
        // to become a graph node, which only the driver's path makes), and the captured graph is
        // to carry the copy and land it byte-exact when launched.
        if (!two_devices()) return 2;
        RT(cudaSetDevice(0));
        void *a;
        RT(cudaMalloc(&a, BYTES));
        RT(cudaSetDevice(1));
        void *b;
        RT(cudaMalloc(&b, BYTES));
        uint32_t *host = malloc(BYTES), *scratch = malloc(BYTES);
        if (!host || !scratch) return 1;
        cudaStream_t s;
        RT(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        fill_host(host, BYTES, 0x5eed);
        RT(cudaSetDevice(0));
        RT(cudaMemcpy(a, host, BYTES, cudaMemcpyHostToDevice));
        zero_dev(b, 1, BYTES);
        RT(cudaDeviceSynchronize());
        RT(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        RT(cudaMemcpyAsync(b, a, BYTES, cudaMemcpyDeviceToDevice, s));
        cudaGraph_t graph;
        RT(cudaStreamEndCapture(s, &graph));
        cudaGraphExec_t exec;
        RT(cudaGraphInstantiate(&exec, graph, 0));
        RT(cudaGraphLaunch(exec, s));
        RT(cudaStreamSynchronize(s));
        if (!rt_matches(b, host, BYTES, scratch, "captured cross-device copy")) return 1;
        printf("CAPTURE ok: the cross-device copy captured into a graph, launched, byte-exact\n");
        RT(cudaGraphExecDestroy(exec));
        RT(cudaGraphDestroy(graph));
        RT(cudaStreamDestroy(s));
        RT(cudaFree(a));
        RT(cudaFree(b));
        free(host);
        free(scratch);
        return 0;
    }

    if (!strcmp(mode, "ctx")) {
        if (!two_devices()) return 2;
        CUdevice d0, d1;
        CUcontext p0, p1, np0, np1;
        DRV(cuInit(0));
        DRV(cuDeviceGet(&d0, 0));
        DRV(cuDeviceGet(&d1, 1));
        DRV(cuDevicePrimaryCtxRetain(&p0, d0));
        DRV(cuDevicePrimaryCtxRetain(&p1, d1));
        // The non-primary contexts: what an application that makes its own contexts has, and
        // what vf-xgpu's pipeline does not run in (its windows and streams live in the primary
        // contexts of the two cards, windows.rs DeviceSetup).
        DRV(cuCtxCreate(&np0, 0, d0));
        CUdeviceptr a0 = 0;
        DRV(cuMemAlloc(&a0, BYTES));
        DRV(cuCtxCreate(&np1, 0, d1));
        CUdeviceptr a1 = 0;
        DRV(cuMemAlloc(&a1, BYTES));
        DRV(cuCtxSetCurrent(p0));
        CUdeviceptr b0 = 0;
        DRV(cuMemAlloc(&b0, BYTES));
        DRV(cuCtxSetCurrent(p1));
        CUdeviceptr b1 = 0;
        DRV(cuMemAlloc(&b1, BYTES));
        DRV(cuCtxSetCurrent(p0));
        CUstream s0;
        DRV(cuStreamCreate(&s0, CU_STREAM_NON_BLOCKING));

        uint32_t *host = malloc(BYTES), *scratch = malloc(BYTES);
        if (!host || !scratch) return 1;
        int failures = 0;
        CUresult rc;

        // The crossing leg's question, on device 0: a driver carry, in the primary context,
        // reading a pointer a non-primary context of the same card allocated. The pattern is in
        // the non-primary allocation, the primary buffer zeroed.
        fill_host(host, BYTES, 0xc0ffee);
        DRV(cuCtxSetCurrent(np0));
        DRV(cuMemcpyHtoD(a0, host, BYTES));
        DRV(cuCtxSetCurrent(p0));
        DRV(cuMemsetD32(b0, 0, BYTES / 4));
        rc = cuMemcpyDtoD(b0, a0, BYTES);
        printf("CTX dev0 primary reads non-primary alloc (cuMemcpyDtoD): rc=%d %s\n", (int)rc,
               rc != CUDA_SUCCESS ? "the driver refused it"
                                  : drv_matches(p0, b0, host, BYTES, scratch, "ctx dev0 read")
                                        ? "ok"
                                        : (failures++, "MISMATCH"));

        // The landing leg's question, on device 0: the primary context writes the non-primary
        // allocation.
        fill_host(host, BYTES, 0x1357);
        DRV(cuMemcpyHtoD(b0, host, BYTES));
        DRV(cuCtxSetCurrent(np0));
        DRV(cuMemsetD32(a0, 0, BYTES / 4));
        DRV(cuCtxSetCurrent(p0));
        rc = cuMemcpyDtoD(a0, b0, BYTES);
        printf("CTX dev0 primary writes non-primary alloc (cuMemcpyDtoD): rc=%d %s\n", (int)rc,
               rc != CUDA_SUCCESS ? "the driver refused it"
                                  : drv_matches(np0, a0, host, BYTES, scratch, "ctx dev0 write")
                                        ? "ok"
                                        : (failures++, "MISMATCH"));

        // The same pair of carries on device 1, the other card of the pair.
        fill_host(host, BYTES, 0x2468);
        DRV(cuCtxSetCurrent(np1));
        DRV(cuMemcpyHtoD(a1, host, BYTES));
        DRV(cuCtxSetCurrent(p1));
        rc = cuMemcpyDtoD(b1, a1, BYTES);
        printf("CTX dev1 primary reads non-primary alloc (cuMemcpyDtoD): rc=%d %s\n", (int)rc,
               rc != CUDA_SUCCESS ? "the driver refused it"
                                  : drv_matches(p1, b1, host, BYTES, scratch, "ctx dev1 read")
                                        ? "ok"
                                        : (failures++, "MISMATCH"));

        // The hook's end-to-end path: a cuMemcpyPeerAsync whose source lives in a non-primary
        // context of device 0 and whose destination is device 1's primary context. Through the
        // layer this is attributed, carried through its primary contexts, and landed; a driver
        // that refuses the foreign pointer is a finding, and the forwarded call must still be
        // right.
        fill_host(host, BYTES, 0x0ddba11);
        DRV(cuCtxSetCurrent(np0));
        DRV(cuMemcpyHtoD(a0, host, BYTES));
        DRV(cuCtxSetCurrent(p1));
        DRV(cuMemsetD32(b1, 0, BYTES / 4));
        DRV(cuCtxSetCurrent(p0));
        rc = cuMemcpyPeerAsync(b1, p1, a0, np0, BYTES, s0);
        DRV(cuStreamSynchronize(s0));
        printf("CTX cuMemcpyPeerAsync non-primary source, dev0 -> dev1 primary: rc=%d %s\n",
               (int)rc,
               rc != CUDA_SUCCESS ? "the driver refused it"
                                  : drv_matches(p1, b1, host, BYTES, scratch, "ctx peer async")
                                        ? "ok"
                                        : (failures++, "MISMATCH"));

        if (failures) fprintf(stderr, "CTX: %d check(s) came back wrong\n", failures);
        DRV(cuStreamDestroy(s0));
        DRV(cuCtxSetCurrent(NULL));
        DRV(cuMemFree(a0));
        DRV(cuMemFree(a1));
        DRV(cuMemFree(b0));
        DRV(cuMemFree(b1));
        DRV(cuCtxDestroy(np0));
        DRV(cuCtxDestroy(np1));
        DRV(cuDevicePrimaryCtxRelease(d0));
        DRV(cuDevicePrimaryCtxRelease(d1));
        free(host);
        free(scratch);
        return failures ? 1 : 0;
    }

    // trace and check share the two runtime-API buffers. The scratch is as wide as the biggest
    // buffer read back (the 100 MiB rate check's): a DtoH lands in it whole.
    if (!two_devices()) return 2;
    RT(cudaSetDevice(0));
    void *a; // device 0: A
    RT(cudaMalloc(&a, BYTES));
    RT(cudaSetDevice(1));
    void *b; // device 1: B
    RT(cudaMalloc(&b, BYTES));
    uint32_t *host = malloc(BYTES), *scratch = malloc(BIG_BYTES);
    cudaStream_t stream;
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (!host || !scratch) return 1;
    fill_host(host, BYTES, 0xabcdef);
    RT(cudaSetDevice(0));
    RT(cudaMemcpy(a, host, BYTES, cudaMemcpyHostToDevice));

    if (!strcmp(mode, "trace")) {
        // Every form, announced before it is made: what the layer's VF_TRACE_MEMCPY trace says
        // between two announcements is what reached the driver for the form in between.
        static const struct { const char *name; } steps[] = {
            { "cudaMemcpyPeerAsync A->B" },          { "cudaMemcpyPeerAsync B->A" },
            { "cudaMemcpyPeer sync A->B" },          { "cudaMemcpy sync A->B" },
            { "cudaMemcpyAsync A->B on a stream" },  { "cudaMemcpyAsync same-device dev0" },
            { "cudaMemcpyAsync same-device dev1" },  { "cudaMemcpyAsync HtoD host->B" },
            { "cudaMemcpy DtoH B->host" },
        };
        zero_dev(b, 1, BYTES);
        printf("TRACE begin %s\n", steps[0].name);
        fflush(stdout);
        RT(cudaMemcpyPeerAsync(b, 1, a, 0, BYTES, stream));
        RT(cudaStreamSynchronize(stream));
        if (!rt_matches(b, host, BYTES, scratch, steps[0].name)) return 1;

        // B->A: B now holds the pattern; A is zeroed first, the copy refills it.
        fill_host(host, BYTES, 0xabcdef);
        RT(cudaMemset(a, 0, BYTES)); // a is device 0's, which is current
        printf("TRACE begin %s\n", steps[1].name);
        fflush(stdout);
        RT(cudaMemcpyPeerAsync(a, 0, b, 1, BYTES, stream));
        RT(cudaStreamSynchronize(stream));
        if (!rt_matches(a, host, BYTES, scratch, steps[1].name)) return 1;

        zero_dev(b, 1, BYTES);
        printf("TRACE begin %s\n", steps[2].name);
        fflush(stdout);
        RT(cudaMemcpyPeer(b, 1, a, 0, BYTES));
        if (!rt_matches(b, host, BYTES, scratch, steps[2].name)) return 1;

        zero_dev(b, 1, BYTES);
        printf("TRACE begin %s\n", steps[3].name);
        fflush(stdout);
        RT(cudaMemcpy(b, a, BYTES, cudaMemcpyDeviceToDevice));
        if (!rt_matches(b, host, BYTES, scratch, steps[3].name)) return 1;

        zero_dev(b, 1, BYTES);
        printf("TRACE begin %s\n", steps[4].name);
        fflush(stdout);
        RT(cudaMemcpyAsync(b, a, BYTES, cudaMemcpyDeviceToDevice, stream));
        RT(cudaStreamSynchronize(stream));
        if (!rt_matches(b, host, BYTES, scratch, steps[4].name)) return 1;

        printf("TRACE begin %s\n", steps[5].name);
        fflush(stdout);
        RT(cudaMemcpyAsync(a, a, BYTES, cudaMemcpyDeviceToDevice, stream));
        RT(cudaStreamSynchronize(stream));
        if (!rt_matches(a, host, BYTES, scratch, steps[5].name)) return 1;

        RT(cudaSetDevice(1));
        printf("TRACE begin %s\n", steps[6].name);
        fflush(stdout);
        RT(cudaMemcpyAsync(b, b, BYTES, cudaMemcpyDeviceToDevice, stream));
        RT(cudaStreamSynchronize(stream));
        RT(cudaSetDevice(0));

        char *host_bytes = (char *)host;
        printf("TRACE begin %s\n", steps[7].name);
        fflush(stdout);
        zero_dev(b, 1, BYTES);
        RT(cudaMemcpyAsync(b, host_bytes, BYTES, cudaMemcpyHostToDevice, stream));
        RT(cudaStreamSynchronize(stream));
        if (!rt_matches(b, host, BYTES, scratch, steps[7].name)) return 1;

        // The read-back: B holds the pattern (the HtoD above put it there); the host is zeroed
        // and the DtoH refills it, and the words received are compared with the pattern made
        // again (not with what the device holds, which the copy just carried).
        printf("TRACE begin %s\n", steps[8].name);
        fflush(stdout);
        uint32_t *expected = malloc(BYTES);
        if (!expected) return 1;
        fill_host(expected, BYTES, 0xabcdef);
        memset(host, 0, BYTES);
        RT(cudaMemcpy(host_bytes, b, BYTES, cudaMemcpyDeviceToHost));
        int received_ok = !memcmp(host, expected, BYTES);
        free(expected);
        printf("TRACE done %s: %s\n", steps[8].name, received_ok ? "arrived" : "MISMATCH");
        if (!received_ok) return 1;

        // The driver API's own entries, called by the exported name (what a program that uses
        // the driver API directly reaches): the layer's hooks stand in for these too. The
        // contexts are the devices' primary contexts, as the runtime's are.
        CUdevice d0, d1;
        CUcontext c0, c1;
        DRV(cuInit(0));
        DRV(cuDeviceGet(&d0, 0));
        DRV(cuDeviceGet(&d1, 1));
        DRV(cuDevicePrimaryCtxRetain(&c0, d0));
        DRV(cuDevicePrimaryCtxRetain(&c1, d1));

        fill_host(host, BYTES, 0xabcdef);
        RT(cudaSetDevice(0));
        RT(cudaMemcpy(a, host, BYTES, cudaMemcpyHostToDevice));
        zero_dev(b, 1, BYTES);
        RT(cudaDeviceSynchronize());
        printf("TRACE begin cuMemcpyPeerAsync driver A->B\n");
        fflush(stdout);
        DRV(cuMemcpyPeerAsync((CUdeviceptr)b, c1, (CUdeviceptr)a, c0, BYTES, NULL));
        RT(cudaDeviceSynchronize());
        if (!rt_matches(b, host, BYTES, scratch, "cuMemcpyPeerAsync driver A->B")) return 1;

        zero_dev(b, 1, BYTES);
        printf("TRACE begin cuMemcpyAsync driver A->B\n");
        fflush(stdout);
        DRV(cuMemcpyAsync((CUdeviceptr)b, (CUdeviceptr)a, BYTES, NULL));
        RT(cudaDeviceSynchronize());
        if (!rt_matches(b, host, BYTES, scratch, "cuMemcpyAsync driver A->B")) return 1;

        zero_dev(b, 1, BYTES);
        printf("TRACE begin cuMemcpy driver sync A->B\n");
        fflush(stdout);
        DRV(cuMemcpy((CUdeviceptr)b, (CUdeviceptr)a, BYTES));
        RT(cudaDeviceSynchronize());
        if (!rt_matches(b, host, BYTES, scratch, "cuMemcpy driver sync A->B")) return 1;

        printf("TRACE done: every form arrived whole (the layer's trace names the entries)\n");
        DRV(cuDevicePrimaryCtxRelease(d0));
        DRV(cuDevicePrimaryCtxRelease(d1));
    } else if (!strcmp(mode, "check")) {
        uint32_t seed = 0;
        int failed = 0;
        static const struct { const char *name; int form; int reverse; } forms[] = {
            { "cudaMemcpyPeerAsync A->B", 0, 0 },
            { "cudaMemcpyPeerAsync B->A", 0, 1 },
            { "cudaMemcpyPeer sync A->B", 1, 0 },
            { "cudaMemcpyPeer sync B->A", 1, 1 },
            { "cudaMemcpy sync A->B", 2, 0 },
            { "cudaMemcpy sync B->A", 2, 1 },
            { "cudaMemcpyAsync A->B on a stream", 3, 0 },
            { "cudaMemcpyAsync B->A on a stream", 3, 1 },
        };
        for (size_t f = 0; f < sizeof(forms) / sizeof(forms[0]); ++f) {
            // The source of the copy under test is filled with the pattern and its destination
            // zeroed, whatever the direction: the copy is the only thing that can carry the
            // pattern across.
            fill_host(host, BYTES, seed += 0x9e3779b9u);
            void *dst = forms[f].reverse ? a : b;
            const void *src = forms[f].reverse ? b : a;
            int dst_dev = forms[f].reverse ? 0 : 1;
            int src_dev = forms[f].reverse ? 1 : 0;
            RT(cudaSetDevice(src_dev));
            RT(cudaMemcpy((void *)src, host, BYTES, cudaMemcpyHostToDevice));
            zero_dev(dst, dst_dev, BYTES);
            RT(cudaSetDevice(src_dev));
            RT(cudaDeviceSynchronize());
            switch (forms[f].form) {
            case 0:
                RT(cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, BYTES, stream));
                RT(cudaStreamSynchronize(stream));
                break;
            case 1:
                RT(cudaMemcpyPeer(dst, dst_dev, src, src_dev, BYTES));
                break;
            case 2:
                RT(cudaMemcpy(dst, src, BYTES, cudaMemcpyDeviceToDevice));
                break;
            case 3:
                RT(cudaMemcpyAsync(dst, src, BYTES, cudaMemcpyDeviceToDevice, stream));
                RT(cudaStreamSynchronize(stream));
                break;
            }
            if (rt_matches(dst, host, BYTES, scratch, forms[f].name)) {
                printf("CHECK ok %s\n", forms[f].name);
            } else {
                printf("CHECK WRONG %s\n", forms[f].name);
                failed = 1;
            }
        }
        // The rate, for the record: a 100 MiB cudaMemcpyPeerAsync (two windows of the pool's
        // 64 MiB: the chunk loop's remainder path runs), each run verified after, best of 3.
        void *big_a, *big_b;
        RT(cudaSetDevice(0));
        RT(cudaMalloc(&big_a, BIG_BYTES));
        RT(cudaSetDevice(1));
        RT(cudaMalloc(&big_b, BIG_BYTES));
        uint32_t *big_host = malloc(BIG_BYTES);
        if (!big_host) return 1;
        fill_host(big_host, BIG_BYTES, 0x13579bdf);
        RT(cudaSetDevice(0));
        RT(cudaMemcpy(big_a, big_host, BIG_BYTES, cudaMemcpyHostToDevice));
        zero_dev(big_b, 1, BIG_BYTES);
        RT(cudaDeviceSynchronize());
        double best = 0;
        for (int run = 0; run < 3; ++run) {
            double t0 = seconds();
            RT(cudaMemcpyPeerAsync(big_b, 1, big_a, 0, BIG_BYTES, stream));
            RT(cudaStreamSynchronize(stream));
            double gbs = (double)BIG_BYTES / (seconds() - t0) / 1e9;
            if (gbs > best) best = gbs;
        }
        if (!rt_matches(big_b, big_host, BIG_BYTES, scratch, "100 MiB PeerAsync")) failed = 1;
        printf("RATE cudaMemcpyPeerAsync 100 MiB A->B: %.2f GB/s (best of 3)\n", best);
        RT(cudaFree(big_a));
        RT(cudaFree(big_b));
        free(big_host);
        printf(failed ? "xgpu-memcpy check: a form came back wrong\n"
                      : "xgpu-memcpy check: all %zu forms byte-exact\n",
               sizeof(forms) / sizeof(forms[0]));
        if (failed) return 1;
    } else {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }

    RT(cudaStreamDestroy(stream));
    RT(cudaFree(a));
    RT(cudaFree(b));
    free(host);
    free(scratch);
    return 0;
}
