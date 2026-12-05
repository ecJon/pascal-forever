// The stub that prints and traps, and the kernels it can be told apart from, for the refusal of
// stubs (vf_sass::effects::entry_stubs, vf_ptx::stubs). A toolchain that builds a kernel for
// architectures its instructions do not serve emits it for them as a diagnostic print (a call to
// the driver's vprintf) followed by __trap(): launched, it prints and then ends the context, so
// the layer must refuse its launch as it refuses a launch of a body that only traps. What nvcc
// 13.5 makes of `print_trap` for sm_75, between the entry and the trap, is the argument setup of
// the call (IMAD.MOV/MOV/IADD3/LDC, STL of the thread's own stack), CALL.ABS.NOINC relocated to
// the undefined vprintf, then BPT.TRAP 0x1 without a guard, then the branch to itself that ptxas
// puts after a trap.
//
// print_trap:      prints a diagnostic and traps (the stub this is about).
// print_ret:       prints and comes back: code, not a stub (a print with a return after it may be
//                  meant to run).
// store_then_trap: writes one int, then traps: code (the store happens before the trap).
// guarded_trap:    traps only when v is not zero, then writes 7: code.
// trap_only:       a trap and nothing else (the stub of k_nocode.cu, here beside its kind).
// empty:           does nothing (a legitimate empty kernel: launched, it is not refused).
//
// Build (on the host, no GPU needed):
//   toolkits/cuda-13.5.0/bin/nvcc -O2 -cubin -arch=sm_75 -o k_printtrap.135.sm75.cubin k_printtrap.cu
//   toolkits/cuda-13.5.0/bin/nvcc -O2 -arch=compute_75 -ptx -o k_printtrap.135.sm75.ptx k_printtrap.cu
// (The PTX is what the PTX route of the layer classifies from: tests/gpu/pascal_printtrap.sh runs
// it on the GPU through the retargeting.)
#include <cstdio>

extern "C" __global__ void print_trap(int *out) {
    printf("FATAL: kernel `print_trap` was built for sm%d, which its code does not serve\n", __CUDA_ARCH__ / 10);
    __trap();
}

extern "C" __global__ void print_ret() {
    // (No parameter of its own: a kernel whose PTX declares a parameter that its body never reads
    // does not launch on sm_61 — CUDA_ERROR_INVALID_VALUE at the launch with NVIDIA's own driver
    // 580.196.11, whether the layer retargets the PTX or not — and the PTX cases launch their
    // kernels without arguments.)
    printf("note: print_ret was built for an architecture its image does not serve\n");
}

extern "C" __global__ void store_then_trap(int *out) {
    out[threadIdx.x] = 1;
    __trap();
}

extern "C" __global__ void guarded_trap(int *out, int v) {
    if (v) __trap();
    out[threadIdx.x] = 7;
}

extern "C" __global__ void trap_only(int *out) {
    (void)out;
    __trap();
}

extern "C" __global__ void empty() {}
