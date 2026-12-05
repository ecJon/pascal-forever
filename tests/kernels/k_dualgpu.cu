// Kernels of one process on two GPUs, for the routing of kernel lookups by device
// (tests/gpu/pascal_dualgpu.sh). In one fat binary with machine code for sm_75 and sm_86 and the
// PTX for compute_75, as a CUDA 13 wheel's library has it. The layer adapts such a library once
// for the whole process, for the GPU it targets (here a GTX 1070, sm_61); the other GPU (an RTX
// 3060, sm_86) must be given its own code, which the image has and the library keeps
// (`vf_adapt::Policy::keep_sources`).
//
// scale_all:  the same integer computation in the code of every architecture; a run is compared
//             with the host's exact values on both GPUs.
// later_only: computes for sm_80 and later; for earlier GPUs its entry is the stub that prints a
//             diagnostic and then traps, as a toolchain emits a kernel whose instructions the
//             other code of the image does not serve (a bf16 matrix product in PyTorch's library,
//             say). On the GPU the layer targets its launch is refused (218, "its body prints a
//             diagnostic and then traps"); on the later card its own sm_86 code runs.
// later_trap: the same, with a trap and nothing else below sm_80 (the stub of k_nocode.cu).
//
// Build (on the host, no GPU needed):
//   toolkits/cuda-13.5.0/bin/nvcc -O2 -fatbin \
//       -gencode arch=compute_75,code=sm_75 \
//       -gencode arch=compute_75,code=compute_75 \
//       -gencode arch=compute_86,code=sm_86 \
//       -o k_dualgpu.135.sm75-sm86.fatbin k_dualgpu.cu
// (The checked-in k_dualgpu.135.sm75-sm86.fatbin is this file compiled by that command with the
// CUDA 13.5.0 toolkit of this tree; nothing of NVIDIA's is in it but its compiler's output of
// this text.)
#include <cstdio>

extern "C" __global__ void scale_all(int *out, int n, int a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i * 3 + a;
}

extern "C" __global__ void later_only(int *out, int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    out[threadIdx.x] = v * 7 + 1;
#else
    printf("FATAL: kernel `later_only` was built for sm80 and later, but was built for sm%d\n",
           __CUDA_ARCH__ / 10);
    __trap();
#endif
}

extern "C" __global__ void later_trap(int *out, int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    out[threadIdx.x] = v * 9 - 2;
#else
    (void)out;
    (void)v;
    __trap();
#endif
}
