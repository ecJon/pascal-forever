// Kernels of one process on two GPUs with a tensor-core product, for the routing of kernel lookups
// by device (tests/gpu/pascal_dualgpu.sh) and for the adaptation of compressed fat binaries
// (nvcc -compress-mode=size, as llama.cpp and the CUDA 13 wheels ship). In one fat binary with
// machine code for sm_75 and sm_86 and the PTX for compute_75:
//
// scale_all:   the same integer computation in the code of every architecture; a run is compared
//              with the host's exact values on both GPUs.
// tc_product:  one fp16 tensor-core product (`mma.sync.aligned.m16n8k8`, in inline assembly, so
//              the compute_75 PTX holds the instruction). Every thread computes 16.0f in each of
//              its four accumulators (A = 1.0, B = 2.0, k = 8), exactly, on the GPU whose hardware
//              has the instruction; the Pascal GPU has no tensor cores, and the layer refuses the
//              kernel there instead of giving the driver PTX it cannot compile.
//
// Build (on the host, no GPU needed), compressed as `nvcc -compress-mode=size` compresses the
// entries of a CUDA 13 wheel's library:
//   toolkits/cuda-13.5.0/bin/nvcc -O2 -fatbin -compress-mode=size \
//       -gencode arch=compute_75,code=sm_75 \
//       -gencode arch=compute_75,code=compute_75 \
//       -gencode arch=compute_86,code=sm_86 \
//       -o k_tc_dualgpu.135.sm75-sm86.compressed.fatbin k_tc_dualgpu.cu
// (The checked-in fatbin of that name is this file compiled by that command with the CUDA 13.5.0
// toolkit of this tree; nothing of NVIDIA's is in it but its compiler's output of this text.)
//
// The same source also builds the bare sm_80 cubin that test_cubin80.c loads as a library whose
// image is machine code alone (what CUDA 12.9's cuBLAS loads for a bf16 kernel family):
//   toolkits/cuda-13.5.0/bin/nvcc -O2 -arch=sm_80 -cubin \
//       -o k_tc80.135.sm80.cubin k_tc_dualgpu.cu
#include <cstdio>

extern "C" __global__ void scale_all(int *out, int n, int a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i * 3 + a;
}

extern "C" __global__ void tc_product(float *out) {
    // A fragment of four 1.0 halves (two registers of two), B of two 2.0 halves, C of zero.
    unsigned a0 = 0x3c003c00u, a1 = 0x3c003c00u, b0 = 0x40004000u;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(b0));
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    out[i + 0] = d0;
    out[i + 1] = d1;
    out[i + 2] = d2;
    out[i + 3] = d3;
}
