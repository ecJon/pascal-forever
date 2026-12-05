// Kernels with the instructions that came with the memory-consistency model of the PTX ISA
// (of sm_70 and later, as the CUB of the CUDA 13 wheels and the handshakes of real libraries
// carry them), for the lowering to a GPU the model does not cover (VF_DEVICE_SM=61, a GTX
// 1070) in one process on two GPUs (tests/gpu/pascal_dualgpu.sh). In one fat binary with
// machine code for sm_75 and sm_86 and the PTX for compute_75:
//
// relaxed_flags: each thread stores a pair of words with `st.relaxed.gpu.v2.u64`, waits with
//                `nanosleep`, reads the pair back with `ld.relaxed.gpu.v2.u64`, and writes
//                what it read: the even words are the tag 0xabc0000000000000 | (i*7+1), the
//                odd ones i*7+1.
// gated_add:     each thread adds 1 to its own cell with `atom.add.release.gpu.u32`, waits
//                with `nanosleep`, reads the cell with `ld.acquire.gpu.u32`, and writes
//                old + seen + i: the cell of one thread has no other writer, so the host's
//                values (i + 1) are exact on any GPU.
//
// Build (on the host, no GPU needed), compressed as `nvcc -compress-mode=size` compresses the
// entries of a CUDA 13 wheel's library:
//   toolkits/cuda-13.5.0/bin/nvcc -O2 -fatbin -compress-mode=size \
//       -gencode arch=compute_75,code=sm_75 \
//       -gencode arch=compute_75,code=compute_75 \
//       -gencode arch=compute_86,code=sm_86 \
//       -o k_memmodel.135.sm75-sm86.compressed.fatbin k_memmodel.cu
// (The checked-in fatbin of that name is this file compiled by that command with the CUDA 13.5.0
// toolkit of this tree; nothing of NVIDIA's is in it but its compiler's output of this text.)
#include <cstdio>

#define THREADS 64

extern "C" __global__ void relaxed_flags(unsigned long long *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long *cell = out + 2 * i;
    unsigned long long value = (unsigned long long)(unsigned)(i * 7 + 1);
    unsigned long long tag = 0xabc0000000000000ull | value;
    asm volatile("st.relaxed.gpu.v2.u64 [%0], {%1, %2};\n" ::"l"(cell), "l"(tag), "l"(value) : "memory");
    asm volatile("nanosleep.u32 %0;" ::"r"(32u));
    unsigned long long read_tag = 0, read_value = 0;
    asm volatile("ld.relaxed.gpu.v2.u64 {%0, %1}, [%2];\n"
                 : "=l"(read_tag), "=l"(read_value)
                 : "l"(cell)
                 : "memory");
    out[2 * THREADS + 2 * i] = read_tag;
    out[2 * THREADS + 2 * i + 1] = read_value;
}

extern "C" __global__ void gated_add(unsigned *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned *cell = out + i;
    unsigned old = 0, seen = 0;
    asm volatile("atom.add.release.gpu.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(cell), "r"(1u) : "memory");
    asm volatile("nanosleep.u32 %0;" ::"r"(16u));
    asm volatile("ld.acquire.gpu.u32 %0, [%1];\n" : "=r"(seen) : "l"(cell) : "memory");
    out[2 * THREADS + i] = old + seen + (unsigned)i;
}
