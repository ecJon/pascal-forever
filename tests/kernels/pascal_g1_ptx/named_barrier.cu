// A named barrier in inline assembly: bar.sync 1, 32 (beside __syncthreads, bar.sync 0).
extern "C" __global__ void k(unsigned* out) {
    __syncthreads();
    asm volatile("bar.sync 1, 32;" ::: "memory");
    out[threadIdx.x] = threadIdx.x + 7u;
}
