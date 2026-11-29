// printf from a kernel: the vprintf call and its buffer (call to vprintf, .global .b8 fmt).
extern "C" __global__ void k(unsigned* out) {
    if (threadIdx.x < 2) printf("hello from lane %d, half of one is %f\n", (int)threadIdx.x, 0.5f);
    out[threadIdx.x] = threadIdx.x + 1u;
}
