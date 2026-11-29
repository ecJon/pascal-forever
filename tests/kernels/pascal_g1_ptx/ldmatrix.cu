// ldmatrix of one 8x8 matrix of halves from shared memory, in inline assembly (sm_75 and later; no
// native sm_61 build of this one).
extern "C" __global__ void k(unsigned* out) {
    __shared__ __align__(16) unsigned short s[64];
    for (int i = threadIdx.x; i < 64; i += 32) s[i] = (unsigned short)(i * 3 + 1);
    __syncthreads();
    unsigned r0;
    unsigned address = (unsigned)__cvta_generic_to_shared(&s[(threadIdx.x & 7) * 8]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(r0) : "r"(address));
    out[threadIdx.x] = r0;
}
