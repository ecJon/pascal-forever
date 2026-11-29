// A call ptxas does not inline (__noinline__): call / ret / param and return registers, a stack frame.
__device__ __noinline__ int f(int x) {
    int s = 0;
    for (int i = 0; i < 3; i++) s = s * 7 + x + i;
    return s;
}
__device__ __noinline__ void g(int a, int b, int c, int d, int e, int* r) { *r = a + 2 * b + 3 * c + 4 * d + 5 * e; }
extern "C" __global__ void k(unsigned* out) {
    int t = (int)threadIdx.x;
    out[t] = (unsigned)f(t);
    g(t, t + 1, t + 2, t + 3, t + 4, (int*)&out[32 + t]);
    out[64 + t] = (unsigned)f(f(t) - t);
}
