extern "C" __global__ void wide_imm(const int* x, long long* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (long long)x[i] * 3680671129LL;
}
