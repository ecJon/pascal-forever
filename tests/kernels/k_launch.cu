// Launch-metadata fixtures: a plain kernel and one with `__launch_bounds__`, whose cubins carry
// what the lift reads of the launch contract: EIATTR_REGCOUNT of every kernel, and EIATTR_MAX_THREADS
// (the `.maxntid` dimensions) of the bounded one. The `.reqntid` form lives in k_reqntid.ptx, which
// no CUDA C compiler writes (Triton's PTX does).
extern "C" __global__ void plain_pair(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * x[i] + y[i];
}
extern "C" __global__ void __launch_bounds__(256) bounds256(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaf(x[i], 2.0f, y[i]);
}
