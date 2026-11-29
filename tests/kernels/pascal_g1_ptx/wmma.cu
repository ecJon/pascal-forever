// A 16x16x16 half product with float accumulation on the tensor cores (d = a * b + c):
// wmma.load, wmma.mma, wmma.store
// (sm_70 and later; Pascal has no tensor cores, so no native sm_61 build of this one).
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;
extern "C" __global__ void k(unsigned* out) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c, d;
    half* A = (half*)(out + 512);
    half* B = (half*)(out + 640);
    for (int i = threadIdx.x; i < 256; i += 32) {
        A[i] = __int2half_rn((i * 7) % 13 - 6);
        B[i] = __int2half_rn((i * 5) % 11 - 5);
    }
    __syncthreads();
    wmma::load_matrix_sync(a, A, 16);
    wmma::load_matrix_sync(b, B, 16);
    wmma::fill_fragment(c, 1.0f);
    wmma::mma_sync(d, a, b, c);
    wmma::store_matrix_sync((float*)out, d, 16, wmma::mem_row_major);
}
