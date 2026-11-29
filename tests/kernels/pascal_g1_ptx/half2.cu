// Half2 arithmetic: __hmul2, __hfma2, __hadd2, __hsub2, __hmax2, h2exp: mul.f16x2, fma.rn.f16x2, add.f16x2,
// sub.f16x2, max.f16x2 (or what the header makes of them for the target), ex2.approx.f16x2.
#include <cuda_fp16.h>
extern "C" __global__ void k(unsigned* out) {
    int lane = threadIdx.x & 31;
    __half2 a = __halves2half2(__int2half_rz(lane - 16), __uint2half_rn(60000u + 16u * (unsigned)lane));
    __half2 b = __halves2half2(__int2half_rz(3 - (lane & 7)), __int2half_rn((lane & 1) ? 0 : -4));
    __half inf = __ushort_as_half(0x7c00), nan = __ushort_as_half(0x7e01), denorm = __ushort_as_half(0x0001);
    __half2 c = __halves2half2(inf, nan), d = __halves2half2(__hneg(inf), denorm);
    __half2 add = __halves2half2(__float2half_rn(0.5f), __float2half_rn(-1.5f));
    unsigned* o = out + lane * 12;
    __half2 t;
    t = __hmul2(a, b); o[0] = *(unsigned*)&t;
    t = __hfma2(a, b, add); o[1] = *(unsigned*)&t;
    t = __hadd2(a, b); o[2] = *(unsigned*)&t;
    t = __hsub2(a, b); o[3] = *(unsigned*)&t;
    t = __hmax2(a, b); o[4] = *(unsigned*)&t;
    t = h2exp(a); o[5] = *(unsigned*)&t;
    t = __hmul2(c, a); o[6] = *(unsigned*)&t;     // infinities and a NaN times ordinary values and a zero
    t = __hmul2(d, a); o[7] = *(unsigned*)&t;     // -inf and a denormal
    t = __hmax2(c, a); o[8] = *(unsigned*)&t;     // max with a NaN
    t = __hfma2(c, d, b); o[9] = *(unsigned*)&t;  // inf * denormal + b: NaNs
    t = __hadd2(d, c); o[10] = *(unsigned*)&t;
    t = h2exp(d); o[11] = *(unsigned*)&t;
}
