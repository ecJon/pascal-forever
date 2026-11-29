// Division, reciprocal square root and reciprocal of a half as the PTX instructions themselves
// (div.rn.f16, rsqrt.approx.f16, rcp.approx.f16: sm_75 and later; no header of nvcc makes them for
// compute_75 from __hdiv and hrsqrt), for a run through vf on a GTX 1070. One block of 32 threads;
// out[lane] = |a| / |b|, out[32 + lane] = rsqrt(|a|), out[64 + lane] = rcp(|b|), out[96 + lane] = |a|,
// out[128 + lane] = |b|.
#include <cuda_fp16.h>
extern "C" __global__ void k(unsigned* out) {
    int lane = threadIdx.x & 31;
    __half a = __habs(__int2half_rn(lane * 37 - 500));
    __half b = __habs(__int2half_rn((lane & 7) - 3));
    unsigned short na = __half_as_ushort(a), nb = __half_as_ushort(b == __ushort_as_half(0) ? __int2half_rn(4) : b);
    unsigned short rd, rr, rp;
    asm("div.rn.f16 %0, %1, %2;" : "=h"(rd) : "h"(na), "h"(nb));
    asm("rsqrt.approx.f16 %0, %1;" : "=h"(rr) : "h"(na));
    asm("rcp.approx.f16 %0, %1;" : "=h"(rp) : "h"(nb));
    out[lane] = rd;
    out[32 + lane] = rr;
    out[64 + lane] = rp;
    out[96 + lane] = na;
    out[128 + lane] = nb;
}
