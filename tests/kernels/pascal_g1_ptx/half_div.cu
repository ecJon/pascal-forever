// Division and reciprocal square root of a half: __hdiv (div.rn.f16 on sm_80, the header's float division
// before), hrsqrt (rsqrt.approx.f16 on sm_75, a float rsqrt before), hrcp (rcp.approx.f16).
#include <cuda_fp16.h>
extern "C" __global__ void k(unsigned* out) {
    int lane = threadIdx.x & 31;
    __half a = __int2half_rn(lane * 37 - 500);
    __half b = __int2half_rn((lane & 7) - 3);               // 0 for two lanes
    __half specials[6] = {__ushort_as_half(0x0000), __ushort_as_half(0x8000), __ushort_as_half(0x7bff), __ushort_as_half(0x0001),
                          __ushort_as_half(0x7c00), __ushort_as_half(0xfc00)};
    unsigned* o = out + lane * 10;
    o[0] = __half_as_ushort(__hdiv(a, b));
    o[1] = __half_as_ushort(__hdiv(specials[lane % 6], b));
    o[2] = __half_as_ushort(hrsqrt(__habs(a)));
    o[3] = __half_as_ushort(hrsqrt(specials[lane % 6]));
    o[4] = __half_as_ushort(hrcp(b));
    o[5] = __half_as_ushort(hrcp(specials[(lane + 1) % 6]));
    o[6] = __half_as_ushort(a);
    o[7] = __half_as_ushort(b);
    o[8] = __half_as_ushort(specials[lane % 6]);
    o[9] = __half_as_ushort(__habs(a));
}
