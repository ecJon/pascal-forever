// __dp4a, __dp2a_lo, __dp2a_hi, signed and unsigned: dp4a.s32.s32, dp4a.u32.u32, dp2a.lo.s32.s32, dp2a.hi.s32.s32.
extern "C" __global__ void k(unsigned* out) {
    int lane = threadIdx.x & 31;
    int a = (int)(0x010203u << (lane & 7)) | (int)0x80000080u;      // a negative byte among them
    int b = (int)(0x7f00ff00u >> ((lane & 3) * 4)) + lane;
    out[lane] = (unsigned)__dp4a(a, b, -5);
    out[32 + lane] = __dp4a((unsigned)a, (unsigned)b, 7u);
    out[64 + lane] = (unsigned)__dp2a_lo(a, b, 3);
    out[96 + lane] = (unsigned)__dp2a_hi(a, b, 3);
    out[128 + lane] = __dp2a_lo((unsigned)a, (unsigned)b, 9u);
    out[160 + lane] = __dp2a_hi((unsigned)a, (unsigned)b, 0u);
}
