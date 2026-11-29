// __shfl_sync with a source lane, __shfl_xor_sync, __shfl_up_sync, __shfl_down_sync:
// shfl.sync.idx, shfl.sync.bfly, shfl.sync.up, shfl.sync.down.
extern "C" __global__ void k(unsigned* out) {
    int lane = threadIdx.x & 31;
    unsigned v = (unsigned)lane * 3u + 1u;
    out[lane] = __shfl_sync(0xffffffffu, v, (lane + 5) & 31);
    out[32 + lane] = __shfl_xor_sync(0xffffffffu, v, 8);
    out[64 + lane] = __shfl_up_sync(0xffffffffu, v, 4);
    out[96 + lane] = __shfl_down_sync(0xffffffffu, v, 4);
}
