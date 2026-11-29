// __syncwarp, __ballot_sync, __any_sync, __all_sync, __activemask: bar.warp.sync, vote.sync.ballot / any / all.
extern "C" __global__ void k(unsigned* out) {
    int lane = threadIdx.x & 31;
    unsigned full = 0xffffffffu;
    __syncwarp(full);
    unsigned ballot = __ballot_sync(full, (lane & 1) == 0);
    int any = __any_sync(full, lane == 5);
    int all = __all_sync(full, lane != 5);
    unsigned active = __activemask();
    out[lane] = ballot;
    out[32 + lane] = (unsigned)any;
    out[64 + lane] = (unsigned)all;
    out[96 + lane] = active;
}
