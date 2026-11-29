// __match_any_sync, __match_all_sync: match.any.sync, match.all.sync.
extern "C" __global__ void k(unsigned* out) {
    int lane = threadIdx.x & 31;
    unsigned full = 0xffffffffu;
    unsigned any3 = __match_any_sync(full, lane % 3);
    int pred;
    unsigned all7 = __match_all_sync(full, 7, &pred);
    int pred_none;
    unsigned none = __match_all_sync(full, lane, &pred_none);  // 32 different values: nothing matches
    out[lane] = any3;
    out[32 + lane] = all7;
    out[64 + lane] = (unsigned)pred;
    out[96 + lane] = none;
    out[128 + lane] = (unsigned)pred_none;
}
