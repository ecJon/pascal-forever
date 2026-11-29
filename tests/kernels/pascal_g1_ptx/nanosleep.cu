// __nanosleep: nanosleep.u32 (sm_70 and later have it; Pascal has not).
extern "C" __global__ void k(unsigned* out) {
    __nanosleep(1000);
    out[threadIdx.x] = threadIdx.x + 100u;
}
