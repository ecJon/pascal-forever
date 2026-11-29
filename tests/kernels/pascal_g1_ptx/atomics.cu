// atomicAdd on float, double and unsigned long long; atomicCAS on unsigned long long in a loop:
// atom.global.add.f32, atom.global.add.f64, atom.global.add.u64, atom.global.cas.b64.
extern "C" __global__ void k(unsigned* out) {
    atomicAdd((float*)out, 0.5f);
    atomicAdd((double*)(out + 2), 0.25);
    atomicAdd((unsigned long long*)(out + 4), 1ull);
    unsigned long long* p = (unsigned long long*)(out + 6);
    unsigned long long old = *p, assumed;
    do {
        assumed = old;
        old = atomicCAS(p, assumed, assumed + 1ull);
    } while (old != assumed);
    out[8 + threadIdx.x] = (unsigned)atomicAdd((unsigned*)(out + 64), 3u);
}
