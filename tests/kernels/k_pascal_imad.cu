// The 32-bit IMADs with register and uniform-register sources, and the integer compare with
// an immediate, for the sm_61 target's tests: forms whose sm_61 rule word is the IMAD class
// (opcode 0x5a) - the k_basic corpora carry no real product of (their every imad__RRR_RRR is
// the copy) - and the immediate compare, of which the corpora carry only multiples of four
// (the blk54 round: the lowering's base word carried its anchor's 4, so `imm | 4` was what
// every one of them compared with). The GP104 delivers the result of the IMAD word to a
// fixed-latency reader in only half the launches (the blk54 round's probe,
// reference/DECISIONS-413.md), so the layer lowers the products to the XMAD chain.
// Built for sm_75 with the CUDA 12.9 nvcc (the cubin beside this source) and for sm_61 (the
// native reference, ANCHORS/pascal_imad61.cubin):
//   source scripts/nvcc-host.sh
//   nvcc_host toolkits/cuda-12.9.2/bin/nvcc -arch=sm_75 -cubin -Wno-deprecated-gpu-targets \
//       -isystem <a directory holding a local stand-in for the nv/target header the toolkit \
//       lacks> -o k_pascal_imad.129.sm75.cubin k_pascal_imad.cu
//   python3 -I reference/anchor61.py build pascal_imad k_pascal_imad.cu
// Every thread writes words of its own only (regions of 256).
extern "C" __global__ void imad_regs(const unsigned* x, unsigned* y, unsigned u) {
    unsigned t = threadIdx.x;
    unsigned a = x[t], b = x[t + 256], c = x[t + 512];
    unsigned v = u >> 1;                // a uniform register
    y[t] = a * b + c;                   // imad__RRR_RRR
    y[t + 256] = a * v + c;             // imad__RUR_RUR: the second factor uniform
    y[t + 512] = a * b + v;             // imad__RRU_RRU: the addend uniform
}
extern "C" __global__ void imad_acc(const unsigned* x, unsigned* y) {
    unsigned t = threadIdx.x;
    unsigned a = x[t];
    a = a * (t + 3u) + x[t + 256];      // the product into its first factor's register
    a = a * (t + 5u) + x[t + 512];
    y[t] = a;
}
extern "C" __global__ void imad_guarded(const unsigned* x, unsigned* y) {
    unsigned t = threadIdx.x;
    unsigned a = x[t];
    if (t & 1) a = a * (t + 3u) + x[t + 256];
    y[t] = a;
}
extern "C" __global__ void imad_cmp(const unsigned* x, unsigned* y) {
    unsigned t = threadIdx.x;
    int a = (int)(x[t] & 63u) - 32;    // -32..31
    int b = (int)x[t + 256];
    y[t] = a == 1 ? b : 0;             // ISETP.NE.AND P, PT, R, 0x1, PT
    y[t + 256] = a < 8 ? b : 0;        // 0x8
    y[t + 512] = a == 32 ? b : 0;      // 0x20
    y[t + 768] = a < -5 ? b : 0;       // -5: beyond the immediate's 19 bits
    y[t + 1024] = a == -1 ? b : 0;     // -1
}
