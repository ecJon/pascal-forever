/* int8_slice.h — shared, host-and-device source of truth for the adaptive int8-slice GEMM's
 * predicate/split/rounding core (docs/pascal-int8-gemm-design.md §3, pinned by stage 0,
 * tests/gpu/forward/int8_stage0.cu). Included by BOTH the GPU harness (the stage-1 optimized
 * kernels call these functions on the device) and the host unit tests
 * (tests/forward/int8_stage1/host_test.c) — one implementation, so what the host test pins is
 * bit for bit what the device kernels run.
 *
 * Contents (each pinned by a host test that can fail):
 *   * half-precision bit helpers: f64/nu2/finite/iszero/sig for fp16 and bf16, and the fp64
 *     round-to-nearest-even converters rne_f16/rne_bf16 (the one rounding of the pinned
 *     epilogue, §3.4);
 *   * i8_split_b: the convention-B digit split, q0 = ((n+128) mod 256) - 128 in [-128,127],
 *     q1 = (n-q0)/256 in [-127,127]. Valid iff |n| <= I8_SPLIT_MAX = 32639 (n = ±32640 needs
 *     q1 = ±128, outside int8; the design doc's "every |n| <= 32640" is loose by that one
 *     value — stage 0 pinned 32639 and the service window 32511 sits below both);
 *   * i8_digits_f16/_bf16: digits of one element straight from its bit pattern, integer
 *     arithmetic only (no fp64 on this path): n = M*2^(e-L) by shifts, divisibility and
 *     window checked, then i8_split_b;
 *   * i8_acc/_f16/_bf16/_finish: the one-pass row statistic (amax, L, finite) of §3.2 — amax
 *     tracked as the max magnitude BIT pattern (integer order of (b & 0x7fff) equals value
 *     order), L = min nu2 over nonzero elements, all-zero rows pinned to L = 0;
 *   * i8_window_ok: the §3.2 window predicate 2^L >= amax/W (all-zero rows pass);
 *   * i8_rne_f16_int/_bf16_int (+ _scaled wrappers): round s*a*2^f to the dtype with pure
 *     integer arithmetic — the fast epilogue's rounding, pinned bit for bit against the fp64
 *     rne_f16/rne_bf16 over adversarial (a, f) grids by the host tests and, end to end,
 *     against the naive fp64 combine on the GPU (stage-1 "optimized == naive" claim).
 *   * the rounding-quantization core of the bounded-error amendment (design doc §2 amendment,
 *     user-approved 2026-12-04; §3.7): i8_rq_scale_* chooses the rounding scale s = 2^Lp that
 *     fills the window (Lp = ceil(log2(amax/W)), the pinned formula), i8_rq_digits_* gives
 *     n = RNE(x/s) per element plus the EXACT residual |x - s*n| = resmant * 2^resexp in pure
 *     integer arithmetic (the measured per-row/col actual error r = max residual the amendment's
 *     decision and accounting run on), and i8_rq_reskey packs a residual into an
 *     order-preserving 64-bit key for integer max-reduction. |n| <= W by construction of Lp,
 *     so the window can never refuse in this mode; only non-finite patterns refuse (the
 *     amendment keeps inf/nan as a refusal of the call).
 *
 * Fail-first controls (compile-time, test builds only — never defined for the GPU harness):
 * each INT8_CTRL_* corrupts exactly one function above, and the host test must then fail at
 * the check that function feeds (tests/forward/int8_stage1.sh builds one binary per control).
 */
#ifndef INT8_SLICE_H
#define INT8_SLICE_H

#include <stdint.h>
#include <math.h>

#ifdef __CUDACC__
#define I8HD static __host__ __device__ inline
#else
#define I8HD static inline
#endif

/* §3.2 windows and the split domain */
#define I8_W_SEG1 127       /* one segment: int8 symmetric range, no -128 */
#define I8_W_SEG2 32511     /* two segments: 2^15 - 2^8 - 1, the design constant */
#define I8_SPLIT_MAX 32639  /* |n| <= 32639 splits into two int8 digits (convention B) */

/* brute-force scan ranges for L (host tests; same bounds the stage-0 harness uses) */
#define I8_F16_SCAN_MIN (-30)
#define I8_F16_SCAN_MAX 16
#define I8_BF16_SCAN_MIN (-136)
#define I8_BF16_SCAN_MAX 128

/* ------------------------------ bit utilities ------------------------------ */

I8HD int ctz32(unsigned x) {
#ifdef __CUDA_ARCH__
    return __ffs((int)x) - 1;
#else
    return __builtin_ctz(x);
#endif
}
I8HD int i8_clz32(unsigned x) {
#ifdef __CUDA_ARCH__
    return __clz((int)x);
#else
    return x ? __builtin_clz(x) : 32;
#endif
}

I8HD int i8_clz64(unsigned long long x) {
#ifdef __CUDA_ARCH__
    return __clzll((long long)x);
#else
    return x ? __builtin_clzll(x) : 64;
#endif
}

typedef union DblU {
    double d;
    unsigned long long u;
} DblU;
I8HD int d_isnan(double v) {
    DblU c;
    c.d = v;
    return (int)(((c.u & 0x7ff0000000000000ull) == 0x7ff0000000000000ull) &&
                 ((c.u & 0x000fffffffffffffull) != 0));
}
I8HD int d_isinf(double v) {
    DblU c;
    c.d = v;
    return (int)((c.u & 0x7fffffffffffffffull) == 0x7ff0000000000000ull);
}
I8HD int d_signbit(double v) {
    DblU c;
    c.d = v;
    return (int)(c.u >> 63);
}

/* ------------------------------ fp64 -> half converters (the pinned one rounding) ------ */

/* Round-to-nearest-even, double -> fp16 bits (overflow to inf, subnormals exact). */
I8HD unsigned rne_f16(double v) {
    int s = d_signbit(v);
    if (d_isnan(v)) return (unsigned)((s << 15) | 0x7e00u);
    if (d_isinf(v)) return (unsigned)((s << 15) | 0x7c00u);
    double a = fabs(v);
    if (a == 0.0) return (unsigned)(s << 15);
    int e = 0;
    frexp(a, &e); /* a = m*2^e, m in [0.5, 1) */
    int g = e - 11;
    if (g < -24) g = -24;
    double x = ldexp(a, -g); /* exact: a * 2^-g */
    double f = floor(x);
    double r = x - f;
    unsigned long long n = (unsigned long long)f;
    if (r > 0.5 || (r == 0.5 && (n & 1ull))) n += 1;
    if (g == e - 11) { /* normal track: n in [1024, 2047], carry 2048 */
        if (n >= 2048ull) {
            e += 1;
            g += 1;
            n = 1024ull;
        }
        int biased = e + 14;
        if (biased > 30) return (unsigned)((s << 15) | 0x7c00u); /* overflow */
        return (unsigned)((s << 15) | ((unsigned)biased << 10) | (unsigned)(n - 1024ull));
    }
    /* subnormal track (g == -24): n in [0, 1024] */
    if (n == 0ull) return (unsigned)(s << 15);
    if (n >= 1024ull) return (unsigned)((s << 15) | (1u << 10)); /* rounds up to 2^-14 */
    return (unsigned)((s << 15) | (unsigned)n);
}

/* Round-to-nearest-even, double -> bf16 bits. */
I8HD unsigned rne_bf16(double v) {
    int s = d_signbit(v);
    if (d_isnan(v)) return (unsigned)((s << 15) | 0x7fc0u);
    if (d_isinf(v)) return (unsigned)((s << 15) | 0x7f80u);
    double a = fabs(v);
    if (a == 0.0) return (unsigned)(s << 15);
    int e = 0;
    frexp(a, &e);
    int g = e - 8;
    if (g < -133) g = -133;
    double x = ldexp(a, -g);
    double f = floor(x);
    double r = x - f;
    unsigned long long n = (unsigned long long)f;
    if (r > 0.5 || (r == 0.5 && (n & 1ull))) n += 1;
    if (g == e - 8) { /* normal track: n in [128, 255], carry 256 */
        if (n >= 256ull) {
            e += 1;
            g += 1;
            n = 128ull;
        }
        int biased = e + 126;
        if (biased > 254) return (unsigned)((s << 15) | 0x7f80u); /* overflow */
        return (unsigned)((s << 15) | ((unsigned)biased << 7) | (unsigned)(n - 128ull));
    }
    if (n == 0ull) return (unsigned)(s << 15);
    if (n >= 128ull) return (unsigned)((s << 15) | (1u << 7)); /* rounds up to min normal 2^-126 */
    return (unsigned)((s << 15) | (unsigned)n);
}

/* ------------------------------ half-precision bit helpers ------------------------------ */

I8HD double f64_f16(unsigned b) {
    unsigned s = b >> 15, e = (b >> 10) & 0x1fu, m = b & 0x3ffu;
    double v = (e == 0) ? ldexp((double)m, -24) : ldexp((double)(1024u + m), (int)e - 25);
    return s ? -v : v;
}
/* nu2: 2-adic valuation of the value; caller guarantees nonzero and finite */
I8HD int nu2_f16(unsigned b) {
    unsigned e = (b >> 10) & 0x1fu, m = b & 0x3ffu;
    unsigned mm = e ? (1024u | m) : m;
    int tz = ctz32(mm);
    int v = e ? tz + (int)e - 25 : tz - 24;
#if defined(INT8_CTRL_L_LOW)
    v -= 1; /* control: the statistic comes out one octave low */
#endif
    return v;
}
I8HD int finite_f16(unsigned b) { return (int)((b & 0x7c00u) != 0x7c00u); }
I8HD int iszero_f16(unsigned b) { return (int)((b & 0x7fffu) == 0); }
I8HD long long sig_f16(unsigned b) {
    unsigned e = (b >> 10) & 0x1fu, m = b & 0x3ffu;
    return e ? (long long)(1024u + m) : (long long)m;
}

I8HD double f64_bf16(unsigned b) {
    unsigned s = b >> 15, e = (b >> 7) & 0xffu, m = b & 0x7fu;
    double v = (e == 0) ? ldexp((double)m, -133) : ldexp((double)(128u + m), (int)e - 134);
    return s ? -v : v;
}
I8HD int nu2_bf16(unsigned b) {
    unsigned e = (b >> 7) & 0xffu, m = b & 0x7fu;
    unsigned mm = e ? (128u | m) : m;
    int tz = ctz32(mm);
    int v = e ? tz + (int)e - 134 : tz - 133;
#if defined(INT8_CTRL_BF16_SUBEXP)
    if (!e) v = tz - 126; /* control: subnormals get the normal exponent grid */
#endif
#if defined(INT8_CTRL_L_LOW)
    v -= 1; /* control: the statistic comes out one octave low */
#endif
    return v;
}
I8HD int finite_bf16(unsigned b) { return (int)((b & 0x7f80u) != 0x7f80u); }
I8HD int iszero_bf16(unsigned b) { return (int)((b & 0x7fffu) == 0); }
I8HD long long sig_bf16(unsigned b) {
    unsigned e = (b >> 7) & 0xffu, m = b & 0x7fu;
    return e ? (long long)(128u + m) : (long long)m;
}

/* ------------------------------ convention-B split ------------------------------ */

/* q0 = ((n + 128) mod 256) - 128 in [-128,127], q1 = (n - q0)/256 in [-127,127].
 * Returns 0 iff the split is valid. The validity domain is [-32640, 32639], asymmetric:
 * every |n| <= I8_SPLIT_MAX (32639) splits (the stage-0 header's conservative symmetric
 * bound), and additionally n = -32640 = -128 + 256*(-127) splits with the q0 = -128 digit;
 * n = +32640 would need q1 = +128 and is refused (as stage-0's k_quant refuses it). */
I8HD int i8_split_b(long long n, int* q0, int* q1) {
    long long t = n + 128;
    long long q1v = t >> 8;        /* arithmetic shift: floor for negative t too */
    long long q0v = n - 256 * q1v; /* in [-128, 127] by construction */
    int bad = (q0v < -128 || q0v > 127 || q1v < -127 || q1v > 127);
#if defined(INT8_CTRL_SPLIT_Q0)
    if (!bad) {
        q0v += 1; /* control: the low digit comes out one off */
        if (q0v > 127) q0v = -128;
    }
#endif
    *q0 = (int)q0v;
    *q1 = (int)q1v;
    return bad ? 1 : 0;
}

/* ------------------------------ digits from bits (integer path, no fp64) ------------------ */

/* Digits of one element straight from its bit pattern, given the row scale 2^L and window W.
 * Returns 0 ok (q0, q1 set; a zero element gives q0 = q1 = 0), nonzero on any violation
 * (non-finite bit pattern, value not an integer multiple of 2^-L, |n| > W, digits out of
 * int8). Exact integer arithmetic: n = M * 2^(e-L) by shifts; the divisibility check plays
 * the role of the fp64 path's "(double)ni != n" test. */
I8HD int i8_digits_f16(unsigned b, int L, int W, int* q0, int* q1) {
    *q0 = 0;
    *q1 = 0;
    if (iszero_f16(b)) return 0;
    if (!finite_f16(b)) return 1;
    unsigned e = (b >> 10) & 0x1fu, m = b & 0x3ffu;
    unsigned M = e ? (1024u | m) : m;
    int ex = e ? (int)e - 25 : -24;
    int sh = ex - L;
    long long n;
    if (sh >= 0) {
        if (sh > 50) return 1; /* window would be violated far below this shift */
        n = (long long)M << sh;
    } else {
        int kk = -sh;
        if (kk > 31) return 1;               /* M < 2^11 cannot be divisible by 2^kk */
        if (M & ((1u << kk) - 1u)) return 1; /* not an integer multiple of 2^L */
        n = (long long)(M >> kk);
    }
    if (n > (long long)W || n < -(long long)W) return 1;
    if (b & 0x8000u) n = -n; /* the sign bit: the fp64 path's ldexp carries it, shifts don't */
    return i8_split_b(n, q0, q1);
}

I8HD int i8_digits_bf16(unsigned b, int L, int W, int* q0, int* q1) {
    *q0 = 0;
    *q1 = 0;
    if (iszero_bf16(b)) return 0;
    if (!finite_bf16(b)) return 1;
    unsigned e = (b >> 7) & 0xffu, m = b & 0x7fu;
    unsigned M = e ? (128u | m) : m;
    int ex = e ? (int)e - 134 : -133;
    int sh = ex - L;
    long long n;
    if (sh >= 0) {
        if (sh > 50) return 1;
        n = (long long)M << sh;
    } else {
        int kk = -sh;
        if (kk > 31) return 1;               /* M < 2^8 cannot be divisible by 2^kk */
        if (M & ((1u << kk) - 1u)) return 1; /* not an integer multiple of 2^L */
        n = (long long)(M >> kk);
    }
    if (n > (long long)W || n < -(long long)W) return 1;
    if (b & 0x8000u) n = -n;
    return i8_split_b(n, q0, q1);
}

/* ------------------------------ one-pass row statistic (§3.2) ------------------------------ */

/* Fold state for the one-pass (amax, L, finite) statistic. amax is tracked as the maximum
 * magnitude BIT pattern: for finite half values the integer order of (b & 0x7fff) equals the
 * value order (IEEE, subnormals included), and f64 of that pattern gives the same float amax
 * the fp64 fold gives. lmin == INT_MAX marks an all-zero row (pinned to L = 0 at finish). */
typedef struct {
    unsigned maxbits;
    int lmin;
    int ok;
} i8_acc;

#define I8_ACC_NONE 0x7fffffff

I8HD i8_acc i8_acc_init(void) {
    i8_acc a;
    a.maxbits = 0;
    a.lmin = I8_ACC_NONE;
    a.ok = 1;
    return a;
}

I8HD i8_acc i8_acc_f16(i8_acc a, unsigned b) {
    if (iszero_f16(b)) return a;
    if (!finite_f16(b)) {
        a.ok = 0;
        return a;
    }
    unsigned mag = b & 0x7fffu;
    if (mag > a.maxbits) a.maxbits = mag;
    int nu = nu2_f16(b);
    if (nu < a.lmin) a.lmin = nu;
    return a;
}

I8HD i8_acc i8_acc_bf16(i8_acc a, unsigned b) {
    if (iszero_bf16(b)) return a;
    if (!finite_bf16(b)) {
        a.ok = 0;
        return a;
    }
    unsigned mag = b & 0x7fffu;
    if (mag > a.maxbits) a.maxbits = mag;
    int nu = nu2_bf16(b);
    if (nu < a.lmin) a.lmin = nu;
    return a;
}

I8HD void i8_acc_finish_f16(const i8_acc* a, float* amax, int* L, unsigned char* ok) {
    *amax = (float)fabs(f64_f16(a->maxbits));
    *L = (a->lmin == I8_ACC_NONE) ? 0 : a->lmin;
#if defined(INT8_CTRL_ZERO_L)
    if (a->lmin == I8_ACC_NONE) *L = -24; /* control: all-zero rows leave L wrong */
#endif
    *ok = (unsigned char)a->ok;
}

I8HD void i8_acc_finish_bf16(const i8_acc* a, float* amax, int* L, unsigned char* ok) {
    *amax = (float)fabs(f64_bf16(a->maxbits));
    *L = (a->lmin == I8_ACC_NONE) ? 0 : a->lmin;
#if defined(INT8_CTRL_ZERO_L)
    if (a->lmin == I8_ACC_NONE) *L = -24;
#endif
    *ok = (unsigned char)a->ok;
}

/* ------------------------------ window predicate (§3.2) ------------------------------ */

/* amax/s <= W with s = 2^L; all-zero rows (amax == 0) pass. Finiteness is the caller's
 * check (the statistic's ok flag), as in the stage-0 harness. */
I8HD int i8_window_ok(double amax, int L, int W) {
#if defined(INT8_CTRL_W_OFF)
    W += 1; /* control: the window is one wider than pinned */
#endif
    if (amax == 0.0) return 1;
    return amax * ldexp(1.0, -(double)L) <= (double)W;
}

/* ------------------------------ integer RNE to the half dtypes ------------------------------ */

/* Control for the tie rule of the integer packers (test builds only): break ties toward the
 * odd significand. Detected by the rne-equivalence grid of the host tests. */
#if defined(INT8_CTRL_RNE_TIE)
#define I8_RNE_TIE_UP (1)
#else
#define I8_RNE_TIE_UP (0)
#endif

/* Round s * a * 2^f (a >= 0, a < 2^62, f any int; s in {0,1}) to fp16 bits, one rounding,
 * pure integer arithmetic. Bit-for-bit equal to rne_f16(s * a * 2^f) wherever that value is
 * a double (the host tests pin the whole grid; beyond double's range both give inf/zero). */
I8HD uint16_t i8_rne_f16_int(unsigned long long a, int f, int s) {
    if (a == 0) return (uint16_t)(s << 15);
    int p = 63 - i8_clz64(a); /* value in [2^X, 2^(X+1)), X = f + p */
    int X = f + p;
    if (X >= 16) return (uint16_t)((s << 15) | 0x7c00u); /* overflow: biased would be 31 */
    if (X <= -15) { /* value < 2^-14: the subnormal grid 2^-24 (double-rounded values cannot
                     * occur: everything is rounded once, straight from a and f) */
        int t = f + 24;
        unsigned long long n;
        if (t >= 0) {
            if (t > 9) return (uint16_t)(s << 15); /* unreachable under X <= -15; defense */
            n = a << t;
        } else {
            int kk = -t;
            if (kk > 62) return (uint16_t)(s << 15); /* a < 2^62: rounds to zero, exactly */
            unsigned long long q = a >> kk;
            unsigned long long r = a & ((1ull << kk) - 1ull);
            unsigned long long h = 1ull << (kk - 1);
            if (r > h || (r == h && (I8_RNE_TIE_UP || (q & 1ull)))) q += 1;
            n = q;
        }
        if (n == 0) return (uint16_t)(s << 15);
        if (n >= 1024ull) return (uint16_t)((s << 15) | (1u << 10)); /* up to min normal */
        return (uint16_t)((s << 15) | (unsigned)n);
    }
    /* normal track: keep the top 11 bits of a (value = Q * 2^(X-10), Q in [1024, 2048]) */
    int sh = p - 10;
    unsigned long long Q;
    if (sh > 0) {
        Q = a >> sh;
        unsigned long long r = a & ((1ull << sh) - 1ull);
        unsigned long long h = 1ull << (sh - 1);
        if (r > h || (r == h && (I8_RNE_TIE_UP || (Q & 1ull)))) Q += 1;
    } else {
        Q = a << (-sh);
    }
    if (Q >= 2048ull) { /* carry: 2048 * 2^(X-10) = 1024 * 2^(X-9) */
        Q = 1024ull;
        X += 1;
        if (X >= 16) return (uint16_t)((s << 15) | 0x7c00u);
    }
    return (uint16_t)((s << 15) | ((unsigned)(X + 15) << 10) | (unsigned)(Q - 1024ull));
}

/* Round s * a * 2^f to bf16 bits, one rounding, pure integer arithmetic (rne_bf16 equal). */
I8HD uint16_t i8_rne_bf16_int(unsigned long long a, int f, int s) {
    if (a == 0) return (uint16_t)(s << 15);
    int p = 63 - i8_clz64(a);
    int X = f + p;
    if (X >= 128) return (uint16_t)((s << 15) | 0x7f80u); /* overflow: biased would be 255 */
    if (X <= -127) { /* value < 2^-126: the subnormal grid 2^-133 */
        int t = f + 133;
        unsigned long long n;
        if (t >= 0) {
            if (t > 6) return (uint16_t)(s << 15); /* unreachable under X <= -127; defense */
            n = a << t;
        } else {
            int kk = -t;
            if (kk > 62) return (uint16_t)(s << 15); /* a < 2^62: rounds to zero, exactly */
            unsigned long long q = a >> kk;
            unsigned long long r = a & ((1ull << kk) - 1ull);
            unsigned long long h = 1ull << (kk - 1);
            if (r > h || (r == h && (I8_RNE_TIE_UP || (q & 1ull)))) q += 1;
            n = q;
        }
        if (n == 0) return (uint16_t)(s << 15);
        if (n >= 128ull) return (uint16_t)((s << 15) | (1u << 7)); /* up to min normal */
        return (uint16_t)((s << 15) | (unsigned)n);
    }
    /* normal track: keep the top 8 bits of a (value = Q * 2^(X-7), Q in [128, 256]) */
    int sh = p - 7;
    unsigned long long Q;
    if (sh > 0) {
        Q = a >> sh;
        unsigned long long r = a & ((1ull << sh) - 1ull);
        unsigned long long h = 1ull << (sh - 1);
        if (r > h || (r == h && (I8_RNE_TIE_UP || (Q & 1ull)))) Q += 1;
    } else {
        Q = a << (-sh);
    }
    if (Q >= 256ull) {
        Q = 128ull;
        X += 1;
        if (X >= 128) return (uint16_t)((s << 15) | 0x7f80u);
    }
    return (uint16_t)((s << 15) | ((unsigned)(X + 127) << 7) | (unsigned)(Q - 128ull));
}

/* Signed wrappers for the combine epilogue: value = D * 2^f * (-1)^sgn, where sgn is the
 * sign bit of the alpha product (the pinned order computes alpha*(scale*D_int): the scale is
 * a positive power of two, so alpha's sign XORs with D's). D == 0 keeps alpha's sign, as
 * alpha * (scale * +0.0) does. */
I8HD uint16_t i8_rne_f16_scaled(long long D, int f, int sgn) {
    unsigned long long a = (D < 0) ? (unsigned long long)(-D) : (unsigned long long)D;
    int s = (D < 0 ? 1 : 0) ^ (sgn & 1);
    return i8_rne_f16_int(a, f, s);
}
I8HD uint16_t i8_rne_bf16_scaled(long long D, int f, int sgn) {
    unsigned long long a = (D < 0) ? (unsigned long long)(-D) : (unsigned long long)D;
    int s = (D < 0 ? 1 : 0) ^ (sgn & 1);
    return i8_rne_bf16_int(a, f, s);
}

/* ------------------------ rounding quantization (§3.7, stage B1 amendment) ------------------------ */

/* Control for the rounding-digit packers (test builds only): round up as soon as the leftover
 * reaches a QUARTER of the scale unit instead of half. The digits stay in-window (the row max
 * sits exactly on n_raw <= W with r = 0, where the bias never fires), so only the per-element
 * error bound r <= s/2 can catch it — the amendment's load-bearing check. */
#if defined(INT8_CTRL_RQ_RNE)
#define I8_RQ_TIE_UP (1)
#else
#define I8_RQ_TIE_UP (0)
#endif

/* The rounding scale of one row/column from its row-max BIT pattern (nonzero, finite):
 * the smallest L' with M * 2^(ex - L') <= W for amax = M * 2^ex — exactly the pinned formula
 * L' = ceil(log2(amax/W)) (all arithmetic integer-exact). d = L' - ex can be NEGATIVE (small
 * odd mantissas: the window still holds below the canonical exponent grid); the walk starts
 * at d = -20, below every possible minimum (M >= 1 caps it at -15 for W = 32511). RNE(amax *
 * 2^-L') <= W follows by monotonicity of round-to-nearest, so the window never refuses in
 * rounding mode. All-zero rows (maxbits == 0) pin L' = 0, as the exact path pins L. */
I8HD int i8_rq_scale_f16(unsigned maxbits, int W) {
    maxbits &= 0x7fffu; /* the sign is irrelevant to the magnitude; -0.0 pins L' = 0 */
    if (maxbits == 0u) return 0;
    unsigned e = (maxbits >> 10) & 0x1fu, m = maxbits & 0x3ffu;
    unsigned M = e ? (1024u | m) : m;
    int ex = e ? (int)e - 25 : -24;
    int d = -20;
    for (;;) {
        int ok;
#if defined(INT8_CTRL_RQ_SCALE)
        int dd = d - 1; /* control: the scale comes out one octave low (n_max up to ~2W) */
#else
        int dd = d;
#endif
        if (dd >= 0)
            ok = ((unsigned long long)M <= (unsigned long long)W << dd);
        else if (dd >= -30)
            ok = (((unsigned long long)M << (-dd)) <= (unsigned long long)W);
        else
            ok = 0;
        if (ok) break;
        ++d;
        if (d > 8) return ex + 8; /* unreachable: M <= 2^11 and W >= 127 bound d in [-15, 5] */
    }
    return ex + d;
}

I8HD int i8_rq_scale_bf16(unsigned maxbits, int W) {
    maxbits &= 0x7fffu; /* the sign is irrelevant to the magnitude; -0.0 pins L' = 0 */
    if (maxbits == 0u) return 0;
    unsigned e = (maxbits >> 7) & 0xffu, m = maxbits & 0x7fu;
    unsigned M = e ? (128u | m) : m;
    int ex = e ? (int)e - 134 : -133;
    int d = -20;
    for (;;) {
        int ok;
#if defined(INT8_CTRL_RQ_SCALE)
        int dd = d - 1; /* control: the scale comes out one octave low (n_max up to ~2W) */
#else
        int dd = d;
#endif
        if (dd >= 0)
            ok = ((unsigned long long)M <= (unsigned long long)W << dd);
        else if (dd >= -30)
            ok = (((unsigned long long)M << (-dd)) <= (unsigned long long)W);
        else
            ok = 0;
        if (ok) break;
        ++d;
        if (d > 8) return ex + 8; /* unreachable: M <= 2^8 and W >= 127 bound d in [-15, 3] */
    }
    return ex + d;
}

/* Rounding digits of one element at scale 2^Lp, window W, plus the EXACT residual.
 * n = RNE(x * 2^-Lp) (|n| <= W by construction of Lp from the row amax — the defensive check
 * below never fires), digits q0/q1 by the same convention-B i8_split_b, and the exact residual
 * |x - 2^Lp * n| = resmant * 2^resexp (resmant >= 0; 0 iff x is on the scale grid; resmant
 * < 2^24 and |resexp| <= 133, so ldexp((double)resmant, resexp) is exact in fp64 — n != 0
 * forces Lp - ex <= 13, which keeps every intermediate < 2^30). Returns nonzero iff the bit
 * pattern is non-finite (inf/nan refuse the call, per the amendment); a zero element gives
 * all-zero digits and residual. */
I8HD int i8_rq_digits_f16(unsigned b, int Lp, int W, int* q0, int* q1, int* resmant, int* resexp) {
    *q0 = 0;
    *q1 = 0;
    *resmant = 0;
    *resexp = 0;
    if (iszero_f16(b)) return 0;
    if (!finite_f16(b)) return 1;
    unsigned e = (b >> 10) & 0x1fu, m = b & 0x3ffu;
    unsigned M = e ? (1024u | m) : m;
    int ex = e ? (int)e - 25 : -24;
    int d = Lp - ex;
    long long n;
    if (d <= 0) { /* exact: x sits on the scale grid (|n| = M * 2^-d is an integer) */
        if (-d > 17) { /* n = M * 2^-d > 2^17 > any window: refuse by the |n| <= W check */
            n = 1ll << 40;
        } else {
            n = (long long)M << (-d);
        }
    } else if (d > 14) { /* M < 2^11 cannot reach even the tie at d >= 12: n = 0, residual = x */
        n = 0;
        *resmant = (int)M;
        *resexp = ex;
    } else {
        long long q = (long long)M >> d;
        long long r = (long long)(M & ((1u << d) - 1u));
        long long h = 1ll << (d - 1);
#if defined(INT8_CTRL_RQ_RNE)
        if (r >= (h >> 1)) q += 1; /* control: biased past the half-unit grid (see I8_RQ_TIE_UP) */
#else
        if (r > h || (r == h && (q & 1ll))) q += 1; /* RNE: nearest, ties to even */
#endif
        n = q;
        long long rm = (q == 0) ? (long long)M : ((long long)M - (q << d));
        *resmant = (int)(rm < 0 ? -rm : rm);
        *resexp = ex;
    }
    if (n > (long long)W || n < -(long long)W) return 1; /* defensive: impossible by construction */
    if (b & 0x8000u) n = -n; /* the sign bit: the shifts above carry magnitudes only */
    return i8_split_b(n, q0, q1);
}

I8HD int i8_rq_digits_bf16(unsigned b, int Lp, int W, int* q0, int* q1, int* resmant, int* resexp) {
    *q0 = 0;
    *q1 = 0;
    *resmant = 0;
    *resexp = 0;
    if (iszero_bf16(b)) return 0;
    if (!finite_bf16(b)) return 1;
    unsigned e = (b >> 7) & 0xffu, m = b & 0x7fu;
    unsigned M = e ? (128u | m) : m;
    int ex = e ? (int)e - 134 : -133;
    int d = Lp - ex;
    long long n;
    if (d <= 0) {
        if (-d > 17) { /* n = M * 2^-d > 2^17 > any window: refuse by the |n| <= W check */
            n = 1ll << 40;
        } else {
            n = (long long)M << (-d);
        }
    } else if (d > 11) { /* M < 2^8 cannot reach even the tie at d >= 9 */
        n = 0;
        *resmant = (int)M;
        *resexp = ex;
    } else {
        long long q = (long long)M >> d;
        long long r = (long long)(M & ((1u << d) - 1u));
        long long h = 1ll << (d - 1);
#if defined(INT8_CTRL_RQ_RNE)
        if (r >= (h >> 1)) q += 1;
#else
        if (r > h || (r == h && (q & 1ll))) q += 1;
#endif
        n = q;
        long long rm = (q == 0) ? (long long)M : ((long long)M - (q << d));
        *resmant = (int)(rm < 0 ? -rm : rm);
        *resexp = ex;
    }
    if (n > (long long)W || n < -(long long)W) return 1;
    if (b & 0x8000u) n = -n;
    return i8_split_b(n, q0, q1);
}

/* Pack a residual (resmant, resexp) into an order-preserving 64-bit key. The mantissa of a
 * rounding residual spans ~14 octaves (|M - n*2^d| <= 2^13 with the exponent free), so a raw
 * (exp, mant) pair does NOT order by value; the packer therefore NORMALIZES the mantissa to
 * exactly 30 bits (rm in [2^top, 2^(top+1)) -> rm * 2^(29-top) in [2^29, 2^30)) and orders
 * lexicographically on (normalized exp, normalized mant) — an exact, value-preserving
 * transform, so an integer max over the keys is the numeric max (no fp on the hot path).
 * A zero residual maps to key 0. |resexp| + the shift stays well inside the +1024 bias. */
I8HD unsigned long long i8_rq_reskey(int resmant, int resexp) {
#if defined(INT8_CTRL_RQ_RESID)
    resmant >>= 1; /* control: the reported residual is one factor of two too small */
#endif
    if (resmant <= 0) return 0ull;
    int top = 31 - i8_clz32((unsigned)resmant); /* position of the highest set bit */
    int s = 29 - top;
    if (s < 0) s = 0; /* defense: the packers keep rm < 2^14 */
    unsigned long long mant = (unsigned long long)(unsigned)resmant << s;
    int exp = resexp - s;
    return ((unsigned long long)(exp + 1024) << 30) | mant;
}

/* Unpack (the host reads a reduced key back: exact residual = ldexp of the parts). */
I8HD double i8_rq_reskey_value(unsigned long long key) {
    if (key == 0ull) return 0.0;
    return ldexp((double)(unsigned)(key & (((unsigned long long)1 << 30) - 1ull)),
                 (int)(key >> 30) - 1024);
}

#endif /* INT8_SLICE_H */
