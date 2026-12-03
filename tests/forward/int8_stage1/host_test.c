/* host_test.c — stage-1 host unit tests of the int8-slice predicate/split/rounding core
 * (tests/forward/int8_slice.h — the same header the stage-1 device kernels in
 * tests/gpu/forward/int8_stage0.cu call, so what is pinned here is what the GPU runs).
 * No GPU, no NVIDIA files: plain C, gcc -O2 -std=gnu11 -Wall -Wextra -Werror, -lm.
 *
 * One mode per process (tests/forward/bf16.sh house style):
 *   window   the §3.2 one-pass statistic (amax, L, finite) and the window predicate against
 *            an independent numerical brute force: exhaustively over every fp16 and every
 *            bf16 bit pattern in one row, plus random adversarial rows and hand-picked
 *            boundary rows (amax*2^-L == W and == W+1, all-zero, L = 0, amax exactly 2^k)
 *   split    convention B: exhaustive round-trip over [-33000, 33000] (gap-free, q0 = -128 in
 *            play, n = ±32640 the last rejected endpoints), pinned digits from an independent
 *            mod-arithmetic formulation, and the bit-pattern digits vs an independent fp64
 *            (ldexp) path over adversarial bits x every L of the scan range, both windows
 *   oneseg   the 1-seg boundary: |n| <= 127 serves, 128 refuses, with the scale pinned by an
 *            odd anchor at several octaves (row {±128, ±127} * 2^-k), q0 = -128 digits
 *   bf16sub  bf16 subnormals: value == M*2^-133, statistic L == brute force, digits, and the
 *            1-seg service of every subnormal (odd part <= 127); fp16 subnormals likewise
 *   scales   scale edges: amax exactly a power of two, rows whose L is pinned by the smallest
 *            element, the window-top refusals (n_max = 32752 > 32511), all-zero rows (L = 0
 *            pinned), L = 0 rows
 *   rne      the integer round-to-nearest-even packers i8_rne_f16_int/_bf16_int bit for bit
 *            against the fp64 rne_f16/rne_bf16 over exhaustive low grids, random wide grids,
 *            exact ties, and the subnormal/overflow boundaries — the fast epilogue's rounding
 *   round    the stage-B1 rounding-quantization core (§3.7 of the design doc; the bounded-error
 *            amendment): the window-filling scale i8_rq_scale_* against an independent fp64
 *            brute (exhaustive bit patterns as the row max, both windows, minimality + the
 *            RNE(amax/s) <= W window property), the rounding digits i8_rq_digits_* and their
 *            EXACT residual against an independent fp64 oracle over adversarial bits x every
 *            scale x both windows, the per-element half-unit error bound r <= s/2 (the
 *            load-bearing bound of the amendment), the residual key packing (the kernel's
 *            exact max-reduction) round-tripped, budget = 0 restoring the exact path (rows
 *            serve iff the exact predicate passes; outputs bit-identical through a pinned-
 *            order GEMM), and a full small GEMM whose every output element stays within the
 *            bound built from the MEASURED residuals
 *   all      everything above
 *
 * Each test can fail (fail-first convention): tests/forward/int8_stage1.sh builds one binary
 * per INT8_CTRL_* compile-time control (defined in int8_slice.h, each corrupting exactly one
 * function) and requires the mode that function feeds to fail at the check it breaks:
 *   L_LOW -> "window: stat vs brute", W_OFF -> "window: window decision",
 *   SPLIT_Q0 -> "split: round-trip", BF16_SUBEXP -> "bf16 subnormal",
 *   ZERO_L -> "scales: all-zero row", RNE_TIE -> "rne: int vs fp64",
 *   RQ_SCALE -> "round: scale vs brute", RQ_RNE -> "round: half-unit bound",
 *   RQ_RESID -> "round: reskey accounting".
 * The fp64 converters rne_f16/rne_bf16 and the brute force stay uncorrupted in every control
 * build: they are the references.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "../int8_slice.h"

static int g_bad = 0;

static void fail_at(const char* what) {
    printf("FAIL %s\n", what);
    ++g_bad;
}

/* ------------------------------ rng (the stage-0 splitmix) ------------------------------ */
static unsigned long long rng_state = 0x243F6A8885A308D3ull;
static unsigned long long rng(void) {
    rng_state += 0x9E3779B97F4A7C15ull;
    unsigned long long z = rng_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double rnd01(void) { return (double)(rng() >> 11) * (1.0 / 9007199254740992.0); }
static int rng_sign(void) { return (rng() & 1ull) ? -1 : 1; }

/* ------------------------------ dtype dispatch (0 = fp16, 1 = bf16) ------------------------------ */
static double V(unsigned b, int dt) { return dt ? f64_bf16(b) : f64_f16(b); }
static int FIN(unsigned b, int dt) { return dt ? finite_bf16(b) : finite_f16(b); }
static int ISZ(unsigned b, int dt) { return dt ? iszero_bf16(b) : iszero_f16(b); }
static unsigned RNEc(double v, int dt) { return dt ? rne_bf16(v) : rne_f16(v); }
static int DIGITS(unsigned b, int L, int W, int* q0, int* q1, int dt) {
    return dt ? i8_digits_bf16(b, L, W, q0, q1) : i8_digits_f16(b, L, W, q0, q1);
}
static i8_acc ACC(i8_acc a, unsigned b, int dt) {
    return dt ? i8_acc_bf16(a, b) : i8_acc_f16(a, b);
}
static void ACCF(const i8_acc* a, float* amax, int* L, unsigned char* ok, int dt) {
    if (dt)
        i8_acc_finish_bf16(a, amax, L, ok);
    else
        i8_acc_finish_f16(a, amax, L, ok);
}
static int SMIN(int dt) { return dt ? I8_BF16_SCAN_MIN : I8_F16_SCAN_MIN; }
static int SMAX(int dt) { return dt ? I8_BF16_SCAN_MAX : I8_F16_SCAN_MAX; }

/* ------------------------------ independent brute force ------------------------------ */
struct BR {
    double amax;
    int L;
    int finite;
    int anynonzero;
};

/* L from the numerical integrality scan (no bit counting — independent of nu2), amax from
 * the fp64 values. Mirrors the device statistic's semantics: zero elements and non-finite
 * patterns are skipped (non-finite only sets the finite flag, which refuses the row); an
 * all-zero row pins L = 0. */
static struct BR brute_row(const unsigned* bits, int len, int dt) {
    struct BR br;
    br.amax = 0.0;
    br.L = SMIN(dt) - 1;
    br.finite = 1;
    br.anynonzero = 0;
    for (int i = 0; i < len; ++i) {
        unsigned b = bits[i];
        if (ISZ(b, dt)) continue;
        if (!FIN(b, dt)) {
            br.finite = 0;
            continue;
        }
        double v = fabs(V(b, dt));
        if (v > br.amax) br.amax = v;
        br.anynonzero = 1;
    }
    if (!br.anynonzero) {
        br.L = 0;
        return br;
    }
    for (int e = SMIN(dt); e <= SMAX(dt); ++e) {
        int all = 1;
        for (int i = 0; i < len; ++i) {
            unsigned b = bits[i];
            if (ISZ(b, dt) || !FIN(b, dt)) continue;
            double t = ldexp(V(b, dt), -e);
            if (t != floor(t)) {
                all = 0;
                break;
            }
        }
        if (all)
            br.L = e;
        else
            break;
    }
    return br;
}

/* one-pass statistic through the shared header (the code the device kernels run) */
static void row_stat(const unsigned* bits, int len, int dt, float* amax, int* L,
                     unsigned char* ok) {
    i8_acc acc = i8_acc_init();
    for (int i = 0; i < len; ++i) acc = ACC(acc, bits[i], dt);
    ACCF(&acc, amax, L, ok, dt);
}

/* independent convention-B expectation (mod arithmetic, no shifts, no shared header) */
static int expected_digits(double v, int L, int W, int* q0, int* q1) {
    *q0 = 0;
    *q1 = 0;
    if (v == 0.0) return 0;
    if (!isfinite(v)) return 1;
    double n = ldexp(v, -L);
    if (n != floor(n)) return 1;
    long long ni = (long long)n;
    if (ni > (long long)W || ni < -(long long)W) return 1;
    long long r = ((ni + 128) % 256 + 256) % 256;
    long long q0v = r - 128;
    long long q1v = (ni - q0v) / 256;
    if (q0v < -128 || q0v > 127 || q1v < -127 || q1v > 127) return 1;
    *q0 = (int)q0v;
    *q1 = (int)q1v;
    return 0;
}

/* ------------------------------ adversarial row generators ------------------------------ */
/* fills bits[0..len) with one of the §3.6 classes plus boundary shapes */
static void gen_row(unsigned* bits, int len, int kind, int dt) {
    for (int i = 0; i < len; ++i) {
        double v = 0.0;
        switch (kind) {
        case 0: { /* power-of-two-scaled int8 rows */
            long long q = (long long)(rng() % 255ull) - 127;
            v = ldexp((double)q, (int)(rng() % 5ull) - 2);
            break;
        }
        case 1: { /* near-constant odd rows */
            long long c = 2 * (long long)(rng() % 49ull) + 1;
            v = (double)(c + 2 * (long long)(rng() % 3ull) - 1);
            break;
        }
        case 2: { /* integers including 128*odd (the convention-B gap cases) */
            static const long long tab[] = {128,  384,  640,  -128, -384, 1152, 3,  5,
                                            127,  -1,   1024, 1280, -640, 9,    256, 127};
            v = (double)tab[rng() % (sizeof tab / sizeof tab[0])];
            break;
        }
        case 3: { /* subnormals mixed with normals */
            if (rng() & 1ull) {
                v = ldexp((double)(rng() % 128ull), dt ? -133 : -24);
            } else {
                v = ldexp((double)(rng() % 255ull) + 1.0, (int)(rng() % 21ull) - 10);
            }
            break;
        }
        case 4: { /* extremes and zeros */
            static const double tab[] = {0.0,    -0.0,   65504.0,  -65504.0, 127.0,  -127.0,
                                         128.0,  -128.0, 32512.0,  -32512.0, 1.0,    -1.0,
                                         0.5,    2.0,    32752.0,  2048.0,   254.0};
            v = tab[rng() % (sizeof tab / sizeof tab[0])];
            break;
        }
        case 5: { /* random magnitudes (wide spread) */
            v = (double)rng_sign() * ldexp(rnd01() + 0.5, (int)(rng() % 30ull) - 15);
            break;
        }
        default:
            v = 0.0;
        }
        bits[i] = RNEc(v, dt);
    }
}

/* ------------------------------ mode: window ------------------------------ */

static void check_row_window(const unsigned* bits, int len, int dt, long long* stat_bad,
                             long long* win_bad, long long* checked) {
    struct BR br = brute_row(bits, len, dt);
    float amax = -1.0f;
    int L = -99999;
    unsigned char ok = 2;
    row_stat(bits, len, dt, &amax, &L, &ok);
    ++*checked;
    if ((double)amax != br.amax || L != br.L || (ok != 0) != (br.finite != 0)) {
        if (*stat_bad < 3)
            printf("      %s stat mismatch: kernel (amax=%.17g L=%d ok=%u) brute (amax=%.17g "
                   "L=%d finite=%d)\n",
                   dt ? "bf16" : "fp16", (double)amax, L, ok, br.amax, br.L, br.finite);
        ++*stat_bad;
    }
    for (int wi = 0; wi < 2; ++wi) {
        int W = wi ? I8_W_SEG2 : I8_W_SEG1;
        int pred_stat = ok && i8_window_ok((double)amax, L, W);
        int pred_brute = br.finite &&
                         (!br.anynonzero || br.amax * ldexp(1.0, -(double)br.L) <= (double)W);
        if (pred_stat != pred_brute) {
            if (*win_bad < 3)
                printf("      %s window W=%d mismatch: pred=%d brute=%d (amax=%.17g L=%d)\n",
                       dt ? "bf16" : "fp16", W, pred_stat, pred_brute, (double)amax, L);
            ++*win_bad;
        }
    }
}

static void mode_window(void) {
    long long stat_bad = 0, win_bad = 0, checked = 0;
    static unsigned bits[65536];
    for (int dt = 0; dt < 2; ++dt) {
        /* every bit pattern of the dtype in one row (non-finite patterns included: the row
         * must be refused, its statistic must still match the brute force) */
        for (unsigned b = 0; b < 0x10000u; ++b) bits[b] = b;
        check_row_window(bits, 65536, dt, &stat_bad, &win_bad, &checked);
        /* finite patterns only: the statistic itself (amax, L) gets real work */
        int len = 0;
        for (unsigned b = 0; b < 0x10000u; ++b)
            if (FIN(b, dt)) bits[len++] = b;
        check_row_window(bits, len, dt, &stat_bad, &win_bad, &checked);
        /* random adversarial rows */
        for (int r = 0; r < 2000; ++r) {
            gen_row(bits, 512, (int)(rng() % 6ull), dt);
            check_row_window(bits, 512, dt, &stat_bad, &win_bad, &checked);
        }
        /* hand-picked boundary rows: amax*2^-L == W (serve) and == W+1 (refuse) */
        {
            static const double rows[][8] = {
                {127.0},                       /* 1-seg == W exactly: serves              */
                {128.0, 1.0},                  /* L = 0 pinned by the 1; n_max = 128 = W+1 */
                {254.0, ldexp(1.0, -7)},       /* L = -7; n_max = 32512 = W2+1            */
                {65504.0, 2.0},                /* L = 1; n_max = 32752: 2-seg refuses     */
                {32512.0, 2.0},                /* L = 1; n_max = 16256: 2-seg serves      */
                {ldexp(1.0, 40)},              /* amax exactly 2^40 (bf16); L = 40, n = 1 */
            };
            const int NR = (int)(sizeof rows / sizeof rows[0]);
            for (int r = 0; r < NR; ++r) {
                int l = 0;
                for (; l < 8 && rows[r][l] != 0.0; ++l) bits[l] = RNEc(rows[r][l], dt);
                if (r == 4 && !FIN(bits[0], dt)) continue; /* 32512 not representable: skip */
                check_row_window(bits, l, dt, &stat_bad, &win_bad, &checked);
            }
        }
    }
    printf("window: %lld rows checked (exhaustive bit patterns, adversarial, boundary), "
           "%lld stat mismatches, %lld window-decision mismatches\n",
           checked, stat_bad, win_bad);
    if (stat_bad) fail_at("window: stat vs brute mismatch");
    if (win_bad) fail_at("window: window decision vs brute mismatch");
}

/* ------------------------------ mode: split ------------------------------ */

static void mode_split(void) {
    long long rt_bad = 0, range_bad = 0, pinned_bad = 0, cov_bad = 0, digits_bad = 0;
    long long checked = 0, saw_q0_minus128 = 0, saw_q0_127 = 0;
    /* exhaustive round-trip over the split domain and beyond (gap-free coverage) */
    for (long long n = -33000; n <= 33000; ++n) {
        int q0 = -999, q1 = -999;
        int ret = i8_split_b(n, &q0, &q1);
        ++checked;
        /* the split domain is [-32640, 32639]: symmetric |n| <= 32639 plus n = -32640, whose
         * digits (-128, -127) are both int8; +32640 needs q1 = +128 and is refused */
        int want_ret = (n > I8_SPLIT_MAX || n < -I8_SPLIT_MAX - 1) ? 1 : 0;
        if (ret != want_ret) {
            if (range_bad < 3)
                printf("      split validity n=%lld: ret %d, want %d\n", n, ret, want_ret);
            ++range_bad;
            continue;
        }
        if (ret) continue;
        if (q0 < -128 || q0 > 127 || q1 < -127 || q1 > 127 || q0 + 256 * (long long)q1 != n) {
            if (rt_bad < 3)
                printf("      split round-trip n=%lld: q0=%d q1=%d\n", n, q0, q1);
            ++rt_bad;
        }
        if (q0 == -128) saw_q0_minus128 = 1;
        if (q0 == 127) saw_q0_127 = 1;
    }
    if (!saw_q0_minus128 || !saw_q0_127) {
        printf("      digit coverage: q0=-128 seen %lld, q0=127 seen %lld\n", saw_q0_minus128,
               saw_q0_127);
        ++cov_bad;
    }
    /* pinned digits from the independent mod formulation (includes n = 128*odd -> q0 = -128,
     * the last accepted endpoints -32640 and +32639, and the first rejected +32640) */
    static const long long pins[] = {0,        1,       -1,      127,     -127,    128,
                                     -128,     129,     255,     256,     -256,    383,
                                     384,      -384,    1024,    1280,    -640,    32511,
                                     32512,    32639,   -32639,  32640,   -32640,  32752};
    const int NP = (int)(sizeof pins / sizeof pins[0]);
    for (int i = 0; i < NP; ++i) {
        long long n = pins[i];
        int q0 = -999, q1 = -999;
        int ret = i8_split_b(n, &q0, &q1);
        int e0 = -999, e1 = -999;
        /* the mod-arithmetic oracle over the split's own validity window */
        (void)expected_digits((double)n, 0, I8_SPLIT_MAX + 1, &e0, &e1);
        int want_ret = (n > I8_SPLIT_MAX || n < -I8_SPLIT_MAX - 1) ? 1 : 0;
        ++checked;
        if (ret != want_ret || (ret == 0 && (q0 != e0 || q1 != e1))) {
            printf("      split pinned n=%lld: got (%d,%d) ret %d, want (%d,%d) ret %d\n", n, q0,
                   q1, ret, e0, e1, want_ret);
            ++pinned_bad;
        }
    }
    /* digit-from-bits vs the independent fp64 path: adversarial bits x every L, both windows */
    static unsigned bits[4096];
    for (int dt = 0; dt < 2; ++dt) {
        int nb = 0;
        for (unsigned b = 0; b < 0x10000u && nb < 4096; ++b) {
            /* structured sweep: mantissa extremes and every 8th pattern (exponent and
             * subnormal coverage), then random finite patterns to fill */
            unsigned m = b & (dt ? 0x7fu : 0x3ffu);
            if ((m == 0 || m == (dt ? 0x7fu : 0x3ffu) || (b & 7u) == 0) && nb < 4096)
                bits[nb++] = b;
        }
        while (nb < 2048) { /* plus random finite patterns */
            unsigned b = (unsigned)(rng() & 0xffffu);
            if (FIN(b, dt)) bits[nb++] = b;
        }
        int Lstep = dt ? 1 : 1;
        for (int L = SMIN(dt); L <= SMAX(dt); L += Lstep) {
            for (int wi = 0; wi < 2; ++wi) {
                int W = wi ? I8_W_SEG2 : I8_W_SEG1;
                for (int i = 0; i < nb; ++i) {
                    unsigned b = bits[i];
                    if (!FIN(b, dt)) continue; /* the fp64 oracle cannot model inf patterns */
                    int g0 = -999, g1 = -999;
                    int gret = DIGITS(b, L, W, &g0, &g1, dt);
                    int e0 = -999, e1 = -999;
                    int eret = expected_digits(V(b, dt), L, W, &e0, &e1);
                    ++checked;
                    if (gret != eret || (gret == 0 && (g0 != e0 || g1 != e1))) {
                        if (digits_bad < 5)
                            printf("      %s digits mismatch bits=%04x L=%d W=%d: got (%d,%d) "
                                   "ret %d, want (%d,%d) ret %d (v=%.17g)\n",
                                   dt ? "bf16" : "fp16", b, L, W, g0, g1, gret, e0, e1, eret,
                                   V(b, dt));
                        ++digits_bad;
                    }
                }
            }
        }
    }
    printf("split: %lld checks, %lld round-trip, %lld validity-range, %lld pinned, %lld digit "
           "coverage, %lld digits-vs-fp64 mismatches\n",
           checked, rt_bad, range_bad, pinned_bad, cov_bad, digits_bad);
    if (rt_bad) fail_at("split: round-trip");
    if (range_bad) fail_at("split: validity range");
    if (pinned_bad) fail_at("split: pinned values");
    if (cov_bad) fail_at("split: digit coverage");
    if (digits_bad) fail_at("split: digits vs fp64 path mismatch");
}

/* ------------------------------ mode: oneseg ------------------------------ */

static void mode_oneseg(void) {
    long long bad = 0, checked = 0;
    static unsigned bits[2];
    for (int dt = 0; dt < 2; ++dt) {
        /* exact small integers. A single-element row shrinks n to its odd part (the scale is
         * the element's own nu2), so the pinned facts here are: odd n has L = 0 and then
         * |n| <= 127 serves with q0 = n, |n| = 129..255 refuses; even n serves with the odd
         * part's digits. All compared against the independent fp64 oracle. */
        for (int n = -256; n <= 256; ++n) {
            unsigned b = RNEc((double)n, dt);
            if ((double)n != V(b, dt)) continue; /* bf16 rounds odd values above 255 */
            if (n == 0) continue;
            bits[0] = b;
            struct BR br = brute_row(bits, 1, dt);
            int q0 = -999, q1 = -999;
            int ret = DIGITS(b, br.L, I8_W_SEG1, &q0, &q1, dt);
            int e0 = -999, e1 = -999;
            int eret = expected_digits(V(b, dt), br.L, I8_W_SEG1, &e0, &e1);
            ++checked;
            if (ret != eret || (ret == 0 && (q0 != e0 || q1 != e1))) {
                if (bad < 5)
                    printf("      %s 1-seg n=%d: ret %d q0=%d q1=%d, want ret %d (%d,%d)\n",
                           dt ? "bf16" : "fp16", n, ret, q0, q1, eret, e0, e1);
                ++bad;
            }
            if (n % 2) { /* L = 0 pinned: the exact ±127/±128 boundary lives here */
                int want = (n <= I8_W_SEG1 && n >= -I8_W_SEG1) ? 0 : 1;
                if (ret != want || (ret == 0 && (q0 != n || q1 != 0))) {
                    if (bad < 8)
                        printf("      %s 1-seg boundary n=%d: ret %d q0=%d q1=%d, want ret %d "
                               "q0=n q1=0\n",
                               dt ? "bf16" : "fp16", n, ret, q0, q1, want);
                    ++bad;
                }
            }
        }
        /* the scale pinned by an odd anchor at several octaves: row {±128, ±127} * 2^-k must
         * refuse 1-seg (n_max = 128) and serve 2-seg with q0 = -128 (convention B in play) */
        for (int k = 0; k <= 10; ++k) {
            for (int sgn = 0; sgn < 2; ++sgn) {
                double s = sgn ? -1.0 : 1.0;
                bits[0] = RNEc(s * ldexp(128.0, -k), dt);
                bits[1] = RNEc(s * ldexp(127.0, -k), dt);
                if (V(bits[0], dt) != s * ldexp(128.0, -k)) continue; /* not representable */
                struct BR br = brute_row(bits, 2, dt);
                int one = br.finite && br.amax * ldexp(1.0, -(double)br.L) <= (double)I8_W_SEG1;
                int q0a = -999, q1a = -999, q0b = -999, q1b = -999;
                int ra = DIGITS(bits[0], br.L, I8_W_SEG2, &q0a, &q1a, dt);
                int rb = DIGITS(bits[1], br.L, I8_W_SEG2, &q0b, &q1b, dt);
                int e0a = -999, e1a = -999, e0b = -999, e1b = -999;
                int era = expected_digits(V(bits[0], dt), br.L, I8_W_SEG2, &e0a, &e1a);
                int erb = expected_digits(V(bits[1], dt), br.L, I8_W_SEG2, &e0b, &e1b);
                ++checked;
                int ok_case = (!one) && ra == era && rb == erb && era == 0 && erb == 0 &&
                              q0a == e0a && q1a == e1a && q0b == e0b && q1b == e1b &&
                              q0a == -128; /* n = ±128: the q0 = -128 digit, either octave */
                if (!ok_case) {
                    if (bad < 10)
                        printf("      %s anchored octave k=%d sgn=%d: one=%d digits "
                               "(%d,%d)/(%d,%d) want (%d,%d)/(%d,%d)\n",
                               dt ? "bf16" : "fp16", k, sgn, one, q0a, q1a, q0b, q1b, e0a, e1a,
                               e0b, e1b);
                    ++bad;
                }
            }
        }
    }
    printf("oneseg: %lld boundary checks, %lld mismatches\n", checked, bad);
    if (bad) fail_at("1-seg boundary");
}

/* ------------------------------ mode: bf16sub ------------------------------ */

static void mode_bf16sub(void) {
    long long bad = 0, checked = 0;
    /* bf16 subnormals: e_field == 0, value = M * 2^-133 (M in [1, 127]) */
    for (unsigned m = 1; m <= 127; ++m) {
        unsigned b = m; /* e_field 0, sign 0 */
        double v = (double)m * ldexp(1.0, -133);
        if (V(b, 1) != v) {
            printf("      bf16 subnormal value M=%u: %.17g != %.17g\n", m, V(b, 1), v);
            ++bad;
        }
        static unsigned bits[1];
        bits[0] = b;
        struct BR br = brute_row(bits, 1, 1);
        float amax = -1.0f;
        int L = -99999;
        unsigned char ok = 2;
        row_stat(bits, 1, 1, &amax, &L, &ok);
        ++checked;
        if (L != br.L || (double)amax != br.amax || !ok) {
            if (bad < 5)
                printf("      bf16 subnormal stat M=%u: L=%d amax=%.17g ok=%u, brute L=%d "
                       "amax=%.17g\n",
                       m, L, (double)amax, ok, br.L, br.amax);
            ++bad;
        }
        int q0 = -999, q1 = -999;
        int ret = i8_digits_bf16(b, L, I8_W_SEG1, &q0, &q1);
        int e0 = -999, e1 = -999;
        int eret = expected_digits(v, L, I8_W_SEG1, &e0, &e1);
        /* every bf16 subnormal must serve 1-seg: its odd part is <= 127 */
        if (ret != 0 || eret != 0 || q0 != e0 || q1 != e1 || q0 + 256 * (long long)q1 != (long long)(m >> __builtin_ctz(m))) {
            if (bad < 5)
                printf("      bf16 subnormal digits M=%u: ret %d (%d,%d), want ret %d (%d,%d)\n",
                       m, ret, q0, q1, eret, e0, e1);
            ++bad;
        }
    }
    /* fp16 subnormals: value = M * 2^-24 (M in [1, 1023]); odd parts above 127 correctly
     * refuse 1-seg, so the pin here is the oracle agreement, not service */
    for (unsigned m = 1; m <= 1023; ++m) {
        unsigned b = m;
        double v = (double)m * ldexp(1.0, -24);
        if (V(b, 0) != v) {
            printf("      fp16 subnormal value M=%u wrong\n", m);
            ++bad;
        }
        static unsigned bits[1];
        bits[0] = b;
        struct BR br = brute_row(bits, 1, 0);
        float amax = -1.0f;
        int L = -99999;
        unsigned char ok = 2;
        row_stat(bits, 1, 0, &amax, &L, &ok);
        ++checked;
        if (L != br.L || (double)amax != br.amax || !ok) ++bad;
        int q0 = -999, q1 = -999;
        int ret = i8_digits_f16(b, L, I8_W_SEG1, &q0, &q1);
        int e0 = -999, e1 = -999;
        int eret = expected_digits(v, L, I8_W_SEG1, &e0, &e1);
        if (ret != eret || (ret == 0 && (q0 != e0 || q1 != e1))) {
            if (bad < 8)
                printf("      fp16 subnormal digits M=%u: ret %d (%d,%d), want ret %d (%d,%d)\n",
                       m, ret, q0, q1, eret, e0, e1);
            ++bad;
        }
    }
    /* a subnormal in a row with a normal pins L low: {5*2^-133, 1.0} must refuse (n = 2^133) */
    {
        static unsigned bits[2];
        bits[0] = 5;
        bits[1] = RNEc(1.0, 1);
        struct BR br = brute_row(bits, 2, 1);
        float amax;
        int L;
        unsigned char ok;
        row_stat(bits, 2, 1, &amax, &L, &ok);
        ++checked;
        int pred = ok && i8_window_ok((double)amax, L, I8_W_SEG2);
        int want = br.finite && br.amax * ldexp(1.0, -(double)br.L) <= (double)I8_W_SEG2;
        if (pred != want || want != 0) {
            printf("      bf16 subnormal mixed row: pred %d want %d (must refuse)\n", pred, want);
            ++bad;
        }
    }
    printf("bf16sub: %lld subnormal checks, %lld mismatches\n", checked, bad);
    if (bad) fail_at("bf16 subnormal");
}

/* ------------------------------ mode: scales ------------------------------ */

static void mode_scales(void) {
    long long bad = 0, bad_zero = 0, checked = 0;
    static unsigned bits[128];
    for (int dt = 0; dt < 2; ++dt) {
        /* amax exactly a power of two: row {256, 128, ..., 1} (L = 0), row without the odd
         * element {256, ..., 2} (L = 1, n_max = 128 > 127: 1-seg refuses) */
        for (int drop_one = 0; drop_one < 2; ++drop_one) {
            int len = 0;
            for (int e2 = 8; e2 >= (drop_one ? 1 : 0); --e2) bits[len++] = RNEc(ldexp(1.0, e2), dt);
            struct BR br = brute_row(bits, len, dt);
            float amax;
            int L;
            unsigned char ok;
            row_stat(bits, len, dt, &amax, &L, &ok);
            ++checked;
            int one_seg = ok && i8_window_ok((double)amax, L, I8_W_SEG1);
            int one_want = br.finite && br.amax * ldexp(1.0, -(double)br.L) <= (double)I8_W_SEG1;
            int amax_is_pow2 = (br.amax == ldexp(1.0, 8));
            if ((double)amax != br.amax || L != br.L || !amax_is_pow2 || one_seg != one_want) {
                if (bad < 5)
                    printf("      %s pow2 row (drop_one=%d): amax=%.17g L=%d, brute amax=%.17g "
                           "L=%d, 1seg %d/%d\n",
                           dt ? "bf16" : "fp16", drop_one, (double)amax, L, br.amax, br.L,
                           one_seg, one_want);
                ++bad;
            }
        }
        /* L = 0 rows: every element odd */
        {
            int len = 8;
            static const double odds[8] = {1.0,  3.0,  5.0,  -127.0, 127.0, 97.0, 63.0, -1.0};
            for (int i = 0; i < len; ++i) bits[i] = RNEc(odds[i], dt);
            struct BR br = brute_row(bits, len, dt);
            float amax;
            int L;
            unsigned char ok;
            row_stat(bits, len, dt, &amax, &L, &ok);
            ++checked;
            if (L != 0 || br.L != 0 || (double)amax != br.amax) {
                printf("      %s L0 row: L=%d brute L=%d (want 0)\n", dt ? "bf16" : "fp16", L,
                       br.L);
                ++bad;
            }
        }
    }
    /* all-zero rows: L pinned to 0, amax 0, finite, window passes, digits all zero */
    for (int dt = 0; dt < 2; ++dt) {
        int len = 64;
        for (int i = 0; i < len; ++i) bits[i] = 0u;
        bits[3] = 0x8000u; /* -0.0 is still zero */
        float amax;
        int L;
        unsigned char ok;
        row_stat(bits, len, dt, &amax, &L, &ok);
        ++checked;
        int w1 = i8_window_ok((double)amax, L, I8_W_SEG1);
        int q0 = -999, q1 = -999;
        int ret = DIGITS(bits[5], L, I8_W_SEG1, &q0, &q1, dt);
        if (L != 0 || (double)amax != 0.0 || !ok || !w1 || ret != 0 || q0 != 0 || q1 != 0) {
            printf("      %s all-zero row: L=%d amax=%.17g ok=%u w1=%d digits ret %d (%d,%d)\n",
                   dt ? "bf16" : "fp16", L, (double)amax, ok, w1, ret, q0, q1);
            ++bad_zero;
        }
    }
    printf("scales: %lld scale-edge checks, %lld scale-edge mismatches, %lld all-zero "
           "mismatches\n",
           checked, bad, bad_zero);
    if (bad) fail_at("scales: scale-edge");
    if (bad_zero) fail_at("scales: all-zero row");
}

/* ------------------------------ mode: rne ------------------------------ */

static void check_rne_pair(int dt, unsigned long long a, int f, int s, long long* bad,
                           long long* checked) {
    double v = ldexp((double)a * (s ? -1.0 : 1.0), f);
    unsigned want = RNEc(v, dt);
    unsigned got = dt ? i8_rne_bf16_int(a, f, s) : i8_rne_f16_int(a, f, s);
    ++*checked;
    if (want != got) {
        if (*bad < 5)
            printf("      %s rne mismatch a=%llu f=%d s=%d: int %04x, fp64 %04x (v=%.17g)\n",
                   dt ? "bf16" : "fp16", a, f, s, got, want, v);
        ++*bad;
    }
}

static void mode_rne(void) {
    long long bad = 0, checked = 0;
    for (int dt = 0; dt < 2; ++dt) {
        int flo = dt ? -140 : -60, fhi = dt ? 130 : 20;
        int alo = dt ? 1024 : 4096;
        /* exhaustive small-a grid (includes every tie and carry at the 11/8-bit grids) */
        for (unsigned long long a = 1; a <= (unsigned long long)alo; ++a)
            for (int f = flo; f <= fhi; ++f)
                for (int s = 0; s < 2; ++s) check_rne_pair(dt, a, f, s, &bad, &checked);
        /* random wide-a grid (the combine's D_int range and beyond) */
        for (int i = 0; i < 500000; ++i) {
            unsigned long long a = 1ull + (rng() >> 20); /* < 2^44 */
            int f = flo - 5 + (int)(rng() % (unsigned)(fhi - flo + 11));
            int s = (int)(rng() & 1ull);
            check_rne_pair(dt, a, f, s, &bad, &checked);
        }
        /* exact ties at the rounding grid: a = 2^k + 2^(k-w) with w the kept-bit width */
        for (int k = 12; k <= 44; ++k) {
            unsigned long long a = (1ull << k) + (1ull << (k - (dt ? 8 : 11)));
            for (int f = -3; f <= 3; ++f)
                for (int s = 0; s < 2; ++s) check_rne_pair(dt, a, f, s, &bad, &checked);
            a = (1ull << k) - (1ull << (k - (dt ? 8 : 11))); /* one under the tie */
            for (int f = -1; f <= 1; ++f) check_rne_pair(dt, a, f, 0, &bad, &checked);
        }
        /* subnormal and overflow boundaries */
        for (int f = -30; f <= -14; ++f)
            for (unsigned a = 1; a <= 8192u; a += (a < 600 ? 1 : 137))
                for (int s = 0; s < 2; ++s) check_rne_pair(dt, a, f, s, &bad, &checked);
        for (int f = dt ? 118 : 12; f <= (dt ? 132 : 22); ++f)
            for (unsigned a = 1000u; a <= 4096u; a += 7)
                for (int s = 0; s < 2; ++s) check_rne_pair(dt, a, f, s, &bad, &checked);
        /* signed scaled wrappers */
        for (int i = 0; i < 20000; ++i) {
            long long D = (long long)(1 + rng() % 1000000000ull) * ((rng() & 1ull) ? -1 : 1);
            int f = (int)(rng() % 31ull) - 15;
            int sgn = (int)(rng() & 1ull);
            double v = ldexp((double)D, f) * (sgn ? -1.0 : 1.0);
            unsigned want = RNEc(v, dt);
            unsigned got = dt ? i8_rne_bf16_scaled(D, f, sgn) : i8_rne_f16_scaled(D, f, sgn);
            ++checked;
            if (want != got) ++bad;
        }
    }
    printf("rne: %lld point checks, %lld mismatches\n", checked, bad);
    if (bad) fail_at("rne: int vs fp64 mismatch");
}

/* ------------------------------ mode: round (§3.7, stage B1) ------------------------------ */

/* Independent rounding-scale oracle: the smallest Lp with amax*2^-Lp <= W (exact fp64 compare;
 * amax of a half is exact in fp64, so this is the pinned ceil formula without bit counting). */
static int oracle_scale(double amax, int W) {
    for (int lp = -310; lp <= 310; ++lp)
        if (amax * ldexp(1.0, -(double)lp) <= (double)W) return lp;
    return 310; /* unreachable for finite half values */
}

/* Independent rounding oracle: n = RNE(x*2^-Lp), exact residual |x - 2^Lp*n| (exact in fp64:
 * when n != 0, Lp - ex <= 13, so x and 2^Lp*n are integer multiples of 2^ex less than 2^30
 * quanta apart), digits by the mod formulation. Returns nonzero iff non-finite or |n| > W. */
static int oracle_rq(double v, int Lp, int W, int* q0, int* q1, double* res) {
    *q0 = 0;
    *q1 = 0;
    *res = 0.0;
    if (v == 0.0) return 0;
    if (!isfinite(v)) return 1;
    double t = ldexp(v, -(double)Lp); /* exact */
    if (t >= 4611686018427387904.0) return 1; /* |n| >= 2^62: beyond any window (guard the cast) */
    double fl = floor(t);
    double r = t - fl;
    long long n = (long long)fl;
    if (r > 0.5 || (r == 0.5 && (n & 1ll))) n += 1; /* round-to-nearest-even */
    double sv = ldexp((double)n, Lp);               /* exact */
    *res = fabs(v - sv);                            /* exact (integer quanta) */
    if (n > (long long)W || n < -(long long)W) return 1;
    long long rr = ((n + 128) % 256 + 256) % 256;
    long long q0v = rr - 128;
    long long q1v = (n - q0v) / 256;
    if (q0v < -128 || q0v > 127 || q1v < -127 || q1v > 127) return 1;
    *q0 = (int)q0v;
    *q1 = (int)q1v;
    return 0;
}

static int RQD(unsigned b, int Lp, int W, int* q0, int* q1, int* rm, int* re, int dt) {
    return dt ? i8_rq_digits_bf16(b, Lp, W, q0, q1, rm, re)
              : i8_rq_digits_f16(b, Lp, W, q0, q1, rm, re);
}
static int RQS(unsigned maxbits, int W, int dt) {
    return dt ? i8_rq_scale_bf16(maxbits, W) : i8_rq_scale_f16(maxbits, W);
}

static void mode_round(void) {
    long long scale_bad = 0, bound_bad = 0, reskey_bad = 0, digits_bad = 0, res_bad = 0;
    long long exact0_bad = 0, gemm_bad = 0, checked = 0;
    static unsigned bits[4096];
    for (int dt = 0; dt < 2; ++dt) {
        /* (a) the scale: every finite pattern as the row max, both windows — the pinned
         * ceil(log2(amax/W)) formula, plus its window property RNE(amax*2^-Lp) <= W */
        for (unsigned b = 1; b < 0x10000u; ++b) {
            if (!FIN(b, dt) || ISZ(b, dt)) continue;
            double amax = fabs(V(b, dt));
            for (int wi = 0; wi < 2; ++wi) {
                int W = wi ? I8_W_SEG2 : I8_W_SEG1;
                int lp = RQS(b, W, dt);
                int want = oracle_scale(amax, W);
                ++checked;
                if (lp != want) {
                    if (scale_bad < 5)
                        printf("      %s scale mismatch bits=%04x W=%d: got Lp=%d, brute %d "
                               "(amax=%.17g)\n",
                               dt ? "bf16" : "fp16", b, W, lp, want, amax);
                    ++scale_bad;
                }
                double t = ldexp(amax, -(double)lp);
                double fl = floor(t);
                double r = t - fl;
                long long n = (long long)fl;
                if (r > 0.5 || (r == 0.5 && (n & 1ll))) n += 1;
                if (n > (long long)W) ++scale_bad; /* the window must hold at the chosen scale */
            }
        }
        /* (b-e) digits + exact residual + half-unit bound + reskey packing, adversarial bits
         * x every scale x both windows, against the independent fp64 oracle */
        int nb = 0;
        for (unsigned b = 0; b < 0x10000u && nb < 4096; ++b) {
            unsigned m = b & (dt ? 0x7fu : 0x3ffu);
            if ((m == 0 || m == (dt ? 0x7fu : 0x3ffu) || (b & 7u) == 0) && nb < 4096) bits[nb++] = b;
        }
        while (nb < 2048) {
            unsigned b = (unsigned)(rng() & 0xffffu);
            if (FIN(b, dt)) bits[nb++] = b;
        }
        for (int Lp = SMIN(dt); Lp <= SMAX(dt); ++Lp) {
            for (int wi = 0; wi < 2; ++wi) {
                int W = wi ? I8_W_SEG2 : I8_W_SEG1;
                for (int i = 0; i < nb; ++i) {
                    unsigned b = bits[i];
                    if (!FIN(b, dt)) continue;
                    double v = V(b, dt);
                    int e0, e1;
                    double res;
                    int eret = oracle_rq(v, Lp, W, &e0, &e1, &res);
                    int q0, q1, rm, re;
                    int gret = RQD(b, Lp, W, &q0, &q1, &rm, &re, dt);
                    ++checked;
                    if (gret != eret || (gret == 0 && (q0 != e0 || q1 != e1))) {
                        if (digits_bad < 5)
                            printf("      %s rq digits mismatch bits=%04x Lp=%d W=%d: got ret %d "
                                   "(%d,%d), oracle ret %d (%d,%d)\n",
                                   dt ? "bf16" : "fp16", b, Lp, W, gret, q0, q1, eret, e0, e1);
                        ++digits_bad;
                    }
                    if (gret == 0 && eret == 0) { /* the residual is defined when served */
                        double gotres = ldexp((double)rm, re);
                        DblU a, b2;
                        a.d = gotres;
                        b2.d = res;
                        if (a.u != b2.u) {
                            if (res_bad < 5)
                                printf("      %s rq residual mismatch bits=%04x Lp=%d W=%d: got "
                                       "%.17g, oracle %.17g\n",
                                       dt ? "bf16" : "fp16", b, Lp, W, gotres, res);
                            ++res_bad;
                        }
                        if (gotres > ldexp(1.0, Lp - 1)) { /* the half-unit bound s/2 */
                            if (bound_bad < 5)
                                printf("      %s half-unit bound VIOLATED bits=%04x Lp=%d W=%d: "
                                       "residual %.17g > s/2 %.17g\n",
                                       dt ? "bf16" : "fp16", b, Lp, W, gotres,
                                       ldexp(1.0, Lp - 1));
                            ++bound_bad;
                        }
                        unsigned long long key = i8_rq_reskey(rm, re);
                        if (i8_rq_reskey_value(key) != gotres) {
                            if (reskey_bad < 5)
                                printf("      %s reskey round-trip mismatch bits=%04x Lp=%d: "
                                       "key->%.17g != %.17g\n",
                                       dt ? "bf16" : "fp16", b, Lp, i8_rq_reskey_value(key),
                                       gotres);
                            ++reskey_bad;
                        }
                        /* the key's order must be the value's order (the kernel's exact max) */
                        unsigned long long key2 = i8_rq_reskey(rm + 1, re);
                        if (rm + 1 < 4096 &&
                            ((key2 > key) != (ldexp((double)(rm + 1), re) > gotres)))
                            ++reskey_bad;
                    }
                }
            }
        }
        /* (f) budget = 0 restores the exact path: on the exactness corpus, the rounding path
         * serves a row at residual 0 IFF the exact predicate serves it, and through the pinned
         * order the GEMM values are bit-identical (the amendment's strict-policy claim) */
        for (int rep = 0; rep < 400; ++rep) {
            int kind = (int)(rng() % 5ull);
            int len = 1 + (int)(rng() % 32ull);
            for (int i = 0; i < len; ++i) {
                double v = 0.0;
                switch (kind) {
                case 0: v = (double)((long long)(rng() % 255ull) - 127); break;
                case 1: v = ldexp((double)((long long)(rng() % 255ull) - 127), (int)(rng() % 5ull) - 2); break;
                case 2: {
                    static const long long tab[] = {128, 384, 640,  -128, -384, 1152, 3,   5,
                                                    127, -1,  1024, 1280, -640, 9,    256, 127};
                    v = (double)tab[rng() % (sizeof tab / sizeof tab[0])];
                    break;
                }
                case 3: {
                    long long c = 2 * (long long)(rng() % 49ull) + 1;
                    v = (double)(c + 2 * (long long)(rng() % 3ull) - 1);
                    break;
                }
                default: v = ldexp((double)(rng() % 128ull), dt ? -133 : -24); break;
                }
                bits[i] = RNEc(v, dt);
            }
            struct BR br = brute_row(bits, len, dt);
            unsigned maxbits = 0;
            for (int i = 0; i < len; ++i) {
                unsigned mag = bits[i] & 0x7fffu;
                if (mag > maxbits) maxbits = mag;
            }
            for (int wi = 0; wi < 2; ++wi) {
                int W = wi ? I8_W_SEG2 : I8_W_SEG1;
                int exact_pass = br.finite && br.anynonzero &&
                                 br.amax * ldexp(1.0, -(double)br.L) <= (double)W;
                int Lp = RQS(maxbits, W, dt);
                int rq_exact = 1, any_fail = 0;
                for (int i = 0; i < len; ++i) {
                    int q0, q1, rm, re;
                    if (RQD(bits[i], Lp, W, &q0, &q1, &rm, &re, dt) != 0) any_fail = 1;
                    if (rm != 0) rq_exact = 0;
                }
                ++checked;
                if (any_fail || rq_exact != exact_pass) {
                    if (exact0_bad < 5)
                        printf("      %s budget0 serving mismatch kind=%d W=%d: rq_exact=%d "
                               "exact_pass=%d any_fail=%d (brute L=%d amax=%.17g)\n",
                               dt ? "bf16" : "fp16", kind, W, rq_exact, exact_pass, any_fail, br.L,
                               br.amax);
                    ++exact0_bad;
                }
            }
        }
        /* the real (f) value check: pairs of rows through the pinned order, exact vs rq digits */
        for (int rep = 0; rep < 300; ++rep) {
            int dt2 = dt;
            unsigned ra[16], rb[16];
            int len = 8;
            for (int i = 0; i < len; ++i) {
                double v = (double)((long long)(rng() % 255ull) - 127);
                if (rng() & 1ull) v = ldexp(v, (int)(rng() % 4ull) - 2);
                ra[i] = RNEc(v, dt2);
                v = (double)((long long)(rng() % 255ull) - 127);
                if (rng() & 1ull) v = ldexp(v, (int)(rng() % 4ull) - 2);
                rb[i] = RNEc(v, dt2);
            }
            for (int wi = 0; wi < 2; ++wi) {
                int W = wi ? I8_W_SEG2 : I8_W_SEG1;
                struct BR ba = brute_row(ra, len, dt2), bb = brute_row(rb, len, dt2);
                unsigned ma = 0, mb = 0;
                for (int i = 0; i < len; ++i) {
                    if ((ra[i] & 0x7fffu) > ma) ma = ra[i] & 0x7fffu;
                    if ((rb[i] & 0x7fffu) > mb) mb = rb[i] & 0x7fffu;
                }
                int pa = ba.finite && ba.anynonzero &&
                         ba.amax * ldexp(1.0, -(double)ba.L) <= (double)W;
                int pb = bb.finite && bb.anynonzero &&
                         bb.amax * ldexp(1.0, -(double)bb.L) <= (double)W;
                if (!pa || !pb) continue;
                int Lpa = RQS(ma, W, dt2), Lpb = RQS(mb, W, dt2);
                long long dexact = 0, drq = 0;
                double dot = 0.0;
                for (int i = 0; i < len; ++i) {
                    int q0a, q1a, q0b, q1b, rm, re, q0ar, q1ar, q0br, q1br;
                    expected_digits(V(ra[i], dt2), ba.L, W, &q0a, &q1a);
                    expected_digits(V(rb[i], dt2), bb.L, W, &q0b, &q1b);
                    RQD(ra[i], Lpa, W, &q0ar, &q1ar, &rm, &re, dt2);
                    RQD(rb[i], Lpb, W, &q0br, &q1br, &rm, &re, dt2);
                    dexact += ((long long)q0a + 256ll * q1a) * ((long long)q0b + 256ll * q1b);
                    drq += ((long long)q0ar + 256ll * q1ar) * ((long long)q0br + 256ll * q1br);
                    dot += V(ra[i], dt2) * V(rb[i], dt2);
                }
                double vexact = ldexp((double)dexact, ba.L + bb.L);
                double vrq = ldexp((double)drq, Lpa + Lpb);
                ++checked;
                DblU u1, u2, u3;
                u1.d = vexact;
                u2.d = vrq;
                u3.d = dot;
                if (u1.u != u2.u || u1.u != u3.u) {
                    if (exact0_bad < 8)
                        printf("      %s budget0 pinned-order mismatch W=%d: exact %.17g rq %.17g "
                               "dot %.17g\n",
                               dt2 ? "bf16" : "fp16", W, vexact, vrq, dot);
                    ++exact0_bad;
                }
            }
        }
        /* (g) the load-bearing measured bound on a full small GEMM (2x2-full config, both
         * sides rounded): every output element within the measured-residual bound */
        for (int rep = 0; rep < 60; ++rep) {
            const int M = 4, N = 4, K = 16;
            unsigned A[4][16], B[4][16];
            for (int i = 0; i < M; ++i)
                for (int l = 0; l < K; ++l) {
                    double v = ldexp((double)((long long)(rng() % 1023ull) - 511),
                                     -((int)(rng() % 7ull))); /* multiples of 2^-6, |x| <= 8 */
                    A[i][l] = RNEc(v, dt);
                }
            for (int j = 0; j < N; ++j)
                for (int l = 0; l < K; ++l) {
                    double v = ldexp((double)((long long)(rng() % 1023ull) - 511),
                                     -((int)(rng() % 7ull)));
                    B[j][l] = RNEc(v, dt);
                }
            int La[4], Lb[4];
            double resA[4], resB[4];
            long long SA[4], SB[4];
            unsigned ma = 0, mb = 0;
            for (int i = 0; i < M; ++i)
                for (int l = 0; l < K; ++l)
                    if ((A[i][l] & 0x7fffu) > ma) ma = A[i][l] & 0x7fffu;
            for (int j = 0; j < N; ++j)
                for (int l = 0; l < K; ++l)
                    if ((B[j][l] & 0x7fffu) > mb) mb = B[j][l] & 0x7fffu;
            La[0] = RQS(ma, I8_W_SEG2, dt); /* one row scale from the whole matrix's max: the
                                             * GEMM contract scales per OUTPUT channel, but the
                                             * bound machinery is per row; use the joint max so
                                             * every row shares one scale (a valid choice) */
            for (int i = 1; i < M; ++i) La[i] = La[0];
            Lb[0] = RQS(mb, I8_W_SEG2, dt);
            for (int j = 1; j < N; ++j) Lb[j] = Lb[0];
            int serve = 1;
            for (int i = 0; i < M; ++i) {
                resA[i] = 0.0;
                SA[i] = 0;
                for (int l = 0; l < K; ++l) {
                    int q0, q1, rm, re;
                    if (RQD(A[i][l], La[i], I8_W_SEG2, &q0, &q1, &rm, &re, dt) != 0) serve = 0;
                    double r = ldexp((double)rm, re);
                    if (r > resA[i]) resA[i] = r;
                    long long n = (long long)q0 + 256ll * q1;
                    SA[i] += (n < 0 ? -n : n);
                }
            }
            for (int j = 0; j < N; ++j) {
                resB[j] = 0.0;
                SB[j] = 0;
                for (int l = 0; l < K; ++l) {
                    int q0, q1, rm, re;
                    if (RQD(B[j][l], Lb[j], I8_W_SEG2, &q0, &q1, &rm, &re, dt) != 0) serve = 0;
                    double r = ldexp((double)rm, re);
                    if (r > resB[j]) resB[j] = r;
                    long long n = (long long)q0 + 256ll * q1;
                    SB[j] += (n < 0 ? -n : n);
                }
            }
            if (!serve) continue;
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < M; ++i) {
                    long long d = 0;
                    double dot = 0.0;
                    for (int l = 0; l < K; ++l) {
                        int q0a, q1a, q0b, q1b, rm, re;
                        RQD(A[i][l], La[i], I8_W_SEG2, &q0a, &q1a, &rm, &re, dt);
                        RQD(B[j][l], Lb[j], I8_W_SEG2, &q0b, &q1b, &rm, &re, dt);
                        d += ((long long)q0a + 256ll * q1a) * ((long long)q0b + 256ll * q1b);
                        dot += V(A[i][l], dt) * V(B[j][l], dt);
                    }
                    unsigned got = dt ? i8_rne_bf16_scaled(d, La[i] + Lb[j], 0)
                                      : i8_rne_f16_scaled(d, La[i] + Lb[j], 0);
                    /* compare against the EXACT PATH'S OUTPUT (want = the pinned epilogue on
                     * the fp64 dot), inf clamped to the overflow threshold (65520 for fp16,
                     * 2^128 for bf16): |got - want| <= |got - pre| + |pre - dot| + |dot -
                     * want| <= bound + one rounding each way = bound + 2 ulps of the clamp */
                    unsigned want = RNEc(dot, dt);
                    int gotinf = dt ? ((got & 0x7f80u) == 0x7f80u) : ((got & 0x7c00u) == 0x7c00u);
                    int wantinf = dt ? ((want & 0x7f80u) == 0x7f80u) : ((want & 0x7c00u) == 0x7c00u);
                    double thresh = dt ? ldexp(1.0, 128) : 65520.0;
                    double clampg = gotinf ? ((got & 0x8000u) ? -thresh : thresh) : V(got, dt);
                    double clampw = wantinf ? ((want & 0x8000u) ? -thresh : thresh) : V(want, dt);
                    double err = fabs(clampg - clampw);
                    double bound = ldexp(1.0, Lb[j]) * (double)SB[j] * resA[i] +
                                   ldexp(1.0, La[i]) * (double)SA[i] * resB[j] +
                                   2.0 * (double)K * resA[i] * resB[j] +
                                   2.0 * (dt ? ldexp(1.0, ilogb(fabs(clampw)) - 7)
                                             : ldexp(1.0, ilogb(fabs(clampw)) - 10));
                    ++checked;
                    if (err > bound * (1.0 + 1e-12)) {
                        if (gemm_bad < 5)
                            printf("      %s gemm bound VIOLATED (%d,%d): err %.6g > bound %.6g "
                                   "(resA %.3g resB %.3g gotinf %d wantinf %d dot %.6g)\n",
                                   dt ? "bf16" : "fp16", i, j, err, bound, resA[i], resB[j],
                                   gotinf, wantinf, dot);
                        ++gemm_bad;
                    }
                }
        }
    }
    printf("round: %lld checks, %lld scale, %lld digits, %lld residual, %lld half-unit bound, "
           "%lld reskey, %lld budget0-exact, %lld gemm-bound\n",
           checked, scale_bad, digits_bad, res_bad, bound_bad, reskey_bad, exact0_bad, gemm_bad);
    if (scale_bad) fail_at("round: scale vs brute");
    if (digits_bad || res_bad) fail_at("round: digits vs oracle");
    if (bound_bad) fail_at("round: half-unit bound");
    if (reskey_bad) fail_at("round: reskey accounting");
    if (exact0_bad) fail_at("round: budget0 exactness");
    if (gemm_bad) fail_at("round: gemm bound");
}

/* ------------------------------ main: one mode per process ------------------------------ */

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "all";
    int all = !strcmp(mode, "all");
    if (all || !strcmp(mode, "window")) mode_window();
    if (all || !strcmp(mode, "split")) mode_split();
    if (all || !strcmp(mode, "oneseg")) mode_oneseg();
    if (all || !strcmp(mode, "bf16sub")) mode_bf16sub();
    if (all || !strcmp(mode, "scales")) mode_scales();
    if (all || !strcmp(mode, "rne")) mode_rne();
    if (all || !strcmp(mode, "round")) mode_round();
    if (g_bad) {
        printf("FAIL int8-stage1 %s (%d failing checks)\n", mode, g_bad);
        return 1;
    }
    printf("ok int8-stage1 %s\n", mode);
    return 0;
}
