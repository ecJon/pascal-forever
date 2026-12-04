/* Kernel arguments of the bf16 cuBLAS runtime (crates/vf-fwdgen/bf16tc/runtime.c, gcc) and its kernels
 * (crates/vf-fwdgen/bf16tc/kernels.cu, nvcc). Plain C types only, so that both compilers lay them out alike
 * (x86-64 LP64): the runtime passes each structure by value as the kernel's only parameter. */
#ifndef VF_BF16_ABI_H
#define VF_BF16_ABI_H

#define VF_BF16_SENT (-32768)              /* exponent of a row or column that failed the check */
#define VF_BF16_FB_TN_SMEM (44 * 1024)     /* dynamic shared memory of vf_bf16_fallback_tn */

/* One operand of the tensor-core path: R vectors of length k along the reduction dimension.
 * Element l of vector v is src[v * vstride + l * lstride] (bf16 bits). Its fp16 copy is
 * dst[v * dvstride + l * dlstride] for l < kp (zero for k <= l < kp). */
typedef struct {
    const unsigned short *src;
    long long vstride, lstride;
    unsigned short *dst;
    long long dvstride, dlstride;
    int *e;          /* exponent per vector, or VF_BF16_SENT */
    int *list;       /* indices (base + v) of the failed vectors, in no particular order */
    int *count;      /* number of failed vectors (zeroed by the runtime once per call); NULL: not counted */
    int R;           /* number of vectors (0: segment absent) */
    int contig;      /* lstride == 1: one warp per vector */
    int vec;         /* contig and 16-byte loads possible */
    int nblocks;     /* blocks of the launch that serve this segment */
    int base;        /* index in the call of vector 0 (the chunk's first row or column) */
    int lim;         /* entries of list (the call's rows or columns) */
} VfSeg;

typedef struct {
    VfSeg seg[2];    /* 0: rows of op(A), 1: columns of op(B) */
    int k, kp;
} VfScaleArgs;

/* Output side, shared by the epilogue, the fallback and the skinny kernels.
 * D(i, j) = alpha * acc, then + beta * C(i, j) by one fused multiply-add when beta != 0, then
 * + bias[i]. C is read only when beta != 0. */
typedef struct {
    const void *C;
    long long ldc;
    void *D;
    long long ldd;
    const void *bias;
    const float *alpha_p, *beta_p;  /* device pointer mode: read when the kernel runs */
    float alpha, beta;              /* host pointer mode */
    int dtype;                      /* C and D: 0 fp32, 1 bf16 */
    int btype;                      /* bias: -1 none, 0 fp32, 1 bf16 */
    int beta_mode;                  /* 0: host beta == 0, 1: host beta != 0, 2: device */
    int pad_;
} VfOut;

typedef struct {
    const float *cp;      /* partials: element (i, j) of slice s at cp[s * cpstride + j * mc + i] */
    long long cpstride;
    const int *eA, *eB;
    int ns, mc, n, pad_;
    VfOut o;
} VfEpiArgs;

typedef struct {
    const unsigned short *A;   /* op(A)(i, l) = A[i * a_si + l * a_sl] */
    long long a_si, a_sl;
    const unsigned short *B;   /* op(B)(l, j) = B[l * b_sl + j * b_sj] */
    long long b_sl, b_sj;
    const int *cntA, *listA, *eA;
    const int *cntB, *listB, *eB;
    unsigned long long *stats; /* the context's counters for the exit report, or NULL: [0] calls with failed rows or
                                * columns, [1] those with more than a quarter of their rows or of their columns
                                * failed, [2] the elements the fallback computed */
    int mc, n, k, pad_;
    VfOut o;
} VfFbArgs;

/* The skinny path: every element is one fp32 fused multiply-add chain over l = 0..k-1 of the bf16
 * operands, as in the fallback; no workspace. */
typedef struct {
    const unsigned short *A;   /* op(A)(i, l) = A[i * a_si + l * a_sl] */
    long long a_si, a_sl;
    const unsigned short *B;   /* op(B)(l, j) = B[l * b_sl + j * b_sj] */
    long long b_sl, b_sj;
    int m, n, k, pad_;
    VfOut o;
} VfSkArgs;

/* Verify mode (VF_CUBLAS_BF16_VERIFY=1): a call's output against cuBLAS 12.9's result of the same call, written to a
 * scratch buffer, bit for bit: every element, or (eA and eB given) the tensor-core path's fallback elements, those of
 * a failed row or column. */
typedef struct {
    const void *D;             /* the call's output */
    long long ldd;
    const void *S;             /* 12.9's output, in the scratch buffer */
    long long lds;
    const int *eA, *eB;        /* the tensor-core path's check results (VF_BF16_SENT: failed), or NULL */
    unsigned long long *slot;  /* the call's signature: [0] calls verified, [1] calls that differed, [2] elements that
                                * differed, [3] the first element that differed (1 + i + j m; 0: none yet), [4] its
                                * bits: the call's in the high half, 12.9's in the low half */
    unsigned *call;            /* the stream's counters of one call: [0] elements that differed, [1] blocks done;
                                * zero before and after each call */
    int m, n, dtype, pad_;
} VfCmpArgs;

/* A copy of n 2-byte units: C into the scratch buffer, before a call that reads C writes D, which may be C. */
typedef struct {
    const unsigned short *src;
    unsigned short *dst;
    long long n;
} VfCopyArgs;

/* Pascal (sm_61) fp32 path: exact conversion of up to two column-major bf16 matrices (rows x cols,
 * leading dimension ld_src) to fp32 (leading dimension ld_dst, a multiple of 8 floats, 16-byte aligned).
 * vec == 1 when src is 16-byte aligned and ld_src is a multiple of 8 (16-byte loads, 16-byte stores). */
typedef struct {
    const unsigned short *src;
    float *dst;
    long long ld_src, ld_dst;
    int rows, cols;
    int vec;
    int nblocks; /* blocks of the launch that serve this segment (0: absent) */
} VfCvtSeg;

typedef struct {
    VfCvtSeg seg[2];
} VfCvtArgs;

/* Pascal (sm_61) fp32 path epilogue: reads the fp32 SGEMM output src (mc x n, leading dimension lds,
 * a multiple of 8 floats, 16-byte aligned), applies alpha, optional beta * C and bias, and writes D
 * as bf16 (rounded to nearest even, NaN -> 0x7fff) or fp32. */
typedef struct {
    const float *src;
    long long lds;
    int mc, n;
    VfOut o;
} VfF32EpiArgs;

/* ---- the adaptive int8-slice path (VF_INT8_GEMM=adaptive, docs/pascal-int8-gemm-design.md) ----
 * One launch quantizes both operands: per vector (a row of op(A), a column of op(B)), the
 * window-filling rounding scales of the one- and two-segment windows (2^127 and 2^32511 capacity,
 * int8_slice.h's i8_rq_scale_*), the RNE digits at both windows (q0q1 the two-segment slices, r0
 * the one-segment one), and each vector's exact max residual as a 64-bit key (i8_rq_reskey), from
 * which the kernel folds the side's failure counts and a histogram of the per-vector error
 * exponents. The runtime reads the counts back once per call, chooses k in {1, 2} per side by the
 * measured error against VF_INT8_ERR_BUDGET, and refuses the call to the fp32 path when a side has
 * no k (or non-finite input). */
#define VF_I8_HIST 24 /* error exponent buckets, -16 .. +7: one per vector, both windows */

typedef struct {
    const unsigned short *src; /* bits; element l of vector v at src[v * vstride + l * lstride] */
    long long vstride, lstride;
    unsigned char *q0, *q1; /* the two-segment digit slices, vector-major, kp bytes per vector */
    unsigned char *r0;      /* the one-segment digit slice, likewise */
    int *L, *L1;            /* the two-/one-segment scale exponent per vector */
    int *fails;             /* [0] vectors failing the one-segment budget, [1] the two-segment one,
                             * [2] max one-segment error exponent, [3] max two-segment one (INT_MIN
                             * init; atomicMax) */
    unsigned *hist;         /* VF_I8_HIST buckets: the one-segment per-vector error exponent */
    int R;                  /* vectors (0: segment absent) */
    int contig;             /* lstride == 1: the vector staged with 16-byte loads when vec */
    int vec;                /* contig and the base of every vector 16-byte aligned, kp % 8 == 0 */
    int budget;             /* log2 of the error budget (< 0), or -1000 for the exact policy */
    int nblocks;            /* blocks of the launch that serve this segment */
} VfI8Seg;

typedef struct {
    VfI8Seg seg[2]; /* 0: rows of op(A), 1: columns of op(B) */
    int k, kp;
    int dtype; /* the bits' type, both segments: 1 fp16, 2 bf16 */
    int pad_;
} VfI8QuantArgs;

/* Output side of the int8 path: D(i, j) = rne(alpha * 2^(La[i] + Lb[j]) * D_int + beta * C + bias),
 * the pinned fp64 order. dtype: 1 fp16, 2 bf16 (C and D). */
typedef struct {
    const void *C;
    long long ldc;
    void *D;
    long long ldd;
    const void *bias;
    const float *alpha_p, *beta_p;
    float alpha, beta;
    int dtype;     /* 1 fp16, 2 bf16 */
    int btype;     /* bias: -1 none, 0 fp32, 1 dtype */
    int beta_mode; /* 0: host beta == 0, 1: host beta != 0, 2: device */
    int pad_;
} VfI8Out;

/* The combine epilogue: the IGEMM outputs of one chunk of rows, summed by the configuration's
 * weights 256^w (fast: alpha a power of two, beta 0, no bias; else the pinned fp64 order). */
typedef struct {
    const int *g0, *g1, *g2, *g3; /* terms in the pinned order, element (i, j) at gt[j * m + i] */
    long long m;                  /* rows of the chunk */
    int n, ng;                    /* columns, terms (<= 4) */
    int w0, w1, w2, w3;           /* the weight exponents of terms 0..ng-1 */
    const int *La, *Lb;           /* scale exponents of the chunk's rows, and of every column */
    int aexp, asign;              /* alpha = (-1)^asign * 2^aexp when fast (asign 0 otherwise) */
    int fast;
    VfI8Out o;
} VfI8CombineArgs;

#endif
