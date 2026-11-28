#!/usr/bin/env python3
"""The HMMA.884.F32 -> FFMA lowering prototype (the family the sm_75 descriptions and the
Turing ptxas products actually carry: hmma__884_f16_f16 / hmma__884_f32 - the '1688' form is
two of these, there is no hmma__1688 class in the descriptions).

HMMA.884.F32: the 8x8x4 tensor product. The denvdis encoding of hmma__884_f32 gives Ra/Rb/Rc/Rd
as 8-bit register-BASE fields (verified: each carries 8 bits at its own word position): the
fragments span from the bases as A = Ra..Ra+3 (the 32 f16 halves of 8x4), B = Rb..Rb+3 (the
32 f16 halves of 4x8), C/D = the f32 accumulator blocks the lane layouts distribute. The
lowering's register numbers are the bases + the per-lane offsets this prototype prints.

The per-lane layout (docs/pairs.md section 1's terms): the lane L owns the A rows via its
h and the k halves via its k bits; the output registers are the eight f32 of the rows the
lane owns. The 8 outputs x 4 k = 32 FFMA per lane - the same count the 1688 analysis reached,
on the family the machines actually run.

Usage: python3 -I reference/hmma_lower.py [A_REG B_REG C_REG D_REG]
"""
import sys


# The exact row ownership, from reference/pairs_model.py (the independent validator: 1024
# results compared, 0 wrong).
ROWS_OF_A = [0, 1, 8, 9, 0, 1, 8, 9, 4, 5, 12, 13, 4, 5, 12, 13,
             2, 3, 10, 11, 2, 3, 10, 11, 6, 7, 14, 15, 6, 7, 14, 15]
ROWS_OF_B = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
             8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15]


def lane_layout(a_reg=8, b_reg=12, c_reg=16, d_reg=20):
    print('== lane layout (rows_of_a/rows_of_b from pairs_model.py, 1024/0) ==')
    for L in range(32):
        print('  lane %2d: A rows %2d,%2d,%2d,%2d | B rows %2d..%2d'
              % (L, ROWS_OF_A[L], ROWS_OF_A[L] + 1 if ROWS_OF_A[L] % 2 == 0 else ROWS_OF_A[L],
                 ROWS_OF_A[L] + 4 if ROWS_OF_A[L] < 4 else ROWS_OF_A[L] - 4,
                 ROWS_OF_A[L] + 8 if ROWS_OF_A[L] < 8 else ROWS_OF_A[L] - 8,
                 ROWS_OF_B[L], ROWS_OF_B[L]))
    print('  (the A fragment: the lane holds four halves of the rows its entry lists;')


def ffma_sequence(a_reg=8, b_reg=12, c_reg=16, d_reg=20):
    print('== per-lane FFMA sequence (32 FFMA: 8 outputs x 4 k) ==')
    n = 0
    for i in range(8):                    # the eight output f32
        for k in range(4):                # K = 4
            a_r = a_reg + (k % 2)         # the A pair register holding this k
            b_r = b_reg + (k % 2)         # the B pair register holding this k
            n += 1
            print('  FFMA R%d, R%d.h%d, R%d.h%d, R%d   ; out %d k=%d'
                  % (d_reg + i, a_r, k // 2, b_r, k // 2, d_reg + i, i, k))
    print('; %d FFMA total per lane (the warp: 32 x 8 x 4 = 1024 FMA = 8x8x4); '
          'the fragment layout is lane-local (no SHFL preamble)' % n)


if __name__ == '__main__':
    args = [int(x) for x in sys.argv[1:5]] if len(sys.argv) >= 5 else []
    lane_layout(*args) if args else lane_layout()
    ffma_sequence(*args) if args else ffma_sequence()
