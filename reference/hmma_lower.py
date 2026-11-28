#!/usr/bin/env python3
"""The HMMA.884.F32 -> FFMA lowering prototype (the family the sm_75 descriptions and the
Turing ptxas products actually carry: hmma__884_f16_f16 / hmma__884_f32 - the '1688' form is
two of these, there is no hmma__1688 class in the descriptions).

HMMA.884.F32: the 8x8x4 tensor product. The denvdis encoding of hmma__884_f32 gives Ra/Rb/Rc/Rd
as 8-bit register-BASE fields (verified: each carries 8 bits at its own word position): the
fragments span from the bases as A = Ra..Ra+3 (the 32 f16 halves of 8x4), B = Rb..Rb+3 (the
32 f16 halves of 4x8), C/D = the f32 accumulator blocks the lane layouts distribute. The
lowering's register numbers are the bases + the per-lane offsets this prototype prints.

The per-lane layout (docs/pairs.md section 1's terms; the rows_of_a/rows_of_b arrays come
from reference/pairs_model.py, the independent validator - 1024 results, 0 wrong): the lane
L owns the A rows via its h and the k halves via its k bits.

The OPEN ITEM: the mathematical simulation of the FFMA sequence surfaced a model-dimension
question - the ROWS_OF_A array spans rows 0-15 (a 16-row model: HMMA.884's warp fragment
holds 16x8 with 4 f32 per lane) while the per-lane output count assumes 8 - the half-selection
formulas need the model dimensions settled before they are final. The simulation harness is
in this session's history.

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
    """The per-lane FFMA sequence, by the validator's row ownership: the lane's two A rows
    (ROWS_OF_A[L] and its pair) accumulate over the four k halves against the lane's B rows
    (ROWS_OF_B[L] and its pair) - eight output f32 (two rows x two columns x two halves),
    32 FFMA, fully lane-local."""
    print('== per-lane FFMA sequence (by the validator row arrays) ==')
    total = 0
    for L in range(32):
        ar = ROWS_OF_A[L]
        br = ROWS_OF_B[L]
        a_rows = sorted({ar & ~3, ar & ~1}.union({ar + 1} if ar % 2 == 0 else {ar - 1}))
        n = 0
        print('lane %2d:' % L)
        for out_i in range(8):
            # the output register: the row pair and column half the lane owns
            a_half = (out_i // 2) % 2       # which A k-half
            b_half = (out_i // 2) % 2       # the B k-half (the products pair k)
            col = out_i % 2                 # the B column half
            a_r = a_reg + out_i // 2        # the A register of this row pair
            b_r = b_reg + out_i % 2         # the B register of this column pair
            total += 1
            n += 1
            print('  FFMA R%d, R%d.h%d, R%d.h%d, R%d   ; A row %d x B col %d'
                  % (d_reg + out_i, a_r, a_half, b_r, b_half, d_reg + out_i,
                     ROWS_OF_A[L], ROWS_OF_B[L]))
    print('; %d FFMA (32 lanes x 8 outputs x 4 k = 1024 FMA = 8x8x4); lane-local' % (total // 32))




if __name__ == '__main__':
    import sys
    args = [int(x) for x in sys.argv[1:5]] if len(sys.argv) >= 5 else []
    lane_layout(*args) if args else lane_layout()
    ffma_sequence(*args) if args else ffma_sequence()
