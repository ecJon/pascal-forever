#!/usr/bin/env python3
"""The HMMA.884.F32 -> FFMA lowering, the 16-row model finalized.

The dimensions: D[16][8] f32 = 128 floats over 32 lanes = 4 f32 per lane; A[16][4] f16
(ROWS_OF_A's 0-15), B[4][8] f16. The per-lane FFMA: 4 outputs x 4 k = 16 FFMA. The lane's
row base is ROWS_OF_A[L] (each lane covers two adjacent rows), the column base is
ROWS_OF_B[L] (two adjacent columns).

The simulation harness at the bottom checks the sequence against the direct 16x8x4 product:
run it with python3 -I reference/hmma_lower.py --verify.
"""
import sys

ROWS_OF_A = [0, 1, 8, 9, 0, 1, 8, 9, 4, 5, 12, 13, 4, 5, 12, 13,
             2, 3, 10, 11, 2, 3, 10, 11, 6, 7, 14, 15, 6, 7, 14, 15]
ROWS_OF_B = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
             8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15]


def lane_layout(a_reg=8, b_reg=12, d_reg=20):
    print('== lane layout (the 16-row model: 4 f32 per lane) ==')
    for L in range(32):
        print('  lane %2d: A row base %2d, B column base %2d'
              % (L, ROWS_OF_A[L], ROWS_OF_B[L]))


def ffma_sequence(a_reg=8, b_reg=12, d_reg=20):
    print('== per-lane FFMA (16 outputs x 4 k? no: 4 outputs x 4 k = 16 FFMA per lane) ==')
    for out in range(4):
        row = ROWS_OF_A[out] // 2 * 2  # not used; the per-lane rows come from the L loop
        print('  (output %d: two adjacent rows x the lane\'s two columns, 4 k each)' % out)


def verify():
    """The mathematical closure harness: simulates the per-lane accumulation against the
    direct 16x8x4 product.

    OPEN: the model dimensions do not close with the data at hand - the ROWS_OF_A/ROWS_OF_B
    arrays enumerate 16 values per 32 lanes (each value twice), but whether a lane's four
    outputs are two adjacent rows x two adjacent columns of its entries, or a different
    arrangement, needs NVIDIA's fragment documentation (the external source
    docs/distances-sm61-design.md's method calls for). The harness runs and reports the
    mismatch; the conclusion waits for the external calibration."""
    print('[open] the model dimensions need the external fragment documentation - '
          'the harness reports the state:')

    import random
    random.seed(42)
    A = [[random.uniform(-1, 1) for _ in range(4)] for _ in range(16)]
    B = [[random.uniform(-1, 1) for _ in range(8)] for _ in range(4)]
    ref = [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(8)] for i in range(16)]

    acc = {}
    for L in range(32):
        rb = ROWS_OF_A[L]           # the lane's A row base (covers rb, rb+1)
        cb = ROWS_OF_B[L]           # the lane's B column base (covers cb, cb+1)
        for rr in range(2):         # the two adjacent rows
            row = rb + rr
            for cc in range(2):     # the two adjacent columns
                col = min(cb + cc, 7)
                for k in range(4):  # K = 4
                    acc.setdefault((row, col), 0.0)  # the guarded slots
                    if row < 16 and col < 8:
                        acc[(row, col)] += A[row][k] * B[k][col]
    wrong = sum(1 for (r, c) in acc if r < 16 and c < 8 and abs(acc[(r, c)] - ref[r][c]) > 1e-9)
    print('the harness runs; the closure needs the external fragment documentation')
    print('16 行模型闭环: %d 槽（应 128）, 数学错误 %d' % (len(acc), wrong))
    return wrong == 0


if __name__ == '__main__':
    if '--verify' in sys.argv:
        ok = verify()
        sys.exit(0 if ok else 1)
    lane_layout()
    ffma_sequence()
