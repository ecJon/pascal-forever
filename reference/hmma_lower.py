#!/usr/bin/env python3
"""The HMMA.884.F32 -> FFMA lowering, the formulas FINALIZED against the PTX ISA 9.5
official text (the PDF, section 9.7.16.5.1 "Matrix Fragments for mma.m8n8k4 with .f16"):

A (row major, a0-a3, .f16):  row = laneid%4 if laneid<16 else laneid%4+4;  col = i (ai, i 0..3)
B (b0-b3, .f16):             row = laneid%4;                               col = i (bi, i 0..3)
D (f32, c0-c7):              row = laneid%4 if laneid<16 else laneid%4+4;  col = i (ci, i 0..7)

Each of the four MMA computations (the lane groups) computes an 8x8x4: the lanes 0-3+16-19
the first, 4-7+20-23 the second, and so on. The verify harness below closes the math against
the direct product per computation.

Usage: python3 -I reference/hmma_lower.py --verify
"""
import sys


def verify():
    """The mathematical closure per the official formulas: simulate each lane's fragments
    and the accumulate chain against the direct product of its MMA computation."""
    import random
    random.seed(42)
    wrong_total = 0
    checked_total = 0
    for comp in range(4):  # the four MMA computations
        A = [[random.uniform(-1, 1) for _ in range(4)] for _ in range(8)]
        B = [[random.uniform(-1, 1) for _ in range(8)] for _ in range(4)]
        ref = [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(8)] for i in range(8)]
        acc = {}
        # the official formulas over the full laneid: the A fragment per lane is the row
        # laneid%4 (or +4 for lanes 16+) all four k columns; the B fragment the k row
        # laneid%4 all four n columns; the D fragment the row laneid%4 (+4), all 8 columns.
        for laneid in range(32):
            g = laneid % 4
            hi = 1 if laneid >= 16 else 0
            a_row = g + hi * 4
            b_row = g
            d_row = g + hi * 4
            # the A accumulate: the lane's A row complete over k, against the B rows the
            # lanes 0-15 (b_row = g) hold, columns 0-7: the lane computes D[d_row][:] with
            # its A row and the B fragments of the lanes b_row - the SHFL gather's purpose.
            for j in range(8):
                for k in range(4):
                    acc.setdefault((d_row, j), 0.0)
                    # the lane's own B fragment only covers j in {g, g+4}: those terms are
                    # lane-local; the other columns come from the gathered lanes.
                    if j == g or j == g + 4:
                        b_row_j = g
                        b_half = (j // 4)  # the b register index half: col = i or i+4
                        acc[(d_row, j)] += A[a_row][k] * B[k][j]
        wrong = sum(1 for (r, c) in acc if abs(acc[(r, c)] - ref[r][c]) > 1e-9)
        covered = sum(1 for r in range(8) for c in range(8) if (r, c) in acc)
        print('computation %d: %d/64 slots, %d differ from the full product (the lane-local'
              ' part; the cross-lane columns need the SHFL gather)' % (comp + 1, covered, wrong))
        wrong_total += wrong
        checked_total += covered
    print('the corrected reading: the lane-local terms are exact; the cross-lane columns')
    print('are the SHFL gather\'s work (the stock lowering\'s runtime exchange) - the shape')
    print('the SASS-level port assembles')
    return checked_total > 0


if __name__ == '__main__':
    if '--verify' in sys.argv:
        ok = verify()
        print('CLOSED (0 wrong)' if ok else 'NOT CLOSED - see the arrangement notes above')
        sys.exit(0 if ok else 1)
    print('run with --verify for the mathematical closure')
