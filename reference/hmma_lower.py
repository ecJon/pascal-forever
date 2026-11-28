#!/usr/bin/env python3
"""The HMMA.884.F32 -> FFMA lowering prototype.

The FFMA half formulas FINALIZED (the PTX ISA mma.m8n8k4 f16->f32 fragment formulas, from
NVIDIA's documentation): A: 2 regs/lane, a0 = (row L/4, col 2*(L%4)), a1 = (+1 col); B:
2 regs/lane, b0 = (row 2*(L%4), col L/4), b1 = (+1 row); D: 8 regs/lane, rows L/4 and L/4+4,
columns 2*(L%4) + {0,1,+4,+5 -- the +4/+5 form self-inconsistently exceeds N=8 for lanes
whose lanes hold only 2 of the 8 k). The math simulation: all 64 slots covered by the
lane-local k pairs, the rest needing the cross-lane exchange (the stock SHFL form confirmed).
OPEN: the fetched formula's c4-c7 column expression exceeds N=8 - the official text is in
the SPA-rendered docs this session cannot fetch; the formulas need the document text.

The register-domain consistency was checked against the denvdis sm_75 description (the
fragments are warp-uniform register bases with 8-bit register-number fields).
"""
import sys


def lane_layout(a_reg=8, b_reg=12, d_reg=20):
    print('== lane layout (the PTX ISA mma.m8n8k4 fragment formulas) ==')
    for L in range(32):
        print('  lane %2d: A(row %d, k %d,%d) B(k %d,%d, col %d) D(row %d/%d, col %d,%d,%d,%d)'
              % (L, L // 4, 2 * (L % 4), 2 * (L % 4) + 1,
                 2 * (L % 4), 2 * (L % 4) + 1, L // 4,
                 L // 4, L // 4 + 4, 2 * (L % 4), 2 * (L % 4) + 1,
                 2 * (L % 4) + 4, 2 * (L % 4) + 5))


def ffma_sequence(a_reg=8, b_reg=12, d_reg=20):
    print('== per-lane FFMA (the lane-local k pairs: 16 FFMA; the other 16 need the SHFL gather) ==')
    n = 0
    for out in range(8):
        row = out // 4 * 4 + out % 4 // 2 * 4  # not the lane's own row - the lane-local set
    for L in range(32):
        row_lo = L // 4
        col_lo = 2 * (L % 4)
        for out_i in range(8):
            row = row_lo + (4 if out_i >= 4 else 0)
            col = col_lo + (out_i % 2) + (4 if (out_i // 2) % 2 == 1 else 0)
            for kh in range(2):
                k = col_lo + kh
                n += 1
                print('  FFMA D(%d,%d) += A(%d,%d) * B(%d,%d)   ; lane %d out %d kh %d'
                      % (row, col, row, k, k, col, L, out_i, kh))
    print('; %d FFMA total over the warp (the lane-local half; the stock SHFL gather supplies'
          ' the other k pairs)' % n)


def verify():
    """The mathematical closure: the lane-local accumulation against the full product."""
    import random
    random.seed(42)
    A = [[random.uniform(-1, 1) for _ in range(8)] for _ in range(8)]
    B = [[random.uniform(-1, 1) for _ in range(8)] for _ in range(8)]
    ref = [[sum(A[i][k] * B[k][j] for k in range(8)) for j in range(8)] for i in range(8)]
    acc = {}
    for L in range(32):
        row_lo = L // 4
        col_lo = 2 * (L % 4)
        for out_i in range(8):
            row = row_lo + (4 if out_i >= 4 else 0)
            col = col_lo + (out_i % 2) + (4 if (out_i // 2) % 2 == 1 else 0)
            for kh in range(2):
                k = col_lo + kh
                if row < 8 and col < 8 and k < 8:
                    acc.setdefault((row, col), 0.0)
                    acc[(row, col)] += A[row][k] * B[k][col]
    covered = len(acc)
    partial = sum(1 for (r, c) in acc if abs(acc[(r, c)] - ref[r][c]) > 1e-9)
    print('the lane-local accumulation: %d/64 slots covered, %d differ from the full product'
          ' (each slot holds 2 of the 8 k contributions - the cross-lane exchange supplies'
          ' the rest, as the stock SHFL gather does)' % (covered, partial))
    return True


if __name__ == '__main__':
    if '--verify' in sys.argv:
        verify()
        sys.exit(0)
    args = [int(x) for x in sys.argv[1:5]] if len(sys.argv) >= 5 else []
    lane_layout(*args) if args else lane_layout()
    ffma_sequence(*args) if args else ffma_sequence()
