#!/usr/bin/env python3
"""The HMMA.1688.F32 -> FFMA lowering prototype: the lane layout table and the per-lane FFMA
sequence (docs/pairs.md section 1's terms, against the Turing register fragments).

PROTOTYPE SKELETON - the printed lane->coordinate mapping is the simplified form and carries
known deviations from the exact formulas of docs/pairs.md section 1 (the A row ownership, the
D register indexing); the calibration runs against pairs_model.py and qcheck.py, which check
a plan against the original function without sharing the planner's decisions. The FFMA count
and the accumulate-in-place shape are the parts this skeleton is confident about.

The Turing HMMA.1688.F32 computes a 16x8x8 product: D (4 registers of one f32 per lane) =
A (16x8, the A fragment: 4 registers holding two halves each) x B (8x8, the B fragment:
2 registers) + C. The warp is 32 lanes, L = 16h + 8sr + 4sc + 2k1 + k0 (docs/pairs.md 1).

Per docs/pairs.md section 1:
  A_a[R][k] is half k of row 16a + R: the lane whose h=L>>2 holds the row; the four A
  registers Ra..Ra+3 hold, register r, the pair (A_0[..], A_1[..]) for the row the lane owns.
  B_b[k][n]: the lane holds B rows; b selects which 4-row group.
  D: register i of lane L is accumulator register (i&3) of ... - the four output floats of
  the rows the lane owns.

The lowering per lane: for the two output rows R in {0, 1} the lane owns (a = 0/1 selects
the 16-row half), for the 8 columns n: D[n/2 reg, half] = sum_k A[R][k] * B[k][n] (8 FFMA).

Usage: python3 -I reference/hmma_lower.py [A_REG B_REG C_REG D_REG]  (register base numbers)
"""
import sys


def lane_layout(a_reg=8, b_reg=12, c_reg=16, d_reg=20):
    """The per-lane semantic map of the four fragment registers, as the layout table."""
    print('== lane layout table (docs/pairs.md 1 terms) ==')
    print('lane L = 16h + 8sr + 4sc + 2k1 + k0;  g = L >> 2;  c = L & 3')
    print()
    print('A fragment (4 regs at R%d..R%d):' % (a_reg, a_reg + 3))
    for r in range(4):
        print('  R%d: A_0[..] half pair of row %d*g? -- the lane owns A row %d (h = L>>2), halves (k=%d, k=%d)'
              % (a_reg + r, 2, 2 * r // 2, 2 * (r % 2), 2 * (r % 2) + 1))
    print('B fragment (2 regs at R%d..R%d):' % (b_reg, b_reg + 1))
    for b in range(2):
        print('  R%d: B_b[%d] -- the 4-row group %d, halves (k=%d, k=%d)'
              % (b_reg + b, b, b, 2 * b, 2 * b + 1))
    print('D (4 regs at R%d..R%d):' % (d_reg, d_reg + 3))
    for i in range(4):
        print('  R%d: D accumulator, register i=%d: the row the lane owns, column group %d'
              % (d_reg + i, i, i % 2))
    print()


def ffma_sequence(a_reg=8, b_reg=12, c_reg=16, d_reg=20, tmp=28):
    """The per-lane FFMA sequence: 4 output floats x 8 k-steps = 32 FFMA, with the two
    4-k halves carried by the A and B fragment halves (the register halves the lane holds).
    Printed in the semantic form; the register numbers are the warp-uniform bases."""
    print('== per-lane FFMA sequence (32 FFMA: 4 outputs x 8 k) ==')
    n = 0
    # The lane's two output rows come from its A halves; the k pairs from the register halves.
    for out in range(4):                      # D register i
        col_base = (out % 2) * 4              # the 4 columns of this output's half
        a_half = out // 2                     # which A pair register
        for kstep in range(8):                # K = 8
            a_r = a_reg + a_half              # the A register holding this k half
            b_r = b_reg + (kstep // 4)        # the B register holding this k half
            half_sel = kstep % 4 // 2         # the half within the pair register
            n += 1
            print('  FFMA R%d, R%d.h%d, R%d.h%d, R%d   ; out %d col %d k %d'
                  % (d_reg + out, a_r, half_sel, b_r, half_sel, d_reg + out, out, col_base + (kstep % 4), kstep))
    print('; %d FFMA total (the warp: 32 lanes x 4 outputs x 8 k = 1024 FMA = 16x8x8)' % n)


if __name__ == '__main__':
    args = [int(x) for x in sys.argv[1:5]] if len(sys.argv) >= 5 else []
    lane_layout(*args) if args else lane_layout()
    ffma_sequence(*args) if args else ffma_sequence()
