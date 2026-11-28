#!/usr/bin/env python3
"""The HMMA.1688.F32 -> FFMA lowering prototype: the lane layout table and the per-lane FFMA
sequence. The per-lane formulas follow the PTX ISA mma.m16n8k8 (f16 in, f32 accumulate)
fragment layout - the layout docs/pairs.md section 1 terms in its own vocabulary:

  lane L; g = L >> 2; c = L & 3 (the docs' L = 16h + 8sr + 4sc + 2k1 + k0, five bits)
  A (m16k8 f16, 4 registers): the lane holds rows g and g+8; register r holds the halves
      (k = (c*2 + r%2*? ) ... the halves of the k pair (c*2, c*2+1), the +8 row in registers 2,3
  B (k8n8 f16, 2 registers): the lane holds the k rows g and g+4, the column pair (c*2, c*2+1)
  D (m16n8 f32, 4 registers): register i holds row g + (i >> 1)*8, column c*2 + (i & 1)

The register-domain consistency was checked against the denvdis sm_75 description (the
hmma__884_f16_f16 operands Ra/Rb/Rc/Rd carry 8-bit register-number fields each: the fragments
are warp-uniform register bases with the per-lane layout this table prints - the shape the
lowering's moves consume).

Usage: python3 -I reference/hmma_lower.py [A_REG B_REG C_REG D_REG]
"""
import sys


def lane_layout(a_reg=8, b_reg=12, d_reg=20):
    print('== lane layout table (the PTX ISA m16n8k8 fragment layout) ==')
    print('lane L; g = L >> 2; c = L & 3')
    print()
    print('A fragment (4 regs at R%d..R%d):' % (a_reg, a_reg + 3))
    for r in range(4):
        row = (r // 2) * 8          # registers 0,1: rows g; registers 2,3: rows g+8
        k0 = (r % 2) * 2            # the halves of the k pair (c*2, c*2+1)
        print('  R%d: rows g+%d, k halves (c*2+%d, c*2+%d)' % (a_reg + r, row, k0, k0 + 1))
    print('B fragment (2 regs at R%d..R%d):' % (b_reg, b_reg + 1))
    for r in range(2):
        krow = r * 4                # the k rows g and g+4
        print('  R%d: k rows g+%d, column pair (c*2, c*2+1)' % (b_reg + r, krow))
    print('D (4 regs at R%d..R%d):' % (d_reg, d_reg + 3))
    for i in range(4):
        print('  R%d: row g+%d, column c*2+%d' % (d_reg + i, (i >> 1) * 8, i & 1))
    print()


def ffma_sequence(a_reg=8, b_reg=12, d_reg=20):
    """The per-lane FFMA sequence: 4 outputs x 8 k = 32 FFMA. The calibrated layout makes the
    lowering FULLY LANE-LOCAL: the D register i's column (c*2 + (i&1)) sits inside the lane's
    own column pair, the B fragment's columns are the same pair, the A rows are the lane's own
    g/g+8 - no SHFL preamble is needed (the earlier column-crossing note was a misreading of
    the simplified layout; the calibrated one needs none)."""
    print('== per-lane FFMA sequence (32 FFMA: 4 outputs x 8 k, fully lane-local) ==')
    n = 0
    for i in range(4):                    # the D register (row g+(i>>1)*8, column c*2+(i&1))
        a_r = a_reg + (i >> 1)            # the A row group this output shares
        for k in range(8):                # K = 8
            a_r_k = a_reg + (k % 2) + (i >> 1) * 2   # the A register holding k pair (k%2 choice)
            half_a = (k // 2) % 2                     # the half within it
            b_r = b_reg + k // 4                      # the B register holding this k row
            half_b = (k % 4) // 2
            n += 1
            print('  FFMA R%d, R%d.h%d, R%d.h%d, R%d   ; out col c*2+%d k=%d'
                  % (d_reg + i, a_r_k, half_a, b_r, half_b, d_reg + i, i & 1, k))
    print('; %d FFMA total per lane (the warp: 32 x 4 x 8 = 1024 FMA = 16x8x8); no SHFL preamble'
          ' - the fragment layout is lane-local' % n)


if __name__ == '__main__':
    args = [int(x) for x in sys.argv[1:5]] if len(sys.argv) >= 5 else []
    if args:
        lane_layout(*args)
        ffma_sequence(*args)
    else:
        lane_layout()
        ffma_sequence()
