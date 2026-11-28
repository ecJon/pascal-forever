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
    """The per-lane FFMA sequence: 4 outputs x 8 k = 32 FFMA. Output register i covers row
    g+(i>>1)*8, columns c*2+(i&1) ... the column dimension runs over the B fragment's pairs,
    so the warp-level lowering needs the column shuffles before the FFMA chain - printed is
    the per-lane arithmetic with the column lane-crossing marked."""
    print('== per-lane FFMA sequence (32 FFMA: 4 outputs x 8 k) ==')
    n = 0
    for i in range(4):                    # the D register (row g+(i>>1)*8, column c*2+(i&1))
        a_r = a_reg + (i >> 1)            # the A row group this output shares
        for k in range(8):                # K = 8
            a_half = k % 2                # the k pair halves live in one register's 16-bit halves
            a_krow = a_r + (k // 2) % 2   # ... register pair (r, r+1) carries k pairs 0-1/2-3
            b_r = b_reg + k // 4
            n += 1
            print('  FFMA R%d.h, R%d, R%d, R%d.h   ; k=%d (the column crossing: the lane holds'
                  ' only its c*2+(i&1) column - the other columns come from the SHFL preamble)'
                  % (d_reg + i, a_krow * 32 + 0, b_r * 32 + 0, d_reg + i, k))
    print('; %d FFMA total per lane (the warp: 32 x 4 x 8 = 1024 FMA = 16x8x8)' % n)


if __name__ == '__main__':
    args = [int(x) for x in sys.argv[1:5]] if len(sys.argv) >= 5 else []
    if args:
        lane_layout(*args)
        ffma_sequence(*args)
    else:
        lane_layout()
        ffma_sequence()
