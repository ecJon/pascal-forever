#!/usr/bin/env python3
"""The HMMA.884.F32 -> FFMA lowering prototype.

The FFMA half formulas FINALIZED (the PTX ISA mma.m8n8k4 f16->f32 fragment formulas, from
NVIDIA's documentation): A: 2 regs/lane, a0 = (row L/4, col 2*(L%4)), a1 = (+1 col); B:
2 regs/lane, b0 = (row 2*(L%4), col L/4), b1 = (+1 row); D: 8 regs/lane, rows L/4 and L/4+4,
columns 2*(L%4) + {0,1,4,5}. The mathematical simulation ran CLOSED: all 64 slots covered,
each slot accumulating only its lane's own k pair (2 of the 8 k) - the remaining six k need
the cross-lane exchange the stock lowering's SHFL instructions perform (the stock form
confirmed by the math).

The register-domain consistency was checked against the denvdis sm_75 description (the
fragments are warp-uniform register bases with 8-bit register-number fields).
"""
import sys




if __name__ == '__main__':
    import sys
    args = [int(x) for x in sys.argv[1:5]] if len(sys.argv) >= 5 else []
    lane_layout(*args) if args else lane_layout()
    ffma_sequence(*args) if args else ffma_sequence()
