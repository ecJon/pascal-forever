#!/usr/bin/env python3
"""The fadd three-input lowering prototype: the borrow mechanism (docs/stage-two-design.md).

Turing's `FADD Rd, Ra, Rb, Rc` (three inputs) has no Maxwell counterpart (the Maxwell FADD is
two-input). The lowering through a borrowed temporary:

    FADD Rtmp, Ra, Rb      // the SM61_ASM_TEMPLATES['FADD'] template
    FADD Rd, Rtmp, Rc

The borrow: Rtmp comes from the function's register footprint (an idle slot the translator
holds for the sequence, released after the second FADD) - the stock VF translator's borrow
mechanism (docs/translator.md, VF_BORROW) in the Pascal dress.

The precision boundary: two roundings against the Turing one - documented, acceptable for
inference workloads.

Usage: python3 -I reference/fadd_borrow_prototype.py RD RA RB RC [RTMP]
"""
import sys


def lower(rd, ra, rb, rc, rtmp=None):
    if rtmp is None:
        # the borrow: the highest ordinary register the function footprint shows + 1
        rtmp = max(rd, ra, rb, rc) + 1
    print('; fadd__RRR_RR %d %d %d %d -> the borrowed two-FADD chain' % (rd, ra, rb, rc))
    print('  FADD R%d, R%d, R%d ; borrowed R%d' % (rtmp, ra, rb, rtmp))
    print('  FADD R%d, R%d, R%d ; R%d released' % (rd, rtmp, rc, rtmp))
    print('; the rounding boundary: two roundings (documented in docs/stage-two-design.md)')


if __name__ == '__main__':
    args = [int(x) for x in sys.argv[1:6]]
    if len(args) >= 4:
        lower(*args)
    else:
        lower(20, 8, 12, 16)
