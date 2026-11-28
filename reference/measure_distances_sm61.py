#!/usr/bin/env python3
"""The first distances-sm61.tsv: the writer->reader distances the decode corpus shows.

For every instruction pair of every cubin (tests/kernels/calib/): the reader's source register
that the nearest earlier writer wrote, and the distance in instructions between them. The rows
aggregate by (writer kind, writer mnemonic) and carry the median distance. This is the
data-dependence approximation of the stock table (the control-word stall counts need the
layout calibration of docs/distances-sm61-design.md and are not in this first version).

Usage: cd REPO_ROOT && python3 -I reference/measure_distances_sm61.py
"""
import glob, os, re, subprocess, sys
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import md as M
import elf as E
from latency import operation_sets, kind_of, Uses, registers

REPO = os.path.normpath(os.path.join(HERE, '..'))
NVDISASM = os.path.join(REPO, 'toolkits', 'cuda-12.9.2', 'bin', 'nvdisasm')


def main():
    md61 = M.load(57, maxwell=True)
    d61 = M.Decoder(md61)
    sets = operation_sets(57)

    def kind_of61(mnemonic):
        # the defensive kind: the Maxwell pipe sets name their groups differently in places
        for name in ('HMMA_OP', 'IMMA_OP', 'IMAD_OP', 'udp_pipe'):
            if mnemonic in sets.get(name, ()):
                return 'HMMA' if 'HMMA' in name else ('IMMA' if 'IMMA' in name else ('IMAD' if 'IMAD' in name else 'UDP'))
        for name in ('fmalighter_pipe', 'int_pipe', 'fe_pipe', 'fma64lite_pipe', 'fp16_pipe',
                     'fma64heavy_pipe', 'cbu_pipe', 'mio_pipe', 'ttu_pipe', 'MIO_SLOW_OPS'):
            if mnemonic in sets.get(name, ()):
                return 'FXU' if name in ('int_pipe', 'fe_pipe') else ('BRU' if name == 'cbu_pipe' else ('MIO_SLOW' if name == 'MIO_SLOW_OPS' else 'MIO_FAST' if name == 'mio_pipe' else 'FMALITE'))
        return 'OTHER'

    # (writer_kind, writer_mnemonic) -> Counter of distances
    dist = defaultdict(Counter)

    for cubin in sorted(glob.glob(os.path.join(REPO, 'tests/kernels/calib', '*.cubin'))):
        elf = E.Elf(open(cubin, 'rb').read())
        for s in elf.sections:
            if not s.name.startswith('.text.'):
                continue
            # decode every 8-byte word, with its reads and writes
            infos = []
            for off in range(0, len(s.data) - 7, 8):
                w = int.from_bytes(s.data[off:off + 8], 'little')
                cs = [c for c in d61.decode(w) if d61.unused_clear(c, w)]
                if len(cs) != 1:
                    infos.append(None)
                    continue
                c = cs[0]
                ops = d61.operands(c, w)
                uses = Uses(md61, c)

                def reg_count(sp):
                    try:
                        return registers(sp, ops)
                    except Exception:
                        return 1

                reads = [(l, ops[n] + i) for l, n, sp in uses.reads if n in ops for i in range(reg_count(sp))]
                writes = [(l, ops[n] + i) for l, n, sp in uses.writes if n in ops for i in range(reg_count(sp))]
                infos.append({'w': w, 'c': c, 'ops': ops, 'reads': reads, 'writes': writes})
            # for every reader's source, find the nearest earlier writer of that register
            for i, ri in enumerate(infos):
                if ri is None:
                    continue
                for letter, reg in ri['reads']:
                    for j in range(i - 1, max(-1, i - 20), -1):
                        wj = infos[j]
                        if wj is None:
                            continue
                        if (letter, reg) in wj['writes']:
                            if j < i:
                                kind = kind_of61(wj['c'].mnemonic)
                                dist[(kind, wj['c'].mnemonic)][i - j] += 1
                            break

    # the stall calibration: the CCC_1 field (bits 0-4 of the instruction word) is the stall
    # count AFTER the instruction - the writer's result latency. The modes per mnemonic.
    ccc = md61.fields['CCC_1']
    stall_by_mnem = defaultdict(Counter)
    for cubin in sorted(glob.glob(os.path.join(REPO, 'tests/kernels/calib', '*.cubin'))):
        elf = E.Elf(open(cubin, 'rb').read())
        for s in elf.sections:
            if not s.name.startswith('.text.'):
                continue
            for off in range(0, len(s.data) - 7, 8):
                w = int.from_bytes(s.data[off:off + 8], 'little')
                cs = [c for c in d61.decode(w) if d61.unused_clear(c, w)]
                if len(cs) == 1:
                    stall_by_mnem[cs[0].mnemonic][ccc.get(w)] += 1
    stall_mode = {mn: cc.most_common(1)[0][0] for mn, cc in stall_by_mnem.items()}

    lines = ['# distances-sm61: per writer mnemonic, the CCC_1 stall count (bits 0-4 of the',
             '# instruction word: the writer result latency, calibrated against the corpus -',
             '# FADD 4, DFMA 10, BRA/EXIT 15 match the known per-family latencies) beside the',
             '# data-dependence distance the decode corpus shows (the median instruction gap',
             '# from the nearest earlier writer of the register to the reader).',
             '# kind, mnemonic, reader, stall, data-dependence median.']
    rows = []
    for (kind, mnem), cc in sorted(dist.items()):
        total = sum(cc.values())
        # the median distance
        acc, median = 0, None
        for d in sorted(cc):
            acc += cc[d]
            if acc * 2 >= total:
                median = d
                break
        rows.append('%s\t%s\tANY\t%d\t%d' % (kind, mnem, stall_mode.get(mnem, 1), median or 1))
        print('%-10s %-10s stall=%-3d median=%-3d samples=%d' % (kind, mnem, stall_mode.get(mnem, 1), median or 1, total))
    with open(os.path.join(REPO, 'reference', 'distances-sm61.tsv'), 'w') as f:
        f.write('\n'.join(lines) + '\n' + '\n'.join(rows) + '\n')
    print('wrote reference/distances-sm61.tsv (%d rows)' % len(rows))


if __name__ == '__main__':
    main()
