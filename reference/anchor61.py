#!/usr/bin/env python3
"""Native sm_61 anchors for the Pascal translator, in one step.

Every Pascal lowering is checked against an anchor: the same instruction as nvcc emits it
for sm_61, its base derived by masking the operand fields out. This tool does the four
steps of that without retyping anything:

  build  NAME [FILE.cu] [-- NVCC OPTION...]   compile for sm_61 into ANCHORS/NAME61.cubin
                                             (FILE.cu, or the source on standard input; the
                                             source is kept beside the cubin as NAME.cu)
  native FILE.cubin [--kernel K]              the sm_61 code stream, block by block: the
                                             control word, then each instruction's address,
                                             word, nvdisasm's text, class and nonzero fields
  words  FILE.sm75.cubin [--kernel K] [--class C]
                                             an sm_75 corpus record by record: offset, class,
                                             nvdisasm's text, nonzero fields
  base   0xWORD                               every class that takes the word: its base with
                                             the operand and attribute fields cleared, and
                                             every field's position and value

ANCHORS is $VF_ANCHORS or ~/code/pascal-forever-anchors. It also holds stub/nv/target, a
local stand-in for the CCCL header the toolkit lacks (not part of the repository). Bit
positions come from the descriptions' decoder; none is worked out here by hand.

Usage: python3 -I reference/anchor61.py COMMAND ...   (from any directory)
"""
import argparse
import os
import re
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import md as M
import remap

REPO = os.path.normpath(os.path.join(HERE, '..'))
NVDISASM = os.path.join(REPO, 'toolkits', 'cuda-12.9.2', 'bin', 'nvdisasm')
ANCHORS = os.environ.get('VF_ANCHORS', os.path.expanduser('~/code/pascal-forever-anchors'))


def build(name, source, extra):
    """Compile `source` (a .cu path, or '-' for standard input) for sm_61; the cubin's path."""
    stub = os.path.join(ANCHORS, 'stub')
    if not os.path.isdir(os.path.join(stub, 'nv')):
        sys.exit('no stand-in header under %s: build needs it (see the module docstring)\n' % stub)
    os.makedirs(ANCHORS, exist_ok=True)
    src = os.path.join(ANCHORS, name + '.cu')
    if source == '-':
        with open(src, 'w') as f:
            f.write(sys.stdin.read())
    else:
        shutil.copy(source, src)
    cubin = os.path.join(ANCHORS, name + '61.cubin')
    shell = ('cd %s && source scripts/nvcc-host.sh >/dev/null 2>&1 && nvcc_host '
             'toolkits/cuda-12.9.2/bin/nvcc -arch=sm_61 -cubin -Wno-deprecated-gpu-targets '
             '-isystem %s -o %s %s %s' % (REPO, stub, cubin, src, ' '.join(extra)))
    run = subprocess.run(['bash', '-c', shell], capture_output=True, text=True)
    if run.returncode:
        sys.exit(run.stdout + run.stderr)
    return cubin


def sections(path):
    """[(name, data)] of a cubin's .text.* sections."""
    import elf
    image = elf.Elf(open(path, 'rb').read())
    return [(s.name, s.data) for s in image.sections if s.name.startswith('.text.')]


def disasm(path):
    """{section: {address: text}}: what nvdisasm prints for each instruction address."""
    text = subprocess.run([NVDISASM, '-c', path], capture_output=True, text=True).stdout
    out, current = {}, None
    for line in text.splitlines():
        head = re.match(r'\s*(\.text\.[^\s:]+):\s*$', line)
        if head:
            current = head.group(1)
            out[current] = {}
            continue
        ins = re.match(r'\s*/\*([0-9a-f]+)\*/\s*(.*?)\s*;', line)
        if ins and current is not None:
            out[current].setdefault(int(ins.group(1), 16), ins.group(2))
    return out


def fields(decoder, cls, word):
    """{name: (low bit, high bit, value)} of a class's steps in a word."""
    out = {}
    for key, (fs, _kind, _op) in sorted(remap.steps(decoder.md, decoder, cls).items()):
        bits = sorted(b for f in fs for b in f.bits)
        if bits:
            out[key] = (bits[0], bits[-1], (word >> bits[0]) & ((1 << (bits[-1] - bits[0] + 1)) - 1))
    return out


def shown(flds):
    return ' '.join('%s=%d' % (k, v[2]) for k, v in flds.items() if v[2])


def decode_all(decoder, word):
    return [c for c in decoder.decode(word) if decoder.unused_clear(c, word)]


def native(path, kernel):
    md = M.load(57, maxwell=True)
    decoder = M.Decoder(md)
    asm = disasm(path)
    for name, data in sections(path):
        if kernel and name != '.text.' + kernel:
            continue
        text = asm.get(name, {})
        print('== %s: %d blocks (one control word, three instruction slots each)' % (name, len(data) // 32))
        for b in range(len(data) // 32):
            slots = [struct.unpack_from('<Q', data, 32 * b + 8 * k)[0] for k in range(4)]
            print('block 0x%04x  control 0x%016x' % (32 * b, slots[0]))
            for k in (1, 2, 3):
                word, at = slots[k], 32 * b + 8 * k
                if word == 0:
                    continue
                classes = decode_all(decoder, word)
                names = '/'.join(c.name for c in classes) or '(no class)'
                flds = fields(decoder, classes[0], word) if classes else {}
                print('  %04x 0x%016x %-42s %-20s %s' % (at, word, text.get(at, ''), names, shown(flds)))


def turing(path, kernel, cls):
    md = M.load(75)
    decoder = M.Decoder(md)
    asm = disasm(path)
    for name, data in sections(path):
        if kernel and name != '.text.' + kernel:
            continue
        text = asm.get(name, {})
        print('== %s: %d records' % (name, len(data) // 16))
        for r in range(len(data) // 16):
            word = int.from_bytes(data[16 * r:16 * r + 16], 'little')
            # no unused-bit filter on sm_75 records: the reference applies it to sm_70
            # words only (reference/machine.py), and 51 records of the local sm_75 cubins
            # carry bits their class does not name while nvdisasm decodes them
            classes = list(decoder.decode(word))
            first = classes[0] if classes else None
            if cls and (first is None or cls not in first.name):
                continue
            if first is None:
                print('  %04x %032x (no class)  %s' % (16 * r, word, text.get(16 * r, '')))
                continue
            names = '/'.join(c.name for c in classes)
            print('  %04x %-32s %-42s %s' % (16 * r, names, text.get(16 * r, ''), shown(fields(decoder, first, word))))


def base(word):
    md = M.load(57, maxwell=True)
    decoder = M.Decoder(md)
    for cls in decode_all(decoder, word):
        mask, cleared = 0, []
        for key, (fs, kind, _op) in remap.steps(md, decoder, cls).items():
            if kind in ('operand', 'attribute', 'scaled'):
                for f in fs:
                    for b in f.bits:
                        mask |= 1 << b
                cleared.append(key)
        print('%s  base=0x%016x  (operand and attribute fields cleared: %s)' % (cls.name, word & ~mask, ', '.join(cleared)))
        for key, (lo, hi, value) in fields(decoder, cls, word).items():
            print('    %-34s [%2d..%2d] = %d' % (key, lo, hi, value))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('build')
    p.add_argument('name')
    p.add_argument('source', nargs='?', default='-')
    p.add_argument('extra', nargs='*')
    for command in ('native', 'words'):
        p = sub.add_parser(command)
        p.add_argument('path')
        p.add_argument('--kernel')
        if command == 'words':
            p.add_argument('--class')
    p = sub.add_parser('base')
    p.add_argument('word')
    args = parser.parse_args()
    if args.command == 'build':
        print(build(args.name, args.source, args.extra))
    elif args.command == 'native':
        native(args.path, args.kernel)
    elif args.command == 'words':
        turing(args.path, args.kernel, getattr(args, 'class'))
    else:
        base(int(args.word, 16))


if __name__ == '__main__':
    main()
