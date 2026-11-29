#!/usr/bin/env python3
"""decoders.py [CUBIN]...: the Rust decoder (crates/vf-sass), the Python reference's decoder
(reference/machine.py) and nvdisasm name the same class for every record of the sm_75 code given.

The cubins are, when none is named, the two Pascal corpora (tests/kernels/k_basic.135.sm75.cubin,
the CUDA 13 build, and tests/kernels/k_basic.129.sm75.cubin, the CUDA 12.9 one). Each is read
record by record (16-byte records); for every record:
  - the Rust decoder's class comes from `cargo test -p vf-sass --lib
    dump_rust_decoding_of_both_corpora -- --nocapture` with `VF_DECODE_CUBINS` naming the files
    (this checkout's own target directory; the first build takes minutes);
  - the Python class is `machine.Machine().decode(75, word)` - the decoder of the reference
    translator, whose sm_75 path does not apply the unused-bit filter (machine.py: that filter is
    the rule of the words given to Volta, and of native words; ptxas writes bits the description
    leaves out of a class, so a filter here would "lose" real code: 51 records of this tree's
    sm_75 cubins);
  - nvdisasm's mnemonic comes from `nvdisasm -c` of the cubin, its modifier suffixes dropped
    (IADD3.X counts as IADD3: the suffix renders the operands).
A record where any two disagree, or where the decoders agree on a class while nvdisasm prints a
different mnemonic, is a failure. Records both decoders refuse are listed and counted, not
failures (nvdisasm may still read them: they are what the translator refuses elsewhere).

Usage: cd REPO_ROOT && python3 -I tests/sass/decoders.py [CUBIN]...
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'reference'))
import elf as E

NVDISASM = os.path.join(REPO, 'toolkits', 'cuda-12.9.2', 'bin', 'nvdisasm')
DEFAULT = ['tests/kernels/k_basic.135.sm75.cubin', 'tests/kernels/k_basic.129.sm75.cubin']


def records(path):
    """[(section, offset, word)] of every 16-byte record of the .text sections."""
    image = E.Elf(open(path, 'rb').read())
    out = []
    for s in image.sections:
        if not s.name.startswith('.text.'):
            continue
        for (r, chunk) in enumerate(zip(*[iter(s.data)] * 16)):
            out.append((s.name, 16 * r, int.from_bytes(chunk, 'little')))
    return out


def nvdisasm(path):
    """{(section, offset): mnemonic} of nvdisasm's reading (modifier suffixes dropped)."""
    out = subprocess.run([NVDISASM, '-c', path], capture_output=True, text=True)
    if out.returncode:
        sys.exit('nvdisasm: %s%s' % (out.stdout[-200:], out.stderr[-200:]))
    result, section = {}, None
    for line in out.stdout.split('\n'):
        m = re.match(r'\s*(\.text[^\s:]+):\s*$', line)
        if m:
            section = m.group(1)
            continue
        ins = re.match(r'\s*/\*([0-9a-f]+)\*/\s*(.*?)\s*;', line)
        if ins and section is not None:
            body = ins.group(2).split()
            if body and body[0].startswith('@'):
                body = body[1:]
            if body:
                result[(section, int(ins.group(1), 16))] = body[0].split('.')[0]
    return result


def rust(path):
    """{(section, offset): class} of the Rust decoder, from its dump test."""
    env = dict(os.environ)
    env.pop('CARGO_TARGET_DIR', None)   # this checkout's own target directory
    env['VF_DECODE_CUBINS'] = path
    run = subprocess.run(['cargo', 'test', '-p', 'vf-sass', '--lib',
                          'dump_rust_decoding_of_both_corpora', '--', '--nocapture'],
                         cwd=REPO, env=env, capture_output=True, text=True)
    if run.returncode:
        sys.exit('the Rust dump test failed:\n%s%s' % (run.stdout[-2000:], run.stderr[-2000:]))
    out = {}
    for line in run.stdout.split('\n'):
        m = re.match(r'DUMP \S+ (\S+) (0x[0-9a-f]+) ([0-9a-f]{32}) (\S+)$', line)
        if m:
            out[(m.group(1), int(m.group(2), 16))] = '-' if m.group(4) == '-' else m.group(4)
    return out


def main():
    paths = sys.argv[1:] or DEFAULT
    import machine
    mc = machine.Machine()
    total, empty, failed = 0, 0, []
    for path in paths:
        cubin = path if os.path.isabs(path) else os.path.join(REPO, path)
        theirs = nvdisasm(cubin)
        rs = rust(cubin)
        recs = records(cubin)
        if len(rs) != len(recs):
            failed.append((cubin, 'the Rust dump has %d of %d records' % (len(rs), len(recs))))
            continue
        for section, at, word in recs:
            total += 1
            d = mc.decode(75, word)
            mine = d.c.name if d else '-'
            other = rs[(section, at)]
            if mine != other:
                failed.append((cubin, '%s %s %#x %032x: rust %s, machine %s' % (section, at, at, word, other, mine)))
                continue
            if mine == '-':
                empty += 1
                continue
            want = theirs.get((section, at))
            if want is not None and want != d.mnemonic:
                failed.append((cubin, '%s %s %#x %032x: %s, nvdisasm %s' % (section, at, at, word, mine, want)))
    print('decoders.py: %d records of %d cubins, %d decode to nothing, %d problems' % (
        total, len(paths), empty, len(failed)))
    for cubin, what in failed:
        print('  %s: %s' % (os.path.basename(cubin), what))
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
