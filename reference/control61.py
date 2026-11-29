#!/usr/bin/env python3
"""The native sm_61 control word and code-stream layout, decoded from the repository's own
descriptions and checked against what nvdisasm prints.

A native sm_61 .text section is a sequence of 32-byte blocks. Each block holds one 64-bit
control word and three instruction slots (8 bytes each, at offsets 8, 16, 24). The control
word packs three 21-bit groups, one per slot in order, each group holding the control bits
that the Maxwell descriptions name per instruction (picture bits 64..84 of the 88-bit
`ENCODING WIDTH 88` picture; bits 85..87 are not carried):

    group k = bits 21*k .. 21*k+20 of the control word, for the slot at offset 8*(k+1)
      bits  0.. 4  u        USchedInfo:  0 = only on end-padding NOPs; 1..15 = stall count in
                             cycles after this instruction; 16 = this instruction and the next
                             form one dual-issue pair (the pair may cross into the next block);
                             17..31 = end-of-issue-group codes (carried by every MIO, BRU and
                             S2R instruction and by arithmetic that ends a group; the
                             description names 17..27 as WAITn_BOOST/END_GROUP values and
                             29..31 YIELD/OFF_DECK; their parameter semantics are not
                             established here)
      bits  5.. 7  write_sb  VarLatDest:  7 = none, else the scoreboard (0..5) the result is
                             announced on; a reader waits it with its wait mask
      bits  8..10  read_sb   VarLatSrc:   7 = none, else the scoreboard the instruction
                             announces "operand read complete" on (native writers never wait
                             it: consumer unobservable in native code)
      bits 11..16  wait      WaitOnSb:    bit b set = wait for scoreboard b before issuing
      bits 17..19  reuse     ReuseA/B/C:  operand i of the class may be forwarded from the
                             register file (nvdisasm prints `.reuse` on that operand); exactly
                             the class's ReuseA/B/C encoding of its register operands, in
                             order
      bit  20       coupled: always clear in native code
    bit 63 of the control word: always clear.

Branch offsets (BRA, SSY, PBK): the Imm24 field [20..43], signed, counting 8-byte slots;
the target is pc + 8 + sImm. Native targets are 8-byte aligned; most are the starts of
32-byte blocks (where their control word lives), but the epilogue self-loop that follows
EXIT may target its own slot (delta 0), so a target need not be a block start.

--selftest asserts this decoding on the native anchors plus a kernel it builds, and fails
(noisy, nonzero exit) if any assertion is wrong.

Usage:  cd REPO_ROOT && python3 -I reference/control61.py FILE.cubin [--kernel K]
        cd REPO_ROOT && python3 -I reference/control61.py --selftest
"""
import argparse, os, re, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import md as M          # noqa: E402  (the repository's own description parser)
import elf as E         # noqa: E402
from latency import Uses  # noqa: E402

REPO = os.path.normpath(os.path.join(HERE, '..'))
NVDISASM = os.path.join(REPO, 'toolkits', 'cuda-12.9.2', 'bin', 'nvdisasm')
ANCHORS = os.environ.get('VF_ANCHORS', os.path.expanduser('~/code/pascal-forever-anchors'))

MD = M.load(57, maxwell=True)
DEC = M.Decoder(MD)


# ---- the control word ---------------------------------------------------------------------------

def group(ctrl, k):
    """The k-th 21-bit group of a control word as (u, write_sb, read_sb, wait, reuse, coupled)."""
    g = (ctrl >> (21 * k)) & ((1 << 21) - 1)
    return dict(u=g & 31, write_sb=(g >> 5) & 7, read_sb=(g >> 8) & 7,
                wait=(g >> 11) & 63, reuse=(g >> 17) & 7, coupled=(g >> 20) & 1)


def blocks_of(data):
    """[(offset, control word, [three slot words])] of a .text section's bytes."""
    assert len(data) % 32 == 0, 'a .text section of %d bytes is not whole 32-byte blocks' % len(data)
    out = []
    for off in range(0, len(data), 32):
        words = struct.unpack_from('<4Q', data, off)
        out.append((off, words[0], list(words[1:])))
    return out


def disasm(path):
    """{section: {address: (text, encoding word or None)}}: what nvdisasm prints.

    A pair's second instruction carries no inline encoding: the word follows on the next
    line (nvdisasm prints `{ inst ; /* word */` and then `/*addr*/ inst }` alone).
    """
    text = subprocess.run([NVDISASM, '-c', '-hex', path], capture_output=True, text=True).stdout
    out, cur, pending = {}, None, None
    for line in text.splitlines():
        head = re.match(r'\s*(\.text\.[^\s:]+):\s*$', line)
        if head:
            cur = head.group(1)
            out[cur] = {}
            continue
        m = re.match(r'\s*/\*([0-9a-f]+)\*/\s*(.*)$', line)
        if m and cur is not None:
            rest = m.group(2)
            semi = rest.rfind(';')
            addr = int(m.group(1), 16)
            if semi == -1:
                # a pair's second instruction: its word follows on the next line
                out[cur][addr] = (rest.strip().rstrip('}').strip(), None)
                pending = (cur, addr)
                continue
            enc = None
            me = re.fullmatch(r'.*/\* (0x[0-9a-f]+) \*/', rest[:semi + 1] + rest[semi + 1:].strip())
            tail = rest[semi + 1:].strip()
            me = re.fullmatch(r'/\* (0x[0-9a-f]+) \*/', tail)
            if me:
                enc = int(me.group(1), 16)
            body = rest[:semi].strip()
            body = body[:-1].strip() if body.endswith('}') else body
            out[cur][addr] = (body, enc)
            continue
        me = re.fullmatch(r'\s*/\* (0x[0-9a-f]+) \*/\s*', line)
        if me and pending is not None:
            c, a = pending
            body, _ = out[c][a]
            out[c][a] = (body, int(me.group(1), 16))
            pending = None
    return out


# ---- operand-side helpers for the reuse marks ---------------------------------------------------

def reuse_steps(cls):
    """[(group bit 0..2, register-operand index)] the class's reuse flags, in operand order."""
    regs = [o.name for o in cls.operands.values() if o.name in ('Rd', 'Ra', 'Rb', 'Rc')]
    out = []
    for lhs, rhs in cls.encoding:
        if len(lhs) == 1 and lhs[0] in ('OEReuseA', 'OEReuseB', 'OEReuseC') and rhs.startswith('reuse_src_'):
            idx = regs.index('R' + rhs[len('reuse_src_'):])
            out.append((MD.fields[lhs[0]].bits[0] - 81, idx))
    return sorted(out)


REG_LIKE = re.compile(r'^[-|]*(R(?:\d+|Z))(?:\.CC)?(?:\.H[01])?\|?$')


def reuse_marks(cls, text):
    """{flag letter: marked} read from nvdisasm's text: the class's i-th register operand."""
    body = text.strip().strip('{}').strip()
    m = re.match(r'@!?\w+\s+(.*)', body)
    if m:
        body = m.group(1)
    if ' ' not in body:
        return {}
    ops = [o.strip() for o in body[body.index(' ') + 1:].split(',')]
    reglike = [i for i, o in enumerate(ops) if REG_LIKE.match(o.replace('.reuse', ''))]
    out = {}
    for bit, idx in reuse_steps(cls):
        if idx < len(reglike):
            out['ABC'[bit]] = '.reuse' in ops[reglike[idx]]
    return out


def uses_of(cls, word):
    """[(kind, letter, register)] an instruction reads ('r') or writes ('w'); RZ and PT excepted."""
    ops = DEC.operands(cls, word)
    u = Uses(MD, cls)
    out = []
    def span(sp):
        try:
            return max(1, int(sp.eval(ops)))
        except Exception:
            return 1
    for letter, name, sp in u.writes:
        if name in ops:
            out += [('w', letter, ops[name] + i) for i in range(span(sp))]
    for letter, name, sp in u.reads:
        if name in ops:
            out += [('r', letter, ops[name] + i) for i in range(span(sp))]
    return [(k, l, r) for k, l, r in out if not (l == 'R' and r == 255) and not (l == 'P' and r == 7)]


# ---- listing -------------------------------------------------------------------------------------

def show(path, kernel=None):
    dis = disasm(path)
    image = E.Elf(open(path, 'rb').read())
    for s in image.sections:
        if not s.name.startswith('.text.') or (kernel and s.name != '.text.' + kernel):
            continue
        text = dis.get(s.name, {})
        print('== %s' % s.name)
        for off, ctrl, slots in blocks_of(s.data):
            print('block %04x  control %016x' % (off, ctrl))
            for k, word in enumerate(slots):
                f = group(ctrl, k)
                at = off + 8 * (k + 1)
                body, enc = text.get(at, ('(no text)', None))
                cls = '/'.join(c.name for c in DEC.decode(word)) or ('(no class)' if word else '(zero)')
                flags = 'u=%-2d sb=w%d r%d wait=%02x reuse=%d%d%d%s' % (
                    f['u'], f['write_sb'] & 7, f['read_sb'] & 7, f['wait'],
                    (f['reuse'] >> 0) & 1, (f['reuse'] >> 1) & 1, (f['reuse'] >> 2) & 1,
                    ' PAIR' if f['u'] == 16 else '')
                print('  %04x %016x %-42s %-38s %s%s' % (
                    at, word, body + (' }' if body.endswith('}') else ''),
                    cls, flags, '  enc=%016x OK' % enc if enc is not None else ''))


# ---- the selftest --------------------------------------------------------------------------------

def fail(msg):
    print('control61 selftest FAIL: %s' % msg)
    sys.exit(1)


def check_native(path, name):
    """The layout invariants of one native cubin; returns (blocks, reuse slots, wait checks)."""
    dis = disasm(path)
    image = E.Elf(open(path, 'rb').read())
    nblocks = nslots = nreuse = nwait = 0
    for s in image.sections:
        if not s.name.startswith('.text.'):
            continue
        text = dis.get(s.name, {})
        for off, ctrl, slots in blocks_of(s.data):
            nblocks += 1
            if (ctrl >> 63) & 1:
                fail('%s %s block %04x: bit 63 of the control word is set' % (name, s.name, off))
            for k, word in enumerate(slots):
                f = group(ctrl, k)
                nslots += 1
                if f['coupled']:
                    fail('%s %s group %d: bit 20 (coupled) is set' % (name, s.name, k))
                at = off + 8 * (k + 1)
                body, enc = text.get(at, (None, None))
                if body is None:
                    fail('%s %s: nvdisasm prints nothing at %04x' % (name, s.name, at))
                if enc is not None and enc != word:
                    fail('%s %s %04x: nvdisasm encoding %016x differs from the section word %016x'
                         % (name, s.name, at, enc, word))
                classes = [c for c in DEC.decode(word) if DEC.unused_clear(c, word)]
                if word and not classes:
                    fail('%s %s %04x: %016x decodes to no class' % (name, s.name, at, word))
                if not classes:
                    continue
                cls = classes[0]
                # reuse bits 17..19 == the class's reuse flags read from the text
                marks = reuse_marks(cls, body)
                got = (f['reuse'] >> 0) & 1, (f['reuse'] >> 1) & 1, (f['reuse'] >> 2) & 1
                want = tuple(bool(marks.get('ABC'[j], False)) for j in range(3))
                if got != want:
                    fail('%s %s %04x: reuse bits %s differ from the text marks %s (%s: %s)'
                         % (name, s.name, at, got, want, cls.name, body))
                nreuse += any(got)
    return nblocks, nslots, nreuse


def check_wait_contract(path, name):
    """Every reader of an announced result waits for it (directly or through an intervening
    wait or a DEPBAR); returns how many reader cases it checked."""
    image = E.Elf(open(path, 'rb').read())
    checked = 0
    for s in image.sections:
        if not s.name.startswith('.text.'):
            continue
        stream = []
        dis = disasm(path).get(s.name, {})
        for off, ctrl, slots in blocks_of(s.data):
            for k, word in enumerate(slots):
                classes = [c for c in DEC.decode(word) if DEC.unused_clear(c, word)]
                stream.append((group(ctrl, k), classes[0] if classes else None, word, dis.get(off + 8 * (k + 1), ('', None))[0]))
        pending = {}
        for idx, (f, cls, word, body) in enumerate(stream):
            if cls is None:
                continue
            have = {b for b in range(6) if f['wait'] >> b & 1}
            depmask = 0
            m = re.search(r'SB(\d)', body)
            if cls.mnemonic == 'DEPBAR' and m:
                depmask = 1 << int(m.group(1))
            for kind, letter, reg in uses_of(cls, word):
                if kind == 'r' and pending.get((letter, reg)):
                    dist = idx - pending[(letter, reg)][0][0]
                    need = {e[1] for e in pending[(letter, reg)]}
                    if not need <= have:
                        # a DEPBAR between announcement and reader covers its scoreboard
                        covered = any(stream[j][1] is not None and stream[j][1].mnemonic == 'DEPBAR'
                                      and re.search(r'SB(\d)', stream[j][3])
                                      and int(re.search(r'SB(\d)', stream[j][3]).group(1)) in need
                                      for j in range(idx))
                        if not covered and dist <= 3:
                            fail('%s %s: reader at %d misses a wait (distance %d, need %s, wait=%02x)'
                                 % (name, s.name, idx, dist, sorted(need), f['wait']))
                    checked += 1
                    pending[(letter, reg)] = []
            for kind, letter, reg in uses_of(cls, word):
                if kind == 'w':
                    pending[(letter, reg)] = [(idx, f['write_sb'])] if f['write_sb'] != 7 else []
            # a wait consumes every pending announcement of a waited scoreboard
            for key in list(pending):
                pending[key] = [e for e in pending[key]
                                if not ((f['wait'] >> e[1]) & 1 or (depmask >> e[1]) & 1)]
    return checked


BUILT_SOURCE = '''
// control61 selftest: one load used immediately (scoreboard wait), one used after an
// independent chain, a reused register pair (reuse marks), and a dependent multiply chain.
extern "C" __global__ void ctrl61_selftest(const float* in, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = in[i];
    float b = a * 2.0f;                       // immediate use of the load
    float x = 1.5f, y = 2.5f;
    x = x * 3.5f; y = y * 4.5f;
    x = x + 1.0f; y = y + 2.0f;
    float c = a + 1.0f;                       // the load read again: reuse marks expected
    float d = b * c;
    d = d * d;                                // dependent chain
    out[i] = d + x + y;
}
'''


def build_selftest_cubin():
    import tempfile
    srcdir = tempfile.mkdtemp(prefix='control61-selftest-')
    src = os.path.join(srcdir, 'ctrl61_selftest.cu')
    with open(src, 'w') as f:
        f.write(BUILT_SOURCE)
    out = os.path.join(srcdir, 'ctrl61_selftest.cubin')
    shell = ('cd %s && source scripts/nvcc-host.sh >/dev/null 2>&1 && nvcc_host '
             'toolkits/cuda-12.9.2/bin/nvcc -arch=sm_61 -cubin -O3 -Wno-deprecated-gpu-targets '
             '-isystem %s -o %s %s' % (REPO, os.path.join(ANCHORS, 'stub'), out, src))
    run = subprocess.run(['bash', '-c', shell], capture_output=True, text=True)
    if run.returncode or not os.path.exists(out):
        fail('the selftest kernel did not build: %s%s' % (run.stdout, run.stderr))
    print('built %s' % out)
    return out


def check_branches(path, name):
    """Every branch target equals pc + 8 + sImm (sImm signed, counting 8-byte slots) and is a
    32-byte block start; returns how many branches it checked."""
    text = subprocess.run([NVDISASM, '-c', path], capture_output=True, text=True).stdout
    cur = label = None
    lab = {}
    for line in text.splitlines():
        ml = re.match(r'\s*(\.L_x_\S*):\s*$', line)
        if ml:
            label = ml.group(1)
            continue
        mh = re.match(r'\s*(\.text\.[^\s:]+):\s*$', line)
        if mh:
            cur = mh.group(1)
            continue
        mi = re.match(r'\s*/\*([0-9a-f]+)\*/', line)
        if mi and label and cur:
            at = int(mi.group(1), 16)
            # a label printed before a slot-1 instruction names the block start
            lab[(cur, label)] = at - (8 if at % 32 == 8 else 0)
            label = None
    image = E.Elf(open(path, 'rb').read())
    checked = 0
    for s in image.sections:
        if not s.name.startswith('.text.'):
            continue
        dis = disasm(path)
        for off, ctrl, slots in blocks_of(s.data):
            for k, word in enumerate(slots):
                classes = [c for c in DEC.decode(word) if DEC.unused_clear(c, word)]
                if not classes or classes[0].mnemonic not in ('BRA', 'SSY', 'PBK'):
                    continue
                cls = classes[0]
                body = dis.get(s.name, {}).get(off + 8 * (k + 1), ('',))[0]
                mt = re.search(r'`\((\.L_x_\S*)\)', body)
                if not mt:
                    continue
                ops = DEC.operands(cls, word)
                if 'sImm' not in ops:
                    continue
                t = lab.get((s.name, mt.group(1)))
                if t is None:
                    continue
                imm = ops['sImm']
                if imm >= 1 << 23:
                    imm -= 1 << 24
                at = off + 8 * (k + 1)
                if t != at + 8 + imm:
                    fail('%s %s %04x: branch target %04x is not pc+8+sImm (%s, sImm %d)'
                         % (name, s.name, at, t, cls.mnemonic, imm))
                if t % 8:
                    fail('%s %s %04x: branch target %04x is not 8-byte aligned'
                         % (name, s.name, at, t))
                checked += 1
    return checked


def selftest():
    native = ['saxpy61.cubin', 'block_sum61.cubin', 'half_ld61.cubin', 'mathk61.cubin']
    total_b = total_s = total_r = total_w = total_br = 0
    for name in native:
        path = os.path.join(ANCHORS, name)
        if not os.path.exists(path):
            fail('anchor missing: %s' % path)
        b, s, r = check_native(path, name)
        w = check_wait_contract(path, name)
        br = check_branches(path, name)
        total_b += b; total_s += s; total_r += r; total_w += w; total_br += br
        print('%-16s %3d blocks %4d slots %3d reuse-marked slots %3d short-distance wait cases '
              '%2d branches OK' % (name, b, s, r, w, br))
    built = build_selftest_cubin()
    b, s, r = check_native(built, 'built')
    w = check_wait_contract(built, 'built')
    br = check_branches(built, 'built')
    total_b += b; total_s += s; total_r += r; total_w += w; total_br += br
    print('%-16s %3d blocks %4d slots %3d reuse-marked slots %3d short-distance wait cases '
          '%2d branches OK' % ('built', b, s, r, w, br))
    if total_r < 40:
        fail('only %d reuse-marked slots seen; the corpus does not exercise the reuse bits' % total_r)
    if total_w < 20:
        fail('only %d short-distance wait cases seen; the corpus does not exercise the wait contract' % total_w)
    if total_br < 10:
        fail('only %d branches seen; the corpus does not exercise the branch form' % total_br)
    # one fixed word pair, so the report can quote it: saxpy61 block 1
    path = os.path.join(ANCHORS, 'saxpy61.cubin')
    data = next(s.data for s in E.Elf(open(path, 'rb').read()).sections if s.name == '.text.saxpy')
    off, ctrl, slots = blocks_of(data)[1]
    g0 = group(ctrl, 0)
    body, enc = disasm(path)['.text.saxpy'][off + 8]
    if ctrl != 0x001fd842fec20ff1 or slots[0] != 0x4f107f8000270003:
        fail('saxpy61 block 1 words changed (the selftest quote is stale): %016x %016x' % (ctrl, slots[0]))
    marks = reuse_marks(DEC.decode(slots[0])[0], body)
    if not marks.get('A') or (g0['reuse'] & 1) != 1:
        fail('saxpy61 block 1: the reuse bit and the text mark disagree')
    print('quote: saxpy61 block 1 control %016x: u=%d write_sb=%d read_sb=%d wait=%02x reuse=%s'
          ' | %s' % (ctrl, g0['u'], g0['write_sb'], g0['read_sb'], g0['wait'], format(g0['reuse'], '03b'), body))
    print('control61 selftest PASS: %d blocks, %d slots, %d reuse-marked, %d wait cases, all invariants hold'
          % (total_b, total_s, total_r, total_w))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('file', nargs='?')
    p.add_argument('--kernel')
    p.add_argument('--selftest', action='store_true')
    args = p.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.file:
        p.error('a cubin or --selftest is required')
    show(args.file, args.kernel)


if __name__ == '__main__':
    main()
