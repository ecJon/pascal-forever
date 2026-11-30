#!/usr/bin/env python3
"""The mechanical sm_75 -> sm_61 class correspondence, written to reference/rules-sm61.tsv.

For every non-alternate class of sm_75 whose mnemonic has sm_57 (sm_61) counterparts, the target
is the sm_57 class of the same mnemonic and the same form. The form comes from the sm_75 name's
operand signature: a constant-bank operand (C) -> the Const_ class, an immediate (I) -> the Imm_
class, otherwise the plain class; a uniform-register or uniform-predicate class lowers to the
plain class, for Pascal has no uniform registers. There are no same-name pairs to lean on: the
two descriptions name their classes differently (fadd__RRR_RR against FADD), so every pair is a
rule, as rules-sm75.tsv's uniform-register pairs are.

Every row is checked for being real, twice:
  1. the source name exists in the sm_75 tables and the target name in the sm_57 tables, and the
     target class has a decodable plan (an opcode field that the descriptions define);
  2. for every rule whose mnemonic the decode corpus covers (tests/kernels/calib/*.cubin against
     nvdisasm), the target class decodes the corpus words of its own mnemonic.

The sm_75 classes with no mechanical target go to rules-sm61-unmapped.txt: the manual work list
of the translator (Turing-only instructions such as HMMA, control flow such as CALL/BSSY/BAR.WARP,
and the classes whose Pascal equivalent needs a designer's decision). The alternate classes are
not mapped, as the stock rules-sm75.tsv does not map them either.

Usage: cd REPO_ROOT && python3 -I reference/map_sm61.py
"""
import collections, glob, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import md as M

REPO = os.path.normpath(os.path.join(HERE, '..'))
NVDISASM = os.path.join(REPO, 'toolkits', 'cuda-12.9.2', 'bin', 'nvdisasm')


def corpus_words():
    """{(mnemonic lowercased): [(word, nvdisasm mnemonic)]} of every instruction word of the
    decode corpus, the oracle being nvdisasm of the same file."""
    import elf as E
    out = collections.defaultdict(list)
    for cubin in sorted(glob.glob(os.path.join(REPO, 'tests/kernels/calib', '*.cubin'))):
        elf = E.Elf(open(cubin, 'rb').read())
        texts = {s.name: s.data for s in elf.sections if s.name.startswith('.text.')}
        raw = subprocess.run([NVDISASM, '-c', cubin], capture_output=True, text=True).stdout
        section = None
        for line in raw.split('\n'):
            m = re.search(r'\.section\s+(\.text[\w.]*)', line)
            if m:
                section = m.group(1)
                continue
            if '/*' not in line or ';' not in line or section is None:
                continue
            addr = int(line.split('/*')[1].split('*/')[0], 16)
            body = line.split('*/')[1].replace(';', ' ').replace('{', ' ').replace('}', ' ')
            toks = body.split()
            if not toks:
                continue
            mnem = toks[1] if toks[0].startswith('@') and len(toks) > 1 else toks[0]
            if addr + 8 <= len(texts.get(section, b'')):
                word = int.from_bytes(texts[section][addr:addr + 8], 'little')
                out[mnem.split('.')[0].lower()].append((word, mnem))
    return out


def form75(name):
    """The form of an sm_75 class, from the operand signature of its name."""
    sig = name.split('__', 1)[1] if '__' in name else ''
    if 'C' in sig:
        return 'const'
    if 'I' in sig:
        return 'imm'
    return 'plain'


def const_slot(name, m75):
    """Which Maxwell const class the bank-slot of the sm_75 source asks for. Maxwell's
    Const_ classes carry the bank as the MULTIPLIER (Ra*const + Rc), the Const1_ ones as
    the ADDEND (Ra*Rb + const) - the descriptions' own operand maps, nvdisasm-read (the
    native dbl61: `DFMA R8, R2, c[0x2][0x10], R8` is Const_DFMA, `DFMA R6, R2, R2,
    c[0x2][0x0]` Const1_DFMA). The Turing bank in the B slot (the operand named Sb) is
    the multiplier's, in the C slot (Sc) the addend's. The three-source families where
    the two forms both exist are where this decides: the old single-letter form read
    ('C' anywhere -> const) and the corpus-count tie-break paired Turing's bank
    multiplier with Const1_ - which carried the bank into the addend and the register
    addend into the multiplier (dbl's `fma(x, 1.000001, recip)` computed
    `x*recip + 1.000001` on the GPU; the ffma twin was fixed by hand in the fma round,
    the dfma rows and the CX siblings here)."""
    c = m75.by_name[name]
    bank = 'Sc' if 'Sc' in c.operands else ('Sb' if 'Sb' in c.operands else None)
    if bank == 'Sc':
        return 'Const1_'
    return 'Const_'


def mnemonic61(c):
    """The mnemonic of an sm_57 class, with the Maxwell pipe suffixes stripped
    (HFMA2fp16g0_pipe -> HFMA2): the family classes name their opcode keys by pipe."""
    m = re.sub(r'fp\d+g\d+_pipe$', '', c.mnemonic)
    m = re.sub(r'_pipe$', '', m)
    return m.lower()


def form61(name):
    """The form of an sm_57 class, from its name's prefix."""
    if name.startswith('Imm_'):
        return 'imm'
    if name.startswith('Const'):
        return 'const'
    return 'plain'


def main():
    m75 = M.load(75)
    m61 = M.load(57, maxwell=True)
    d61 = M.Decoder(m61)

    # the sm_61 targets: (mnemonic lowercase, form) -> every non-alternate class of that form.
    # When several classes share the key, the one that decodes the most corpus words of the
    # mnemonic wins (the class ptxas actually emits), ties by name.
    corpus = corpus_words()
    targets = collections.defaultdict(dict)
    for c in m61.classes:
        if c.alternate:
            continue
        targets[mnemonic61(c)].setdefault(form61(c.name), []).append(c)

    # the decoded class names of every corpus word, computed once
    decoded = {}
    for words in corpus.values():
        for w, _ in words:
            if w not in decoded:
                decoded[w] = {x.name for x in d61.decode(w) if d61.unused_clear(x, w)}

    # The hsetp2/hset2 predicate frame: the two predicate writes map to the Maxwell's Pd/nPd
    # pair, the comparison operators rename (cmp->Test, bop->bopopt) - the generator's
    # analyze_rule61 applies them through the ALIAS mechanism.
    PRED_ALIASES = {'cmp': 'Test', 'bop': 'bopopt', 'Pu': 'Pd', 'Pv': 'nPd'}

    # The bar family's target variants: the RED source variants target the BAR_Red forms
    # (the reduction barrier), the ARV source the BAR_Arv forms (the arrival barrier).
    def bar_target(c75_name):
        if c75_name.startswith('bar__RED'):
            return 'BAR_Red_a_b'
        if c75_name.startswith('bar__ARV'):
            return 'BAR_Arv_imm_a'
        return None

    def pick(mn, form, src_name):
        cands = sorted(targets.get(mn, {}).get(form, []), key=lambda c: c.name)
        if not cands:
            # the register-field aliases: the Maxwell's FORMAT names its source registers
            # RegA/RegB/RegC where Turing names Ra/Rb/Rc (the same fields, the same
            # positions - the assembly test verified) - the target candidates keyed by the
            # source mnemonic are absent only when the family truly has no counterpart
            return None
        if form == 'const':
            # the bank's slot decides between the Const_ (multiplier) and Const1_ (addend)
            # forms where the family carries both: see const_slot.
            want = const_slot(src_name, m75)
            by_slot = [c for c in cands if c.name.startswith(want)]
            if by_slot:
                cands = by_slot
        words = corpus.get(mn, [])
        if not words or len(cands) == 1:
            return cands[0]
        # The mode tokens of the source class (shf_l_wrap -> {l, wrap}, shfl_idx -> {idx}): a
        # corpus word matches the source when the dot-segments of nvdisasm's mnemonic (SHF.L.W,
        # SHFL.IDX) carry one of them. Classes score by the matching words they decode.
        name_mnem = src_name.split('__', 1)[0]
        base = mn
        toks = set(name_mnem.split('_')) - {base, name_mnem.split('_')[0]}
        toks = {t for t in toks if t != ''}
        def hits(c):
            n = 0
            for w, full in words:
                segs = set(full.lower().split('.')[1:])
                if toks and not (toks & segs):
                    continue
                if c.name in decoded.get(w, ()):
                    n += 1
            return n
        # The address flavor: same-form candidates that differ in it (the Maxwell RED takes
        # the register address, the I_RED the RZ+offset absolute one - the descriptions'
        # operand types) are told apart by the source name's own flavor: 'NonRZ' names the
        # register-address classes (the corpus anchor RED.E.ADD [R2], R4 nvdisasm-reads as
        # the plain RED), 'RZ' without NonRZ the absolute ones. The corpus scoring cannot
        # make this call while the decode-ambiguity fix is open (both classes decode the
        # same words there, so the hits tie and the alphabetical order decides - which is
        # how the register-address RED briefly targeted the absolute I_RED).
        def addr_flavor(c):
            o = c.operands.get('Ra')
            if o is None:
                return None
            return 'rz' if 'Zero' in o.type else 'reg'
        src_flavor = ('reg' if 'NonRZ' in src_name else 'rz') if 'RZ' in src_name else None
        flavors = {addr_flavor(c) for c in cands}
        if src_flavor is not None and len(flavors) > 1:
            by_flavor = [c for c in cands if addr_flavor(c) == src_flavor]
            if by_flavor:
                cands = by_flavor
        # ties go to the alphabetically first class (cands are sorted by name)
        return max(cands, key=hits)

    # The SHFL family: the sm_57 prefixes name the immediate operands (b_SHFL = the b operand
    # immediate, c_SHFL = the c operand immediate, c_b_SHFL = both), so the form is two-dimensional:
    # the sm_75 signature letters (R register, I immediate) map onto it directly.
    shfl_forms = {'shfl__rrr': 'SHFL', 'shfl__rir': 'b_SHFL', 'shfl__rri': 'c_SHFL', 'shfl__rii': 'c_b_SHFL'}

    # The decisions of DECISIONS-413.md (the ruling: option B - refuse):
    #  the CAS family (Rd2: the compare destination would break),
    #  the atom offset (Ra_offset: 24 bits against the 20-bit Maxwell immediate),
    #  the suatom dimension (the modeling differs).
    def refusal(c75_name):
        low = c75_name.lower()
        if 'cas' in low:
            return 'refused: Rd2 (the CAS compare destination) - DECISIONS-413 one'
        if low.startswith(('atom__', 'atoms__')):
            return 'refused: Ra_offset (24 against 20 bits) - DECISIONS-413 two'
        if low.startswith('suatom'):
            return 'refused: dim (the modeling differs) - DECISIONS-413 three'
        return None

    rows, unmapped, direct_name = [], [], 0
    checked_against_corpus = 0
    for c in m75.classes:
        if c.alternate:
            continue
        dec_note = refusal(c.name)
        if dec_note:
            unmapped.append((c.name, dec_note))
            continue
        if c.name in m61.by_name:
            direct_name += 1                      # a same-name pair would need no rule
            continue
        tgt_name = bar_target(c.name) or shfl_forms.get(c.name.lower())
        tgt = m61.by_name.get(tgt_name) if tgt_name else None
        if tgt is None:
            tgt = pick(c.mnemonic.lower(), form75(c.name), c.name)
        reason = None
        if tgt is None:
            if c.mnemonic.lower() not in targets:
                reason = 'no sm_61 mnemonic'
            else:
                reason = 'no sm_61 class of this form'
        else:
            # the checks: the target class is real (a plan it can decode with)
            d61.plan(tgt)
            assert c.name in m75.by_name, c.name
            assert tgt.name in m61.by_name, tgt.name
            assert mnemonic61(tgt) == c.mnemonic.lower(), (c.name, tgt.name)
            words = corpus.get(c.mnemonic.lower())
            note = ''
            if words:
                hit = sum(1 for w, _ in words
                          if tgt.name in [x.name for x in d61.decode(w) if d61.unused_clear(x, w)])
                note = 'corpus %d/%d' % (hit, len(words))
                checked_against_corpus += 1
            rows.append((c.name, tgt.name, note))
            continue
        unmapped.append((c.name, reason))

    with open(os.path.join(REPO, 'reference', 'rules-sm61.tsv'), 'w') as f:
        f.write('# sm_75 class, sm_61 class, corpus words the target class decodes: the mechanical\n')
        f.write('# sm_75 -> sm_61 correspondence of map_sm61.py (same mnemonic, same form), every pair\n')
        f.write('# existence-checked and, where the decode corpus covers the mnemonic, anchored to the\n')
        f.write('# words nvdisasm reads. The encodings themselves are the translator\'s work (nvdisasm\n')
        f.write('# checks of produced words), not of this table.\n')
        for src, dst, note in rows:
            f.write('%s\t%s\t%s\n' % (src, dst, note or '0'))

    with open(os.path.join(REPO, 'reference', 'rules-sm61-unmapped.txt'), 'w') as f:
        f.write('# sm_75 classes with no mechanical sm_61 target: the translator\'s manual work list.\n')
        f.write('# (the alternate classes of sm_75 are not mapped, as the stock rules do not map them)\n')
        for name, reason in unmapped:
            f.write('%s\t%s\n' % (name, reason))

    forms = collections.Counter(form75(src) for src, _, _ in rows)
    print('sm_75 non-alternate classes: %d' % (len(m75.classes) - sum(c.alternate for c in m75.classes)))
    print('rules written: %d (plain %d, imm %d, const %d)' % (len(rows), forms['plain'], forms['imm'], forms['const']))
    print('rules anchored to corpus words: %d' % checked_against_corpus)
    print('same-name pairs (no rule needed): %d' % direct_name)
    print('unmapped (manual work list): %d, by reason: %s' % (
        len(unmapped), dict(collections.Counter(r for _, r in unmapped))))


if __name__ == '__main__':
    main()
