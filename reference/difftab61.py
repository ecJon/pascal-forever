#!/usr/bin/env python3
"""difftab61.py TRANSLATED.cubin NATIVE.cubin [--kernel NAME]... [--anchor PATH]... [--out DIR]

The per-instruction divergence table of a translated sm_61 image against a native sm_61 one,
mechanical: what every repair round of the sm_75 -> sm_61 route did by hand (dump the
translated words, put them beside the native ones, walk the fields) as a tool that refuses to
guess and marks what it cannot classify.

The two sides are the work of different compilers: their sequences and their registers differ
as a rule, and the translation carries inserted lowerings (XMAD.WIDE chains, FADD32I,
ISETP32I, ...) that no native word corresponds to. The tool therefore aligns the streams by
class and shape -- never by slot -- and then classifies every divergence:

  SAME        every field the descriptions names agrees
  REG         only register and predicate numbers differ (benign here by definition)
  LAYOUT      only a branch/SSY/PBK offset differs (the two codes are laid out differently)
  SUSPICIOUS  a field that is not a register and not a branch offset differs: the encoding
              coordinates to fix, with the field's name, bits and both values
  STRUCT      the same class loosely paired, but its shape bits differ (a modifier, a size, a
              default such as Test) -- positionally paired, said so on the row
  FORM        the same mnemonic as different classes (the form choice itself differs)
  SEQ3        a word only the translation has (an inserted lowering): checked against the
              native anchors at hand; anchored = a native word of the same class and shape
              exists somewhere, unanchored = none does, which is a catch
  NATIVE4     a run of words only the native side has (informational, aggregated per run)
  PAD         an encoded NOP the other side does not pair with (padding)
  AMBIG       a word that decodes to no class gets its own row; a word that decodes to
              several is said so on its row -- never guessed, always named

Fields are read from the Maxwell descriptions (md.load(57, maxwell=True)), the same decoder
nvdisasm was checked against (tests/kernels/calib/). A field is
  register-like: the R registers and the predicates, their polarity and PT marks -- the two
                 compilers may place the computation differently, a difference is benign here;
  immediate-like: branch offsets, integer and float immediates, constant-bank addresses,
                 special-register and surface choices -- differences are reported
                 (SUSPICIOUS), but only a branch offset is demoted to LAYOUT;
  shape:         everything else (modifiers, sizes, formats, defaults) -- part of the
                 alignment token, a difference is a STRUCT row.
Scheduling (the control word's groups) is printed beside the pairs but never counted: the two
compilers schedule differently by design.

The translated side is what the layer hands the driver: `VF_DEVICE_SM=61 vf-translate adapt
IN.cubin OUT.cubin` (host-side, no GPU), whose .text sections are 32-byte blocks -- the same
bytes the launch verification loads. A body of nothing but encoded NOPs and one EXIT is a
refusal the generator wrote as a trap; it is reported as such instead of a table of noise.
The `translate` subcommand's record form is not machine code and is refused by the decoder.

Anchors for SEQ3: every *.cubin directly in $VF_ANCHORS (~/code/pascal-forever-anchors),
plus the NATIVE cubin itself -- native words anywhere are native forms. Nothing of NVIDIA's
enters the repository through this tool: it only reads cubins given on the command line.

--selftest runs the tool against itself: the identity of a native anchor (no catch), the
single-bit corruption of one (a flipped register bit is REG, a flipped immediate bit is
exactly one SUSPICIOUS coordinate naming its field, a flipped shape bit is one STRUCT), and
the known corpus state: the adapted k_basic.135 against the native launch-verify image must
catch exactly the residuals EXPECTED_RESIDUALS records (each behind a ground truth; a fresh
or a vanished catch fails the selftest, so the table can never drift silently).

Usage:  cd REPO_ROOT && python3 -I reference/difftab61.py T.cubin N.cubin --out DIR
        cd REPO_ROOT && python3 -I reference/difftab61.py --selftest
"""
import argparse, collections, difflib, os, re, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import control61 as C61         # noqa: E402  (the Maxwell decoder, the blocks, the groups)
import elf as E                 # noqa: E402
import remap                    # noqa: E402

MD = C61.MD
DEC = C61.DEC
ANCHORS = C61.ANCHORS
BRANCHES = ('BRA', 'SSY', 'PBK')
TRAP_MNEMONICS = {'NOP', 'EXIT'}

REG_NAMES = {'Rd', 'Ra', 'Rb', 'Rc', 'Rd2'}
REG_ATTR = {'@Pg@not', '@Pa@not', '@Pb@not', '@Pc@not', '@Ps@not', '@Predicate@PT', 'nPd'}
IMM_KEY = re.compile(r'^(?:sImm|uImm\w*|fImm\w*|Imm\d+|imm\d*)$')


def is_reg_field(key, kind):
    """A register or a predicate: numbers that the two compilers choose freely."""
    if kind == 'operand':
        return key in REG_NAMES or key.startswith('P')
    return kind == 'attribute' and key in REG_ATTR


def is_imm_field(key, kind):
    """An immediate or a selector: a value the two compilers may legitimately pick differently
    (alignment only -- a difference is still reported, and only branch offsets are demoted)."""
    if kind == 'scaled':
        return True
    if kind == 'function':
        return 'ConstBank' in key
    if kind == 'operand':
        return bool(IMM_KEY.match(key)) or 'Integer' in key or key in ('SR', 'Sb', 'Sb2')
    return False


_steps, _masks = {}, {}


def steps_of(cls):
    if cls.name not in _steps:
        out = {}
        for key, (fs, kind, _op) in remap.steps(MD, DEC, cls).items():
            bits = sorted(b for f in fs for b in f.bits)
            if bits:
                out[(key, bits[0], bits[-1])] = kind
        _steps[cls.name] = out
    return _steps[cls.name]


def masks(cls):
    """(reg_mask, imm_mask) of a class: the bits of its register-like and immediate-like fields."""
    if cls.name not in _masks:
        reg = imm = 0
        for (_key, lo, hi), kind in steps_of(cls).items():
            m = (1 << (hi - lo + 1)) - 1 << lo
            if is_reg_field(_key, kind):
                reg |= m
            elif is_imm_field(_key, kind):
                imm |= m
        _masks[cls.name] = (reg, imm)
    return _masks[cls.name]


class Entry:
    """One nonzero instruction word of a stream, decoded."""
    __slots__ = ('off', 'word', 'cls', 'n', 'grp')

    def __init__(self, off, word, classes, grp):
        self.off, self.word, self.n, self.grp = off, word, len(classes), grp
        self.cls = classes[0] if classes else None

    @property
    def ambig(self):
        return self.cls is None or self.n > 1

    def token(self):
        """(class name, shape): the class with its register and immediate fields cleared."""
        if self.cls is None:
            return (None, self.word)
        reg, imm = masks(self.cls)
        return (self.cls.name, self.word & ~(reg | imm))

    def label(self):
        return '%s%s' % (self.cls.name if self.cls else '(no class)', '/ambig' if self.ambig else '')


def entries_of(data):
    """[Entry] of a .text section's bytes: the nonzero words in stream order."""
    out = []
    for off, ctrl, slots in C61.blocks_of(data):
        for k, word in enumerate(slots):
            if word == 0:
                continue
            classes = [c for c in DEC.decode(word) if DEC.unused_clear(c, word)]
            out.append(Entry(off + 8 * (k + 1), word, classes, C61.group(ctrl, k)))
    return out


def text_sections(path):
    """{kernel name: bytes} of a cubin's .text.* sections."""
    image = E.Elf(open(path, 'rb').read())
    return {s.name[len('.text.'):]: s.data for s in image.sections if s.name.startswith('.text.')}


# ---- field extraction and pair diff ----------------------------------------------------------------

def fields_of(entry):
    """[(key, lo, hi, value)] of one word, by the class's description."""
    return [(k, lo, hi, (entry.word >> lo) & ((1 << (hi - lo + 1)) - 1))
            for (k, lo, hi) in sorted(steps_of(entry.cls), key=lambda t: (t[1], t[0]))]


def payload_of(entry):
    """((key, lo, hi), value)... of the immediate-like fields of one word: the part of the
    word that the shape alignment masks and the field diff reports. Branch offsets are not
    payload: the two codes are laid out differently by construction, so a BRA always differs."""
    out = []
    for k, lo, hi, v in fields_of(entry):
        kind = field_kind(entry.cls, k, lo, hi)
        if kind is None or is_reg_field(k, kind) or not is_imm_field(k, kind):
            continue
        if k == 'sImm' and entry.cls.mnemonic in BRANCHES:
            continue
        out.append(((k, lo, hi), v))
    return tuple(sorted(out))


def field_kind(cls, key, lo, hi):
    return steps_of(cls).get((key, lo, hi))


def fmt(key, lo, hi, va, vb):
    def h(v):
        return '?' if v is None else '0x%x' % v
    return '%s[%d..%d]=%s/%s' % (key, lo, hi, h(va), h(vb))


def pair_diff(te, ne):
    """(reg, layout, sus, fix, unmappable) of two words of the same class, each a string."""
    fa = {(k, lo, hi): v for k, lo, hi, v in fields_of(te)}
    fb = {(k, lo, hi): v for k, lo, hi, v in fields_of(ne)}
    reg, layout, sus, fix, unmappable = [], [], [], [], []
    for key3 in sorted(set(fa) | set(fb), key=lambda t: (t[1], t[0])):
        va, vb = fa.get(key3), fb.get(key3)
        if va == vb:
            continue
        key, lo, hi = key3
        kind = field_kind(te.cls, key, lo, hi)
        if kind is None:                       # a key the other word's class does not name
            unmappable.append(fmt(key, lo, hi, va, vb))
        elif is_reg_field(key, kind):
            reg.append(fmt(key, lo, hi, va, vb))
        elif key == 'sImm' and te.cls.mnemonic in BRANCHES:
            layout.append(fmt(key, lo, hi, va, vb))
        elif is_imm_field(key, kind):
            sus.append(fmt(key, lo, hi, va, vb))
        else:
            fix.append(fmt(key, lo, hi, va, vb))
    return reg, layout, sus, fix, unmappable


def sched_diff(te, ne):
    """The differing control-group fields of a pair, 'k=a/b;...', or ''."""
    parts = []
    for key in ('u', 'write_sb', 'read_sb', 'wait', 'reuse', 'coupled'):
        if te.grp[key] != ne.grp[key]:
            parts.append('%s=%d/%d' % (key, te.grp[key], ne.grp[key]))
    return ';'.join(parts)


def branch_target(entry):
    """The address a BRA/SSY/PBK of this word points to, or None."""
    if entry.cls is None or entry.cls.mnemonic not in BRANCHES:
        return None
    for key, lo, hi, v in fields_of(entry):
        if key == 'sImm':
            if v >= 1 << (hi - lo):
                v -= 1 << (hi - lo + 1)
            return entry.off + 8 + v
    return None


# ---- anchors ---------------------------------------------------------------------------------------

def anchor_set(paths):
    """{(class, shape): (example word, anchor file)} over native anchor cubins; the first
    example of a shape wins."""
    out = {}
    for p in paths:
        for _name, data in text_sections(p).items():
            for e in entries_of(data):
                if e.cls is None or e.ambig:
                    continue
                out.setdefault(e.token(), (e.word, os.path.basename(p)))
    return out


# ---- comparison ------------------------------------------------------------------------------------

def note_of(e):
    if e is None:
        return ''
    notes = []
    if e.ambig:
        notes.append('ambiguous' if e.cls else 'decodes to no class')
    return '; '.join(notes)


def equal_pair(rows, stats, te, ne, payloads, at):
    """The row of a shape-aligned pair. `payloads` carries, for each class name, the payload
    multisets of both sides: a pair whose immediate fields differ while the other side has
    this class with the counterpart's payload elsewhere is marked a likely positional
    artifact -- the two words are shapes of one class, but probably not each other's match."""
    reg, layout, sus, fix, unmappable = pair_diff(te, ne)
    note = []
    if fix:
        # the shape token hid a difference: the masks overlap in this class -- a real field
        # difference, counted as a catch and named
        sus = sus + fix
        note.append('shape-equal but a non-payload field differs')
    if unmappable:
        note.append('unmappable: ' + ' '.join(unmappable))
    if sus and te.cls is not None:
        tp, np_ = payload_of(te), payload_of(ne)
        t_here, n_here = payloads.get(te.cls.name, ((), ()))
        if np_ in t_here or tp in n_here:
            note.append('payloads differ and the other side has this class with the counterpart\'s '
                        'payload elsewhere: the pairing may be positional')
    target = (branch_target(te), branch_target(ne))
    if layout and target[0] is not None:
        layout.append('target %04x/%04x' % target)
    verdict = 'SUSPICIOUS' if sus else 'LAYOUT' if layout else 'REG' if reg else 'SAME'
    for v in (reg, layout, sus, fix, unmappable):
        v.sort()
    fields = ' '.join(['R: ' + ' '.join(reg), 'L: ' + ' '.join(layout),
                       'S: ' + ' '.join(sus), 'F: ' + ' '.join(fix)]).strip()
    first = None
    for item in sus + fix:
        first = item.split('[')[0]
        break
    rows.append(dict(cat=verdict, ti=at, t=te, n=ne, fields=fields, first=first,
                     sched=sched_diff(te, ne),
                     note='; '.join(note + [x for x in (note_of(te), note_of(ne)) if x])))
    stats[verdict] += 1


def compare(name, ta, na, anchors):
    """(rows, stats) of one kernel. Rows are dicts; stats counts the categories."""
    rows, stats = [], collections.Counter()
    # the payloads of every class on both sides, for the pairing-artifact note
    t_pay, n_pay = collections.defaultdict(list), collections.defaultdict(list)
    for e in ta:
        if e.cls is not None:
            t_pay[e.cls.name].append(payload_of(e))
    for e in na:
        if e.cls is not None:
            n_pay[e.cls.name].append(payload_of(e))
    payloads = {c: (tuple(t_pay.get(c, ())), tuple(n_pay.get(c, ()))) for c in set(t_pay) | set(n_pay)}
    sm = difflib.SequenceMatcher(None, [e.token() for e in ta], [e.token() for e in na], autojunk=False)
    rowi = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            ea, eb = ta[i1:i2], na[j1:j2]
            # inside a run of equal shapes the pairing is refined by payload, so that two
            # words of one class with different constants do not shadow each other's match
            if len(ea) > 1 and len(eb) > 1:
                sm1 = difflib.SequenceMatcher(None, [e.token() + (payload_of(e),) for e in ea],
                                              [e.token() + (payload_of(e),) for e in eb], autojunk=False)
                for tag1, a1, a2, b1, b2 in sm1.get_opcodes():
                    if tag1 == 'equal':
                        for k in range(a2 - a1):
                            equal_pair(rows, stats, ea[a1 + k], eb[b1 + k], payloads, rowi + a1 + k)
                    else:
                        seq3_form(rows, stats, ea[a1:a2], eb[b1:b2], anchors, rowi + a1)
            else:
                for k in range(len(ea)):
                    equal_pair(rows, stats, ea[k], eb[k], payloads, rowi + k)
        else:
            loose(rows, stats, ta[i1:i2], na[j1:j2], anchors, rowi)
        rowi += len(ta[i1:i2])
    for i, r in enumerate(rows):
        r['ti'] = i
    return rows, stats


def loose(rows, stats, la, lb, anchors, rowi):
    """The rows of a run the shape alignment could not pair: by class, then by mnemonic,
    then SEQ3/NATIVE4/PAD for what remains. Pairing here is positional within the run and
    every row it produced says so."""
    stats['loose_runs'] += 1
    if len(la) != len(lb):
        mismatch = '; counts differ: %d translated / %d native' % (len(la), len(lb))
    else:
        mismatch = ''
    sm2 = difflib.SequenceMatcher(None, [e.cls.name if e.cls else '' for e in la],
                                  [e.cls.name if e.cls else '' for e in lb], autojunk=False)
    for tag, k1, k2, l1, l2 in sm2.get_opcodes():
        if tag == 'equal':
            for k in range(k2 - k1):
                same_class_pair(rows, stats, la[k1 + k], lb[l1 + k], rowi + k1 + k,
                                'positional pairing in a shape-mismatched run' + mismatch)
        elif tag == 'replace':
            seq3_form(rows, stats, la[k1:k2], lb[l1:l2], anchors, rowi + k1, mismatch)
        elif tag == 'delete':
            seq3_only(rows, stats, la[k1:k2], anchors, rowi + k1)
        elif tag == 'insert':
            native_only(rows, stats, lb[l1:l2], rowi + k1)


def same_class_pair(rows, stats, te, ne, at, note):
    """The row of a loosely paired pair of one class: the verdicts of a shape-aligned pair,
    on a row that says the pairing is positional."""
    reg, layout, sus, fix, unmappable = pair_diff(te, ne)
    for v in (reg, layout, sus, fix, unmappable):
        v.sort()
    target = (branch_target(te), branch_target(ne))
    if layout and target[0] is not None:
        layout.append('target %04x/%04x' % target)
    verdict = 'STRUCT' if fix else 'SUSPICIOUS' if sus else 'LAYOUT' if layout else 'REG' if reg else 'SAME'
    fields = ' '.join(['R: ' + ' '.join(reg), 'L: ' + ' '.join(layout),
                       'S: ' + ' '.join(sus), 'F: ' + ' '.join(fix)]).strip()
    first = None
    for item in sus + fix:
        first = item.split('[')[0]
        break
    rows.append(dict(cat=verdict, ti=at, t=te, n=ne, fields=fields, first=first,
                     sched=sched_diff(te, ne),
                     note=note + ('; ' + note_of(te) if note_of(te) else '')))
    stats[verdict] += 1


def seq3_form(rows, stats, la, lb, anchors, base, mismatch=''):
    """A replace block left after class pairing: pair by mnemonic (the form choice differs),
    the translated rest as SEQ3, the native rest as NATIVE4. Common fields are compared by
    name and bit span; branch offsets are layout, everything else is a catch."""
    sm3 = difflib.SequenceMatcher(None, [e.cls.mnemonic if e.cls else '' for e in la],
                                  [e.cls.mnemonic if e.cls else '' for e in lb], autojunk=False)
    used_l, used_b = set(), set()
    for tag, k1, k2, l1, l2 in sm3.get_opcodes():
        if tag == 'equal':
            for k in range(k2 - k1):
                te, ne = la[k1 + k], lb[l1 + k]
                used_l.add(k1 + k)
                used_b.add(l1 + k)
                if te.cls is not None and ne.cls is not None and te.cls.name == ne.cls.name:
                    # the same class: classify exactly as a shape-aligned pair would be
                    same_class_pair(rows, stats, te, ne, base + k1 + k,
                                    'same class, paired by class in a shape-mismatched run' + mismatch)
                    continue
                fa = {(kk, lo, hi): v for kk, lo, hi, v in fields_of(te)}
                fb = {(kk, lo, hi): v for kk, lo, hi, v in fields_of(ne)}
                common = sorted(set(fa) & set(fb), key=lambda t: (t[1], t[0]))
                regc, layout, coords = [], [], []
                for c in common:
                    if fa[c] == fb[c]:
                        continue
                    item = '%s[%d..%d]=0x%x/0x%x' % (c[0], c[1], c[2], fa[c], fb[c])
                    kind = field_kind(te.cls, c[0], c[1], c[2]) if te.cls else None
                    if c[0] == 'sImm' and te.cls is not None and te.cls.mnemonic in BRANCHES:
                        layout.append(item)
                    elif kind is not None and is_reg_field(c[0], kind):
                        regc.append(item)
                    else:
                        coords.append(item)
                if layout:
                    tgt = (branch_target(te), branch_target(ne))
                    if tgt[0] is not None:
                        layout.append('target %04x/%04x' % tgt)
                # the classes differing is itself the divergence: the form choice. LAYOUT only
                # where the classes agree and nothing but a branch offset differs.
                form = bool(coords) or (te.cls is not None and ne.cls is not None
                                        and te.cls.name != ne.cls.name)
                rows.append(dict(cat='FORM' if form else 'LAYOUT', ti=base + k1 + k, t=te, n=ne,
                                 first=coords[0].split('[')[0] if coords else None,
                                 fields=' '.join(['R: ' + ' '.join(regc), 'S: ' + ' '.join(coords),
                                                  'L: ' + ' '.join(layout)]).strip(),
                                 sched=sched_diff(te, ne),
                                 note='same mnemonic %s as %s / %s; positional pairing%s' % (
                                     te.cls.mnemonic if te.cls else '?', te.label(), ne.label(), mismatch)))
                stats[rows[-1]['cat']] += 1
    seq3_only(rows, stats, [e for i, e in enumerate(la) if i not in used_l], anchors, base)
    native_only(rows, stats, [e for i, e in enumerate(lb) if i not in used_b], base)


def seq3_only(rows, stats, es, anchors, base):
    """Words only the translated side has: anchored against the native forms at hand, or a catch."""
    for e in es:
        if e.cls is None:
            rows.append(dict(cat='AMBIG', ti=base, t=e, n=None, first=None, fields='',
                             sched='', note='decodes to no class: not comparable, refused to guess'))
            stats['AMBIG'] += 1
            continue
        if e.cls.mnemonic == 'NOP':
            rows.append(dict(cat='PAD', ti=base, t=e, n=None, fields='', first=None, sched='', note='encoded NOP'))
            stats['PAD'] += 1
            continue
        stats['SEQ3'] += 1
        hit = anchors.get(e.token()) if e.cls is not None else None
        flds = ' '.join('%s[%d..%d]=%d' % (k, lo, hi, v) for k, lo, hi, v in fields_of(e)) if e.cls else ''
        if hit:
            rows.append(dict(cat='SEQ3', ti=base, t=e, n=None, first=None,
                             fields='fields: ' + flds + ' | anchor %016x (%s)' % hit,
                             sched='', note='anchored form (%s)' % hit[1]))
            stats['SEQ3_anchored'] += 1
        else:
            rows.append(dict(cat='SEQ3', ti=base, t=e, n=None, first=None,
                             fields='fields: ' + flds,
                             sched='', note='UNANCHORED: no native word of this class and shape at hand'))
            stats['SEQ3_unanchored'] += 1


def native_only(rows, stats, es, base):
    """Words only the native side has, aggregated per run (informational)."""
    if not es:
        return
    hist = collections.Counter(e.label() for e in es)
    nops = hist.pop('NOP', 0)
    if nops:
        rows.append(dict(cat='PAD', ti=base, t=None, n=None, fields='', first=None,
                         sched='', note='%d encoded NOP(s) only the native side has' % nops))
        stats['PAD'] += nops
    if hist:
        rows.append(dict(cat='NATIVE4', ti=base, t=None, n=es[0], first=None,
                         fields=', '.join('%s x%d' % kv for kv in sorted(hist.items())),
                         sched='', note='no translated word of this class in this run'))
        stats['NATIVE4'] += sum(hist.values())


def is_trap(es):
    """A generator refusal: nothing but encoded NOPs and an EXIT."""
    ms = {e.cls.mnemonic for e in es if e.cls is not None}
    return bool(es) and ms <= TRAP_MNEMONICS and any(e.cls is not None and e.cls.mnemonic == 'EXIT' for e in es)


# ---- output ----------------------------------------------------------------------------------------

CATS = ('SAME', 'REG', 'LAYOUT', 'SUSPICIOUS', 'STRUCT', 'FORM', 'SEQ3', 'NATIVE4', 'PAD', 'AMBIG')


def w(e, side):
    if e is None:
        return ''
    return '%04x %016x %s' % (e.off, e.word, e.label())


def kernel_md(name, rows, stats, tword, nword, refused, tstats):
    out = ['## %s' % name, '',
           'translated %d words, native %d words%s' % (tword, nword, ' (translated side: %s)' % tstats if tstats else '')]
    if refused:
        out.append('**refused at translation**: the body the layer writes is a trap '
                   '(encoded NOPs and an EXIT only); no per-word table. The native classes it would need:')
        for line in refused.splitlines():
            out.append('> ' + line)
        out.append('')
        return '\n'.join(out)
    out += ['', '| # | verdict | translated | native | field diffs | sched | note |',
            '|---|---------|------------|--------|-------------|-------|------|']
    for r in rows:
        out.append('| %d | %s | %s | %s | %s | %s | %s |' % (
            r['ti'], r['cat'], w(r['t'], 't'), w(r['n'], 'n'),
            (r['fields'] or '').replace('|', '\\|'), r['sched'], (r['note'] or '').replace('|', '\\|')))
    out += ['', 'counts: ' + ', '.join('%s %d' % (c, stats[c]) for c in CATS if stats[c])]
    susp = [r for r in rows if r['cat'] in ('SUSPICIOUS', 'STRUCT', 'FORM')]
    if susp:
        out += ['', '### the catches of %s' % name, '']
        for r in susp:
            out.append('- #%d %s: t %s / n %s -- %s %s' % (
                r['ti'], r['cat'], w(r['t'], 't'), w(r['n'], 'n'), r['fields'], r['note']))
    return '\n'.join(out)


def kernel_tsv(name, rows):
    out = ['\t'.join(('kernel', 'i', 'verdict', 't_off', 't_word', 't_class',
                      'n_off', 'n_word', 'n_class', 'fields', 'sched', 'note'))]
    for r in rows:
        t, n = r['t'], r['n']
        out.append('\t'.join((name, str(r['ti']), r['cat'],
                              '%x' % t.off if t else '', '%x' % t.word if t else '', t.label() if t else '',
                              '%x' % n.off if n else '', '%x' % n.word if n else '', n.label() if n else '',
                              r['fields'].replace('\t', ' '), r['sched'], r['note'].replace('\t', ' '))))
    return '\n'.join(out)


# ---- driver ----------------------------------------------------------------------------------------

def run(translated, native, kernels, anchor_paths, out):
    tsecs, nsecs = text_sections(translated), text_sections(native)
    anchors = anchor_set(anchor_paths)
    print('anchors: %d native (class, shape) forms from %d cubins' % (len(anchors), len(anchor_paths)))
    common = sorted(set(tsecs) & set(nsecs), key=str.lower)
    only_t, only_n = sorted(set(tsecs) - set(nsecs)), sorted(set(nsecs) - set(tsecs))
    for n in only_t:
        print('only the translated image has: %s' % n)
    for n in only_n:
        print('only the native image has: %s' % n)
    if kernels:
        missing = [k for k in kernels if k not in common]
        if missing:
            sys.exit('not on both sides: %s' % ', '.join(missing))
        common = [k for k in common if k in set(kernels)]
    summary = []
    for name in common:
        ta, na = entries_of(tsecs[name]), entries_of(nsecs[name])
        refused = None
        tstats = ''
        if is_trap(ta) and not is_trap(na):
            hist = collections.Counter(e.label() for e in na)
            refused = 'native classes: ' + ', '.join('%s x%d' % kv for kv in sorted(hist.items()))
            stats = collections.Counter(NATIVE4=sum(v for k, v in hist.items() if k != 'NOP'))
            rows = []
        else:
            rows, stats = compare(name, ta, na, anchors)
        if any(e.ambig for e in ta) or any(e.ambig for e in na):
            tstats = '%d ambiguous translated, %d ambiguous native' % (
                sum(1 for e in ta if e.ambig), sum(1 for e in na if e.ambig))
        md = kernel_md(name, rows, stats, len(ta), len(na), refused, tstats)
        tsv = kernel_tsv(name, rows)
        if out:
            with open(os.path.join(out, '%s.md' % name), 'w') as f:
                f.write(md + '\n')
            with open(os.path.join(out, '%s.tsv' % name), 'w') as f:
                f.write(tsv + '\n')
        line = '%-12s t=%-3d n=%-3d %s' % (name, len(ta), len(na),
                                           ' '.join('%s=%d' % (c, stats[c]) for c in CATS if stats[c]))
        if refused:
            line += '  REFUSED(trap body)'
        print(line)
        summary.append((name, stats, rows))
    if out:
        write_summary(summary, out)
    return summary


def write_summary(summary, out):
    lines = ['# difftab61: divergence of the translated sm_61 image against the native one', '',
             '| kernel | ' + ' | '.join(CATS) + ' |', '|' + '---|' * (len(CATS) + 1)]
    tsv = ['\t'.join(('kernel',) + CATS)]
    total = collections.Counter()
    for name, stats, rows in summary:
        cells = [str(stats[c]) for c in CATS]
        lines.append('| %s | %s |' % (name, ' | '.join(cells)))
        tsv.append('\t'.join((name,) + tuple(cells)))
        total.update(stats)
    lines += ['', 'total | ' + ' | '.join(str(total[c]) for c in CATS), '']
    tsv.append('\t'.join(('total',) + tuple(str(total[c]) for c in CATS)))
    for name, stats, rows in summary:
        susp = [r for r in rows if r['cat'] in ('SUSPICIOUS', 'STRUCT', 'FORM')]
        unanch = [r for r in rows if r['cat'] == 'SEQ3' and 'UNANCHORED' in r['note']]
        if susp or unanch:
            lines += ['## %s' % name, '']
            for r in susp:
                lines.append('- #%d %s: t %s / n %s -- %s %s' % (
                    r['ti'], r['cat'], w(r['t'], 't'), w(r['n'], 'n'), r['fields'], r['note']))
            for r in unanch:
                lines.append('- #%d SEQ3 UNANCHORED: t %s -- %s' % (r['ti'], w(r['t'], 't'), r['fields']))
            lines.append('')
    with open(os.path.join(out, 'summary.md'), 'w') as f:
        f.write('\n'.join(lines))
    with open(os.path.join(out, 'summary.tsv'), 'w') as f:
        f.write('\n'.join(tsv) + '\n')


def default_anchors(native):
    """The anchor paths: every cubin directly in $VF_ANCHORS, plus the native image itself."""
    paths = [native]
    if os.path.isdir(ANCHORS):
        paths += sorted(os.path.join(ANCHORS, f) for f in os.listdir(ANCHORS) if f.endswith('.cubin'))
    return paths


# ---- the selftest ----------------------------------------------------------------------------------

def fail(msg):
    print('difftab61 selftest FAIL: %s' % msg)
    sys.exit(1)


# The catches the corpus is known to carry, each behind a ground truth (nvdisasm on both
# images and the CUDA source in tests/kernels/k_basic.cu; reference/DECISIONS-413.md tells
# the rounds). Every SUSPICIOUS/STRUCT/FORM row the comparison finds must match one of the
# signatures of its kernel, and every signature but a SEQ3 one must be found: when a repair
# round fixes one, the selftest fails here and the table is updated, never silently. The SEQ3
# entries (a translated form no native anchor cubin has) are one-directional -- the anchor
# corpus at hand grows, and an unanchored form becoming anchored is good news, not a change
# of the two images. A signature is (verdict, translated class, first catch field or None).
EXPECTED_RESIDUALS = {
    # The catches the 2026-11-29 repair round fixed are gone from every kernel: saxpy's FFMA
    # is the native Const_FFMA form (the bank back in the multiply, a*x+y), the wide index
    # multiply of a constant power-of-two lowers to the native shift pair (SHL i, k; SHR
    # i, 32-k - the high word i >> 30 where the chain's sign word shifted by 31), and the
    # plain loads and stores carry no cache-op hint (the SCO scope and the SEM ordering have
    # no Maxwell counterpart; the uniform __ldg sibling names the .CI the ldgc61 anchor
    # pairs). saxpy's translated stream is 24 words against the native 24, histo's MOV32I
    # pairing artifact resolved with the stream's shape (the increment pairs REG now).
    # What remains: block_sum's predicated loop chain - words whose forms no native anchor
    # cubin here has (the guard-annotated Imm_SHL of the guarded index multiply included:
    # no native word at hand runs a shift under @!P0).
    'block_sum': [('SEQ3', 'IMAD', None), ('SEQ3', 'Const_IADD', None),
                  ('SEQ3', 'LEA_LO_REG', None), ('SEQ3', 'Imm_SHL', None)],
    # dbl's table arrived with the sx32 round (the kernel refused before it): the two compilers'
    # division epilogues differ in schedule and in which word carries the "+1 if negative"
    # correction (Turing folds sign(i) into the magic multiply's low chain, Maxwell adds the
    # top bit of the product's high word - the same value, the constant being odd), so the
    # class-aligner pairs positionally and the differences below are that pairing's, each read
    # against nvdisasm on both images:
    'dbl':      [('SUSPICIOUS', 'Imm_SHR', 'IsSigned(Integer32)'),  # sign(i) SHR.S32 beside the
                                                           # native top-bit SHR.U32 (positional;
                                                           # the amounts agree 0x1f since the
                                                           # imad-constant round moved the words)
                 ('SUSPICIOUS', 'CAL', 'sImm'),            # each side calls its own slowpath place
                 # (the cache-op STRUCT rows left with the plain-load round: Maxwell cop
                 # carries no hint and the plain rules now pin that)
                 ('STRUCT', 'IADD', 'PSign(PO,Ra@negate,Rb@negate)'),  # 1 translated IADD beside 5
                 ('FORM', 'DFMA', None),                   # the two compilers' different DFMA forms
                                                           # pairing positionally (the mathk3 round:
                                                           # the corpus's immediate-ADDEND DFMA words
                                                           # move to the register form the swap fix
                                                           # builds - the native materializes the same
                                                           # constants in the bank):
                 ('FORM', 'DFMA', None), ('FORM', 'DFMA', None),
                 ('FORM', 'DFMA', None), ('FORM', 'DFMA', None),
                 ('FORM', 'DFMA', None), ('FORM', 'DFMA', None),
                 ('FORM', 'DFMA', None), ('FORM', 'ISETP', None),                  # MOV32I + register ISETP (the same round)
                 ('FORM', 'ISETP', None),
                 ('SEQ3', 'IMAD', None),                   # translated-only forms: the XMAD-chain
                                                           # folds' IMAD words, the LEA.HI.CC
                                                           # producer, the IADD3.RS sums, the I2F.F64
                                                           # of the remainder, the register ISETPs -
                                                           # no native anchor cubin carries the forms
                 ('SEQ3', 'LEA_HI_REG', None),
                 ('SEQ3', 'IADD3', None),
                 ('SEQ3', 'I2F_F64', None),
                 ('SEQ3', 'ISETP', None),
                 # the mathk3 round: the float compare whose immediate the Maxwell 20-bit
                 # form cannot carry lowers as MOV32I + register FSETP (the register
                 # sibling's rule applied to the word with the immediate read as a
                 # register; dbl's sinf-epilogue GEU with the |Ra| absolute and a real
                 # register operand - the fsetp_reg61 twin anchors the frame at GE, and
                 # GEU's Test number rides the same field the corpus's own GEU words
                 # carry - but no native cubin at hand runs GEU in that frame)
                 ('SEQ3', 'FSETP', None)],
    # The mathk residual after the mathk3 round (the ffma source modifiers and the
    # inexact FSETP immediate both fixed - the STRUCT PSignFFMA row and the 105600.0
    # compare are gone). What the table still catches, read against nvdisasm on both
    # images, is the two compilers: every translated immediate equals its own source
    # word's immediate (checked word for word in the round), and the native constants
    # beside them are the 12.9 compiler's own choices - the pairing is positional.
    #   MOV32I x6: the lower_ffma_imm copies of the source's own float immediates
    #   (0x3bbb989d <- source 0x6c0, 0x437c0000 <- 0x6e0, 0x37cbac00 <- 0x780,
    #   0x3fb8aa3b <- 0x790/0xb10/0xb70/0xba0, 0x3a2c32e4 <- 0xa40, 0x3c93bb73 <- 0xb60)
    #   beside the native's 0.5, 0.0180337, 1e-5, 0.001388, 0.00065 - each compiler
    #   materializes its own sinf/expf/powf coefficient set.
    #   Imm_FFMA x3: the same constants inside the immediate FFMAs (the SAT+negate word
    #   is source 0x710's own modifiers, faithfully carried); Imm_ISETP x3: the source's
    #   own classification thresholds (20, 28, 28) beside the native's 4, 12, 16 - the
    #   two compilers test at different points of the range selection; Imm_SHR: the
    #   source's own shift 23 (beside the SHL 8) against the native's 5. CAL: each side
    #   calls its own slowpath place (dbl's same row). FORM: the form choices - the
    #   source's register FFMA/SEL where the native used the Const_ bank forms (the two
    #   compilers pick per constant) and the SHF direction pair of the reduction.
    #   SEQ3: the inserted lowerings' words (the IADD3 wrap sums, the LOP3_LUT sign
    #   clears, the SHF_L_reg, the LEA_LO_REG, the I2F_F64 of the double path, the
    #   register ISETP the fold kept, the register FSETP of the inexact-immediate
    #   lowering above) - no native anchor cubin at hand carries the forms.
    'mathk':    [('SUSPICIOUS', 'MOV32I', 'uImm'),
                 ('SUSPICIOUS', 'MOV32I', 'uImm'),
                 ('SUSPICIOUS', 'MOV32I', 'uImm'),
                 ('SUSPICIOUS', 'MOV32I', 'uImm'),
                 ('SUSPICIOUS', 'MOV32I', 'uImm'),
                 ('SUSPICIOUS', 'MOV32I', 'uImm'),
                 ('SUSPICIOUS', 'MOV32I', 'uImm'),
                 ('SUSPICIOUS', 'Imm_ISETP', 'uImm'),
                 ('SUSPICIOUS', 'Imm_ISETP', 'uImm'),
                 ('SUSPICIOUS', 'Imm_ISETP', 'uImm'),
                 ('SUSPICIOUS', 'Imm_FFMA', 'uImm'),
                 ('SUSPICIOUS', 'Imm_FFMA', 'uImm'),
                 ('SUSPICIOUS', 'Imm_SHR', 'uImm'),
                 ('SUSPICIOUS', 'CAL', 'sImm'),
                 ('FORM', 'FFMA', None),
                 ('FORM', 'FFMA', None),
                 ('FORM', 'FFMA', None),
                 ('FORM', 'FFMA', None),
                 ('FORM', 'FFMA', None),
                 ('FORM', 'FFMA', None),
                 ('FORM', 'FFMA', None),
                 ('FORM', 'FFMA', None),
                 ('FORM', 'FFMA', None),
                 ('FORM', 'FFMA', None),
                 ('FORM', 'FFMA', 'Rc@negate'),
                 ('FORM', 'SEL', 'Pa@not'),
                 ('FORM', 'SEL', 'Pa@not'),
                 ('FORM', 'SHF_R_imm', 'uImm'),
                 ('SEQ3', 'IADD3', None),
                 ('SEQ3', 'LOP3_LUT', None),
                 ('SEQ3', 'SHF_L_reg', None),
                 ('SEQ3', 'LEA_LO_REG', None),
                 ('SEQ3', 'I2F_F64', None),
                 ('SEQ3', 'ISETP', None),
                 ('SEQ3', 'FSETP', None)],
}


def flipped(entry, mask):
    return Entry(entry.off, entry.word ^ mask, list(DEC.decode(entry.word ^ mask)), entry.grp)


def selftest():
    saxpy = os.path.join(ANCHORS, 'saxpy61.cubin')
    if not os.path.exists(saxpy):
        fail('anchor missing: %s' % saxpy)
    entries = entries_of(text_sections(saxpy)['saxpy'])
    anchors = anchor_set(default_anchors(saxpy))
    if not anchors:
        fail('the anchor set is empty')
    # 1. identity: the tool against itself on a native image -- nothing may be a catch
    rows, stats = compare('identity', entries, entries, anchors)
    if stats['SUSPICIOUS'] or stats['STRUCT'] or stats['FORM'] or stats['SEQ3']:
        fail('the identity comparison catches %s' % dict(stats))
    if stats['SAME'] + stats['REG'] + stats['LAYOUT'] < len(entries) - 1:
        fail('the identity comparison paired only %s of %d words' % (dict(stats), len(entries)))
    print('identity: %d words, %s' % (len(entries), dict(stats)))
    # 2. one flipped register bit is REG, never a catch
    reg_entry = next((e for e in entries if e.cls is not None and (masks(e.cls)[0] & e.word)), None)
    if reg_entry is None:
        fail('no word with a register field set in %s' % saxpy)
    rset = masks(reg_entry.cls)[0] & reg_entry.word
    bit = rset & -rset
    rows, stats = compare('regflip', entries, [flipped(e, bit) if e is reg_entry else e for e in entries], anchors)
    if stats['SUSPICIOUS'] or stats['STRUCT'] or stats['FORM'] or stats['SEQ3']:
        fail('a flipped register bit produced %s' % dict(stats))
    print('register flip (bit %d of %s): %s' % (bit.bit_length() - 1, reg_entry.cls.name, dict(stats)))
    # 3. one flipped immediate bit is exactly one SUSPICIOUS coordinate naming its field
    imm_entry = next((e for e in entries if e.cls is not None and (masks(e.cls)[1] & e.word)
                      and e.cls.mnemonic not in BRANCHES), None)
    if imm_entry is None:
        fail('no word with an immediate field set in %s' % saxpy)
    iset = masks(imm_entry.cls)[1] & imm_entry.word
    bit = iset & -iset
    rows, stats = compare('immflip', entries, [flipped(e, bit) if e is imm_entry else e for e in entries], anchors)
    if stats['SUSPICIOUS'] != 1:
        fail('one flipped immediate bit produced %s, expected exactly one SUSPICIOUS' % dict(stats))
    row = next(r for r in rows if r['cat'] == 'SUSPICIOUS')
    if row['first'] is None or 'S: ' not in row['fields']:
        fail('the SUSPICIOUS row of the flipped immediate names no field: %r' % row['fields'])
    print('immediate flip (bit %d of %s): %s -- %s' % (bit.bit_length() - 1, imm_entry.cls.name, dict(stats), row['fields']))
    # 4. one flipped shape bit is a STRUCT (the class pairs loosely and the field is named)
    fix_entry = None
    for e in entries:
        if e.cls is None:
            continue
        reg, imm = masks(e.cls)
        shape = e.word & ~(reg | imm)
        if shape & (shape - 1):
            fix_entry = e
            break
    if fix_entry is None:
        fail('no word with more than one shape bit in %s' % saxpy)
    bit = shape & -shape
    rows, stats = compare('shapeflip', entries, [flipped(e, bit) if e is fix_entry else e for e in entries], anchors)
    if stats['STRUCT'] != 1:
        fail('one flipped shape bit produced %s, expected exactly one STRUCT' % dict(stats))
    row = next(r for r in rows if r['cat'] == 'STRUCT')
    print('shape flip (bit %d of %s): %s -- %s' % (bit.bit_length() - 1, fix_entry.cls.name, dict(stats), row['fields']))
    # 5. the known corpus state: the adapted k_basic.135 against the native launch-verify image
    dist = os.path.join(os.path.normpath(os.path.join(HERE, '..')), 'dist', 'bin', 'vf-translate')
    native = os.path.join(ANCHORS, 'g1-logs', 'launch-verify', 'bin', 'k_basic.sm61.cubin')
    corpus = os.path.join(os.path.normpath(os.path.join(HERE, '..')), 'tests', 'kernels', 'k_basic.135.sm75.cubin')
    if not os.path.exists(dist):
        fail('dist/bin/vf-translate is not built: the corpus check needs it (scripts/build.sh)')
    if not os.path.exists(native):
        fail('native reference missing: %s' % native)
    with tempfile.TemporaryDirectory(prefix='difftab61-selftest-') as tmp:
        adapted = os.path.join(tmp, 'k_basic.135.policy.sm61.cubin')
        env = dict(os.environ, VF_DEVICE_SM='61')
        run_ = subprocess.run([dist, 'adapt', corpus, adapted], capture_output=True, text=True, env=env)
        if run_.returncode or not os.path.exists(adapted):
            fail('vf-translate adapt failed: %s%s' % (run_.stdout, run_.stderr))
        summary = run(adapted, native, sorted(EXPECTED_RESIDUALS), default_anchors(native), None)
    byname = {n: (s, rows) for n, s, rows in summary}
    for name in sorted(EXPECTED_RESIDUALS):
        stats, rows = byname[name]
        expected = list(EXPECTED_RESIDUALS[name])
        seq_expected = {e for e in expected if e[0] == 'SEQ3'}
        unmatched, gone = [], [e for e in expected if e[0] != 'SEQ3']
        for r in rows:
            sig = None
            if r['cat'] in ('SUSPICIOUS', 'STRUCT', 'FORM'):
                sig = (r['cat'], r['t'].cls.name if r['t'] is not None and r['t'].cls is not None else None, r['first'])
                hit = next((e for e in gone if e == sig), None)
                if hit is not None:
                    gone.remove(hit)
                else:
                    unmatched.append(sig)
            elif r['cat'] == 'SEQ3' and 'UNANCHORED' in r['note']:
                sig = ('SEQ3', r['t'].cls.name if r['t'] is not None and r['t'].cls is not None else None, None)
                if sig not in seq_expected:
                    unmatched.append(sig)
        if unmatched:
            fail('%s catches %s beyond the known residuals: a tool false positive, or a fresh '
                 'or changed residual -- ground-truth it (nvdisasm both images) and update '
                 'EXPECTED_RESIDUALS' % (name, unmatched))
        if gone:
            fail('%s no longer shows %s -- the residual is fixed or the comparison changed; '
                 'update EXPECTED_RESIDUALS' % (name, gone))
        print('%s: %s' % (name, ' '.join('%s=%d' % (c, stats[c]) for c in CATS if stats[c])))
        for r in rows:
            if r['cat'] in ('SUSPICIOUS', 'STRUCT', 'FORM'):
                print('   #%d %s t %s / n %s -- %s' % (r['ti'], r['cat'], w(r['t'], 't'), w(r['n'], 'n'), r['fields']))
    print('difftab61 selftest PASS')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('translated', nargs='?')
    p.add_argument('native', nargs='?')
    p.add_argument('--kernel', action='append')
    p.add_argument('--anchor', action='append', help='a native anchor cubin or a directory of them')
    p.add_argument('--out', help='write <kernel>.md, <kernel>.tsv and summary.md/.tsv here')
    p.add_argument('--selftest', action='store_true')
    args = p.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.translated or not args.native:
        p.error('a translated cubin and a native cubin are required (or --selftest)')
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    anchors = args.anchor or []
    paths = []
    for a in anchors:
        if os.path.isdir(a):
            paths += sorted(os.path.join(a, f) for f in os.listdir(a) if f.endswith('.cubin'))
        else:
            paths.append(a)
    run(args.translated, args.native, args.kernel, paths or default_anchors(args.native), args.out)


if __name__ == '__main__':
    main()
