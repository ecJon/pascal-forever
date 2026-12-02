#!/usr/bin/env python3
"""Offline sm_61 compiler oracle for Pascal (GP104) SASS translation development.

Wraps `vf-lift` + CUDA 12.9.2 `ptxas -arch=sm_61` + `nvdisasm` + the repository's Maxwell
description decoder (`reference/md.py`, `reference/control61.py`, `reference/difftab61.py`)
to give ground-truth sm_61 encodings, modifiers, and scheduling instead of manual bit-guessing.

Modes:
  cubin   Lift an sm_75 cubin with `vf-lift`, compile the lifted PTX with `ptxas -arch=sm_61`,
          dump raw 64-bit instruction + control words alongside `nvdisasm` and decoded Maxwell
          classes/fields, and optionally diff `vf-translate adapt` (`VF_DEVICE_SM=61`) against
          the oracle cubin via `reference/difftab61.py`.

  snippet Wrap a minimal PTX snippet in an anti-DCE `.entry` kernel (or pass `--raw` for a full
          PTX module), compile with `ptxas -arch=sm_61`, and dump the emitted `.text.*` blocks,
          64-bit control words + 21-bit control groups, 64-bit instruction words, `nvdisasm`
          lines, and decoded Maxwell classes/fields.

Nothing of NVIDIA's is stored by this script; all generated cubins/PTX go to `--out` or a
temporary directory.
"""
import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, '..', '..'))
REF_DIR = os.path.join(REPO_ROOT, 'reference')
if REF_DIR not in sys.path:
    sys.path.insert(0, REF_DIR)

import elf as E  # noqa: E402


# ---- optional Maxwell MD decoder -----------------------------------------------------------------

def _load_maxwell_decoder():
    """Load (MD, Decoder, steps_of) from reference/ if the denvdis data is present, else None."""
    try:
        import md as M
        import remap
        sm57_path = os.path.join(M.DATA, 'sm57_1.txt')
        if not os.path.exists(sm57_path):
            return None
        md = M.load(57, maxwell=True)
        dec = M.Decoder(md)
        cache = {}

        def steps_of(cls):
            if cls.name not in cache:
                out = []
                for key, (fs, kind, _op) in remap.steps(md, dec, cls).items():
                    bits = sorted(b for f in fs for b in f.bits)
                    if bits:
                        out.append((key, bits[0], bits[-1], kind))
                out.sort(key=lambda t: (t[1], t[0]))
                cache[cls.name] = out
            return cache[cls.name]

        return md, dec, steps_of
    except Exception:
        return None


_DECODER = None
_DECODER_LOADED = False


def get_decoder():
    global _DECODER, _DECODER_LOADED
    if not _DECODER_LOADED:
        _DECODER = _load_maxwell_decoder()
        _DECODER_LOADED = True
    return _DECODER


# ---- tool discovery ------------------------------------------------------------------------------

def default_ptxas():
    return os.environ.get('VF_PTXAS') or os.path.join(
        REPO_ROOT, 'toolkits', 'cuda-12.9.2', 'bin', 'ptxas'
    )


def default_nvdisasm():
    return os.environ.get('VF_NVDISASM') or os.path.join(
        REPO_ROOT, 'toolkits', 'cuda-12.9.2', 'bin', 'nvdisasm'
    )


def default_vf_lift():
    if os.environ.get('VF_LIFT'):
        return os.environ['VF_LIFT']
    candidates = [
        '/tmp/vf-lift-oracle-target/release/vf-lift',
        os.path.join(REPO_ROOT, 'dist', 'bin', 'vf-lift'),
        shutil.which('vf-lift') or '',
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return candidates[0]


def default_vf_translate():
    env_bin = os.environ.get('VF_TRANSLATE_BIN')
    if env_bin:
        return env_bin
    # Legacy env fallback: ignore layer-mode values like "sass"/"0"/"first"/"force".
    env_val = os.environ.get('VF_TRANSLATE', '')
    if env_val and (os.path.sep in env_val or os.path.isfile(env_val)):
        return env_val
    return os.path.join(REPO_ROOT, 'dist', 'bin', 'vf-translate')


def require_exe(path, label):
    if not path or not os.path.isfile(path) or not os.access(path, os.X_OK):
        sys.exit(f'error: {label} not found or not executable: {path}')


# ---- sm_61 binary & nvdisasm parsing -------------------------------------------------------------

def parse_ctrl_group(ctrl, k):
    """Decode the k-th 21-bit Maxwell/Pascal control group (k in 0..2)."""
    g = (ctrl >> (21 * k)) & ((1 << 21) - 1)
    return {
        'u': g & 31,
        'write_sb': (g >> 5) & 7,
        'read_sb': (g >> 8) & 7,
        'wait': (g >> 11) & 63,
        'reuse': (g >> 17) & 7,
        'coupled': (g >> 20) & 1,
    }


def parse_nvdisasm(cubin_path, nvdisasm_path):
    """Run `nvdisasm -c -hex` and return {'.text.NAME': {addr: (text, enc_or_None)}} plus raw text."""
    proc = subprocess.run(
        [nvdisasm_path, '-c', '-hex', cubin_path],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.exit(f'error: nvdisasm failed ({proc.returncode}):\n{proc.stderr}')
    out, cur, pending = {}, None, None
    for line in proc.stdout.splitlines():
        head = re.match(r'\s*(\.text\.[^\s:]+):\s*$', line)
        if head:
            cur = head.group(1)
            out[cur] = {}
            pending = None
            continue
        m = re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s*(.*)$', line)
        if m and cur is not None:
            addr = int(m.group(1), 16)
            rest = m.group(2)
            semi = rest.rfind(';')
            if semi == -1:
                out[cur][addr] = (rest.strip().rstrip('}').strip(), None)
                pending = (cur, addr)
                continue
            tail = rest[semi + 1:].strip()
            me = re.fullmatch(r'/\* (0x[0-9a-fA-F]+) \*/', tail)
            enc = int(me.group(1), 16) if me else None
            body = rest[:semi].strip()
            if body.endswith('}'):
                body = body[:-1].strip()
            out[cur][addr] = (body, enc)
            pending = None
            continue
        me = re.fullmatch(r'\s*/\* (0x[0-9a-fA-F]+) \*/\s*', line)
        if me and pending is not None:
            c, a = pending
            body, _ = out[c][a]
            out[c][a] = (body, int(me.group(1), 16))
            pending = None
    return out, proc.stdout


def decode_sm61_word(word):
    """Return (classes, [(name, lo, hi, value, kind), ...]) for a 64-bit sm_61 instruction word."""
    decoder = get_decoder()
    if decoder is None:
        return None, []
    _md, dec, steps_of = decoder
    classes = [c for c in dec.decode(word) if dec.unused_clear(c, word)]
    if not classes:
        return [], []
    cls = classes[0]
    fields = []
    for key, lo, hi, kind in steps_of(cls):
        val = (word >> lo) & ((1 << (hi - lo + 1)) - 1)
        fields.append((key, lo, hi, val, kind))
    return classes, fields


def dump_sm61_cubin(cubin_path, nvdisasm_path, kernels=None, show_fields=True, show_nops=False):
    """Print block/slot control words, 64-bit encodings, nvdisasm text, and Maxwell fields."""
    with open(cubin_path, 'rb') as f:
        image = E.Elf(f.read())
    dis_map, _raw = parse_nvdisasm(cubin_path, nvdisasm_path)
    text_secs = [s for s in image.sections if s.name.startswith('.text.')]
    if kernels:
        wanted = set(kernels)
        text_secs = [s for s in text_secs if s.name[len('.text.'):] in wanted]
        found = {s.name[len('.text.'):] for s in text_secs}
        missing = [k for k in kernels if k not in found]
        if missing:
            print(f'warning: kernels not found in {cubin_path}: {", ".join(missing)}', file=sys.stderr)

    for sec in text_secs:
        kname = sec.name[len('.text.'):]
        data = sec.data
        print(f'=== {sec.name} ({len(data)} bytes, {len(data) // 32} blocks) ===')
        if len(data) % 32 != 0:
            print(f'  warning: section size {len(data)} is not a multiple of 32 bytes (not sm_61 blocks?)')
            continue
        sec_dis = dis_map.get(sec.name, {})
        for off in range(0, len(data), 32):
            ctrl, w0, w1, w2 = struct.unpack_from('<4Q', data, off)
            slots = (w0, w1, w2)
            # Skip trailing all-NOP padding blocks (u==0 on all slots) unless requested.
            if not show_nops and all(
                w == 0 or (
                    sec_dis.get(off + 8 * (k + 1), ('', None))[0] == 'NOP'
                    and parse_ctrl_group(ctrl, k)['u'] == 0
                )
                for k, w in enumerate(slots)
            ):
                continue
            print(f'  block +0x{off:04x}  ctrl=0x{ctrl:016x}')
            for k, word in enumerate(slots):
                addr = off + 8 * (k + 1)
                g = parse_ctrl_group(ctrl, k)
                dis_txt, _enc = sec_dis.get(addr, ('<no nvdisasm line>', None))
                if not show_nops and word == 0:
                    continue
                ctrl_str = (
                    f'u={g["u"]:2d} w={g["write_sb"]} r={g["read_sb"]} '
                    f'wt=0x{g["wait"]:02x} ru={g["reuse"]} c={g["coupled"]}'
                )
                print(f'    +0x{addr:04x}  0x{word:016x}  [{ctrl_str}]  {dis_txt}')
                if show_fields:
                    classes, fields = decode_sm61_word(word)
                    if classes is None:
                        continue
                    if not classes:
                        print('             decode: <NO CLASS>')
                    else:
                        cls_tag = classes[0].name
                        if len(classes) > 1:
                            cls_tag += f' (AMBIG: {", ".join(c.name for c in classes)})'
                        fstr = ' '.join(
                            f'{name}[{lo}..{hi}]=0x{val:x}' for name, lo, hi, val, _kind in fields
                        )
                        print(f'             class={cls_tag}  {fstr}')


def dump_raw_nvdisasm(cubin_path, nvdisasm_path, kernels=None):
    """Print raw nvdisasm -c -hex filtered by kernel names (works for any SM, e.g. sm_75)."""
    proc = subprocess.run(
        [nvdisasm_path, '-c', '-hex', cubin_path],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.exit(f'error: nvdisasm failed ({proc.returncode}):\n{proc.stderr}')
    if not kernels:
        print(proc.stdout)
        return
    wanted = {f'.text.{k}' for k in kernels}
    printing = False
    for line in proc.stdout.splitlines():
        head = re.match(r'\s*(\.text\.[^\s:]+):\s*$', line)
        if head:
            printing = head.group(1) in wanted
        elif re.match(r'\s*\.section\b', line):
            printing = False
        if printing:
            print(line)


def extract_ptx_entries(ptx_text, kernels):
    """Extract only the requested `.entry NAME` bodies from PTX text, or return all if empty."""
    if not kernels:
        return ptx_text
    wanted = set(kernels)
    lines = ptx_text.splitlines()
    out = []
    i = 0
    while i < len(lines):
        m = re.match(r'^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z0-9_.$]+)\b', lines[i])
        if m and m.group(1) in wanted:
            depth = 0
            started = False
            while i < len(lines):
                line = lines[i]
                out.append(line)
                depth += line.count('{') - line.count('}')
                if '{' in line:
                    started = True
                i += 1
                if started and depth <= 0:
                    out.append('')
                    break
            continue
        i += 1
    return '\n'.join(out)


# ---- subcommand: cubin ---------------------------------------------------------------------------

def cmd_cubin(args):
    ptxas = args.ptxas or default_ptxas()
    nvdisasm = args.nvdisasm or default_nvdisasm()
    vf_lift = args.vf_lift or default_vf_lift()
    vf_translate = args.vf_translate or default_vf_translate()
    require_exe(vf_lift, 'vf-lift')
    require_exe(ptxas, 'ptxas')
    require_exe(nvdisasm, 'nvdisasm')
    if not os.path.isfile(args.cubin):
        sys.exit(f'error: input cubin not found: {args.cubin}')

    tmp_ctx = None
    if args.out:
        out_dir = args.out
        os.makedirs(out_dir, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix='sm61-oracle-cubin-')
        out_dir = tmp_ctx.name

    try:
        base = os.path.splitext(os.path.basename(args.cubin))[0]
        lifted_ptx = os.path.join(out_dir, f'{base}.lifted.ptx')
        oracle_cubin = os.path.join(out_dir, f'{base}.oracle.sm61.cubin')

        lift_cmd = [vf_lift, args.cubin, '-o', lifted_ptx, '--report']
        res = subprocess.run(lift_cmd, capture_output=True, text=True)
        if res.stdout.strip():
            print('[vf-lift]')
            print(res.stdout.strip())
        if res.returncode != 0:
            sys.exit(f'error: vf-lift failed ({res.returncode}):\n{res.stderr}')

        ptxas_cmd = [ptxas, f'-arch={args.arch}']
        if args.ptxas_opt is not None:
            ptxas_cmd.append(f'-O{args.ptxas_opt}')
        ptxas_cmd += [lifted_ptx, '-o', oracle_cubin]
        res = subprocess.run(ptxas_cmd, capture_output=True, text=True)
        if res.stderr.strip():
            print('[ptxas]', file=sys.stderr)
            print(res.stderr.strip(), file=sys.stderr)
        if res.returncode != 0:
            sys.exit(f'error: ptxas failed ({res.returncode})')

        if args.show_src:
            print('\n================ SOURCE sm_75 DISASSEMBLY ================')
            dump_raw_nvdisasm(args.cubin, nvdisasm, args.kernel)

        if args.show_ptx:
            print('\n================ LIFTED PTX ================')
            with open(lifted_ptx, 'r') as f:
                print(extract_ptx_entries(f.read(), args.kernel))

        print(f'\n================ ORACLE {args.arch} ({oracle_cubin}) ================')
        if args.arch == 'sm_61':
            dump_sm61_cubin(
                oracle_cubin,
                nvdisasm,
                kernels=args.kernel,
                show_fields=not args.no_fields,
                show_nops=args.show_nops,
            )
        else:
            dump_raw_nvdisasm(oracle_cubin, nvdisasm, args.kernel)

        if args.difftab or args.show_translated:
            require_exe(vf_translate, 'vf-translate')
            trans_cubin = os.path.join(out_dir, f'{base}.translated.sm61.cubin')
            env = dict(os.environ, VF_DEVICE_SM='61', VF_TRANSLATE='sass')
            res = subprocess.run(
                [vf_translate, 'adapt', args.cubin, trans_cubin],
                capture_output=True,
                text=True,
                env=env,
            )
            if res.returncode != 0:
                sys.exit(f'error: vf-translate adapt failed ({res.returncode}):\n{res.stdout}{res.stderr}')

            if args.show_translated:
                print(f'\n================ VF-TRANSLATE sm_61 ({trans_cubin}) ================')
                dump_sm61_cubin(
                    trans_cubin,
                    nvdisasm,
                    kernels=args.kernel,
                    show_fields=not args.no_fields,
                    show_nops=args.show_nops,
                )

            if args.difftab:
                difftab_script = os.path.join(REF_DIR, 'difftab61.py')
                difftab_out = os.path.join(out_dir, 'difftab')
                dt_cmd = [sys.executable, '-I', difftab_script, trans_cubin, oracle_cubin, '--out', difftab_out]
                for k in args.kernel or []:
                    dt_cmd += ['--kernel', k]
                print('\n================ DIFFTAB61 (vf-translate vs oracle) ================')
                dt_res = subprocess.run(dt_cmd, capture_output=True, text=True)
                if dt_res.stdout:
                    print(dt_res.stdout.rstrip())
                if dt_res.stderr:
                    print(dt_res.stderr.rstrip(), file=sys.stderr)
                if dt_res.returncode != 0:
                    sys.exit(f'error: difftab61.py failed ({dt_res.returncode})')
                print(f'difftab reports written to: {difftab_out}')
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# ---- subcommand: snippet -------------------------------------------------------------------------

DEFAULT_SNIPPET_TEMPLATE = """\
.version {ptx_version}
.target {arch}
.address_size 64

.visible .entry oracle_snippet(
    .param .u64 p_out,
    .param .u32 p_a0,
    .param .u32 p_a1,
    .param .u32 p_a2,
    .param .u32 p_a3,
    .param .u64 p_x0,
    .param .u64 p_x1,
    .param .f32 p_f0,
    .param .f32 p_f1,
    .param .f32 p_f2,
    .param .f64 p_d0,
    .param .f64 p_d1,
    .param .u32 p_b0,
    .param .u32 p_b1{extra_params}
)
{{
    .reg .u32 %r<32>;
    .reg .s32 %rs<16>;
    .reg .u64 %rd<16>;
    .reg .s64 %rds<8>;
    .reg .f32 %f<16>;
    .reg .f64 %fd<8>;
    .reg .b16 %h<16>;
    .reg .b32 %b<16>;
    .reg .b64 %bd<8>;
    .reg .pred %p<8>;
{extra_regs}
    ld.param.u64 %rd0, [p_out];
    ld.param.u32 %r0, [p_a0];
    ld.param.u32 %r1, [p_a1];
    ld.param.u32 %r2, [p_a2];
    ld.param.u32 %r3, [p_a3];
    mov.b32 %rs0, %r0;
    mov.b32 %rs1, %r1;
    mov.b32 %rs2, %r2;
    mov.b32 %rs3, %r3;
    ld.param.u64 %rd1, [p_x0];
    ld.param.u64 %rd2, [p_x1];
    mov.b64 %rds1, %rd1;
    mov.b64 %rds2, %rd2;
    ld.param.f32 %f0, [p_f0];
    ld.param.f32 %f1, [p_f1];
    ld.param.f32 %f2, [p_f2];
    ld.param.f64 %fd0, [p_d0];
    ld.param.f64 %fd1, [p_d1];
    ld.param.u32 %b0, [p_b0];
    ld.param.u32 %b1, [p_b1];

    // --- snippet body ---
{body}
    // --- anti-DCE stores ---
{stores}
    ret;
}}
"""


REG_INPUTS_TEMPLATE = """\
.version {ptx_version}
.target {arch}
.address_size 64

.visible .entry oracle_snippet(
    .param .u64 p_out,
    .param .u64 p_in{extra_params}
)
{{
    .reg .u32 %r<32>;
    .reg .s32 %rs<16>;
    .reg .u64 %rd<16>;
    .reg .s64 %rds<8>;
    .reg .f32 %f<16>;
    .reg .f64 %fd<8>;
    .reg .b16 %h<16>;
    .reg .b32 %b<16>;
    .reg .b64 %bd<8>;
    .reg .pred %p<8>;
{extra_regs}
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd15, [p_in];
    ld.global.u32 %r0, [%rd15+0];
    ld.global.u32 %r1, [%rd15+4];
    ld.global.u32 %r2, [%rd15+8];
    ld.global.u32 %r3, [%rd15+12];
    mov.b32 %rs0, %r0;
    mov.b32 %rs1, %r1;
    mov.b32 %rs2, %r2;
    mov.b32 %rs3, %r3;
    ld.global.u64 %rd1, [%rd15+16];
    ld.global.u64 %rd2, [%rd15+24];
    mov.b64 %rds1, %rd1;
    mov.b64 %rds2, %rd2;
    ld.global.f32 %f0, [%rd15+32];
    ld.global.f32 %f1, [%rd15+36];
    ld.global.f32 %f2, [%rd15+40];
    ld.global.f64 %fd0, [%rd15+48];
    ld.global.f64 %fd1, [%rd15+56];
    ld.global.u32 %b0, [%rd15+64];
    ld.global.u32 %b1, [%rd15+68];

    // --- snippet body ---
{body}
    // --- anti-DCE stores ---
{stores}
    ret;
}}
"""


def build_snippet_ptx(body, args):
    if args.raw:
        return body
    stores = []
    if args.store:
        spec_list = args.store
    elif 'st.global' in body:
        spec_list = []
    else:
        spec_list = ['u32:%r10']

    for idx, spec in enumerate(spec_list):
        if spec.lower() == 'none':
            continue
        if ':' not in spec:
            sys.exit(f'error: --store must be TYPE:REG (e.g. u32:%r10), got: {spec}')
        ty, reg = spec.split(':', 1)
        off = idx * 8
        addr = '%rd0' if off == 0 else f'%rd0+{off}'
        stores.append(f'    st.global.{ty} [{addr}], {reg};')

    extra_params = ''
    if args.params:
        extra_params = ',\n    ' + args.params.strip().lstrip(',')
    extra_regs = ''
    if args.regs:
        extra_regs = '\n'.join('    ' + line for line in args.regs.splitlines()) + '\n'
    indented_body = '\n'.join('    ' + line for line in body.splitlines())
    tmpl = REG_INPUTS_TEMPLATE if args.reg_inputs else DEFAULT_SNIPPET_TEMPLATE
    return tmpl.format(
        ptx_version=args.ptx_version,
        arch=args.arch,
        extra_params=extra_params,
        extra_regs=extra_regs,
        body=indented_body,
        stores='\n'.join(stores),
    )


def cmd_snippet(args):
    ptxas = args.ptxas or default_ptxas()
    nvdisasm = args.nvdisasm or default_nvdisasm()
    require_exe(ptxas, 'ptxas')
    require_exe(nvdisasm, 'nvdisasm')

    if args.file:
        if args.file == '-':
            body = sys.stdin.read()
        else:
            with open(args.file, 'r') as f:
                body = f.read()
    elif args.ptx is not None:
        body = args.ptx
    else:
        sys.exit('error: snippet mode requires --ptx "..." or --file PATH')

    ptx_text = build_snippet_ptx(body, args)

    tmp_ctx = None
    if args.out:
        out_dir = args.out
        os.makedirs(out_dir, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix='sm61-oracle-snippet-')
        out_dir = tmp_ctx.name

    try:
        ptx_path = os.path.join(out_dir, 'snippet.ptx')
        cubin_path = os.path.join(out_dir, f'snippet.{args.arch}.cubin')
        with open(ptx_path, 'w') as f:
            f.write(ptx_text)

        if args.show_ptx:
            print('================ GENERATED PTX ================')
            print(ptx_text.rstrip())

        ptxas_cmd = [ptxas, f'-arch={args.arch}']
        if args.ptxas_opt is not None:
            ptxas_cmd.append(f'-O{args.ptxas_opt}')
        ptxas_cmd += [ptx_path, '-o', cubin_path]
        res = subprocess.run(ptxas_cmd, capture_output=True, text=True)
        if res.stderr.strip():
            print('[ptxas]', file=sys.stderr)
            print(res.stderr.strip(), file=sys.stderr)
        if res.returncode != 0:
            if not args.show_ptx:
                print('--- failed PTX ---', file=sys.stderr)
                print(ptx_text, file=sys.stderr)
            sys.exit(f'error: ptxas failed ({res.returncode})')

        print(f'================ ORACLE SNIPPET ({args.arch}) ================')
        if args.arch == 'sm_61':
            dump_sm61_cubin(
                cubin_path,
                nvdisasm,
                show_fields=not args.no_fields,
                show_nops=args.show_nops,
            )
        else:
            dump_raw_nvdisasm(cubin_path, nvdisasm)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# ---- CLI -----------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest='mode', required=True)

    # cubin mode
    pc = sub.add_parser('cubin', help='lift an sm_75 cubin via vf-lift and compile with ptxas -arch=sm_61')
    pc.add_argument('cubin', help='input sm_75 cubin path')
    pc.add_argument('--kernel', action='append', help='filter to named kernel(s) (repeatable)')
    pc.add_argument('--out', help='directory to save lifted PTX, oracle cubin, and optional difftab')
    pc.add_argument('--difftab', action='store_true', help='run difftab61.py comparing vf-translate adapt vs oracle')
    pc.add_argument('--show-src', action='store_true', help='also print source sm_75 nvdisasm')
    pc.add_argument('--show-ptx', action='store_true', help='also print lifted PTX')
    pc.add_argument('--show-translated', action='store_true', help='also dump vf-translate adapt sm_61 cubin')
    pc.add_argument('--no-fields', action='store_true', help='omit decoded Maxwell class/field lines')
    pc.add_argument('--show-nops', action='store_true', help='include trailing all-NOP padding blocks')
    pc.add_argument('--arch', default='sm_61', help='target ptxas arch (default: sm_61)')
    pc.add_argument('--ptxas-opt', type=int, default=None, help='optional ptxas -O level (0..3)')
    pc.add_argument('--vf-lift', help='path to vf-lift binary')
    pc.add_argument('--vf-translate', help='path to vf-translate binary')
    pc.add_argument('--ptxas', help='path to ptxas binary')
    pc.add_argument('--nvdisasm', help='path to nvdisasm binary')
    pc.set_defaults(func=cmd_cubin)

    # snippet mode
    ps = sub.add_parser('snippet', help='compile a minimal PTX snippet with ptxas -arch=sm_61 and inspect words')
    ps.add_argument('--ptx', help='inline PTX instructions (wrapped in anti-DCE kernel unless --raw)')
    ps.add_argument('--file', help='PTX snippet file path, or - for stdin')
    ps.add_argument(
        '--store',
        action='append',
        help='anti-DCE global store TYPE:REG (repeatable; default u32:%%r10 unless snippet has st.global)',
    )
    ps.add_argument('--regs', help='extra .reg declarations inside wrapper')
    ps.add_argument('--params', help='extra .param declarations inside wrapper')
    ps.add_argument(
        '--reg-inputs',
        action='store_true',
        help='load inputs from global memory pointer p_in instead of .param so ptxas emits register forms',
    )
    ps.add_argument('--raw', action='store_true', help='treat input as complete PTX module without wrapping')
    ps.add_argument('--ptx-version', default='8.0', help='PTX .version directive (default: 8.0)')
    ps.add_argument('--arch', default='sm_61', help='target ptxas arch (default: sm_61)')
    ps.add_argument('--ptxas-opt', type=int, default=None, help='optional ptxas -O level (0..3)')
    ps.add_argument('--out', help='directory to save generated PTX and compiled cubin')
    ps.add_argument('--show-ptx', action='store_true', help='print generated wrapper PTX')
    ps.add_argument('--no-fields', action='store_true', help='omit decoded Maxwell class/field lines')
    ps.add_argument('--show-nops', action='store_true', help='include trailing all-NOP padding blocks')
    ps.add_argument('--ptxas', help='path to ptxas binary')
    ps.add_argument('--nvdisasm', help='path to nvdisasm binary')
    ps.set_defaults(func=cmd_snippet)

    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
