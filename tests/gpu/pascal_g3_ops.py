#!/usr/bin/env python3
"""The operations of gate G3 (docs/pascal-plan.md section 1): what a CUDA 13 PyTorch wheel
computes on the GPU against what the same wheel computes on the CPU, on the machine of the
GTX 1070, through the layer.

    pascal_g3_ops.py --self-check          every case with the CPU on both sides (no GPU, no
                                           layer needed; any torch does, a CPU-only one too)
    pascal_g3_ops.py GROUP...              the cases of the named groups through the layer (run
                                           by tests/gpu/pascal_g3_torch.sh, which sets the
                                           paths, one group to a supervisor of its own)
    pascal_g3_ops.py --groups              list the group names

Status 2026-11-30: skeleton written before the wheel was on the machine (docs/pascal-g3-wheel-
notes.md has the inventory of the wheel). The case set is the G3 plan's list (matmul, conv,
transpose and layouts, softmax, a small model's forward); it is small on purpose: the executor
of G3 widens it from the measured refusals, as tests/gpu/torch-ops.py was widened on the V100.
Each case runs in a worker process of its own (one case, one process): a kernel that faults the
context cannot hurt the next case. A case ends as

    ok        the GPU's result is the CPU's (integers and booleans exactly; floats within a
              tolerance by dtype: f32 rtol 2e-4 atol 2e-5, f16 2e-2/2e-2, f64 1e-9/1e-11 —
              the rules of tests/gpu/torch-ops.py)
    DIFFERENT another result
    refused   the kernel it needs is not given to the program (error 218, a NULL handle, or
              "invalid device function": the layer refused it at its lookup)
    error     PyTorch raised something else on the GPU
    CRASH     the case faulted the GPU or ended the process; the next case gets a new process
    skipped   the CPU cannot do the case either, so there is nothing to compare with

The exit status is 1 when a case is DIFFERENT or CRASH or the run itself went wrong, 3 when
nothing could be run (torch is not importable, or the GPU is not visible; --self-check says so
in its own line too), 2 when no worker said anything.
"""
import os
import select
import signal
import subprocess
import sys

VERDICTS = ('ok', 'DIFFERENT', 'refused', 'error', 'CRASH', 'skipped')


def build():
    """The cases of G3: (name, function of the device that returns a tensor or several, inputs).
    The name carries the group first, up to the first dot: what --group selects on. Every
    function computes the same thing whatever device it is given, from the same inputs: on the
    CPU for the reference, then on the GPU for the comparison. Inputs are CPU tensors; the
    runner moves them to the GPU (a case with inputs == (None,) makes its own on the device,
    and then the two sides are two draws of the same generator, not the same numbers: only for
    checks whose point is a distribution — none here yet)."""
    import torch
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(20261130)
    cases = []

    def case(name, fn, *inputs):
        cases.append((name, fn, inputs))

    def rnd(dtype, *shape):
        if dtype.is_floating_point:
            return torch.randn(*shape, generator=g, dtype=torch.float64).to(dtype)
        lo, hi = (0, 100) if dtype == torch.uint8 else (-100, 100)
        return torch.randint(lo, hi, shape, generator=g).to(dtype)

    # ---- matrix products (torch's own kernels, and the library's: on this branch cuBLAS goes
    # to its CUDA 12.9 build through the forwarding library, the rest is translated) ------------
    a32, b32 = rnd(torch.float32, 64, 96), rnd(torch.float32, 96, 48)
    case('matmul.mm.f32', lambda x, y: x @ y, a32, b32)
    case('matmul.mm.f64', lambda x, y: x @ y, rnd(torch.float64, 48, 56), rnd(torch.float64, 56, 40))
    case('matmul.mm.f16', lambda x, y: x @ y, rnd(torch.float16, 64, 96), rnd(torch.float16, 96, 48))
    # The transposed operands: the layouts that make cuBLAS (and the translated copies before it)
    # take their other paths.
    case('matmul.tb.f32', lambda x, y: x.t() @ y, a32, rnd(torch.float32, 64, 48))
    case('matmul.bt.f32', lambda x, y: x @ y.t(), a32, rnd(torch.float32, 48, 96))
    case('matmul.tt.f32', lambda x, y: x.t() @ y.t(), a32, rnd(torch.float32, 48, 64))
    case('matmul.bmm.f32', lambda x, y: torch.bmm(x, y),
         rnd(torch.float32, 3, 24, 32), rnd(torch.float32, 3, 32, 20))
    case('matmul.addmm.f32', lambda x, y, v: torch.addmm(v, x, y, beta=0.5, alpha=2.0),
         a32, b32, rnd(torch.float32, 64, 48))
    case('matmul.mv.f32', lambda x, v: x @ v, a32, rnd(torch.float32, 96))
    case('matmul.linear.f32', lambda x, y: F.linear(x, y, y[:1, :48]),
         rnd(torch.float32, 20, 96), rnd(torch.float32, 48, 96))
    case('matmul.einsum.f32', lambda x, y: torch.einsum('bij,bjk->bik', x, y),
         rnd(torch.float32, 2, 16, 24), rnd(torch.float32, 2, 24, 16))

    # ---- convolutions ---------------------------------------------------------------------------
    images = rnd(torch.float32, 2, 3, 16, 20)
    case('conv.conv2d.f32', lambda t, w: F.conv2d(t, w, padding=1), images, rnd(torch.float32, 6, 3, 3, 3))
    case('conv.conv2d.stride.f32', lambda t, w: F.conv2d(t, w, stride=2), images, rnd(torch.float32, 4, 3, 3, 3))
    case('conv.conv2d.bias.f32', lambda t, w, b: F.conv2d(t, w, b, padding=1),
         images, rnd(torch.float32, 6, 3, 3, 3), rnd(torch.float32, 6))
    case('conv.conv1d.f32', lambda t, w: F.conv1d(t, w, stride=2),
         rnd(torch.float32, 2, 3, 24), rnd(torch.float32, 4, 3, 5))
    case('conv.conv3d.f32', lambda t, w: F.conv3d(t, w, padding=1),
         rnd(torch.float32, 1, 2, 6, 8, 6), rnd(torch.float32, 3, 2, 3, 3, 3))
    case('conv.convT2d.f32', lambda t, w: F.conv_transpose2d(t, w, stride=2, padding=1),
         rnd(torch.float32, 1, 4, 7, 8), rnd(torch.float32, 4, 6, 3, 3))
    case('conv.maxpool.f32', lambda t: F.max_pool2d(t, 3, 2, 1), images)
    case('conv.avgpool.f32', lambda t: F.avg_pool2d(t, 2), images)
    case('conv.unfold.f32', lambda t: F.unfold(t, 3, padding=1), images)

    # ---- transposes and layouts (copies, not arithmetic: the memory-movement kernels) -----------
    x = rnd(torch.float32, 12, 40)
    case('layout.t.f32', lambda t: (t.t().contiguous(), t.transpose(0, 1).clone()), x)
    case('layout.permute.f32', lambda t: t.reshape(2, 6, 5, 8).permute(2, 0, 3, 1).contiguous(), x)
    case('layout.catstack.f32', lambda t, u: (torch.cat([t, u], 0), torch.cat([t, u], 1), torch.stack([t, u], 1)),
         x, rnd(torch.float32, 12, 40))
    case('layout.strided.f32', lambda t: (t[::2, 1::5].contiguous(), t[3:, :17].clone(), t.expand(5, 12, 40)[2].contiguous()), x)
    case('layout.fliproll.f32', lambda t: (t.flip(0), t.flip(1), t.roll(3, 1), t.roll((-1, 2), (0, 1))), x)
    case('layout.split.f32', lambda t: torch.chunk(t, 5, 1), x)
    case('layout.narrow.f32', lambda t: t.narrow(1, 7, 23).clone(), x)
    case('layout.repeat.f32', lambda t: (t.repeat(2, 3), t.repeat_interleave(2, 0)), x)
    case('layout.to.f32f16', lambda t: (t.to(torch.float16), t.to(torch.float16).to(torch.float32)), x)
    case('layout.copy.i64', lambda t: t.clone(), rnd(torch.int64, 30, 40))
    case('layout.cast.i64i32', lambda t: t.to(torch.int32), rnd(torch.int64, 30, 40))

    # ---- softmax and the normalizations ----------------------------------------------------------
    rows = rnd(torch.float32, 64, 128)
    case('softmax.f32', lambda t: (t.softmax(1), t.softmax(0), t.softmax(-1)), rows)
    case('softmax.long.f32', lambda t: (t.softmax(1), t.log_softmax(1)), rnd(torch.float32, 32, 3000))
    case('softmax.log.f32', lambda t: t.log_softmax(0), rows)
    case('softmax.f16', lambda t: t.softmax(1), rnd(torch.float16, 64, 128))
    case('softmax.f64', lambda t: t.softmax(1), rnd(torch.float64, 64, 128))
    case('softmax.masked.f32', lambda t, m: t.masked_fill(m, float('-inf')).softmax(1), rows,
         torch.rand(64, 128, generator=g) < 0.2)
    case('softmax.layernorm.f32', lambda t: F.layer_norm(t, (128,)), rows)
    case('softmax.batchnorm.f32', lambda t: F.batch_norm(t, t.mean((0, 2)), t.var((0, 2)) + 1, training=False),
         rnd(torch.float32, 4, 8, 128))
    case('softmax.crossentropy.f32', lambda t, y: F.cross_entropy(t, y), rnd(torch.float32, 32, 64),
         torch.randint(0, 64, (32,), generator=g))

    # ---- a small model's forward -----------------------------------------------------------------
    # A convolutional front and a linear head, one block with attention whose softmax is ordinary
    # (told 7.5, PyTorch takes the math backend of scaled_dot_product_attention, not a fused
    # kernel), and the integer paths of a model's ends (argmax and topk give indices: compared
    # exactly). The weights are made once, in the inputs, from the generator: both sides see the
    # same numbers (had the case made them itself, each call would draw again).
    def cnn(t, w1, b1, w2):
        h = F.max_pool2d(F.conv2d(t, w1, b1, padding=1).relu(), 2)
        return F.linear(h.flatten(1), w2)

    case('model.cnn.f32', cnn,
         rnd(torch.float32, 2, 3, 12, 16), rnd(torch.float32, 8, 3, 3, 3),
         rnd(torch.float32, 8), rnd(torch.float32, 48, 384))
    def block(seq, wq, wk, wv, wo, ln_w):
        d = seq.shape[-1]
        heads = 4
        q, k, v = (seq @ w for w in (wq, wk, wv))
        q, k, v = (t.view(2, 10, heads, d // heads).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(2, 10, d)
        return F.layer_norm(seq + a @ wo, (d,), ln_w)

    case('model.attention_block.f32', block,
         rnd(torch.float32, 2, 10, 32), rnd(torch.float32, 32, 32), rnd(torch.float32, 32, 32),
         rnd(torch.float32, 32, 32), rnd(torch.float32, 32, 32), rnd(torch.float32, 32))
    def classify(ids, table, w):
        logits = F.embedding(ids, table).mean(1) @ w.t()
        return logits.argmax(1), logits.topk(3, 1).indices

    case('model.classify.indices', classify,
         torch.randint(0, 50, (6, 9), generator=g), rnd(torch.float32, 50, 16),
         rnd(torch.float32, 7, 16))
    return cases


def on_cpu(result):
    return [on_cpu(t) for t in result] if isinstance(result, (tuple, list)) else result.cpu()


def several(result):
    return isinstance(result, (tuple, list)) or hasattr(result, '_fields')


def shapes(a, b):
    """How the results a (the CPU's) and b (the GPU's) differ in how they are made; None when
    alike. Before any arithmetic, which would broadcast, or zip, which stops at the shorter."""
    import torch
    if several(a) or several(b):
        if not (several(a) and several(b)):
            return 'a result of %d on one side, %d on the other' % (len(a) if several(a) else 1, len(b) if several(b) else 1)
        if len(a) != len(b):
            return 'another number of results: %d and %d' % (len(a), len(b))
        return None
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return 'a %s on one side, a %s on the other' % (type(a).__name__, type(b).__name__)
    return None


def same(a, b, name):
    """None when the two results agree, else how they differ. Integers and booleans and the
    indices of argmax and topk exactly; floats within a tolerance by dtype (the rules of
    tests/gpu/torch-ops.py)."""
    import torch
    different = shapes(a, b)
    if different:
        return different
    if several(a):
        return next((d for d in (same(x, y, name) for x, y in zip(a, b)) if d), None)
    if a.shape != b.shape or a.dtype != b.dtype:
        return 'shape or type: %s %s against %s %s' % (tuple(a.shape), a.dtype, tuple(b.shape), b.dtype)
    if not (a.dtype.is_floating_point or a.dtype.is_complex):
        wrong = (a != b).sum().item()
        return '%d of %d elements' % (wrong, a.numel()) if wrong else None
    rtol, atol = {torch.float16: (2e-2, 2e-2), torch.float32: (2e-4, 2e-5)}.get(a.dtype, (1e-9, 1e-11))
    a64, b64 = a.double(), b.double()
    close = torch.isclose(a64, b64, rtol=rtol, atol=atol, equal_nan=True)
    if close.all():
        return None
    worst = ((a64 - b64).abs() / (a64.abs() + atol))[~close].nan_to_num(float('inf')).max().item()
    return '%d of %d elements, the worst off by %.3g of its value' % ((~close).sum().item(), a.numel(), worst)


def comparison_checks():
    """What same() must refuse and take, on tensors of the CPU: a check never seen to fail has
    not been shown to check."""
    import torch
    one, rows = torch.ones(3), torch.ones(2, 3)
    wrong = []
    for what, difference, ok in [
        ('results that are alike', same((one, rows), [one, rows], 'x'), True),
        ('a tuple against a tensor of as many rows', same((one, one), rows, 'x'), False),
        ('a tensor against a tuple', same(rows, (one, one), 'x'), False),
        ('one result fewer', same((one, one), [one], 'x'), False),
        ('a row where there are rows', same(rows, one, 'x'), False),
        ('float64 against float32', same(one, one.double(), 'x'), False),
        ('an integer that differs', same(torch.tensor([1, 2]), torch.tensor([1, 3]), 'x'), False),
        ('floats within the tolerance', same(torch.ones(4), torch.ones(4) + 1e-7, 'x'), True),
        ('floats outside it', same(torch.ones(4), torch.ones(4) + 1e-3, 'x'), False),
    ]:
        if (difference is None) != ok:
            wrong.append('%s: %r' % (what, difference))
    return wrong


def self_check():
    """The dummy path: every case with the CPU on both sides. It needs no GPU, no layer, and no
    CUDA in the wheel: it shows the case set computes and the comparison takes what it must.
    What it does not show is anything about the GPU path."""
    try:
        import torch  # noqa: F401
    except ImportError as e:
        print('SKIP  self-check: torch is not importable (%s)' % e)
        return 3
    wrong = comparison_checks()
    for line in wrong:
        print('WRONG  the comparison: ' + line)
    selected = cases_of([])
    bad = 0
    for name, fn, inputs in selected:
        try:
            expected = fn('cpu') if inputs == (None,) else fn(*inputs)
            again = fn('cpu') if inputs == (None,) else fn(*inputs)
        except Exception as e:
            print('SKIPPED  %-28s the CPU did not do it: %s' % (name, str(e).split('\n')[0][:150]))
            continue
        # (Two runs of the same case on the CPU: the case set's own repeatability, what the
        # native route of pascal_g1.sh checks with its second run.)
        difference = same(expected, again, name)
        if difference:
            print('WRONG    %-28s not even with itself: %s' % (name, difference))
            bad += 1
    if bad or wrong:
        print('FAIL  self-check: %d cases do not agree with themselves, %d checks of the comparison' % (bad, len(wrong)))
        return 1
    print('PASS  self-check: %d cases computed twice on the CPU and agreed; the GPU path is not touched by this' % len(selected))
    return 0


def groups_of(cases):
    seen = []
    for name, _, _ in cases:
        g = name.split('.')[0]
        if g not in seen:
            seen.append(g)
    return seen


def cases_of(groups):
    return [(name, fn, inputs) for name, fn, inputs in build()
            if not groups or any(name.split('.')[0] == g for g in groups)]


def worker(number, channel, groups):
    """One case in one process: the case `number`, on the channel `channel` its verdict."""
    import faulthandler
    import torch
    os.set_inheritable(channel, False)
    out = os.fdopen(channel, 'w', buffering=1)

    def say(*fields):
        out.write('\t'.join(str(f) for f in fields) + '\n')
    # (Where it was, on standard error, when it is stopped for taking too long.)
    faulthandler.register(signal.SIGUSR1)
    name, fn, inputs = cases_of(groups)[number]
    say('case', number, name, 'start')
    try:
        expected = fn('cpu') if inputs == (None,) else fn(*inputs)
    except Exception as e:
        say(number, name, 'skipped', str(e).split('\n')[0][:150])
        return 0
    try:
        got = fn('cuda') if inputs == (None,) else fn(*[t.cuda() for t in inputs])
        torch.cuda.synchronize()
        got = on_cpu(got)
        difference = same(expected, got, name)
        verdict, detail = (('DIFFERENT', difference) if difference else ('ok', ''))
    except Exception as e:
        verdict, detail = 'error', '%s: %s' % (type(e).__name__, str(e).split('\n')[0][:200])
        # A kernel refused at its lookup comes back as one of these two, and leaves the process
        # as it was. After a fault nothing works any more on the device.
        if 'PTX JIT compilation failed' in detail or 'invalid device function' in detail:
            verdict, detail = 'refused', ''
        try:
            (torch.zeros(4, device='cuda') + 1).cpu()
            torch.cuda.synchronize()
        except Exception:
            say(number, name, 'CRASH', detail)
            out.flush()
            os._exit(3)                 # (nothing after a fault: not even Python's own cleanup)
    say(number, name, verdict, detail)
    return 0


def lines(fd, wait):
    pending = b''
    while True:
        if not select.select([fd], [], [], wait)[0]:
            yield None
            return
        chunk = os.read(fd.fileno(), 65536)
        if not chunk:
            break
        pending += chunk
        *complete, pending = pending.split(b'\n')
        for line in complete:
            yield line.decode(errors='replace')
    if pending:
        yield pending.decode(errors='replace')


def stop(p):
    for sig, wait in ((signal.SIGUSR1, 1), (signal.SIGKILL, 60)):
        p.send_signal(sig)
        try:
            p.wait(wait)
            return True
        except subprocess.TimeoutExpired:
            pass
    return False


def run(groups):
    """The supervisor: one worker process per case, its verdict read from the channel, a case
    that does not end in its time stopped and counted as a CRASH. The shell runs one supervisor
    per group, each under its own timeout, with the layer's log beside it."""
    wait = int(os.environ.get('VF_CASE_WAIT', '300'))
    selected = cases_of(groups)
    if not selected:
        print('no case for group %s' % ' '.join(groups))
        return 2
    results, problems = {}, 0
    for number, (name, _, _) in enumerate(selected):
        rfd, wfd = os.pipe()
        os.set_inheritable(wfd, True)      # (the worker reads its verdicts back on this pipe)
        r, w = os.fdopen(rfd, 'rb', 0), os.fdopen(wfd, 'w', buffering=1)
        p = subprocess.Popen([sys.executable, __file__, '--worker', str(number), str(w.fileno())] + groups,
                             stdout=subprocess.DEVNULL, stderr=None, pass_fds=(w.fileno(),))
        # (The worker's standard error is the supervisor's, and the supervisor's is the log of
        # the group: what PyTorch warns, and what the layer's proxy says about the kernels of
        # the case, land in it. The verdicts travel on the channel alone.)
        w.close()
        ended = None
        for line in lines(r, wait):
            if line is None:
                break
            fields = line.split('\t')
            if fields and fields[0] == 'case':
                continue                    # the line that says the case started
            if len(fields) >= 3 and fields[2] in VERDICTS:
                ended = (fields[1], fields[2], fields[3] if len(fields) > 3 else '')
                break
        if ended is None:
            if not stop(p):
                problems += 1
            verdict, detail = 'CRASH', 'the case did not end in %d s and was stopped' % wait
        else:
            try:
                status = p.wait(wait)
            except subprocess.TimeoutExpired:
                stop(p)
                status = None
            if status != 0 and ended[1] != 'CRASH':
                problems += 1
            verdict, detail = ended[1], ended[2]
        print('%-9s %-32s %s' % (verdict, name, detail), flush=True)
        results[number] = (name, verdict, detail)
        r.close()
    count = {}
    for _, verdict, _ in results.values():
        count[verdict] = count.get(verdict, 0) + 1
    print('%d cases: %s' % (len(results), ', '.join('%d %s' % (n, v) for v, n in sorted(count.items(), key=lambda kv: -kv[1]))))
    return 1 if count.get('DIFFERENT') or count.get('CRASH') or problems else 0


def main():
    args = sys.argv[1:]
    if args[:1] == ['--worker']:
        return worker(int(args[1]), int(args[2]), args[3:])
    if args[:1] == ['--self-check']:
        return self_check()
    if args[:1] == ['--groups']:
        try:
            import torch  # noqa: F401
        except ImportError as e:
            print('SKIP  no group names: torch is not importable (%s)' % e, file=sys.stderr)
            return 3
        print(' '.join(groups_of(build())))
        return 0
    if args[:1] == ['--comparison']:
        wrong = comparison_checks()
        for line in wrong:
            print('WRONG  the comparison: ' + line)
        print('FAIL  the comparison' if wrong else 'PASS  the comparison')
        return 1 if wrong else 0
    groups = [a for a in args if not a.startswith('-')]
    try:
        import torch  # noqa: F401
    except ImportError as e:
        print('SKIP  nothing run: torch is not importable (%s)' % e)
        return 3
    try:
        torch.zeros(1, device='cuda')
    except Exception as e:
        print('SKIP  nothing run on the GPU: %s' % str(e).split('\n')[0][:150])
        return 3
    return run(groups)


if __name__ == '__main__':
    sys.exit(main())
