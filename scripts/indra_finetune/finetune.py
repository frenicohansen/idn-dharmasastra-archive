"""CTC fine-tuning of Indra tiny's recognizer (rec.onnx) rebuilt in PyTorch, with the int8 weights fake-quantised in the forward pass.

  finetune.py --onnx rec.onnx --shards a.npz b.npz --steps N --out DIR            train, write DIR/rec.onnx at the end and every --save steps
Input shards come from data_io (windows 96 px high, as indra_ocr crops them). Each sample's meta may carry "retain": true: for those the
output distribution is also tied to the original model's (KL), so lines the model reads well keep their readings.
"""
import argparse, json, math, random, sys, time, hashlib
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from indra_torch import IndraRec
from data_io import read_shard


def batches(samples, max_cols, max_lines, rng, ratio=1.25):
    """Endless batches of lines of similar width: a random anchor, then its width neighbours, within a column budget."""
    order = sorted(range(len(samples)), key=lambda i: samples[i]['img'].shape[1])
    pos = {i: k for k, i in enumerate(order)}
    while True:
        a = rng.randrange(len(order)); w0 = samples[order[a]]['img'].shape[1]
        lo = a
        while lo > 0 and samples[order[lo - 1]]['img'].shape[1] >= w0 / ratio and a - lo < max_lines: lo -= 1
        pool = [order[k] for k in range(lo, min(len(order), a + max_lines)) if samples[order[k]]['img'].shape[1] <= w0 * ratio]
        rng.shuffle(pool)
        take, wm = [], 0
        for i in pool:
            w = max(wm, samples[i]['img'].shape[1])
            if take and (len(take) + 1) * w > max_cols or len(take) >= max_lines: break
            take.append(i); wm = w
        yield take


def collate(samples, idx):
    W = max(samples[i]['img'].shape[1] for i in idx); W = max(32, (W + 7) // 8 * 8)
    x = np.zeros((len(idx), 1, 96, W), np.float32); w = np.zeros(len(idx), np.int64)
    for j, i in enumerate(idx):
        im = samples[i]['img']; x[j, 0, :, :im.shape[1]] = im / 255.0; w[j] = im.shape[1]
    tgt = torch.tensor([t for i in idx for t in samples[i]['ids']], dtype=torch.long)
    tl = torch.tensor([len(samples[i]['ids']) for i in idx], dtype=torch.long)
    return torch.from_numpy(x), torch.from_numpy(w), tgt, tl, torch.tensor([bool(samples[i]['meta'].get('retain')) for i in idx])


def ctc_loss(logits, lengths, tgt, tl):
    lp = F.log_softmax(logits, dim=-1).transpose(0, 1)
    return F.ctc_loss(lp, tgt, lengths.clamp(max=lp.shape[0]), tl, blank=0, reduction='sum', zero_infinity=True) / tl.sum().clamp(min=1)


def greedy(logits, lengths):
    ids = logits.argmax(-1)
    out = []
    for b in range(ids.shape[0]):
        s = ids[b, :int(lengths[b])].tolist(); prev = 0; r = []
        for t in s:
            if t != prev and t != 0: r.append(t)
            prev = t
        out.append(r)
    return out


def edit(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def insertions(hyp, ref):
    """Inserted symbols on one minimal edit path (symbols of hyp that match nothing in ref)."""
    n, m = len(hyp), len(ref); d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1): d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]))
    i, j, ins = n, m, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]): i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1: i -= 1; ins += 1
        else: j -= 1
    return ins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', required=True); ap.add_argument('--shards', nargs='+', required=True)
    ap.add_argument('--val', nargs='*', default=[]); ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=100); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=50); ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--max-cols', type=int, default=12000); ap.add_argument('--max-lines', type=int, default=32)
    ap.add_argument('--kl', type=float, default=0.0); ap.add_argument('--no-qat', action='store_true')
    ap.add_argument('--freeze-prefix', default='', help='comma list of parameter name prefixes to keep fixed')
    ap.add_argument('--save', type=int, default=0); ap.add_argument('--log', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--resume', default='', help='model weights (safetensors) of an earlier run; the optimizer starts fresh')
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = random.Random(a.seed)
    dev = torch.device(a.device); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    samples = [s for p in a.shards for s in read_shard(p)]
    val = [s for p in a.val for s in read_shard(p)]
    net = IndraRec(a.onnx).to(dev); net.qat = not a.no_qat; net.train()
    ref = None
    if a.kl > 0:
        ref = IndraRec(a.onnx).to(dev).eval()
        for p in ref.parameters(): p.requires_grad_(False)
    for n, p in net.params.items():
        if any(n.startswith(f) for f in a.freeze_prefix.split(',') if f): p.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
    sched = lambda s: min(1.0, (s + 1) / max(1, a.warmup)) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))) * 0.95 + 0.05)
    start = 0
    if a.resume:
        from safetensors.torch import load_file
        net.params.load_state_dict(load_file(a.resume))
    gen = batches(samples, a.max_cols, a.max_lines, rng)
    print(f'{len(samples)} train lines, {len(val)} val lines, {sum(p.numel() for p in params)} trainable parameters, qat={net.qat}', flush=True)

    def groups_of(m):
        """Validation groups of a sample: all, real/synthetic, english, edge (something cut at the line's edge), old (before 1973), numbers."""
        g = ['all', 'real' if m.get('source') == 'real' else 'synthetic']
        if m.get('kind') == 'english': g.append('english')
        if m.get('edge'): g.append('edge')
        if m.get('year', 3000) < 1973 and m.get('source') == 'real': g.append('old')
        if sum(c.isdigit() for c in m.get('text', '')) >= 4: g.append('numbers')
        return g

    def evaluate():
        """Greedy CER of the validation lines by group, and the inserted characters per 1,000 reference characters for english and edge lines."""
        net.eval(); acc = {}
        with torch.no_grad():
            for k in range(0, len(val), 16):
                idx = list(range(k, min(k + 16, len(val)))); x, w, tgt, tl, _ = collate(val, idx)
                _, lens, lg = net(x.to(dev), w.to(dev))
                for r, i in zip(greedy(lg.cpu(), lens.cpu()), idx):
                    e = edit(r, val[i]['ids']); ins = insertions(r, val[i]['ids'])
                    for g in groups_of(val[i]['meta']):
                        a = acc.setdefault(g, [0, 0, 0]); a[0] += e; a[1] += len(val[i]['ids']); a[2] += ins
        net.train()
        return ' '.join(f'{g}={e / max(1, n):.4f}' + (f'/ins{1000 * ins / max(1, n):.1f}' if g in ('english', 'edge') else '') for g, (e, n, ins) in sorted(acc.items()))

    if val: print('val at start:', evaluate(), flush=True)
    t0 = time.time(); tl_acc = 0.0; cnt = 0
    for step in range(start, a.steps):
        for g in opt.param_groups: g['lr'] = a.lr * sched(step)
        idx = next(gen); x, w, tgt, tl, retain = collate(samples, idx)
        x, w = x.to(dev), w.to(dev)
        _, lens, lg = net(x, w)
        loss = ctc_loss(lg, lens.cpu(), tgt, tl)
        if ref is not None and retain.any():
            with torch.no_grad(): _, _, rl = ref(x, w)
            m = retain.to(dev)
            T = lg.shape[1]; valid = (torch.arange(T, device=dev)[None, :] < lens.to(dev)[:, None]) & m[:, None]
            kl = (F.softmax(rl, -1) * (F.log_softmax(rl, -1) - F.log_softmax(lg, -1))).sum(-1)
            loss = loss + a.kl * (kl * valid).sum() / valid.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        tl_acc += float(loss.detach()); cnt += 1
        if (step + 1) % a.log == 0 or step + 1 == a.steps:
            msg = f'step {step + 1}/{a.steps} loss {tl_acc / cnt:.4f} lr {opt.param_groups[0]["lr"]:.2e} {(time.time() - t0) / (step + 1 - start):.2f}s/step'
            if val and ((step + 1) % (a.log * 5) == 0 or step + 1 == a.steps): msg += ' | val ' + evaluate()
            print(msg, flush=True); tl_acc = 0.0; cnt = 0
        if a.save and (step + 1) % a.save == 0 or step + 1 == a.steps:
            from safetensors.torch import save_file
            sd = out / f'step-{step + 1}'; sd.mkdir(exist_ok=True)
            save_file({k: v.detach().cpu().contiguous() for k, v in net.params.state_dict().items()}, str(sd / 'params.safetensors'))
            clipped = net.write_back(str(sd / 'rec.onnx'))
            print(f'saved step {step + 1}, int8 values clipped on export: {clipped}, sha256 {hashlib.sha256((sd / "rec.onnx").read_bytes()).hexdigest()[:16]}', flush=True)

if __name__ == '__main__':
    main()
