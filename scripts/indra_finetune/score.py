"""Score a recognizer (rec.onnx) on the frozen test windows, greedy CTC decode, CER after NFC + whitespace collapse.
  score.py MODEL.onnx OUT.json DIR[,DIR...] LABELS.tsv META.json [META.json ...]
Both protocols: win (page context, as in production) and iso (tight crop alone, as the earlier frozen eval)."""
import os
import json, sys, unicodedata, random
import numpy as np, onnxruntime as ort
from pathlib import Path
model, outp, dirs, labf = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4]
meta = {m['id']: m for f in sys.argv[5:] for m in json.load(open(f))}
labels = dict(l.rstrip('\n').split('\t', 1) for l in open(labf, encoding='utf-8') if '\t' in l)
vm = json.load(open(os.environ['INDRA_TINY_DIR'] + '/meta.json'))
chars = json.loads(vm['vocab'])['chars']
norm = lambda s: ' '.join(unicodedata.normalize('NFC', s).split())
def edit(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]
so = ort.SessionOptions(); so.intra_op_num_threads = 2
sess = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
def read(win):
    ids, lens, _ = sess.run(None, {'x': win[None, None].astype(np.float32) / 255.0, 'widths': np.array([win.shape[1]], np.int64)})
    out, prev = [], 0
    for t in ids[0][:int(lens[0])]:
        if t != prev and t != 0: out.append(chars[t - 1])
        prev = t
    return ''.join(out)
res = {}
for proto in ('win', 'iso'):
    rows = {}
    for d in dirs:
        for i in sorted(p.stem for p in (Path(d) / proto).glob('*.npy')):
            if i in labels and labels[i] not in ('[ILLEGIBLE]', ''):
                rows[i] = norm(read(np.load(Path(d) / proto / f'{i}.npy')))
    res[proto] = rows
lang = {}
if (Path(sys.argv[4]).parent / 'lang.tsv').exists():
    lang = dict(l.split() for l in open(Path(sys.argv[4]).parent / 'lang.tsv'))
def group(i):
    m = meta[i]; g = [m['stratum']]
    if i in lang: g.append('lang-' + lang[i])
    if m['year'] < 1973: g.append('pre1973')
    if sum(c.isdigit() for c in norm(labels[i])) >= 4: g.append('numbers')
    if m['stratum'] in ('old-poor', 'poor'): g.append('poor-all')
    return g
summary = {}
for proto, rows in res.items():
    acc = {}
    for i, hyp in rows.items():
        ref = norm(labels[i]); e = edit(hyp, ref)
        dig_ok = ''.join(c for c in hyp if c.isdigit()) == ''.join(c for c in ref if c.isdigit())
        for g in group(i) + ['all']:
            a = acc.setdefault(g, dict(lines=0, chars=0, errs=0, exact=0, digit_exact=0, laws=set()))
            a['lines'] += 1; a['chars'] += len(ref); a['errs'] += e; a['exact'] += hyp == ref; a['digit_exact'] += dig_ok; a['laws'].add(meta[i]['file_id'])
    summary[proto] = {g: dict(lines=a['lines'], laws=len(a['laws']), cer=round(a['errs'] / max(1, a['chars']), 5), errs=a['errs'], chars=a['chars'], exact_lines=a['exact'], digit_exact=a['digit_exact']) for g, a in sorted(acc.items())}
json.dump(dict(model=model, summary=summary, readings=res), open(outp, 'w'), ensure_ascii=False)
for proto in summary:
    print(proto); [print(f"  {g:12s} lines {a['lines']:4d} laws {a['laws']:3d} CER {a['cer']*100:6.2f}%  exact {a['exact_lines']:4d}  digits-ok {a['digit_exact']:4d}") for g, a in summary[proto].items()]
