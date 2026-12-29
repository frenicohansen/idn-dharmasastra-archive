"""Real scan lines with agreement labels -> training shards (+ a held-out validation shard by law).
  make_real_shards.py REAL.json DIR OUTDIR [--drop bad_ids.txt] [--skip meta.json ...]
Retain flag (KL anchor to the original model): modern lines (year >= 1995) that Indra already reads like the label."""
import os
import json, sys, hashlib, random
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from data_io import write_shard
from indra_ocr.vocab import Vocab
args = sys.argv[1:]; real, d, out = json.load(open(args[0])), Path(args[1]), Path(args[2]); out.mkdir(parents=True, exist_ok=True)
drop = set(); skip = set()
for k, a in enumerate(args):
    if a == '--drop': drop = set(Path(args[k + 1]).read_text().split())
    if a == '--skip':
        for f in args[k + 1:]:
            if f.startswith('--'): break
            skip |= {m['file_id'] for m in json.load(open(f))}
vocab = Vocab.from_json(json.load(open(os.environ['INDRA_TINY_DIR'] + '/meta.json'))['vocab'])
rng = random.Random(3); tr, va = [], []; n = dict(lines=0, noenc=0, dropped=0, skipped=0)
for r in real:
    if not r['label']: continue
    n['lines'] += 1
    if r['id'] in drop: n['dropped'] += 1; continue
    if r['file_id'] in skip: n['skipped'] += 1; continue
    alnum = lambda x: ''.join(c for c in x if c.isalnum())
    if r['indra_wrong'] and alnum(r['label']) == alnum(r['indra']): n['spacing_or_punct_only'] = n.get('spacing_or_punct_only', 0) + 1; continue   # letter spacing and punctuation are not settled by the text layer
    t = vocab.normalize(r['label']); ids = vocab.encode(t)
    if ids is None or len(t) < 3: n['noenc'] += 1; continue
    p = d / 'win' / f"{r['id']}.npy"
    if not p.exists(): continue
    img = np.load(p).astype(np.uint8)
    retain = r['year'] >= 1995 and not r['indra_wrong'] and rng.random() < 0.5
    it = dict(img=img, ids=ids, meta=dict(source='real', id=r['id'], text=t, file_id=r['file_id'], bpk_id=r['bpk_id'], year=r['year'], agree=r['agree'], indra_wrong=r['indra_wrong'], retain=retain))
    (va if int(hashlib.sha1(str(r['bpk_id']).encode()).hexdigest(), 16) % 20 == 0 else tr).append(it)
rng.shuffle(tr)
for k in range(0, len(tr), 500): write_shard(out / f'real-{k // 500:03d}.npz', tr[k:k + 500])
write_shard(out / 'real-val.npz', va)
print(n, 'train', len(tr), 'val', len(va), 'indra_wrong in train', sum(i['meta']['indra_wrong'] for i in tr))
