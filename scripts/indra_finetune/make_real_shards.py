"""Real scan lines with agreement labels -> training shards (+ a held-out validation shard by law).
English lines (a character-bigram model learned from English prose beats one learned from Indonesian law prose by MARGIN per character) get meta kind=english
and retain; lines with ink in the 7 px side margins of the window get meta edge=true (the label never holds that ink).
  make_real_shards.py REAL.json DIR OUTDIR [--drop bad_ids.txt] [--margin 0.7] [--prefix real] [--exclude list.json ...]
A line of a law on an exclusion list is out by file_id, bpk_id and sha256 (excl.py), so no test law or language-model law reaches a shard.
Retain flag (KL anchor to the original model): modern lines (year >= 1995) that Indra already reads like the label."""
import os
import json, sys, hashlib, random
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from data_io import write_shard
import excl, math, gzip, collections
from edge_ink import edge_score
import pydoc_data.topics as T
from indra_ocr.vocab import Vocab
args = sys.argv[1:]; real, d, out = json.load(open(args[0])), Path(args[1]), Path(args[2]); out.mkdir(parents=True, exist_ok=True)
drop = set(); skip = None; margin = 0.7; prefix = 'real'
for k, a in enumerate(args):
    if a == '--drop': drop = set(Path(args[k + 1]).read_text().split())
    if a == '--margin': margin = float(args[k + 1])
    if a == '--prefix': prefix = args[k + 1]
    if a == '--exclude':
        lists = []
        for f in args[k + 1:]:
            if f.startswith('--'): break
            lists.append(f)
        skip = excl.load(*lists)
vocab = Vocab.from_json(json.load(open(os.environ['INDRA_TINY_DIR'] + '/meta.json'))['vocab'])
def _norm(x): return ' '.join(''.join(c.lower() if c.isalpha() else (' ' if c.isspace() else '.') for c in x).split())
def _model(texts):
    c = collections.Counter(); t = collections.Counter()
    for x in texts:
        x = '^' + _norm(x) + '$'
        for u, v in zip(x, x[1:]): c[u, v] += 1; t[u] += 1
    return lambda u, v: math.log((c[u, v] + .1) / (t[u] + .1 * 40))
_en = _model([l for v in T.topics.values() for l in v.split('\n') if len(l) > 30 and not l.startswith(' ' * 6)])
_id = _model([r['text'] for r in (json.loads(l) for l in gzip.open('clean_text4.jsonl.gz', 'rt')) if r['kind'] == 'prose'][:60000])
def english_score(x):
    x = '^' + _norm(x) + '$'; return sum(_en(u, v) - _id(u, v) for u, v in zip(x, x[1:])) / max(1, len(x) - 1)
rng = random.Random(3); tr, va = [], []; n = dict(lines=0, noenc=0, dropped=0, skipped=0)
for r in real:
    if not r['label']: continue
    n['lines'] += 1
    if r['id'] in drop: n['dropped'] += 1; continue
    if skip is not None and skip.has(r['file_id'], r.get('bpk_id')): n['skipped'] += 1; continue
    alnum = lambda x: ''.join(c for c in x if c.isalnum())
    if r['indra_wrong'] and alnum(r['label']) == alnum(r['indra']): n['spacing_or_punct_only'] = n.get('spacing_or_punct_only', 0) + 1; continue   # letter spacing and punctuation are not settled by the text layer
    t = vocab.normalize(r['label']); ids = vocab.encode(t)
    if ids is None or len(t) < 3: n['noenc'] += 1; continue
    p = d / 'win' / f"{r['id']}.npy"
    if not p.exists(): continue
    img = np.load(p).astype(np.uint8)
    english = sum(c.isalpha() for c in t) >= .75 * len(t) and english_score(t) >= margin
    l_ink, r_ink = edge_score(img); edge = max(l_ink, r_ink) >= 0.04
    retain = english or (r['year'] >= 1995 and not r['indra_wrong'] and rng.random() < 0.5)
    n['english'] = n.get('english', 0) + english; n['edge'] = n.get('edge', 0) + edge
    it = dict(img=img, ids=ids, meta=dict(source='real', id=r['id'], text=t, file_id=r['file_id'], bpk_id=r['bpk_id'], year=r['year'], agree=r['agree'], indra_wrong=r['indra_wrong'], retain=retain, kind='english' if english else 'text', edge=edge))
    (va if int(hashlib.sha1(str(r['bpk_id']).encode()).hexdigest(), 16) % 7 == 0 else tr).append(it)
rng.shuffle(tr)
for k in range(0, len(tr), 500): write_shard(out / f'{prefix}-{k // 500:03d}.npz', tr[k:k + 500])
write_shard(out / f'{prefix}-val.npz', va)
print(n, 'train', len(tr), 'val', len(va), 'indra_wrong in train', sum(i['meta']['indra_wrong'] for i in tr))
