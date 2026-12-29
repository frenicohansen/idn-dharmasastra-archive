"""Clean synthetic text corpus: balanced by kind and era, filtered by character statistics and a bigram model, plus numerals and English.
  prep_text.py OUT.jsonl.gz EXCLUDE.json ...   (reads synth_text.jsonl.gz, bigram_counts.npy, english_scan.jsonl.gz)
A line of any law on an exclusion list (test sets, language model laws; see excl.py) never enters the corpus: checked by file_id, bpk_id and sha256 at the last step."""
import os
import gzip, json, random, sys, unicodedata
import numpy as np
sys.path.insert(0, 'scripts')
from textkinds import kind_of, to_roman, clean_enough
import excl
X = excl.load(*sys.argv[2:])
OUT = os.environ['DHARMA_OUT'] + '/'
rng = random.Random(11)
bi = np.load('bigram_counts.npy'); lp = np.log(bi / bi.sum(1, keepdims=True)); ALPHA = 'abcdefghijklmnopqrstuvwxyz '
def score(t):
    s = ''.join(c for c in unicodedata.normalize('NFKD', t.lower()) if c in ALPHA)
    if len(s) < 8: return None
    a = np.array([ALPHA.index(c) for c in s]); return float(lp[a[:-1], a[1:]].mean())
rows = [json.loads(l) for l in gzip.open('synth_text.jsonl.gz', 'rt')]
rows = [r for r in rows if not X.has(r.get('file_id'), r.get('bpk_id'))]
by = {}
for r in rows:
    t = ' '.join(r['text'].split())
    if not clean_enough(t): continue
    r['text'] = t; k = kind_of(t); r['kind'] = k; r['era'] = 'old' if r['year'] < 1973 else 'new'
    by.setdefault((k, r['era']), []).append(r)
for k in by: print(k, len(by[k]))
want = {'prose': 15000, 'digits': 6500, 'heading': 5500, 'names': 5500}
out = []
for kind, n in want.items():
    for era in ('old', 'new'):
        pool = by.get((kind, era), [])
        if kind in ('prose', 'names'):       # drop the least Indonesian-looking 1%: typos and noise in the text layer
            sc = [(score(r['text']), r) for r in pool]; sc = [(s, r) for s, r in sc if s is not None]
            thr = sorted(s for s, _ in sc)[int(len(sc) * 0.01)]; pool = [r for s, r in sc if s >= thr]
        rng.shuffle(pool)
        # one law contributes at most 40 lines of a kind, so no law dominates
        cnt = {}; take = []
        for r in pool:
            if cnt.get(r['file_id'], 0) < 40: cnt[r['file_id']] = cnt.get(r['file_id'], 0) + 1; take.append(r)
            if len(take) >= n // 2: break
        out += take
# roman numerals: bare, or as a list marker before a line of prose
prose_new = by[('prose', 'new')]; prose_old = by[('prose', 'old')]
for i in range(2600):
    base = rng.choice(prose_old if i % 2 else prose_new); n = rng.choice([rng.randint(1, 20), rng.randint(1, 60), rng.randint(1, 120)])
    form = rng.choice(['{r}', '{r}.', '({r})', '{r}. {t}', '{r}. {t}', '{t}'])
    t = form.format(r=to_roman(n), t=base['text'][:70]) if '{t}' in form else form.format(r=to_roman(n))
    if form == '{t}': continue
    out.append(dict(base, text=t, kind='roman'))
# English lines from digital text layers flagged by the bigram model
eng = []
for l in gzip.open('english_scan.jsonl.gz', 'rt'):
    p = json.loads(l)
    if p['kind'] != 'digital' or X.has(p['file_id'], p.get('bpk_id')): continue
    eng.append(p)
rng.shuffle(eng); got = 0; seen = {}
for p in eng:
    if seen.get(p['file_id'], 0) >= 2: continue
    rec = json.load(open(OUT + p['rec']))
    f = next(f for f in rec['files'] if f['id'] == p['file_id']); pg = next(q for q in f['pages'] if q['page'] == p['page'])
    D = [' '.join(x.split()) for x in ((pg.get('candidates') or {}).get('poppler') or {}).get('text', '').split('\n') if x.strip()]
    for i in p['idx'][:12]:
        if i < len(D) and 20 <= len(D[i]) <= 100 and clean_enough(D[i]):
            out.append(dict(file_id=p['file_id'], bpk_id=p['bpk_id'], year=p['year'], page=p['page'], text=D[i], kind='english', era='old' if p['year'] < 1973 else 'new')); got += 1
    seen[p['file_id']] = seen.get(p['file_id'], 0) + 1
    if got >= 3500: break
print('english candidate lines', got, 'from', len(seen), 'laws')
rng.shuffle(out)
with gzip.open(sys.argv[1], 'wt') as o:
    for r in out: o.write(json.dumps(r, ensure_ascii=False) + '\n')
import collections; print(len(out), collections.Counter((r['kind'], r['era']) for r in out))
