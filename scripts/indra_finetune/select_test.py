"""Choose which picked test lines to transcribe: English candidates by a learned English-versus-Indonesian character model on the STORED reading
(candidates only; the label is the transcription), edge candidates by ink in the margins of the window, the rest all.
  select_test.py META.json... > ids.txt"""
import sys, json, math, collections, random
import numpy as np
sys.path.insert(0, 'scripts')
from edge_ink import edge_score
import pydoc_data.topics as T
metas = [m for f in sys.argv[1:] for m in json.load(open(f))]
def norm(s): return ' '.join(''.join(c.lower() if c.isalpha() else (' ' if c.isspace() else '.') for c in s).split())
def model(texts):
    c = collections.Counter(); t = collections.Counter()
    for s in texts:
        s = '^' + norm(s) + '$'
        for a, b in zip(s, s[1:]): c[a, b] += 1; t[a] += 1
    return lambda a, b: math.log((c[a, b] + .1) / (t[a] + .1 * 40))
en = model([l for v in T.topics.values() for l in v.split('\n') if len(l) > 30 and not l.startswith(' ' * 6)])
idn = model([m['stored'] for m in metas if m['stratum'] in ('old-poor', 'poor', 'good-modern')])
def score(s):
    s = '^' + norm(s) + '$'; return sum(en(a, b) - idn(a, b) for a, b in zip(s, s[1:])) / max(1, len(s) - 1)
rng = random.Random(5); keep = []; cnt = collections.Counter()
eng = sorted([m for m in metas if m['stratum'] == 'english'], key=lambda m: -score(m['stored']))
keep += [m['id'] for m in eng[:140]]; cnt['english'] = min(140, len(eng))
mod = [m for m in metas if m['stratum'] == 'good-modern']; rng.shuffle(mod); keep += [m['id'] for m in mod[:64]]; cnt['good-modern'] = min(64, len(mod))
for m in metas:
    if m['stratum'] in ('old-poor', 'poor'): keep.append(m['id']); cnt[m['stratum']] += 1
    elif m['stratum'] == 'edge':
        try: l, r = edge_score(np.load(f"test2/a/win/{m['id']}.npy"))
        except FileNotFoundError: continue
        if max(l, r) >= 0.04: keep.append(m['id']); cnt['edge'] += 1
keep = [i for i in keep if __import__('os').path.exists(f'test2/a/pad/{i}.png')]
print(dict(cnt), len(keep), file=sys.stderr); print('\n'.join(sorted(keep)))
