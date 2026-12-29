"""Paired comparison of two scoring files on the frozen test, with a bootstrap over laws (resample laws, keep their lines).
  compare.py BASE.json NEW.json LABELS.tsv META.json... [--proto win]
Prints, per group: CER base, CER new, relative change and its 95% interval, lines fixed / broken."""
import json, sys, unicodedata, random
args = sys.argv[1:]; proto = 'win'
if '--proto' in args: k = args.index('--proto'); proto = args[k + 1]; del args[k:k + 2]
A, B = json.load(open(args[0]))['readings'][proto], json.load(open(args[1]))['readings'][proto]
labels = dict(l.rstrip('\n').split('\t', 1) for l in open(args[2], encoding='utf-8') if '\t' in l)
meta = {m['id']: m for f in args[3:] for m in json.load(open(f))}
from pathlib import Path
lang = dict(l.split() for l in open(Path(args[2]).parent / 'lang.tsv')) if (Path(args[2]).parent / 'lang.tsv').exists() else {}
norm = lambda s: ' '.join(unicodedata.normalize('NFC', s).split())
def edit(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[-1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
def groups(i):
    m = meta[i]; g = ['all', m['stratum']]
    if m['year'] < 1973: g.append('pre1973')
    if sum(c.isdigit() for c in labels[i]) >= 4: g.append('numbers')
    if m['stratum'] in ('old-poor', 'poor'): g.append('poor-all')
    if i in lang: g.append('lang-' + lang[i])
    return g
rows = {}
for i in A:
    if i in B and i in labels and labels[i] != '[ILLEGIBLE]':
        ref = norm(labels[i]); rows[i] = (edit(A[i], ref), edit(B[i], ref), len(ref))
by = {}
for i, r in rows.items():
    for g in groups(i): by.setdefault(g, {}).setdefault(meta[i]['file_id'], []).append(r)
rng = random.Random(0)
print(f'{"group":14s}{"lines":>6s}{"laws":>5s}{"base%":>8s}{"new%":>8s}{"rel.change":>12s}{"95% interval":>20s}{"fixed":>7s}{"broke":>7s}')
for g, laws in sorted(by.items()):
    L = list(laws.values()); n = sum(len(x) for x in L)
    tot = lambda ls: (sum(r[0] for x in ls for r in x), sum(r[1] for x in ls for r in x), sum(r[2] for x in ls for r in x))
    a, b, c = tot(L); fixed = sum(r[1] < r[0] for x in L for r in x); broke = sum(r[1] > r[0] for x in L for r in x)
    ch = []
    for _ in range(4000):
        s = tot([rng.choice(L) for _ in L])
        if s[0]: ch.append((s[1] - s[0]) / s[0])
    ch.sort(); lo, hi = ch[int(.025 * len(ch))], ch[int(.975 * len(ch))] if ch else (0, 0)
    print(f'{g:14s}{n:6d}{len(L):5d}{100 * a / c:8.2f}{100 * b / c:8.2f}{(b - a) / max(1, a) * 100:11.1f}%   [{lo * 100:6.1f}%,{hi * 100:6.1f}%]{fixed:7d}{broke:7d}')
