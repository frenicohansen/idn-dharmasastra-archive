"""Keep only English lines among kind=english rows of a corpus: char-bigram models learned from English prose (python's pydoc topics)
and from Indonesian law prose of the same corpus; a line stays when the English model beats the Indonesian one per character.
  english_filter.py IN.jsonl.gz OUT.jsonl.gz [MARGIN]"""
import gzip, json, sys, math, collections
import pydoc_data.topics as T
margin = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
rows = [json.loads(l) for l in gzip.open(sys.argv[1], 'rt')]
def norm(s): return ' '.join(''.join(c.lower() if c.isalpha() else (' ' if c.isspace() else '.') for c in s).split())
def model(texts):
    c = collections.Counter(); t = collections.Counter()
    for s in texts:
        s = '^' + norm(s) + '$'
        for a, b in zip(s, s[1:]): c[a, b] += 1; t[a] += 1
    V = 40
    return lambda a, b: math.log((c[a, b] + .1) / (t[a] + .1 * V))
en_text = [l for v in T.topics.values() for l in v.split('\n') if len(l) > 30 and not l.startswith(' ' * 6)]
id_text = [r['text'] for r in rows if r['kind'] == 'prose'][:60000]
en, idn = model(en_text), model(id_text)
def score(s):
    s = '^' + norm(s) + '$'
    return sum(en(a, b) - idn(a, b) for a, b in zip(s, s[1:])) / max(1, len(s) - 1)
out = []; keep = 0
for r in rows:
    if r['kind'] == 'english':
        s = norm(r['text'])
        if sum(c.isalpha() for c in s) < .75 * len(s) or score(r['text']) < margin: continue
        keep += 1
    out.append(r)
with gzip.open(sys.argv[2], 'wt') as o:
    for r in out: o.write(json.dumps(r, ensure_ascii=False) + '\n')
print('english kept', keep)
if '-v' in sys.argv:
    import random; random.seed(2)
    for r in random.sample([r for r in out if r['kind'] == 'english'], 30): print(round(score(r['text']), 2), r['text'][:100])
