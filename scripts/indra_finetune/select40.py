"""Choose pages for a fresh whole-page test: from laws that no training, development or test set touched (excl.py spreads over files with the same law number or bytes).
  select40.py SEEN.json OUT.json [SEED]
Pool = Indra-read pages (tier 2 and 3) of a random sample of stored records. Strata: natural share of tiers (16), before 1973 (10), clean modern scans (8: tier 2,
reading confidence >= 0.95, year >= 1990), English or bilingual (6: from english_scan.jsonl.gz, pages with many lines far less likely under an Indonesian character model).
One page per law. Nothing about a page except what the stored record says is looked at."""
import os, sys, json, glob, gzip, random, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import excl
OUT = os.environ['DHARMA_OUT'].rstrip('/') + '/'
seen_path, out_path = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 40
rng = random.Random(seed)
X = excl.load(seen_path, index='law_index.jsonl.gz')
def year_of(fid):
    ys = [int(t) for t in fid.split('_') if t.isdigit() and 1900 <= int(t) <= 2030]
    return ys[-1] if ys else None
paths = [p for pat in ('pp/regulations/*.json', 'uu-perppu/regulations/*.json', 'perda-first-tranche/regulations/*.json', 'perda-next-tranche/regulations/*.json',
                       'perda-historical/batch-*/regulations/*.json', 'archive/*/batch-*/regulations/*.json') for p in glob.glob(OUT + pat)]
rng.shuffle(paths); print(len(paths), 'records', flush=True)
pool = []; laws = set()
def pages_of(r, only=None):
    for f in r.get('files', []):
        y = year_of(f['id'])
        if f.get('format') != 'pdf' or y is None or X.has(f['id'], f['bpk_id'], f.get('sha256')): continue
        for pg in f.get('pages', []):
            if pg.get('tier') not in (2, 3) or only is not None and (f['id'], pg['page']) not in only: continue
            ln = ((pg.get('candidates') or {}).get('indra_tiny') or {}).get('lines') or pg.get('lines') or []
            if len(ln) < 8: continue
            conf = sum(l.get('conf', 0) for l in ln) / len(ln)
            yield dict(file_id=f['id'], bpk_id=f['bpk_id'], url=f['archive_url'], sha=f['sha256'], page=pg['page'], year=y, tier=pg['tier'], conf=round(conf, 4), n=len(ln))
for i, p in enumerate(paths[:6000]):
    try: r = json.load(open(p))
    except Exception: continue
    pool += list(pages_of(r))
    if i % 1000 == 0: print(i, len(pool), flush=True)
print('pool', len(pool), collections.Counter(x['tier'] for x in pool), 'before 1973:', sum(x['year'] < 1973 for x in pool))
# English pages
eng = collections.defaultdict(list)
for l in gzip.open('english_scan.jsonl.gz', 'rt'):
    r = json.loads(l)
    if r['kind'] == 'scan' and r['n'] >= 12 and not X.has(r['file_id'], r['bpk_id']): eng[r['rec']].append(r)
english = []
for rec, rows in eng.items():
    want = {(r['file_id'], r['page']) for r in rows}
    try: english += list(pages_of(json.load(open(OUT + rec)), want))
    except Exception: pass
print('english candidates', len(english))
chosen, used = [], set()
def take(cands, n, tag, filt=lambda x: True):
    c = [x for x in cands if filt(x) and x['bpk_id'] not in used]; rng.shuffle(c); got = 0
    for x in c:
        if x['bpk_id'] in used: continue
        chosen.append(dict(x, stratum=tag)); used.add(x['bpk_id']); got += 1
        if got == n: break
    print(tag, got, 'of', n)
take(english, 6, 'english')
take(pool, 8, 'clean-modern', lambda x: x['tier'] == 2 and x['conf'] >= 0.95 and x['year'] >= 1990)
take(pool, 10, 'pre1973', lambda x: x['year'] < 1973)
t2 = sum(x['tier'] == 2 for x in pool) / len(pool); n2 = round(16 * t2)
take(pool, n2, 'natural-t2', lambda x: x['tier'] == 2); take(pool, 16 - n2, 'natural-t3', lambda x: x['tier'] == 3)
rng.shuffle(chosen); json.dump(chosen, open(out_path, 'w'), ensure_ascii=False, indent=0)
print(len(chosen), 'pages', collections.Counter(x['stratum'] for x in chosen), collections.Counter(x['tier'] for x in chosen))
