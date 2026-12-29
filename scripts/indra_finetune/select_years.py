"""Choose pages for a test of the rule in a window of law years: from laws no training, development or test set touched (excl.py).
  select_years.py SEEN.json OUT.json LO HI N [SEED]      reads DHARMA_OUT (state.sqlite of every tree, read only, and the records)
Pool = every page that Indra read (tier 2, tier 3 merged or queued) of a stored law whose year (file id, as sources.year_of) is LO..HI, with at least MINLINES (default 8) lines.
N pages at random over the pool (natural share of types and pages), one page per law and per sha."""
import collections, glob, json, os, random, sqlite3, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import excl
import old_rule
OUT = os.environ['DHARMA_OUT'].rstrip('/') + '/'
seen_path, out_path, LO, HI, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
rng = random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 1)
MINLINES = int(os.environ.get('MINLINES', 8))
X = excl.load(seen_path, index='law_index.jsonl.gz')
laws = []
for db_path in glob.glob(OUT + '*/state.sqlite') + glob.glob(OUT + '*/*/state.sqlite') + glob.glob(OUT + '*/*/*/state.sqlite'):
    tree = os.path.dirname(db_path)
    try:
        db = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True, timeout=30)
        laws += [(tree, b, base, y) for b, base, y in db.execute('select bpk_id, base_jenis, year from regulations where year between ? and ? and tier2 + tier3_merged + tier3_queued > 0', (LO - 1, HI + 1))]
    except sqlite3.Error as e: print(db_path, e)
print(len(laws), 'laws with Indra pages near', LO, HI, flush=True)
pool = []
for tree, bpk, base, year in laws:
    try: r = json.load(open(f'{tree}/regulations/{bpk}.json'))
    except Exception: continue
    for f in r.get('files', []):
        try: y = old_rule.year_of(f['id'])
        except Exception: continue
        if f.get('format') != 'pdf' or not LO <= y <= HI or X.has(f['id'], f['bpk_id'], f.get('sha256')): continue
        for pg in f.get('pages', []):
            if pg.get('tier') not in (2, 3): continue
            ln = ((pg.get('candidates') or {}).get('indra_tiny') or {}).get('lines') or pg.get('lines') or []
            if len(ln) < MINLINES: continue
            pool.append(dict(file_id=f['id'], bpk_id=f['bpk_id'], url=f['archive_url'], sha=f['sha256'], page=pg['page'], year=y, tier=pg['tier'], jenis=base, n=len(ln)))
print('pool', len(pool), collections.Counter(p['jenis'] for p in pool), 'laws', len({p['bpk_id'] for p in pool}), flush=True)
rng.shuffle(pool); chosen, used, shas = [], set(), set()
for x in pool:
    if x['bpk_id'] in used or x['sha'] in shas: continue
    chosen.append(x); used.add(x['bpk_id']); shas.add(x['sha'])
    if len(chosen) == N: break
json.dump(chosen, open(out_path, 'w'), ensure_ascii=False, indent=0)
print(len(chosen), 'pages', collections.Counter(x['jenis'] for x in chosen), collections.Counter(x['tier'] for x in chosen), collections.Counter(x['year'] for x in chosen))
