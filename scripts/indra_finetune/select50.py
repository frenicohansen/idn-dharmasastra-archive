"""Choose pages for the test of the rule for laws before 1973: from laws no training, development or test set touched (excl.py).
  select50.py SEEN.json OUT.json [SEED]      reads DHARMA_OUT (state.sqlite of every tree, read only, and the records)
Pool = every page that Indra read (tier 2, tier 3 merged or queued) of a stored law whose year (file id, as sources.year_of) is before 1973, with at least 8 lines.
One page per law. Every unseen law of the national types uu, perppu, pp, perpres, undang-undang-darurat (one random page each), then random pages over the whole pool up to 50
(natural share; Keppres, also national, are most of it). Pages with at least MINLINES (default 8) lines."""
import collections, glob, gzip, json, os, random, re, sqlite3, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import excl
import old_rule
OUT = os.environ['DHARMA_OUT'].rstrip('/') + '/'
seen_path, out_path = sys.argv[1], sys.argv[2]; rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 50)
MINLINES = int(os.environ.get("MINLINES", 8))
NATIONAL = {'uu', 'perppu', 'pp', 'perpres', 'undang-undang-darurat', 'keputusan-presiden-keppres', 'instruksi-presiden-inpres'}
X = excl.load(seen_path, index='law_index.jsonl.gz')
laws = []
for db_path in glob.glob(OUT + '*/state.sqlite') + glob.glob(OUT + '*/*/state.sqlite') + glob.glob(OUT + '*/*/*/state.sqlite'):
    tree = os.path.dirname(db_path)
    try:
        db = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True, timeout=30)
        laws += [(tree, b, base, y, n) for b, base, y, n in db.execute('select bpk_id, base_jenis, year, tier2 + tier3_merged + tier3_queued from regulations where year < 1973 and tier2 + tier3_merged + tier3_queued > 0')]
    except sqlite3.Error as e: print(db_path, e)
print(len(laws), 'laws before 1973 with Indra pages', flush=True)
pool = []
for tree, bpk, base, year, n in laws:
    try: r = json.load(open(f'{tree}/regulations/{bpk}.json'))
    except Exception: continue
    for f in r.get('files', []):
        try: y = old_rule.year_of(f['id'])
        except Exception: continue
        if f.get('format') != 'pdf' or y >= old_rule.YEAR_BOUNDARY or X.has(f['id'], f['bpk_id'], f.get('sha256')): continue
        for pg in f.get('pages', []):
            if pg.get('tier') not in (2, 3): continue
            ln = ((pg.get('candidates') or {}).get('indra_tiny') or {}).get('lines') or pg.get('lines') or []
            if len(ln) < MINLINES: continue
            pool.append(dict(file_id=f['id'], bpk_id=f['bpk_id'], url=f['archive_url'], sha=f['sha256'], page=pg['page'], year=y, tier=pg['tier'], jenis=base, n=len(ln)))
print('pool', len(pool), collections.Counter(p['jenis'] for p in pool), 'laws', len({p['bpk_id'] for p in pool}), flush=True)
chosen, used, shas = [], set(), set()
def draw(cands, n, tag):
    cands = list(cands); rng.shuffle(cands); got = 0
    for x in cands:
        if x['bpk_id'] in used or x['sha'] in shas: continue
        chosen.append(dict(x, stratum=tag)); used.add(x['bpk_id']); shas.add(x['sha']); got += 1
        if got == n: break
    print(tag, got, 'of', n)
draw([p for p in pool if p['jenis'] in NATIONAL - {'keputusan-presiden-keppres'}], 50, 'national-law')     # every unseen law of the four types plus perppu: few are left
draw(pool, 50 - len(chosen), 'natural')                                                                     # the rest at the natural share of pages
rng.shuffle(chosen); json.dump(chosen, open(out_path, 'w'), ensure_ascii=False, indent=0)
print(len(chosen), 'pages', collections.Counter(x['jenis'] for x in chosen), collections.Counter(x['tier'] for x in chosen))
