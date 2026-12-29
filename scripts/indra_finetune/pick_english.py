"""English test lines: stored Indra lines of scanned pages that the Indonesian character-bigram model finds unlikely (english_scan.jsonl.gz).
  pick_english.py SEED JOBS META [skip.json ...]"""
import os
import gzip, json, random, sys, collections
OUT = os.environ['DHARMA_OUT'] + '/'
seed, outjobs, outmeta = int(sys.argv[1]), sys.argv[2], sys.argv[3]
skip = set()
for f in sys.argv[4:]:
    d = json.load(open(f)); skip |= {m['file_id'] for m in d} if isinstance(d, list) else set(d['file_ids'])
rng = random.Random(seed)
pages = [json.loads(l) for l in gzip.open('english_scan.jsonl.gz', 'rt')]
pages = [p for p in pages if p['kind'] == 'scan' and p['file_id'] not in skip]
by = collections.defaultdict(list)
for p in pages: by[p['file_id']].append(p)
laws = sorted(by); rng.shuffle(laws)
chosen, meta = [], []
for fid in laws:
    if len(chosen) >= 16: break
    p = max(by[fid], key=lambda q: q['n'])
    rec = json.load(open(OUT + p['rec']))
    f = next(f for f in rec['files'] if f['id'] == fid); pg = next(q for q in f['pages'] if q['page'] == p['page'])
    ok = [i for i in p['idx'] if i < len(pg['lines']) and (lambda b: b[2] - b[0] >= 250 and 28 <= b[3] - b[1] <= 90)(pg['lines'][i]['box'])]
    if len(ok) < 4: continue
    pick = rng.sample(ok, 4)
    chosen.append(dict(file_id=fid, url=f['archive_url'], sha=f['sha256'], page=p['page'], stratum='english', lines=[dict(id=None, box=pg['lines'][i]['box'], idx=i) for i in pick]))
    for i in pick: meta.append(dict(file_id=fid, bpk_id=f['bpk_id'], year=p['year'], page=p['page'], idx=i, stratum='english', digit=False, tier=pg.get('tier'), page_conf=None, stored=pg['lines'][i]['text'], conf=pg['lines'][i]['conf'], box=pg['lines'][i]['box']))
order = list(range(len(meta))); rng.shuffle(order); n = 0
newid = {i: f'E{k + 1:04d}' for k, i in enumerate(order)}
for j in chosen:
    for l in j['lines']: l['id'] = newid[n]; meta[n]['id'] = newid[n]; n += 1
json.dump(chosen, open(outjobs, 'w')); json.dump(sorted(meta, key=lambda m: m['id']), open(outmeta, 'w'), ensure_ascii=False)
print(len(meta), 'english candidate lines from', len(chosen), 'laws')
