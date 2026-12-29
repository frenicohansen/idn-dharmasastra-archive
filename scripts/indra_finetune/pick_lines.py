"""Pick lines from the frame by stratum. Selection looks at stored page confidence and (for the 'digit' lines) the stored Indra reading;
transcription of the picked lines is done later from the images alone.
  pick_lines.py SET SEED OUTJOBS OUTMETA [--english english_scan.jsonl.gz] with strata given in the STRATA table below."""
import os
import gzip, json, random, sys, collections
OUT = os.environ['DHARMA_OUT'] + '/'
set_name, seed, outjobs, outmeta = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
skip_laws, skip_sha, skip_bpk = set(), set(), set()
for f in sys.argv[5:]:
    d = json.load(open(f)); skip_laws |= set(d['file_ids']); skip_sha |= set(d.get('sha256', [])); skip_bpk |= set(d.get('bpk_ids', []))
rng = random.Random(seed)
frame = [json.loads(l) for l in gzip.open('frame.jsonl.gz', 'rt')]
ex = json.load(open('exclude.json')); EB = set(ex['bpk_ids']) | skip_bpk; ES = set(ex['sha256']) | skip_sha
if set_name == 'test':
    STRATA = [  # name, filter, laws, uniform lines per law, digit lines per law
        ('old-poor', lambda r: r['year'] < 1973 and (r['conf'] or 1) <= 0.97, 32, 3, 1),
        ('poor', lambda r: r['year'] >= 1973 and r['tier'] == 3 and (r['conf'] or 1) <= 0.955, 55, 3, 1),
        ('good-modern', lambda r: r['year'] >= 1995 and r['tier'] == 2 and (r['conf'] or 0) >= 0.985, 16, 4, 0),
    ]
elif set_name == 'train':
    STRATA = [('old', lambda r: r['year'] < 1973, 130, 12, 2), ('mid', lambda r: 1973 <= r['year'] < 2000, 90, 12, 2), ('new', lambda r: r['year'] >= 2000, 60, 10, 2)]
else:
    raise SystemExit('unknown set')
chosen, meta = [], []
used_laws = set(skip_laws)
for name, flt, nlaws, nuni, ndig in STRATA:
    pool = collections.defaultdict(list)
    for r in frame:
        if flt(r) and r['file_id'] not in used_laws and r['bpk_id'] not in EB and r['sha'] not in ES: pool[r['file_id']].append(r)
    laws = sorted(pool); rng.shuffle(laws)
    got = 0
    for fid in laws:
        if got >= nlaws: break
        cand = sorted(pool[fid], key=lambda q: q['conf'] or 1)
        r = rng.choice(cand[:3]) if set_name == 'train' else rng.choice(pool[fid])
        rec = json.load(open(OUT + r['rec']))
        f = next(f for f in rec['files'] if f['id'] == fid)
        pg = next(p for p in f['pages'] if p['page'] == r['page'])
        L = []
        for i, l in enumerate(pg['lines']):
            x0, y0, x1, y1 = l['box']; w, h = x1 - x0, y1 - y0
            if len(l.get('text', '')) >= 10 and w >= 250 and 28 <= h <= 90 and (name != 'good-modern' or l['conf'] >= 0.98): L.append(i)
        dig = [i for i in L if sum(c.isdigit() for c in pg['lines'][i]['text']) >= 4]
        pick = rng.sample(L, min(nuni, len(L)))
        extra = [i for i in rng.sample(dig, min(len(dig), 6)) if i not in pick][:ndig]
        pick += extra
        if len(pick) < nuni: continue
        used_laws.add(fid); got += 1
        chosen.append(dict(file_id=fid, url=r['url'], sha=r['sha'], page=r['page'], lines=[dict(id=None, box=pg['lines'][i]['box'], idx=i) for i in pick], stratum=name))
        for i in pick:
            meta.append(dict(file_id=fid, bpk_id=r['bpk_id'], year=r['year'], page=r['page'], idx=i, stratum=name, digit=(i in extra), tier=r['tier'],
                             page_conf=r['conf'], stored=pg['lines'][i]['text'], conf=pg['lines'][i]['conf'], box=pg['lines'][i]['box']))
    print(name, 'laws', got, 'of', nlaws)
# blind ids in shuffled order
order = list(range(len(meta))); rng.shuffle(order)
newid = {}
for k, i in enumerate(order): newid[i] = f'{set_name[0].upper()}{k + 1:04d}'
n = 0
for j in chosen:
    for l in j['lines']:
        l['id'] = newid[n]; meta[n]['id'] = newid[n]; n += 1
json.dump(chosen, open(outjobs, 'w')); json.dump(sorted(meta, key=lambda m: m['id']), open(outmeta, 'w'), ensure_ascii=False)
print(len(meta), 'lines', len({m['file_id'] for m in meta}), 'laws; pre-1973 lines', sum(m['year'] < 1973 for m in meta))
