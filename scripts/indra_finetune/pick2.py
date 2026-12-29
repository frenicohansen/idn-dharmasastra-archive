"""Pick lines (and whole pages) of scanned laws for run 2. Every pick honours one exclusion (excl.py: file_id, bpk_id, sha256, expanded by law_index).
  pick2.py SET SEED OUTJOBS OUTMETA [--pages OUTPAGES] EXCLUDE.json...
SET: test2 (the new frozen test), train2 (training lines) - strata in the tables below.  Stored readings are used only to choose digit lines
(a stored reading with 4 or more digits) and English candidates; transcription and labelling happen later."""
import gzip, json, os, random, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import excl
OUT = os.environ['DHARMA_OUT'] + '/'
args = sys.argv[1:]; set_name, seed, outjobs, outmeta = args[0], int(args[1]), args[2], args[3]; rest = args[4:]
pages_out = None
if '--pages' in rest: k = rest.index('--pages'); pages_out = rest[k + 1]; del rest[k:k + 2]
X = excl.load(*rest); rng = random.Random(seed)
print('excluded:', len(X.files), 'files', len(X.bpk), 'bpk ids', len(X.sha), 'sha256')
frame = [r for r in (json.loads(l) for l in gzip.open('frame.jsonl.gz', 'rt')) if not X.has(r['file_id'], r['bpk_id'], r['sha'])]
eng = [r for r in (json.loads(l) for l in gzip.open('english_scan.jsonl.gz', 'rt')) if r['kind'] == 'scan' and not X.has(r['file_id'], r['bpk_id'])]
print(len(frame), 'pages and', len(eng), 'english-flagged pages left')

def page_of(rec_path, fid, pno):
    rec = json.load(open(OUT + rec_path)); f = next(f for f in rec['files'] if f['id'] == fid)
    return f, next(p for p in f['pages'] if p['page'] == pno)

def ok_line(l, wmin=250):
    x0, y0, x1, y1 = l['box']; return len(l.get('text', '')) >= 8 and x1 - x0 >= wmin and 28 <= y1 - y0 <= 90

def intrusions(lines, pad=0.3):
    """Lines whose crop (the box plus pad x height at left and right) takes in ink of a neighbouring box on the same row: geometry only."""
    out = {}
    for i, a in enumerate(lines):
        ax0, ay0, ax1, ay1 = a['box']; h = ay1 - ay0; best = 1e9
        for j, b in enumerate(lines):
            if i == j: continue
            bx0, by0, bx1, by1 = b['box']
            if min(ay1, by1) - max(ay0, by0) < 0.5 * min(h, by1 - by0) or bx1 - bx0 < 0.5 * h: continue
            if bx1 <= ax0 + 0.1 * h: best = min(best, ax0 - bx1)
            elif bx0 >= ax1 - 0.1 * h: best = min(best, bx0 - ax1)
        if best < pad * h: out[i] = best / h
    return out

if set_name == 'test2':
    STRATA = [('old-poor', lambda r: r['year'] < 1973 and (r['conf'] or 1) <= 0.97, 44, 2, 2, 250),
              ('poor', lambda r: r['year'] >= 1973 and r['tier'] == 3 and (r['conf'] or 1) <= 0.955, 44, 2, 2, 250),
              ('good-modern', lambda r: r['year'] >= 1995 and r['tier'] == 2 and (r['conf'] or 0) >= 0.985, 22, 2, 1, 250),
              ('edge', lambda r: r['n'] >= 8, 36, 4, 0, 150),
              ('english', None, 36, 5, 0, 200)]
    PAGES = (12, 12)
elif set_name == 'train2':
    STRATA = [('old', lambda r: r['year'] < 1973, 330, 11, 3, 250),
              ('mid', lambda r: 1973 <= r['year'] < 2000, 40, 10, 3, 250),
              ('new', lambda r: r['year'] >= 2000, 40, 10, 3, 250),
              ('edge', lambda r: r['n'] >= 8, 150, 6, 0, 150),
              ('english', None, 150, 5, 0, 200)]
    PAGES = (0, 0)
else: raise SystemExit('unknown set')
ov = dict(kv.split('=') for kv in os.environ.get('PICK_LAWS', '').split(',') if kv)   # e.g. PICK_LAWS=old-poor=8,edge=0
STRATA = [(n, f, int(ov.get(n, nl)), nu, nd, wm) for n, f, nl, nu, nd, wm in STRATA]
chosen, meta, used = [], [], set()
for name, flt, nlaws, nuni, ndig, wmin in STRATA:
    got = 0
    if name == 'english':
        by = collections.defaultdict(list)
        for p in eng: by[p['file_id']].append(p)
        laws = sorted(by); rng.shuffle(laws)
        for fid in laws:
            if got >= nlaws: break
            if fid in used: continue
            p = max(by[fid], key=lambda q: q['n']); f, pg = page_of(p['rec'], fid, p['page'])
            ok = [i for i in p['idx'] if i < len(pg['lines']) and ok_line(pg['lines'][i], wmin)]
            if len(ok) < nuni: continue
            pick = rng.sample(ok, nuni); used.add(fid); got += 1
            chosen.append(dict(file_id=fid, url=f['archive_url'], sha=f['sha256'], page=p['page'], stratum=name, lines=[dict(id=None, box=pg['lines'][i]['box'], idx=i) for i in pick]))
            for i in pick: meta.append(dict(file_id=fid, bpk_id=f['bpk_id'], year=p['year'], page=p['page'], idx=i, stratum=name, digit=False, tier=pg.get('tier'), page_conf=None, stored=pg['lines'][i]['text'], conf=pg['lines'][i]['conf'], box=pg['lines'][i]['box']))
    else:
        pool = collections.defaultdict(list)
        for r in frame:
            if flt(r) and r['file_id'] not in used: pool[r['file_id']].append(r)
        laws = sorted(pool); rng.shuffle(laws)
        for fid in laws:
            if got >= nlaws: break
            cand = sorted(pool[fid], key=lambda q: q['conf'] or 1)
            r = rng.choice(cand[:3]) if set_name == 'train2' and name != 'edge' else rng.choice(pool[fid])
            f, pg = page_of(r['rec'], fid, r['page']); L = pg['lines']
            if name == 'edge':
                ix = intrusions(L); good = [i for i in ix if ok_line(L[i], wmin)]
                if len(good) < 2: continue
                pick = rng.sample(good, min(nuni, len(good))); extra = []
            else:
                ok = [i for i, l in enumerate(L) if ok_line(l, wmin) and (name != 'good-modern' or l['conf'] >= 0.98)]
                dig = [i for i in ok if sum(c.isdigit() for c in L[i]['text']) >= 4]
                nod = [i for i in ok if i not in dig]; pick = rng.sample(nod if len(nod) >= nuni else ok, min(nuni, len(ok)))
                extra = [i for i in rng.sample(dig, min(len(dig), 6)) if i not in pick][:ndig]; pick += extra
                if len(pick) < nuni: continue
            used.add(fid); got += 1
            chosen.append(dict(file_id=fid, url=r['url'], sha=r['sha'], page=r['page'], stratum=name, lines=[dict(id=None, box=L[i]['box'], idx=i) for i in pick]))
            for i in pick: meta.append(dict(file_id=fid, bpk_id=r['bpk_id'], year=r['year'], page=r['page'], idx=i, stratum=name, digit=(i in extra), tier=r['tier'], page_conf=r['conf'], stored=L[i]['text'], conf=L[i]['conf'], box=L[i]['box']))
    print(name, 'laws', got, 'of', nlaws, flush=True)
pref = os.environ.get('ID_PREFIX') or ('T' if set_name == 'test2' else 'R')
order = list(range(len(meta))); rng.shuffle(order); newid = {i: f'{pref}{k + 1:05d}' for k, i in enumerate(order)}; n = 0
for j in chosen:
    for l in j['lines']: l['id'] = newid[n]; meta[n]['id'] = newid[n]; n += 1
json.dump(chosen, open(outjobs, 'w')); json.dump(sorted(meta, key=lambda m: m['id']), open(outmeta, 'w'), ensure_ascii=False)
print(len(meta), 'lines', len({m['file_id'] for m in meta}), 'laws; pre-1973', sum(m['year'] < 1973 for m in meta), '; digit lines', sum(1 for m in meta if sum(c.isdigit() for c in m['stored']) >= 4))
if pages_out and sum(PAGES):
    pages, usedp = [], set(used)
    for old, count in ((True, PAGES[0]), (False, PAGES[1])):
        pool = collections.defaultdict(list)
        for r in frame:
            if (r['year'] < 1973) == old and r['n'] >= 18 and (r['conf'] or 1) <= 0.97 and r['file_id'] not in usedp: pool[r['file_id']].append(r)
        laws = sorted(pool); rng.shuffle(laws)
        for fid in laws[:count]:
            r = rng.choice(pool[fid]); usedp.add(fid)
            pages.append(dict(file_id=fid, bpk_id=r['bpk_id'], url=r['url'], sha=r['sha'], page=r['page'], year=r['year'], tier=r['tier'], conf=r['conf'], n=r['n']))
    json.dump(pages, open(pages_out, 'w')); print(len(pages), 'whole pages')
