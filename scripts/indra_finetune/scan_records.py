"""One pass over the stored records.
 phase "text": clean digital lines (Tier 1, raster coverage < 0.15) of non-excluded laws for synthetic rendering -> synth_text.jsonl.gz
 phase "english": a character-bigram model of Indonesian law text (learned from those lines) scores every stored Indra line of the
   scanned pages and every digital line; lines far less likely than Indonesian are English candidates -> english_scan.jsonl.gz
Selection by statistics of characters only: no word lists."""
import os
import json, glob, gzip, sys, math, random, collections, unicodedata
import numpy as np
OUT = os.environ['DHARMA_OUT'] + '/'
ex = json.load(open('exclude.json')); EB, EF, ES = set(ex['bpk_ids']), set(ex['file_ids']), set(ex['sha256'])
pats = ['pp/regulations/*.json', 'uu-perppu/regulations/*.json', 'perda-historical/batch-*/regulations/*.json', 'archive/*/batch-*/regulations/*.json']
rng = random.Random(7)
def year_of(fid):
    ys = [int(t) for t in fid.split('_') if t.isdigit() and 1900 <= int(t) <= 2030]
    return ys[-1] if ys else None
def records():
    for pat in pats:
        for p in sorted(glob.glob(OUT + pat)):
            try: yield p, json.load(open(p))
            except Exception: pass
def digital_lines(pg):
    c = (pg.get('candidates') or {}).get('poppler') or {}
    t = c.get('text') or ''
    return [' '.join(l.split()) for l in t.split('\n') if l.strip()]
ALPHA = 'abcdefghijklmnopqrstuvwxyz '
def norm(s): return ''.join(ch for ch in unicodedata.normalize('NFKD', s.lower()) if ch in ALPHA)
def idx(s): return np.array([ALPHA.index(c) for c in s], dtype=np.int64)

phase = sys.argv[1]
if phase == 'text':
    corp = []; n = 0; bi = np.ones((27, 27))
    for p, r in records():
        for f in r.get('files', []):
            y = year_of(f['id'])
            if f.get('format') != 'pdf' or y is None or f['bpk_id'] in EB or f['id'] in EF or f['sha256'] in ES: continue
            pgs = [pg for pg in f.get('pages', []) if pg.get('tier') == 1 and (pg.get('raster_axis_coverage') or 0) < 0.15]
            rng.shuffle(pgs)
            took = 0
            for pg in pgs[:4]:
                L = [l for l in digital_lines(pg) if 8 <= len(l) <= 110]
                rng.shuffle(L)
                for l in L[:14]:
                    corp.append(dict(file_id=f['id'], bpk_id=f['bpk_id'], year=y, page=pg['page'], text=l)); took += 1
                    s = norm(l)
                    if len(s) > 3: a = idx(s); np.add.at(bi, (a[:-1], a[1:]), 1)
        n += 1
        if n % 500 == 0: print(n, len(corp), flush=True)
    with gzip.open('synth_text.jsonl.gz', 'wt') as o:
        for c in corp: o.write(json.dumps(c, ensure_ascii=False) + '\n')
    np.save('bigram_counts.npy', bi); print('lines', len(corp), 'laws', len({c['file_id'] for c in corp}))
else:
    bi = np.load('bigram_counts.npy'); lp = np.log(bi / bi.sum(1, keepdims=True))
    def score(l):
        s = norm(l)
        if len(s) < 25: return None
        a = idx(s); return float(lp[a[:-1], a[1:]].mean())
    # calibrate on the Indonesian lines themselves
    ref = [score(c['text']) for c in map(json.loads, gzip.open('synth_text.jsonl.gz', 'rt'))]
    ref = sorted(x for x in ref if x is not None); thr = ref[int(len(ref) * 0.005)]
    print('threshold (0.5th percentile of Indonesian digital lines)', thr, flush=True)
    n = 0
    with gzip.open('english_scan.jsonl.gz', 'wt') as o:
        for p, r in records():
            for f in r.get('files', []):
                y = year_of(f['id'])
                if f.get('format') != 'pdf' or y is None or f['bpk_id'] in EB or f['id'] in EF or f['sha256'] in ES: continue
                for pg in f.get('pages', []):
                    out = []
                    if pg.get('tier') in (2, 3) and pg.get('lines'):
                        for i, l in enumerate(pg['lines']):
                            sc = score(l.get('text', ''))
                            if sc is not None and sc < thr and l.get('conf', 0) >= 0.9: out.append(i)
                        kind = 'scan'
                    elif pg.get('tier') == 1:
                        D = digital_lines(pg); kind = 'digital'
                        for i, l in enumerate(D):
                            sc = score(l)
                            if sc is not None and sc < thr: out.append(i)
                    else: continue
                    if len(out) >= 5:
                        o.write(json.dumps(dict(rec=p[len(OUT):], file_id=f['id'], bpk_id=f['bpk_id'], year=y, page=pg['page'], kind=kind, tier=pg.get('tier'),
                                                n=len(out), cov=pg.get('raster_axis_coverage'), idx=out[:60])) + '\n')
            n += 1
            if n % 1000 == 0: print(n, flush=True)
