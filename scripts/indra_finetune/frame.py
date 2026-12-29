"""Sampling frame: one row per scanned page (raster coverage >= 0.72) of a non-excluded law that has stored Indra lines."""
import os
import json, glob, gzip, sys, statistics
OUT = os.environ['DHARMA_OUT'] + '/'
ex = json.load(open(sys.argv[1]))
EB, EF, ES = set(ex['bpk_ids']), set(ex['file_ids']), set(ex['sha256'])
pats = ['pp/regulations/*.json', 'uu-perppu/regulations/*.json', 'perda-historical/batch-*/regulations/*.json', 'archive/*/batch-*/regulations/*.json']
n = skipped = 0
with gzip.open(sys.argv[2], 'wt') as out:
    for pat in pats:
        for p in sorted(glob.glob(OUT + pat)):
            try: r = json.load(open(p))
            except Exception: continue
            for f in r.get('files', []):
                if f.get('format') != 'pdf' or not f.get('archive_url'): continue
                ys = [int(t) for t in f['id'].split('_') if t.isdigit() and 1900 <= int(t) <= 2030]
                if not ys: continue
                year = ys[-1]
                if f['bpk_id'] in EB or f['id'] in EF or f['sha256'] in ES: skipped += 1; continue
                for pg in f.get('pages', []):
                    cov = pg.get('raster_axis_coverage'); L = pg.get('lines') or []
                    if len(L) < 3 or pg.get('tier') not in (2, 3): continue
                    cov = cov or 0.0
                    cs = [l['conf'] for l in L if 'conf' in l]
                    out.write(json.dumps(dict(rec=p[len(OUT):], file_id=f['id'], bpk_id=f['bpk_id'], sha=f['sha256'], url=f['archive_url'], year=year,
                              page=pg['page'], tier=pg.get('tier'), cov=cov, n=len(L), conf=round(statistics.fmean(cs), 4) if cs else None,
                              low=sum(c < 0.9 for c in cs), pages=f.get('page_count'))) + '\n'); n += 1
print(n, 'pages;', skipped, 'files skipped as excluded')
