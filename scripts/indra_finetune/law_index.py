"""Index of every file of every stored record: file_id, bpk_id, sha256. One pass; used to expand an exclusion list by all three keys.
  law_index.py OUT.jsonl.gz"""
import json, glob, gzip, os, sys
OUT = os.environ['DHARMA_OUT'] + '/'
pats = ['pp/regulations/*.json', 'uu-perppu/regulations/*.json', 'perda-historical/batch-*/regulations/*.json', 'archive/*/batch-*/regulations/*.json']
n = 0
with gzip.open(sys.argv[1], 'wt') as out:
    for pat in pats:
        for p in sorted(glob.glob(OUT + pat)):
            try: r = json.load(open(p))
            except Exception: continue
            for f in r.get('files', []):
                if f.get('id') is None: continue
                out.write(json.dumps(dict(file_id=f['id'], bpk_id=f.get('bpk_id'), sha=f.get('sha256'), rec=p[len(OUT):])) + '\n'); n += 1
print(n, 'files')
