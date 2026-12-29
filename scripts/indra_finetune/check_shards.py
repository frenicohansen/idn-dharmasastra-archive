"""Stop when a law that must stay out of training is in finished data.
  check_shards.py EXCLUDE.json ... -- FILE ...        FILE: .npz shard (meta per line), .json list of rows, or .jsonl(.gz) text corpus (a row per line)
A line is a hit when its file_id, bpk_id or the sha256 of its file is on an exclusion list or shares a key with a file that is (excl.py).
Exit 1 with the offending laws when there is a hit, 0 when every line is clean. A line without file_id and bpk_id also fails: it cannot be checked."""
import gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import excl

def rows(path):
    if path.endswith('.npz'):
        import numpy as np
        z = np.load(path); yield from json.loads(bytes(z['meta']).decode())
    elif path.endswith('.json'):
        yield from json.load(open(path))
    else:
        for l in gzip.open(path, 'rt') if path.endswith('.gz') else open(path):
            if l.strip(): yield json.loads(l)

def check(X, files):
    hits, unknown, n = {}, 0, 0
    for f in files:
        for r in rows(f):
            n += 1
            if r.get('file_id') is None and r.get('bpk_id') is None: unknown += 1; continue
            if X.has(r.get('file_id'), r.get('bpk_id')): hits.setdefault((r.get('file_id'), r.get('bpk_id')), set()).add(Path(f).name)
    return n, hits, unknown

if __name__ == '__main__':
    a = sys.argv[1:]; k = a.index('--')
    X = excl.load(*a[:k]); n, hits, unknown = check(X, a[k + 1:])
    print(f'{n} lines read from {len(a) - k - 1} files; {len(hits)} excluded laws found, {unknown} lines without a law id')
    for (fid, b), names in sorted(hits.items(), key=str): print('  HIT', fid, b, sorted(names)[:3])
    sys.exit(1 if hits or unknown else 0)
