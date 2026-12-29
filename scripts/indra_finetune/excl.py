"""One exclusion rule for every set built for the fine-tune: a file is out when its file_id, its bpk_id or its sha256 is on a list, and so is every
other file with the same bpk_id or the same sha256 (law_index.jsonl.gz holds all files).
  excl.load(extra_json...) -> Excluded with .files (file_ids), .bpk (ints), .sha ; .has(file_id, bpk_id=None, sha=None)
Lists are json files with any of the keys file_ids, bpk_ids, sha256 (or a list of dicts with file_id / bpk_id / sha256 / sha)."""
import gzip, json, os
from pathlib import Path
WORK = Path(__file__).resolve().parent.parent if (Path(__file__).resolve().parent.parent / 'law_index.jsonl.gz').exists() else Path(os.environ.get('INDRA_FT_WORK', '.'))

class Excluded:
    def __init__(self, files, bpk, sha): self.files, self.bpk, self.sha = files, bpk, sha
    def has(self, file_id=None, bpk_id=None, sha=None):
        return (file_id in self.files) or (bpk_id is not None and int(bpk_id) in self.bpk) or (sha is not None and sha in self.sha)

def _read(path):
    d = json.load(open(path)); f, b, s = set(), set(), set()
    if isinstance(d, dict):
        f |= set(d.get('file_ids', [])); b |= {int(x) for x in d.get('bpk_ids', [])}; s |= set(d.get('sha256', []))
        if 'trained_bpk_ids' in d: b |= {int(x) for x in d['trained_bpk_ids']}
    else:
        for m in d:
            if m.get('file_id'): f.add(m['file_id'])
            if m.get('bpk_id') is not None: b.add(int(m['bpk_id']))
            for k in ('sha256', 'sha'):
                if m.get(k): s.add(m[k])
    return f, b, s

def load(*paths, index=None):
    files, bpk, sha = set(), set(), set()
    for p in paths:
        f, b, s = _read(p); files |= f; bpk |= b; sha |= s
    idx = [json.loads(l) for l in gzip.open(index or (WORK / 'law_index.jsonl.gz'), 'rt')]
    changed = True
    while changed:       # a file joins when it shares a key with one already out; repeat until nothing new joins
        changed = False
        for r in idx:
            if r['file_id'] in files and (r['bpk_id'] in bpk and r['sha'] in sha): continue
            if r['file_id'] in files or (r['bpk_id'] is not None and int(r['bpk_id']) in bpk) or r['sha'] in sha:
                if r['file_id'] not in files: files.add(r['file_id']); changed = True
                if r['bpk_id'] is not None and int(r['bpk_id']) not in bpk: bpk.add(int(r['bpk_id'])); changed = True
                if r['sha'] and r['sha'] not in sha: sha.add(r['sha']); changed = True
    return Excluded(files, bpk, sha)
