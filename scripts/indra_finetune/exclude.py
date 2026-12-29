"""Collect every law (bpk_id, file_id, source sha256) that sits in an evaluation set or a set another worker froze.
Walks the JSON files of those sets and reads the keys bpk_id/bpk/file_id/file/sha256/source_sha256 and the *_bpk_ids lists."""
import os
import json, glob, sys, re
from pathlib import Path
W = Path(os.environ['DHARMA_OUT'] + '/.work')
REPO = Path(__file__).resolve().parents[2]
FILES = (list(W.glob('training/eval/*.json')) + list(W.glob('training/archive-holdout.json')) + list(W.glob('second-reader/lines-*.json'))
         + list(W.glob('lm-check/*.json')) + list(W.rglob('ideas-antigravity/**/*.json')) + [REPO/'docs/examples/unseen-full-page-eval.json']
         + list(W.glob('training/data/*.json')) * 0)
ids, files, shas = set(), set(), set()
def walk(x, key=None):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ('bpk_id', 'bpk') and isinstance(v, int): ids.add(v)
            elif k in ('file_id', 'file', 'id') and isinstance(v, str) and re.fullmatch(r'[a-z0-9-]+_\d+[a-z0-9_]*', v): files.add(v)
            elif k in ('sha256', 'source_sha256') and isinstance(v, str) and len(v) == 64: shas.add(v)
            elif k.endswith('bpk_ids') and isinstance(v, list): ids.update(i for i in v if isinstance(i, int))
            else: walk(v, k)
    elif isinstance(x, list):
        for v in x: walk(v, key)
used = []
for f in FILES:
    try: walk(json.loads(Path(f).read_bytes())); used.append(str(f))
    except Exception as e: print('skip', f, e, file=sys.stderr)
# any other text file of those sets (tsv, jsonl, md, py, log): file ids by their shape, which is structural, not a word list
FID = re.compile(r'\b[a-z][a-z0-9-]*_\d+(?:_\d+)?_(?:1[89]\d\d|20\d\d)\b')
for d in (W/'ideas-antigravity', W/'lm-check', W/'training/eval'):
    for f in d.rglob('*'):
        if f.is_file() and f.suffix in ('.tsv', '.jsonl', '.md', '.txt', '.py', '.log', '.csv') and f.stat().st_size < 50e6:
            files.update(FID.findall(f.read_text(errors='ignore'))); used.append(str(f))
for f in (W/'second-reader').glob('*.tsv'):
    files.update(FID.findall(f.read_text(errors='ignore')))
out = dict(bpk_ids=sorted(ids), file_ids=sorted(files), sha256=sorted(shas), sources=used)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(len(ids), 'bpk ids', len(files), 'file ids', len(shas), 'sha', len(used), 'files read')
