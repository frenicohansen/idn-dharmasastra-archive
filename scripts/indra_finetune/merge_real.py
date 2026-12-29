"""Merge real-line shard directories into one train set and one validation shard, split by law.
  merge_real.py OUTDIR DIR [DIR ...]   every DIR holds *-NNN.npz (train) and *-val.npz. Validation = all val shards; a law (bpk_id) that is in any
  validation shard has none of its lines in train; the same (file_id, text) line is kept once. Lines without an 'edge' flag get one from the margin ink."""
import glob, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data_io import read_shard, write_shard
from edge_ink import edge_score
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
tr, va = [], []
for d in sys.argv[2:]:
    for f in sorted(glob.glob(d + '/*.npz')):
        (va if f.endswith('-val.npz') else tr).extend(read_shard(f))
val_laws = {s['meta']['bpk_id'] for s in va}
seen, keep = set(), []
for s in va + [s for s in tr if s['meta']['bpk_id'] not in val_laws]:
    m = s['meta']; k = (m['file_id'], m['text'])
    if k in seen: continue
    seen.add(k)
    if 'edge' not in m: m['edge'] = max(edge_score(s['img'])) >= 0.04
    keep.append(s)
ids_val = {id(s) for s in va}
va = [s for s in keep if id(s) in ids_val]; tr = [s for s in keep if id(s) not in ids_val]
for k in range(0, len(tr), 600): write_shard(out / f'real-{k // 600:03d}.npz', tr[k:k + 600])
write_shard(out / 'real-val.npz', va)
print('train', len(tr), 'val', len(va), 'val laws', len(val_laws))
