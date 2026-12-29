"""Rewrite finished shards without the lines of excluded laws (excl.py: file_id, bpk_id, sha256).
  refilter_shards.py OUTDIR EXCLUDE.json ... -- SHARD.npz ...        writes OUTDIR/<name>.npz, prints lines kept and dropped"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import excl
from data_io import read_shard, write_shard
a = sys.argv[1:]; k = a.index('--'); out = Path(a[0]); out.mkdir(parents=True, exist_ok=True); X = excl.load(*a[1:k])
for f in a[k + 1:]:
    items = read_shard(f); keep = [it for it in items if not X.has(it['meta'].get('file_id'), it['meta'].get('bpk_id'))]
    print(Path(f).name, 'kept', len(keep), 'dropped', len(items) - len(keep))
    if keep: write_shard(out / Path(f).name, keep)
