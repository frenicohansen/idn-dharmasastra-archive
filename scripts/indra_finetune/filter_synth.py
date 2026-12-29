"""Drop synthetic lines the stock model cannot read at all (greedy CER > LIMIT): a reader trained on them would learn to invent text.
Also sets meta.retain (anchor to the stock reader) for English lines and for clean/mild lines the stock model reads exactly.
  filter_synth.py MODEL.onnx LIMIT OUTDIR SHARD...      (torch; --device cuda on the GPU)"""
import sys, argparse, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data_io import read_shard, write_shard
from indra_torch import IndraRec
from finetune import collate, greedy, edit
ap = argparse.ArgumentParser(); ap.add_argument('onnx'); ap.add_argument('limit', type=float); ap.add_argument('out'); ap.add_argument('shards', nargs='+')
ap.add_argument('--device', default='cpu'); a = ap.parse_args()
dev = torch.device(a.device); net = IndraRec(a.onnx).to(dev).eval(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
kept = tot = 0
for f in a.shards:
    items = read_shard(f); keep = []
    with torch.no_grad():
        for k in range(0, len(items), 16):
            idx = list(range(k, min(k + 16, len(items)))); x, w, *_ = collate(items, idx)
            _, lens, lg = net(x.to(dev), w.to(dev))
            for r, i in zip(greedy(lg.cpu(), lens.cpu()), idx):
                it = items[i]; c = edit(r, it['ids']) / max(1, len(it['ids'])); m = it['meta']; m['stock_cer'] = round(c, 3); tot += 1
                m['retain'] = bool(m['kind'] == 'english' or (m['profile'] in ('clean', 'mild') and c == 0))
                if c <= a.limit: keep.append(it); kept += 1
    write_shard(out / Path(f).name, keep); print(f, len(keep), flush=True)
print('kept', kept, 'of', tot)
