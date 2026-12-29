"""Top-up for the frozen test: lines of held-out laws that the training extraction already cut (seeded, laws chosen at random among those extracted).
Those laws leave training (their ids go to OUT/heldout.json, which every later exclusion list includes).
  select_top.py TRAIN_DIR(train2) OUTDIR SEED N_LAWS   -> OUTDIR/jobs.json (ids V#####), OUTDIR/meta.json, OUTDIR/heldout.json
Picks: edge-ink lines (margin ink >= 0.04 in the 7 px side margins, at most 3 per law), pre-1973 digit lines and other pre-1973 lines with Indra confidence <= 0.97."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from edge_ink import edge_score
T, OUT, seed, nl = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); OUT.mkdir(exist_ok=True)
rng = random.Random(seed)
meta = {m['id']: m for m in json.load(open(T / 'meta.json'))}; jobs = json.load(open(T / 'jobs.json'))
have = {j['file_id'] for j in jobs if all((T / 'a' / 'win' / f"{l['id']}.npy").exists() for l in j['lines'])}
laws = sorted({m['bpk_id'] for m in meta.values() if m['file_id'] in have}); rng.shuffle(laws); held = set(laws[:nl])
cand = [m for m in meta.values() if m['file_id'] in have and m['bpk_id'] in held and len(m['stored']) >= 3]
for m in cand:
    l, r = edge_score(np.load(T / 'a' / 'win' / f"{m['id']}.npy")); m['edge'] = max(l, r)
edge = sorted([m for m in cand if m['edge'] >= 0.04], key=lambda m: -m['edge'])
pick, per = [], {}
for m in edge:
    if per.get(m['bpk_id'], 0) < 3: pick.append(m); per[m['bpk_id']] = per.get(m['bpk_id'], 0) + 1
    if len(pick) >= 110: break
chosen = {m['id'] for m in pick}
old = [m for m in cand if m['year'] and m['year'] < 1973 and m['id'] not in chosen and (m['conf'] or 1) <= 0.97]
dig = [m for m in old if m['digit']]; oth = [m for m in old if not m['digit']]; rng.shuffle(dig); rng.shuffle(oth)
pick += dig[:45] + oth[:45]
print('held-out laws', len(held), 'candidates', len(cand), 'edge pool', len(edge), 'picked', len(pick), 'digit', len(dig[:45]), 'old other', len(oth[:45]))
rng.shuffle(pick); new = {}
out_meta = []
for k, m in enumerate(pick, 1):
    new[m['id']] = f'V{k:05d}'; out_meta.append(dict(m, id=new[m['id']], source_id=m['id']))
out_jobs = []
for j in jobs:
    ls = [dict(l, id=new[l['id']]) for l in j['lines'] if l['id'] in new]
    if ls: out_jobs.append(dict(j, lines=ls))
json.dump(out_meta, open(OUT / 'meta.json', 'w'), ensure_ascii=False); json.dump(out_jobs, open(OUT / 'jobs.json', 'w'))
json.dump(dict(bpk_ids=sorted(held), file_ids=sorted(have & {m['file_id'] for m in cand})), open(OUT / 'heldout.json', 'w'))
print('jobs (pages)', len(out_jobs), 'laws', len({m['bpk_id'] for m in out_meta}))
