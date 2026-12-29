"""Score synthetic shards with stock rec.onnx: CER by profile/kind. calib_synth.py MODEL.onnx SHARD..."""
import os
import sys, json, numpy as np, onnxruntime as ort, collections, unicodedata
sys.path.insert(0, 'scripts'); from data_io import read_shard
meta = json.load(open(os.environ['INDRA_TINY_DIR'] + '/meta.json'))
V = meta['vocab']; chars = V['chars'] if isinstance(V, dict) and 'chars' in V else None
so = ort.SessionOptions(); so.intra_op_num_threads = 2
s = ort.InferenceSession(sys.argv[1], so, providers=['CPUExecutionProvider'])
def edit(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[-1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
acc = collections.defaultdict(lambda: [0, 0]); cers = []
for f in sys.argv[2:]:
    for it in read_shard(f):
        w0 = it['img'].shape[1]; x = np.zeros((1, 1, 96, -(-w0 // 8) * 8), np.float32); x[0, 0, :, :w0] = it['img'] / 255
        ids, lens, _ = s.run(None, {'x': x, 'widths': np.array([w0], dtype=np.int64)})
        hyp, prev = [], 0
        for t in ids[0][:int(lens[0])].tolist():
            if t != prev and t != 0: hyp.append(t)
            prev = t
        ref = it['ids']
        e = edit(hyp, ref); m = it['meta']
        for g in ('all', m['kind'], m.get('profile', '?')): acc[g][0] += e; acc[g][1] += len(ref)
        cers.append(e / max(1, len(ref)))
for g, (e, n) in sorted(acc.items()): print(f'{g:12s} n_chars={n:6d} cer={e / n:.3f}')
c = np.array(cers); print('line CER pct 10/25/50/75/90:', np.percentile(c, [10, 25, 50, 75, 90]).round(3), 'exact', (c == 0).mean().round(3), 'hopeless>0.5', (c > .5).mean().round(3))
