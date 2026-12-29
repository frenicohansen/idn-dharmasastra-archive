"""Line-set readings of stock, run 2, weight mixes and probability averages, from the same windows (testF protocol: page context window, 2 threads).
  combine_lines.py logits SET MODEL.onnx OUT.npz         run a recognizer once on every window of SET (testF | test), keep the per-frame probabilities
  combine_lines.py decode OUT.json SPEC... --logits A.npz B.npz   greedy-decode a mix of the stored probabilities: SPEC = 'a:W' mixes the two, p = (1-W)*A + W*B
Readings go to the testf.py compare format {readings: {id: text}}."""
import json, os, sys, unicodedata
import numpy as np
from pathlib import Path
ROOT = Path(os.environ.get('INDRA_FT_WORK', '.'))
sys.path.insert(0, str(Path(__file__).parent))
norm = lambda s: ' '.join(unicodedata.normalize('NFC', s).split())
chars = lambda: json.loads(json.loads(Path(os.environ['INDRA_TINY_DIR'], 'meta.json').read_text())['vocab'])['chars']

def ids_of(setname):
    if setname == 'testF':
        meta = {m['id']: m for m in json.load(open(ROOT / 'testF/meta.json'))}; groups = json.load(open(ROOT / 'testF/groups.json'))
        return {i: ROOT / meta[i]['dir'] / 'win' / f'{i}.npy' for i in sorted(groups)}
    if setname == 'test':
        import glob
        lab = dict(l.rstrip('\n').split('\t', 1) for l in open(ROOT / 'test/labels.frozen.tsv', encoding='utf-8') if '\t' in l)
        out = {}
        for i in sorted(lab):
            for d in ('test/a/win', 'test/e/win'):
                if (ROOT / d / f'{i}.npy').exists(): out[i] = ROOT / d / f'{i}.npy'; break
        return out
    raise SystemExit('unknown set')

def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

def run_logits(setname, model, out):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 2; sess = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
    res = {}
    for i, p in ids_of(setname).items():
        w = np.load(p)
        ids, lens, lg = sess.run(None, {'x': w[None, None].astype(np.float32) / 255.0, 'widths': np.array([w.shape[1]], np.int64)})
        res[i] = softmax(lg[0, :int(lens[0])]).astype(np.float16)
    np.savez_compressed(out, **res); print(len(res), 'lines')

def greedy(p):
    best = p.argmax(-1); o, prev, CH = [], 0, chars()
    for t in best:
        if t != prev and t != 0: o.append(CH[t - 1])
        prev = t
    return norm(''.join(o)), float(p.max(-1)[best != 0].mean()) if (best != 0).any() else 0.0

def decode(out, specs, files):
    A, B = np.load(files[0]), np.load(files[1]); res = {}
    for s in specs:
        w = float(s.split(':')[1]); name = s
        res[name] = {i: greedy((1 - w) * A[i].astype(np.float32) + w * B[i].astype(np.float32))[0] for i in A.files}
    for name, r in res.items():
        json.dump(dict(model=name, readings=r), open(f'{out}.{name.replace(":", "_")}.json', 'w'), ensure_ascii=False)

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'logits': run_logits(a[1], a[2], a[3])
    else: k = a.index('--logits'); decode(a[1], a[2:k], a[k + 1:])
