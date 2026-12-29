"""Run stock indra_ocr tiny on the frozen eval crops; record every rec.onnx call (input, widths, ids, lengths, logits) and the text.
Usage: dump_reference.py OUT.npz [MODEL_DIR]  (run with: uv run --offline --no-project --with indra-ocr==1.3.1 python ...)"""
import os
import json, sys, numpy as np
from pathlib import Path
from PIL import Image
import indra_ocr as indra

ROOT = Path(os.environ['DHARMA_OUT'] + '/.work/training')
rows = json.loads((ROOT/'eval/evaluation.json').read_bytes())
rows = [r for r in rows if r['status'] == 'readable']
engine = indra.load(path=sys.argv[2] if len(sys.argv) > 2 else None, variant='tiny', threads=2, math=False, mode='ocr').ocr
real = engine.rec
calls = []
class Spy:
    def __getattr__(self, k): return getattr(real, k)
    def run(self, names, feed, *a, **k):
        out = real.run(names, feed, *a, **k)
        calls.append((names, feed, out))
        return out
engine.rec = Spy()
texts, confs, owner = [], [], []
for r in rows:
    im = np.array(Image.open(ROOT/r['crop']).convert('L'))
    h, w = im.shape
    n0 = len(calls)
    t, c = engine.recognize(im, np.array([[0, 0, w-1, h-1]], dtype=np.float32))[0][:2]
    texts.append(t); confs.append(c); owner.append((r['id'], n0, len(calls)))
arrs = {}
for i, (names, feed, out) in enumerate(calls):
    arrs[f'x{i}'] = feed['x']; arrs[f'w{i}'] = feed['widths']
    for n, o in zip(names, out): arrs[f'{n}{i}'] = o
np.savez_compressed(sys.argv[1], n=len(calls), **arrs)
json.dump({'rows': [{'id': r['id'], 'text': t, 'conf': c, 'calls': [a, b]} for r, t, c, (_, a, b) in zip(rows, texts, confs, owner)], 'names': calls[0][0]},
          open(sys.argv[1] + '.json', 'w'), ensure_ascii=False)
print(len(rows), 'lines', len(calls), 'rec calls', calls[0][0], calls[0][1]['x'].shape)
