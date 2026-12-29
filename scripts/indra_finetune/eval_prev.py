"""End to end through indra_ocr: read the earlier worker's 288 frozen eval lines (tight crop = page) with a model directory.
  eval_prev.py MODEL_DIR|stock OUT.json   (uv run --offline --no-project --with indra-ocr==1.3.1 --with pillow python ...)
The earlier eval's laws are excluded from the fine-tune data, so this is a second held-out set (labels by the earlier worker)."""
import os
import json, sys, unicodedata, numpy as np
from pathlib import Path
from PIL import Image
import indra_ocr as indra
ROOT = Path(os.environ['DHARMA_OUT'] + '/.work/training')
rows = [r for r in json.loads((ROOT / 'eval/evaluation.json').read_bytes()) if r['status'] == 'readable']
engine = indra.load(path=None if sys.argv[1] == 'stock' else sys.argv[1], variant='tiny', threads=2, math=False, mode='ocr').ocr
norm = lambda s: ' '.join(unicodedata.normalize('NFC', s).split())
def edit(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[-1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
res = {}; errs = chars = exact = 0
for r in rows:
    im = np.array(Image.open(ROOT / r['crop']).convert('L')); h, w = im.shape
    t = engine.recognize(im, np.array([[0, 0, w - 1, h - 1]], dtype=np.float32))[0][0]
    ref = norm(r['text']); hyp = norm(t); e = edit(hyp, ref); errs += e; chars += len(ref); exact += hyp == ref
    res[r['id']] = dict(hyp=hyp, ref=ref, errs=e, year=r['year'], bpk_id=r['bpk_id'], fields=bool(r['fields']))
print(f'{len(rows)} lines  CER {100 * errs / chars:.2f}%  exact {exact}  errors {errs} of {chars}')
json.dump(res, open(sys.argv[2], 'w'), ensure_ascii=False)
