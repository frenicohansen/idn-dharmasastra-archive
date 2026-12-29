"""Smoke-test shard from the earlier worker's synthetic line crops (tight crops used as a page, whole-image box, like the frozen eval)."""
import os
import json, sys, numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, 'scripts')
from indra_ocr.rec_preproc import crop_line
from indra_ocr.vocab import Vocab
from data_io import write_shard
T = Path(os.environ['DHARMA_OUT'] + '/.work/training')
meta = json.load(open(os.environ['INDRA_TINY_DIR'] + '/meta.json'))
vocab = Vocab.from_json(meta['vocab'])
rows = [json.loads(l) for l in open(T/'data/manifest.jsonl')]
rows = [r for r in rows if r['eligible'] and 'synthetic' in r['image']][:48]
items = []
for r in rows:
    im = np.array(Image.open(T/r['image']).convert('L')); h, w = im.shape
    win = crop_line(im, [0, 0, w - 1, h - 1], 32, window=3)
    ids = vocab.encode(r['text'])
    if ids: items.append(dict(img=(win * 255).round().astype(np.uint8), ids=ids, meta=dict(text=r['text'], source='smoke-synthetic')))
write_shard(sys.argv[1], items[:40]); write_shard(sys.argv[2], items[40:])
print(len(items), 'items', items[0]['img'].shape)
