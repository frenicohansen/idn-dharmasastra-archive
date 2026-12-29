"""Read the disputed digit lines with the pipeline's second reader (PP-OCRv5 Latin) and apply the take-the-number rule.
  second_check.py JOBS.json OUT.json
JOBS: pages as {png, lines (stored stock lines, box+text), disputed [{id, box, stock, mix}]}. PP_PKG is the directory that holds the
package `ppk` (second_reader.py, orientation.py, indra_worker.py, data/pp_latin_chars.json from ocr/ of feat/dataset-builder, with the
page-turn fix) and PP_MODEL the ONNX file. Run: uv run --no-project --with onnxruntime --with numpy --with opencv-python-headless python second_check.py ...
Rule: the mix line's numbers are taken when its ordered numbers equal the second reader's; otherwise stock stays and the line is unsettled."""
import json, os, sys
sys.path.insert(0, os.environ['PP_PKG'])
import cv2
from ppk import second_reader as sr

jobs = json.load(open(sys.argv[1]))
reader = sr.SecondReader(__import__('pathlib').Path(os.environ['PP_MODEL']), threads=2, sha256=sr.MODEL_SHA256)
out = []
for j in jobs:
    gray = cv2.imread(j['png'], cv2.IMREAD_GRAYSCALE)
    read = sr.read_page(reader, gray, j['lines'])
    for d in j['disputed']:
        idx = next(i for i, l in enumerate(j['lines']) if l['box'] == d['box'])
        pp = read.get(idx, {}).get('text', '')
        mix, stock, ppn = sr.numbers(d['mix']), sr.numbers(d['stock']), sr.numbers(pp)
        out.append(dict(id=d['id'], test=j['test'], k=j['k'], pp=pp, mix_numbers=mix, stock_numbers=stock, pp_numbers=ppn,
                        take_mix=(mix == ppn), pp_is_stock=(stock == ppn)))
    print(j['test'], j['k'], len(out), flush=True)
json.dump(out, open(sys.argv[2], 'w'), indent=1)
