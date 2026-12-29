"""Whole pages through the worker's own page reader with a recognizer that is a weight mix or a probability average.
  combine_page.py read PAGES.json IMGDIR OUTDIR NAME=SPEC [NAME=SPEC ...] [--lm LM.npz LM_SHA256]
SPEC: stock | m:MODELDIR (a model directory in the layout indra_ocr.load(path=) takes; its own det/order files) |
      avg:W:MODELDIR (per-frame probabilities (1-W)*stock + W*MODELDIR's, before decoding; stock detects, reads, orders)
IMGDIR holds NN.ppm (raw PPM as pdftoppm writes it; read through the worker's gray_like_png) or NN.png (that gray page, stored lossless).
Writes OUTDIR/read-NAME.json in the page_run format: per page k, seconds, lines [{box, text, conf, ...}], edits (with --lm).
  combine_page.py png PAGES.json OUTDIR     download, render and store each page as gray NN.png
Run under: uv run --offline --no-project --with indra-ocr==1.3.1 --with pillow --with numpy python combine_page.py read ... with INDRA_WORKER=<path of ocr/indra_worker.py>"""
import importlib.util, json, os, sys, time
from pathlib import Path

def worker():
    spec = importlib.util.spec_from_file_location('indra_worker', os.environ['INDRA_WORKER']); w = importlib.util.module_from_spec(spec)
    sys.modules['indra_worker'] = w; spec.loader.exec_module(w); return w

def load_gray(w, imgdir, k):
    import cv2
    png = imgdir / f'{k:02d}.png'
    return cv2.imread(str(png), cv2.IMREAD_GRAYSCALE) if png.exists() else w.gray_like_png(str(imgdir / f'{k:02d}.ppm'))

def render_png(pages_json, outdir, chunk=6):
    """Download and render the pages (page_run.render: 3 at a time, SHA-256 checked, PDF deleted) and keep only the gray page as NN.png, so the PPMs never pile up."""
    import cv2, shutil, tempfile, page_run
    w = worker(); pages = json.load(open(pages_json)); outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(pages), chunk):
        part = {k: pages[k] for k in range(s, min(s + chunk, len(pages))) if not (outdir / f'{k:02d}.png').exists()}
        if not part: continue
        tmp = Path(tempfile.mkdtemp(dir=outdir)); sub = [part[k] for k in part]
        page_run.render(sub, tmp, tmp / 'pdf')
        for i, k in enumerate(part):
            ppm = tmp / f'{i:02d}.ppm'
            if ppm.exists(): cv2.imwrite(str(outdir / f'{k:02d}.png'), w.gray_like_png(str(ppm)))
        shutil.rmtree(tmp)

def mixing_hook(host_run, other_run, weight):
    """rec.run with the host's probabilities mixed with another recognizer's: ids and logits (log probabilities) of the mix."""
    import numpy as np
    def softmax(z):
        z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)
    def run(output_names, input_feed, run_options=None):
        a = host_run(output_names, input_feed); b = other_run(output_names, input_feed)
        assert list(output_names) == ['ids', 'lengths', 'logits'], output_names
        p = (1 - weight) * softmax(a[2]) + weight * softmax(b[2])
        return [p.argmax(-1).astype(a[0].dtype), a[1], np.log(p + 1e-9).astype(a[2].dtype)]
    return run

def main(a):
    import cv2, indra_ocr
    cv2.setNumThreads(2)
    lm = None
    if '--lm' in a: i = a.index('--lm'); lm = (a[i + 1], a[i + 2]); del a[i:i + 3]
    pages = json.load(open(a[0])); imgdir = Path(a[1]); outdir = Path(a[2]); outdir.mkdir(parents=True, exist_ok=True)
    w = worker(); kw = dict(variant='tiny', threads=2, math=False, furniture=True)
    stock = indra_ocr.load(**kw); convs = {'stock': stock}
    variants = []
    for item in a[3:]:
        name, spec = item.split('=', 1); kind = spec.split(':')[0]
        if kind == 'avg':
            _, wt, path = spec.split(':', 2)
            other = indra_ocr.load(path=path, **kw); variants.append((name, stock, other.ocr.rec.run, float(wt)))
        elif kind == 'm': variants.append((name, indra_ocr.load(path=spec[2:], **kw), None, 0.0))
        else: variants.append((name, stock, None, 0.0))
    lm_model = w.GuidedLM(Path(lm[0]), stock.ocr.vocab, expected_sha256=lm[1]) if lm else None
    res = {name: [] for name, *_ in variants}
    for k, p in enumerate(pages):
        gray = load_gray(w, imgdir, k)
        for name, conv, other_run, wt in variants:
            rec = conv.ocr.rec; orig = rec.run
            if other_run is not None: rec.run = mixing_hook(orig, other_run, wt)
            try:
                t = time.perf_counter(); edits = []
                pg = w.read_page(conv, gray, lm_model=lm_model, edits_out=edits if lm_model else None)
                sec = round(time.perf_counter() - t, 3)
            finally: rec.run = orig
            res[name].append(dict(k=k, file_id=p['file_id'], page=p['page'], seconds=sec, lines=pg['lines'], edits=edits))
        print(k, {n: res[n][-1]['seconds'] for n in res}, flush=True)
    for name, r in res.items(): json.dump(r, open(outdir / f'read-{name}.json', 'w'), ensure_ascii=False)

if __name__ == '__main__':
    if sys.argv[1] == 'read': main(sys.argv[2:])
    elif sys.argv[1] == 'png': render_png(sys.argv[2], sys.argv[3])
