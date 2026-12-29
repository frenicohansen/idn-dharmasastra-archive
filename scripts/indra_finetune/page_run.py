"""Whole pages through the worker's own page reader, one model at a time.
  page_run.py render PAGES.json PPMDIR                      download each PDF (3 at a time, SHA-256 checked, deleted again) and render the page at 300 dpi with pdftoppm
  page_run.py read   PAGES.json PPMDIR OUT.json [MODELDIR] [LM.npz LM_SHA256]
read: MODELDIR holds a recognizer in the layout indra_ocr.load(path=) takes; without it the stock tiny model is read. 2 threads, as Tier 2.
With LM.npz the guarded language-guided edits of the worker are collected too and stored per page under 'edits'.
Run read under: uv run --offline --no-project --with indra-ocr==1.3.1 --with pillow python page_run.py read ..."""
import hashlib, importlib.util, json, os, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def render(pages, ppm, tmp=None):
    ppm.mkdir(parents=True, exist_ok=True); tmp = Path(tmp or '/tmp/dharmasastra-triage/indra-ft/dlpages'); tmp.mkdir(parents=True, exist_ok=True)
    def one(k):
        p = pages[k]; out = ppm / f'{k:02d}.ppm'
        if out.exists(): return k, 'cached'
        pdf = tmp / f'{k:02d}.pdf'
        for a in range(4):
            try:
                req = urllib.request.Request(p['url'], headers={'User-Agent': 'Mozilla/5.0 (research; law-ocr)'})
                with urllib.request.urlopen(req, timeout=120) as r, open(pdf, 'wb') as f: shutil.copyfileobj(r, f)
                break
            except Exception as e: time.sleep(5 * (a + 1))
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != p['sha']: pdf.unlink(); return k, 'sha mismatch'
        subprocess.run(['pdftoppm', '-r', '300', '-f', str(p['page']), '-l', str(p['page']), '-singlefile', str(pdf), str(ppm / f'{k:02d}')], check=True)
        pdf.unlink(); return k, 'ok'
    with ThreadPoolExecutor(3) as ex:
        for k, s in ex.map(one, range(len(pages))): print(k, s, flush=True)

def read(pages, ppm, out, model, lm, lm_sha):
    import cv2, indra_ocr
    cv2.setNumThreads(2)
    spec = importlib.util.spec_from_file_location('indra_worker', os.environ['INDRA_WORKER']); w = importlib.util.module_from_spec(spec); sys.modules['indra_worker'] = w; spec.loader.exec_module(w)
    kw = dict(variant='tiny', threads=2, math=False, furniture=True)
    conv = indra_ocr.load(path=model, **kw) if model else indra_ocr.load(**kw)
    lm_model = w.GuidedLM(Path(lm), conv.ocr.vocab, expected_sha256=lm_sha) if lm else None
    res = []
    for k, p in enumerate(pages):
        t = time.perf_counter(); edits = []
        pg = w.read_page(conv, str(ppm / f'{k:02d}.ppm'), lm_model=lm_model, edits_out=edits if lm_model else None)
        res.append(dict(k=k, file_id=p['file_id'], page=p['page'], seconds=round(time.perf_counter() - t, 2), lines=pg['lines'], edits=edits))
        print(k, res[-1]['seconds'], 's', len(pg['lines']), 'lines', flush=True)
    json.dump(res, open(out, 'w'), ensure_ascii=False)

if __name__ == '__main__':
    a = sys.argv[1:]; pages = json.load(open(a[1])); ppm = Path(a[2])
    if a[0] == 'render': render(pages, ppm)
    else: read(pages, ppm, a[3], a[4] if len(a) > 4 and a[4] != '-' else None, a[5] if len(a) > 5 else None, a[6] if len(a) > 6 else None)
