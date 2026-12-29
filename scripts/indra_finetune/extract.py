"""Cut lines out of scanned pages. Input: jobs.json, a list of {file_id, url, sha, page, lines: [{id, box}]} (boxes in pixels of a 300 dpi render, as stored).
Downloads each PDF once (3 at a time, own directory, SHA-256 checked, deleted afterwards), renders the page with pdftoppm and writes per line:
  OUT/png/<id>.png          the tight crop (what a human reads)
  OUT/win/<id>.npy          the 96 px window indra_ocr feeds the recognizer, cut from the page (page context)
  OUT/iso/<id>.npy          the window cut from the tight crop alone (the isolated protocol of the earlier frozen eval)
Run: uv run --offline --no-project --with indra-ocr==1.3.1 --with pillow python extract.py jobs.json OUT"""
import hashlib, html, json, os, re, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from indra_ocr.rec_preproc import crop_line
jobs = json.load(open(sys.argv[1])); OUT = Path(sys.argv[2]); TMP = Path('/tmp/dharmasastra-triage/indra-ft/dl')
NO_ISO = bool(os.environ.get('NO_ISO'))
for d in ('png', 'pad', 'win', 'layer') + (() if NO_ISO else ('iso',)): (OUT / d).mkdir(parents=True, exist_ok=True)
by_file = {}
for j in jobs: by_file.setdefault((j['file_id'], j['url'], j['sha']), []).append(j)

def fetch(url, dest):
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (research; law-ocr)'})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, 'wb') as f: shutil.copyfileobj(r, f)
            return True
        except Exception as e:
            time.sleep(5 * (k + 1)); err = e
    print('download failed', url, err, flush=True); return False

def one(item):
    (fid, url, sha), js = item
    done = all((OUT / 'pad' / f"{l['id']}.png").exists() for j in js for l in j['lines'])
    if done: return fid, 'cached'
    d = TMP / fid; d.mkdir(parents=True, exist_ok=True); pdf = d / 'x.pdf'
    try:
        if not fetch(url, pdf): return fid, 'download'
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != sha: return fid, 'sha-mismatch'
        for j in js:
            base = d / f"p{j['page']}"
            subprocess.run(['pdftoppm', '-r', '300', '-f', str(j['page']), '-l', str(j['page']), '-gray', '-png', '-singlefile', str(pdf), str(base)], check=True, capture_output=True, timeout=300)
            page = np.array(Image.open(str(base) + '.png').convert('L'))
            words = []
            try:     # the PDF's own text layer (another reader's work), words with boxes, in render pixels
                bb = subprocess.run(['pdftotext', '-bbox', '-f', str(j['page']), '-l', str(j['page']), str(pdf), '-'], capture_output=True, timeout=120).stdout.decode('utf-8', 'replace')
                pw = float(re.search(r'<page width="([\d.]+)"', bb).group(1)); sc = page.shape[1] / pw
                words = [(float(a) * sc, float(b) * sc, float(c) * sc, float(e) * sc, html.unescape(t)) for a, b, c, e, t in
                         re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>', bb)]
            except Exception:
                words = []
            for l in j['lines']:
                x0, y0, x1, y1 = [float(v) for v in l['box']]
                H, W = page.shape
                tight = page[max(0, int(y0)):min(H, int(y1) + 1), max(0, int(x0)):min(W, int(x1) + 1)]
                if tight.size == 0: continue
                Image.fromarray(tight).save(OUT / 'png' / f"{l['id']}.png")
                hh = y1 - y0; px0, px1, py0, py1 = int(x0 - 0.35 * hh), int(x1 + 0.35 * hh), int(y0 - 0.15 * hh), int(y1 + 0.15 * hh)
                padded = np.full((py1 - py0, px1 - px0), 255, np.uint8)       # what the recognizer's window shows at the sides, at page resolution
                sx0, sy0, sx1, sy1 = max(0, px0), max(0, py0), min(W, px1), min(H, py1)
                padded[sy0 - py0:sy1 - py0, sx0 - px0:sx1 - px0] = page[sy0:sy1, sx0:sx1]
                Image.fromarray(padded).save(OUT / 'pad' / f"{l['id']}.png")
                inside = sorted((w for w in words if x0 - 3 <= (w[0] + w[2]) / 2 <= x1 + 3 and y0 <= (w[1] + w[3]) / 2 <= y1), key=lambda w: w[0])
                (OUT / 'layer' / f"{l['id']}.txt").write_text(' '.join(w[4] for w in inside), encoding='utf-8')
                np.save(OUT / 'win' / f"{l['id']}.npy", (crop_line(page, l['box'], 32, window=3) * 255).round().astype(np.uint8))
                h, w = tight.shape
                if not NO_ISO: np.save(OUT / 'iso' / f"{l['id']}.npy", (crop_line(tight, [0, 0, w - 1, h - 1], 32, window=3) * 255).round().astype(np.uint8))
        return fid, 'ok'
    except Exception as e:
        return fid, f'error {e!r}'[:200]
    finally:
        shutil.rmtree(d, ignore_errors=True)

with ThreadPoolExecutor(3) as ex:
    for k, (fid, st) in enumerate(ex.map(one, list(by_file.items()))):
        print(k + 1, len(by_file), fid, st, flush=True)
