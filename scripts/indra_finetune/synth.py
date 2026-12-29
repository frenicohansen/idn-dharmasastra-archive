"""Synthetic line windows rendered from clean digital law text, with typewriter and old-print fonts and scan damage.
Each sample is a small page block (line above, the line, line below, same font), damaged as a whole, then cut with indra_ocr's own
crop_line(window=3), so the model sees what it sees in production: the line with the ink of its neighbours at the top and bottom.

  synth.py TEXT.jsonl.gz OUTDIR N SEED [--kinds prose=..,digits=..] ; run: uv run --offline --no-project --with indra-ocr==1.3.1 --with pillow python synth.py ...
Kinds are chosen from the text by character statistics (digit share, capital share, roman-numeral letters) - no word lists."""
import gzip, json, os, random, re, sys, math, unicodedata
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).parent))
from indra_ocr.rec_preproc import crop_line
from indra_ocr.vocab import Vocab
from data_io import write_shard
cv2.setNumThreads(1)
EDGE_SHARE = float(os.environ.get('EDGE_SHARE', '0.35'))   # share of rendered lines that get something cut at an edge
HERE = Path(__file__).parent.parent
FONTS = {  # name: (path, family kind, licence)
    'LiberationMono': ('/usr/share/fonts/liberation-mono-fonts/LiberationMono-Regular.ttf', 'type', 'OFL-1.1'),
    'NimbusMono': ('/usr/share/fonts/urw-base35/NimbusMonoPS-Regular.otf', 'type', 'AGPL-3.0+font-exception (URW base35)'),
    'NimbusMonoBold': ('/usr/share/fonts/urw-base35/NimbusMonoPS-Bold.otf', 'type', 'AGPL-3.0+font-exception (URW base35)'),
    'CourierPrime': (str(HERE / 'fonts/CourierPrime-Regular.ttf'), 'type', 'OFL-1.1'),
    'CourierPrimeBold': (str(HERE / 'fonts/CourierPrime-Bold.ttf'), 'type', 'OFL-1.1'),
    'CutiveMono': (str(HERE / 'fonts/CutiveMono-Regular.ttf'), 'type', 'OFL-1.1'),
    'SpecialElite': (str(HERE / 'fonts/SpecialElite-Regular.ttf'), 'type', 'Apache-2.0'),
    'LiberationSerif': ('/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Regular.ttf', 'print', 'OFL-1.1'),
    'LiberationSerifBold': ('/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Bold.ttf', 'print', 'OFL-1.1'),
    'NimbusRoman': ('/usr/share/fonts/urw-base35/NimbusRoman-Regular.otf', 'print', 'AGPL-3.0+font-exception (URW base35)'),
    'NimbusRomanBold': ('/usr/share/fonts/urw-base35/NimbusRoman-Bold.otf', 'print', 'AGPL-3.0+font-exception (URW base35)'),
    'C059': ('/usr/share/fonts/urw-base35/C059-Roman.otf', 'print', 'AGPL-3.0+font-exception (URW base35)'),
    'C059Bold': ('/usr/share/fonts/urw-base35/C059-Bold.otf', 'print', 'AGPL-3.0+font-exception (URW base35)'),
    'IMFellEnglish': (str(HERE / 'fonts/IMFeENrm28P.ttf'), 'print', 'OFL-1.1'),
    'IMFellGreatPrimer': (str(HERE / 'fonts/IMFeGPrm28P.ttf'), 'print', 'OFL-1.1'),
    'OldStandard': (str(HERE / 'fonts/OldStandard-Regular.ttf'), 'print', 'OFL-1.1'),
    'OldStandardBold': (str(HERE / 'fonts/OldStandard-Bold.ttf'), 'print', 'OFL-1.1'),
    'DejaVuSerif': ('/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif.ttf', 'print', 'Bitstream-Vera/DejaVu'),
}
for _n, (_p, _k, _l) in list(FONTS.items()):    # a copy of the font next to the scripts wins over the system path (the Colab package ships them)
    if (HERE / 'fonts' / Path(_p).name).exists(): FONTS[_n] = (str(HERE / 'fonts' / Path(_p).name), _k, _l)
_cache = {}
def font(name, size):
    k = (name, size)
    if k not in _cache: _cache[k] = ImageFont.truetype(FONTS[name][0], size)
    return _cache[k]
_cov = {}
def covers(name, text):
    if name not in _cov:
        f = font(name, 40); bad = bytes(f.getmask('\uffff'))
        _cov[name] = {}
        _cov[name]['bad'] = bad
    f = font(name, 40); c = _cov[name]
    for ch in set(text):
        if ch == ' ': continue
        if ch not in c: c[ch] = bytes(f.getmask(ch)) != c['bad'] or ch == '\uffff'
        if not c[ch]: return False
    return True

from textkinds import kind_of

def draw_line(canvas_w, text, fname, size, rng, typewriter, x0=20):
    """Ink layer (float 0..1) of one line; typewriter fonts get per-character jitter and uneven strike."""
    f = font(fname, size)
    asc, desc = f.getmetrics()
    layer = Image.new('L', (canvas_w, asc + desc + 12), 0)
    d = ImageDraw.Draw(layer)
    if typewriter:
        x = x0
        for ch in text:
            adv = f.getlength(ch)
            d.text((x + rng.uniform(-1.2, 1.2), 4 + rng.uniform(-1.5, 1.5)), ch, font=f, fill=int(255 * rng.uniform(0.55, 1.0)))
            x += adv + rng.uniform(-0.4, 0.4)
    else:
        d.text((x0, 4), text, font=f, fill=255)
    return np.asarray(layer, np.float32) / 255.0

def lowfreq(h, w, rng, scale):
    n = np.random.default_rng(rng.randrange(2**31)).standard_normal((max(2, h // scale + 2), max(2, w // scale + 2))).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)

PROFILES = ['clean', 'mild', 'poor', 'fax', 'photocopy', 'old']
def degrade(ink, rng, profile):
    """ink: float 0..1 [H,W] -> gray uint8 page block, and the parameters used."""
    H, W = ink.shape; P = {'profile': profile}
    nr = np.random.default_rng(rng.randrange(2**31))
    if profile != 'clean' or rng.random() < 0.4:
        if rng.random() < 0.5:
            k = rng.choice([2, 3]); ker = np.ones((k, k), np.uint8)
            ink = cv2.erode(ink, ker) if rng.random() < 0.55 else cv2.dilate(ink, ker); P['morph'] = k
        strength = {'clean': 0.0, 'mild': 0.1, 'poor': 0.28, 'fax': 0.18, 'photocopy': 0.22, 'old': 0.28}[profile]
        if strength:
            patch = lowfreq(H, W, rng, rng.choice([6, 12, 25]))
            ink = ink * np.clip(1 - strength * np.clip(patch - rng.uniform(-0.3, 0.8), 0, 1), 0.2, 1)
            ink = ink * (1 - strength * 0.5 * (nr.random(ink.shape, dtype=np.float32) < 0.05 * strength))   # pinholes in strokes
    sig = {'clean': (0.2, 0.6), 'mild': (0.3, 0.8), 'poor': (0.6, 1.3), 'fax': (0.4, 0.9), 'photocopy': (0.5, 1.1), 'old': (0.5, 1.2)}[profile]
    s = rng.uniform(*sig); ink = cv2.GaussianBlur(ink, (0, 0), s); P['blur'] = round(s, 2)
    if profile in ('poor', 'old', 'photocopy', 'fax') and rng.random() < 0.6:
        f = rng.uniform(0.6, 0.9); sm = cv2.resize(ink, (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA)
        ink = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR); P['down'] = round(f, 2)
    ang = rng.uniform(-0.9, 0.9) if rng.random() < 0.7 else 0.0
    if ang:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0); ink = cv2.warpAffine(ink, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0); P['rot'] = round(ang, 2)
    paper = {'clean': (245, 255), 'mild': (225, 252), 'poor': (185, 240), 'fax': (235, 255), 'photocopy': (215, 250), 'old': (175, 232)}[profile]
    base = rng.uniform(*paper); inkv = rng.uniform(0, {'clean': 40, 'mild': 70, 'poor': 110, 'fax': 50, 'photocopy': 80, 'old': 100}[profile])
    gray = np.full((H, W), base, np.float32)
    stain = {'clean': 0, 'mild': 6, 'poor': 22, 'fax': 4, 'photocopy': 16, 'old': 30}[profile]
    if stain: gray += lowfreq(H, W, rng, rng.choice([20, 40, 80])) * stain * rng.uniform(0.3, 1)
    if profile in ('poor', 'old', 'photocopy') and rng.random() < 0.5:   # show-through of the back side
        back = cv2.GaussianBlur(cv2.flip(ink, 1), (0, 0), 2.5); gray -= back * rng.uniform(8, 40); P['showthrough'] = True
    gray = gray * (1 - ink) + inkv * ink
    noise = {'clean': 1.5, 'mild': 4, 'poor': 11, 'fax': 5, 'photocopy': 9, 'old': 9}[profile]
    gray += nr.standard_normal(gray.shape).astype(np.float32) * rng.uniform(0.3, 1) * noise
    if profile in ('photocopy', 'poor', 'old') and rng.random() < 0.7:     # specks and streaks
        for _ in range(rng.randint(2, 40)):
            cv2.circle(gray, (rng.randrange(W), rng.randrange(H)), rng.choice([1, 1, 2, 3]), rng.uniform(40, 160), -1)
        if rng.random() < 0.25:
            x = rng.randrange(W); cv2.line(gray, (x, 0), (x + rng.randint(-3, 3), H), rng.uniform(120, 200), 1)
    if profile in ('fax', 'photocopy') and rng.random() < 0.7:
        thr = rng.uniform(95, 170); gray = np.where(cv2.GaussianBlur(gray, (0, 0), 0.8) < thr, inkv, base).astype(np.float32); P['binarized'] = round(thr)
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    if rng.random() < {'clean': 0.1, 'mild': 0.4, 'poor': 0.6, 'fax': 0.3, 'photocopy': 0.5, 'old': 0.6}[profile]:
        q = rng.randint(22, 80); ok, buf = cv2.imencode('.jpg', gray, [cv2.IMWRITE_JPEG_QUALITY, q]); gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE); P['jpeg'] = q
    return gray, P

def add_fragment(ink, box, side, rows, y_rows, lh, rng):
    """Ink of something else just outside the line's box, inside the 0.3 x height the recognizer's crop takes at each side, never in the label:
    cut letters of a neighbouring cell, a table rule, a stamp, or leader dots.  Drawn into the block; the box is left alone."""
    x0, y0, x1, y1 = box; h = y1 - y0; Hh, W = ink.shape
    gap = rng.uniform(-3, 0.3 * h); kind = rng.choices(['letters', 'bar', 'stamp', 'dots'], [0.45, 0.3, 0.15, 0.1])[0]
    band = slice(max(0, y_rows[1]), min(Hh, y_rows[1] + lh))
    if kind == 'letters':
        src = rows[rng.choice([0, 2])]; cols = np.nonzero(src.max(axis=0) > 0.3)[0]
        if len(cols) < 40: kind = 'bar'
        else:
            fw = rng.randint(4, 22); c0 = int(rng.choice(cols[:-fw])) if len(cols) > fw else int(cols[0])
            strip = src[:lh, c0:c0 + fw] * rng.uniform(0.6, 1.0)
            xs = int(x0 - gap - fw) if side == 'l' else int(x1 + gap)
            if xs >= 0 and xs + fw <= W: ink[band, xs:xs + fw][:strip.shape[0]] = np.maximum(ink[band, xs:xs + fw][:strip.shape[0]], strip[:ink[band].shape[0]])
            return 'letters'
    if kind == 'bar':
        for _ in range(2 if rng.random() < 0.25 else 1):
            bw = rng.choice([1, 2, 2, 3]); bx = int(x0 - gap - bw - rng.randint(0, 6)) if side == 'l' else int(x1 + gap + rng.randint(0, 6))
            if 0 <= bx and bx + bw <= W: ink[max(0, y0 - rng.randint(2, 10)):min(Hh, y1 + rng.randint(2, 10)), bx:bx + bw] = rng.uniform(0.6, 1.0)
        return 'bar'
    if kind == 'stamp':
        m = np.zeros_like(ink); cx = int(x0 - gap - rng.randint(5, 40)) if side == 'l' else int(x1 + gap + rng.randint(5, 40))
        cv2.ellipse(m, (cx, (y0 + y1) // 2), (rng.randint(30, 70), rng.randint(int(0.7 * h), int(2.2 * h))), rng.uniform(-30, 30), 0, 360, rng.uniform(0.35, 0.8), rng.randint(2, 5))
        lim = int(x0 - gap) if side == 'l' else int(x1 + gap)
        if side == 'l': m[:, lim:] = 0
        else: m[:, :lim] = 0
        np.maximum(ink, m, out=ink); return 'stamp'
    for _ in range(rng.randint(2, 6)):
        px = int(x0 - gap - rng.randint(1, 18)) if side == 'l' else int(x1 + gap + rng.randint(1, 18))
        if 0 <= px < W: cv2.circle(ink, (px, int(y1 - rng.randint(0, 3))), rng.choice([1, 2]), rng.uniform(0.5, 1.0), -1)
    return 'dots'


def render(text, ctx_above, ctx_below, year, rng, edge=False):
    typewriter_era = year < 1990 and rng.random() < 0.65
    names = [n for n, (p, k, l) in FONTS.items() if (k == 'type') == typewriter_era and Path(p).exists()]
    rng.shuffle(names)
    fname = next((n for n in names if covers(n, text + ctx_above + ctx_below)), None)
    if fname is None: return None
    heading_space = False
    size = rng.randint(30, 46) if FONTS[fname][1] == 'print' else rng.randint(30, 44)
    f = font(fname, size); asc, desc = f.getmetrics()
    lpad = 40 if edge else 0           # room left of the line for what a crop of the next cell would take in
    w = int(max(f.getlength(t) for t in (text, ctx_above, ctx_below)) * 1.1) + 70 + (2 * lpad)
    lh = asc + desc + 12
    pitch = int(lh * rng.uniform(1.0, 1.35))
    H = pitch * 2 + lh + 40
    typewriter = FONTS[fname][1] == 'type'
    rows = []
    for k, t in enumerate((ctx_above, text, ctx_below)):
        layer = draw_line(w, t, fname, size, rng, typewriter, x0=20 + lpad + (int(rng.uniform(0, 0.08) * w) if k == 1 and rng.random() < 0.3 else 0))
        rows.append(layer)
    ink = np.zeros((H, w), np.float32); cur = np.zeros_like(ink); y = 20; y_rows = []
    for k, layer in enumerate(rows):
        y_rows.append(y)
        ink[y:y + layer.shape[0]] = np.maximum(ink[y:y + layer.shape[0]], layer)
        if k == 1: cur[y:y + layer.shape[0]] = layer
        y += pitch
    ys, xs = np.nonzero(cur > 0.3)
    if len(xs) == 0: return None
    box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    kinds = []
    if edge:
        for side in ('l', 'r'):
            if rng.random() < (0.6 if side == 'l' else 0.6) or (side == 'r' and not kinds):
                kinds.append(add_fragment(ink, box, side, rows, y_rows, lh, rng))
    return ink, box, dict(font=fname, size=size, licence=FONTS[fname][2], family=FONTS[fname][1], edge=bool(kinds), edge_kinds=kinds)

def main():
    src, outdir, n, seed = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    quotas = dict(prose=0.43, digits=0.28, heading=0.08, roman=0.05, names=0.08, english=0.08)
    for a in sys.argv[5:]:
        if a.startswith('--english='): eng_file = a.split('=', 1)[1]
    rng = random.Random(seed)
    meta = json.load(open(os.environ.get('INDRA_META') or HERE / 'model' / 'meta.json'))
    vocab = Vocab.from_json(meta['vocab'])
    rows = [json.loads(l) for l in gzip.open(src, 'rt')]
    by_kind = {}
    for r in rows:
        t = vocab.normalize(' '.join(r['text'].split()))
        if vocab.encode(t) is None or len(t) < 6: continue
        r['text'] = t; r['kind'] = r.get('kind') or kind_of(t)
        by_kind.setdefault(r['kind'], []).append(r)
    by_law = {}
    for r in rows:
        if 'text' in r and vocab.encode(r['text']): by_law.setdefault((r['file_id'], r['page']), []).append(r)
    print({k: len(v) for k, v in by_kind.items()}, flush=True)
    outdir.mkdir(parents=True, exist_ok=True); items = []; shard = 0
    kinds = list(quotas); weights = [quotas[k] for k in kinds]
    tries = 0
    while len(items) < n and tries < n * 6:
        tries += 1
        kind = rng.choices(kinds, weights)[0]
        if kind not in by_kind: continue
        r = rng.choice(by_kind[kind]); t = r['text']
        if kind == 'heading' and rng.random() < 0.5:     # letter-spaced heading: single spaces between letters, three between words
            t = '   '.join(' '.join(w) for w in t.split())
            if len(t) > 110 or vocab.encode(t) is None: continue
        if kind == 'digits' and rng.random() < 0.5:    # same skeleton (signs, dots, slashes, spacing), other digits
            t = re.sub(r'\d+', lambda mo: ''.join((rng.choice('123456789') if k == 0 and len(mo.group()) > 1 else rng.choice('0123456789')) for k in range(len(mo.group()))), t)
        edge = rng.random() < EDGE_SHARE
        sib = [x for x in by_law.get((r['file_id'], r['page']), []) if x['text'] != t and x['kind'] in ('prose', 'names', 'digits')]
        if len(sib) < 2: sib = by_kind['prose']
        above = rng.choice(sib)['text']; below = rng.choice(sib)['text']
        if rng.random() < 0.08: below = ''          # last line of a block: nothing below
        profile = rng.choices(PROFILES, [0.12, 0.2, 0.3, 0.1, 0.15, 0.13])[0]
        out = render(t, above, below, r['year'], rng, edge=edge)
        if out is None: continue
        ink, box, info = out
        gray, P = degrade(ink, rng, profile)
        win = crop_line(gray, box, 32, window=3)
        ids = vocab.encode(t)
        items.append(dict(img=(win * 255).round().astype(np.uint8), ids=ids,
                          meta=dict(source='synthetic', kind=kind, text=t, file_id=r['file_id'], bpk_id=r['bpk_id'], year=r['year'], **info, **P)))
        if len(items) % 500 == 0:
            print(len(items), flush=True)
    rng.shuffle(items)
    for k in range(0, len(items), 500):
        write_shard(outdir / f'synth-{seed}-{k // 500:03d}.npz', items[k:k + 500])
    print('written', len(items), 'items')

if __name__ == '__main__':
    main()
