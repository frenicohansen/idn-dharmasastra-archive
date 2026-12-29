"""Whole-page comparison of two readings (page_run.py read output), judged blind.
  page_diff.py sheets A.json B.json PPMDIR OUTDIR [PER_SHEET]   match lines of A and B by box overlap; every matched pair whose text differs, and every
        line only one reading has, becomes an item: the line crop from the scan and the two readings as X and Y in a random order. Writes
        OUTDIR/sheet-NNN.png, OUTDIR/key.json (item -> which reading is X; keep it away from whoever judges) and OUTDIR/items.json.
  page_diff.py tally OUTDIR VERDICTS.tsv   VERDICTS: item<TAB>verdict lines; verdict is X, Y (that reading is right), = (both wrong or both equal) or ? (cannot read);
        optional 3rd column: words "fixed:damaged" by B relative to A, e.g. 2:0; optional 4th: the same for numbers. Prints the per-reading totals."""
import json, random, sys, difflib
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/liberation-mono-fonts/LiberationMono-Regular.ttf'


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def match(la, lb):
    """Greedy one-to-one by overlap (>= 0.5). Returns pairs (i, j), and the unmatched indices of each side."""
    cand = sorted(((iou(a['box'], b['box']), i, j) for i, a in enumerate(la) for j, b in enumerate(lb)), reverse=True)
    ui, uj, pairs = set(), set(), []
    for s, i, j in cand:
        if s < 0.5: break
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); pairs.append((i, j))
    return sorted(pairs), [i for i in range(len(la)) if i not in ui], [j for j in range(len(lb)) if j not in uj]


def items_of(A, B):
    items = []
    for pa, pb in zip(A, B):
        assert pa['file_id'] == pb['file_id'] and pa['page'] == pb['page']
        pairs, onlya, onlyb = match(pa['lines'], pb['lines'])
        for i, j in pairs:
            ta, tb = pa['lines'][i]['text'], pb['lines'][j]['text']
            if ta != tb:
                bx = [min(u, v) for u, v in zip(pa['lines'][i]['box'], pb['lines'][j]['box'])][:2] + [max(u, v) for u, v in zip(pa['lines'][i]['box'], pb['lines'][j]['box'])][2:]
                items.append(dict(k=pa['k'], box=bx, a=ta, b=tb, kind='diff'))
        for i in onlya: items.append(dict(k=pa['k'], box=pa['lines'][i]['box'], a=pa['lines'][i]['text'], b='', kind='only-a'))
        for j in onlyb: items.append(dict(k=pb['k'], box=pb['lines'][j]['box'], a='', b=pb['lines'][j]['text'], kind='only-b'))
    return items


def words_changed(ta, tb):
    wa, wb = ta.split(), tb.split()
    sm = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    return [(' '.join(wa[i0:i1]), ' '.join(wb[j0:j1])) for op, i0, i1, j0, j1 in sm.get_opcodes() if op != 'equal']


def load_img(ppm, k):
    for ext in ('png', 'ppm'):
        if (ppm / f'{k:02d}.{ext}').exists(): return Image.open(ppm / f'{k:02d}.{ext}').convert('L')
    raise FileNotFoundError(f'{k:02d} in {ppm}')


def sheets(A, B, ppm, out, per=10):
    items = [i for i in items_of(A, B) if i['kind'] != 'diff' or ''.join(c for c in i['a'] if c.isalnum()) != ''.join(c for c in i['b'] if c.isalnum())]
    render(items, ppm, out, per)


def render(items, ppm, out, per=10, seed=11, prefix='P'):
    """Blind sheets of items (dicts k, box, a, b, kind); ids prefix+number, X/Y order random from seed."""
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed); key = {}
    f = ImageFont.truetype(FONT, 20); imgs = {}
    for n, it in enumerate(items):
        it['id'] = f'{prefix}{n:04d}'; it['x_is'] = rng.choice('ab'); key[it['id']] = it['x_is']; it['groups'] = words_changed(it['a'], it['b'])
    for s in range(0, len(items), per):
        part = items[s:s + per]; rows = []
        for it in part:
            if it['k'] not in imgs: imgs[it['k']] = load_img(ppm, it['k'])
            x0, y0, x1, y1 = it['box']; im = imgs[it['k']]
            l, t = min(max(0, int(x0) - 20), im.width - 1), min(max(0, int(y0) - 14), im.height - 1)      # a box can lie partly or wholly outside a rotated page
            crop = im.crop((l, t, max(l + 1, min(im.width, int(x1) + 20)), max(t + 1, min(im.height, int(y1) + 14))))
            if crop.width > 1700: crop = crop.resize((1700, max(1, round(crop.height * 1700 / crop.width))), Image.LANCZOS)
            sw = it['x_is'] == 'b'
            x, y = (it['b'], it['a']) if sw else (it['a'], it['b'])
            gl = '  '.join(f"{n + 1}) X:'{(g[1] if sw else g[0])[:40]}' Y:'{(g[0] if sw else g[1])[:40]}'" for n, g in enumerate(it['groups']))
            rows.append((it['id'], crop, x, y, gl))
        H = sum(r[1].height + 96 for r in rows) + 10
        sheet = Image.new('RGB', (1720, H), 'white'); d = ImageDraw.Draw(sheet); yy = 4
        for iid, crop, x, y, gl in rows:
            d.text((4, yy), iid, fill='gray', font=f); d.text((90, yy), 'X: ' + (x or '(no line)'), fill='black', font=f)
            d.text((90, yy + 22), 'Y: ' + (y or '(no line)'), fill='black', font=f); d.text((90, yy + 44), gl[:200], fill=(160, 0, 0), font=f)
            sheet.paste(crop.convert('RGB'), (4, yy + 70)); yy += crop.height + 96
            d.line((0, yy - 8, 1720, yy - 8), fill='lightgray')
        sheet.save(out / f'sheet-{s // per + 1:03d}.png')
    json.dump(key, open(out / 'key.json', 'w')); json.dump(items, open(out / 'items.json', 'w'), ensure_ascii=False)
    print(len(items), 'items,', (len(items) + per - 1) // per, 'sheets')


def tally(out, verdicts):
    key = json.load(open(out / 'key.json')); items = {i['id']: i for i in json.load(open(out / 'items.json'))}
    t = {r: dict(words=0, nums=0) for r in ('a', 'b')}; n = dict(groups=0, tie=0, unreadable=0); per_page = {}
    for l in open(verdicts):
        p = l.rstrip('\n').split('\t')
        if len(p) < 2 or p[0] not in key: continue
        it = items[p[0]]; vs = p[1].split()
        assert len(vs) == len(it['groups']), (p[0], len(vs), len(it['groups']))
        for v, g in zip(vs, it['groups']):
            n['groups'] += 1; w = max(len(g[0].split()), len(g[1].split())); num = any(c.isdigit() for c in g[0] + g[1])
            if v in ('X', 'Y'):
                r = key[p[0]] if v == 'X' else ('b' if key[p[0]] == 'a' else 'a')   # the reading judged right
                t[r]['words'] += w; t[r]['nums'] += num
                pp = per_page.setdefault(it['k'], dict(a=0, b=0)); pp[r] += w
            elif v == '=': n['tie'] += 1
            else: n['unreadable'] += 1
    print('groups judged', n['groups'], '| both wrong or both right', n['tie'], '| unreadable', n['unreadable'])
    print('A right (B damaged these words):', t['a']['words'], ' numbers:', t['a']['nums'])
    print('B right (B fixed these words):  ', t['b']['words'], ' numbers:', t['b']['nums'])
    print('per page (k: A right / B right):', {k: (v['a'], v['b']) for k, v in sorted(per_page.items())})


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'sheets':
        sheets(json.load(open(sys.argv[2])), json.load(open(sys.argv[3])), Path(sys.argv[4]), Path(sys.argv[5]), int(sys.argv[6]) if len(sys.argv) > 6 else 10)
    else: tally(Path(sys.argv[2]), sys.argv[3])
