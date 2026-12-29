"""Contact sheets of line crops for reading: sheet.py DIR OUTDIR PER_SHEET [ids.txt] [--label labels.tsv] — each line under its id (and, with --label, its proposed text)."""
import os, sys, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
d, out, per = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
rest = sys.argv[4:]
labels = {}
if '--label' in rest:
    i = rest.index('--label'); labels = dict(l.rstrip('\n').split('\t', 1) for l in open(rest[i + 1], encoding='utf-8') if '\t' in l); rest = rest[:i] + rest[i + 2:]
ids = [l.split()[0] for l in open(rest[0])] if rest else sorted(p.stem for p in (d / 'png').glob('*.png'))
out.mkdir(parents=True, exist_ok=True)
font = ImageFont.truetype('/usr/share/fonts/liberation-mono/LiberationMono-Regular.ttf', 22) if Path('/usr/share/fonts/liberation-mono/LiberationMono-Regular.ttf').exists() else ImageFont.load_default()
for s in range(0, len(ids), per):
    chunk = ids[s:s + per]; ims = []
    for i in chunk:
        im = Image.open(d / os.environ.get('SHEET_SUB', 'png') / f'{i}.png').convert('L'); ims.append((i, im))
    W = min(1700, max(im.width for _, im in ims)) + 20
    rows = []; H = 0
    for i, im in ims:
        sc = min(1.0, 1680 / im.width); im2 = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc)))) if sc < 1 else im
        rows.append((i, im2)); H += im2.height + 44 + (30 if labels else 0)
    sheet = Image.new('L', (W, H), 255); dr = ImageDraw.Draw(sheet); y = 0
    for i, im in rows:
        dr.text((6, y + 4), i, fill=90, font=font); y += 28
        if labels: dr.text((100, y - 26), labels.get(i, '')[:150], fill=0, font=font); y += 0
        sheet.paste(im, (10, y)); y += im.height + 6
        dr.line([(0, y), (W, y)], fill=170); y += 4
    sheet.crop((0, 0, W, y)).save(out / f'sheet-{s // per + 1:03d}.png')
print(len(ids), 'lines', (len(ids) + per - 1) // per, 'sheets')
