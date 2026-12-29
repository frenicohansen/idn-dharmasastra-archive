"""Labels for real scanned lines from the agreement of different readers (never from Indra alone).
Readers: Indra tiny (stored reading), PP-OCRv5 Latin on the tight crop, and the PDF's own text layer (words inside the box).
Label = a text two readers give exactly (after NFC and whitespace collapse). Which pair is recorded.  'indra_wrong': the label differs from Indra's reading.
  build_real.py DIR META.json PADDLE.json OUT.json"""
import json, sys, unicodedata
from pathlib import Path
d, meta, pad, out = Path(sys.argv[1]), json.load(open(sys.argv[2])), json.load(open(sys.argv[3])), sys.argv[4]
norm = lambda s: ' '.join(unicodedata.normalize('NFC', s).split())
rows, stats = [], {}
for m in meta:
    i = m['id']
    if not (d / 'png' / f'{i}.png').exists() or i not in pad: continue
    r = dict(indra=norm(m['stored']), paddle=norm(pad[i]['text']), layer=norm((d / 'layer' / f'{i}.txt').read_text(encoding='utf-8')) if (d / 'layer' / f'{i}.txt').exists() else '')
    label = None
    if r['paddle'] and r['paddle'] == r['layer']: label, how = r['paddle'], 'paddle+layer'
    elif r['indra'] and r['indra'] == r['paddle']: label, how = r['indra'], 'indra+paddle'
    elif r['indra'] and r['indra'] == r['layer']: label, how = r['indra'], 'indra+layer'
    else: how = 'none'
    stats[how] = stats.get(how, 0) + 1
    rows.append(dict(id=i, file_id=m['file_id'], bpk_id=m['bpk_id'], year=m['year'], page=m['page'], stratum=m['stratum'], conf=m['conf'], label=label, agree=how,
                     indra_wrong=bool(label) and label != r['indra'], **r))
json.dump(rows, open(out, 'w'), ensure_ascii=False)
print(len(rows), 'lines;', stats, '; labelled', sum(bool(r['label']) for r in rows), '; of them Indra differs:', sum(r['indra_wrong'] for r in rows))
