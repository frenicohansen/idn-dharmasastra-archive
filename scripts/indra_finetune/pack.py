"""Pack what the Colab VM needs into pkg.tar: scripts, fonts, the clean text corpus and the stock model.
  pack.py WORKDIR OUT.tar        WORKDIR holds fonts/, clean_text.jsonl.gz; INDRA_TINY_DIR is the stock indra-tiny snapshot.
Nothing private goes in: only these scripts, font files, public law text and the stock rec.onnx/meta.json."""
import os, sys, tarfile
from pathlib import Path
work, out = Path(sys.argv[1]), sys.argv[2]
here = Path(__file__).parent; tiny = Path(os.environ['INDRA_TINY_DIR'])
need = ['indra_torch', 'finetune', 'data_io', 'synth', 'textkinds', 'filter_synth', 'remote_setup', 'remote_bg', 'remote_poll', 'remote_hash', 'check_shards', 'excl', 'edge_ink']
with tarfile.open(out, 'w') as t:
    for n in need: t.add(here / f'{n}.py', f'scripts/{n}.py')
    t.add(here / 'run2.sh', 'scripts/run2.sh')
    for f in sorted((work / 'fonts').iterdir()): t.add(f, f'fonts/{f.name}')
    for n in ('rec.onnx', 'meta.json'): t.add((tiny / n).resolve(), f'model/{n}')
    t.add(work / 'clean_text4e.jsonl.gz', 'data/clean_text4e.jsonl.gz')
    t.add(work / 'law_index.jsonl.gz', 'law_index.jsonl.gz'); t.add(work / 'excl-all.json', 'excl-all.json')
    for n in sys.argv[3:]: t.add(n, f'data/{Path(n).name}')
print('packed', out)
