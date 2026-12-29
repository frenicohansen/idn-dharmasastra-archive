"""The frozen test of run 2 (testF/): read it with a recognizer, compare two readings by group.
  testf.py read MODEL.onnx OUT.json        greedy CTC reading of every readable line's window (page context protocol), 2 threads
  testf.py compare BASE.json NEW.json      per group: lines, laws, errors, CER, relative change with a 95% bootstrap interval over laws,
                                           lines fixed/broken; edge: inserted characters; numbers: lines whose digits all match
Groups and labels come from testF/ (FROZEN.json holds their hashes); nothing is tuned on them."""
import os
import json, sys, unicodedata, random
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent if (Path(__file__).resolve().parent.parent / 'testF').exists() else Path('.')
norm = lambda s: ' '.join(unicodedata.normalize('NFC', s).split())
def align(hyp, ref):
    """(edit distance, inserted symbols of hyp) on one minimal edit path."""
    n, m = len(hyp), len(ref); d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1): d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]))
    i, j, ins = n, m, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]): i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1: i -= 1; ins += 1
        else: j -= 1
    return d[n][m], ins
def load():
    labels = dict(l.rstrip('\n').split('\t', 1) for l in open(ROOT / 'testF/labels.tsv', encoding='utf-8'))
    meta = {m['id']: m for m in json.load(open(ROOT / 'testF/meta.json'))}; groups = json.load(open(ROOT / 'testF/groups.json'))
    return labels, meta, groups
def read(model, out):
    import onnxruntime as ort
    labels, meta, groups = load()
    chars = json.loads(json.load(open(os.environ['INDRA_TINY_DIR'] + '/meta.json'))['vocab'])['chars']
    so = ort.SessionOptions(); so.intra_op_num_threads = 2; sess = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
    res = {}
    for i in sorted(groups):
        w = np.load(ROOT / meta[i]['dir'] / 'win' / f'{i}.npy')
        ids, lens, _ = sess.run(None, {'x': w[None, None].astype(np.float32) / 255.0, 'widths': np.array([w.shape[1]], np.int64)})
        o, prev = [], 0
        for t in ids[0][:int(lens[0])]:
            if t != prev and t != 0: o.append(chars[t - 1])
            prev = t
        res[i] = norm(''.join(o))
    json.dump(dict(model=model, readings=res), open(out, 'w'), ensure_ascii=False); print(len(res), 'lines read')
def compare(fa, fb, seed=0):
    labels, meta, groups = load(); A, B = json.load(open(fa))['readings'], json.load(open(fb))['readings']
    rows = {}
    for i in groups:
        ref = norm(labels[i]); ea, ia = align(A[i], ref); eb, ib = align(B[i], ref)
        da = ''.join(c for c in A[i] if c.isdigit()) == ''.join(c for c in ref if c.isdigit()); db = ''.join(c for c in B[i] if c.isdigit()) == ''.join(c for c in ref if c.isdigit())
        rows[i] = dict(ea=ea, eb=eb, ia=ia, ib=ib, n=len(ref), da=da, db=db, ex_a=A[i] == ref, ex_b=B[i] == ref)
    by = {}
    for i, r in rows.items():
        for g in groups[i] + ['all']: by.setdefault(g, {}).setdefault(meta[i]['bpk_id'], []).append(r)
    rng = random.Random(seed); out = {}
    for g, laws in sorted(by.items()):
        L = list(laws.values()); S = lambda ls, k: sum(r[k] for x in ls for r in x)
        res = dict(lines=sum(len(x) for x in L), laws=len(L), chars=S(L, 'n'), errs_base=S(L, 'ea'), errs_new=S(L, 'eb'), ins_base=S(L, 'ia'), ins_new=S(L, 'ib'),
                   digit_ok_base=S(L, 'da'), digit_ok_new=S(L, 'db'), exact_base=S(L, 'ex_a'), exact_new=S(L, 'ex_b'),
                   fixed=sum(r['eb'] < r['ea'] for x in L for r in x), broke=sum(r['eb'] > r['ea'] for x in L for r in x))
        ch, ci = [], []
        for _ in range(4000):
            s = [rng.choice(L) for _ in L]; a, b = S(s, 'ea'), S(s, 'eb')
            if a: ch.append((b - a) / a)
            ia, ib = S(s, 'ia'), S(s, 'ib')
            if ia: ci.append((ib - ia) / ia)
        ch.sort(); ci.sort()
        res['rel_change'] = (res['errs_new'] - res['errs_base']) / max(1, res['errs_base'])
        res['interval'] = [ch[int(.025 * len(ch))], ch[int(.975 * len(ch))]] if ch else [0, 0]
        res['ins_interval'] = [ci[int(.025 * len(ci))], ci[int(.975 * len(ci))]] if ci else [0, 0]
        out[g] = res
    return out
def show(out):
    print(f'{"group":14s}{"lines":>6s}{"laws":>5s}{"errs base":>10s}{"errs new":>9s}{"CER base":>9s}{"CER new":>8s}{"change":>8s}{"95% interval":>17s}{"fixed":>6s}{"broke":>6s}{"digit-ok b/n":>14s}{"ins b/n":>10s}')
    for g, r in out.items():
        print(f'{g:14s}{r["lines"]:6d}{r["laws"]:5d}{r["errs_base"]:10d}{r["errs_new"]:9d}{100 * r["errs_base"] / r["chars"]:8.2f}%{100 * r["errs_new"] / r["chars"]:7.2f}%{100 * r["rel_change"]:7.1f}% [{100 * r["interval"][0]:6.1f}%,{100 * r["interval"][1]:6.1f}%]{r["fixed"]:6d}{r["broke"]:6d}{r["digit_ok_base"]:7d}/{r["digit_ok_new"]:<6d}{r["ins_base"]:5d}/{r["ins_new"]:<4d}')
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'read': read(a[1], a[2])
    else:
        out = compare(a[1], a[2]); show(out)
        if len(a) > 3: json.dump(out, open(a[3], 'w'), indent=1)
