"""Score page readings against earlier blind verdicts, list what still needs a judge, and merge two readings line by line.
  combine_judge.py store SHEETS_DIR...                          print how many judged groups the sheet directories hold
  combine_judge.py score STOCK.json VAR.json SHEETS_DIR...      fixed / damaged words of VAR against STOCK, from the verdicts of earlier sheets
                                                                (a group is judged when the same words stock -> var were judged on that page); lists the rest as pending
  combine_judge.py merge STOCK.json VAR.json OUT.json RULE     per line: VAR's reading where RULE holds, else stock's; RULE = comma list of
        nonempty      stock read text (never turn nothing into text)
        conf          VAR's line confidence is higher than stock's
        words         same number of words in both readings
        nodigit       neither reading has a digit in the words that differ (a line with a digit change stays as stock has it)
        stockconf=T   stock's line confidence is at least T
  combine_judge.py guide IN.json OUT.json                      write the guided edits of IN's pages into the line texts
  combine_judge.py sheets OUTDIR IMGDIR STOCK.json VAR.json@RULE... --store SHEETS_DIR...
        blind X/Y sheets (page_diff.render) of the changed lines of each merged reading that have a group no earlier verdict covers; seed 17, ids Q0000...
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import page_diff as pd

def groups_key(items, key, verdicts):
    """{(page k, old words, new words): 'a' | 'b' | 'tie' | 'unread'} where old = the first reading, new = the second of the judged pair."""
    out = {}
    for l in open(verdicts):
        p = l.rstrip('\n').split('\t')
        if len(p) < 2 or p[0] not in key: continue
        it = items[p[0]]
        for v, g in zip(p[1].split(), it['groups']):
            r = 'tie' if v == '=' else 'unread' if v not in ('X', 'Y') else key[p[0]] if v == 'X' else ('b' if key[p[0]] == 'a' else 'a')
            out[(it['k'], g[0], g[1])] = r
    return out

def load_store(dirs):
    st = {}
    for d in dirs:
        d = Path(d); st.update(groups_key({i['id']: i for i in json.load(open(d / 'items.json'))}, json.load(open(d / 'key.json')), d / 'verdicts.tsv'))
    return st

def line_pairs(A, B):
    """Per page: (k, ta, tb, box, kind) for every changed line, as page_diff builds its items."""
    for it in pd.items_of(A, B):
        if it['kind'] == 'diff' and ''.join(c for c in it['a'] if c.isalnum()) == ''.join(c for c in it['b'] if c.isalnum()): continue
        yield it

def score(A, B, store):
    t = dict(fixed=0, damaged=0, tie=0, unread=0, num_fixed=0, num_damaged=0, unjudged=0); pending = []
    for it in line_pairs(A, B):
        for g in pd.words_changed(it['a'], it['b']):
            r = store.get((it['k'], g[0], g[1]))
            w = max(len(g[0].split()), len(g[1].split())); num = any(c.isdigit() for c in g[0] + g[1])
            if r is None: t['unjudged'] += 1; pending.append(dict(it, group=g)); continue
            if r == 'b': t['fixed'] += w; t['num_fixed'] += num
            elif r == 'a': t['damaged'] += w; t['num_damaged'] += num
            else: t[r] += 1
    return t, pending

def merge(A, B, rule):
    rules = rule.split(',') if rule else []; out = []
    for pa, pb in zip(A, B):
        pairs, _, onlyb = pd.match(pa['lines'], pb['lines']); lines = []
        jb = {j for _, j in pairs}; by = {i: j for i, j in pairs}
        for i, la in enumerate(pa['lines']):
            lb = pb['lines'][by[i]] if i in by else None; use = lb is not None and lb['text'] != la['text']
            if use:
                ta, tb = la['text'], lb['text']; wa, wb = ta.split(), tb.split()
                diff = [x for g in pd.words_changed(ta, tb) for x in g]
                for r in rules:
                    if r == 'nonempty' and not ta.strip(): use = False
                    elif r == 'conf' and not lb['conf'] > la['conf']: use = False
                    elif r == 'words' and len(wa) != len(wb): use = False
                    elif r == 'nodigit' and any(c.isdigit() for c in ' '.join(diff)): use = False
                    elif r.startswith('stockconf=') and la['conf'] < float(r.split('=')[1]): use = False
            lines.append(lb if use else la)
        out.append(dict(pa, lines=lines))
    return out

def apply_edits(pages):
    """The pages with the guided edits written into the line texts: word `token` of line `line` has `old` replaced by `new` (an edit that does not find its word is left out)."""
    out = []
    for p in pages:
        lines = [dict(l) for l in p['lines']]
        for e in p.get('edits', []):
            l = lines[e['line']]; w = l['text'].split(' ')
            if e['token'] < len(w) and e['old'] in w[e['token']]: w[e['token']] = w[e['token']].replace(e['old'], e['new'], 1); l['text'] = ' '.join(w)
        out.append(dict(p, lines=lines))
    return out

def pending_items(S, merged, store):
    seen, out = set(), []
    for it in line_pairs(S, merged):
        if any(store.get((it['k'], g[0], g[1])) is None for g in pd.words_changed(it['a'], it['b'])) and (it['k'], it['a'], it['b']) not in seen:
            seen.add((it['k'], it['a'], it['b'])); out.append(it)
    return out

if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'store': print(len(load_store(sys.argv[2:])), 'judged groups')
    elif c == 'score':
        A, B = json.load(open(sys.argv[2])), json.load(open(sys.argv[3])); t, pend = score(A, B, load_store(sys.argv[4:]))
        print(' '.join(f'{k} {v}' for k, v in t.items()), f'| ratio {t["fixed"] / max(1, t["damaged"]):.1f}')
    elif c == 'sheets':
        a = sys.argv[2:]; i = a.index('--store'); store = load_store(a[i + 1:]); a = a[:i]
        out, img, S = Path(a[0]), Path(a[1]), json.load(open(a[2])); items, seen = [], set()
        for spec in a[3:]:
            f, rule = spec.split('@'); M = merge(S, json.load(open(f)), rule)
            for it in pending_items(S, M, store):
                if (it['k'], it['a'], it['b']) not in seen: seen.add((it['k'], it['a'], it['b'])); items.append(it)
        items.sort(key=lambda it: (it['k'], it['box'][1])); pd.render(items, img, out, 10, seed=17, prefix='Q')
    elif c == 'guide': json.dump(apply_edits(json.load(open(sys.argv[2]))), open(sys.argv[3], 'w'), ensure_ascii=False)
    elif c == 'merge':
        A, B = json.load(open(sys.argv[2])), json.load(open(sys.argv[3])); json.dump(merge(A, B, sys.argv[5]), open(sys.argv[4], 'w'), ensure_ascii=False)
