"""Tally the blind verdicts of the 1973-1998 test, per stratum, against the frozen bar.
  tally_mid.py TEST_DIR OUT.json     TEST_DIR holds pages70.json (field stratum A/B), t70/ (read-stockG, read-rule, langs), judged/ (items, key, verdicts.tsv)
Set LANGUAGE_DIR (language.py with data/language-id/ beside it) and run under `uv run --no-project --with staticvectors --with numpy python`
to also label the changed lines on id pages; without it the English count covers only pages labelled en or undetermined."""
import json, os, random, re, statistics, sys, collections

T = sys.argv[1].rstrip('/') + '/'
OUT = sys.argv[2]
pages = json.load(open(T + 'pages70.json')); langs = json.load(open(T + 't70/langs.json'))
items = json.load(open(T + 'judged/items.json')); key = json.load(open(T + 'judged/key.json'))
verd = dict(l.rstrip('\n').split('\t') for l in open(T + 'judged/verdicts.tsv'))
stock = {p['k']: p for p in json.load(open(T + 't70/read-stockG.json'))}
rule = {p['k']: p for p in json.load(open(T + 't70/read-rule.json'))}
assert len(verd) == len(items) == 358 or len(verd) == len(items)

ident = None
if os.environ.get('LANGUAGE_DIR'):
    sys.path.insert(0, os.environ['LANGUAGE_DIR'])
    import language
    ident = language.packaged()

def meanconf(p):
    c = [l['conf'] for l in p['lines']]
    return sum(c) / len(c) if c else 0

def is_table(p):
    boxes = [l['box'] for l in p['lines']]
    if len(boxes) < 18: return False
    hs = sorted(b[3] - b[1] for b in boxes); h = hs[len(hs) // 2]
    boxes.sort(key=lambda b: (b[1] + b[3]) / 2)
    rows = []
    for b in boxes:
        vc = (b[1] + b[3]) / 2
        if rows and abs(vc - rows[-1][0] / len(rows[-1][1])) <= h / 2: rows[-1][0] += vc; rows[-1][1].append(b)
        else: rows.append([vc, [b]])
    return sum(1 for _, r in rows if len(r) >= 3) >= 6

digit = lambda g: any(c.isdigit() for c in g[0] + g[1])
lab = {k: (langs[k] if isinstance(langs[k], str) else langs[k].get('label')) for k in range(len(pages))}
clean = {k for k in range(len(pages)) if lab[k] == 'id' and meanconf(stock[k]) >= 0.95}
table = {k for k in range(len(pages)) if is_table(stock[k])}
eng_pages = {k for k in range(len(pages)) if lab[k] != 'id'}

rows = []; noise = collections.Counter(); disp = collections.defaultdict(collections.Counter)
for it in items:
    vs = re.split(r'[_ ]', verd[it['id']]); xs = key[it['id']]; k = it['k']; st = pages[k]['stratum']
    en = False
    if ident and it['kind'] == 'diff' and len(it['a'].split()) >= 4 and lab[k] == 'id':
        en = ident.passage(it['a']) == 'en'
    for g, v in zip(it['groups'], vs):
        w = max(len(g[0].split()), len(g[1].split()))
        if v in 'N?' and len(v) == 1:
            noise[st, it['kind'], v] += 1; continue
        r = 'both wrong' if v == '=' else ('stock' if (v == 'X') == (xs == 'a') else 'new')
        if it['kind'] == 'disputed': disp[st][r, digit(g)] += 1; continue
        rows.append(dict(k=k, st=st, r=r, w=w, num=digit(g), id=it['id'], g=g, en=en))

def agg(rs):
    c = collections.Counter()
    for x in rs: c[x['r']] += x['w']
    return dict(fixed=c['new'], damaged=c['stock'], both_wrong=c['both wrong'], groups=len(rs))

def ratio(a): return a['fixed'] / a['damaged'] if a['damaged'] else float('inf')

res = {}
for st in 'AB':
    ks = [k for k, p in enumerate(pages) if p['stratum'] == st]
    rs = [x for x in rows if x['st'] == st]
    byk = collections.defaultdict(list)
    for x in rs: byk[x['k']].append(x)
    tot = agg(rs)
    rng = random.Random(5); bs = []
    for _ in range(10000):
        pick = [ks[rng.randrange(len(ks))] for _ in ks]
        bs.append(ratio(agg([x for k in pick for x in byk.get(k, [])])))
    bs.sort()
    pp = {k: agg(v) for k, v in byk.items()}
    worse = {k: (v['fixed'], v['damaged']) for k, v in pp.items() if v['damaged'] > v['fixed'] and v['damaged'] >= 3}
    numbers = [(x['id'], x['g'], x['r']) for x in rs if x['num']]
    num_worse = [n for n in numbers if n[2] == 'stock']
    used = sum(1 for k in ks if lab[k] == 'id')
    d = dict(pages=len(ks), pages_rule_used=used, total=tot, ratio=ratio(tot), boot_lo=bs[250], boot_med=bs[5000], boot_hi=bs[9750],
             pages_with_change=len(byk), pages_clearly_worse=worse, judged_changed_words=tot['fixed'] + tot['damaged'],
             numbers=dict(fixed=sum(1 for n in numbers if n[2] == 'new'), damaged=len(num_worse), both_wrong=sum(1 for n in numbers if n[2] == 'both wrong')),
             numbers_worse=num_worse,
             changed_lines=sum(1 for p in rule.values() if pages[p['k']]['stratum'] == st for _ in p['edits']),
             disputed={f'{r}{"-digits" if dg else ""}': n for (r, dg), n in disp[st].items()},
             noise={f'{a}/{b}': n for (s, a, b), n in noise.items() if s == st})
    apart = {}
    for name, pred in (('clean_printed', lambda x: x['k'] in clean), ('table', lambda x: x['k'] in table), ('english_changed_lines', lambda x: x['en'])):
        sub = [x for x in rs if pred(x)]; apart[name] = agg(sub); apart[name]['pages'] = len({x['k'] for x in sub})
    apart['clean_printed']['pages_in_stratum'] = len([k for k in ks if k in clean]); apart['table']['pages_in_stratum'] = len([k for k in ks if k in table])
    apart['en_or_undetermined_pages_kept_stock'] = len([k for k in ks if k in eng_pages])
    d['apart'] = apart
    d['undecided'] = d['judged_changed_words'] < 30 or len(byk) < 8
    d['pass'] = (not d['undecided']) and ratio(tot) >= 5 and bs[250] >= 3 and not num_worse and not worse
    res[st] = d
json.dump(res, open(OUT, 'w'), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
