"""Tally the blind verdicts of the 50-page test: python tally50.py [TEST_DIR] (default combine2; pages50.json, t50/, judged/ inside)."""
import json, random, re, collections, statistics, sys
T = (sys.argv[1] if len(sys.argv) > 1 else 'combine2') + '/'
d = T + 'judged/'
pages = json.load(open(T + 'pages50.json')); langs = json.load(open(T + 't50/langs.json'))
items = json.load(open(d + 'items.json')); key = json.load(open(d + 'key.json'))
verd = dict(l.rstrip('\n').split('\t') for l in open(d + 'verdicts.tsv'))
stock = json.load(open(T + 't50/read-stockG.json'))
pconf = {}
for p in stock:
    c = [l['conf'] for l in p['lines']]; pconf[p['k']] = sum(c) / len(c) if c else 0
digit = lambda g: any(c.isdigit() for c in g[0] + g[1])
rows = []; noise = collections.Counter(); unread = 0; disp = collections.Counter(); dispw = collections.Counter()
for it in items:
    vs = re.split(r'[_ ]', verd[it['id']]); xs = key[it['id']]
    for g, v in zip(it['groups'], vs):
        w = max(len(g[0].split()), len(g[1].split()))
        if v == 'N': noise[it['kind']] += 1; continue
        if v == '?': unread += 1; noise[it['kind'] + ' unreadable'] += 1; continue
        r = 'both wrong' if v == '=' else ('stock' if (v == 'X') == (xs == 'a') else 'new')
        if it['kind'] == 'disputed': disp[r] += 1; continue
        rows.append(dict(k=it['k'], r=r, w=w, num=digit(g), id=it['id'], g=g))
def agg(rs):
    c = collections.Counter()
    for x in rs: c[x['r'], x['num']] += x['w']
    f = c['new', False] + c['new', True]; dm = c['stock', False] + c['stock', True]; both = c['both wrong', False] + c['both wrong', True]
    return dict(fixed=f, damaged=dm, both_wrong=both, num_fixed=c['new', True], num_damaged=c['stock', True], num_both=c['both wrong', True])
ratio = lambda a: a['fixed'] / a['damaged'] if a['damaged'] else float('inf')
tot = agg(rows); print('diff items (words):', tot, 'ratio', round(ratio(tot), 2))
grp = collections.Counter(x['r'] for x in rows); print('groups:', dict(grp))
print('disputed digit groups (a=stock digits, b=mixed):', dict(disp), 'noise/unreadable', dict(noise))
byk = collections.defaultdict(list)
for x in rows: byk[x['k']].append(x)
rng = random.Random(5); rs = []
for _ in range(10000):
    ks = [rng.randrange(len(pages)) for _ in range(len(pages))]
    a = agg([x for k in ks for x in byk.get(k, [])]); rs.append(ratio(a))
rs.sort(); print('by-page bootstrap ratio 2.5/50/97.5:', rs[250], rs[5000], rs[9750])
print('pages with a verdict:', len(byk), 'of', len(pages), 'used by rule:', sum(1 for l in langs if (l if isinstance(l, str) else l.get('label')) == 'id') if isinstance(langs, list) else langs)
pp = {k: agg(v) for k, v in byk.items()}
print('pages where stock beat the rule (damaged>fixed):', {k: (v['fixed'], v['damaged']) for k, v in pp.items() if v['damaged'] > v['fixed']})
print('pages with damaged>=fixed+3:', {k: (v['fixed'], v['damaged']) for k, v in pp.items() if v['damaged'] >= v['fixed'] + 3})
ks = sorted(pconf, key=pconf.get); med = statistics.median(pconf.values())
hi = [k for k in pconf if pconf[k] >= med]; lo = [k for k in pconf if pconf[k] < med]
print('median stock conf', round(med, 3)); print('high-confidence half (stock already reads well):', agg([x for k in hi for x in byk.get(k, [])])); print('low half:', agg([x for k in lo for x in byk.get(k, [])]))
hi9 = [k for k in pconf if pconf[k] >= 0.9]; print('stock conf >=0.9:', len(hi9), 'pages', agg([x for k in hi9 for x in byk.get(k, [])]))
for s in sorted({p['jenis'] for p in pages}):
    kk = [k for k, p in enumerate(pages) if p['jenis'] == s]; print(s, len(kk), 'pages', agg([x for k in kk for x in byk.get(k, [])]))
for t in (2, 3):
    kk = [k for k, p in enumerate(pages) if p['tier'] == t]; print('tier', t, len(kk), 'pages', agg([x for k in kk for x in byk.get(k, [])]))
print('numbers made worse:', [(x['id'], x['g']) for x in rows if x['num'] and x['r'] == 'stock'])
print('numbers fixed:', [(x['id'], x['g']) for x in rows if x['num'] and x['r'] == 'new'])
print('numbers both wrong:', [(x['id'], x['g']) for x in rows if x['num'] and x['r'] == 'both wrong'])
json.dump(dict(total=tot, disputed=dict(disp), boot=[rs[250], rs[5000], rs[9750]], noise=dict(noise)), open(T + 'tally50.json', 'w'), indent=1)
