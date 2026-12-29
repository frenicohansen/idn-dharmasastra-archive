"""Score second_check.py output against the blind verdicts of the disputed lines: second_score.py OUT.json TEST_DIR[:judgeddir] ... 
Each TEST_DIR holds judged/items.json, key.json, verdicts.tsv. Prints right / wrong / unsettled for the take-the-number rule."""
import collections, json, re, sys
out = json.load(open(sys.argv[1])); tests = {}
for a in sys.argv[2:]:
    d = a.rstrip('/') + '/judged/'
    tests[a.rstrip('/').split('/')[-1]] = ({x['id']: x for x in json.load(open(d + 'items.json'))}, json.load(open(d + 'key.json')),
                                          dict(l.rstrip('\n').split('\t') for l in open(d + 'verdicts.tsv')))
real = lambda g: bool(re.search(r'\d\d', g[0] + g[1]))
table = collections.defaultdict(collections.Counter); lines = []
for o in out:
    items, key, verd = tests[o['test']]; it = items[o['id']]; xs = key[o['id']]
    vs = re.split(r'[_ ]', verd[o['id']]); rs = []
    for g, v in zip(it['groups'], vs):
        if v in ('N', '?'): rs.append('unreadable'); continue
        rs.append('both wrong' if v == '=' else ('stock' if (v == 'X') == (xs == 'a') else 'mix'))
    s = set(rs) - {'unreadable'}
    truth = ('mix' if 'mix' in s and 'stock' not in s else 'stock' if 'stock' in s and 'mix' not in s else 'mixed' if s >= {'mix', 'stock'}
             else 'both wrong' if s else 'unreadable')
    num = any(real(g) for g in it['groups'])
    outcome = ('right' if truth == 'mix' else 'wrong' if truth != 'unreadable' else 'excluded') if o['take_mix'] else 'unsettled'
    for sel in ('all', 'numbers' if num else None):
        if sel: table[sel][o['test'], truth, outcome] += 1; table[sel]['*', truth, outcome] += 1
    lines.append(dict(id=o['id'], truth=truth, outcome=outcome, num=num, pp=o['pp'], mix=o['mix_numbers'], pp_n=o['pp_numbers'], stock=o['stock_numbers']))
for sel in table:
    print('==', sel)
    for t in sorted({k[0] for k in table[sel]}):
        c = collections.Counter(); tr = collections.Counter()
        for (tt, truth, outcome), n in table[sel].items():
            if tt == t: c[outcome] += n; tr[truth] += n
        print(t, 'lines', sum(c.values()), '| truth', dict(tr), '| second reader:', dict(c))
        for (tt, truth, outcome), n in sorted(table[sel].items()):
            if tt == t: print('    truth', truth, '->', outcome, n)
json.dump(lines, open(sys.argv[1].replace('.json', '-scored.json'), 'w'), indent=1)
