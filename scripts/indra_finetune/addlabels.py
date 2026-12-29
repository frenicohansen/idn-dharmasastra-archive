"""Append transcriptions. stdin lines:  ID::text   (text ends with ' @E' when something is cut at an edge; '??' alone means unreadable).  addlabels.py LABELS.tsv EDGE.txt"""
import sys
lab, edge = sys.argv[1], sys.argv[2]
have = {l.split('\t')[0] for l in open(lab, encoding='utf-8')} if __import__('os').path.exists(lab) else set()
n = 0
with open(lab, 'a', encoding='utf-8') as f, open(edge, 'a') as g:
    for line in sys.stdin:
        line = line.rstrip('\n')
        if '::' not in line: continue
        i, t = line.split('::', 1); i = i.strip()
        if i in have: print('already', i); continue
        t = t.strip(); e = t.endswith(' @E')
        if e: t = t[:-3].rstrip(); g.write(i + '\n')
        if t == '??': t = '[ILLEGIBLE]'
        f.write(f'{i}\t{t}\n'); n += 1
print(n, 'added')
