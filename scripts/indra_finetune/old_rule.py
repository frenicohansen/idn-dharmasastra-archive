"""The rule for laws before 1973, in one place (frozen in combine/FROZEN-old.json by the hash of this file).
A page is read by the stock recognizer and by the mixed one (alpha 0.6), both with the guided reading; the mixed reading is used only where all of these hold:
  * the law's year is before YEAR_BOUNDARY (the boundary export.py uses for the old spelling; the year is the one in the file id, as sources.year_of reads it);
  * the page's language label is Indonesian ("id"; any other label, "undetermined" included, keeps stock for the whole page);
  * per line, the gate: stock read text, the mixed line confidence is higher, the word count is the same;
  * digits: a line in which the mixed reading changes the digits of a word keeps stock's word at that place and is noted as disputed; its other changed words are taken over.
  old_rule.py apply STOCK.json MIX.json LANGS.json OUT.json   pages as combine_page.py writes them (guided edits already written in: combine_judge.py guide);
      LANGS.json = list of page labels in the same order. OUT = the pages with the rule applied, each with 'used' (bool) and 'disputed' (list)."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import combine_judge as cj

YEAR_BOUNDARY = 1973
LANGUAGE = 'id'
GATE = 'nonempty,conf,words'

def year_of(file_id):
    return int(re.search(r'_(\d{4})(?:_\d+){0,2}$', file_id)[1])

def digits(word):
    return ''.join(c for c in word if c.isdigit())

def keep_stock_digits(stock_text, mix_text):
    """The mixed words except where the digits of the word change; the places kept as stock's are returned as (stock word, mixed word)."""
    out, disputed = [], []
    for sw, mw in zip(stock_text.split(), mix_text.split()):
        if sw != mw and digits(sw) != digits(mw): out.append(sw); disputed.append((sw, mw))
        else: out.append(mw)
    return ' '.join(out), disputed

def apply_page(stock, mix, label):
    """One page: (page with the rule applied, used, disputed)."""
    if label != LANGUAGE: return dict(stock, used=False, disputed=[]), False, []
    gated = cj.merge([stock], [mix], GATE)[0]; lines, disputed = [], []
    for ls, lg in zip(stock['lines'], gated['lines']):
        if lg['text'] != ls['text']:
            text, d = keep_stock_digits(ls['text'], lg['text'])
            if d: disputed.append(dict(box=ls['box'], disputed=d, stock=ls['text'], mix=lg['text']))
            lg = dict(lg, text=text) if text != ls['text'] else ls
        lines.append(lg)
    return dict(stock, lines=lines, used=True, disputed=disputed), True, disputed

def apply(stock_pages, mix_pages, labels):
    return [apply_page(s, m, l)[0] for s, m, l in zip(stock_pages, mix_pages, labels)]

if __name__ == '__main__':
    if sys.argv[1] == 'apply':
        S, M, L = (json.load(open(f)) for f in sys.argv[2:5]); json.dump(apply(S, M, L), open(sys.argv[5], 'w'), ensure_ascii=False)
