"""Kinds of text line by character statistics only (no word lists)."""
def to_roman(n):
    out = ''
    for v, s in ((1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')):
        while n >= v: out += s; n -= v
    return out

def kind_of(t):
    letters = [c for c in t if c.isalpha()]
    if not letters: return 'digits'
    dig = sum(c.isdigit() for c in t) / len(t); up = sum(c.isupper() for c in letters) / len(letters)
    roman = sum(c in 'IVXLCDM' for c in letters) / len(letters)
    if dig >= 0.14: return 'digits'
    if len(t) <= 45 and up >= 0.9 and len(letters) >= 5: return 'heading'
    if roman >= 0.85 and len(letters) >= 2 and len(letters) >= 0.5 * len(t.replace(' ', '')) and len(t) <= 40: return 'roman'
    words = t.split()
    if len(words) >= 3 and sum(w[:1].isupper() for w in words) / len(words) >= 0.6 and up < 0.5: return 'names'
    return 'prose'

def clean_enough(t):
    n = len(t)
    if n < 6: return False
    alnum = sum(c.isalnum() for c in t) / n
    odd = sum((not c.isalnum()) and c not in ' .,;:()-/\'"' for c in t) / n
    return alnum >= 0.6 and odd <= 0.06
