"""Unicode Script values for the alphabets used by the page classifier."""

from bisect import bisect_right
from collections import Counter
from functools import cache, lru_cache
from importlib.resources import files
import json


@cache
def _ranges():
    # Unicode 17.0.0 Script property, restricted to the classifier's alphabets and Kana.
    # Source: https://www.unicode.org/Public/17.0.0/ucd/Scripts.txt
    # Terms of use: https://www.unicode.org/terms_of_use.html
    data = files("idn_dharmasastra_archive.ocr").joinpath("data/script_ranges.json")
    ranges = json.loads(data.read_text(encoding="utf-8"))
    return [start for start, _, _ in ranges], ranges


@lru_cache(maxsize=4096)
def _script(char: str) -> str:
    starts, ranges = _ranges()
    codepoint = ord(char)
    i = bisect_right(starts, codepoint) - 1
    if i >= 0 and codepoint <= ranges[i][1]:
        return ranges[i][2]
    return "Other"


def letter_scripts(text: str) -> Counter[str]:
    """Count letters by Unicode Script, including letters from unlisted alphabets."""
    return Counter(_script(char) for char in text if char.isalpha())
