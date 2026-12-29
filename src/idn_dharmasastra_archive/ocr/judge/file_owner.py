"""Which law a file belongs to, from the number and year printed on its first pages.

BPK attaches one file to more than one law in 306 cases, and a multi-file archive (``Perda dan Perwako.rar``) to
the law of its first entry, so a law can hold the text of another. ``decide`` compares what the first pages of a
file print with the law: the number and year as digit shapes (``3 ... 2022`` on one or two lines, whatever word
stands between them; no word is read) and the title, as character similarity with BPK's title of the law.

OCR misreads digits, so every reading of the first pages is used (the text layer, Indra, the VLM), and a doubtful
case is ``cannot_tell``, which keeps the text. Only a printed number and year that belong to another known law,
read on the first page, with a title that fits that law better, make a file ``belongs_to_another_law``.

The laws that are known come from ``data/mapping`` (``Known``): the laws that share the file by SHA-256 compete with
the law first, then any law of the same type and region whose number and year the first page prints.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from ..record import jenis_of

HERE = "belongs_here"
OTHER = "belongs_to_another_law"
SEVERAL = "covers_several_laws"
UNCLEAR = "cannot_tell"

BLOCK_LINES = 40    # the top of a page: its title block, not the body
PAGES = 3           # first pages that are looked at when the first prints no number and year at all
TITLE_CHARS = 1500  # letters of the first page the title is compared with
HERE_SIMILARITY = 0.8   # a title this close to BPK's, with a number or a year that agrees, is enough
TITLE_FILL = 0.6        # a title line is this much number and year
TOP_LINES = 14         # a title is printed in the first lines of a page
OTHER_SIMILARITY = 0.5  # a title this far from BPK's title of the law is not that law's title
BEST_MARGIN = 0.1       # how much closer another law's title must be than this law's, when the numbers decide nothing

NUMBER = r"(?<![\d/.,-])(\d{1,4}[A-Za-z]?)(?!\d)"
YEAR = r"(?<!\d)((?:18|19|20)\d\d)"   # a year glued to more digits ("20232021") is read for its first four
# A number, up to one word of any kind, a year: "NOMOR 3 TAHUN 2022", "3/2022", "No. 3 Thn 2022", "5 Mei 2022"
PAIR = re.compile(NUMBER + r"\W{0,4}(?:([^\W\d_]{1,12})\W{0,4})?" + YEAR)
TITLE_PAIR = re.compile(r"\b(\d{1,4}) ([a-z]{1,12}) (?:18|19|20)\d\d\b")   # "19 tahun 2023" in a BPK title
YEAR_AT = re.compile(r"(?:18|19|20)\d\d")
HEAD_LETTERS = 350      # letters of the first page the head of the title is compared with


def normal(number: str) -> str:
    """``007`` and ``7`` are one number; a trailing letter stays."""
    return number.lower().lstrip("0") or "0"


def letters(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalpha())


def title_block(text: str) -> str:
    """The first lines of a reading that hold something, joined by single newlines."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join([line for line in lines if line][:BLOCK_LINES])


def connector(match) -> str | None:
    return match[2].casefold() if match[2] else None


def common_connector(texts: list[str]) -> str | None:
    """The word that most often stands between a number and a year in the readings: what the file itself prints
    between them (``Nomor 25 Tahun 2008``). A date (``6 Desember 2022``) has another word, and is not a pair.
    None when the readings print no word there or no word twice."""
    count = Counter(connector(match) for text in texts for match in PAIR.finditer(text) if match[2])
    word, times = count.most_common(1)[0] if count else (None, 0)
    return word if times >= 2 else None


def pairs(text: str, common: str | None = None, title_word: str | None = None) -> list[tuple[str, str, int, bool]]:
    """The (number, year, line, title_like) shapes of a reading's title block, in the order they are printed, each once.

    ``title_like``: the shape is in capitals and fills most of its line or lines, the way a title prints it; a number
    and year inside a sentence ("Undang-Undang Nomor 8 Tahun 1981 tentang ...") or a table do not. With ``common``
    (see ``common_connector``) a shape with another word between number and year, a date, is left out. With
    ``title_word`` (the word BPK's titles print there, see ``Known``) a title also has that word, or none, or a slash."""
    block, found = title_block(text), []
    for match in PAIR.finditer(block):
        word = connector(match)
        if common and word and word != common and SequenceMatcher(None, word, common).ratio() < 0.6:
            continue
        start, end = block.rfind("\n", 0, match.start()) + 1, block.find("\n", match.end())
        lines = block[start:end if end >= 0 else len(block)]
        shape = match[0].strip()
        spoken = connector(match)
        titled = "/" in shape or (spoken is not None and (title_word is None or SequenceMatcher(None, spoken, title_word).ratio() >= 0.6))
        like = titled and shape == shape.upper() and len(shape) >= TITLE_FILL * len(lines.replace("\n", " ").strip())
        pair = (normal(match[1]), match[3], block.count("\n", 0, match.start()), like)
        if all(pair[:2] != old[:2] for old in found):
            found.append(pair)
    return found


def readings(page: dict) -> list[str]:
    """Every engine's text of a page."""
    return [text for candidate in page["candidates"].values()
            if (text := candidate.get("text") or candidate.get("markdown"))]


def identity(file_id: str) -> tuple[str, str, str]:
    """(type and region, number, year) from the id of a file or a law: ``perda-kota-sungai-penuh_3_2022_1_1``."""
    jenis = jenis_of(file_id)
    number, year = re.match(r"_([^_]+)_(\d{4})", file_id[len(jenis):]).groups()
    return jenis, normal(number), year


def similarity(title: str, text: str) -> float:
    """How much of ``title`` (letters only) is in ``text`` (letters only), by matching character blocks."""
    if not title or not text:
        return 0.0
    blocks = SequenceMatcher(None, title, text, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks if block.size >= 3) / len(title)


@dataclass
class Law:
    bpk_id: int
    id: str
    jenis: str
    number: str
    year: str
    title: str


@dataclass
class Known:
    """The laws of ``data/mapping``: by number and year, and which laws share a file."""
    laws: dict[int, Law] = field(default_factory=dict)
    by_key: dict[tuple[str, str, str], list[int]] = field(default_factory=lambda: defaultdict(list))
    by_sha: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    digest: str = ""
    title_word: str | None = None   # the word that stands between number and year in BPK's titles ("Nomor 3 Tahun 2022")

    @classmethod
    def load(cls, folder: Path) -> "Known":
        known, hasher = cls(), hashlib.sha256()
        for path in sorted(Path(folder).rglob("*.yaml")):
            fields = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition(": ")
                if key in ("id", "bpk_id", "bpk_detail_url", "sha256"):
                    fields[key] = value.strip().strip("'\"")
            if len(fields) < 4:
                continue
            hasher.update(f"{fields['id']} {fields['bpk_id']} {fields['sha256']}\n".encode())
            bpk_id = int(fields["bpk_id"])
            known.by_sha[fields["sha256"]].add(bpk_id)
            try:
                jenis, number, year = identity(fields["id"])
            except (AttributeError, TypeError):
                continue
            if bpk_id not in known.laws or fields["id"].count("_") < known.laws[bpk_id].id.count("_"):
                slug = fields["bpk_detail_url"].rstrip("/").rsplit("/", 1)[-1]
                known.laws[bpk_id] = Law(bpk_id, fields["id"], jenis, number, year, slug.replace("-", " "))
        words = Counter(match[2] for law in known.laws.values() for match in TITLE_PAIR.finditer(law.title))
        known.title_word = words.most_common(1)[0][0] if words else None
        for law in known.laws.values():
            known.by_key[(law.jenis, law.number, law.year)].append(law.bpk_id)
        known.digest = hasher.hexdigest()
        return known


def evidence(file: dict, title_word: str | None = None) -> list[dict]:
    """What the first pages of a file print: for each reading of page 1 (and of pages 2 and 3 while the pages before
    print no number and year), its pairs, the letters of its head and the letters of its start."""
    texts = [[text for text in readings(page)] for page in file["pages"][:PAGES]]
    common = common_connector([text for page in texts for text in page])
    seen: list[dict] = []
    for number, page in enumerate(texts, 1):
        found = [{"pairs": pairs(text, common, title_word), "letters": letters(text)[:TITLE_CHARS],
                  "head": letters(title_block(text))[:HEAD_LETTERS], "page": number} for text in page]
        seen += found
        if any(item["pairs"] for item in found):
            break
    return seen


def closeness_of(title: str, item: dict) -> float:
    """How well a BPK title fits a reading: the part up to the year (type, region, number) against the head of the
    page, the rest (the subject) against its start, averaged. Where BPK's title has no year, all of it is the head."""
    year = YEAR_AT.search(title)
    head, subject = (title[:year.end()], title[year.end():]) if year else (title, "")
    near = similarity(letters(head), item["head"])
    return (near + similarity(letters(subject), item["letters"])) / 2 if letters(subject) else near


def subject_closeness(title: str, item: dict) -> float:
    """How well the subject of a BPK title (what follows its year) fits the start of a reading; 0 where the title
    has no subject, since its number and year are then all it says."""
    year = YEAR_AT.search(title)
    subject = letters(title[year.end():]) if year else ""
    return similarity(subject, item["letters"]) if subject else 0.0


def owner_of(file: dict, law: Law, known: Known | None = None, facts: dict | None = None) -> dict:
    """The owner of ``file``: ``{"outcome", "printed", "belongs_to", "reason", ...}``. ``law`` is the law whose record
    holds the file; ``belongs_to`` is the bpk_id of the law it belongs to when that law is known."""
    seen = evidence(file, known.title_word if known else None)
    meta = (facts or {}).get("meta") or {}
    own = {(law.number, law.year)}
    if meta.get("Nomor") and meta.get("Tahun"):
        own.add((normal(str(meta["Nomor"])), str(meta["Tahun"])))
    first = [item for item in seen if item["page"] == 1]
    result = {"outcome": UNCLEAR, "printed": [{"number": n, "year": y} for n, y, _, _ in (first[0]["pairs"][:3] if first else [])],
              "belongs_to": None, "readings": len(seen), "reason": ""}
    if not seen:
        result["reason"] = "no_reading"
        return result
    own_sim = max(closeness_of((meta.get("Judul") or "") or law.title, item) for item in first or seen)
    result["title_similarity"] = round(own_sim, 2)

    def index(item: dict, wanted: set) -> int | None:
        return next((n for n, pair in enumerate(item["pairs"]) if pair[:2] in wanted), None)

    siblings: dict[int, Law] = {}
    rivals: dict[int, Law] = {}
    if known:
        for bpk_id in known.by_sha.get(file.get("sha256", ""), set()) - {law.bpk_id}:
            if bpk_id in known.laws:
                siblings[bpk_id] = known.laws[bpk_id]
        for item in first:
            for number, year, line, like in item["pairs"]:
                for bpk_id in known.by_key.get((law.jenis, number, year), ()) if like and line <= TOP_LINES else ():
                    if bpk_id != law.bpk_id and bpk_id not in siblings:
                        rivals[bpk_id] = known.laws[bpk_id]

    def closeness(other: Law) -> float:
        return max((closeness_of(other.title, item) for item in first or seen), default=0.0)

    # 1. the number and year of this law are on the first page
    wins = ties = losses = 0
    ahead: dict[int, int] = defaultdict(int)
    for item in first:
        mine = index(item, own)
        for bpk_id, other in siblings.items():
            theirs = index(item, {(other.number, other.year)})
            if theirs is not None and (mine is None or theirs < mine) and closeness(other) >= own_sim:
                ahead[bpk_id] += 1
        if mine is not None:
            wins += 1
    if wins:
        sibling = max(ahead, key=ahead.get) if ahead else None
        if sibling is not None and ahead[sibling] > wins - ahead[sibling]:
            result.update(outcome=OTHER, belongs_to=sibling, reason="another_law_printed_before_this_one")
        else:
            result.update(outcome=HERE, reason="number_and_year")
            twin = [b for b, other in siblings.items() if (other.number, other.year) in own]
            if twin:   # the same number and year: the title says which of the laws the file is
                best = max(twin, key=lambda b: closeness(siblings[b]))
                if closeness(siblings[best]) >= own_sim + BEST_MARGIN:
                    result.update(outcome=OTHER, belongs_to=best, reason="same_number_and_year_closer_title")
        return result
    # 2. a law that shares the file, or another law of the type and region, has its number and year there
    for group, reason in ((siblings, "number_and_year_of_a_law_that_shares_the_file"), (rivals, "number_and_year_of_another_law")):
        hits = {}
        for bpk_id, other in group.items():
            count = sum(index(item, {(other.number, other.year)}) is not None for item in first)
            if count:
                hits[bpk_id] = (count, closeness(other))
        if hits:
            pick = max(hits, key=lambda b: hits[b])
            if group is siblings or hits[pick][1] >= own_sim + BEST_MARGIN:
                result.update(outcome=OTHER, belongs_to=pick, reason=reason)
                return result
    bundled = bool(siblings) or bool(file.get("inner_path"))   # a file that nobody else claims is the law's own, whatever it prints
    # 3. the number or the year agrees and the title fits, or the number and year are read on a later page
    later = any(pair[:2] in own for item in seen for pair in item["pairs"])
    partial = any(item["pairs"] and item["pairs"][0][0] == law.number for item in first)
    if later or own_sim >= HERE_SIMILARITY and (partial or not bundled):
        reason = "number_and_year_on_a_later_page" if later else "partial_number_and_title" if partial else "title_fits_and_no_other_law_claims_it"
        result.update(outcome=HERE, reason=reason)
        return result
    # 4. a file that something else may claim prints another number and year, as a title, in every reading, and its subject is not this law's
    top = {item["pairs"][0][:2] for item in first if item["pairs"]}
    tops = [item["pairs"][0] for item in first if item["pairs"]]
    near = all(top_[2] <= TOP_LINES for top_ in tops) and any(top_[3] for top_ in tops)
    # a printed number that differs but a subject that fits is BPK's or the printer's slip, not another law
    subject = max((subject_closeness((meta.get("Judul") or "") or law.title, item) for item in first), default=0.0)
    if bundled and len(top) == 1 and near and subject <= OTHER_SIMILARITY:
        number, year = next(iter(top))
        result.update(outcome=OTHER, reason="another_number_and_year_printed", printed_title=f"{number}/{year}")
        return result
    result["reason"] = "number_and_year_do_not_match" if top else "no_number_and_year_printed"
    return result


def titled_on(file: dict, wanted: dict[tuple[str, str], int], title_word: str | None) -> set[int]:
    """The laws of ``wanted`` (their (number, year) keys) whose number and year some page of the file prints as the
    title of its top, in capitals, in any reading."""
    found: set[int] = set()
    for page in file["pages"]:
        texts = readings(page)
        common = common_connector(texts)
        for text in texts:
            for number, year, line, like in pairs(text, common, title_word):
                if like and line <= TOP_LINES and (number, year) in wanted:
                    found.add(wanted[(number, year)])
    return found


def decide(file: dict, law: Law, known: Known | None = None, facts: dict | None = None) -> dict:
    """``owner_of``, and ``covers_several_laws`` where the file prints the title of this law and of another law that
    shares it at the top of pages: one file that holds both."""
    result = owner_of(file, law, known, facts)
    siblings = known.by_sha.get(file.get("sha256", ""), set()) - {law.bpk_id} if known else set()
    if not siblings or result["outcome"] == UNCLEAR:
        return result
    own = (law.number, law.year)
    wanted = {own: law.bpk_id}
    for bpk_id in siblings:
        other = known.laws.get(bpk_id)
        if other and (other.number, other.year) != own:
            wanted[(other.number, other.year)] = bpk_id
    found = titled_on(file, wanted, known.title_word)
    if law.bpk_id in found and len(found) > 1:
        result.update(outcome=SEVERAL, belongs_to=None, also=sorted(found - {law.bpk_id}), reason="titles_of_several_laws_printed")
    return result


def judge(record: dict, facts: dict | None, known: Known | None) -> list[dict | None]:
    """One verdict for each file of a record, in order; None for a file without pages and for every file when the
    law is not in ``known``. The verdict is what a reader of the dataset sees under ``owner`` of the file."""
    law = known.laws.get(int(record["bpk_id"])) if known else None
    if law is None:
        return [None] * len(record["files"])
    verdicts = []
    for file in record["files"]:
        if not file.get("pages"):
            verdicts.append(None)
            continue
        result = decide(file, law, known, facts)
        verdict = {"outcome": result["outcome"], "belongs_to": result["belongs_to"], "reason": result["reason"],
                   "printed": result["printed"], "title_similarity": result.get("title_similarity")}
        if result.get("also"):
            verdict["also"] = result["also"]
        verdicts.append(verdict)
    return verdicts
