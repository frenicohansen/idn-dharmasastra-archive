"""peraturan.bpk.go.id (Database Peraturan JDIH BPK): the listing and detail page parsers, and
the id of each regulation."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

from .bpk_session import BASE

SOURCE = "peraturan.bpk.go.id"
JENIS_ID = {"uu": 8, "perppu": 9, "pp": 10, "perpres": 11}    # BPK's "jenis" filter values
BENTUK = {"uu": "uu", "perpu": "perppu", "perppu": "perppu", "pp": "pp", "perpres": "perpres"}
JENIS_TITLE = {"uu": "Undang-Undang", "perppu": "Peraturan Pemerintah Pengganti Undang-Undang",
               "pp": "Peraturan Pemerintah", "perpres": "Peraturan Presiden"}
CENTRAL = dict(JENIS_ID)   # the four whose ids come from the citation (Bentuk Singkat), not the name
# the regional types, with short slugs; their ids carry the region: perda-kab-kudus_5_2026
REGIONAL_JENIS = {"perda": 19, "qanun": 34, "perdasus-papua": 35, "perda-istimewa": 38,
                  "pergub": 20, "perbup": 23, "perwali": 30}
REGIONAL: set[str] = set(REGIONAL_JENIS)
SLASH_DIGEST = 6           # hex digits that close a slash number too long for its id (slash_number)
SLUG_MAX = 72              # characters of a jenis slug; the item name peraturan-indonesia-<slug>-<year> stays within archive.org's 100


# ---- parsing---------------------------------------------------------------------------

def clean(fragment: str) -> str:
    """HTML fragment -> plain text on one line."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", fragment))
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class Listing:
    path: str      # /Details/38578/uu-no-4-tahun-2009
    bpk_id: int
    tag: str = ""  # why a run left it alone for good (no-files, invalid-id, archive, ...); see archive_bpk


def parse_listing(text: str) -> list[Listing]:
    # each result's heading link ("Undang-undang (UU) Nomor 5 Tahun 2026"); the status lines
    # under a result link to related regulations, which are not results themselves
    paths = dict.fromkeys(re.findall(
        r'<a class="text-gray-600 text-decoration-none" href="(/Details/\d+/[^"#?]+)"', text))
    return [Listing(p, int(p.split("/")[2])) for p in paths]


def last_page(text: str) -> int:
    pages = [int(p) for p in re.findall(r"[?&](?:amp;)?p=(\d+)", text)]
    return max(pages, default=1)


def cite_to_id(citation: str) -> str | None:
    """'UU No. 2 Tahun 2025' -> 'uu_2_2025'; 'PERPU No. 2 Tahun 2022' -> 'perppu_2_2022'."""
    m = re.match(r"\s*(UU|PERPU|PERPPU|PP|PERPRES)\s+No\.?\s*([0-9]+[A-Za-z]?)\s+Tahun\s+(\d{4})\s*$",
                 citation, re.IGNORECASE)
    return f"{BENTUK[m[1].lower()]}_{m[2].lower()}_{m[3]}" if m else None


def _attrs(tag: str) -> dict[str, str]:
    return {k: html.unescape(v) for k, v in re.findall(r'([\w-]+)="([^"]*)"', tag)}


def parse_detail(text: str) -> dict:
    """Detail page -> {'meta': {label: value}, 'files', 'uji_materi', 'status_peraturan'}."""
    meta = {}
    for label, value in re.findall(
        r'<div class="col-lg-3 fw-bold">(.*?)</div>\s*<div class="col-lg-9">(.*?)</div>', text, re.DOTALL
    ):
        meta[clean(label)] = clean(value)

    files = []
    for tag in re.findall(r"<a\b[^>]*>", text):
        a = _attrs(tag)
        if a.get("data-kategori") == "Peraturan" and a.get("href", "").startswith("/Download/"):
            files.append({"url": BASE + a["href"], "bpk_file_id": int(a["data-id"]),
                          "filename": unquote(a["href"].rsplit("/", 1)[-1])})

    uji_materi = []
    for tag, putusan, rest in re.findall(
        r'(<a\b[^>]*data-kategori="UjiMateri"[^>]*>)(.*?)</a>(.*?)(?=data-kategori="UjiMateri"|UJI MATERI|$)',
        text, re.DOTALL,
    ):
        amar = re.search(r"<span>(.*?)</span>", rest, re.DOTALL)
        uji_materi.append({"putusan": clean(putusan), "url": BASE + _attrs(tag)["href"],
                           "amar": clean(amar[1]) if amar else None})

    status: dict[str, list[dict]] = {}
    block = text[text.find("STATUS <span"):]
    block = block[: block.find("ABSTRAK <span")] if "ABSTRAK <span" in block else block
    for heading, items in re.findall(
        r'<div class="col-12 fw-semibold bg-light-primary p-4">\s*(.*?)\s*</div>.*?<ol[^>]*>(.*?)</ol>',
        block, re.DOTALL,
    ):
        entries = []
        for li in re.findall(r"<li[^>]*>(.*?)</li>", items, re.DOTALL):
            link = re.search(r'<a[^>]*href="(/Details/[^"]+)"[^>]*>(.*?)</a>', li, re.DOTALL)
            note = re.search(r"<br\s*/?>\s*<span>(.*?)</span>", li, re.DOTALL)
            body = re.sub(r"<br\s*/?>\s*<span>.*?</span>", "", li, flags=re.DOTALL)
            if link:
                citation = clean(link[2])
                tentang = clean(body.split("</a>", 1)[1]).removeprefix("tentang").strip()
                entries.append({"id": cite_to_id(citation), "citation": citation,
                                "tentang": tentang or None, "url": BASE + link[1],
                                "note": (clean(note[1]) or None) if note else None})
            else:
                entries.append({"id": None, "citation": clean(body), "tentang": None,
                                "url": None, "note": (clean(note[1]) or None) if note else None})
        status[clean(heading).rstrip(" :")] = entries
    return {"meta": meta, "files": files, "uji_materi": uji_materi, "status_peraturan": status}


def slug(name: str, limit: int = SLUG_MAX) -> str:
    """'Peraturan Menteri Keuangan' -> 'peraturan-menteri-keuangan' (cut at a word, at ``limit``)."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    out = ""
    for word in re.sub(r"[^a-z]+", " ", ascii_name).split():
        if len(out) + len(word) + 1 > limit and out:
            break
        out = f"{out}-{word}" if out else word
    return out


def parse_jenis(text: str) -> dict[int, tuple[str, bool]]:
    """The /Jenis page -> {BPK jenis id: (name, regional)} of every type on it."""
    found: dict[int, tuple[str, bool]] = {}
    for card in text.split('class="display-6 text-center">')[1:]:
        heading, body = card.split("</div>", 1)
        regional = "daerah" in clean(heading).lower()
        for jenis_id, name in re.findall(
                r'<a class="fw-bold" href="/Search\?jenis=(\d+)">(.*?)</a>', body, re.DOTALL):
            found[int(jenis_id)] = (clean(name), regional)
    return found


def load_jenis(session) -> None:
    """Add every type of /Jenis to JENIS_ID and JENIS_TITLE, keyed by a slug of its name (the
    four central ones and the regional ones have fixed short slugs)."""
    fixed = {v: k for k, v in {**CENTRAL, **REGIONAL_JENIS}.items()}
    for jenis_id, (name, regional) in parse_jenis(session.get("/Jenis").text).items():
        key = fixed.get(jenis_id) or slug(name)
        if JENIS_ID.setdefault(key, jenis_id) != jenis_id:
            raise ValueError(f"two BPK types share the slug {key!r}: {name!r} and id {JENIS_ID[key]}")
        JENIS_TITLE.setdefault(key, name)
        if regional:
            REGIONAL.add(key)


def load_regions(path: Path = Path("data/regions.yaml")) -> dict[int, str]:
    """BPK entity id (the entitas filter of /Search) -> region slug (kab-kudus), from data/regions.yaml."""
    import yaml

    return {int(k): v for k, v in yaml.safe_load(path.read_text()).items()}


def slash_number(nomor: str, room: int) -> str:
    """'148/pmk.02/2021' -> '148-pmk-02-2021': the alphanumeric parts of a number BPK prints with a
    slash, joined by '-'. A plain number never has a '-' in its id and this always has one, so the
    two cannot be the same id; the exact number is kept in the mapping (bpk_nomor) and in the
    facts. ``room``: characters the id has left for it; a longer one is cut at a part and ends in
    a digest of the whole, so it stays the same on every run."""
    ascii_nomor = unicodedata.normalize("NFKD", nomor).encode("ascii", "ignore").decode()
    parts = re.findall(r"[a-z0-9]+", ascii_nomor)
    if len(parts) < 2:
        raise ValueError(f"invalid id: the number {nomor!r} has a slash but fewer than two parts")
    joined = "-".join(parts)
    if len(joined) <= room:
        return joined
    digest = hashlib.sha1(joined.encode()).hexdigest()[:SLASH_DIGEST]
    kept = ""
    for part in parts:
        if len(kept) + len(part) + 1 + SLASH_DIGEST + 1 > room:
            break
        kept = f"{kept}-{part}" if kept else part
    if not kept:
        raise ValueError(f"invalid id: no room for the number {nomor!r} after its type")
    return f"{kept}-{digest}"


def work_id(meta: dict, jenis: str, region: str | None = None) -> str:
    from .naming import ID_MAX, validate_id

    # the citation names the type of the four central ones; a regional one carries its region
    # (two regions both have a perda no. 5 of 2026); the others are named by their jenis
    if jenis in CENTRAL:
        bentuk = BENTUK.get(meta.get("Bentuk Singkat", "").lower(), jenis)
    elif region:
        bentuk = f"{jenis}-{region}"
    else:
        bentuk = jenis
    tahun = meta.get("Tahun", "")
    # BPK's Nomor is mostly "5" but also "Nomor 5", "6 Tahun 2020", "4.a": keep what is the number
    nomor = meta.get("Nomor", "").lower()
    nomor = re.sub(r"^nomor\s*", "", nomor)
    nomor = re.sub(r"\s*tahun\s*\d{4}$", "", nomor)
    if "/" in nomor:   # 148/PMK.02/2021
        nomor = slash_number(nomor, ID_MAX - len(f"{bentuk}__{tahun}"))
    else:
        nomor = re.sub(r"(?<=\d)\.(?=[a-z])", "", nomor)
        nomor = re.sub(r"\s+", "", nomor)
        if "-" in nomor:   # the hyphen form is the slash number's alone: "4-5" and "4/5" would be one id
            raise ValueError(f"invalid id: the number {nomor!r} has a hyphen but no slash")
    return validate_id(f"{bentuk}_{nomor}_{tahun}")


# ---- records -------------------------------------------------------------------------------


def listings(session, jenis: str, cache: Path | None = None) -> Iterator[Listing]:
    """Every regulation of ``jenis`` in BPK's listing, newest first. ``cache``: a folder that
    keeps the listing pages, so later batches of one workflow run read them from disk instead
    of walking ~190 pages again (~9.5 min a batch); a new run starts with an empty folder."""
    page, last = 1, 1
    while page <= last:
        saved = cache / f"{jenis}_{page}.html" if cache else None
        if saved and saved.exists():
            text = saved.read_text()
        else:
            text = session.get(f"/Search?jenis={JENIS_ID[jenis]}&p={page}").text
            if saved:
                saved.write_text(text)
        last = max(last, last_page(text))
        items = parse_listing(text)
        if not items:
            return
        yield from items
        page += 1
