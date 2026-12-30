"""Judgments on one page: whether its body is an image or carries a chart, which tier takes it, whether Indra must read it."""

from __future__ import annotations

import re
from collections import Counter
from math import ceil

from ..read import office
from ..read.indra_worker import GUIDED_ENGINE
from ..read.page_facts import DPI as RULES_DPI, GRID, KEY, MARGIN
from ..record import INDRA, MIXED, POPPLER, VLM, year_of
from . import faded, office as office_judge
from .digital_text import (active_script_reading, apply_script_verdict, cross_source_quality, script_doubts,
                           update_saved_script_gate)
from .native import RASTER_THRESHOLD, native_quality
from .ocr_router import DualCharLM, Router, ocr_furniture, route_ocr

IMAGE_BODY_SHARE = 0.8    # share of a page's ink that lies outside its word boxes: a header over an image body
IMAGE_BODY_INK = 0.005    # and the least ink there, so that a nearly blank page is not flagged
UNVERIFIED_RASTER = 0.2   # one raster spans at least this much of both page axes
SPARSE_RASTER = 0.1       # a smaller raster warrants review when very little native layout is visible
SPARSE_LINES = 5
VISUAL_INK = 0.007        # share of the inner page that is ink outside every text box: a chart, a seal or a photograph

LETTERHEAD = 48           # cells of the ink grid (4 of 16 rows) at the top, where the state emblem stands
STAMP_INK = 3             # an ink cell below them this full, outside every text box: a stamp over names and titles
SOUND_SCORE = 0.35        # router score below which a queued page without other evidence against it is sound
RULE_WIDTH, RULE_HEIGHT = 0.25, 0.1   # a ruling line this long, as a share of the page, belongs to a table


def shown_engine(page: dict) -> str:
    """The engine whose reading is published as the text of the page.

    It is the engine the router selected, except that an Indra page which also holds a reading with edits shows it:
    the mixed reading (``judge/mixed.py``) before the guided one. A reading is used only while it keeps every digit of
    the raw one, so the number checks hold; only the lines the mixed reading disputes may print other digits. A page whose reading the GPU reader replaced has another selected engine
    and is left alone."""
    engine = page["selected_engine"]
    if engine != INDRA:
        return engine
    raw = page["candidates"].get(INDRA)
    for name in (MIXED, GUIDED_ENGINE):
        edited = page["candidates"].get(name)
        if edited and edited.get("edits") and raw and keeps_digits(raw, edited):
            return name
    return engine


def shown_reading(page: dict) -> tuple[str | None, dict | None, list[dict]]:
    """The published ``(engine, candidate, faded_disputes)`` for ``page``, combining stored ``indra_tiny_faded``
    lines onto ``shown_engine(page)`` when stored evidence says they are better."""
    return faded.resolve(page, shown_engine(page))


def keeps_digits(raw: dict, edited: dict) -> bool:
    """Whether ``edited`` prints the digits of ``raw`` on every line, except the lines it lists as disputed."""
    loose = {entry["line"] for entry in edited.get("disputed", ())}
    return len(raw["lines"]) == len(edited["lines"]) and all(
        [char for char in was["text"] if char.isdigit()] == [char for char in now["text"] if char.isdigit()]
        for number, (was, now) in enumerate(zip(raw["lines"], edited["lines"])) if number not in loose)


def image_body(page: dict) -> bool:
    """The text layer leaves a lot of ink unread: its body is probably an image, so Tier 1 cannot take the page."""
    facts = page.get(KEY)
    if not facts or "ink_layer" not in facts:
        return False
    return facts["ink_layer"] >= IMAGE_BODY_INK and facts["ink_layer"] >= IMAGE_BODY_SHARE * facts["ink_all"]


def unverified_image_body(page: dict) -> bool:
    """A legacy text layer over an appreciable raster has no pixel evidence to clear it."""
    raster = page.get("raster_axis_coverage") or 0
    if page.get(KEY) is not None or raster < SPARSE_RASTER:
        return False
    if raster >= UNVERIFIED_RASTER:
        return True
    layer = page["candidates"][POPPLER]["text"]
    return sum(bool(line.strip()) for line in layer.splitlines()) <= SPARSE_LINES


def image_body_remaining(page: dict) -> bool:
    """Even after OCR, at least half the image body's original ink is still outside text boxes."""
    return image_body(page) and page[KEY]["ink_out"] >= max(IMAGE_BODY_INK, page[KEY]["ink_layer"] / 2)


def drawn_visual(page: dict) -> bool:
    """The page carries ink that no text box covers, so it holds a chart or a picture that needs a crop.

    Indra labels no pictures, so this is how a chart without a printed title is found. A page without
    facts says nothing."""
    facts = page.get(KEY)
    return bool(facts) and facts["ink_out"] >= VISUAL_INK


def stamped(page: dict) -> bool:
    """A scanned page that carries much ink outside its text below the letterhead, as a stamp over a name does."""
    facts = page.get(KEY)
    return (page["selected_engine"] == INDRA and bool(facts)
            and any(int(cell) >= STAMP_INK for cell in facts["ink"][LETTERHEAD:]))


def touches(first, second, padding=0) -> bool:
    return all(first[axis] < second[axis + 2] + padding and second[axis] < first[axis + 2] + padding
               for axis in (0, 1))


def stamp_boxes(page: dict) -> list[tuple[int, int, int, int]] | None:
    """Dense free ink below the letterhead, in pixels of the 300 DPI page render.

    Drop a cell crossed by a long border outside the text. None means the page coordinates are uncertain.
    """
    facts = page[KEY]
    reading = page["candidates"][INDRA].get("lines") or []
    if "size" not in facts or (page.get("orientation") or {}).get("rotation"):
        return None
    width, height, rotation = map(float, facts["size"].split())
    if rotation in (90, 270):
        width, height = height, width
    width, height = (ceil(side * 300 / 72) for side in (width, height))
    lines = [line["box"] for line in reading if line["text"].strip()]
    if any(line[2] > width or line[3] > height for line in lines):
        return None
    columns, rows = GRID
    left, top = round(width * MARGIN), round(height * MARGIN)
    xs = [round(left + (width - 2 * left) * n / columns) for n in range(columns + 1)]
    ys = [round(top + (height - 2 * top) * n / rows) for n in range(rows + 1)]
    borders = []
    if lines:
        for axis, key in enumerate(("h", "v")):
            across, length = 1 - axis, (width, height)[axis]
            start = min(line[across] for line in lines)
            end = max(line[across + 2] for line in lines)
            for rule in facts.get("rules", {}).get(key, ()):
                x, y, w, h = (round(int(v) * 300 / RULES_DPI) for v in rule.split())
                box = (x, y, x + w, y + h)
                if (box[axis + 2] - box[axis] >= length / 2 and (box[across + 2] <= start or end <= box[across])
                        and not any(touches(box, line, padding=12) for line in lines)):
                    borders.append(box)
    boxes = []
    for pos, digit in enumerate(facts["ink"]):
        if pos < LETTERHEAD or int(digit) < STAMP_INK:
            continue
        y, x = divmod(pos, columns)
        cell = (xs[x], ys[y], xs[x + 1], ys[y + 1])
        if any(touches(cell, border) for border in borders) and not any(touches(cell, line) for line in lines):
            continue
        boxes.append(cell)
    return boxes


def sound_scan(page: dict) -> bool:
    """A queued page of plain prose with nothing stored against its reading, so it needs no doubt for being queued.

    Upright, no ink outside the text below the letterhead, no table and no long ruling line, a moderate router score,
    and a second reading (a number the two readers dispute is a doubt of its own). Measured blind on 108 pages of 100
    laws of 2022 and 2024: no misleading error."""
    facts, score = page.get(KEY), (page.get("quality") or {}).get("score")
    if (page["status"] != "tier3_queued" or page["selected_engine"] != INDRA or not page.get("second_reading")
            or not facts or score is None or score >= SOUND_SCORE or drawn_visual(page)
            or facts["ink"][LETTERHEAD:].strip("0") or page.get("ruled_tables")
            or any(block.get("label") == "Table" for block in page["candidates"][INDRA].get("blocks") or ())):
        return False
    width, height, rotation = map(float, facts["size"].split())
    if rotation in (90, 270):
        width, height = height, width
    points = 72 / RULES_DPI
    return (0 < width <= height
            and all(int(line.split()[2]) * points < RULE_WIDTH * width for line in facts["rules"]["h"])
            and all(int(line.split()[3]) * points < RULE_HEIGHT * height for line in facts["rules"]["v"]))


def native_page(page: dict, year: int) -> dict | None:
    """The quality of a page that Tier 1 accepts from its Poppler reading, or None.

    A page whose PDF facts say the text layer leaves much of the ink unread is not accepted."""
    candidates = page["candidates"]
    if POPPLER in candidates and page["raster_axis_coverage"] < RASTER_THRESHOLD and not image_body(page):
        quality = native_quality(candidates[POPPLER]["text"], year, page["raster_axis_coverage"])
        if quality["route"] == "accept_native":
            return quality
    return None


def needs_indra(page: dict, year: int) -> bool:
    """A page ``reroute`` counts as ``needs_ocr_pages``: no engine can take it until Indra has read it."""
    candidates = page["candidates"]
    return (page["status"] != "failed" and INDRA not in candidates and VLM not in candidates
            and active_script_reading(page) is None
            and not any(engine in candidates for engine in office.ENGINES) and native_page(page, year) is None)


def reroute_page(page: dict, year: int, model: tuple[DualCharLM, Router], furniture: dict[int, set[int]]) -> bool:
    """Choose a stored page's tier again from its saved readings. False means no engine can take it."""
    update_saved_script_gate(page)
    if apply_script_verdict(page, image_body=image_body(page)):
        return True
    quality = native_page(page, year) or cross_source_quality(page, image_body=image_body(page), engines=(INDRA,))
    if quality is not None:
        page.update(tier=1, selected_engine=POPPLER, status="auto_accepted", quality=quality)
        return True
    if INDRA not in page["candidates"]:
        return False
    route_ocr(page, year, model, furniture)
    return True


def reroute_file(file: dict, model: tuple[DualCharLM, Router]) -> Counter:
    """Re-route every page of one file in place. Merged VLM readings and failed pages stay as saved."""
    year, stats = year_of(file["id"]), Counter()
    furniture = ocr_furniture(file["pages"], model)
    for page in file["pages"]:
        if any(engine in page["candidates"] for engine in office.ENGINES):
            continue
        if page["status"] == "failed":
            continue
        if VLM in page["candidates"]:
            stats["preserved_vlm_pages"] += 1
        else:
            keys = ("tier", "selected_engine", "status", "quality", "script_gate")
            before = {key: page.get(key) for key in keys}
            if not reroute_page(page, year, model, furniture):
                stats["needs_ocr_pages"] += 1
            was_queued, is_queued = before["status"] == "tier3_queued", page["status"] == "tier3_queued"
            stats["engine_changes"] += before["selected_engine"] != page["selected_engine"]
            stats["changed_pages"] += before != {key: page.get(key) for key in keys}
            stats["dequeued_pages"] += was_queued and not is_queued
            stats["newly_queued_pages"] += is_queued and not was_queued
    return stats


def article_gaps(nodes: list[dict]) -> set[tuple[str, int]]:
    """Pages where an article number is skipped: a heading was missed there, or the page before.

    Only the plain run of a law is checked: numbers inside an amending article skip on purpose."""
    found, previous, amending = set(), None, False
    for node in nodes:
        if node["type"] in ("file", "lampiran", "penjelasan"):
            previous, amending = None, False
        elif node["type"] == "pasal":
            if not node["number"].isdigit():
                amending = amending or not node["number"][:1].isdigit()
                continue
            number = int(node["number"])
            if previous and not amending and previous[0] + 1 < number <= previous[0] + 30:
                found |= {(node["file"], page) for page in range(previous[1], node["page"] + 1)}
            previous = number, node["page"]
    return found


def clause_gaps(nodes: list[dict], text: str, marks) -> set[tuple[str, int]]:
    """Pages where a mark inside an article does not follow the one before it: "k." and then "m.", or (1) and then (3)."""
    found, last, article, at_k = set(), {}, set(), set()
    for node in nodes:
        parent, kind = node["parent"], node["type"]
        if kind == "pasal" and node["number"][:1].isdigit():   # Pasal I of an amending law quotes single clauses
            article.add(node["id"])
        elif kind in ("ayat", *marks) and parent in article:
            article.add(node["id"])
            core = node["number"].casefold()
            after_k = parent in at_k or last.get((parent, "huruf"), (0,))[0] == 11   # under "k." or at its column
            if core == "1" and kind == "angka" and after_k and text[:node["start"]].rstrip()[-1:] != ":":
                found.add((node["file"], node["page"]))   # "k. ..." and then "1." without a colon: the letter l read as a one
            if core == "k":
                at_k.add(node["id"])
            place = ord(core) - 96 if core.isalpha() else int(re.match(r"\d+", core)[0])
            before, page = last.get((parent, kind), (0 if kind == "ayat" else place, node["page"]))
            if core in ("i", "v", "x") and place != before + 1:
                continue   # a small Roman number under a point
            repeated = place == before and core.isdigit() and (parent, kind) in last
            # a far jump is the list of an annex without a title, not a clause the reader missed
            if (repeated or place not in (before, before + 1, 1) and abs(place - before) <= 5) and node["page"] <= page + 2:
                found |= {(node["file"], n) for n in range(page, node["page"] + 1)}
            last[parent, kind] = place, node["page"]
    return found


def page_doubts(page: dict, *, picture: bool, scripts: list[str], skipped: list[bool], unreadable: bool,
                differing: list, disputed: list = (), faded_disputed: list = ()) -> list[str]:
    """Why a published page is doubtful, from its stored fields and what the text builder found on it: whether it
    is probably a picture, the scripts it is printed in (the most used first), whether an article or a clause number
    is skipped on it, whether a number is unreadable, where the two readers differ on a number and the lines where the
    mixed or faded reader read other digits than the reading that was kept."""
    why = []
    if picture:
        why.append("likely_picture")
    if page["selected_engine"] == POPPLER:
        if image_body(page):
            why.append("image_body_unread")
        elif unverified_image_body(page):
            why.append("image_body_unverified")
    elif page["selected_engine"] == INDRA and image_body_remaining(page):
        why.append("image_body_partly_unread")
    if scripts and scripts[0] != "LATIN":
        why.append("other_script")
    for found, name in zip(skipped, ("article_number_skipped", "clause_number_skipped")):
        if found:
            why.append(name)
    if unreadable:
        why.append("unreadable_number")
    if office_judge.office_page(page):
        why.extend(office_judge.doubts(page))
    elif page["status"] in ("needs_review", "tier3_queued") and not sound_scan(page):
        why.append("reader_check")
    if page["status"] == "auto_accepted" and stamped(page):
        why.append("ink_outside_the_text")
    if differing:   # two readers read other numbers on a line; neither reading is changed
        why.append("two_readers_disagree_on_a_number")
    if disputed:
        why.append("mixed_reader_disputes_digits")
    if faded_disputed:
        why.append("faded_reader_disputes_digits")
    why.extend(script_doubts(page))
    return why
