"""Find reviewable legal headings and list structure in ordered page blocks."""

from __future__ import annotations

from collections import defaultdict
import re
from statistics import median

from ..record import FURNITURE, INDRA
from . import heading_model

PASAL, BAB, BAGIAN, PARAGRAF, LAMPIRAN, PENJELASAN = heading_model.KINDS   # the six fixed words
ARTICLE = re.compile(rf"{PASAL}\s+(\d+\s?[a-z]?|[ivxlcdm]+)\.?\s*", re.IGNORECASE)
MISREAD_ARTICLE = re.compile(r"[^\W\d_]{2,}\s+(\d{1,4})\.?")
OTHER_HEADING = re.compile(rf"(?:{BAB}|{BAGIAN}|{PARAGRAF}|{LAMPIRAN}|{PENJELASAN})\b", re.IGNORECASE)
CHAPTER = re.compile(rf"{BAB}\s+([ivxlcdm]+|\d+|pertama|ke\w+)(?:[-–.]?\s+.+|\.)?", re.IGNORECASE)
FUSED_CHAPTER = re.compile(BAB.upper() + r"(?:[IVXLCDM]+|\d+)")
PART = re.compile(rf"{BAGIAN}\s+(ke\s*\w+|pertama)\s*\.?", re.IGNORECASE)
PARAGRAPH = re.compile(rf"{PARAGRAF}\s+(\d+|[ivxlcdm]+)\s*\.?", re.IGNORECASE)
ANNEX = re.compile(rf"{LAMPIRAN}\b", re.IGNORECASE)
EXPLANATION = re.compile(
    rf"{PENJELASAN}(?:\s+(?:atas\b|umum\b|pasal demi pasal\b|undang[- ]undang\b).*)?\.?",
    re.IGNORECASE,
)
AMENDMENT_TITLE = re.compile(r"\bperubahan(?:\s+(?:pertama|ke\w+))?\s+atas\b", re.IGNORECASE)
OWN_ANNEX = re.compile(
    r"(?:tercantum|dimuat|termuat)\s+(?:dalam|pada)\s+lampiran"
    r"(?:\s+(?:[ivxlcdm]+|\d+))?\s*(?:(?:qanun|peraturan|undang[- ]undang)"
    r"(?:\s+(?:daerah|bupati|gubernur|presiden|menteri|pemerintah))?\s+)?ini\b",
    re.IGNORECASE,
)
MARKER = re.compile(
    r"^(\(\s*\d{1,4}\s*\)|ke\s*-\s*\d{1,4}\.|[a-z]\.\s|\d{1,4}\.(?!\d)|\d{1,4}\)|[a-z]\))\s*(.+)",
    re.IGNORECASE | re.ASCII,
)
HEADING_LEVELS = {"component": 0, "chapter": 1, "part": 2, "paragraph": 3, "article": 5}


def leading_centered_headings(page: dict, block: dict, lines: list[tuple[int, str]]) -> list[tuple[str, str, int]]:
    """Recover standalone headings that a layout model grouped with their body text."""
    bbox = block.get("bbox")
    if not bbox or len(lines) < 2:
        return []
    left, top, right, bottom = bbox
    width = right - left
    found = []
    for position, title in lines[:4]:
        kind = "article" if ARTICLE.fullmatch(title) else "chapter" if CHAPTER.fullmatch(title) else None
        if kind is None or (position != lines[0][0] and not found):
            continue
        for line in page.get("lines", []):
            if line.get("text", "").strip() != title or not line.get("box"):
                continue
            x1, y1, x2, y2 = line["box"]
            if (
                top <= (y1 + y2) / 2 <= bottom
                and abs(x1 + x2 - left - right) <= width * 0.2
                and 0 < x2 - x1 <= width * 0.35
            ):
                found.append((kind, title, position))
                break
    return found


def line_confidence(page: dict, title: str) -> float | None:
    for line in page.get("lines", []):
        if line.get("text", "").strip() == title and line.get("conf") is not None:
            return line["conf"]
    return None


def misread_article(page: dict, block: dict, later: list[dict], previous_article: int) -> dict | None:
    """Flag a heading block that is shaped like an article heading but does not read as one.

    The shape is one word and a number, with the number the one after the last article, so it is
    probably Pasal with a slipped letter. The evidence is the block's position and the number
    sequence: a Section-Header block, one line, whose number comes next, and either the page then
    prints the article after it, or the line's OCR confidence is below the page's median. The
    heading keeps the text as read.
    """
    title = block["text"].strip()
    match = MISREAD_ARTICLE.fullmatch(title)
    if (block["label"] != "Section-Header" or not match or OTHER_HEADING.match(title)
            or int(match[1]) != previous_article + 1):
        return None
    following = [ARTICLE.fullmatch(item["text"].strip()) for item in later if item["label"] == "Section-Header"]
    evidence = []
    if any(item and item[1].isdigit() and int(item[1]) == previous_article + 2 for item in following):
        evidence.append("next_article_follows")
    confidences = [line["conf"] for line in page.get("lines", []) if line.get("conf") is not None]
    confidence = line_confidence(page, title)
    if confidence is not None and confidences and confidence < median(confidences):
        evidence.append("low_confidence")
    if not evidence:
        return None
    return {"reason": "possible_misread_article_heading", "original": title, "number": int(match[1]),
            "evidence": evidence, "confidence": confidence}


def headings(page: dict, block: dict, first_content: bool) -> list[tuple[str, str, int]]:
    label = block["label"]
    lines = [(index, text.strip()) for index, text in enumerate(block["text"].splitlines(), 1) if text.strip()]
    found = []
    for position, title in lines:
        if label == "Section-Header":
            if ANNEX.match(title) or EXPLANATION.fullmatch(title):
                found.append(("component", title, position))
            elif CHAPTER.fullmatch(title) or FUSED_CHAPTER.fullmatch(title):
                found.append(("chapter", title, position))
            elif PART.fullmatch(title):
                found.append(("part", title, position))
            elif PARAGRAPH.fullmatch(title):
                found.append(("paragraph", title, position))
            elif ARTICLE.fullmatch(title):
                found.append(("article", title, position))
        elif label in {"Text", "Page-Header"} and len(lines) == 1 and ARTICLE.fullmatch(title):
            found.append(("article", title, position))
        elif label == "Text" and position == lines[0][0] and title.startswith("BAB ") and CHAPTER.fullmatch(title):
            found.append(("chapter", title, position))
        elif label == "Text" and first_content and position == lines[0][0] and EXPLANATION.fullmatch(title):
            found.append(("component", title, position))
        elif label == "Text" and first_content and position == lines[0][0] and re.match(
            r"lampiran\s*['’]?\s*(?:[ivxlcdm]+|\d+)\b", title, re.IGNORECASE
        ):
            found.append(("component", title, position))
    if not found and label in {"Table", "List-Group", "Text"}:
        return leading_centered_headings(page, block, lines)
    return found


MODEL_TYPES = dict(zip(heading_model.KINDS, ("article", "chapter", "part", "paragraph", "component", "component")))


def exact_model_headings(page: dict) -> dict:
    """Use existing outline rules as the sequence anchors."""
    exact = {}
    first_content = True
    for index, block in enumerate(page.get("blocks", [])):
        if block["label"] == "Page-Footer" or not block["text"].strip():
            continue
        found = headings(page, block, first_content)
        first_content = first_content and block["label"] == "Page-Header" and not found
        for kind, title, line in found:
            if kind == "component":
                heading = "lampiran" if ANNEX.match(title) else "penjelasan"
            else:
                heading = next(key for key, value in MODEL_TYPES.items() if value == kind)
            token = title[3:] if heading == "bab" and FUSED_CHAPTER.fullmatch(title) else heading_model.number_as_read(title)
            exact[index, line] = heading, heading_model.numeral(token)
    return exact


def normalize_marker(raw: str) -> tuple[str, int, int]:
    marker = re.sub(r"\s", "", raw).lower()
    if marker.startswith("ke-"):
        return "ordinal", 1, int(marker[3:-1])
    value = marker.strip("().")
    number = int(value) if value.isascii() and value.isdigit() else ord(value) - ord("a") + 1
    if marker.startswith("("):
        return "ayat", 0, number
    if marker.endswith(".") and value.isalpha():
        return "letter", 1, number
    if marker.endswith("."):
        return "number", 2, number
    if value.isdigit():
        return "number_paren", 3, number
    return "letter_paren", 4, number


def list_indents(page: dict, block: dict) -> tuple[dict[int, float], float]:
    """Match list markers to their printed positions when each match is unique."""
    bbox = block.get("bbox")
    if not bbox:
        return {}, 0
    left, top, right, bottom = bbox
    seen = {}
    heights = []
    for line in page.get("lines", []):
        x1, y1, x2, y2 = line.get("box") or (0, 0, 0, 0)
        if y2 <= y1 or not (left <= (x1 + x2) / 2 <= right and top <= (y1 + y2) / 2 <= bottom):
            continue
        text = " ".join(line.get("text", "").split())
        if MARKER.match(text):
            seen.setdefault(text, []).append(x1)
            heights.append(y2 - y1)
    positions = {}
    for number, line in enumerate(block["text"].splitlines()):
        text = " ".join(line.split())
        if not MARKER.match(text):
            continue
        matches = seen.get(text, [])
        if len(matches) != 1:
            return {}, 0
        positions[number] = matches[0]
    return positions, median(heights) * 0.6 if heights else 0


def list_structure(text: str, indents: dict[int, float] | None = None, tolerance: float = 0) -> list[dict]:
    lines = text.splitlines()
    markers = [MARKER.match(line.strip()) for line in lines]
    indents = indents or {}
    roots = []
    stack = []
    previous_number = None
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        match = markers[index]
        if match:
            notation, level, number = normalize_marker(match[1])
            position = indents[index] if indents else level
            while stack and stack[-1][0] >= position - tolerance:
                stack.pop()
            node = {
                "type": "item", "marker": match[1].strip(), "notation": notation,
                "line_start": index + 1, "line_end": index + 1,
                "text": match[2], "children": [],
            }
            (stack[-1][1]["children"] if stack else roots).append(node)
            stack.append((position, node))
            previous_number = number
            continue

        following_index = next((pos for pos in range(index + 1, len(lines)) if lines[pos].strip()), None)
        following = markers[following_index] if following_index is not None else None
        restart = False
        if following and stack and line.rstrip().endswith(":"):
            _, following_level, following_number = normalize_marker(following[1])
            position = indents[following_index] if indents else following_level
            restart = abs(position - stack[-1][0]) <= tolerance and following_number == 1 and previous_number is not None
        if restart:
            # A colon before a restarted run can introduce a distinct group at the same level.
            stack.pop()
            target = stack[-1][1]["children"] if stack else roots
            target.append({
                "type": "intro", "line_start": index + 1, "line_end": index + 1,
                "text": line.strip(), "children": [],
            })
        elif stack:
            node = stack[-1][1]
            node["text"] += "\n" + line.strip()
            node["line_end"] = index + 1
        else:
            roots.append({
                "type": "intro", "line_start": index + 1, "line_end": index + 1,
                "text": line.strip(), "children": [],
            })
    if any(match is not None for match in markers):
        return roots
    return []


def model_reading(row: heading_model.Row, model: heading_model.HeadingModel) -> tuple[str, int | None] | None:
    """The heading kind and number a line reads as, from the exact parser or else the model's best class."""
    if row.exact:
        return row.exact, row.number
    if not heading_model.eligible(row):
        return None
    kind, _ = model.score(row)
    if kind == "none":
        return None
    return kind, heading_model.numeral(heading_model.printed_number(row.text, kind)) if kind in heading_model.NUMBERED else None


def is_catchword(row: heading_model.Row, kind: str, body: dict[int, list[heading_model.Row]],
                 model: heading_model.HeadingModel) -> bool:
    """The last text line of a page that repeats a heading the next page opens with.

    "Opens" is the next page's first three text lines, so a letterhead above the heading does not hide
    it. The opening's reading may itself be garbled, so only kind and number are compared, and a number
    either side could not read matches. Layout decides, not spelling: a printed catchword is often
    misread more than the heading it announces.
    """
    lines, following = body.get(row.page), body.get(row.page + 1)
    if not lines or lines[-1] is not row or not following:
        return False
    number = heading_model.numeral(heading_model.printed_number(row.text, kind)) if kind in heading_model.NUMBERED else None
    for line in following[:3]:
        if (opening := model_reading(line, model)) and opening[0] == kind and (
                number is None or opening[1] is None or number == opening[1]):
            return True
    return False


def model_headings(pages: list[dict], model: heading_model.HeadingModel, amends: bool | None = None) -> dict:
    """Headings only the model sees. ``amends`` is what the regulation's facts say; unknown reads the title."""
    found = {}
    if not any(page.get("selected_engine") == INDRA for page in pages):
        return found
    if amends is None:
        title = " ".join(block["text"] for block in pages[0].get("blocks", []))
        amends = AMENDMENT_TITLE.search(title.casefold().partition("menimbang")[0][:1600]) is not None
    data = heading_model.rows(pages, exact_model_headings)
    body = defaultdict(list)   # the text lines of each page, without header, footer, page number and stray marks
    for row in data:
        if row.label not in FURNITURE and sum(c.isalpha() for c in row.text) >= 3:
            body[row.page].append(row)
    for row in data:
        if row.label != "Page-Header" and (result := model.find(row)):
            kind, review = result
            # Number sequences in amendment quotations belong to the cited law.
            if not (amends and kind in heading_model.NUMBERED) and not is_catchword(row, kind, body, model):
                found.setdefault((row.page, row.block), []).append((row, kind, review))
    return found


def mark_possible_missed_headings(pages: list[dict], model: heading_model.HeadingModel,
                                  amends: bool | None = None) -> None:
    """Put the lines the model proposes on their page, and leave the outline and the text alone.

    Each page gets ``possible_missed_headings``: kind, score, the block and line, the line as read, and the number
    the neighbouring exact headings imply (None when they imply none).
    """
    by_page = {page["page"]: page for page in pages}
    for page in pages:
        page["possible_missed_headings"] = []
    for (n, index), proposals in model_headings(pages, model, amends).items():
        block_id = by_page[n]["blocks"][index]["id"]
        by_page[n]["possible_missed_headings"] += [
            {"kind": kind, "score": review["score"], "block_id": block_id, "line": row.line, "text": row.text,
             "number_implied_by_sequence": review["number_implied_by_sequence"]}
            for row, kind, review in sorted(proposals, key=lambda hit: hit[0].line)]


def attach_legal_structure(pages: list[dict], *, model: heading_model.HeadingModel | None = None,
                           amends: bool | None = None) -> list[dict]:
    """Annotate recognized structure without claiming a verified legal parse."""
    outline = []
    active = []
    previous_page = 0
    previous_article = None
    check_sequence = True
    last_heading = None
    predicted = model_headings(pages, model, amends) if model is not None else {}
    for page in pages:
        if page["page"] != previous_page + 1 or page["status"] == "failed":
            active.clear()
            previous_article = None
        previous_page = page["page"]
        if page["status"] == "failed":
            continue
        first_content = True
        for block_index, block in enumerate(page["blocks"]):
            if block["label"] == "Page-Footer" or not block["text"].strip():
                continue
            found = headings(page, block, first_content)
            misread = None
            if not found and previous_article:
                misread = misread_article(page, block, page["blocks"][block_index + 1:], previous_article[0])
                if misread:
                    found = [("article", misread["original"], 1)]
            if block["label"] == "Page-Header":
                if not found or (last_heading and last_heading["type"] == "article"
                                 and last_heading["label"].casefold().rstrip(".") == found[0][1].casefold().rstrip(".")):
                    continue
            first_content = False
            if found and block["label"] == "Table":
                block["structure_warning"] = "legal_headings_inside_table_candidate"
            guesses = {row.line: (kind, review) for row, kind, review in predicted.get((page["page"], block_index), ())}
            exact = {line for _, _, line in found}
            ordered = [(kind, title, line, None) for kind, title, line in found]
            if guesses:
                text = block["text"].splitlines()
                ordered.extend((MODEL_TYPES[kind], text[line - 1].strip(), line, (kind, review))
                               for line, (kind, review) in guesses.items() if line not in exact)
                ordered.sort(key=lambda hit: hit[2])
            for kind, label, line, guess in ordered:
                level = HEADING_LEVELS[kind]
                if guess:
                    model_kind, review = guess
                    parent = next((ident for depth, ident in reversed(active) if depth < level), None)
                    node = {"id": f"{block['id']}:l{line}", "block_id": block["id"], "type": kind,
                            "label": label, "page": page["page"], "line": line, "status": "needs_review",
                            "parent": parent, "review": review, "heading_kind": model_kind}
                    if model_kind in heading_model.NUMBERED:
                        node["number_as_read"] = heading_model.printed_number(label, model_kind)
                    # The review node is visible without changing the exact outline's anchors.
                    outline.append(node)
                    continue
                article = ARTICLE.fullmatch(label) if kind == "article" else None
                decimal = re.fullmatch(r"[0-9]+", article[1]) if article else None
                roman = re.fullmatch(r"[IVXLCDM]+", article[1]) if article else None
                if kind == "component" or roman:
                    check_sequence = False
                    previous_article = None
                if roman:
                    level = 4
                while active and active[-1][0] >= level:
                    active.pop()
                node = {
                    "id": f"{block['id']}:l{line}", "block_id": block["id"], "type": kind, "label": label,
                    "page": page["page"], "line": line, "status": "needs_review",
                    "parent": active[-1][1] if active else None,
                }
                if misread:
                    node["review"] = {key: value for key, value in misread.items() if key != "number"}
                number = int(decimal[0]) if decimal else misread["number"] if misread else None
                if number is not None and check_sequence:
                    if previous_article and number > previous_article[0] + 1:
                        node["review"] = {
                            "reason": "possible_article_number_gap",
                            "after": previous_article[1],
                        }
                    previous_article = number, node["id"]
                outline.append(node)
                last_heading = node
                active.append((level, node["id"]))
            if not found and active:
                block["heading_id"] = active[-1][1]
            if block["label"] == "List-Group":
                indents, tolerance = list_indents(page, block)
                items = list_structure(block["text"], indents, tolerance)
                if items:
                    method = "printed_indentation" if indents else "marker_order"
                    block["list"] = {"status": "needs_review", "method": method, "items": items}
    return outline


def possible_unmapped_annex(files: list[dict]) -> list[dict]:
    """Flag a self-reference to an annex absent from a single-file outline."""
    if len(files) != 1:
        return []
    file = files[0]
    if any(item["type"] == "component" and ANNEX.match(item["label"]) for item in file["outline"]):
        return []
    return [
        {"reason": "annex_referenced_without_detected_component", "status": "needs_review",
         "source_url": page["source_url"], "block_id": block["id"]}
        for page in file["pages"] if page["status"] != "failed"
        for block in page["blocks"] if OWN_ANNEX.search(block["text"])
    ]
