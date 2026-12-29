"""The reading view of a page: markdown, lines and blocks built from the selected candidate, then the outline."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable

from ..read import office
from ..read.indra_worker import GUIDED_ENGINE
from ..record import INDRA, MIXED, VLM
from .outline import (ANNEX, ARTICLE, CHAPTER, EXPLANATION, PARAGRAPH, PART,
                      attach_legal_structure, mark_possible_missed_headings)
from .reading_order import restore_order
from .tables import attach_tables, parse_table

HEADINGS = (ARTICLE, CHAPTER, PART, PARAGRAPH, EXPLANATION)
VLM_TABLE = re.compile(r"(?is)<table\b.*?</table>")


def is_heading(line: str) -> bool:
    return bool(any(pattern.fullmatch(line) for pattern in HEADINGS)
                or ANNEX.match(line) and (len(line) <= 40 or line.startswith("LAMPIRAN")))


def text_blocks(text: str) -> list[dict]:
    """Split plain page text into paragraphs, with legal headings as their own blocks."""
    blocks, lines = [], []

    def flush(label="Text"):
        if lines:
            blocks.append({"label": label, "text": "\n".join(lines)})
            lines.clear()

    for line in text.splitlines():
        if not line.strip():
            flush()
        elif is_heading(line.strip()):
            flush()
            lines.append(line)
            flush("Section-Header")
        else:
            lines.append(line)
    flush()
    return blocks


def vlm_blocks(raw: str) -> list[dict]:
    """Turn VLM Markdown/HTML into blocks. Markup is dropped, printed words are not."""
    def prose(text):
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        text = re.sub(r"</?(?:strong|b|em|i|u|small|sub|sup)\b[^>]*>", "", text)
        text = re.sub(r"\$\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}\$", r"\1", text)
        text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
        text = re.sub(r"</?(?:div|span|p|br|center)\b[^>]*>", "\n", text)
        text = re.sub(r"(?m)^[ \t]*(?:#{1,6}|>)[ \t]+|^[ \t]*-{3,}[ \t]*$|\*\*", "", text)
        return text_blocks(text)

    blocks, end = [], 0
    for match in VLM_TABLE.finditer(raw):
        blocks += prose(raw[end:match.start()])
        try:
            table = parse_table(match[0])
            text = "\n".join(" | ".join(cell["text"] for cell in row) for row in table["rows"])
            blocks.append({"label": "Table", "text": text, "table": table})
        except ValueError:
            blocks.append({"label": "Table", "text": match[0], "table_warning": "unparsed_vlm_table"})
        end = match.end()
    return blocks + prose(raw[end:])


def set_view(file_id: str, page: dict, engine: str | None = None) -> None:
    """Build markdown, lines and blocks from the candidate of ``engine`` (the selected one by default), without touching it.

    Indra's order of split printed lines is repaired here, so the raw reading keeps what the engine said.
    """
    engine = engine or page["selected_engine"]
    candidate = page["candidates"].get(engine)
    if candidate is None:
        page.update(markdown="", lines=[], blocks=[])
        return
    if engine in (INDRA, GUIDED_ENGINE, MIXED):
        reading = restore_order(candidate)
        page.update(markdown=reading["markdown"], lines=copy.deepcopy(reading["lines"]),
                    blocks=copy.deepcopy(reading["blocks"]))
    elif engine in office.ENGINES:
        page.update(markdown=candidate["text"], lines=[], blocks=copy.deepcopy(candidate["blocks"]))
        for block in page["blocks"]:
            if block["label"] == "Text" and is_heading(block["text"].strip()):
                block["label"] = "Section-Header"
    else:
        build = vlm_blocks if engine == VLM else text_blocks
        page.update(markdown=candidate["text"], lines=[], blocks=build(candidate["text"]))
    page["blocks"] = [{**block, "id": f"{file_id}:p{page['page']}:b{number}"}
                      for number, block in enumerate(page["blocks"], 1)]


def annotate(file: dict, *, model=None, amends: bool | None = None, in_outline: bool = True,
             shown: Callable[[dict], str] | None = None) -> None:
    """Rebuild reading views, outline and table links from the candidates.

    ``shown`` names the engine whose reading a page shows; without it that is the page's selected engine.

    A ``model`` lists the lines it proposes on their pages; with ``in_outline`` they are also outline nodes.
    """
    for page in file["pages"]:
        set_view(file["id"], page, shown(page) if shown else None)
        page.pop("possible_missed_headings", None)   # a view of the last run, never part of a stored record
    if model is not None:
        mark_possible_missed_headings(file["pages"], model, amends)
    file["outline"] = attach_legal_structure(file["pages"], model=model if in_outline else None, amends=amends)
    file["table_links"] = attach_tables(file["pages"])
