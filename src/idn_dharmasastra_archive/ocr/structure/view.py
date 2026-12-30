"""The reading view of a page: markdown, lines and blocks built from the selected candidate."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable

from ..read import office
from ..read.indra_worker import GUIDED_ENGINE
from ..record import FADED, INDRA, MIXED, SCRIPT_READER, VLM
from .reading_order import restore_order
from .tables import attach_tables, parse_table
from .headings import heading

VLM_TABLE = re.compile(r"(?is)<table\b.*?</table>")


def is_heading(line: str) -> bool:
    return heading(line) is not None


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


def set_view(file_id: str, page: dict, engine: str | None = None, *, candidate: dict | None = None) -> None:
    """Build markdown, lines and blocks from the candidate of ``engine`` (the selected one by default), without touching it.

    Indra's order of split printed lines is repaired here, so the raw reading keeps what the engine said.
    """
    engine = engine or page["selected_engine"]
    candidate = page["candidates"].get(engine) if candidate is None else candidate
    if candidate is None:
        page.update(markdown="", lines=[], blocks=[])
        return
    if engine in (INDRA, GUIDED_ENGINE, MIXED, FADED):
        reading = restore_order(candidate)
        page.update(markdown=reading["markdown"], lines=copy.deepcopy(reading["lines"]),
                    blocks=copy.deepcopy(reading["blocks"]))
    elif engine in office.ENGINES:
        page.update(markdown=candidate["text"], lines=[], blocks=copy.deepcopy(candidate["blocks"]))
        for block in page["blocks"]:
            if block["label"] == "Text" and is_heading(block["text"].strip()):
                block["label"] = "Section-Header"
            if table := block.get("table"):
                for row in table["rows"]:
                    for cell in row:
                        if "text_without_nested_tables" in cell:
                            cell["text"] = cell.pop("text_without_nested_tables")
                block["text"] = "\n".join(" | ".join(cell["text"] for cell in row) for row in table["rows"] if row)
    elif engine == SCRIPT_READER:
        page.update(markdown=candidate["text"], lines=copy.deepcopy(candidate.get("lines", [])),
                    blocks=text_blocks(candidate["text"]))
    else:
        build = vlm_blocks if engine == VLM else text_blocks
        page.update(markdown=candidate["text"], lines=[], blocks=build(candidate["text"]))
    page["blocks"] = [{**block, "id": f"{file_id}:p{page['page']}:b{number}"}
                      for number, block in enumerate(page["blocks"], 1)]


def annotate(file: dict, *, reading: Callable[[dict], tuple[str | None, dict | None]] | None = None) -> list[dict]:
    """Rebuild the stored reading views from the candidates and return the computed table links.

    ``reading`` yields ``(engine, candidate)`` for a publication view. By default the view uses the page's selected engine.
    """
    for page in file["pages"]:
        if reading is not None:
            engine, candidate = reading(page)
            set_view(file["id"], page, engine, candidate=candidate)
        else:
            set_view(file["id"], page)
    return attach_tables(file["pages"])
