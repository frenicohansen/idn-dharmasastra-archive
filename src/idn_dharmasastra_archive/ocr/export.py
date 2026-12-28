"""Export canonical regulation records to search/RAG JSONL chunks and static HTML.

Chunk ``text`` is the selected engine's reading with layout markup removed; it is
never spelling-corrected. ``search_text`` is a separate lowercased copy that also
carries modern spellings for pre-1973 documents. Nothing here verifies a
transcription: check ``quality_status`` and follow ``sources`` to the scan.
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .tables import AMOUNT
from .tiered import annotate

FURNITURE = {"Page-Header", "Page-Footer"}
VISUAL = ("picture", "figure", "chart", "diagram", "image")
CHART_TITLE = re.compile(r"(?m)^\s*(?:BAGAN|STRUKTUR ORGANISASI)\b")
DIALECT = re.compile("oe|dj|tj|nj|sj|ch|j")
HISTORICAL = {"oe": "u", "dj": "j", "tj": "c", "nj": "ny", "sj": "sy", "ch": "kh", "j": "y"}
STATUS_RANK = ("auto_accepted", "needs_review", "tier3_queued", "failed")
GUARD_RANK = ("agree", "needs_review", "reject_fallback_to_ocr")
ENGINE_NAMES = {"poppler": "Poppler text layer", "indra_tiny": "Indra tiny OCR",
                "lightonocr_2_1b": "LightOnOCR-2-1B", "libreoffice": "LibreOffice structured text",
                "onlyoffice_x2t": "OnlyOffice structured text"}


def identity(record: dict) -> dict:
    jenis, nomor, tahun = re.match(r"^(.+?)_([^_]+)_(\d{4})", record["files"][0]["id"]).groups()
    return {"bpk_id": record["bpk_id"], "regulation_id": f"{jenis}_{nomor}_{tahun}", "jenis": jenis,
            "nomor": nomor, "tahun": int(tahun),
            "title": f"{jenis.replace('-', ' ').upper()} {nomor}/{tahun}"}


def part_role(file: dict) -> str:
    name = (file.get("bpk_filename") or "").casefold()
    if "penjelasan" in name:
        return "explanation"
    if "lampiran" in name:
        return "annex"
    return "body" if file.get("part", 1) == 1 and not file.get("inner") else "attachment"


def historical_spelling(word: str) -> str:
    """Map old digraphs in one pass so new j from dj is preserved."""
    return DIALECT.sub(lambda match: HISTORICAL[match[0]], word)


def search_text(text: str, year: int) -> str:
    words = re.findall(r"[^\W_]+", text.casefold())
    if year < 1973:
        words += dict.fromkeys(modern for word in words if (modern := historical_spelling(word)) != word)
    return " ".join(words)


def table_grid(table: dict) -> list[list[str]]:
    """Expand spans so every row carries the value printed for each column."""
    grid = [[""] * table["column_count"] for _ in table["rows"]]
    for number, row in enumerate(table["rows"]):
        for cell in row:
            for below in range(number, min(number + cell["rowspan"], len(grid))):
                for column in range(cell["column"], cell["column"] + cell["colspan"]):
                    grid[below][column] = cell["text"]
    return grid


def header_rows(table: dict) -> int:
    rows = table["rows"]
    count = 0
    while count < len(rows) and any(cell["header"] for cell in rows[count]):
        count += 1
    if not count and len(rows) > 1 and not any(AMOUNT.fullmatch(cell["text"]) for cell in rows[0]):
        count = 1
    return count


def is_column_guide(row: list[str]) -> bool:
    return len(row) > 1 and " ".join(row).split() == [str(n) for n in range(1, len(row) + 1)]


def column_labels(table: dict) -> tuple[list[str], int]:
    grid, count = table_grid(table), header_rows(table)
    while count < len(grid) and is_column_guide(grid[count]):
        count += 1
    labels = [" ".join(dict.fromkeys(row[column] for row in grid[:count]
                                     if row[column] and not is_column_guide(row)))
              for column in range(table["column_count"])]
    return labels, count


def file_tables(file: dict) -> dict[str, dict]:
    """Column labels and supporting pages per table, inheriting across linked pages."""
    previous = {link["to"]: link["from"] for link in file.get("table_links", [])}
    tables = {}
    for page in file["pages"]:
        for block in page["blocks"]:
            if "table" not in block:
                continue
            labels, start = column_labels(block["table"])
            pages = [page["page"]]
            earlier = tables.get(previous.get(block["id"]))
            if earlier and not any(labels) and len(earlier["labels"]) == len(labels):
                labels, pages = earlier["labels"], sorted({*earlier["pages"], page["page"]})
            tables[block["id"]] = {"labels": labels, "start": start, "pages": pages}
    return tables


def chain(node_id: str | None, nodes: dict) -> list[str]:
    labels = []
    while node_id:
        labels.append(nodes[node_id]["label"])
        node_id = nodes[node_id]["parent"]
    return labels[::-1]


def source_ref(file: dict, page: dict, block_ids=()) -> dict:
    number = page.get("source_page", page["page"])
    url = f"{file['archive_url']}#page={number}" if number is not None else file["archive_url"]
    return {"file_id": file["id"], "sha256": file["sha256"], "page": number,
            "url": url, "block_ids": list(block_ids)}


def page_fields(pages: list[dict]) -> dict:
    engines = {page["selected_engine"] for page in pages}
    guards = [page["vlm_guard"]["status"] for page in pages if "vlm_guard" in page]
    flags = set()
    for page in pages:
        flags.update((page.get("quality") or {}).get("reasons", []))
        flags.update(page.get("vlm_guard", {}).get("flags", []))
    return {
        "quality_status": max((page["status"] for page in pages), key=STATUS_RANK.index),
        "tier": max(page["tier"] for page in pages),
        "selected_engine": engines.pop() if len(engines) == 1 else "mixed",
        "vlm_guard_status": max(guards, key=GUARD_RANK.index) if guards else None,
        "review_flags": sorted(flags),
    }


def segments(block: dict, nodes: list[dict]) -> list[tuple[dict | None, str]]:
    """Split a block at the outline headings it contains."""
    lines = block["text"].splitlines()
    starts = {node["line"]: node for node in nodes}
    found, current, node = [], [], None
    for number, line in enumerate(lines, 1):
        if number in starts:
            if current:
                found.append((node, "\n".join(current)))
            node, current = starts[number], []
        current.append(line)
    if current:
        found.append((node, "\n".join(current)))
    return found


def file_records(record: dict, file: dict, meta: dict) -> list[dict]:
    nodes = {node["id"]: node for node in file["outline"]}
    by_block = {}
    for node in file["outline"]:
        by_block.setdefault(node["block_id"], []).append(node)
    tables = file_tables(file)
    pages_by_number = {page["page"]: page for page in file["pages"]}
    source_pages = {page.get("source_page", page["page"]): page for page in file["pages"]}
    base = {**{key: meta[key] for key in ("bpk_id", "regulation_id", "jenis", "nomor", "tahun")},
            "part_role": part_role(file)}
    record_flags = {flag["block_id"]: flag["reason"] for flag in record.get("review_flags", [])}
    output, chunk, headings, crumbs = [], None, [], []
    clauses = 0

    def emit(kind, identifier, breadcrumb, text, sources, extra=None, **overrides):
        fields = page_fields([source_pages[source["page"]] for source in sources])
        fields["review_flags"] = sorted({*fields["review_flags"], *overrides.pop("flags", ())})
        output.append({"kind": kind, "id": identifier, **base,
                       "breadcrumb": [meta["title"], *breadcrumb], "text": text,
                       "search_text": search_text(text, meta["tahun"]), **fields, **overrides,
                       "sources": sources, **(extra or {})})

    def add(text, number, block_id):
        nonlocal chunk
        if chunk is None:
            chunk = {"breadcrumb": crumbs, "article": False, "text": [], "sources": {}, "flags": set()}
        chunk["text"].append(text)
        chunk["sources"].setdefault(number, {})[block_id] = None
        if block_id in record_flags:
            chunk["flags"].add(record_flags[block_id])

    def close():
        nonlocal chunk, clauses
        if chunk:
            sources = [source_ref(file, pages_by_number[number], blocks) for number, blocks in chunk["sources"].items()]
            clauses += 1
            emit("clause", f"{file['id']}:c{clauses}",
                 chunk["breadcrumb"], "\n".join(chunk["text"]), sources, flags=chunk["flags"])
        chunk = None

    def take_headings():
        nonlocal headings
        for text, number, block_id in headings:
            add(text, number, block_id)
        headings = []

    for page in file["pages"]:
        number = page["page"]
        content = [block for block in page["blocks"] if block["text"].strip()
                   and (block["label"] not in FURNITURE or block["id"] in by_block)]
        content = content or [block for block in page["blocks"] if block["text"].strip()]
        # Indra marks no pictures, so a printed chart title also flags the page for a crop.
        visuals = [block for block in page["blocks"]
                   if any(word in block["label"].casefold() for word in VISUAL)
                   or CHART_TITLE.search(block["text"])]
        for index, block in enumerate(content):
            for node, text in segments(block, by_block.get(block["id"], [])):
                if node is None:
                    take_headings()
                    add(text, number, block["id"])
                elif node["type"] == "article":
                    close()
                    crumbs = chain(node["parent"], nodes)
                    take_headings()
                    add(text, number, block["id"])
                    chunk.update(breadcrumb=chain(node["id"], nodes), article=True)
                    if "review" in node:
                        chunk["flags"].add(node["review"]["reason"])
                else:
                    close()
                    crumbs = chain(node["id"], nodes)
                    headings.append((text, number, block["id"]))
            if "table" in block:
                info, grid = tables[block["id"]], table_grid(block["table"])
                context = chunk["breadcrumb"] if chunk else crumbs
                sources = [source_ref(file, pages_by_number[p], [block["id"]] if p == number else [])
                           for p in info["pages"]]
                for row_number, row in enumerate(grid[info["start"]:], 1):
                    fields = [{"label": label or f"column {column}", "value": value}
                              for column, (label, value) in enumerate(zip(info["labels"], row), 1) if value]
                    if fields:
                        text = " > ".join([meta["title"], *context]) + ". " + "; ".join(
                            f"{field['label']}: {field['value']}" for field in fields)
                        emit("table_row", f"{block['id']}:r{row_number}", context, text, sources,
                             {"fields": fields})
        for block in visuals:
            emit("figure", f"{block['id']}:figure", crumbs, block["text"],
                 [source_ref(file, page, [block["id"]])], {"bbox": block.get("bbox"), "caption": block["text"]},
                 quality_status="visual_crop_required")
        if not content and not visuals:
            emit("figure", f"{file['id']}:p{number}:figure", crumbs, "", [source_ref(file, page)],
                 {"bbox": None, "caption": ""},
                 quality_status="failed" if page["status"] == "failed" else "visual_crop_required")
        if chunk and not chunk["article"]:
            close()
    take_headings()
    close()
    return output


def regulation_records(record: dict) -> list[dict]:
    meta = identity(record)
    return [item for file in record["files"] if file["pages"] for item in file_records(record, file, meta)]


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def badge(text: str) -> str:
    return f'<span class="badge {esc(text)}">{esc(text.replace("_", " "))}</span>'


def render_list(items: list[dict]) -> str:
    out = ['<ul class="legal">']
    for item in items:
        marker = f'<span class="marker">{esc(item["marker"])}</span> ' if "marker" in item else ""
        out.append(f'<li>{marker}{esc(item["text"])}'
                   f'{render_list(item["children"]) if item["children"] else ""}</li>')
    return "".join(out) + "</ul>"


def render_table(table: dict) -> str:
    head = header_rows(table)
    # A header cell spanning into the body would be split by thead; keep those rows together.
    for number, row in enumerate(table["rows"]):
        if number < head:
            head = max([head, *(min(number + cell["rowspan"], len(table["rows"])) for cell in row)])
    out = ["<table>"]
    for tag, rows in (("thead", table["rows"][:head]), ("tbody", table["rows"][head:])):
        if not rows:
            continue
        out.append(f"<{tag}>")
        occupied = {}
        for number, row in enumerate(rows):
            out.append("<tr>")
            column = 0
            for cell in row:
                while column < cell["column"]:
                    if occupied.get(column, 0) <= number:
                        out.append("<td></td>")
                    column += 1
                name = "th" if tag == "thead" or cell["header"] else "td"
                scope = f' scope="{"col" if tag == "thead" else "row"}"' if name == "th" else ""
                spans = "".join(f' {key}="{value}"' for key, value in
                                (("colspan", cell["colspan"]), ("rowspan", min(cell["rowspan"], len(rows) - number)))
                                if value > 1)
                out.append(f"<{name}{scope}{spans}>{esc(cell['text'])}</{name}>")
                column = cell["column"] + cell["colspan"]
                for covered in range(cell["column"], column):
                    occupied[covered] = number + cell["rowspan"]
            out.append("</tr>")
        out.append(f"</{tag}>")
    return "".join(out) + "</table>"


def render_crosscheck(page: dict) -> str:
    guard = page.get("vlm_guard")
    if not guard or guard["status"] == "agree":
        return ""
    ocr = "\n".join(line["text"] for line in page["candidates"]["indra_tiny"]["lines"])
    shown = ENGINE_NAMES[page["selected_engine"]]
    return (f'<details><summary>Cross-check {esc(guard["status"].replace("_", " "))}: '
            f'{esc(", ".join(guard["flags"]))}. Shown above: {esc(shown)}.</summary><div class="diff">'
            f'<div><h4>CPU OCR (Indra tiny)</h4><pre>{esc(ocr)}</pre></div>'
            f'<div><h4>VLM (LightOnOCR-2-1B)</h4><pre>{esc(page["candidates"]["lightonocr_2_1b"]["text"])}</pre></div>'
            f'</div><h4>Differences</h4><pre>{esc(json.dumps(guard["diffs"], ensure_ascii=False, indent=1))}</pre>'
            "</details>")


STYLE = """body{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}
p.text{white-space:pre-wrap}pre{white-space:pre-wrap;background:#f5f5f5;padding:.5rem}
table{border-collapse:collapse;margin:1rem 0}td,th{border:1px solid #888;padding:.25rem .5rem;text-align:left;vertical-align:top}
ul.legal{list-style:none}.badge{border:1px solid #666;border-radius:.3rem;padding:0 .3rem;margin-right:.3rem;font-size:.85em}
.tier3_queued,.needs_review,.failed,.incomplete{background:#fff0c2}.page{border-top:1px solid #ccc;margin-top:1.5rem}
.diff{display:grid;grid-template-columns:repeat(auto-fit,minmax(18rem,1fr));gap:1rem}"""


def document(title: str, body: str) -> str:
    return ('<!doctype html>\n<html lang="id"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{esc(title)}</title><style>{STYLE}</style></head><body><main>{body}</main></body></html>\n")


def regulation_html(record: dict) -> str:
    meta = identity(record)
    summary = record["tier_summary"]
    body = [f'<p><a href="index.html">All regulations</a></p><h1>{esc(meta["title"])}</h1>',
            f'<p>BPK ID {record["bpk_id"]}. {badge(record["status"])}'
            + "".join(f'<span class="badge">{esc(key)}: {summary[key]}</span>'
                      for key in ("tier1", "tier2", "tier3_merged", "tier3_queued", "failed") if summary[key])
            + "</p><p>Machine transcription, not verified by a person. Check the linked scan.</p>"]
    toc = [f'<li><a href="#{esc(node["id"])}">{esc(node["label"])}</a></li>'
           for file in record["files"] for node in file["outline"]]
    if toc:
        body.append(f'<nav aria-label="Contents"><h2>Contents</h2><ul>{"".join(toc)}</ul></nav>')
    for file in record["files"]:
        body.append(f'<section><h2>{esc(file["id"])} ({esc(part_role(file))})</h2>')
        if not file["pages"]:
            body.append(f'<p>Not converted: {esc(file["status"])}. '
                        f'<a href="{esc(file["archive_url"])}">Original file</a></p>')
        by_block = {}
        for node in file["outline"]:
            by_block.setdefault(node["block_id"], []).append(node)
        for page in file["pages"]:
            source = source_ref(file, page)
            label = f"[p.{source['page']}]" if source["page"] is not None else "Original file"
            engine = ENGINE_NAMES.get(page["selected_engine"], "no reading")
            body.append(f'<div class="page"><p><a href="{esc(source["url"])}">{label}</a> '
                        f'{badge(page["status"])}<span class="badge">tier {page["tier"]}</span>'
                        f'<span class="badge">{esc(engine)}</span></p>')
            if source["page"] is None and page["status"] == "needs_review":
                reasons = page["quality"]["reasons"]
                body.append(f'<p>Review flags: {esc(", ".join(reason.replace("_", " ") for reason in reasons))}</p>')
            for block in page["blocks"]:
                nodes = by_block.get(block["id"], [])
                if "table" in block:
                    body.extend(f'<span id="{esc(node["id"])}"></span>' for node in nodes)
                    body.append(render_table(block["table"]))
                elif block.get("list") and not nodes:
                    body.append(render_list(block["list"]["items"]))
                else:
                    for node, text in segments(block, nodes):
                        if node:
                            level = 3 if node["type"] in {"component", "chapter"} else 4
                            first, _, text = text.partition("\n")
                            body.append(f'<h{level} id="{esc(node["id"])}">{esc(first)}</h{level}>')
                        if text.strip():
                            body.append(f'<p class="text">{esc(text)}</p>')
            body.append(render_crosscheck(page) + "</div>")
        body.append("</section>")
    return document(meta["title"], "".join(body))


def index_html(rows: list[dict]) -> str:
    body = ['<h1>Regulations</h1><label>Filter <input type="search" id="filter"></label>'
            "<table><thead><tr>" + "".join(f'<th scope="col">{name}</th>' for name in
                                           ("Regulation", "Jenis", "Year", "Pages by tier", "Status", "Chunks"))
            + "</tr></thead><tbody>"]
    for row in rows:
        tiers = ", ".join(f"{key} {value}" for key, value in row["tiers"].items() if value)
        chunks = ", ".join(f"{key} {value}" for key, value in row["chunks"].items())
        body.append(f'<tr><th scope="row"><a href="{row["bpk_id"]}.html">{esc(row["title"])}</a></th>'
                    f'<td>{esc(row["jenis"])}</td><td>{row["tahun"]}</td><td>{esc(tiers)}</td>'
                    f'<td>{badge(row["status"])}</td><td>{esc(chunks)}</td></tr>')
    body.append("</tbody></table><script>document.getElementById('filter').addEventListener('input',e=>{"
                "const q=e.target.value.toLowerCase();for(const r of document.querySelectorAll('tbody tr'))"
                "r.hidden=!r.textContent.toLowerCase().includes(q)})</script>")
    return document("Regulations", "".join(body))


def export(source: Path, out: Path, compress: bool = False, html: bool = True) -> dict:
    """Write chunks and HTML one regulation at a time, so memory does not grow with the corpus."""
    paths = sorted(source.glob("*.json"), key=lambda path: path.name)
    if not paths:
        raise ValueError(f"no regulation records in {source}")
    out.mkdir(parents=True, exist_ok=True)
    if html:
        (out / "html").mkdir(exist_ok=True)
    totals = {key: Counter() for key in ("tiers", "engines", "vlm_guard", "chunks", "page_status")}
    rows, unresolved, pages = [], [], 0
    with ExitStack() as streams:
        outputs = [streams.enter_context((out / "records.jsonl").open("w", encoding="utf-8"))]
        if compress:
            outputs.append(streams.enter_context(gzip.open(out / "records.jsonl.gz", "wt", encoding="utf-8")))
        for path in paths:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("schema_version") != 2:
                raise ValueError(f"{path}: expected a tiered-laws record (schema_version 2)")
            for file in record["files"]:
                annotate(file)  # views come from the candidates, so records written before a view fix export with it
            items = regulation_records(record)
            for item in items:
                line = json.dumps(item, ensure_ascii=False) + "\n"
                for stream in outputs:
                    stream.write(line)
            summary, meta = record["tier_summary"], identity(record)
            tiers = {key: summary[key] for key in ("tier1", "tier2", "tier3_merged", "tier3_queued", "failed")}
            chunks = Counter(item["kind"] for item in items)
            totals["tiers"].update(tiers)
            totals["engines"].update(summary["engines"])
            totals["vlm_guard"].update(summary["vlm_guard"])
            totals["page_status"].update(summary["statuses"])
            totals["chunks"].update(chunks)
            pages += summary["pages"]
            cited = {(source["file_id"], source["page"]) for item in items for source in item["sources"]}
            for file in record["files"]:
                if file["status"] != "processed":
                    unresolved.append({"file_id": file["id"], "status": file["status"]})
                for page in file["pages"]:
                    number = page.get("source_page", page["page"])
                    if (file["id"], number) not in cited:
                        unresolved.append({"file_id": file["id"], "page": number, "status": "uncited"})
                    if number is None and page["status"] == "needs_review":
                        unresolved.append({"file_id": file["id"], "page": None, "status": "needs_review",
                                           "reasons": page["quality"]["reasons"]})
            if html:
                rows.append({**meta, "status": record["status"], "tiers": tiers, "chunks": dict(chunks)})
                (out / "html" / f"{record['bpk_id']}.html").write_text(regulation_html(record), encoding="utf-8")
    if html:
        (out / "html" / "index.html").write_text(index_html(rows), encoding="utf-8")
    manifest = {
        "regulations": len(paths), "pages": pages,
        **{key: dict(value) for key, value in totals.items()},
        "tier3_queued_pages": totals["tiers"]["tier3_queued"], "unresolved": unresolved,
    }
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, help="directory of regulation JSON files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gzip", action="store_true", help="also write records.jsonl.gz")
    parser.add_argument("--skip-html", action="store_true", help="write only records.jsonl and the manifest")
    args = parser.parse_args(argv)
    try:
        manifest = export(args.records, args.out, args.gzip, not args.skip_html)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
