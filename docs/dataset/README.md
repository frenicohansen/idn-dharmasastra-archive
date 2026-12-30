---
pretty_name: Indonesian Regulations Open Dataset
license: cc0-1.0
language:
  - id
task_categories:
  - text-retrieval
tags:
  - legal
  - legislation
  - indonesia
  - ocr
configs:
  - config_name: regulations
    data_files: "regulations/*.jsonl.gz"
  - config_name: pages
    data_files: "pages/*.jsonl.gz"
---

# Indonesian Regulations Open Dataset

Machine-extracted text, article structure, tables, and page-level OCR evidence for Indonesian statutory regulations (*peraturan perundang-undangan*).

All text is machine transcription. Nobody has proofread it (`checked_by_person` is `false` on every regulation). Every page includes a direct link to the source scan on `archive.org`. Each regulation is published **as it was issued**, not consolidated with later amendments.

## What is in this dataset

The dataset covers national, ministry, agency, and regional regulations collected from the Audit Board of Indonesia legal portal ([peraturan.bpk.go.id](https://peraturan.bpk.go.id)) and mirrored on [archive.org](https://archive.org).

### Release numbers

Final counts are filled when the release build finishes. Run the command below against the published dataset directory (`DATASET=...`) to compute every `TO FILL` entry.

| Measure | Value |
| --- | --- |
| Release version and date | `TO FILL` |
| Total regulations | `TO FILL` |
| Total pages | `TO FILL` |
| Pages labelled `no_problem_found` | `TO FILL` |
| Pages labelled `doubtful` | `TO FILL` |
| Pages labelled `unread` | `TO FILL` |
| Pages marked `picture: "likely"` | `TO FILL` |
| Regulations with BPK metadata (`bpk.read_at` not null) | `TO FILL` |
| Year range | `TO FILL` |
| Compressed size on disk | `TO FILL` |

### Regulation types

Each base regulation type has its own file pair under `regulations/<type>.jsonl.gz` and `pages/<type>.jsonl.gz`. Common types include:

| Type slug (`type`) | Indonesian name | Plain-English meaning | Regulations | Pages |
| --- | --- | --- | --- | --- |
| `uu` | Undang-Undang | Statute enacted by Parliament and the President | `TO FILL` | `TO FILL` |
| `perppu` | Peraturan Pemerintah Pengganti Undang-Undang | Government Regulation in Lieu of Law (emergency statute) | `TO FILL` | `TO FILL` |
| `pp` | Peraturan Pemerintah | Government Regulation (national implementing rule) | `TO FILL` | `TO FILL` |
| `perpres` | Peraturan Presiden | Presidential Regulation | `TO FILL` | `TO FILL` |
| `keputusan-presiden-keppres` | Keputusan Presiden | Presidential Decree | `TO FILL` | `TO FILL` |
| `instruksi-presiden-inpres` | Instruksi Presiden | Presidential Instruction | `TO FILL` | `TO FILL` |
| `peraturan-menteri-*` | Peraturan Menteri | Ministerial Regulation (one file per ministry) | `TO FILL` | `TO FILL` |
| `perda` | Peraturan Daerah | Regional Regulation (province, regency, or city) | `TO FILL` | `TO FILL` |
| `pergub` | Peraturan Gubernur | Governor Regulation | `TO FILL` | `TO FILL` |
| `perbup` | Peraturan Bupati | Regent Regulation | `TO FILL` | `TO FILL` |
| `perwali` | Peraturan Walikota | Mayor Regulation | `TO FILL` | `TO FILL` |
| `qanun` | Qanun | Regional Regulation of Aceh | `TO FILL` | `TO FILL` |
| Other types (`TO FILL` types total) | Agency, board, and special regional rules | See `index.csv` for all `type` slugs | `TO FILL` | `TO FILL` |

Command to produce the tables above from a built dataset directory:

```bash
DATASET=/path/to/dataset python3 -c '
import csv, gzip, json, os
from collections import Counter
from pathlib import Path

root = Path(os.environ["DATASET"])
rows = list(csv.DictReader((root / "index.csv").open(encoding="utf-8")))
years = [int(r["year"]) for r in rows]
by_type_regs = Counter(r["type"] for r in rows)
by_type_pages = Counter()
for r in rows:
    by_type_pages[r["type"]] += int(r["pages"])
with_bpk = 0
for p in sorted((root / "regulations").glob("*.jsonl.gz")):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            if json.loads(line)["bpk"]["read_at"] is not None:
                with_bpk += 1
size_mb = sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and p.name != "build.sqlite") / (1024 * 1024)
print("regulations:", len(rows), "types:", len(by_type_regs), "years:", f"{min(years)}-{max(years)}")
print("pages:", sum(int(r["pages"]) for r in rows),
      "no_problem_found:", sum(int(r["pages_no_problem_found"]) for r in rows),
      "doubtful:", sum(int(r["pages_doubtful"]) for r in rows),
      "unread:", sum(int(r["pages_unread"]) for r in rows),
      "likely_picture:", sum(int(r["pages_likely_picture"]) for r in rows))
print("with_bpk:", with_bpk, f"size_mb: {size_mb:.1f}")
for kind, count in by_type_regs.most_common():
    print(f"  {kind}: {count} regulations, {by_type_pages[kind]} pages")
'
```

## How it was made

1. Original regulation files (mostly PDFs, plus some Office files) and page metadata were collected from the Audit Board of Indonesia legal portal (`peraturan.bpk.go.id`) and archived on `archive.org`.
2. Each PDF page was inspected for embedded text and raster image coverage using Poppler.
3. Born-digital pages with a clean text layer were read directly from the PDF without running OCR.
4. Scanned pages and pages with broken or incomplete text layers were rendered at 300 DPI and read on CPU with Indra 1.3.1 `tiny`.
5. A machine-learning router checked each scanned page and queued hard pages (such as degraded scans and dense tables) for LightOnOCR-2-1B, whose reading was cross-checked against Indra before replacing it.
6. Every scanned line containing a digit or Roman numeral was read a second time with PP-OCRv5 mobile Latin so number disagreements could be flagged without silently changing digits.
7. Indonesian scanned pages could also receive conservative word-level edits from a character language model (`indra_tiny_lm`) and, for laws before 1986, a recognizer further trained on old scans (`indra_mixed`), and scanned pages with coloured ink (stamps, signatures) over black print could be read once more with the ink faded (`indra_tiny_faded`), taken only for lines the ink touches, while keeping every raw reading untouched.
8. Pages printed in non-Latin scripts were classified and read with dedicated CPU script readers (PP-OCRv5 and Tesseract 5), or left unread with a link to the scan when confidence was too low.
9. The dataset builder joined lines, stripped repeated headers, footers, page numbers and catchwords, checked whether each file belongs to its listed law, labelled page and block languages, and built a tree of official Indonesian headings (`BAB`, `Bagian`, `Paragraf`, `Pasal`, `Lampiran`, `Penjelasan`) and list items.
10. Every non-space character from the chosen reading appears either in the published `text` or in the page evidence `removed` list, and every page keeps a direct link to its scan on `archive.org`.

## Loading the dataset in Python

Everything uses the Python standard library (`csv`, `gzip`, `json`). No extra packages are needed.

### Find regulations in `index.csv`

```python
import csv

with open("/path/to/dataset/index.csv", encoding="utf-8", newline="") as f:
    laws = [row for row in csv.DictReader(f) if row["type"] == "uu" and row["year"] == "2007"]

for row in laws[:5]:
    print(row["id"], row["status"], f'{row["pages_doubtful"]}/{row["pages"]} doubtful', row["title"][:80])
```

### Load one regulation and read one article

```python
import gzip
import json

with gzip.open("/path/to/dataset/regulations/uu.jsonl.gz", "rt", encoding="utf-8") as lines:
    law = next(r for r in map(json.loads, lines) if r["id"] == "uu_48_2007")

print(law["bpk"]["title"])
print("Status according to BPK:", law["bpk"]["status"], "on", law["bpk"]["read_at"])

article = next(node for node in law["structure"] if node["id"] == "uu_48_2007/pasal-1")
print(law["text"][article["start"]:article["end"]])

# Find the archive.org scan links covering that article
for page in law["pages"]:
    if page["start"] is not None and page["end"] > article["start"] and page["start"] < article["end"]:
        print(f"Page {page['page']} ({page['quality']}): {page['url']}")
```

### Inspect page evidence and doubts

```python
import gzip
import json

with gzip.open("/path/to/dataset/pages/uu.jsonl.gz", "rt", encoding="utf-8") as lines:
    for page in map(json.loads, lines):
        if page["regulation"] == "uu_48_2007":
            print(page["id"], page["reader"], page["quality"], "doubts:", page["doubts"],
                  "removed:", len(page["removed"]))
```

## Files and fields

A built dataset folder holds:

```text
index.csv                      one row per regulation (spreadsheet-ready index)
regulations/<type>.jsonl.gz    one JSON object per line: text, structure, tables, automatic_tables, blocks, pages, BPK metadata
pages/<type>.jsonl.gz          one JSON object per line: raw readings, doubts, edits, removals, hyphen log
```

Machine-readable JSON Schema for `regulations/<type>.jsonl.gz` and `pages/<type>.jsonl.gz`: [`schema.json`](schema.json).

### 1. `index.csv`

UTF-8 CSV with one header row and one row per published regulation, ordered by `type` and `bpk_id`.

| Column | Meaning | Example |
| --- | --- | --- |
| `id` | Stable regulation ID (`<type>_<number>_<year>`, or `<type>-<region>_<number>_<year>`) | `uu_48_2007` |
| `bpk_id` | Regulation ID on `peraturan.bpk.go.id` | `40145` |
| `type` | Base regulation type slug (matches the `.jsonl.gz` filename) | `uu` |
| `region` | Region slug (`prov-*`, `kab-*`, `kota-*`) for regional laws, empty for national laws | `` |
| `number` | Regulation number from the ID (slash numbers become hyphenated) | `48` |
| `year` | Four-digit enactment year | `2007` |
| `title` | Official title as printed on BPK, or empty if BPK metadata is missing | `Undang-undang (UU) Nomor 48 Tahun 2007 tentang ...` |
| `status` | Legal status according to BPK (`Berlaku`, `Tidak Berlaku`, ...), or empty if unknown | `Berlaku` |
| `date_enacted` | Enactment date as printed on BPK, or empty | `28 Desember 2007` |
| `pages` | Total published pages belonging to this regulation | `6` |
| `pages_no_problem_found` | Pages where no automatic check objected | `6` |
| `pages_doubtful` | Pages where one or more automatic checks flagged a doubt | `0` |
| `pages_unread` | Pages with no usable text | `0` |
| `pages_likely_picture` | Pages flagged as a likely map, chart, or drawing | `0` |
| `files_of_other_laws` | Files attached by BPK that belong to another law and were excluded from `text` | `0` |
| `files_cannot_tell` | Files whose owning law could not be confirmed (kept in `text`) | `0` |

### 2. `regulations/<type>.jsonl.gz`

Gzipped JSON Lines (`schema.json#/$defs/regulation`). One line is one regulation.

#### Top-level fields

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `id` | `string` | Stable regulation identifier matching the main archive.org file | `"uu_48_2007"` |
| `bpk_id` | `integer` | Numeric identifier from BPK's `/Details/<bpk_id>/...` URL | `40145` |
| `type` | `string` | Base regulation type slug | `"uu"` |
| `region` | `string \| null` | Region slug for regional laws, `null` for national/ministry laws | `null` |
| `number` | `string` | Regulation number from `id` | `"48"` |
| `year` | `integer` | Four-digit year from `id` | `2007` |
| `bpk` | `object` | Facts printed on the regulation's BPK page (see below) | `{"title": "...", "status": "Berlaku", ...}` |
| `quality` | `object` | Page and file quality counts (see below) | `{"checked_by_person": false, "pages": 6, ...}` |
| `files` | `array` | Source files included in `text` (see below) | `[{"id": "uu_48_2007", ...}]` |
| `files_of_other_laws` | `array` (optional) | Present only when BPK attached files belonging to another law; excluded from `text` | `[{"id": "pp_7_2001_2", "owner": {...}}]` |
| `text` | `string` | Full regulation text in reading order, as light Markdown (never spelling-corrected) | `"##### Pasal 1\n\nPeraturan Pemerintah..."` |
| `structure` | `array` | Flat list of structural nodes with parent links and character offsets into `text` | `[{"id": "uu_48_2007/pasal-1", ...}]` |
| `missing_chapters` | `array` | Chapter numbers absent from each file or division's `BAB` sequence | `[{"number": 7, "file": "pp_62_1991", "from_page": 4, "to_page": 4}]` |
| `tables` | `array` | Structured tables and digital-PDF aligned layout blocks with offsets into `text` | `[{"id": "...", "columns": 3, "rows": [...]}]` |
| `automatic_tables` | `array` | Tables found by methods that must agree, kept apart from the text and marked as made automatically (see below); empty for most laws | `[{"id": "pp_33_2023:p4:auto0", "columns": 3, "rows": [...], "method": "indra_tiny_table_agree_v2", "url": "..."}]` |
| `blocks` | `array` | Text blocks (paragraphs, headings, tables, layout blocks) with language labels | `[{"file": "uu_48_2007", "page": 1, "start": 0, "end": 32, "language": "id", "language_from": "page"}]` |
| `pages` | `array` | Per-page character spans, readers, quality labels, languages, and scan URLs | `[{"file": "uu_48_2007", "page": 1, "start": 0, "end": 1339, ...}]` |

#### `bpk` (facts from `peraturan.bpk.go.id`)

All values are kept as BPK prints them, without parsing dates or translating words. **`null` always means unknown (missing or printed as `"Belum Tersedia"`), never "in force" or "no relations".** Treat `status` as "according to BPK on `read_at`".

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `title` | `string \| null` | Official title (`Judul`) | `"Undang-undang (UU) Nomor 48 Tahun 2007 tentang ..."` |
| `issuer` | `string \| null` | Issuing body (`T.E.U.`) | `"Indonesia, Pemerintah Pusat"` |
| `date_enacted` | `string \| null` | Enactment date (`Tanggal Penetapan`) | `"28 Desember 2007"` |
| `date_promulgated` | `string \| null` | Promulgation date (`Tanggal Pengundangan`) | `"28 Desember 2007"` |
| `date_effective` | `string \| null` | Effective date (`Tanggal Berlaku`) | `"28 Desember 2007"` |
| `gazette` | `string \| null` | State/regional gazette citation (`Sumber`) | `"LN.2007/NO.168, TLN NO.4796, LL SETNEG : 4 HLM"` |
| `status` | `string \| null` | Status printed by BPK (`Status`) | `"Berlaku"` |
| `relations` | `object \| null` | Map of BPK relation heading (e.g. `"Mengubah"`, `"Dicabut dengan"`) to a list of `{bpk_id, citation, tentang?, note?}` objects; `null` if unknown | `{"Dicabut dengan": [{"bpk_id": 50288, "citation": "UU No. 7 Tahun 1964", "tentang": "Pemungutan Bea-Bea, ..."}]}` |
| `court_rulings` | `array \| null` | Constitutional Court judicial reviews (`uji_materi`), each `{putusan, url, amar}`; `null` if unknown | `[{"putusan": "231/PUU-XXIII/2025", "url": "/DownloadUjiMateri/240/putusan_mkri_231-PUU-XXIII-2025.pdf", "amar": "Frasa ..."}]` |
| `read_at` | `string \| null` | UTC timestamp (ISO 8601) when the BPK page was read | `"2026-12-29T11:48:35+00:00"` |

#### `quality`

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `checked_by_person` | `boolean` | Always `false` in machine-built releases | `false` |
| `pages` | `integer` | Count of pages in `pages` | `6` |
| `pages_no_problem_found` | `integer` | Count of pages with `quality == "no_problem_found"` | `6` |
| `pages_doubtful` | `integer` | Count of pages with `quality == "doubtful"` | `0` |
| `pages_unread` | `integer` | Count of pages with `quality == "unread"` | `0` |
| `pages_likely_picture` | `integer` | Count of pages with `picture == "likely"` | `0` |
| `files_of_other_laws` | `integer` | Count of files moved to `files_of_other_laws` | `0` |
| `files_cannot_tell` | `integer` | Count of kept files with `owner.outcome == "cannot_tell"` | `0` |

#### `files[]` and `files_of_other_laws[]`

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `id` | `string` | File identifier (`uu_48_2007`, `uu_48_2007_2`, or `<id>_<part>_<inner>` for archive members) | `"uu_48_2007"` |
| `name` | `string \| null` | Original filename on BPK | `"UU Nomor 48 Tahun 2007.pdf"` |
| `archive_url` | `string` | Direct download URL on `archive.org` | `"https://archive.org/download/peraturan-indonesia-uu-2007/uu_48_2007.pdf"` |
| `bpk_url` | `string \| null` | Regulation detail page URL on BPK | `"https://peraturan.bpk.go.id/Details/40145/uu-no-48-tahun-2007"` |
| `sha256` | `string` | SHA-256 hex digest of the original file | `"f7baa8e4e8bdb0d7..."` |
| `pages` | `integer` | Number of pages read from this file (`1` for Office files) | `6` |
| `owner` | `object` (optional on `files`, required on `files_of_other_laws`) | File ownership check comparing the file's printed number, year, and title against BPK mapping: `{outcome, belongs_to, reason, printed, title_similarity, also?}` | `{"outcome": "belongs_here", "belongs_to": null, "reason": "number_and_year", "printed": [{"number": "48", "year": "2007"}], "title_similarity": 0.96}` |

`owner.outcome` values:
- `belongs_here`: file matches this regulation.
- `belongs_to_another_law`: file belongs to another regulation (`belongs_to` holds its `bpk_id` when known). The file is moved to `files_of_other_laws` and excluded from `text`. A regulation whose every file belongs to another law has empty `text` and `pages: []`.
- `covers_several_laws`: file prints titles of this regulation and other regulations that share the file (`also` lists the other `bpk_id` values). Kept in `text`.
- `cannot_tell`: ownership could not be confirmed (for example an unnumbered annex or poor scan). Kept in `text`.

#### `structure[]`

Each entry locates one structural unit inside `text[start:end]`.

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `id` | `string` | Citation-like identifier; duplicates get `~2`, `~3`, ... (not guaranteed stable across rebuilds) | `"uu_48_2007/pasal-1"` |
| `parent` | `string` (optional) | `id` of the enclosing node; omitted on root `file` nodes | `"uu_48_2007"` |
| `type` | `string` | One of `file`, `pembuka`, `lampiran`, `penjelasan`, `bab`, `bagian`, `paragraf`, `pasal`, `ayat`, `huruf`, `angka`, `huruf-kurung`, `angka-kurung` | `"pasal"` |
| `label` | `string` | Heading or list marker as printed in the reading | `"Pasal 1"` |
| `number` | `string` (optional) | Parsed number or letter; omitted when empty (such as `file`, `pembuka`, `penjelasan`) | `"1"` |
| `title` | `string` (optional) | Title lines following a `bab`, `bagian`, or `paragraf` heading, when present | `"KETENTUAN UMUM"` |
| `file` | `string` | `id` of the file where this node starts | `"uu_48_2007"` |
| `page` | `integer` | 1-based page number where this node starts | `3` |
| `start` | `integer` | Inclusive character offset in `text` | `3695` |
| `end` | `integer` | Exclusive character offset in `text` | `4110` |

Notes on `structure`:
- `pembuka` marks labelled opening blocks before the first heading (such as `Menimbang`, `Mengingat`, `Menetapkan`).
- `penjelasan` (official explanation) and `lampiran` (annex) start separate branches so their article numbers do not collide with the main body (`uu_48_2007/penjelasan/pasal-1`). A `penjelasan` whose title was misread (`PENULASAN`) is still found when the article numbers start again at 1 or 2; its `label` is the line as read.
- In amending laws with Roman-numbered articles (`Pasal I`, `Pasal II`), quoted headings and articles nest under the amending point (`.../pasal-I/angka-1/pasal-5`).
- A single misread `BAB` or `Pasal` heading between two clean consecutive numbers can be recovered in `structure`; its `label` stays as read while its `number` and `id` use the sequence value.

#### `missing_chapters[]`

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `number` | `integer` | Missing chapter number in a file or division's `BAB` sequence | `7` |
| `file` | `string` | File identifier | `"pp_62_1991"` |
| `from_page` | `integer` | Inclusive start page bound where the missing chapter could sit | `4` |
| `to_page` | `integer` | Inclusive end page bound | `4` |

`missing_chapters` is a navigation aid and does not mark a page `doubtful`. Some gaps reflect misprints in the original gazette rather than OCR errors.

#### `tables[]`

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `id` | `string` | Table block ID (`<file>:p<page>:b<n>`) or layout ID (`<file>:p<page>:layout<n>`) | `"uu_52_1954:p1:layout0"` |
| `file` | `string` | File identifier | `"uu_52_1954"` |
| `page` | `integer` | 1-based page number | `1` |
| `start` | `integer` | Inclusive character offset in `text` | `484` |
| `end` | `integer` | Exclusive character offset in `text` | `1097` |
| `columns` | `integer \| null` | Number of columns, or `null` for digital-PDF aligned layout blocks | `null` (or `10`) |
| `continues` | `string \| null` | `id` of the previous page's table when a scanned table continues across pages, else `null` | `null` |
| `rows` | `array \| null` | Array of rows (each row is an array of `{text, column, colspan, rowspan, header}` cells), or `null` for digital-PDF aligned layout blocks kept inside fenced code blocks (` ``` `) in `text` | `null` (or `[[{"text": "118°BT", "column": 0, "colspan": 1, "rowspan": 1, "header": true}, ...]]`) |
| `nested` | `true` (optional) | The grid came from a table inside an Office table cell. Its text is printed in place in that cell, and `start` and `end` are those of the surrounding table | `true` |

#### `automatic_tables[]`

An extra beside the text. These tables are **made automatically and not checked by a person**. `text`, `structure`, `tables`, `blocks`, page labels and doubts are the same with or without them; nothing in the text points at them. Use them to get cells where `tables[]` has none or has them wrong, and look at the page (`url`) before you rely on a cell.

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `id` | `string` | `<file>:p<page>:auto<n>` | `"pp_33_2023:p4:auto0"` |
| `file` | `string` | File identifier | `"pp_33_2023"` |
| `page` | `integer` | 1-based page number | `4` |
| `columns` | `integer` | Number of columns of the grid | `3` |
| `rows` | `array` | Row `i` holds the cells that start in row `i` of the grid, each `{text, column, colspan, rowspan, header}` as in `tables[].rows`. A cell that spans rows is listed once, in its first row, so a row can be empty. `header` is `false` everywhere: the method does not tell headers | `[[{"text": "No", "column": 0, "colspan": 1, "rowspan": 1, "header": false}, ...]]` |
| `method` | `string` | The rule that let the table through | `"indra_tiny_table_agree_v2"` |
| `url` | `string` | The PDF page on archive.org, the same link as `pages[].url` | `"https://archive.org/download/.../pp_33_2023.pdf#page=4"` |

How they are made. Only scanned pages whose Indra reading holds a `Table` block are looked at. Three models find the table and its cells on the 300 DPI page: PP-DocLayoutV4 (where the table is), an RT-DETR-L cell detector, and SLANet_plus (a structure model); the ruled lines of the page are a third source of cells. No model writes a word. Every cell is filled with the lines Indra already read, so the words are Indra's reading and only their place is new. A table is kept only when the cell detector's grid, with its text, equals the grid of the structure model or of the ruled lines, and three checks find nothing wrong: a line inside the table that no cell takes (a caption pulled into a header), a cell without text that holds ink (a dash, an asterisk or a `1` that Indra missed; a second reader, PP-OCRv5, fills it only when it is at least 90% sure), and a box ruled only round the outside with several unruled rows in it. Otherwise the page has no automatic table. The models, their revisions and the cost are in [tiered pipeline](../tiered-pipeline.md).

How good they are. On 38 tables of 38 unseen scanned pages that the rule let through (7 national, 23 ministry, 8 regional), an AI reviewer, not a person, judged on the page image whether the rows and columns were right: **35 of 38 (92.1%)**. No amount was wrong because of the structure. The bar we set for publishing without a mark was 95%, so these tables are published as a marked extra. Every cell read exactly as printed in 27 of the 38; most of the other differences are misreadings that Indra's own text has too (`≤` as `s`, `Σ` as `E`, `m²` as `m2`, dotted leaders, check boxes).

The three tables that were wrong show the kinds of error to expect:

- a row of dots (`...`) came out empty, because the dots are too small for the ink check;
- a word printed sideways fell as separate letters into three cells;
- a line such as `1. A. Izin Budidaya` was split in two, and the `A.` landed one cell to the left, in the number cell.

#### `blocks[]`

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `file` | `string` | File identifier | `"uu_48_2007"` |
| `page` | `integer` | Starting page of the block (a paragraph can continue onto the next page) | `1` |
| `start` | `integer` | Inclusive character offset in `text` | `0` |
| `end` | `integer` | Exclusive character offset in `text` | `32` |
| `language` | `string` | Predicted ISO 639 language code (`id`, `en`, `fr`, `nl`, `ru`, `zh`, ...) or `"undetermined"` | `"id"` |
| `language_from` | `string \| null` | `"text"` (direct evidence from the block), `"page"` (short block inherited its page's language), or `null` (for `"undetermined"`). Filter on `"text"` for direct evidence only | `"page"` |

#### `pages[]` (summary inside each regulation)

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `file` | `string` | File identifier | `"uu_48_2007"` |
| `page` | `integer` | 1-based PDF page number or the sequence entry `1` for an Office file | `1` |
| `source_page` | `null` (Office only) | The original Office file has no source page number for this reading | `null` |
| `office_visuals` | `array[object]` (Office only) | Observed picture placements | `[{"kind": "image", "width_mm": 25.4, "height_mm": 25.4, "may_contain_unread_text": false}]` |
| `start` | `integer \| null` | Inclusive character offset of this page in `text`, or `null` if all text on the page was stripped as furniture | `0` |
| `end` | `integer \| null` | Exclusive character offset in `text`, or `null` when `start` is `null` | `1339` |
| `reader` | `string \| null` | Engine that produced the published text (see reader table below) | `"text_layer"` |
| `picture` | `string \| null` | `"likely"` if likely a map, chart, or drawing; otherwise `null` | `null` |
| `caption` | `string \| null` | First candidate caption line on a likely picture page, else `null` | `null` |
| `scripts` | `array[string]` | Unicode script names holding at least 10% of letters on the page, most frequent first | `["LATIN"]` |
| `quality` | `string` | `"no_problem_found"`, `"doubtful"`, or `"unread"` | `"no_problem_found"` |
| `doubts` | `array[object]` | Checks and their locations, shared with the page evidence | `[]` |
| `url` | `string` | Direct `archive.org` link (`#page=N` for PDFs; plain file URL for Office files) | `"https://archive.org/download/peraturan-indonesia-uu-2007/uu_48_2007.pdf#page=1"` |
| `language` | `string` | Predicted page language (ISO 639 code or `"undetermined"`) | `"id"` |

### 3. `pages/<type>.jsonl.gz`

Gzipped JSON Lines (`schema.json#/$defs/page`). One line is one page's full audit trail, including raw readings and everything removed or changed.

| Field | Type | Meaning | Example |
| --- | --- | --- | --- |
| `id` | `string` | Page identifier `<file>:p<page>` | `"pp_26_2019:p4"` |
| `regulation` | `string` | Parent regulation `id` | `"pp_26_2019"` |
| `file` | `string` | File identifier | `"pp_26_2019"` |
| `page` | `integer` | 1-based PDF page number or the sequence entry `1` for an Office file | `4` |
| `source_page` | `null` (Office only) | The original Office file has no source page number for this reading | `null` |
| `office_visuals` | `array[object]` (Office only) | Same picture placements as in the regulation's page summary | `[]` |
| `url` | `string` | Direct `archive.org` link | `"https://archive.org/download/peraturan-indonesia-pp-2019/pp_26_2019.pdf#page=4"` |
| `reader` | `string \| null` | Engine shown in `text` (see table below) | `"indra_tiny_lm"` |
| `picture` | `string \| null` | `"likely"` or `null` | `null` |
| `caption` | `string \| null` | Candidate caption on a likely picture page, or `null` | `null` |
| `scripts` | `array[string]` | Unicode scripts with at least 10% of the page's letters | `["LATIN"]` |
| `language` | `string` | Predicted page language (ISO 639 code or `"undetermined"`) | `"id"` |
| `quality` | `string` | `"no_problem_found"`, `"doubtful"`, or `"unread"` | `"no_problem_found"` |
| `doubts` | `array[object]` | Checks and their locations | `[{"reason": "reader_check", "start": null, "end": null, "box": null}]` |
| `readings` | `object` | Raw text per engine (`text_layer`, `indra_tiny`, `indra_tiny_lm`, `indra_mixed`, `lightonocr_2_1b`, `script_reader`, ...) | `{"text_layer": "...", "indra_tiny": "...", "indra_tiny_lm": "..."}` |
| `changed_words` | `array` | Word edits applied by `indra_tiny_lm`, `indra_mixed` or `indra_tiny_faded` relative to raw `indra_tiny`, and the mark `1.` or `I.` published as `l.` between the marks `k.` and `m.` of one column: `{line, word, box, read, published}` | `[{"line": 14, "word": 0, "box": [2145.4, 1391.0, 2281.0, 1437.6], "read": "seria", "published": "serta"}]` |
| `disputed_digits` | `array` | Lines where `indra_mixed` or `indra_tiny_faded` read different digits from `indra_tiny`: `{line, box, stock, mixed or faded, words, second?, taken?}` | `[]` |
| `second_reading` | `object \| null` | PP-OCRv5 reading of numeric lines on scanned pages: `{engine, model_sha256, lines: {"<idx>": {text, conf}}, disagreements: [{line, indra, second, indra_numbers, second_numbers}]}` | `{"engine": "pp_ocrv5_latin_mobile", "model_sha256": "7888...", "lines": {"2": {"text": "- 4 -", "conf": 0.9617}}, "disagreements": []}` |
| `removed` | `array` | Page furniture lines left out of `text`: `{text, why}` | `[{"text": "- 4 -", "why": "page_number"}]` |
| `line_end_hyphens` | `array` | Line-break hyphen decisions: `{printed, kept_hyphen, evidence}` (`evidence`: `same_word_twice`, `document`, or `character_model`) | `[{"printed": "Undang-|undang", "kept_hyphen": true, "evidence": "same_word_twice"}]` |
| `left_out` | `string` (optional) | Present only as `"belongs_to_another_law"` for pages of files excluded into `files_of_other_laws` | `"belongs_to_another_law"` |

Each Office visual gives its kind (`image`, `drawing`, `object`, or `unknown`) and its placed width and height in millimetres. A null dimension means the converter supplied no usable measurement. One frame with multiple renderings is one placement. An image passes the geometry check if its longest side is at most 46 mm and at most 1.5 times its shortest side. `may_contain_unread_text` marks larger or more elongated images, unmeasured placements, drawings, and embedded objects. The array can contain pictures even when the reading has no doubts. Search citations use `page: null` for Office sources and link to the original file.

#### `reader` values

| Value | Meaning |
| --- | --- |
| `text_layer` | Embedded PDF text layer extracted with Poppler |
| `indra_tiny` | Scanned page read by Indra 1.3.1 `tiny` |
| `indra_tiny_lm` | Indra 1.3.1 `tiny` reading with character-language-model word edits (digits unchanged) |
| `indra_mixed` | Pre-1986 scanned page combining `indra_tiny` with a recognizer trained further on old scans |
| `indra_tiny_faded` | Scanned page read a second time with coloured ink (stamps, signatures) faded out; only lines the ink touches take it |
| `lightonocr_2_1b` | Hard scanned page read by LightOnOCR-2-1B and accepted or kept for review by the cross-check guard |
| `script_reader` | Non-Latin script page read by PP-OCRv5 (Cyrillic, Chinese, Korean) or Tesseract 5 (Arabic/Persian, Devanagari, Khmer, Georgian, vertical Japanese) |
| `libreoffice` | Office document (`.doc`, `.docx`, `.rtf`, `.xls`, `.xlsx`) read via sandboxed LibreOffice |
| `onlyoffice_x2t` | Fallback reader for `.doc`, `.docx`, or `.rtf` files when LibreOffice failed |
| `null` | No reading was selected (for example an unreadable non-Latin page or a failed page) |

#### `doubts` entries

| Field | Type | Meaning |
| --- | --- | --- |
| `reason` | `string` | The automatic check that reported the doubt |
| `start`, `end` | `integer \| null` | Half-open character range in the regulation's `text`. Null when a text range is unavailable or the check concerns the whole page |
| `box` | `array[number] \| null` | Left, top, right, and bottom in 300 DPI page pixels when available |

#### `doubts[].reason` values

| Value | Meaning |
| --- | --- |
| `likely_picture` | Page layout looks like a map, chart, or drawing |
| `image_body_unread` | Digital text layer leaves at least 80% of page ink unread (header/footer over an image body) |
| `image_body_unverified` | Digital page has raster coverage without pixel facts to confirm the body is text |
| `image_body_partly_unread` | Even after OCR, at least half of the image body's ink sits outside text boxes |
| `other_script` | Most letters in the published reading are not Latin script |
| `article_number_skipped` | A `Pasal` number jumped in the main run of the law (a heading may have been missed) |
| `clause_number_skipped` | A list item or `ayat` number jumped or repeated (including `l.` misread as `1.` where no `m.` follows) |
| `unreadable_number` | A digit sequence contains `?` or a garbled symbol (`©`, `®`) |
| `reader_check` | Router or VLM guard marked the page for review or queued it for Tier 3 |
| `office_picture_may_contain_unread_text` | At least one Office visual may contain text the converter did not read |
| `office_numbering_unresolved` | The converter output did not supply enough information to reconstruct a list or outline number |
| `office_external_content_omitted` | Linked Office content or a cached sheet from another workbook was left out |
| `office_converter_fallback` | LibreOffice failed and OnlyOffice supplied the reading |
| `office_display_value_unavailable` | A spreadsheet cell supplied a raw value without the displayed formatting |
| `office_no_extractable_text` | The Office converter supplied no text |
| `ink_outside_the_text` | Accepted scan has heavy ink outside text boxes below the letterhead (often a rubber stamp over names) |
| `two_readers_disagree_on_a_number` | Indra and PP-OCRv5 read different numbers on at least one line (both stored in `second_reading.disagreements`) |
| `mixed_reader_disputes_digits` | Pre-1986 mixed reader read different digits from stock Indra (stored in `disputed_digits`) |
| `faded_reader_disputes_digits` | The reading with coloured ink faded read different digits on a line the ink touches (stored in `disputed_digits`); the first reading's digits stay unless PP-OCRv5 prints the same numbers |
| `non_latin_script_ocr` | Published text came from a non-Latin script reader (always kept doubtful) |
| `non_latin_script_unread` | Non-Latin page fell below the confidence floor and was left unread with a scan link |
| `reading_order` | Overlapping or contradictory OCR block boxes made printed order uncertain |
| `table_rows_disagree_with_page` | Parsed OCR table grid split or shifted lines relative to the page boxes |
| `table_without_reliable_cells` | OCR marked a table region, but its HTML cell grid did not match the page characters |
| `text_side_by_side` | Two columns of non-table text appeared side by side on a scanned page |
| `columns_or_sentences` | Short justified digital lines had aligned word gaps that look like columns |
| `figures_without_table` | Side-by-side amounts or many loose numbers appeared outside any detected table |

#### `removed[].why` values

- `page_number`: sequential page number at top or bottom of the page.
- `repeated_on_other_pages`: running header or footer repeated in the same position across nearby pages (such as `PRESIDEN REPUBLIK INDONESIA`), unless at least half of the nearby pages also print it between their other lines (`Cukup jelas.`).
- `reader_label`: line labelled `Page-Header` or `Page-Footer` by the OCR layout model. A scanned line stays in `text` when it touches the body (right under or over a body line in its column). A block of such lines that stands clear of the body (a letterhead address under the text) is decided as a whole by its top line, which stays only when no other page prints it and it opens like an annex title (`LAMPIRAN II PERATURAN ...`), runs from the body's left margin over half its width, or is a centred heading of up to three words at the foot of a page (`ARTICLE III`); then the whole block stays.
- `catchword_of_next_page`: cue word at the bottom of a page repeating the opening words of the next page. A last line with numbers is one only when the next page opens with the same numbers (the coordinates of a map sheet are not).
- `copy_certification` identifies lines of a detached copy certification near a signed closing, or on a page that prints no closing when the law shows the same copy opening on a signed page.

## Quality and known gaps

- **Not human-verified.** Never rely on machine text alone for legal advice, court filings, or statutory compliance. Follow each page's `url` to check the official scan.
- **Measured page accuracy under the earlier quality rules.** A blind 300 DPI visual audit covered 258 non-picture pages across 144 laws.
  - `no_problem_found`: **2/105 (1.9%)** misleading errors (Wilson 95% CI 0.5%–6.7%).
  - `reader_check` only: **31/106 (29.2%)** misleading errors (95% CI 21.4%–38.5%), mostly rubber stamps over signatures/names and complex tables.
  - `reader_check` + `two_readers_disagree_on_a_number`: **30/46 (65.2%)** misleading errors (95% CI 50.8%–77.3%).
  - Clean prose pages promoted out of `reader_check` by the stored-evidence `sound_scan` rule: **0/108 (0.0%)** misleading errors on a fresh blind check of 100 laws (exact one-sided 95% upper bound 2.7%).
- **Guided word edits.** On a fresh blind test of 80 pages, `indra_tiny_lm` changed 145 words: 140 fixed, 1 damaged (modernized an old 1950s spelling), 4 neutral, 0 digits changed.
- **Language labels.** On a blind audit of 271 foreign blocks and 3,200 domestic blocks, foreign recall was 159/173 (91.9%; 0 wrong foreign codes; misses were unreadable non-Latin scans or short fragments) and false foreign calls on Indonesian blocks were 2/3,200 (0.06%).
- **Known gaps.** 829 laws sit in switched-off `archive.org` items (PP 2007–2009 and Perda 2002). Digital PDF tables are kept as aligned text without cells. Maps and charts are links. Foreign treaty annexes are kept untranslated and labelled. Full details are in [`known-gaps.md`](known-gaps.md).

## Licence

- **Dataset files (compilation, structure, and metadata):** [CC0 1.0 Universal](../../data/LICENSE).
- **Source regulation texts:** Under Indonesian Law No. 28 of 2014 on Copyright (*UU No. 28 Tahun 2014 tentang Hak Cipta*), Article 42 letter b, statutory regulations (*peraturan perundang-undangan*) are not protected by copyright. This statement is informational and is not legal advice. See [`publication.md`](publication.md) for caveats covering annexed maps, technical standards, international treaties, and BPK metadata.
- **Pipeline code:** [Apache-2.0](../../LICENSE).
- **OCR and classification models:** Indra 1.3.1 `tiny`, `indra-mixed`, LightOnOCR-2-1B, PP-OCRv5 mobile models, `page-script-id-agent`, and Tesseract `tessdata_best` are Apache-2.0. The fastText language-ID weights (`NeuML/language-id-quantized`, CC BY-SA 3.0) are used only as a classifier to emit ISO 639 metadata tags and are not distributed in the dataset files.

## How to cite

Plain text:

> Indonesian Regulations Open Dataset, release `TO FILL` (`TO FILL` date), built from JDIH BPK (`peraturan.bpk.go.id`) and `archive.org`. Available at `TO FILL` (DOI: `TO FILL`).

BibTeX:

```bibtex
@dataset{idn_dharmasastra_archive_TO_FILL,
  title     = {Indonesian Regulations Open Dataset},
  author    = {TO FILL},
  year      = {TO FILL},
  version   = {TO FILL},
  publisher = {TO FILL},
  doi       = {TO FILL},
  url       = {TO FILL}
}
```

## How to report an error

Open an issue on the [project repository](https://github.com/frenicohansen/idn-dharmasastra-archive/issues) and include:

1. The regulation `id` (for example `uu_48_2007`) and `bpk_id`.
2. The `file` and `page` number, plus the `archive.org` `url`.
3. The wrong text in the dataset and what the scan shows.

No page text is changed without checking the original scan.
