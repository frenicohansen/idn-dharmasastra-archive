# Known gaps and limits

This document lists what is missing from the Indonesian Regulations Open Dataset, what stays uncertain, and why. It reflects the archive and pipeline as built on `main`.

## 1. Missing regulations

### Switched-off `archive.org` items (829 laws)

829 regulations are missing because their `archive.org` items were switched off (made dark) on `archive.org` and are absent from the mapping:

- **PP 2007 to 2009** (`peraturan-indonesia-pp-2007`, `2008`, `2009`)
- **Perda 2002** (`peraturan-indonesia-perda-2002`)

Until those items are restored or re-archived, those years have no records in the dataset.

### Incomplete coverage of BPK

As of December 2026, BPK's statistics page listed **310,438** regulations (17,374 central, 24,089 ministry and agency, 268,926 regional, and 49 BPK regulations). The repository mapping currently holds **79,373** distinct regulations across 103 base types (83,886 files).

- **Regional regulations are the main gap.** Mayor regulations (`perwali`) are not mapped yet, and regent regulations (`perbup`) cover only a subset of Indonesia's 514 regencies and cities.
- **Listing exclusions in `data/listing`:**
  - `invalid-id` (3,634 remaining entries in the current listing): regulations whose printed numbers contain slashes (such as `148/PMK.02/2021`, mostly Finance Ministry, Bank Indonesia, Trade Ministry, and OJK regulations) were skipped before slash IDs were added; the archiver now retries them automatically on subsequent runs.
  - `no-files` (222 entries): BPK has a metadata page but no downloadable file.
  - `no-id` (33 entries): the printed number cannot form a valid unambiguous ID (for example a hyphen with no slash, or a slash with no second part).
  - `rejected` (20 entries): `archive.org` refused the upload.
  - `archive` (20 entries): a `.zip`, `.rar`, or `.7z` bundle could not be extracted, exceeded limits (500 MB or 300 files), was password-protected, or contained nested archives or unsupported file types.
- **Held-out evaluation set:** The 12 regulations in [`docs/examples/unseen-full-page-eval.json`](../examples/unseen-full-page-eval.json) are excluded from router tuning, training, and whole-archive conversion runs.
- **Failed or unbuilt records:** Any regulation whose files had zero readable pages, or where `build-dataset` detected a lost non-space character (`LostCharacters`), is left out of the published `.jsonl.gz` files and reported at build time.

## 2. Original text only (no consolidated laws)

Every regulation is published **as it was issued**. Later amendments are not merged into earlier laws.

- `bpk.status` (such as `Berlaku` or `Tidak Berlaku`), `bpk.relations` (what amends or revokes what), and `bpk.court_rulings` come from the regulation's page on `peraturan.bpk.go.id` as printed on `bpk.read_at`.
- **`null` means unknown, never "in force" or "no relations".** When BPK prints `"Belum Tersedia"` (not available), the dataset stores `null`. Regulations whose BPK page has not been fetched yet have `null` across all `bpk` fields.
- **BPK itself has errors.** Sample checks found cases where BPK lists a regulation under the wrong type (e.g. a *Peraturan Bupati* listed as a *Perda*) or prints an enactment date that differs from the scan.
- **BPK abstracts are omitted.** Only structured metadata fields, relations, and Constitutional Court rulings are kept.

## 3. Tables

### Tables of digital PDFs have no cells

In born-digital PDFs (`reader: "text_layer"`), tables are preserved as space-aligned text inside fenced Markdown code blocks (` ``` `) so columns do not collapse into prose. In `tables[]`, these entries have `"columns": null` and `"rows": null`, and `export-laws` emits no `table_row` chunks for them.

Cell extraction for digital PDFs was tested in an unseen evaluation of 108 real table pages across 51 laws using raster ruling geometry, `pdfplumber` PDF vectors, Table Transformer (`tatr`), and Docling `TableFormerV2`. No method reached the 95% exact-table bar: semi-ruled tables (multiple aligned rows inside one drawn box) caused correlated failures across geometry and vector methods (~80% exact), standalone neural models scored 13%–14% exact on Indonesian legal layouts, and requiring neural agreement reached 93.8% (15/16) on only 14.8% of tables. Digital tables therefore remain aligned text until a reliable method clears the bar.

### Automatic tables find about half of the real tables

`automatic_tables[]` (see the [README](README.md#automatic_tables)) holds cells for scanned tables that three methods agree on. It is an extra beside the text, not a fix of `tables[]`. On unseen scanned pages it found about half of the real tables: on 72 unseen pages with 47 real tables it published 23 (national 12 of 15, ministry 9 of 18, regional 2 of 14), so for regional laws about 1 table in 7. Most scanned regional pages that Indra labels `Table` are not tables (price lists, organisation charts, prose, stamp and routing slips), and the real regional tables are long money lists without ruled lines, where the three methods disagree on the number of rows; the table is then left out. Digital PDFs get none: their tables stay aligned text. Of the tables that are published, 35 of 38 had the right rows and columns (92.1%). Three kinds of error were seen: a row of dots left empty, a word printed sideways split over cells, and a letter one cell to the left. A page without an automatic table does not mean the page has no table. The tables are not linked across pages and have no header cells.

### Scanned tables can still misalign

Scanned tables (`indra_tiny`, `lightonocr_2_1b`) keep HTML-parsed cells in `tables[]` and Markdown pipe tables in `text`. Known limits:

- When a table grid disagrees with page line boxes (`table_rows_disagree_with_page`) or loses characters (`table_without_reliable_cells`), the page is marked `doubtful`.
- Some complex tables (shifted rows, merged columns, or dropped blank rows) still pass without a doubt flag, including in `lightonocr_2_1b` output because the VLM cross-check guard compares words and numbers rather than row alignment.
- VLM tables have no bounding boxes, so they are not linked across pages (`continues` is `null`).
- In digital PDFs, edge cases in layout-block detection can occasionally close a ` ``` ` block early and collapse column spacing (seen in 1 of 105 `no_problem_found` pages in the blind audit).

## 4. Pictures, maps, charts, and blank pages

- **Pictures and maps are links, not bundled images.** When a page looks like a map, chart, or drawing, `picture` is `"likely"`, `quality` becomes `"doubtful"`, and `text` inserts `[Kemungkinan gambar...](https://archive.org/...#page=N)` before any text read from the page.
- **The detector is a hint only.** Because records do not store embedded image boxes and Indra does not label figures, the rule relies on text-box coverage and scatter. In random draws of 7,242 pages, 10 of 22 inspected flags were real pictures and 12 were not (false alarms included signature pages, faint typescript, and small tables). In 20 sample laws it caught 2 of 5 whole-picture pages and missed mixed text-plus-map pages. No text is deleted automatically because of a picture flag.
- **Blank pages are not separated from unreadable pages.** A page with zero text becomes `quality: "unread"` with `[Halaman N tidak terbaca](https://archive.org/...#page=N)`, even when the physical page is blank.
- **Two texts side by side.** Two officials who sign next to each other (a council chair and a head of region) are read one after the other, each whole: the left one and then the right one, or the right one first when it starts higher than the left one (it prints the date over itself). This holds only where a line of the body runs well over both of them, a strip of 1.5 line heights stays empty between them, each has two lines or more and is a third of the page wide or more, they share two rows and open on one row. Anything else printed in two columns (two printed pages on one scan, a title row, a staircase of signatures) keeps the reader's order.
- **Furniture-only pages.** A page whose only text is removed as page furniture (for example a lone page number `- 19 -`) contributes zero characters to `text` (`start: null, end: null` in `pages[]`) and has no search chunk in `export-laws` (listed under `unresolved` in `export_manifest.json`).

## 5. Foreign treaty texts and non-Latin scripts

- **Kept in place and labelled.** Foreign-language annexes of ratification laws (English, French, Spanish, Dutch, Arabic, Russian, Chinese, Japanese, Korean, Hindi, Khmer, Georgian, etc.) are kept in page order without translation and are not forced into Indonesian `Pasal`/`ayat` headings.
- **Language labels.** Every page and text block carries an ISO 639 code or `"undetermined"`. Pages with parallel bilingual columns in aligned layout blocks are labelled `"undetermined"` so one column's language does not bleed onto short blocks of the other. In a blind audit of 271 foreign blocks, exact foreign recall was 159/173 (91.9%, 0 wrong foreign codes); false foreign calls on 3,200 Indonesian blocks were 2/3,200 (0.06%, both `id` labelled `ms`).
- **Non-Latin scripts.** Indra is a Latin-script reader and turns non-Latin scans into Latin gibberish. A census of 9,508 national laws found 2,950 non-Latin pages across 55 files (Arabic/Persian, Cyrillic, Simplified Chinese, vertical Japanese, Devanagari, Khmer, Hangul, Georgian, plus 4 six-language UN covers). Verified digital text layers solve 726 of those pages; the rest go to dedicated CPU script readers (`script_reader`, always marked `doubtful`).
- **Remaining non-Latin gaps:**
  - Pages below the script reader confidence floor (0.75, or 0.85 for vertical Japanese) and multi-script covers are left `unread` (`non_latin_script_unread`) with only the PDF link.
  - Vertical Japanese (~10.4% scanned CER), Devanagari (~11.3% digital CER), faint Georgian, and noisy Khmer remain weak.
  - In the held-out script-gate test, 18/139 foreign pages were missed by the gate (0/139 were published in the wrong script, and 0/160 Latin pages lost their Indra reading).

## 6. Files attached to the wrong law on BPK

BPK sometimes attaches the same PDF to more than one regulation, or attaches a multi-regulation archive (such as `Perda dan Perwako.rar`) to several laws.

- Confirmed wrong files (`belongs_to_another_law`) are excluded from `text`, listed under `files_of_other_laws`, and kept in `pages/` with `left_out: "belongs_to_another_law"`. If every file of a regulation belongs to another law, the regulation has empty `text` and `pages: []`.
- Ambiguous files (`cannot_tell`, about 4.3% of first files in finished records—mostly unnumbered annexes, covers, or degraded scans) stay in `text` with `owner.outcome == "cannot_tell"`.
- **Known miss:** Two regulations of the same region, number, and year but different types (for example a *Perda* and a *Perbup* with nearly identical titles) cannot always be separated by character similarity alone.
- `file_owner` relies on `data/mapping` when `build-dataset` runs; a build run without `data/mapping` omits `owner` labels.

## 7. OCR accuracy, stamps, and unflagged errors

- **Rubber stamps over names and signatures** were the most common source of misleading errors on scanned pages in the audit under the earlier quality rules. Dense ink below the letterhead can produce an `ink_outside_the_text` entry with its box and affected text range. The grid is coarse. A border can still trigger the check if the stored rules and line boxes are insufficient to place it outside the text. Faint stamps can still damage names or reading order.
- **Localized evidence.** A marked location identifies where the check found evidence. The quality label applies to the whole page.
- **Copy certifications.** In every type of law, a small learned model finds the opening of the block near a signed closing, and the lines of the block are followed by their position. Stamp ink that touches only those lines gives no doubt. A page with no signed closing loses a block too, when the law prints the same opening on a signed page; a model form with blanks keeps it, and so does a line that may hold a signatory's name beside the stamp. The published text can still include unrecognized openings, distant lines such as staff numbers, OCR lines shared with the signing column, and copies on annex pages that the law never shows on a signed page.
- **Degraded pre-1986 typewriter scans** (bleed-through, gutter loss, faint ink) remain hard to read even with `indra_mixed` and `indra_tiny_lm`, and stay `doubtful`.
- **Number disagreements.** The second reader (`pp_ocrv5_latin_mobile`) flags lines where numbers differ (`two_readers_disagree_on_a_number`) without editing the text, because neither reader wins reliably when they disagree. Both readers can also make the same mistake on clean glyphs (for example `l.` read as `1.` after `k. ...; dan`).
- **Word order on scans and text layers.** Indra occasionally splits a justified line and emits fragments out of order; `reading_order.py` repairs cases spanned by a neighbouring row, but unspanned gaps remain. Born-digital PDFs with scrambled text-layer reading order (right words, wrong order) pass Tier 1 unchecked.
- **Image bodies in legacy digital PDFs.** A digital PDF whose text layer holds only headers/footers over an image body is caught when `pdf_facts_v1` pixel facts exist (`image_body_unread`), or flagged `image_body_unverified` when raster coverage is high without pixel facts, but low-raster vector-outline bodies can still slip through.
- **Old spelling is preserved.** `text` keeps historical spelling (such as `jang`, `djakarta`, `peraturan-peraturan`) and original misprints. Only `export-laws` adds modern spelling aliases in `search_text` for pre-1973 laws using a fixed digraph table (which also adds harmless extra tokens for already-modern words containing `j`). In the fresh 80-page test of `indra_tiny_lm`, 1 of 145 word edits modernized an old spelling (`sedjumlah` to `sejumlah`).

## 8. Structure-tree limits

Only the six official Indonesian heading words (`Pasal`, `BAB`, `Bagian`, `Paragraf`, `Lampiran`, `Penjelasan`) are matched by name.

- **Unrecognized headings:** English or treaty headings (`Article`, `Section`) and headings swallowed into false tables leave their text under the previous node.
- **Explanations without a recognized title:** when the article numbers of a division start again at 1 or 2 after at least five articles, the one centred line or first line of a page before that restart that is like the word `Penjelasan` (a misread such as `PENULASAN`, or `MEMORI PENJELASAN`) becomes a `penjelasan` node. The published `text` is unchanged and `label` keeps the line as read. Where no such line stands or two do, the explanation stays under the previous node and its articles repeat the numbers of the law. This holds only for laws without Roman-numbered articles.
- **Openings (`pembuka`):** On 60 unseen laws, 56/60 had every opening block and item right. The remaining failures came from openings Indra read as a table (~1%), centred `MEMUTUSKAN` lines joined into a preceding paragraph, or misread list numerals (`I.` for `1.`).
- **Amending laws:** On 44 unseen amending laws, 100% of points and quoted articles nested correctly. Across 1,244 national amending laws, edge cases still occur when table rows sit inside an amending article or a second numbered list follows a colon without returning to the point column.
- **Chapter gaps (`missing_chapters`):** Recovery only fills single-chapter gaps backed by a centred candidate and neighbouring clean numbers. Longer gaps, ambiguous lines, and original gazette misprints stay in `missing_chapters`. A misread Roman numeral (such as `D` = 500) can produce an artificially large gap range.
- **Duplicate node IDs (`~2`, `~3`):** Repeated labels within the same parent (common in annexes or leftover letterhead fragments) receive `~2`, `~3` suffixes and are not guaranteed stable across releases.

## 9. Office documents and export quirks

- **Office formats (`.doc`, `.docx`, `.rtf`, `.xls`, `.xlsx`):** Converted offline via sandboxed LibreOffice, with OnlyOffice `x2t` fallback for word-processing files. Each file has one reading entry (`page: 1`, `source_page: null`). Its link opens the original file. Office doubts name the problem, including unresolved numbering, omitted linked content, and converter fallback.
- **Office pictures:** `office_visuals` records observed placements and the geometry check for possible unread text. Small pictures treated as decoration stay listed. The check cannot interpret picture contents. Older readings that recorded a visual without measurements report it as an unknown placement. Any text inside a picture may require reading the original.
- **Nested Office tables:** The parent cell keeps its surrounding text and the nested grid has its own entry. The nested text appears once in the published body and is searchable in that passage. Older Office readings need to be refreshed to recover the boundary between the parent cell text and its child grid.
- **Unread pages in search:** `export-laws` emits `unread` pages as `figure` chunks with empty `text`, so full-text queries in `search-laws` do not match them unless a caption is present.
