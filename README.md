# idn-dharmasastra-archive

Archive of Indonesian regulation PDFs from [peraturan.bpk.go.id](https://peraturan.bpk.go.id)
(JDIH BPK) on [archive.org](https://archive.org), with a mapping from each archive.org copy back
to its BPK original.

## How it works

The workflow `.github/workflows/archive-bpk.yml` (manual run) does, for one type of regulation
(`uu`, `perppu`, `pp`, `perpres`, a regional type such as `perda`, a ministry or agency type, or `all` of them):

1. Walks BPK's listing (the pages already walked are kept in `data/listing/<jenis>.txt`, or
   `data/listing/<jenis>/<region>.txt` for regional types, so a run only reads what is new) and downloads each regulation's PDFs.
2. Uploads each PDF to archive.org.
3. Commits one mapping file per PDF to this repo, and the facts BPK prints on the regulation's page (title, dates, status, relations to other regulations) to `data/facts`, see [Facts](#facts-from-the-bpk-page).

Regulations that already have a mapping are skipped, so runs resume. A run stops starting new
regulations after 5 h 25 min (GitHub stops jobs at 6 h), commits, and starts the next run by
itself while work is left. A run that fails does not chain.

## Ids and layout

Ids are `<jenis>_<nomor>_<tahun>`, e.g. `uu_4_2009` or `peraturan-menteri-keuangan_12_2020`. Regional ids carry the region, since every region has its own no. 5: `perda-kab-kudus_5_2026`. Regional types are walked one region at a time with BPK's `entitas` filter; `data/regions.yaml` maps each entitas id to its slug (`517: kab-aceh-timur`). A number BPK prints with a slash (`148/PMK.02/2021`) has its alphanumeric parts joined by `-`: `peraturan-menteri-keuangan_148-pmk-02-2021_2021`. The id of a plain number never has a `-` in its number and this one always has, so the two kinds cannot be the same id; the number as printed goes into the mapping as `bpk_nomor` (and into `nomor` of the release). A number so long that the id would pass 100 characters is cut at a part and ends in 6 hex digits of a digest of the whole number, the same on every run. A number with a `-` and no slash, or a slash and no second part, has no id (tag `no-id`). Two regulations never share an id: the second is reported and left out. A
regulation with several files gets `uu_4_2009_2`, `uu_4_2009_3`, … in BPK's order. Every file keeps its real extension (`uu_4_2009_2.docx`, `…_3.xlsx`), found from its first bytes, and sits in the same item as the PDFs, right after the main file in the item's alphabetical list. A `.zip`, `.rar` or `.7z` is not uploaded itself: its files are, one level deep. A single file takes the archive's own place among BPK's files (`perda-kab-pekalongan_1_2018.pdf`, or `…_2.pdf` after a main PDF); several are `<id>_<n>_<k>.<ext>` (`n`: the archive's place, `k`: counted in path order), e.g. `perda-kab-pekalongan_1_2018_1_2.docx`. Their mapping files carry `inner_path` (the path inside the archive) and the archive's BPK url, name and `bpk_sha256`, so the files of one archive share them. Password-protected, damaged or oversized archives (500 MB, 300 files) are skipped and the regulation tagged `archive`; so are files in them that are not PDF, Office or RTF, and archives in archives. Extracting needs 7-Zip (`7zz`).

| What | Where |
|---|---|
| archive.org item (one per type and year) | `peraturan-indonesia-<jenis>-<tahun>` |
| file in the item | `<id>.<ext>` (`pdf`, `docx`, `xlsx`, …) |
| download URL | `https://archive.org/download/peraturan-indonesia-<jenis>-<tahun>/<id>.<ext>` |
| mapping | `data/mapping/<jenis>/<tahun>/<id>.yaml` |
| facts of the BPK page | `data/facts/<jenis>.jsonl`, or `data/facts/<jenis>/<region>.jsonl` |

A mapping file:

```yaml
id: uu_4_2009
bpk_id: 38578   # the number in bpk_detail_url; the PDFs of one regulation share it
bpk_nomor: 148/PMK.02/2021   # only when the number has a slash: the number as printed (the id has 148-pmk-02-2021)
bpk_detail_url: https://peraturan.bpk.go.id/Details/38578/uu-no-4-tahun-2009
bpk_url: https://peraturan.bpk.go.id/Download/...
bpk_filename: ...
archive_item: peraturan-indonesia-uu-2009
archive_url: https://archive.org/download/peraturan-indonesia-uu-2009/uu_4_2009.pdf
sha256: ...
bytes: 123456
uploaded_at: '2026-11-27T10:00:00+00:00'
```

## Running

Actions → *Archive BPK PDFs* → Run workflow.

| Input | Meaning |
|---|---|
| `jenis` | `uu`, `perppu`, `pp`, `perpres`, the regional `perda`, `perbup`, `pergub`, `perwali`, `qanun`, `perdasus-papua`, `perda-istimewa`, any other type of BPK's *Jenis* page as lowercase words with dashes (`peraturan-menteri-keuangan`), or `all` (the regional ones come last) |
| `shards` | archivers to run side by side (1–16, default 8) for a regional type or `all`; each owns the regions that hash to its number, so they never touch the same files. Each shard chains by itself |
| `limit` | max regulations to upload (0 = all; runs chain by themselves) |
| `rescan` | walk BPK's whole listing again (slow, ~3 s a page), to find regulations added in the middle of it; a normal run only reads the front and what is new. Chained runs do not repeat it |
| `retry_skipped` | look again at regulations the listing tags as left alone, see below |

Try `limit=1` first.

### Tags in the listing

When a run leaves a regulation alone for good, its line in `data/listing` gets a tag after the path
(`/Details/… no-files`), so later runs do not fetch it again: `no-metadata`, `no-files` (BPK has no
file), `no-id` (the number cannot make an id, see above; runs before the slash ids wrote `invalid-id`, which the next run reads again once), `rejected` (archive.org refuses the content),
`archive` (uploaded, except an archive that could not be extracted, or files in one that were left out). Network errors, rate limits and Cloudflare are
not tagged and are tried again. `retry_skipped` looks at the tagged ones again, `rescan` drops all tags.

## Facts from the BPK page

The archiver opens each regulation's page on BPK and keeps what is printed there, as printed, in `data/facts`. It is a folder of its own beside `data/mapping`, because everything that reads the mapping takes every `*.yaml` under it. One file per scope of `data/listing` (a type, or a region of a regional type): the shards of a run own disjoint scopes, so no two write the same file, and `.gitattributes` makes git keep both sides when two appends to one file meet in a rebase. One JSON line per page read, appended; with several lines for a regulation the last is the newest.

```json
{"bpk_id":50205,"path":"/Details/50205/uu-no-17-tahun-1965","read_at":"2026-12-28T10:00:00+00:00",
 "meta":{"Judul":"Undang-undang (UU) Nomor 17 Tahun 1965 tentang …","T.E.U.":"Indonesia, Pemerintah Pusat",
         "Tanggal Penetapan":"23 Agustus 1965","Tanggal Pengundangan":"23 Agustus 1965","Tanggal Berlaku":"23 Agustus 1965",
         "Sumber":"LN. 1965/ No. 79 , TLN NO. 2776 , LL SETNEG : 20 HLM","Status":"Tidak Berlaku","…":"…"},
 "relations":{"Dicabut dengan":[{"bpk_id":47432,"citation":"UU No. 5 Tahun 1973","tentang":"Badan Pemeriksa Keuangan"}],
              "Mencabut":[{"bpk_id":53742,"citation":"PERPU No. 7 Tahun 1963","tentang":"…"}]},
 "uji_materi":null}
```

- `meta`: every labelled field of the page under BPK's own label, value as printed: no date is parsed and no word interpreted. `Judul` is the title, `T.E.U.` and `Lokasi` the issuing body, `Tanggal Penetapan`, `Tanggal Pengundangan` and `Tanggal Berlaku` the dates of enactment, promulgation and effect, `Sumber` the gazette numbers, `Status` the status. A label that is missing was not printed; `""` was printed empty. BPK is not always right (a perda that prints as a perbup, a date that differs from the print): publish `Status` as "according to BPK on `read_at`".
- `relations`: the headings as BPK prints them (`Mengubah`, `Diubah dengan`, `Mencabut`, `Dicabut dengan`, `Menetapkan`, …), each with the regulations it lists: `bpk_id` of the link (`null` for a citation that has none) and the citation and title as printed. **`null` means BPK printed "Belum Tersedia" (not available): unknown, never "no relations".** A heading that is not there is unknown too. `uji_materi` (constitutional court rulings, with their operative text `amar`) reads the same way.
- The abstract of the page is not kept. A page that is not the layout this reads (no STATUS section, a section that neither lists nor says "Belum Tersedia", no labelled fields) saves nothing and is logged `facts FAIL …`; the regulation is archived all the same.

About 1.2 KB a line, so 310,000 regulations are some 370 MB of text in about 1,100 files, and a fraction of that in git, which compresses it.

### Backfill for what is archived already

```bash
xvfb-run -a uv run --extra bpk backfill-facts [jenis] [--limit N] [--budget-minutes M]
```

Reads the page of every regulation in `data/mapping` that has no facts yet, one at a time, 3 seconds apart (`--delay` cannot go lower), through the same browser session as `archive-bpk` and no other way. Each page is saved as it is read, so a stop loses nothing and the next run goes on where this one ended. It stops by itself when Cloudflare challenges it more often than one run may clear (as for `archive-bpk`; exit status 0 if it saved pages first, 1 if not), and with exit status 1 when the site answers with anything but a page or "gone" (403, 429, 5xx) or when 5 pages in a row cannot be read. Commit `data/facts` afterwards. Do not run it while `archive-bpk` works on the same type.

## Using the mapping from another repo

Actions → *Release mapping* → Run workflow (when an *Archive BPK PDFs* chain has finished) publishes
the mapping as a GitHub release tagged with the date. Always the newest:

```
https://github.com/frenicohansen/idn-dharmasastra-archive/releases/latest/download/mapping.jsonl.gz
https://github.com/frenicohansen/idn-dharmasastra-archive/releases/latest/download/mapping-uu.jsonl.gz   # one type
```

One JSON object per line: `id`, `jenis`, `nomor`, `tahun`, `part` (1, or 2 for `<id>_2`, …), `inner` and `inner_path` (for a file taken from an archive: its number and path in it; `part` is then the archive's),
`nomor` is the number printed on BPK when the id changed it (`148/PMK.02/2021` for `…_148-pmk-02-2021_2021`). `bpk_id` (the number in the detail URL; every PDF of a regulation shares it, so group by it),
`bpk_detail_url` (the regulation's page on BPK, the lookup key), `bpk_url` (the PDF on BPK, where
it came from; it may stop working, so do not rely on it staying live), `bpk_filename`,
`archive_url`, `format` (`pdf`, `docx`, …), `sha256`, `bytes`, `verified` (checked on archive.org). `SHA256SUMS` is in the release too.

```
curl -sL .../releases/latest/download/mapping.jsonl.gz | zcat | jq -r 'select(.verified) | .archive_url'
```

## Converting laws

`tiered-laws` reads born-digital pages with Poppler, scanned pages with Indra tiny, and queues the hard ones for a vision-language model whose reading is cross-checked before use. `build-dataset` publishes it as the open dataset, `export-laws` cuts the published regulations into search/RAG JSONL and `search-laws` indexes them.

```bash
uv run tiered-laws local --mapping-list mappings.txt --local-dir originals --fetch --resume --out /tmp/run
uv run build-dataset /tmp/dataset /tmp/run
uv run export-laws /tmp/dataset --out /tmp/export
uv run tiered-laws status /tmp/run
uv run search-laws build /tmp/export/records.jsonl.gz --out /tmp/export/corpus.sqlite
uv run search-laws query /tmp/export/corpus.sqlite "pensiun yang" --jenis perda --max-year 2000
```

`status` reads the `state.sqlite` ledger that `tiered-laws` keeps beside the records. `search-laws` ranks exported chunks with BM25 and cites the source page. Poppler is required. Indra 1.3.1 runs through `uv`. All output is machine transcription. See [the tiered pipeline](docs/tiered-pipeline.md) for tiers, flags, the Colab step and measured speed.

## Using the dataset

`build-dataset` turns finished records into the dataset. It works one regulation at a time, so it can be stopped and started again, and it builds again only what changed.

```bash
uv run build-dataset /tmp/dataset /tmp/run
```

| File | One line is | Use it for |
| --- | --- | --- |
| `index.csv` | a regulation: id, type, region, number, year, title, status, pages per quality label | finding and counting |
| `regulations/<type>.jsonl.gz` | a regulation: the whole `text`, its `structure`, `tables`, `blocks`, `pages` and the facts from BPK | reading, search, analysis |
| `pages/<type>.jsonl.gz` | a page: every raw reading, what was left out of the text, and why the page is doubtful | checking us, training a reader |

BPK sometimes attaches the file of another law. Each file of a regulation carries `owner`, whether the number and year it prints fit this law. A file that belongs to another law is not in `text`; it is under `files_of_other_laws` with its links, and its pages are in `pages/` with `left_out`.

Each page and each existing text block carries a predicted `language`. Blocks have `file`, their starting `page`, and the same character offsets into `text` as `structure`. A block can continue onto another page. The page evidence includes the same page label. Labels use ISO 639 codes such as `id`, `en`, and `jv`, or `undetermined`. A page gets its main language or `undetermined`; blocks carry any second language on the page. A short block can inherit the language of the page that contains it. The block's `language_from` is `text` for direct evidence, `page` for inherited evidence, and null for `undetermined`. Filter for `text` to use only direct evidence. The classifier adds metadata and leaves the published reading and its offsets intact.

A page that Indra read and that holds a language-guided reading (`candidates.indra_tiny_lm`) shows that reading as its text. Its `reader` in `pages/` is then `indra_tiny_lm`, `readings.indra_tiny` is still the raw Indra reading, and `changed_words` lists every word it changed: the line and the word of that line in the raw reading, the box, `read` and `published`. The guided reading never changes a digit. A page whose reading the GPU reader replaced is not affected.

A page of a law before 1986 that `records-pass --mixed` read a second time shows `candidates.indra_mixed` before the guided reading: the words a recognizer trained further on old scans reads with more confidence, where it keeps every digit of Indra's reading except on a line the page lists under `disputed_digits` (its second reader printed the same numbers as the mixed reader; every such line also makes the page `doubtful`). `reader` is then `indra_mixed` and `changed_words` lists the words as before.

`structure` lists each Bab, Bagian, Paragraf, Pasal, ayat, huruf, Lampiran and Penjelasan with an id shaped like a citation and its place in `text`. Pasal 2 ayat (1) of UU 18/2008:

```python
import gzip, json

with gzip.open("/tmp/dataset/regulations/uu.jsonl.gz", "rt", encoding="utf-8") as lines:
    law = next(r for r in map(json.loads, lines) if r["id"] == "uu_18_2008")
clause = next(n for n in law["structure"] if n["id"] == "uu_18_2008/pasal-2/ayat-1")
print(law["text"][clause["start"]:clause["end"]])
# (1) Sampah yang dikelola berdasarkan Undang-Undang ini terdiri atas:
# a. sampah rumah tangga; ...
```

`pages/` also lists, for each page, `possible_missed_headings`: lines that a small learned model takes for a heading (Pasal, Bab, Bagian, Paragraf, Lampiran or Penjelasan) and that the exact parser did not, for example a misread `Pasa1 12.` or `Bagian Kcdua`. Each has `kind`, `score`, the `block_id` and `line`, the line `text` as read, and `number_implied_by_sequence`, the number between the two neighbouring exact headings of its kind (null when they imply none). The lines are a hint. They are not in `structure`, they do not change `text`, and they do not make a page doubtful. On 95 laws that the model was not built on, measured when an earlier exact parser defined "exact" (the dataset parser now does, so fewer lines are left over), 235 of 255 such lines (92.2%, 95% interval 87.4–96.0% over laws) were headings of the kind named; it is not a verified heading list. The 180 whose number continues an exact heading of the same kind next to it (it follows the previous one, precedes the next one or fills the gap between them) were right 174 times (96.7%), the other 75 (no neighbour agrees, or a Lampiran or Penjelasan) 61 times (81.3%); that split was chosen after the result was seen. In two draws of 120 laws (about 5,400 pages each) they add about 2 seconds and 4–5 KB gzipped to `pages/` per 1,000 pages (under 1%), and the build takes 8–9 seconds per 1,000 pages without them. Use `--headings-in-structure` to also put them into `structure` as nodes that need review, and `--heading-model FILE` to use another model file.

Before you rely on it:

- A computer read the pages and nobody checked them. For anything that matters, open the scan: every page has a `url` that goes to that page of the PDF on archive.org.
- Each page has a `quality`. `doubtful` means that a check failed, and `pages/` says which one. `unread` means that there is no text. `no_problem_found` does not mean correct: in a random sample of 90 such pages, 6 had an error that can mislead a reader, such as a wrong number or a broken table (about 7 in 100; the sample allows 3 to 14).
- `null` in `bpk` means that we do not know yet, not that there is nothing. A null `status` does not say that a law is in force.
- `picture` marks a page that is likely a map or a chart. It is a hint: the text that was read is kept.
- Old spelling and printing errors stay as printed. Letterheads, page numbers and catchwords are left out of `text` and listed under `removed` in `pages/`.

## License

- **Code** (everything outside `data/`): [Apache-2.0](LICENSE). The models under `src/idn_dharmasastra_archive/ocr/data/` keep their own licenses, stated in the `NOTICE.md` beside them (`indra-mixed/rec.onnx` is derived from Indra 1.3.1 tiny and is Apache-2.0).
- **Data** (`data/`, such as the mapping files): [CC0 1.0](data/LICENSE).

The regulations themselves are not covered by copyright (Law 28/2014 on Copyright, Article 42).
