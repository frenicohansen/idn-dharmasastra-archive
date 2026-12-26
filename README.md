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
3. Commits one mapping file per PDF to this repo.

Regulations that already have a mapping are skipped, so runs resume. A run stops starting new
regulations after 5 h 25 min (GitHub stops jobs at 6 h), commits, and starts the next run by
itself while work is left. A run that fails does not chain.

## Ids and layout

Ids are `<jenis>_<nomor>_<tahun>`, e.g. `uu_4_2009` or `peraturan-menteri-keuangan_12_2020`. Regional ids carry the region, since every region has its own no. 5: `perda-kab-kudus_5_2026`. Regional types are walked one region at a time with BPK's `entitas` filter; `data/regions.yaml` maps each entitas id to its slug (`517: kab-aceh-timur`). Two regulations never share an id: the second is reported and left out. A
regulation with several files gets `uu_4_2009_2`, `uu_4_2009_3`, … in BPK's order. Every file keeps its real extension (`uu_4_2009_2.docx`, `…_3.xlsx`), found from its first bytes, and sits in the same item as the PDFs, right after the main file in the item's alphabetical list. A `.zip`, `.rar` or `.7z` is not uploaded itself: its files are, one level deep. A single file takes the archive's own place among BPK's files (`perda-kab-pekalongan_1_2018.pdf`, or `…_2.pdf` after a main PDF); several are `<id>_<n>_<k>.<ext>` (`n`: the archive's place, `k`: counted in path order), e.g. `perda-kab-pekalongan_1_2018_1_2.docx`. Their mapping files carry `inner_path` (the path inside the archive) and the archive's BPK url, name and `bpk_sha256`, so the files of one archive share them. Password-protected, damaged or oversized archives (500 MB, 300 files) are skipped and the regulation tagged `archive`; so are files in them that are not PDF, Office or RTF, and archives in archives. Extracting needs 7-Zip (`7zz`).

| What | Where |
|---|---|
| archive.org item (one per type and year) | `peraturan-indonesia-<jenis>-<tahun>` |
| file in the item | `<id>.<ext>` (`pdf`, `docx`, `xlsx`, …) |
| download URL | `https://archive.org/download/peraturan-indonesia-<jenis>-<tahun>/<id>.<ext>` |
| mapping | `data/mapping/<jenis>/<tahun>/<id>.yaml` |

A mapping file:

```yaml
id: uu_4_2009
bpk_id: 38578   # the number in bpk_detail_url; the PDFs of one regulation share it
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
file), `invalid-id` (the number cannot make an id), `rejected` (archive.org refuses the content),
`archive` (uploaded, except an archive that could not be extracted, or files in one that were left out). Network errors, rate limits and Cloudflare are
not tagged and are tried again. `retry_skipped` looks at the tagged ones again, `rescan` drops all tags.

## Using the mapping from another repo

Actions → *Release mapping* → Run workflow (when an *Archive BPK PDFs* chain has finished) publishes
the mapping as a GitHub release tagged with the date. Always the newest:

```
https://github.com/frenicohansen/idn-dharmasastra-archive/releases/latest/download/mapping.jsonl.gz
https://github.com/frenicohansen/idn-dharmasastra-archive/releases/latest/download/mapping-uu.jsonl.gz   # one type
```

One JSON object per line: `id`, `jenis`, `nomor`, `tahun`, `part` (1, or 2 for `<id>_2`, …), `inner` and `inner_path` (for a file taken from an archive: its number and path in it; `part` is then the archive's),
`bpk_id` (the number in the detail URL; every PDF of a regulation shares it, so group by it),
`bpk_detail_url` (the regulation's page on BPK, the lookup key), `bpk_url` (the PDF on BPK, where
it came from; it may stop working, so do not rely on it staying live), `bpk_filename`,
`archive_url`, `format` (`pdf`, `docx`, …), `sha256`, `bytes`, `verified` (checked on archive.org). `SHA256SUMS` is in the release too.

```
curl -sL .../releases/latest/download/mapping.jsonl.gz | zcat | jq -r 'select(.verified) | .archive_url'
```

## Converting selected laws

The local conversion pilot requires Poppler's `pdfinfo` and Indra OCR. If `indra-ocr` is absent, the command uses the pinned version through `uvx`. Indra can download its model weights on first use and runs inference locally.

```bash
uv run convert-laws --fetch --resume --probe-math --out dist/transcripts \
  data/mapping/perda/2022/perda-kota-denpasar_1_2022.yaml
```

Use `--local-dir` to read originals you already downloaded, or `--mapping-list` to supply a larger selection as one mapping path per line. The command checks each source hash, includes numbered attachments for the same regulation, and writes one JSON file per BPK ID. `--resume` reuses completed files when their mappings and conversion settings match. Use `--mode ocr` to read the page images directly when the embedded text is suspect.

The JSON contains one-based source page links, article and list candidates, table cells, and possible continuations across pages. `--probe-math` adds alternate readings of selected table comparisons and units. It requires Indra 1.3.1 and `uv`. The output keeps the original OCR and flags each alternative for review. A status of `incomplete` identifies missing, failed, or unsupported files or pages, and produces exit status 1 after writing the available results. Non-PDF attachments appear in the manifest and still need their own conversion. See the [pilot results and format design](docs/semantic-pdf-conversion.md).

Add `--retry-ink` for batches of degraded scans. It uses the same pinned Indra model to re-read pages with many low-confidence lines and pages near a detected article gap. The `scan_retry` object records the alternate page, blocks and outline independently of the original extraction.

Use the reviewed export for fragments whose meaning has been checked against the source pages.

```bash
uv run export-law-review dist/transcripts/217153.json docs/examples/denpasar-review.json
```

## Tiered conversion and export

`tiered-laws` reads born-digital pages with Poppler, scanned pages with Indra tiny, and queues the hard ones for a vision-language model whose reading is cross-checked before use. `export-laws` turns the result into search/RAG JSONL and static HTML. See [the tiered pipeline](docs/tiered-pipeline.md).

## License

See [LICENSE](LICENSE).
