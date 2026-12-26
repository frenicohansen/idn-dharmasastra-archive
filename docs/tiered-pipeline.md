# Tiered conversion and export

`tiered-laws` converts mapped regulations into one JSON record each. `export-laws` turns those records into search/RAG chunks and static HTML. All output is machine transcription. `auto_accepted` means no automatic check objected; nobody has verified the text.

## Architecture

| Tier | Pages | Engine | Result |
| --- | --- | --- | --- |
| 1 | No raster covering 72% of a page axis pair, and the Poppler text passes `assess_page` | Poppler | `auto_accepted`; Indra never runs |
| 2 | Scanned or suspect pages whose OCR passes `assess_page` | Indra 1.3.1 tiny, on 300 DPI renders of those pages only | `auto_accepted` |
| 3 | OCR the router rejects | queued, then LightOnOCR-2-1B | cross-checked by [`vlm_guard`](ocr-accuracy.md#cross-check-guard) |

Each page keeps every raw reading under `candidates`; `selected_engine` says which one the reading view (`markdown`, `blocks`) came from. A VLM reading never overwrites the OCR one.

| Guard status | `selected_engine` | Page `status` |
| --- | --- | --- |
| `agree` | LightOnOCR | `auto_accepted` |
| `needs_review` | LightOnOCR | `needs_review` |
| `reject_fallback_to_ocr` | Indra tiny | `needs_review` |

Records use `schema_version: 2`. `convert-laws` and `export-law-review` are unchanged and keep their own format.

## Commands

Keep outputs outside the repository.

```bash
uv run tiered-laws local --mapping-list mappings.txt --local-dir originals --fetch --resume \
  --out /tmp/run --export-tier3-bundle /tmp/bundle.zip --max-tier3-bundle-pages 25
```

`--workers N` converts N regulations at once (default 2 on 4 or more cores, else 1). Each worker owns one warm Indra tiny process with `--cores` threads (default 2), so the page reads, the Poppler calls, `--fetch` downloads and the `--export-tier3-bundle` renders all run N wide. If a warm worker cannot start or dies, the affected pages go through one cold `indra-ocr` process instead, which gives the same readings. A custom `--indra` executable always uses the cold path.

This writes `regulations/<bpk_id>.json` and `tier3_queue.json`. Office files are listed with status `unsupported`. The bundle takes rejected pages first (`escalate_hard_page` before `retry_contrast`), in turn across regulations. `--resume` reuses a record whose inputs are unchanged and that had no errors, including merged VLM pages. A nonzero exit means some file or page is missing, unsupported or failed.

Read the bundle on a Colab GPU. Use your own session name and stop only that session:

```bash
colab new --gpu T4 -s ocr-pilot-t3
colab upload /tmp/bundle.zip /content/tier3_bundle.zip -s ocr-pilot-t3
colab exec -s ocr-pilot-t3 --timeout 900 -f scripts/colab_tier3_runner.py
colab download /content/tier3_vlm_predictions.zip /tmp/predictions.zip -s ocr-pilot-t3
colab stop -s ocr-pilot-t3
```

The runner uses the pinned checkpoint, float32, batch size 1, a 1540 px longest side and greedy decoding, and checkpoints every 5 pages. Rerunning it in the same session skips finished pages. Do not wrap `colab exec` in a shorter shell timeout: it stops the client, not the work.

```bash
unzip /tmp/predictions.zip -d /tmp/predictions
uv run tiered-laws merge-vlm /tmp/run --predictions /tmp/predictions/vlm_predictions.json --timing /tmp/predictions/vlm_timing.json
uv run export-laws /tmp/run/regulations --out /tmp/export --gzip
```

## Export

- `records.jsonl`: `clause` chunks (one per Pasal, else per page), `table_row` chunks and `figure` chunks. Each has a breadcrumb, `text`, `search_text`, quality fields and `sources` with `archive_url#page=N`.
- `text` is the selected reading with layout markup removed, never spelling-corrected. For documents before 1973, `search_text` also carries modern spellings (`jang` and `yang` both match).
- `table_row` chunks carry `fields: [{label, value}]`. A headerless continuation inherits labels through `table_links` and cites both pages.
- `figure` chunks mark charts and pages with no text as `visual_crop_required`. Indra marks no pictures, so charts are found by a printed `BAGAN` or `STRUKTUR ORGANISASI` title.
- `export_manifest.json`: counts and anything unresolved.
- `--skip-html` writes only `records.jsonl`, `records.jsonl.gz` (with `--gzip`) and the manifest. Records are written one regulation at a time, so memory stays flat.
- `html/`: a filterable index and one page per regulation, with contents, tables with spans, page links, and a side-by-side panel where the guard objected.

## Speed

Measured on the 12-regulation pilot below (204 pages, 149 read by Indra) from cached originals, with no network, on an 8-core machine that was otherwise idle. Output was compared with the pre-change run: all 204 pages, the 88-page Tier 3 queue, `records.jsonl`, the manifest and the HTML are byte for byte the same in every run.

| `tiered-laws local` | Before | After, `--workers 2` |
| --- | ---: | ---: |
| Wall time, median (range) | 276.6 s (273.6 to 276.8), 4 runs | 60.8 s (59.7 to 68.2), 5 runs, alternated with the baseline |
| `pdftoppm` PNG render, summed | 215.4 s | 42.7 s (raw PPM) |
| Indra | 58.5 s in 9 cold processes | one warm process per worker |
| CPU time | 336 s | 264 s |

Before the change `pdftoppm` took 78% of the run, mostly PNG compression: one scanned page took 4.9 s as PNG and 0.28 s as raw PPM, with the same pixels. The worker turns each PPM into an uncompressed PNG in memory before Indra converts it to gray, because OpenCV's PPM reader rounds gray one level differently and that changed OCR on degraded scans. Rendering with pdfium (pypdfium2) was faster still but gave CER 7.87% and 36/45 fields on the 12 evaluation pages against 6.84% and 38/45, so it was dropped.

`--workers 1` took 130.3 s and `--workers 4` took 47.7 s (one run each). At 4 the machine is saturated at 7.1 busy cores, so Indra inference on CPU is the remaining limit.

The warm path reads all 12 evaluation pages as the CLI does: every `markdown`, `lines` and `blocks` record is identical, so CER 6.84%, WER 12.57% and 38/45 fields do not change.

| `export-laws`, 500 synthetic regulations | Before | After |
| --- | ---: | ---: |
| Peak memory | 318 MiB (86 at 100, 172 at 250) | 28.6 MiB (28.4 at 100, 28.3 at 250) |
| Wall time | 6.9 s | 6.5 s, 5.9 s with `--skip-html` |
| Tier 3 queue build, same 500 | 545 MiB | 41 MiB |

Export time was spread over chunking (33%), gzip (22%), HTML (15%) and JSON parsing (15%), so none of them is worth a rewrite. Clause numbering no longer rescans the file's chunks. Single runs for the export rows. Still held in memory at 76,410 regulations: the mapping index, the queue entries and, with HTML, one small row per regulation for the index page.

## Pilot: 12 regulations, 26 December 2026

204 pages from cached originals (UU 10/2017's explanation file was fetched). Local stage: 277 s before the speedups, 61 s after (see Speed).

| Regulation | Pages | Tier 1 | Tier 2 | Tier 3 merged | Tier 3 queued | clause | table_row | figure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PP 40/1950 | 4 | 4 | 0 | 0 | 0 | 15 | 0 | 0 |
| UU 10/2017 | 27 | 27 | 0 | 0 | 0 | 35 | 0 | 0 |
| PP 14/2010 | 24 | 24 | 0 | 0 | 0 | 71 | 0 | 0 |
| Kampar 1/2021 | 28 | 0 | 11 | 1 | 16 | 36 | 130 | 0 |
| Pasaman Barat 31/2022 | 19 | 0 | 9 | 5 | 5 | 24 | 52 | 0 |
| Majalengka 1/2020 | 30 | 0 | 24 | 6 | 0 | 89 | 219 | 0 |
| Sragen 4/1968 | 6 | 0 | 0 | 0 | 6 | 5 | 0 | 0 |
| Bantaeng 8/1984 | 4 | 0 | 0 | 0 | 4 | 3 | 30 | 0 |
| Magelang 7/1994 | 25 | 0 | 5 | 4 | 16 | 56 | 59 | 0 |
| Jawa Tengah 5/1995 | 11 | 0 | 8 | 2 | 1 | 11 | 3 | 0 |
| Temanggung 17/1994 | 14 | 0 | 4 | 2 | 8 | 56 | 32 | 0 |
| Banyumas 26/2000 | 12 | 0 | 0 | 5 | 7 | 21 | 3 | 2 |
| **Total** | **204** | **55** | **61** | **25** | **63** | **422** | **528** | **2** |

No page failed and every page is cited by at least one chunk. 88 pages were queued; the 25-page cap left 63 unread, so most degraded regulations are not finished.

**Guard on the 25 merged pages:** 16 `agree`, 8 `needs_review`, 1 `reject_fallback_to_ocr`. The reject (Magelang p.21) is a false alarm: Indra read stamp noise as dozens of extra words, so the clean VLM reading looked truncated. These counts were not checked against ground truth, so the pilot gives no accuracy figure.

**Colab T4:** 25 pages, 1,096 s of inference, median 24 s per page, mean 44 s, longest 164 s (dense tariff tables), no token caps. Balance 199.02 to 198.58: **0.44 units**, including model loading and a small drain from an unrelated idle CPU session. Plan for more than the 19 s per page measured on the [benchmark pages](colab-vlm-benchmark.md) when tables are dense.

### Fixes the pilot forced

- The router flagged any line starting with `Rp` as a detached value, which sent 5 born-digital UU 10/2017 pages to OCR. It now needs an amount alone on its line. The cached 12-page benchmark readings route the same; the 275-page hard-scan replay was not re-run.
- The guard read identical table cells as repeated lines and rejected two good Majalengka tariff pages. A table row is now one line, and purely numeric repeats are ignored. Its 12-page benchmark report is unchanged.
- A long `LAMPIRAN : …` line was not treated as a heading, so annex rows sat under the previous Pasal.

### Sample chunks

Shortened. The tariff values and headers were checked against the scan of page 25.

```json
{"kind": "table_row", "id": "perda-kab-majalengka_1_2020:p25:b5:r3",
 "breadcrumb": ["PERDA KAB MAJALENGKA 1/2020", "LAMPIRAN : PERATURAN DAERAH KABUPATEN MAJALENGKA"],
 "fields": [{"label": "Uraian Perteraan", "value": "a. Sampai Dengan 2 M"},
            {"label": "Satuan", "value": "Buah"},
            {"label": "Pelayanan Tera Di kantor dan Di Tempat Sidang Tarif (Rp)", "value": "5.000,00"}],
 "quality_status": "auto_accepted", "tier": 3, "selected_engine": "lightonocr_2_1b", "vlm_guard_status": "agree",
 "sources": [{"file_id": "perda-kab-majalengka_1_2020", "page": 25,
              "url": "https://archive.org/download/peraturan-indonesia-perda-2020/perda-kab-majalengka_1_2020.pdf#page=25"}]}
```

```json
{"kind": "clause", "id": "pp_40_1950:c6", "breadcrumb": ["PP 40/1950", "Pasal V."],
 "text": "… \"c. hila jang berhak, menerima pensiun lebih dari seorang …", "search_text": "… jang … yang …",
 "tier": 1, "selected_engine": "poppler"}
```

```json
{"kind": "figure", "id": "perda-kab-banyumas_26_2000:p11:b2:figure",
 "caption": "STRUKTUR ORGANISASI KECAMATAN\nPOLA BESAR", "bbox": [525.4, 555.0, 1804.8, 688.1],
 "quality_status": "visual_crop_required"}
```

PP 40/1950's text layer is mostly modern spelling already; the `jang` above is the one old form in it.

## Limits

- Tier 1 trusts a text layer that passes the router. A plausible but wrong layer is accepted.
- VLM tables have no page geometry, so they are not linked across pages.
- A table with no recognisable header gets `column n` labels (12 rows in the pilot).
- A heading the parser misses leaves the following text under the previous Pasal.
- The HTML was checked for balanced tags, unique IDs and working contents links, not with a full validator or accessibility audit.
