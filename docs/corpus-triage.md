# Corpus triage and CPU sizing

The archive has **76,410 mapped files** totaling **180,318,289,882 bytes**. The seeded PDF sample measured **4,990 pages from 215 of 225 selected PDFs**. Ten downloads timed out at 45 seconds. The weighted estimate is **1,997,715 PDF pages**, plus 1,258 Office files whose pagination was unmeasured.

## Mapping inventory

| Format | Mapped files |
| --- | ---: |
| PDF | 75,152 |
| DOC | 742 |
| DOCX | 382 |
| RTF | 64 |
| XLSX | 52 |
| XLS | 18 |
| Other | 0 |

| Decade | Mappings | Mapped bytes |
| --- | ---: | ---: |
| 1940s | 262 | 12,834,422 |
| 1950s | 1,200 | 61,057,517 |
| 1960s | 3,187 | 1,855,565,278 |
| 1970s | 1,224 | 257,616,744 |
| 1980s | 1,779 | 837,488,524 |
| 1990s | 2,766 | 2,322,691,692 |
| 2000s | 10,704 | 13,939,871,489 |
| 2010s | 34,415 | 64,266,038,820 |
| 2020s | 20,873 | 96,765,125,396 |

The [sample manifest](examples/corpus-triage-sample.json) contains counts, format breakdowns and byte totals for each regulation bucket and each bucket-by-decade combination. Separate files or parts attached to one BPK regulation count separately. Formats follow archived file extensions.

## PDF sample

`corpus_triage.py` sorts mapping paths and uses seed `20261226` to draw up to 25 PDFs without replacement per stratum. The national groups cover UU, PP, Perppu, emergency laws, Keppres, Perpres and Inpres. All other nonregional buckets go into `ministry-agency-all`. Every PDF mapping belongs to one of the nine strata.

The script first checks the SHA-256 of local pilot copies and any cached download, then downloads the archived file with six concurrent workers and a 45-second per-file timeout. The sample imposes no file-size cap. The ten failures account for **176.9 MB of the 512.6 MB selected**, or **34.5% of mapped sample bytes**. All ten failures were timeouts, with zero checksum or Poppler errors. The manifest identifies the timed-out files and records the received and expected byte counts from curl where available.

`pdfinfo` provides physical page counts and sizes, `pdfimages -list` reports image dimensions and resolution, and `pdftotext -layout` supplies page text. An image qualifies as a full-page raster candidate when it spans at least 72% of each page axis at the reported resolution, allowing for rotation. This geometric rule can miss tiled scans and count large embedded figures. Readability requires at least 25 tokens, enough alphabetic words of three characters or more, and few replacement or mojibake tokens. With a raster and fewer than 25 tokens the class is `scanned_image_only`. A nonraster page with at most five tokens and no detected encoding noise is `blank_or_minimal`. Pages drawn with vector outlines or populated mainly by diagrams can fall into this class. The visual evaluation shows how a plausible text layer can still contain material transcription errors.

| Stratum | PDF population | Verified / selected | Native clean | Native suspect | Scan clean text | Scan noisy text | Scan image only | Blank/minimal | Estimated PDF pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ministry-agency-all | 10,049 | 25 / 25 | 1,017 | 45 | 45 | 11 | 8 | 32 | 465,470 |
| national-2000-2009 | 2,306 | 25 / 25 | 458 | 5 | 0 | 0 | 0 | 0 | 42,707 |
| national-2010-2026 | 6,238 | 25 / 25 | 177 | 3 | 217 | 30 | 71 | 0 | 124,261 |
| national-pre-2000 | 8,979 | 25 / 25 | 253 | 2 | 5 | 0 | 0 | 1 | 93,741 |
| other-regional-all | 3,623 | 23 / 25 | 158 | 2 | 129 | 3 | 2 | 0 | 46,311 |
| perda-2000-2009 | 7,758 | 25 / 25 | 279 | 3 | 111 | 0 | 0 | 3 | 122,887 |
| perda-2010-2019 | 23,131 | 21 / 25 | 252 | 3 | 79 | 11 | 0 | 2 | 382,212 |
| perda-2020-2026 | 11,658 | 21 / 25 | 832 | 237 | 113 | 24 | 57 | 3 | 702,811 |
| perda-pre-2000 | 1,410 | 25 / 25 | 33 | 1 | 242 | 28 | 2 | 1 | 17,315 |
| **Total** | **75,152** | **215 / 225** | **3,459** | **301** | **941** | **107** | **140** | **42** | **1,997,715** |

## Weighted work estimate

For each stratum the script multiplies observed pages by the population PDF count divided by the verified sample PDF count. This weights at the file level, allowing longer PDFs to contribute more pages within a stratum. Timed-out PDFs inherit the mean page count and mix of the successful downloads in their stratum. The size bias and spread in observed PDF lengths make the result a planning estimate. Wajo 1/2024 has 555 pages and Maluku Tenggara 29/2025 has 357. Those two files supply 72% of the verified pages in the latest Perda stratum.

| Tier | PDF pages | Planning rule |
| --- | ---: | --- |
| 1 | 1,033,023 | Native clean or blank/minimal with no layout risk. Add 1,258 Office files for zero-OCR ingestion, counted as files because Office pagination depends on application rendering and sheet print settings. |
| 2 | 280,881 | Readable-text and image-only scan candidates outside the pre-2000 strata with no visible layout risk. |
| 3 | 683,809 | Native suspect, noisy-text scans, scans in pre-2000 strata, or pages with currency, comparisons, fractions or repeated column-shaped layout. |

Tier 3 includes about **423,905 native clean or minimal pages with layout risk** and **259,904 other pages**. Native text can feed the first group’s table and legal-field checks. For sizing, the second group is an upper planning count for OCR. Rechecking diagrams, clean historical scans or unusually sparse pages may shrink that queue. Rounded stratum and tier counts can differ when summed.

## Local throughput

The benchmark used the Intel Core i7-7700 with 4 physical cores, 8 threads and 31 GiB RAM. It ran Poppler 26.08.0 and CPU-only Indra 1.3.1 on 12 verified full pages. There are three native, four modern scan and five degraded scan cases. `pdftotext` and Indra ran in separate per-page processes. The Indra commands read 300 DPI PNGs and kept each variant’s default math policy. Wall and CPU time come from GNU `time`, including command startup. Peak RSS is the largest reported single-process resident set. Document batching and warm model reuse can change throughput.

| Engine | Wall seconds/page | CPU seconds/page | Peak RSS MiB |
| --- | ---: | ---: | ---: |
| Poppler | 0.010 | 0.003 | 20.2 |
| Indra default, 2 cores | 1.919 | 4.897 | 542.6 |
| Indra tiny, 2 cores | 1.088 | 3.029 | 264.4 |
| Indra default, 4 cores | 2.081 | 8.924 | 558.3 |
| Indra tiny, 4 cores | 1.165 | 4.816 | 257.1 |

A 300 DPI Poppler PNG render took **1.367 s/page** for the modern scans and **1.856 s/page** for the degraded scans, measured separately. Applying the measured rates to the weighted queues gives these single-machine scenarios.

- Native pass over all 1,997,715 PDF pages at the per-page Poppler rate takes about **5.5 hours**. That is a startup-inclusive estimate. Running Poppler once per document should reduce fixed overhead.
- Tier 2 on Indra tiny with two cores plus rendering takes **186 hours** at one forced pass per page. Reusing an accepted embedded layer lowers the total.
- The Tier 3 OCR queue takes **286 hours** on Indra default with two cores plus rendering. An additional recognition pass over the whole queue would add **152 hours** when the first render is reused.
- Together those assumptions give **19.9 days** of continuous processing for one pass, or **26.2 days** with a second pass for all Tier 3 OCR candidates. The estimates omit download, Office conversion, layout extraction and reviewer time. Two cores gave lower elapsed time per page in this per-page harness.

Reproduce from the repository root. Downloaded PDFs, eval images and raw engine results go under `/tmp/dharmasastra-triage/`.

```bash
uv run python scripts/corpus_triage.py
uv run python scripts/full_page_benchmark.py docs/examples/unseen-full-page-eval.json
```

See the [full-page baseline and routing measurements](ocr-accuracy.md#unseen-full-page-evaluation).
