# Measuring OCR accuracy

The first regression set contains 15 visually checked regions from six scanned Perda. It includes headings, one currency amount, and five fractions from a 1968 Sragen annex. The labels record the printed words and values. The fraction labels use slash notation for printed stacked fractions. The [crop manifest](examples/ocr-regression-crops.json) pins the original file checksum, physical page, and pixel coordinates at 300 DPI. These examples were selected from known problem areas, so use them as a regression set.

## Recognition baseline

| Recognizer | Exact headings | Exact amount | Exact fractions | Character error rate |
| --- | ---: | ---: | ---: | ---: |
| Indra 1.3.1 default | 8/9 | 0/1 | 2/5 | 18/112 (16.1%) |
| Indra 1.3.1 tiny | 6/9 | 0/1 | 2/5 | 17/112 (15.2%) |
| Tesseract 5.5.6 `tessdata_best/ind` | 7/9 | 0/1 | 0/5 | 19/112 (17.0%) |

The engines received the same source regions. Indra read the supplied boxes directly. Tesseract read the exported crops in single-line mode, PSM 7. Exact match and character error rate use Unicode NFC and collapsed whitespace. Digits, separators, operators, and punctuation are scored as printed. Character error rate counts substitutions, insertions, and deletions relative to the reference. For this use case, compare exact legal field accuracy alongside CER. Tiny has lower CER in this set and fewer exactly right fields.

On the same five fraction crops, Indra's separate math reader produced two correct mixed fractions. It recovered a different pair from the regular recognizer, and on another crop it omitted the whole number while retaining the fractional part. This gives another model baseline to compare. It does not establish a reliable rule for selecting between the readings.

Run the regression from the repository root with mapped PDFs in a local directory.

```bash
uv run --no-project --with indra-ocr==1.3.1 python scripts/ocr_benchmark.py \
  docs/examples/ocr-regression-crops.json --sources /path/to/original-pdfs \
  --out /tmp/ocr-regression
```

The runner writes verified source crops, paired `.gt.txt` labels and raw `results.json` predictions. Pass `--predictions MODEL=predictions.json` to score another recognizer with the same metrics. The predictions file maps every case ID to that model's raw reading.

## Unseen full-page evaluation

The [full-page manifest](examples/unseen-full-page-eval.json) records 12 distinct regulations selected from the [corpus triage](corpus-triage.md). It covers three born-digital pages, including PP 40/1950 with historical spelling, UU 10/2017 and PP 14/2010. The four modern scanned pages include the Majalengka tariff table. The five degraded scans include gutter and edge loss, a stamp-obscured citation, typewriter print, reverse-side bleed-through and an old budget annex. The benchmark verifies SHA-256 and excludes the crop set and hard-scan list by both filename ID and BPK ID. All nine scanned examples have plausible embedded layers under the broad triage heuristic.

References were transcribed from 300 DPI page renders, with magnified views for amounts, dense table rows, bleed-through and stamps. The labels include readable foreground text, headings and numbers as printed. The seven `[ILLEGIBLE]` spans are listed with their locations in the manifest. Four are on Bantaeng page 4 and three on Magelang page 1. CER masks those spans. WER masks the affected words. Exact critical fields preserve case, digits and printed numeric separators. Table associations require the description, unit and amount to occur together in the corresponding cells. The table’s full-page text is flattened in row order, so text-order errors and association errors are visible in separate metrics. The frozen crop set remains the direct baseline for stacked fractions.

The table reports exact-field counts and micro-averaged CER and WER over 9,284 scorable characters and 1,289 words. A routing failure target is any page with CER above 8% or any missed critical field. A routing flag means either `retry_contrast` or `escalate_hard_page`. Both Indra core counts produced identical text and field scores.

| Pages | Engine | CER | WER | Exact fields | Routing precision | Routing recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All 12 | Poppler | 7.60% | 16.76% | 33/45 | 100.00% | 25.00% |
| All 12 | Indra default | 7.85% | 13.58% | 37/45 | 80.00% | 66.67% |
| All 12 | Indra tiny | 6.84% | 12.57% | 38/45 | 71.43% | 100.00% |
| Native | Poppler | 0.00% | 0.00% | 14/14 | — | — |
| Native | Indra default | 1.35% | 1.83% | 14/14 | — | — |
| Native | Indra tiny | 0.13% | 0.92% | 14/14 | — | — |
| Modern scans | Poppler | 6.33% | 13.56% | 7/11 | 100.00% | 33.33% |
| Modern scans | Indra default | 5.55% | 7.63% | 10/11 | 50.00% | 50.00% |
| Modern scans | Indra tiny | 5.27% | 6.36% | 11/11 | 33.33% | 100.00% |
| Degraded scans | Poppler | 16.69% | 36.22% | 12/20 | 100.00% | 20.00% |
| Degraded scans | Indra default | 16.23% | 28.94% | 13/20 | 100.00% | 75.00% |
| Degraded scans | Indra tiny | 15.08% | 27.95% | 13/20 | 100.00% | 100.00% |

An em dash indicates an empty denominator. The router’s lexicon now includes 3,752 words. Mined words occur in at least three eligible BPK regulations. The lexicon build excludes both identifiers for the full-page, crop and pilot documents. Uppercase unknown words can pass the same name exemption as title-cased words when they have plausible spelling. The bleed signal now also considers consonant patterns and line confidence. The table signal requires row evidence. Indra had wrapped the Kedinasan legal recitals and headings in table markup, but their rows lacked a repeated value column. Detached currency values remain a distinct review signal.

| Engine | Previous precision / recall | Updated precision / recall | Updated true positives / flags |
| --- | ---: | ---: | ---: |
| Poppler | 100% / 75% | 100% / 25% | 2/2 |
| Indra default | 50% / 83.33% | 80% / 66.67% | 4/5 |
| Indra tiny | 45.45% / 100% | 71.43% / 100% | 5/7 |

Both Indra variants recovered the two Majalengka tariff associations. Tiny retained all five failure flags and reduced false positives from six to two. Poppler and default lost recall under the tighter policy. Higher precision here supports using tiny for screen-and-review, with additional checks for high-risk embedded layers. Repeated evaluation on these same 12 pages shows the effect of this revision and leaves generalization to fresh pages open.

### Hard-scan pilot replay

The router processed all 275 stored pages from 22 pilot documents. It returned 31 native accepts, 102 local OCR accepts, 108 contrast retries and 34 hard-page escalations. Both historical UU stayed in `accept_native` for all 31 pages, including three hybrid pages. It flagged all five checked high-confidence error pages. The rest of the pilot has no complete independent transcription, so these five cases measure a catch rate on known errors.

| Pilot example | Pages | Route |
| --- | --- | --- |
| Sragen Perda 4/1968, high-confidence `habupaten` and `boberapa` | 2 and 4 | Retry contrast |
| Banyumas Perda 26/2000, noisy legal terms and bleed-through | 2 | Retry contrast |
| Magelang Perda 12/1981, `Mongingat` and `Tahum` | 2 | Retry contrast |
| Magelang Perda 3/1992, missed Pasal heading and noisy prose | 6 | Escalate |

Run the benchmark from the repository root. Each optional `--predictions MODEL=predictions.json` argument supplies a JSON object with one raw text string per case ID. Provide table predictions with Markdown, HTML, tabs or visible column spacing to score associations. External engine timing remains unspecified unless separately measured.

```bash
uv run python scripts/full_page_benchmark.py docs/examples/unseen-full-page-eval.json
```

The [Colab notebook and bundle guide](colab-vlm-benchmark.md) describe GPU inference with the same full-page and crop cases.

### GPU vision-language models

Both 1B models ran on a Colab Tesla T4 over the same 12 pages and 15 crops. Builtin rows repeat the CPU results above. Setup, speed and cost are in the [Colab guide](colab-vlm-benchmark.md#measured-run).

| Pages | Engine | CER | WER | Exact fields |
| --- | --- | ---: | ---: | ---: |
| All 12 | Poppler | 7.60% | 16.76% | 33/45 |
| All 12 | Indra default | 7.85% | 13.58% | 37/45 |
| All 12 | Indra tiny | 6.84% | 12.57% | 38/45 |
| All 12 | PaddleOCR-VL | 37.86% | 60.20% | 39/45 |
| All 12 | LightOnOCR-2-1B | 6.57% | 9.62% | 45/45 |
| Native | PaddleOCR-VL | 0.05% | 0.37% | 14/14 |
| Native | LightOnOCR-2-1B | 0.92% | 1.47% | 14/14 |
| Modern scans | PaddleOCR-VL | 3.27% | 2.97% | 8/11 |
| Modern scans | LightOnOCR-2-1B | 24.75% | 29.24% | 11/11 |
| Degraded scans | PaddleOCR-VL | 97.35% | 150.98% | 17/20 |
| Degraded scans | LightOnOCR-2-1B | 3.61% | 9.25% | 20/20 |

One page dominates each model's bad stratum:

- PaddleOCR-VL repeated `Pasal 33 s/d Pasal 44 : Cukup jelas.` on the Temanggung page until the 2,048-token cap. Without that page its CER is 3.46% overall and 8.47% on degraded scans.
- LightOnOCR invented content on the short Kampar cover page: Markdown image placeholders and a closing "Note" in English about them. That page has 378 errors against 253 reference characters. Without it, CER is 2.57% overall and 4.39% on modern scans.

The exclusions only locate the failures. The table figures are the results.

| Crop recognizer | Exact headings | Exact amount | Exact fractions | Character error rate |
| --- | ---: | ---: | ---: | ---: |
| PaddleOCR-VL | 8/9 | 1/1 | 2/5 | 44/112 (39.3%) |
| LightOnOCR-2-1B | 8/9 | 1/1 | 2/5 | 79/112 (70.5%) |

Both read `Rp. 1.253.646.000,-` exactly. Both missed the Magelang `Pasal 4` heading (PaddleOCR-VL read `Fasal 4`, LightOnOCR produced LaTeX with an invented `1740`). The models wrap fractions in LaTeX, which the frozen scorer counts as errors, so fraction CER is mostly markup. Reading the LaTeX by hand:

| Sragen label | PaddleOCR-VL | LightOnOCR-2-1B |
| --- | --- | --- |
| `20 3/4` | exact | exact |
| `16 1/4` | exact | exact |
| `9 1/2` | `9$\frac{1}{2}$`, right value | `$\mathcal{G}_{\frac{1}{2}}$`, wrong |
| `3 1/2` | `3^{\frac{1}{2}}`, an exponent: wrong meaning | `$3\frac{1}{2}$ .`, right value |
| `2 1/2` | `2^{\frac{1}{2}}`, an exponent: wrong meaning | `$2\frac{1}{2}$`, right value |

That is 3/5 for PaddleOCR-VL and 4/5 for LightOnOCR by meaning. This hand reading is a diagnostic and the frozen metric stays 2/5.

On the five degraded pages, LightOnOCR recovered all 20 critical fields, including the Bantaeng dates that Indra lost and the Jateng budget rows as an HTML table. It also recovered both Majalengka tariff associations. PaddleOCR-VL flattens tables, so it read the tariff and budget values but lost all their row associations. The 45/45 score does not cover these errors found by reading LightOnOCR's output:

- Bantaeng: the approval date reads `9 September 1984` where the page says `9 Nopember 1984`. A silent wrong month. PaddleOCR-VL read `9 Jopember`.
- Bantaeng: an invented `(Rinal)` between the signature blocks.
- Temanggung: the `Pasal 32` and `Pasal 33 s/d Pasal 44` labels moved to the end of the page, detached from their text.
- Magelang: `PUSAT JARINGAN` in a stamp became `PUSAT JAWAN`, and text the reference marks illegible was filled in.

LightOnOCR is the better of the two for degraded scans and tables. Its output needs review and a check for added content before it can serve as a transcription. Twelve pages is a small sample.

The first scoring pass gave LightOnOCR 42/45: source newlines inside an HTML `<tr>` split the Jateng row labels from their values. `prediction_text` now keeps each table row on one line, with a regression test.

Batched inference on a second T4 run reproduced every LightOnOCR prediction exactly but was slower ([batched run](colab-vlm-benchmark.md#batched-run)). A [Kaggle T4×2 runner](kaggle-t4x2-benchmark.md) is ready and unverified on Kaggle.

### Cross-check guard

[`vlm_guard.py`](../src/idn_dharmasastra_archive/vlm_guard.py) compares a VLM page with a CPU OCR reading and returns `agree`, `needs_review` or `reject_fallback_to_ocr` with the evidence. It never edits either text.

```bash
python -m idn_dharmasastra_archive.vlm_guard --ocr ocr.json --vlm vlm.json --timing timing.json
```

Results against Indra tiny. LightOnOCR at batch size 1 and 2 gave identical reports.

| Page | LightOnOCR-2-1B | PaddleOCR-VL |
| --- | --- | --- |
| pensiun | agree | agree |
| apbn | review: image placeholder | agree |
| kedinasan | agree | agree |
| kampar | **reject**: English note, placeholders, 2.5× length | agree |
| pasaman | review: image placeholder | agree |
| wakatobi | agree | agree |
| majalengka | agree | agree |
| bantaeng | review: month or year (`September`) | review: month or year (`Jopember`) |
| magelang | review: year `1960` | review: year `1960` |
| jateng | agree | agree |
| temanggung | review: `Pasal 32` and `Pasal 33 s/d 44` moved | **reject**: loop, token cap, length, Pasal numbers |
| semarang | agree | agree |

- **Caught:** the Kampar note, the Bantaeng month, the detached Temanggung labels and the PaddleOCR-VL loop.
- **False alarms:** no clean page was rejected. The Magelang `1960` flag is spurious: the year is on the page and Indra missed it, so it does not count as catching the stamp errors there. The APBN and Pasaman flags are real added markup but harmless to the text. That makes 2 of 8 LightOnOCR pages without a serious error sent to review, and 0 of 5 clean PaddleOCR-VL pages.
- **Missed:** PaddleOCR-VL's lost table associations on Majalengka and Jateng, its Pasaman regulation number and its Wakatobi errors. The guard does not compare table structure or regulation numbers.

The rules and thresholds were written after seeing these failures on these pages. The catches show the rules work on known cases, not how often they will catch new ones. `agree` does not certify a page: both engines can be wrong the same way, and checks only cover the listed failure types. A noisy OCR reading also causes extra flags, and a rejected page falls back to OCR that may itself be poor.

### Next local CPU step

Use Poppler for clean native pages and try tiny with two cores first on the scan queue. Run one zero-shot CPU layout and recognition comparison, such as a local PP-OCRv6 pipeline, on the full-page set and on newly labeled Tier 3 pages. Prioritize a sample of the estimated 423,905 native layout-risk pages for structure measurements and use OCR benchmarks on the separate pool of up to 259,904 Tier 3 OCR candidates. Both Indra variants recovered only 13 of 20 exact fields on the degraded scans, so first measure whether misses come from recognition, skipped lines or lost table relationships. Keep training on hold until the zero-shot comparison and structure checks identify a specific gap. [Corpus projection and CPU timings](corpus-triage.md)

## Where fine-tuning fits

1. **Keep the regression set frozen and label fresh documents for training and held-out evaluation.** Start with clearly legible examples of typewritten and offset-printed prose, dates, currency, fractions and units from several authorities and print runs. Keep different pages, annexes and versions of the same law together when splitting. Transcribe the printed characters and mark illegible fields separately. The labels measure the model and can train it. They do not update corpus transcriptions.
2. **Fine-tune a trainable recognition model on the fixed crops.** Indra's public release documents its ONNX inference weights and model customization path for loading weights. I did not find a supported fine-tuning recipe or training checkpoint there. Kraken's PP-OCRv6 recognizer is a candidate with a documented fine-tuning path from a compatible pretrained checkpoint and support for line-image labels. Tesseract `ind` is a second trainable baseline via `tesstrain`. Compare each fine-tune with its own starting checkpoint and with Indra. [Indra release documentation](https://github.com/datalab-to/indra) · [Kraken recognition training](https://kraken.re/7.3/user_guide/training_recognition.html) · [Tesseract training](https://github.com/tesseract-ocr/tesstrain)
3. **Measure page structure separately.** Run the same engines on complete, previously unseen pages. Score region detection, reading order, and whether article text, table headers, and values stay attached to the right source. If crops improve but complete pages still lose content, collect page and table annotations for detection or layout training. A recognition fine-tune can improve reading a visible fraction, while page structure tests establish whether the fraction is attached to the right row.
4. **Deploy only after measuring the errors that matter.** Compare exact match for amounts, dates, citations, symbols, and quantities by scan family. Track skipped and uncertain fields, reviewer time and normal-page regressions. Use the fixed cases to catch recurring failures and use fresh held-out regulations to estimate generalization. [OCR-D quality evaluation](https://ocr-d.de/en/spec/ocrd_eval.html)

No model was fine-tuned in this pass. The measured result isolates a recognition failure on cropped numerals and shows where a training experiment can be evaluated without rewriting OCR output.
