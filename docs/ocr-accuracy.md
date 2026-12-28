# OCR accuracy

The [12-page evaluation](examples/unseen-full-page-eval.json) holds 12 distinct regulations: 3 born-digital pages (including PP 40/1950 with historical spelling), 4 modern scans (including the Majalengka tariff table) and 5 degraded scans (gutter loss, a stamp over the citation, typewriter print, bleed-through, an old budget annex). Each case pins its source SHA-256, and no two cases share a `file_id` or `bpk_id`. References were transcribed from 300 DPI renders. Seven `[ILLEGIBLE]` spans are listed in the manifest and masked from the scores.

Scoring is micro-averaged over 9,284 characters and 1,289 words. Exact fields preserve case, digits and separators. Table fields need the description, unit and amount in the same row. A page is a routing failure when its CER is above 8% or it misses a critical field.

```bash
uv run python scripts/full_page_benchmark.py docs/examples/unseen-full-page-eval.json
```

Add `--predictions NAME=predictions.json` (one raw text per case ID) to score another engine, and `--reuse-builtins results.json` to reuse earlier Poppler and Indra readings. The cache is rejected when the manifest changes.

## Results

| All 12 pages | CER | WER | Exact fields |
| --- | ---: | ---: | ---: |
| Poppler | 7.60% | 16.76% | 33/45 |
| Indra default | 7.85% | 13.58% | 37/45 |
| Indra tiny | 6.84% | 12.57% | 38/45 |
| PaddleOCR-VL | 37.86% | 60.20% | 39/45 |
| LightOnOCR-2-1B | 6.57% | 9.62% | 45/45 |

| Pages | Poppler | Indra tiny | LightOnOCR-2-1B |
| --- | ---: | ---: | ---: |
| Native, CER / fields | 0.00% / 14/14 | 0.13% / 14/14 | 0.92% / 14/14 |
| Modern scans | 6.33% / 7/11 | 5.27% / 11/11 | 24.75% / 11/11 |
| Degraded scans | 16.69% / 12/20 | 15.08% / 13/20 | 3.61% / 20/20 |

LightOnOCR is the best reader of degraded scans and tables. It ran on a Colab T4 in float32 at batch size 1, 19 s per page (13.5 s per page on vLLM, see below). Its output still needs review before it counts as a transcription:

- Its 24.75% on modern scans comes from the short Kampar cover page, where it invented Markdown image placeholders and an English note.
- Bantaeng reads `9 September 1984` where the page says `9 Nopember 1984`, a silent wrong month that 45/45 does not show.
- Temanggung `Pasal` labels moved to the end of the page, and Magelang stamp text was misread or filled in.

PaddleOCR-VL repeated one line on the Temanggung page until the token cap and flattens tables, so it lost every row association. Twelve pages is a small sample.

## Reading order of split lines

On justified scans Indra 1.3.1 cuts a printed line into fragments at wide gaps, and its learned order model sometimes emits a right-hand fragment after the next printed line ("yang mengatur perseroan terbatas. mengenai"). Words and boxes are right. `ocr/reading_order.py` puts a fragment back from the stored boxes when the strip between the fragments is spanned by a neighbouring row and no row shows it as a column gutter. It moves existing text only, and leaves a page alone when a moved line is not found once in the markdown and the blocks. Tables keep their order.

`set_view` applies it when it builds the page view, and `export-laws` rebuilds every view from `candidates`, so stored records need no new OCR and `candidates` keeps Indra's order. On 160 stored files (2,003 pages) the rebuild reproduced the stored views, outlines and table links exactly with the repair off.

Check: 330 random justified Tier 1 PP and UU pages were rendered at 300 DPI, read with Indra tiny and compared with the native text, split by regulation. The tuning half had 8 pages improved, 0 worse (sequence error 2.07% to 1.98%). A fresh held-out half had 7 improved, 0 worse and 103 unchanged (4.45% to 4.28%). A first draw of that half found one worse page, a typewriter scan where a fragment jumped a line above it. That led to the rule that a fragment only moves past lines printed below it. Stored scans: 14.8% of auto-accepted Indra prose pages change (PP 16.6%, UU/Perppu 13.0%, Perda 4.7%). Of 15 random changed stored pages checked against the scan, none moved text wrongly. Gaps that no neighbouring row spans stay unfixed, for example PP 13/2019 page 12.

## Rules router

`quality.py` routes each page to `accept_native`, `accept_local_ocr`, `retry_contrast` or `escalate_hard_page`. A flag is either of the last two. The lexicon (`ocr/data/id_legal_lexicon.txt`, 3,752 words) was mined from words in at least three regulations outside this evaluation set, and its generator script has been removed.

| Engine | Routing precision | Routing recall | True positives / flags |
| --- | ---: | ---: | ---: |
| Poppler | 100% | 25% | 2/2 |
| Indra default | 80% | 66.67% | 4/5 |
| Indra tiny | 71.43% | 100% | 5/7 |

Tiny flagged all five failing pages with two false alarms, so it is the engine to screen with. The thresholds were tuned on these 12 pages, so the figures show the effect of the last revision and say little about new pages.

## Cross-check guard

`ocr/vlm_guard.py` compares a VLM page with the Indra tiny reading and returns `agree`, `needs_review` or `reject_fallback_to_ocr` with the evidence. It never edits either text. Run it alone with `python -m idn_dharmasastra_archive.ocr.vlm_guard --ocr ocr.json --vlm vlm.json --timing timing.json`.

On these pages LightOnOCR gave 6 `agree`, 5 `needs_review` and 1 reject (Kampar). PaddleOCR-VL gave 9, 2 and 1 (the Temanggung loop).

- Caught: the Kampar note, the Bantaeng month, the detached Temanggung labels and the PaddleOCR-VL loop. No clean page was rejected.
- False alarms: 2 of 8 clean LightOnOCR pages went to review for added image markup or a spurious Magelang year `1960`. The crest image marker no longer counts unless image markers fill a quarter of the page.
- Missed: lost table associations, wrong regulation numbers and other PaddleOCR-VL errors, because the guard compares neither table structure nor numbers.

The rules were written after seeing these failures, so the catches show they work on known cases. `agree` does not certify a page, because both engines can be wrong the same way.

### Repetition

A line or word tail that repeats is a loop only when the CPU reading does not show the same repeats. The CPU reading is counted as a stream of words, because Indra often joins `Huruf a` and `Cukup jelas.` on one line that the VLM keeps apart. A line is a loop when the CPU shows fewer than half of its repeats and at least 3 fewer. A read that hit the token cap, or was cut by the runner's loop stop (`loop_stopped`), always counts as a loop. No word is special-cased.

### On 95 pages from the vLLM run

Pages: the 12 tables, the 23 pages where the CPU reader got a grade C (the LightOnOCR reading graded A 17, B 4, C 2) and 60 pages where the CPU reader got a grade A. The rules were tuned on these pages, so the figures describe them and say little about new pages.

| | agree | needs_review | reject |
| --- | ---: | ---: | ---: |
| Guard before | 11 | 72 | 12 |
| Guard after | 85 | 8 | 2 |

- The crest marker alone caused 64 of the 72 reviews. The largest crest share on any legitimate page is 12%. The loop that wrote 184 markers is 94% markers, and 42% once cut after 363 tokens, so the 25% limit separates them.
- 10 of the 12 rejects were false: explanatory pages where `Cukup jelas.` is printed once per article, and the CPU reading shows exactly the same number of repeats on all 10. They agree now. The two real rejects stay: the looping figure page (C_g054) and the closing English note on A_g024.
- 74 pages changed to `agree`: 61 grade-A pages, the 12 tables and 1 grade-B page (C_g088, whose only flag was the crest). No grade-C page agrees: C_g040 (tiny type) stays in review for dates and numbers and C_g054 stays rejected. C_q59, graded B, already agreed. C_q49 and C_g034 (B) remain in review.
- Of the 12 tables that now agree, C04 has a dropped blank row, so each of its 69 values sits one row too high. The guard compares words and numbers, not rows, so it cannot see this. Three more (A17, A24, E18) differ from the reference only by hyphen joins and a missing space after a list number.
- Without `--timing`, the guard cannot see the token cap or the loop stop. The cut g054 read still goes to review because 42% of it is image markers, but a cut loop of plain text would agree.

## LightOnOCR on vLLM

vLLM 0.36.0 with float32 on a Colab T4, the same pinned checkpoint, greedy, 1540 px, 4096 tokens, on the 95 pages above.

| | transformers, batch 1 | vLLM |
| --- | ---: | ---: |
| Seconds per page, steady | 45.6 mean on the 35 pages | 13.5 |
| Exact table cells (12 tables, 396 cells) | 325 | 325 |
| Compute units per 10,000 pages | 167 | about 50 |
| Start-up | not measured | about 4.8 minutes |

- Both runs agree on 32 of 35 pages word for word. Two differ only in HTML markup. On C_g034 (a degraded typewriter scan) vLLM reads `PERATURAN` where transformers read `TERATURAN`, but `relanjutkan` and `bertojuan` where transformers were right. Neither read `tekad` (`telah` and `tukad`). The page stays grade B.
- Two passes over 94 pages gave identical text, so greedy decoding is repeatable on this setup.
- On the 60 grade-A pages no number, date or legal reference got worse. Two improved: A_g049 gains the printed page number, and A_g043 loses a `34` the CPU text invented. Word differences are 102 over 60 pages, median 1 per page.
- The loop stop: C_g054 takes 110.6 s to hit 4096 tokens alone and 12.6 s when cut at 363 tokens. Without masking tables the loop test fired on 20 of the other 94 pages, all of them with tables, so tables are masked and the test applies only to reads that did not end on their own. With the mask only C_g054 fires.
- vLLM's own repeat stop (`repetition_detection`, 16 repeats of 4 to 64 tokens) is only a shortcut: the loop test decides what is kept. It has not been run on a GPU yet.

## Distill an ML router

Use finished conversion records to fit the character language model and sample scanned pages. Set `records` to a conversion output directory or its `regulations` subdirectory. Repeat `--records-dir` to combine outputs. Keep the model and bundle under `/tmp/dharmasastra-triage/`.

```bash
work=/tmp/dharmasastra-triage/distill
uv run python scripts/distill_router.py fit-lm --records-dir "$records" --out "$work/lm.json"
uv run python scripts/distill_router.py sample --records-dir "$records" --out-dir "$work" --pages 250
```

The sample caps each regulation at three pages. It reads PDFs from `.source-cache` beside the records. Use `--local-dir` for originals stored elsewhere or `--fetch` to fill missing files. Run the bundle with the [Colab Tier 3 runner](tiered-pipeline.md#state-ledger). Extract the prediction ZIP into `$work`, then train the router.

```bash
uv run --with scikit-learn python scripts/distill_router.py train \
  --manifest "$work/sample_manifest.json" --predictions "$work/vlm_predictions.json" \
  --timing "$work/vlm_timing.json" --lm "$work/lm.json" --out-model "$work/router.json"
```

The Colab distillation set has 250 pages. The VLM guard rejected 11, leaving 239 labels across 155 regulations. Of those labels, 68 were positive. A label is positive if Indra differs from LightOnOCR by at least 8% CER, LightOnOCR finds a numeric table missing from Indra, or the material numbers differ. The numeric comparison counts normalized tokens with four or more digits, a decimal separator, or a percent sign. It ignores bare one- to three-digit page numbers and changes in column order.

| Five-fold cross-validation | Precision | Recall | ROC AUC |
| --- | ---: | ---: | ---: |
| Logistic regression | 37.42% | 85.29% | 0.7763 |
| Gradient-boosted trees | 46.77% | 85.29% | 0.8038 |

Each fold keeps regulations together by `bpk_id`. The training command chooses the model with the highest out-of-fold precision at or above `--min-recall`, which defaults to 0.85. ROC AUC breaks model ties. The packaged tree model uses the cross-validation threshold of 0.12206032298901842.

All three distillation commands exclude held-out regulations by both `file_id` and `bpk_id`. One read-only run with the frozen model on the [12-page evaluation](examples/unseen-full-page-eval.json) gave 71.43% precision, 100% recall, and 1.0 ROC AUC against the reference-based failure labels. The router flagged all five Indra failures, plus Kampar and Wakatobi. The run scored every cached Indra tiny reading, including the three native cases. It used measured raster coverage and labeled furniture from each cached page. The cache has one page per PDF, so the run could not detect repeated margins across pages.
