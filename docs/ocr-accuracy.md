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

LightOnOCR is the best reader of degraded scans and tables. It ran on a Colab T4 in float32 at batch size 1, 19 s per page. Its output still needs review before it counts as a transcription:

- Its 24.75% on modern scans comes from the short Kampar cover page, where it invented Markdown image placeholders and an English note.
- Bantaeng reads `9 September 1984` where the page says `9 Nopember 1984`, a silent wrong month that 45/45 does not show.
- Temanggung `Pasal` labels moved to the end of the page, and Magelang stamp text was misread or filled in.

PaddleOCR-VL repeated one line on the Temanggung page until the token cap and flattens tables, so it lost every row association. Twelve pages is a small sample.

## Page router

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
- False alarms: 2 of 8 clean LightOnOCR pages went to review for added image markup or a spurious Magelang year `1960`.
- Missed: lost table associations, wrong regulation numbers and other PaddleOCR-VL errors, because the guard compares neither table structure nor numbers.

The rules were written after seeing these failures, so the catches show they work on known cases. `agree` does not certify a page, because both engines can be wrong the same way.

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

Training omits pages rejected by the VLM guard. The JSON report gives out-of-fold ROC AUC, precision, and recall for both classifiers. Folds keep each regulation together. The exported threshold comes from the out-of-fold predictions at a minimum of 95% recall. That recall describes the training sample's cross-validation results.

All three commands exclude held-out regulations by both `file_id` and `bpk_id`. After training, freeze the language model, classifier and threshold. Use `router_ml.load_router` and `extract_page_features` on the saved Indra tiny readings for the [12-page evaluation](examples/unseen-full-page-eval.json). Compute furniture indices from the full PDF's saved pages when available. With a single cached page, use its labeled furniture blocks. Compare the resulting routes with the reference-based failure labels from `scripts/full_page_benchmark.py`.
