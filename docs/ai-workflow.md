# AI workflow notes

What this project learned about using agents and models on OCR work, in the order the evidence arrived.

## What worked

- **Triage before spending.** A seeded sample of 225 PDFs across nine strata sized the corpus before any GPU time or training. About 73% of pages are native, 14% modern scans and 13% need OCR, so only the last group justifies a GPU.
- **A small evaluation that someone checked by eye.** Twelve pages from twelve regulations, 45 critical fields, references read against 300 DPI renders. No two pages share a `file_id` or `bpk_id`, and the router lexicon was mined without them. CER alone misled: PaddleOCR-VL scored 37.86% CER and still found 39 of 45 fields.
- **Tiered engines with a guard.** Poppler for clean native pages, Indra tiny for scans, LightOnOCR on a T4 for pages the router rejects. `vlm_guard` caught the Kampar invented note, the Bantaeng wrong month and the PaddleOCR-VL loop without rejecting a clean page.
- **Profile, then optimize.** The assumed limiter was OCR. The profile showed `pdftoppm` PNG compression took 78% of `tiered-laws`, 4.9 s against 0.28 s for raw PPM. Fixing that and warming Indra cut the pilot from 276.6 s to 60.8 s.
- **Gate every speedup on output.** Each run was diffed against pinned baseline records, queue and export. A faster pdfium render failed the gate with 36 of 45 fields against 38.
- **Stream, one item at a time.** Pre-rendering every page of a PDF filled `/tmp`, which is tmpfs. Rendering and reading one page at a time keeps disk and memory flat.

## What did not work

- **Labeling and fine-tuning first.** A 15-crop set and plans for Kraken and Tesseract training came before anyone measured where full-page errors happen. The errors that mattered were lost table rows and added content, not crop recognition. No model was trained and the crop set was removed.
- **Trusting Poppler on scans.** A scan with an embedded text layer often looks clean. Poppler's router flagged 2 of its 8 failing pages, which is why Tier 1 also checks raster coverage.
- **T4 `float16` and larger batches.** LightOnOCR in `float16` decoded every token to `!`. Batch 2 was 21% slower per page and batch 4 ran out of memory.
- **PaddleOCR-VL on legal pages.** It flattened tables and looped on a repeated line until the token cap.
- **A second notebook service.** The T4x2 runner stayed in the free queue and never ran, so it was removed.
- **Keeping every experiment.** One-off scripts, manifests and a notebook outlived their questions and made the repo look more active than it was. They were pruned once the tiered pipeline replaced them.
- **Probing a CLI with `--help`.** `build-release` has no argument parser, so `--help` became an output directory and got committed.
- **Stopping a session that was not ours.** An unnamed T4 session held the GPU slot during one run. It was stopped only after the account owner approved.

## Working rules

- Write the claim and the decision it changes before measuring. Report the run count, the range and the limiter.
- Compare against pinned output from the old code in `/tmp/dharmasastra-triage/`, never from memory.
- Check the evaluation pages after any change to rendering, models or routing.
- Name every Colab session, pass `--timeout 900`, and stop only your own.
- Compare gray pixels, since PPM and PNG decode to gray one level apart in OpenCV, which changed OCR on degraded scans.
- Cache nothing in the repo. Commit one verified unit at a time, with tests passing.
