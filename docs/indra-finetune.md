# Fine-tuning Indra tiny

Status (2026-12-29; the recipe of the first run is kept unchanged in [indra-finetune-recipe.md](indra-finetune-recipe.md), sha256 8c7dfe53…): trainable, first run done, **not deployed**. The first run beat the stock reader on poor scans but failed the English rule written before it. The full numbers are in the run report; this page is what the tools do and what to remember.

## What was shown

* `datalab-to/indra-tiny` `rec.onnx` (Apache 2.0 weights) is rebuilt in PyTorch by `scripts/indra_finetune/indra_torch.py`, a node-by-node ONNX executor. It equals ONNX Runtime to 7.6e-5 on the 288 frozen lines; writing unchanged weights back gives a byte-equal set of initializers and identical `indra_ocr` text.
* Weights are int8 with fp16 scales (51 tensors) or fp16 (68 tensors). Training uses fake quantization (`IndraRec.qat`): the forward pass rounds to the stored grid with a straight-through gradient, so the exported file is what was trained (parity 5e-5). Weights cannot leave the original ±127 range; keep the learning rate near 2e-4.
* The output `ids` of `rec.onnx` is the per-frame argmax. Collapse repeats, drop blanks and honour `lengths`, or every letter doubles.
* Inputs are 96 px windows (the line plus the page above and below) made by `indra_ocr.rec_preproc.crop_line(window=3)`, width padded to a multiple of 8, with the true width in `widths`.
* First run on a T4: 0.15 s per step (batch up to 32 lines or 12,000 columns), 6,000 steps in 15 minutes, 0.84 compute units for both sessions.
* Frozen test of 423 lines from 114 laws (poor scans 305 lines): errors on poor scans fell 37.6% (2.03% to 1.27%), before 1973 37%, numbers 35%. English 1.17% to 1.36% (4 more characters, 3 of them on degraded typewriter lines both models misread), which fails the rule. On tight crops without page context the new model inserts stray characters at line edges.

## Tools (`scripts/indra_finetune/`)

Paths come from the environment: `INDRA_TINY_DIR` (the stock `indra-tiny` snapshot), `DHARMA_OUT` (the output tree of the archive run), `INDRA_FT_WORK` (scratch and `colab-log.jsonl`). The tools run in their own environment (torch CPU, onnx, onnxruntime, safetensors, numpy, pillow); the archiver does not depend on them.

| Step | Tool |
|---|---|
| model equality, write-back | `inspect_onnx.py`, `dump_reference.py`, `check_equal.py`, `writeback_same.py`, `check_export.py` |
| leakage lists, scan frame | `exclude.py`, `frame.py` |
| clean text and English | `scan_records.py`, `prep_text.py`, `english_filter.py` (character-bigram models, no word lists) |
| real lines | `pick_lines.py`, `pick_english.py`, `extract.py`, `paddle_read.py`, `build_real.py`, `make_real_shards.py`, `sheet.py` (contact sheets for hand-checking and transcribing) |
| synthetic lines | `synth.py`, `filter_synth.py`, `calib_synth.py` |
| training | `finetune.py` (CTC, QAT, KL anchor on retain lines, per-group validation) |
| Colab T4 | `pack.py`, `drive_colab.py`, `remote_*.py` |
| scoring | `score.py` (greedy CER on the frozen windows), `compare.py` (law-level paired bootstrap), `eval_prev.py` (end to end through `indra_ocr`) |

## Rules for any next run

* Write the recipe, pass rule and stop rule down with a hash before the first paid step. The pass rule of the first run: poor-scan errors down by 20% with the law-level interval below zero, no more English errors, numbers and good modern scans not worse, before 1973 not worse.
* Score the frozen test once. Pick the checkpoint on validation lines only. The test of the first run has been scored; use a fresh test of at least 100 English and 100 edge-fragment lines for the next one.
* Foreign text is official law: keep a drop on English or other languages as a failure.
* Real labels from agreement of readers are biased to easy lines and wrong on letter-spaced words (the text layer has no spaces). Drop lines where label and Indra differ only in spacing or punctuation.
* Colab: the `upload` API answers 500 unless the folder exists; upload in 24 MB parts and check the sha256 on the VM; the VM has 2 CPU cores, so render synthetic lines there instead of uploading them (15,000 lines took 7 minutes).
* Nothing private goes to the VM: the scripts, public fonts, public law text, stock model weights.
