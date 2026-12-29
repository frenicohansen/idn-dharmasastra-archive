# Fine-tuning Indra tiny

Status (2026-12-29): trainable, two runs done, **not deployed**. Run 1 beat the stock reader on poor scans but failed the English rule written before it ([recipe](indra-finetune-recipe.md), sha256 8c7dfe53…). Run 2 ([recipe](indra-finetune-recipe-run2.md), sha256 d9d11f12…) passed the line rules for poor scans, old scans, numbers and line edges, but **failed the whole-page rule** (fixed words per damaged word 2.4 instead of 5; numbers 35 fixed, 37 damaged) and reads English worse by point estimate. A third run was not started. This page is what the tools do and what to remember; the numbers are in the run reports.

## Correction to run 1

The first report said the training data held no line of any test law. That was wrong: 9 real lines of `bpk_id` 41400 and 25 text lines of test laws (about 34 of 40,000 training lines) were in the run-1 data. Recomputed on laws and texts that training never saw (separate code by the coordinator), poor scans went 175 to 114 errors (-35%, interval -48% to -21%); that is the run-1 number to quote, not 37.6%. Since run 2 every set is filtered by `excl.py` (file_id, bpk_id and sha256, spreading over files that share a law number or bytes) and `check_shards.py` reads every shard and text file that goes to the GPU and stops on a hit.

## What was shown

* `datalab-to/indra-tiny` `rec.onnx` (Apache 2.0 weights) is rebuilt in PyTorch by `scripts/indra_finetune/indra_torch.py`, a node-by-node ONNX executor. It equals ONNX Runtime to 7.6e-5 on the 288 frozen lines; writing unchanged weights back gives a byte-equal set of initializers and identical `indra_ocr` text.
* Weights are int8 with fp16 scales (51 tensors) or fp16 (68 tensors). Training uses fake quantization (`IndraRec.qat`): the forward pass rounds to the stored grid with a straight-through gradient, so the exported file is what was trained (parity 5e-5). Weights cannot leave the original ±127 range; keep the learning rate near 2e-4.
* The output `ids` of `rec.onnx` is the per-frame argmax. Collapse repeats, drop blanks and honour `lengths`, or every letter doubles.
* Inputs are 96 px windows (the line plus the page above and below) made by `indra_ocr.rec_preproc.crop_line(window=3)`, width padded to a multiple of 8, with the true width in `widths`.
* First run on a T4: 0.15 s per step (batch up to 32 lines or 12,000 columns), 6,000 steps in 15 minutes, 0.84 compute units for both sessions.
* Frozen test of 423 lines from 114 laws (poor scans 305 lines): errors on poor scans fell 37.6% (2.03% to 1.27%), before 1973 37%, numbers 35%. English 1.17% to 1.36% (4 more characters, 3 of them on degraded typewriter lines both models misread), which fails the rule. On tight crops without page context the new model inserts stray characters at line edges.

## Run 2 (recipe-run2, one T4 session, 0.65 compute units)

* Data: 4,046 real lines from 700 laws (311 English, 714 line-edge fragments, 1,683 before 1973, 644 with numbers), listed twice, plus 15,000 synthetic lines with 35% edge fragments; 200 labels hand-checked, 4 wrong (2%). 8,000 steps, learning rate 2e-4, KL anchor 0.5 on retain lines, 0.10 s per step. The checkpoint (step 8000) was chosen on validation lines by a rule written first.
* Fresh frozen line test (612 lines, 230 laws, scored once), stock to run 2 errors: all 320 to 154 (-52%, interval -63% to -40%); poor scans 276 to 106 (-62%); line edges 120 to 58 (inserted characters 12 to 5); numbers 117 to 42 (-64%); good modern 0 to 0; **English 14 to 20 (+43%, interval -46% to +200%)**.
* Whole pages (24 pages, 529 differing lines, judged blind on X/Y sheets): the new reader fixed 278 words and damaged 118. Gains are on old and poor pages; on modern pages it damaged more than it fixed (a modern perda scan: 6 damaged, 1 fixed) and it reads specks and rotated table-year cells as text more often than stock (13 against 3 lines). The pass rule asked for 5 fixed words per damaged word and no more damaged than fixed numbers; it got 2.4 and 35 against 37, so it fails.
* The line test passed what the page test failed, so judge any new reader on whole pages. Likely cause (not tested): the training lines come from damaged scans, so the reader loses on clean modern text and on noise crops; a next run would need clean modern lines and empty-target noise crops among its retain lines.

## Combining stock and run 2 (no training)

* Weight mix (alpha 0.6, float, re-rounded onto the stock int8 grid) plus a per-line gate (stock read text, mixed line confidence higher, same word count) plus the guided reading: on the 24 dev pages 239 words fixed and 18 damaged. On 40 fresh pages from unseen laws (blind): **112 fixed, 21 damaged (5.3, interval by page 2.4 to 10.7)**. Before 1973 it gives 99:10; on clean modern pages, English pages and printed tables it damages (one digit or letter wrong where stock is right, `7.797.580,00` to `7.797.550,00`), so the bar failed and the worker is unchanged.
* Stock and run 2 disagree on a digit on 11% of the testF lines with digits; the stock digits are wrong in 22 of those 26 and in 4 further lines without disagreement.
* Judge any combined reader on clean modern pages and tables before anything else. A page selector (scan quality learned, not year or confidence) is the open question; stock page confidence does not separate the damaged pages.
* Tools: `mix.py` (weights), `combine_lines.py` (line sets: stored probabilities, averages), `combine_page.py` (whole pages with a mixed or averaged recognizer, `png` renders pages), `combine_judge.py` (merge rules, scoring from earlier verdicts, blind sheets of what is new), `select40.py` (fresh pages from unseen laws).

## The mixed reader for laws before 1973 (one rule, one test)

* Rule (`old_rule.py`, frozen with hashes in `combine/FROZEN-old.json` before any test page was read): the mixed reader (alpha 0.6, gate `nonempty,conf,words`, guided reading) is used only for a law whose year in the file id is before 1973 and only on pages whose language label (`page_language.py`, `ocr/language.py` of `feat/language-label`) is `id`; any other label, `undetermined` included, keeps stock. A line in which the mix changes the digits of a word keeps stock's word there and is noted as disputed; the other changed words are taken over.
* Test: 50 pages from 50 unseen laws before 1973 (`select50.py`; 42 Keppres, 6 UU, 1 PP, 1 perda; only 7 unseen UU/PP laws existed, so the rest is natural share), blind X/Y sheets, all 577 changed groups judged (`tally50.py`). Result: 44 pages carried the label `id` and were read by the rule; **563 words fixed, 21 damaged (26.8, interval by page 17.8 to 47.8)**, 246 words wrong on both sides, no page worse than stock. The 25 pages where stock confidence is 0.9 or more: 136 fixed, 6 damaged. Numbers: no digit made wrong; one reference code lost a letter (`No.37/P.M./P.D./1964` to `P.K.`) and one `5•` became `5.`.
* Where stock and the mix disagree on a digit (the disputed lines, kept as stock): of 31 real number groups stock was right 3 times, the mix 18 times, both wrong 10 times, 2 unreadable. The digit guard therefore costs more than it saves before 1973 on this sample.
* Tools added: `old_rule.py`, `page_language.py`, `select50.py` (pages from unseen laws, national types first), `tally50.py`.

## The same rule for 1973 to 1998 (two strata, one frozen bar)

* Rule unchanged except the year window; bar frozen in `combine/FROZEN-mid.json` before any page was chosen (`select_years.py`): a stratum passes alone with 5 fixed per damaged word, lower end of the by-page interval at 3 or more, no printed number worse, no page clearly worse (damaged above fixed and at least 3). Too few changes (under 30 judged words or under 8 pages with a change) means undecided, not passed.
* A, 1973 to 1985, 30 pages from 30 laws: **236 fixed, 5 damaged (47.2, interval by page 19.4 to 271)**, passes. B, 1986 to 1998, 40 pages from 40 laws: **72 fixed, 14 damaged (5.14, interval 2.47 to 15.2)**, fails on the interval and on one budget-table page (2 fixed, 4 damaged). Clean printed pages show 24 fixed and 1 damaged over both strata; the damage sits on tables (B: 21 fixed, 9 damaged on 8 table pages). No printed number was made worse in either stratum (`tally_mid.py`).
* Second reader on the disputed digit lines (106 lines of the three tests, `second_check.py`, `second_score.py`): taking the mix number only when PP-OCRv5 Latin gives the same ordered numbers settles 42 lines right and 9 wrong (7 of them lines where stock was also wrong), and leaves 54 unsettled. It is a safe gate for accepting the mix digits, not a way to decide the rest.

## Tools (`scripts/indra_finetune/`)

Paths come from the environment: `INDRA_TINY_DIR` (the stock `indra-tiny` snapshot), `DHARMA_OUT` (the output tree of the archive run), `INDRA_FT_WORK` (scratch and the Colab log). Run 1 also had tools to prove model equality and write-back (`inspect_onnx`, `check_equal`, `writeback_same`); `indra_torch.py` still has the executor and `write_back`, and the proofs are in the run-1 report. The tools run in their own environment (torch CPU, onnx, onnxruntime, safetensors, numpy, pillow); the archiver does not depend on them.

| Step | Tool |
|---|---|
| leakage rule and checks | `excl.py`, `law_index.py`, `check_shards.py`, `refilter_shards.py`; `frame.py` (scan frame) |
| clean text and English | `scan_records.py`, `prep_text.py`, `english_filter.py` (character-bigram models, no word lists) |
| real lines | `pick2.py`, `select_top.py`, `extract.py`, `paddle_read.py`, `edge_ink.py`, `addlabels.py`, `make_real_shards.py`, `merge_real.py`, `sheet.py` (contact sheets for hand-checking and transcribing) |
| synthetic lines | `synth.py`, `filter_synth.py` |
| training | `finetune.py` (CTC, QAT, KL anchor on retain lines, per-group validation) |
| Colab T4 | `pack.py`, `drive_colab.py`, `remote_*.py`, `run2.sh` (what runs on the VM) |
| scoring | `score.py` (greedy CER), `compare.py` (law-level paired bootstrap), `select_test.py` and `testf.py` (frozen test, reading), `page_run.py` and `page_diff.py` (whole pages end to end through `indra_ocr`; blind X/Y sheets and a tally) |
| combining | `mix.py`, `combine_lines.py`, `combine_page.py`, `combine_judge.py`, `select40.py`, `select50.py`, `tally50.py`, `old_rule.py`, `page_language.py`, `select_years.py`, `tally_mid.py`, `second_check.py`, `second_score.py` |

## Rules for any next run

* Write the recipe, pass rule and stop rule down with a hash before the first paid step. The pass rule of the first run: poor-scan errors down by 20% with the law-level interval below zero, no more English errors, numbers and good modern scans not worse, before 1973 not worse.
* Judge on whole pages before anything else; the line test of run 2 passed what the page test failed. The page rule: at least 5 fixed words per damaged word, numbers not more damaged than fixed, a drop on English reported with its interval.
* Score the frozen test once. Pick the checkpoint on validation lines only. The test of the first run has been scored; use a fresh test of at least 100 English and 100 edge-fragment lines for the next one.
* Foreign text is official law: keep a drop on English or other languages as a failure.
* Real labels from agreement of readers are biased to easy lines and wrong on letter-spaced words (the text layer has no spaces). Drop lines where label and Indra differ only in spacing or punctuation.
* Colab: the `upload` API answers 500 unless the folder exists; upload in 24 MB parts and check the sha256 on the VM; the VM has 2 CPU cores, so render synthetic lines there instead of uploading them (15,000 lines took 7 minutes).
* Nothing private goes to the VM: the scripts, public fonts, public law text, stock model weights.
