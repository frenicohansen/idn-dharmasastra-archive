# Indra tiny fine-tune, run 2: recipe, pass rule, stop rule (frozen before any GPU run)

Written 2026-12-29 before the Colab session `indra-ft2`. The sha256 of this file goes into `recipe-run2.sha256` and into `colab-log-run2.jsonl` before training starts.
Stock model: `datalab-to/indra-tiny` `rec.onnx` (Apache 2.0). Model and QAT code are those of run 1 (`indra_torch.py`, sha256 25d29eca49de…); all 236,013 parameters train, int8 weights fake-quantised.
No default-Indra reading or label is used as training text except as one of three readers whose exact agreement makes a label.

## What changed from run 1 (and why)

* Exclusion by `bpk_id`, `file_id` and sha256 at every step (`excl.py`), also files with the same law number (`law_index.jsonl.gz`). `check_shards.py` reads every shard and text file that goes to the GPU and stops on a hit. Run 1 had 9 real lines and 25 text lines of test laws in training.
* Real English scan lines (label = two readers agree), real and synthetic lines with half-cut letters, table bars and stamps at the left and right edge (never in the label), more number lines, more pre-1973 lines.
* Checkpoints every 500 steps, chosen by a rule on validation data only (below).

## Data

| Source | What | Size |
|---|---|---|
| synthetic | `clean_text4e.jsonl.gz` (digital law text, laws on any exclusion list removed; 749 English lines), 3-line blocks, free-licence fonts, 6 damage profiles, `crop_line(window=3)`. Quotas: prose .43, digits .28 (half with other digits on the same skeleton), headings .08, roman .05, names .08, English .08. `EDGE_SHARE` .35 of lines get a fragment at the left/right edge. Lines the stock model reads with CER > 0.6 are dropped. Seeds 201 and 202 (train), 203 (validation, 800). | 15,000 train |
| real | scan lines whose label is a text two of three readers give exactly (stored Indra, PP-OCRv5 Latin on the tight crop, PDF text layer); lines differing from Indra only in spacing or punctuation dropped; 4 labels found wrong by hand dropped. Validation by law (about 1 in 7 laws; a validation law has no line in train). | 4,046 train from 700 laws (311 English, 714 edge, 1,683 before 1973, 644 with ≥ 4 digits), 478 validation (89 English, 102 edge, 173 before 1973, 55 numbers) |
| retain | English lines and clean lines the stock model reads exactly: output also tied to the stock model's by KL weight 0.5 | 1,173 real lines (all English), about 12% of synthetic |

Real labels checked by hand: 200 lines (100 in the first set: 50 where the label differs from Indra, 50 where it does not; 100 English or edge lines): 4 wrong (2%); the 4 are dropped.
The 12 pages of `unseen-full-page-eval.json`, every law of the frozen test and every law the language model was trained on are excluded by id and hash.

## Optimiser

AdamW (betas 0.9/0.98, weight decay 0.01), peak learning rate 2e-4, 100 warm-up steps, cosine to 5%, gradient clip 5, batches of similar-width lines up to 12,000 columns and 32 lines, CTC loss (blank 0) plus 0.5 × KL on retain lines, QAT on, seed 2, 8,000 steps. Real shards listed twice in the training set (about 35% of lines). Checkpoint (`params.safetensors` + `rec.onnx`) every 500 steps; validation every 500 steps.

## Checkpoint choice (validation only, never the frozen test)

Validation sets are the real validation shard and the synthetic validation shard. Stock values are the "val at start" line of the same run. A checkpoint is eligible when its step is at least 2,000 and on validation:
English CER ≤ stock, edge inserted characters per 1,000 reference characters ≤ stock, real CER ≤ stock, old (before 1973) CER ≤ stock, numbers (≥ 4 digits) CER ≤ stock.
Among the eligible, take the lowest real CER (the later step on a tie). If none is eligible the run fails and no third run starts.

## GPU time (T4 = 1.32 CU per hour of session time; cap 2.0)

| Part | Session time |
|---|---|
| set-up 6, upload 4, render 15,000 + 800 lines 8, train 8,000 steps at about 0.15 s 20-22, copy back 4 | about 45 min, about 1.0 CU |

No separate short run. The new synthesis and training code ran on the CPU first (40 steps, validation, export). Session times are logged in `colab-log-run2.jsonl`; the driver stops the session at 1.95 CU. At the end `colab stop -s indra-ft2` and `colab sessions` confirm it is gone.

## Stop rule

Stop and report when: loss is NaN or infinite, or above 3 times the lowest 50-step average; English or edge validation is worse than 1.5 times stock at two evaluations in a row after step 1,000; seconds per step above twice the measured value in the first 100 steps; session time reaches 1.95 CU; the session cannot be confirmed gone.

## Frozen test and pass rule

Test `testF/` (hashes in `testF/FROZEN.json`, sha256 eae85f0cfa98…; made before training; read lines only, unreadable ones left out, no filling from context): poor scans 363 lines / 136 laws (205 / 86 before 1973), pre-1973 210 / 88, edge 155 / 106, English 104 / 26, good modern 62 / 30, numbers (≥ 4 digits) 169 / 118. Scoring: `testf.py read` + `compare` (sha256 3ba65cae8fba…), greedy CTC, CER after NFC and whitespace collapse, relative change with a 95% interval of a bootstrap over laws. Scored once for the chosen checkpoint.
Whole pages: 24 pages (`test2/pages.json`), 2 threads, through `indra_worker.read_page`; every differing line is judged against the scan with the two readings in random order (blind X/Y, key kept apart), 20 pages or more.

The model passes only if ALL hold:
1. Poor scans: at least 20% fewer character errors and the interval entirely below 0.
2. Pre-1973 lines and good modern lines: not worse than stock (character errors not higher).
3. Number lines: lines read digit-exact not fewer than stock.
4. Edge lines: inserted characters not more than stock.
5. Whole pages: at least 5 fixed words per damaged word, and no number damaged that stock had right more often than the reverse.
6. English: reported with the interval. If not worse than stock the model may read every page. If worse and 1 to 5 hold, it passes for Indonesian pages only and is not called a full pass.

If it passes, stock, new model, and new model with the guarded language-guided reading (LM sha256 76451ea32a30…, merged code of `feat/dataset-builder`) are measured on the same test without tuning; both models are timed per page on this computer.
If it fails, the report names the rule and why. No third run.
