# Indra tiny fine-tune: recipe, pass rule, stop rule (frozen before any GPU run)

Written 2026-12-29, before the first Colab session. The sha256 of this file is recorded in `recipe.sha256` and in the log of the first session.

## What is trained

`datalab-to/indra-tiny` v1 `rec.onnx` (Apache 2.0 weights, sha256 `b8606c99…d17019`), rebuilt in PyTorch (`indra_torch.py`; equal to ONNX Runtime to 7.6e-5 on 288 lines).
All 236,013 parameters are trained. The int8 weights are fake-quantised in the forward pass (scales fixed, straight-through), the fp16 tensors are rounded to fp16, so the exported file is what was trained.
No default-Indra model, reading or label is used anywhere.

## Data (three sources, marked by `meta.source`)

| Source | What | Size |
|---|---|---|
| synthetic | lines of digital law text of 18k laws (not in any frozen test, nor in training/eval, second-reader, lm-check, ideas-antigravity or the 12-page eval), rendered in 3-line blocks with free-licence typewriter and old-print fonts, 6 damage profiles (clean, mild, poor, fax, photocopy, old), cut with `crop_line(window=3)`. Kinds: prose .45, digits (numbers, dates) .20, letter-spaced and plain headings .12, names .12, roman numerals .05, English .06. Lines the stock model reads with CER > 0.6 are dropped (they are unreadable). | 15,000 rendered on the VM (seeds 101, 102), validation 800 (seed 103) |
| real | scan lines whose label is a text two of three readers give exactly (stored Indra, PP-OCRv5 Latin on the tight crop, the PDF's own text layer). Lines where label and Indra differ only in spacing or punctuation are dropped (letter-spaced headings: the text layer has no spaces). One label found wrong by hand is dropped. 5% of laws held out for validation. | 1,786 train, 98 validation, 259 laws, 624 before 1973 |
| retain | a flag on English lines and on clean lines the stock model reads exactly; the output is also tied (KL, weight 0.5) to the stock model's | about 12% of the synthetic lines and half of the real modern lines |

Real labels were hand-checked on 112 lines (56 where label differs from Indra, 56 where it does not): see report.

## Optimiser

AdamW (betas 0.9/0.98, weight decay 0.01), peak learning rate 2e-4, 100 warm-up steps, cosine to 5%, gradient clip 5, batches of similar-width lines up to 12,000 columns and 32 lines, CTC loss (blank 0) plus 0.5 × KL on retain lines, QAT on, seed 1. The real shards are listed three times (about 26% of the lines).
Checkpoint every 250 steps (params.safetensors + rec.onnx, ~1.2 MB each).

## Runs

1. **Short run** (Colab, 300 steps, 1,500 synthetic lines + real): shows that the loss falls, that export works on the GPU (QAT parity of the exported file against ONNX Runtime), and measures seconds per step.
2. **Main run**: steps = min(6,000, floor(35 min / measured s per step)), same settings, 15,000 synthetic lines.
3. **Scoring**: once, on the frozen test, locally with ONNX Runtime, of the checkpoint chosen by the rule below. The test is not looked at in between.

Checkpoint choice (made on validation only, never on the frozen test): the last checkpoint whose validation English CER is not above the stock model's and whose real-validation CER is not above the stock model's; if there is none, the run fails.

## GPU time and units (T4 = 1.32 CU per hour of session time)

| Part | Session time | Units |
|---|---|---|
| short run: set-up 6, upload 3, render 3, train 5, copy back 3 | ~20 min | ~0.45 |
| main run: set-up 6, upload 3, render 7, train 35, copy back 3 | ~55 min | ~1.2 |
| expected total | | ~1.7 |
| hard cap (coordinator) | | 5.0 |

Session times are logged in `colab-log.jsonl`; the driver stops the session by itself at 4.95 CU.

## Pass rule (on the frozen test of 423 readable lines, 114 laws; stock model's numbers in brackets)

The fine-tuned model is "useful" only if ALL hold, with greedy CTC decode, CER after NFC + whitespace collapse, `win` protocol:

1. poor scans (305 lines, 83 laws; stock CER 2.03%): at least 20% fewer character errors (CER ≤ 1.62%) and the 95% interval of the law-level paired bootstrap of the relative change lies entirely below 0.
2. pre-1973 lines (121 lines, 32 laws; stock 4.15%): not worse than stock.
3. good modern scans (62 lines; stock 0.04%): at most 1 more wrong line than stock and CER ≤ 0.09%.
4. English lines (40 lines; stock 1.17%): no more character errors than stock. Any rise fails the run (foreign text is official law).
5. lines with 4 or more digits (115 lines; stock 2.08%): digit-exact lines not fewer than stock minus 1, CER not above stock + 0.2 points.

If 1 is met but any of 2 to 5 fails, the model is not used. If 1 is missed, the answer is "not worth paying for more" with the numbers.

## Stop rule

Stop the run (and say so in the report) when any of these happens:

* the loss is NaN or infinite, or more than 3 times the lowest 50-step average;
* validation English CER is above 1.5 times the stock model's at two evaluations in a row, or real-validation CER is above the stock model's at two evaluations in a row after step 1,000;
* seconds per step is more than twice the short run's;
* the sum of session times reaches 4.95 CU (cap 5.0);
* the session cannot be stopped or confirmed gone (then stop everything else and report).

After each part the session is stopped with `colab stop -s indra-ft` and the absence of the session confirmed with `colab sessions`.
