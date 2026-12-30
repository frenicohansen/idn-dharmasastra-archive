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

On justified scans Indra 1.3.1 cuts a printed line into fragments at wide gaps, and its learned order model sometimes emits a right-hand fragment after the next printed line ("yang mengatur perseroan terbatas. mengenai"). Words and boxes are right. `ocr/structure/reading_order.py` puts a fragment back from the stored boxes when the strip between the fragments is spanned by a neighbouring row and no row shows it as a column gutter. It moves existing text only, and leaves a page alone when a moved line is not found once in the markdown and the blocks. Tables keep their order.

`set_view` applies it when it builds the page view, and `build-dataset` rebuilds every view from `candidates`, so stored records need no new OCR and `candidates` keeps Indra's order. On 160 stored files (2,003 pages) the rebuild reproduced the stored views, outlines and table links exactly with the repair off.

Check: 330 random justified Tier 1 PP and UU pages were rendered at 300 DPI, read with Indra tiny and compared with the native text, split by regulation. The tuning half had 8 pages improved, 0 worse (sequence error 2.07% to 1.98%). A fresh held-out half had 7 improved, 0 worse and 103 unchanged (4.45% to 4.28%). A first draw of that half found one worse page, a typewriter scan where a fragment jumped a line above it. That led to the rule that a fragment only moves past lines printed below it. Stored scans: 14.8% of auto-accepted Indra prose pages change (PP 16.6%, UU/Perppu 13.0%, Perda 4.7%). Of 15 random changed stored pages checked against the scan, none moved text wrongly. Gaps that no neighbouring row spans stay unfixed, for example PP 13/2019 page 12.

## Old spelling in `search_text`

For laws before 1973, `export.historical_spelling` adds the modern form of a word (`djakarta` to `jakarta`, `jang` to `yang`) by one digraph table. That is a spelling rule, so two learned replacements were tried on 18 pre-1973 files that use old spelling (at least 8 `jang`; 19,807 tokens, 856 word types the modern vocabulary lacks, taken from 300 files after 1990):

| Method | Tokens rescued | Word types |
| --- | ---: | ---: |
| Digraph table (present) | 772 (28.5%) | 146 |
| Letter swaps learned from aligned pairs of old and modern words | 344 (12.7%) | 66 |
| Nearest modern word by character trigrams | 1,170 (43.2%) | 394 |

The trigram index finds more words but the words are often wrong (`jangan` to `tunjangan`, `kampungnya` to `kampung`, `pemil` to `pemilu`). Where it and the table both answered, they chose the same word for 76 of 94 types. A trigram index cannot bridge `j` and `y`, which is the main change. The learned swaps found only `j` to `y` above the noise floor, so they equal a subset of the table. Neither alternative is as good, so the table stays. The original spelling stays in `search_text` as well, so a wrong modern form costs only noise: the table rewrites 81 of the 2,035 test types that were already modern (`jatim`, `jika`), and the original still matches.

## Removed rules router

The retired lexicon router used 3,752 words and was removed because no word list covers all cases. On the 12 pages used to tune its thresholds, its precision, recall and true positives per flag were 100%, 25% and 2/2 for Poppler, 80%, 66.67% and 4/5 for Indra default, and 71.43%, 100% and 5/7 for Indra tiny. `scripts/full_page_benchmark.py` routes Indra readings with the packaged OCR router and Poppler text with the native router.

## Native text-layer router

Tier 1 decides whether a Poppler text layer can be trusted with `ocr/judge/native.py`, not with word rules. It scores the `pdftotext -layout` text with a character language model fitted on Indra readings (`ocr/data/native_lm.json`), character classes, token length statistics, the layout of the lines, the raster coverage and a join score. The join score is how many bits the language model saves by reading two neighbouring pieces as one word, which finds words a font's spacing has split (`Maj elis`). The features hold no word list, spelling rule or word pattern. A gradient-boosted tree model (`ocr/data/native_router_model.json`) runs in pure Python on top, with the same JSON format as the OCR router. The raster rule (coverage below 0.72) is unchanged and runs first.

Labels come from the page itself. 3,783 pages with a text layer were rendered at 300 DPI, read with Indra tiny and compared with the layer. A layer is good when the character error rate is at most 12% and the token F1 at least 0.85, and bad when the token F1 is below 0.70 while Indra's own reading looks like text. Same words in another order is left unlabelled, because Indra's order model is the likelier one to be wrong there. The old check's decision is never a label. Pages were drawn across `uu`, `pp`, `perda`, `perpres`, `perppu`, ministry and agency types and decades from 1940, with the pages the old check rejected (up to four per regulation) and 300 pages the language model finds suspect added. The split is by regulation (a hash of `bpk_id`). The tuning half fixed the language model (fitted without the pages it scores), the model and the threshold. The held-out half was scored once.

| Held-out, pages below the raster limit (1,636, of which 1,419 labelled) | Accepted bad layers (of 87) | Good layers sent to OCR (of 1,332) |
| --- | ---: | ---: |
| Lexicon rules (`assess_page`) | 2 (0.6% to 8.0%) | 755 (54.0% to 59.3%) |
| Native router | 2 (0.6% to 8.0%) | 23 (1.2% to 2.6%) |

Intervals are 95% Wilson. The sample keeps every page the old check rejected, so the 57% is not the rate on the archive. Weighting the sample back to the converted records gives 4.4% of good pages sent to OCR by the old check and 0.3% by the router. Pages that fail the raster rule never reach this decision: on those 312 held-out pages the counts were 2 of 15 and 14 of 187 for the rules and 2 of 15 and 4 of 187 for the router. 75 of the 87 bad layers are one failure, words split by font spacing, with the right letters. The other 12 are mixed: layers with no body text, printed letter-spacing that Indra normalised (a label error), watermark fragments and others not all read by eye.

Limits:

- A layer that holds only the header and footer while the body is an image or outlines is the blind spot of both checks. Of 7 such held-out pages that were read by eye, the router accepted 4 and the rules accepted all 7, and the router caught 3 only through a raster coverage of 0.68 to 0.69. The 2 bad accepted pages in the table are one of these and one page with a `t` split off many words (`Pemerint ahan`), which scored just under the threshold.
- Wrong encodings, hidden OCR layers and scrambled order are rare in the sample (a Cyrillic treaty with a custom encoding, a hidden OCR layer full of symbols), so the table says little about them. No feature compares reading modes, so a layer in the wrong order but with the right words passes.
- It sends English text, financial tables and spaced-out names to OCR. Those are most of the 23 good layers it rejected.
- 2 bad accepted pages against 2 is an equal count with wide intervals, not proof of equal recall.

Refit it from samples (one page per row with `file_id`, `bpk_id`, `year`, `page`, `raster_axis_coverage`, `native_text` and the stored Indra reading under `indra`, plus `weight` and `stratum` for the weighted estimate), then score the held-out half once:

```bash
uv run --with scikit-learn python scripts/distill_native.py train --samples samples.jsonl.gz \
  --out-lm native_lm.json --out-model native_router_model.json --max-accepted-bad N
uv run python scripts/distill_native.py evaluate --samples samples.jsonl.gz \
  --lm native_lm.json --model native_router_model.json --errors errors.jsonl
```

`train` accepts as much as it can while missing no more than `--max-accepted-bad` bad layers on the tuning half, using out-of-fold scores. Keep the samples under `/tmp/dharmasastra-triage/`. The 12-page evaluation pages are excluded by `file_id` and `bpk_id`.

## Cross-check guard

`ocr/judge/vlm_guard.py` compares a VLM page with the Indra tiny reading and returns `agree`, `needs_review` or `reject_fallback_to_ocr` with the evidence. It never edits either text. Score stored pairs with `evaluate-ocr --pilot`.

On these pages LightOnOCR gave 6 `agree`, 5 `needs_review` and 1 reject (Kampar). PaddleOCR-VL gave 9, 2 and 1 (the Temanggung loop).

- Caught: the Kampar note, the Bantaeng month, the detached Temanggung labels and the PaddleOCR-VL loop. No clean page was rejected.
- False alarms: 2 of 8 clean LightOnOCR pages went to review for added image markup or a spurious Magelang year `1960`. The crest image marker no longer counts unless image markers fill a quarter of the page.
- Missed: lost table associations, wrong regulation numbers and other PaddleOCR-VL errors, because the guard compares neither table structure nor numbers.

English commentary is found with the packaged character models (`ocr/data/char_lm.json`), not with phrases. A line of at least 5 words and 20 Latin letters counts when the English model beats the Indonesian one by 3 or more bits per character and the CPU reading does not print its words. A treaty text printed in English is therefore not flagged, and neither are Cyrillic lines. On the 95 pilot pages and 184 stored pages that hold both a LightOnOCR and an Indra reading, the old phrase and stop-word lists and the models flag the same 9 pages and every decision is unchanged. The 9 score 4.7 bits or more and the lines of all other pages score below 2. Without the 5-word minimum, capitalised names of people (`R. SOEPENO SOERJODIPRODJO`) score above 4 and flip 4 pages.

The guard names no month and no currency. A date is a day, one word and a year, and the word must be the same or one letter apart in both readings. An amount is a number in thousands groups. A smaller number counts when only its digits change between the same words (`Rp. 100` against `Rp. 900`). On 912 stored pairs of readings, `agree` went from 637 pages to 628, and every graded pilot page kept its status. The cost is 4 pages where Indra misread `Tahun` in `Nomor 4 Tahun 1978`, which has the shape of a date.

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

## Second reader for numbers

`ocr/read/second_reader.py` reads the lines of a Tier 2 page that hold a number with PP-OCRv5 mobile Latin (ONNX Runtime, 8 MB model, SHA-256 pinned in the module, file kept outside the repository). The PDF pass calls `second_reading(reader, gray, lines)` with the 300 DPI gray render and the stored Indra lines and keeps the result as `page["second_reading"]`. It never touches `text`, `candidates` or `search_text`.

- A line is sent when it holds a digit run or a numeral (only `IVXLCDM` letters, at a line start, a line end or beside `/` or `-`). That is 29% of the lines and about 12 lines a page.
- Two readings agree when they hold the same numbers. Spaces around a `/` between digits are ignored, and `O`, `l`, `I`, `S`, `B` inside a word that already holds a digit count as digits (`2O23` is `2023`).
- `build-dataset` records `two_readers_disagree_on_a_number` for each disagreement. It attaches the box of the Indra line and its character range when the line can be placed in the published text. Both readings and the line index are in `second_reading.disagreements`. The published text keeps the chosen Indra reading.
- In the earlier line audit, PP was right 11 times, Indra 8 times and neither once. A disagreement adds evidence and leaves the transcription as read.
- Measured on 551 fresh lines from 170 regulations: Indra gets 2.1% of the sent lines wrong (6.2% in Perda before 1999, 0% in UU and Perpres), the second reader catches 9 of 11, and 1.5% of the sent lines are false alarms. The 95% intervals by regulation are wide (error rate 0.9–3.4%, catch rate 55–100%, false alarms 0.4–2.8%), and the selected lines of Perda before 1999 hold most of the errors. Keep the 12 pages of `docs/examples/unseen-full-page-eval.json` out of any measurement of it.
- Batching, int8 and cutting the crop around the digits change the readings, so they are not used. Threads change only the speed.

## Coloured ink over black print

Stamps and signatures are mostly blue or purple, the law is black. `ocr/read/colour_ink.py` finds coloured ink on a 300 DPI scan and `records-pass` reads such a page once more with the ink faded; the result is `candidates["indra_tiny_faded"]`, beside the raw `indra_tiny` reading, which is never changed.

- **Detection.** A 1/8 stride test (30 ms) rejects 73% of scanned pages. The rest are white-balanced per tile at about 100 DPI (tinted paper), yellow and golden hues are dropped (aged paper, coats of arms), and connected components below 16 pixels, thin streaks and solid map fills are dropped. A raw Indra line is `touched` when it holds at least 12 coloured pixels that overlap neutral dark print. Blue footer URLs and plain rubber-stamp blocks have no black print under them and are not read again.
- **Fading.** Only pixels inside the dilated coloured regions change (saturation 28 to 58 blended, brightness ramp 135 to 180 towards paper white); every other pixel is the gray render bit for bit. Fading the whole page (`max(R,G,B)`) lightens black print by up to 24 of 255 levels and misread clean words, and a hard brightness cut punched holes in black letters, so neither is used. A page above 60 megapixels at 300 DPI is not checked.
- **Which text is published** (`judge/faded.py`, from stored evidence only). Only touched lines, matched one to one by box (IoU 0.50), can take the faded line. Both must pass: no new non-ASCII, no lost letters or digits, no merged `lowerUPPER` word, and a confidence margin of 0.04 for same-length ASCII swaps. A digit that differs is never dropped; the faded digits are taken only when the first line's confidence is below 0.95 and the second reader (PP-OCRv5, on the unfaded image) prints the same numbers, and the line keeps the doubt `faded_reader_disputes_digits` with its place. Every changed word is in `changed_words`.
- **The second reader stays on the unfaded image.** On 359 numeric lines of 28 touched development pages it lost digit runs on 6 to 7 lines when it read the faded image, including handwritten dates in blue ink, and found no digit that the unfaded image missed.
- **Measured.** 100 fresh coloured pages (60 regional, 40 ministry, 86 laws, at most 2 a law), judged against the 300 DPI image: the first rule fixed 94 words and damaged 7 (13.4 to 1, below the bar); the stricter rule that is shipped fixed 80 and damaged 2 (40 to 1), changed no digit, lost no line and made no page worse. 9.3% of regional and 8.3% of ministry scanned pages (sample of 89 laws) have coloured ink over text; national scans had none in 159 pages. A page that has it costs 1.8 s more, a page without it 30 to 240 ms. The faded reading mostly rescues names and titles under stamps in copy-certification blocks; handwritten numbers still come from the first reading.

## Locations of page doubts

`doubts` is a list of objects with a reason, a half-open character range in the regulation's text, and a box when available. `ink_outside_the_text` uses dense cells in the stored ink grid below the letterhead. It marks printed lines that intersect or lie beside those cells. Residual ink that might cover a wholly unread line carries its box. A dense cell crossed by a long border outside the printed lines is cleared. Whole-page checks like `reader_check` have null offsets. Each search chunk takes the lowest quality label of the pages it covers.
- Model: `latin_PP-OCRv5_mobile_rec` from [PaddlePaddle on Hugging Face](https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec) (Apache-2.0 in the page metadata, checked 2026-12-28), exported to ONNX with Paddle2ONNX; the 8 MB file has SHA-256 `7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498`, the hash pinned in `second_reader.MODEL_SHA256`. Keep it out of the repository and out of Git: put it at `<scan>/models/latin_PP-OCRv5_mobile_rec.onnx` or pass `--second-model`. If you share the converted file, ship Apache-2.0's licence text and say that it was converted. The character list in `ocr/data/pp_latin_chars.json` comes from the same checkpoint's `inference.yml`.

## Guided reading

`ocr/read/indra_worker.py` can read a page a second time with a small law-letter model (`indra_id_law_lm.npz`, a digit-neutral 5-gram character model plus corpus word counts from 1,140 clean Tier 1 laws; SHA-256 `76451ea32a30454c1606e228d5e1151efd3d5b1ee12b89be2eabbdef5b5c2931`, kept outside the repository, passed with `--lm-model` and `--lm-sha256` to `tiered local` and `records-pass`). The worker proposes word edits from the CTC logits of the greedy reading; `ocr/read/guided_reading.py` filters them and stores the result as `candidates["indra_tiny_lm"]`, one entry per changed word. `candidates["indra_tiny"]` and `text` are not touched.

- **Guards, per edit.** Digits never change; a Roman numeral, a word under 3 letters of alphabet, line-end hyphens and different leading or trailing punctuation are left alone; edit distance at most `min(2, max(1, len//4))`; the old word is unknown to the law corpus (`df == 0`) and the new one is common (`df >= 10`, capitals 20); the line must be Indonesian by its language fit; the changed characters must be visibly doubtful (`min_p < 0.80`, `max_p < 0.90`) and the new character needs CTC support of 0.02 (capitals 0.03). Words read surely (peak 0.92) elsewhere on the page, words in the file id and the BPK URL slug, and words the law itself prints correctly are protected (names stay as read).
- **Law words.** The words of an accepted Tier 1 text layer count at once. A word read by OCR counts as the law's own when it appears on 2 different lines at confidence 0.95 or more. The first rule (any word on a line with mean confidence 0.95) blocked 17 of 52 true fixes, because one misread word on a clear line protected itself. The new rule blocks 4 (`dawab`, `Fepublik` and `IMDONESIA` are misread the same way twice and look like names). That loss is accepted.
- **Language fit.** `text_bpc` is the bits per character of the confident words under the model, with the case kept. Lower-casing it does not help: Indonesian in capitals scores a median 1.48 bits cased and 2.54 lower-cased, English in capitals p05 1.34 against 2.12, English in normal case 8.2 either way. At a window limit of 3.5 bits and 50% known words, Indonesian passes 80% of its windows and English 3%. The real loss of 20 of 34 fixes was the page-level fit (limit 2.8): 21 of 64 Indonesian pages failed it, mostly poor scans at 2.9 to 4.9 bits with known words 0.7 or more. English pages are at 5.4 to 8.7 bits with known words 0.44 or less. Limits now: window 3.5, page 5.0 with 55% known words, tuned only on pages measured before.
- **Placement.** `lines`, `blocks` and `markdown` of the candidate are built from the edited lines (blocks are runs of lines, markdown joins their stripped text, a line-end `-` drops when it is joined to a lower-case start). An edit whose line cannot be found in all three is dropped everywhere.
- **Records pass.** `records-pass --lm-model PATH --lm-sha256 HEX` adds the guided reading to pages that the pass reads with Indra anyway and, as the `guided` job, to stored Indonesian pages that show their Indra reading (see the tiered pipeline), also on Colab (the model travels with the code and the unit command passes the digest).
- **Seen pages** (79 pages of two earlier tests): all 52 proposals made with the foreign check off were judged blind, 52 fixed and 0 damaged; the final build applies 33 of them on those pages (the old build 14).
- **Fresh test** (frozen code, 80 whole pages from 80 laws never used before: 50 queued Indonesian, 10 accepted Indonesian, 10 English, 10 mixed; every changed word of both builds judged against the 300 DPI scan with the readings in random order and the judgments hashed before unblinding): the new build changed 145 words, 140 fixed, 1 damaged, 4 neutral; the old build 53, 52 fixed, 1 damaged. The damaged word is `sedjunlah` to `sejumlah` in a 1950s law (the scan prints `sedjumlah`, so the edit modernises a spelling). No number, negation, foreign word or name was damaged. Fixed words per page: new 1.75, old 0.65.

## Turned pages

Indra turns sideways and upside-down pages by itself before it reads (`Page.rotation`) and straightens tilts up to 10 degrees (`Page.skew`). The GPU bundle holds the page as `pdftoppm` renders it, so LightOnOCR would get a turned page sideways. `ocr/read/orientation.py` and `indra_worker.read_page` handle it (see [tiered pipeline](tiered-pipeline.md)). Measured on real 300 DPI renders of 309 pages (34 regulations) and on 240 random pages at 1540 px:

- **Boxes against the engine.** A reading made before orientations were kept has its quarter turn derived from the render and the line boxes (the ink inside the boxes in each of the four frames). On 40 real pages turned by 90 or 270 degrees (24 and 16) the derived turn equals the engine's report 40 of 40 times, with margins from 1.38 to 5.17. On 96 pages turned by 180 degrees that the engine turned, it agrees 96 of 96 (margins from 1.45). Among the 308 upright pages it names a wrong quarter turn once (a page with show-through, margin 1.43), and on the 240 random pages twice besides the real ones (margins 1.59 and 3.94). So the boxes only point at a turn: Indra reads the render again to confirm it, and only its own report is stored.
- **The GPU turn.** Of the 240 random pages the rule turns the three sideways budget tables (048, 017, 082) and leaves `imgs/171.png` alone, an upright page of vertical Japanese that Indra turns by 90 degrees (read as Latin noise, mean confidence 0.58). Of the 309 real renders it turns one page, `perda-kab-semarang_4_1996_p13`, which is upside down in the PDF, and all 40 quarter-turned and all 96 half-turned test pages; 9 landscape pages with Chinese or Japanese text (`uu_22_2023_3`, 7 to 15) are not turned.
- **Upside-down pages Indra misses.** Indra missed 3 of 99 real pages turned by 180 degrees (at a confidence under 0.82; a 100th page was upright after the turn, because it is upside down in its PDF) and 68 of 240 random ones (28%, many of them poor scans). Read again with the half turn given, the right ones come out at confidence 0.88 to 0.99 and the same text as the upright page (66 of 68 random pages, 3 of 3 real ones). The check takes the second reading only if it is 0.05 more confident, at least 80% Latin script with 30 letters and confidence 0.7. It left all 308 real and 236 random upright pages unchanged, and an upright Arabic page and an upright Chinese page that Indra reads as noise (page confidence 0.57 and 0.54) kept their reading: the half-turned reading of both scored higher and a first version of the check without the script test would have taken it. It costs a second reading for every page under 0.92 confidence, 10% of the random pages and none of the 309 real ones (all picked from accepted Tier 2 readings, confidence 0.97 and up).
- **Very low confidence pages.** Of 143 pages (9 of the 152 could not be fetched) with stored confidence under 0.7, from the 3 worst pages of each regulation, Indra turned 16 itself (11 by 90, 3 by 270, 2 by 180) and 4 were upside down and missed. The check reads 3 of those 4 right; the fourth (`perda-kab-kebumen_7_2000` page 32, faint typewriter text) stays, because its half-turned reading is not text. The other pages are poor scans, not turned ones. `pp_8_1977_2` page 12 is upside down and read at 0.68; the check reads it at 0.88. The other 35 pages of that file do not change.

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

## Score stored readings

`evaluate-ocr` scores readings that are already stored, so it needs no OCR and no GPU, and one call compares any change with the last run. Its references are small public regulation text in `docs/examples/ocr-eval/`: the whole-table references of two samples (`tables2.txt`, 12 tables, and `tables3.txt`, 8), the 288 checked lines, and the pilot's grades. The readings are scratch output and come from paths. Rows of the 12 held-out documents are dropped by `file_id` and `bpk_id`, and the report counts what it dropped.

```bash
w=../dharmasastra-out/.work
uv run evaluate-ocr --tables2 $w/tables2/predictions --tables3 $w/tables3 \
  --lines $w/training/eval/baseline.json --pilot $w/gpu-pilot/tier/guard-set.json \
  --baseline docs/examples/ocr-eval/expected.json
```

Each part runs only when its readings are given. `--json` prints the full report, `--baseline` prints only the figures that moved since an earlier `--json` report, and `expected.json` holds the figures of the merged code.

- **Tables:** exact non-empty cells, values in a printed numeric slot that differ (and how many changed their digits), cells where both sides hold digits that differ, and missing and invented tokens, for the current, split and combined readings. An arm with no table falls back to the current reading. It also counts the cells the split and combined rules accept and how many of those are wrong.
- **Lines:** CER, exact numbers, dates and article references, and lines whose digit runs differ, per engine and subset.
- **Pilot:** `vlm_guard` runs on the stored GPU and CPU text of each page, so a guard change shows here. Decisions are counted by the grade a person gave the page.

It reproduces the figures of the reports it was built from: tables2 (122, 223 of 396 exact cells, 96 and 74 wrong values, 72 of 235 cells accepted with 1 wrong), tables3 (107, 241 and 250 of 324, 44, 20 and 20 digit errors, 126 of 265 cells accepted with none wrong), the line evaluation (3.77% CER, 161 of 172 numbers, 7 of 7 dates for Indra) and the guard table above. The pilot's first report counted 1 `agree` and 16 `needs_review` on the 17 grade A pages because it ran the guard before the crest-marker and repetition changes. The same stored text now gives 12 and 5, and 85 `agree`, 8 `needs_review` and 2 rejects on all 95 pages, the figures of the [guard section](#on-95-pages-from-the-vllm-run).

## Distill an ML router

Use finished conversion records to fit the character language model and sample scanned pages. Set `records` to a conversion output directory or its `regulations` subdirectory. Repeat `--records-dir` to combine outputs. Keep the model and bundle under `/tmp/dharmasastra-triage/`.

```bash
work=/tmp/dharmasastra-triage/distill
uv run python scripts/distill_router.py fit-lm --records-dir "$records" --out "$work/lm.json"
uv run python scripts/distill_router.py sample --records-dir "$records" --out-dir "$work" --pages 250
```

`fit-lm` tells English pages from Indonesian ones with seed models (`--seed-lm`, default the packaged `ocr/data/char_lm.json`), not with a word list. A page counts as English when it has at least 100 letters, at most 5% digits among letters and digits, and the English model saves 4 bits per character over the Indonesian one. On 63,182 stored Tier 1 pages the old word list marked 25 English. The seed models marked 19: 11 of the same pages and 8 more, all English, French or Japanese (annexes of a trade agreement, a customs convention). They left out 4 Indonesian pages that carry an English title (margin 1 bit or less), and 10 English contents pages whose page numbers push digits over 5% (a stricter test costs recall, a looser one admits name tables). Without the digit cap the models admit tables of capitalised names. The seed was fitted from the word-list split, so the split is as good as the shipped models; the packaged `char_lm.json` is unchanged and the router model was not retrained.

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
