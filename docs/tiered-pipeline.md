# Tiered conversion and export

`tiered-laws` converts mapped regulations into one JSON record each. `build-dataset` finds the structure of each law and publishes it. `export-laws` cuts the published regulations into search/RAG chunks and `search-laws` indexes those chunks for ranked search. All output is machine transcription. `auto_accepted` means no automatic check objected, not that anyone verified the text.

## Tiers

| Tier | Pages | Engine | Result |
| --- | --- | --- | --- |
| 1 | No raster covers 72% of a page axis pair, and the Poppler text passes the [native router](ocr-accuracy.md#native-text-layer-router) | Poppler | `auto_accepted`; Indra never runs |
| 2 | Scanned or suspect pages accepted by the OCR router | Indra 1.3.1 tiny on 300 DPI renders of those pages only | `auto_accepted` |
| 3 | Pages the router rejects | queued, then LightOnOCR-2-1B | cross-checked by [`vlm_guard`](ocr-accuracy.md#cross-check-guard) |

Each page keeps every raw reading under `candidates`. `selected_engine` names the reading that `markdown` and `blocks` were built from. Views are rebuilt from the candidates at export, so a fix to how a view is built reaches old records without new OCR. A VLM reading never overwrites the OCR one. Records use `schema_version: 2`.
The guard decides the page. `agree` selects LightOnOCR and auto-accepts. A page cut by the runner's loop stop is always rejected. `needs_review` selects LightOnOCR and marks the page for review. `reject_fallback_to_ocr` keeps Indra tiny and marks the page for review.

## Code layout

The code under `src/idn_dharmasastra_archive/ocr/` is one stage per folder, in the order a page goes through them. A stage imports only `record`, `sources` and the stages before it (`tests/test_repo_invariants.py` checks this), and nothing imports `run`. `judge` and `structure` never import each other.

| Stage | Modules | Does |
| --- | --- | --- |
| `record` | `record.py` | the record format, engine names, paths, reading and writing records |
| `sources` | `sources.py` | finds and fetches the original files |
| `read` | `poppler`, `indra`, `indra_worker`, `second_reader`, `guided_reading`, `mixed_reader`, `colour_ink`, `ruled_tables`, `table_cells`, `orientation`, `page_facts`, `office`, `office_odf` | one engine reads one page and stores its raw reading under `candidates` |
| `judge` | `native`, `ocr_router`, `vlm_guard`, `file_owner`, `page`, `language`, `mixed`, `faded` | decides whether a reading is accepted, doubtful or must be read again |
| `structure` | `geometry`, `lines`, `furniture`, `headings`, `paragraphs`, `opening`, `tree`, `view`, `tables`, `reading_order` | builds text, structure, tables and views from the candidates. `headings` finds and recovers headings |
| `convert` | `convert/__init__.py`, `readings`, `pass_jobs` | turns one PDF into one record: the loop of read, judge, read again, and `apply_outcome` for pages read later |
| `evaluate` | `evaluate.py` | scores readings against stored ones (`evaluate-ocr`) |
| `publish` | `export`, `search`, `dataset` | the open dataset (`build-dataset`), chunks cut from it (`export-laws`), the search index (`search-laws`) |
| `run` | `tiered`, `state`, `records_pass`, `archive_run`, `colab_run` | the commands, the ledger, scheduling, the whole-archive run and the Colab lanes |

`convert/readings.py` owns the ordered reading functions for a page visit. The current render, reading, and turn pass between these functions; facts may replace the reading, and the script gate precedes the second and faded readings. GPU rendering stays outside that loop because it runs even after a reading failure. `convert/pass_jobs.py` owns process-local engines and outcome transport. Planning and record application stay in `convert/__init__.py`, where they can use the judges and the complete file.

`ocr/data/` holds the packaged models. `read/indra_worker.py` runs inside `uv run --with indra-ocr`, so it imports only the standard library and `indra_ocr`.

## Commands

Keep outputs outside the repository, for example under `/tmp/dharmasastra-triage/`.

```bash
uv run tiered-laws local --mapping-list mappings.txt --local-dir originals --fetch --resume \
  --out /tmp/run --export-tier3-bundle /tmp/bundle.zip --max-tier3-bundle-pages 25
```

This writes `regulations/<bpk_id>.json` and `tier3_queue.json`. The bundle takes rejected pages first (`escalate_hard_page` before `retry_contrast`), in turn across regulations. `--resume` reuses unchanged files with no errors, including merged VLM pages. Office files previously marked `unsupported` are retried. A nonzero exit means some file or page is missing, unsupported or failed.

DOC, DOCX, RTF, XLS and XLSX use LibreOffice Writer and Calc via `libreoffice`, `bwrap` (with user namespaces) and `prlimit` on Linux. Flat ODF preserves paragraphs, automatic list labels, cell positions and the placed dimensions of pictures. Conversion runs offline with macros and link updates disabled, a 90-second timeout and input and expansion limits. The Office judge flags pictures that may contain unread text, unresolved numbering, omitted linked content and converter fallback. Each original counts as one Tier 1 reading with `page_count: null`. Search citations use the original URL and `page: null`. When LibreOffice fails on a DOC, DOCX or RTF file (a timeout, exit 137 or an unreadable file), OnlyOffice's `x2t` reads it in the same sandbox with the same limits and the page keeps its text under `candidates.onlyoffice_x2t`. `selected_engine` names that engine and `quality.fallback_from` and `quality.fallback_reason` say why. Spreadsheets use LibreOffice because `x2t` writes raw cell values (`203425472.19999999`) where the sheet shows a formatted amount. The converter is `x2t` on `PATH` or `/opt/onlyoffice/desktopeditors/converter/x2t`. A file that neither converter reads stays `failed`.

Indra pages are routed by the packaged [distilled model](ocr-accuracy.md#distill-an-ml-router) and Poppler text by the native router.

Run `uv run tiered-laws reroute /tmp/run` to score saved candidates without re-running Indra. Use `--dry-run` to preview changes and `--json` for machine-readable counts. Rerouting preserves merged VLM and failed pages and rebuilds the Tier 3 queue. `needs_ocr_pages` counts pages whose saved Poppler text now fails and which lack an Indra reading. Run reroute after the local conversion finishes. Use reroute to apply a router change to records reused by `local --resume`.

### State ledger

`state.sqlite` in the output directory mirrors the records: one row per regulation and one per Tier 3 page, queued or merged. `--resume`, `tier3_queue.json` and `merge-vlm` read it instead of parsing every record, and `merge-vlm` opens only the records that hold the merged pages. The first run on an existing directory builds it from `regulations/*.json`. The records stay the source of truth, so deleting the ledger loses nothing. A crash between a record write and its ledger row is repaired by the next `--resume` or `merge-vlm`. A record deleted by hand is converted again on `--resume`, but its old ledger rows stay until the ledger is rebuilt.

```bash
uv run tiered-laws status /tmp/run [--json]
uv run tiered-laws local ... --export-tier3-bundle /tmp/bundle.zip --jenis perda --max-year 2000
```

`status` prints regulations by status, pages by tier, engines, guard verdicts and the queue by route and base jenis. `--jenis` (repeatable) and `--max-year` slice the bundle only, and `tier3_queue.json` stays whole. `--jenis perda` takes `perda-kab-*` and `perda-prov-*`, not `perda-istimewa`.

`--workers N` converts N regulations at once (default 2 on 4 or more cores, else 1). Each worker owns one warm Indra tiny process with `--cores` threads (default 2). Page reads, Poppler calls, `--fetch` downloads and bundle renders all run N wide. If a warm worker cannot start or dies, its pages go through one cold `indra-ocr` process, which returns the same readings. A custom `--indra` executable always takes the cold path. Indra turns sideways and tilted pages itself. A page it reads at rotation 0 with a mean line confidence under 0.92 is read once more with the half turn given (`indra_worker.read_page`), and the second reading replaces the first only if it is at least 0.05 more confident and is clear Latin script (at least 80% Latin letters, 30 of them, confidence 0.7): Indra misses some upside-down pages and reads them as noise. A page that passes the first test keeps its reading and costs one pass.

Read the bundle on a Colab T4 with vLLM. Use your own session name and stop only that session.

```bash
colab new --gpu T4 -s ocr-pilot-t3
colab upload /tmp/bundle.zip /content/tier3_bundle.zip -s ocr-pilot-t3
colab upload scripts/colab_tier3_runner.py /content/colab_tier3_runner.py -s ocr-pilot-t3
colab exec -s ocr-pilot-t3 --timeout 900 -f scripts/colab_tier3_runner.py   # repeat until it prints DONE
colab download /content/tier3_vlm_predictions.zip /tmp/predictions.zip -s ocr-pilot-t3
colab stop -s ocr-pilot-t3
```

The first `exec` starts the reader as a detached process and waits up to 14 minutes. Run the same command again while it prints `PENDING`; each call only waits and reports, so a dropped client does not stop the work. The runner installs `vllm==0.36.0`, pins the LightOnOCR-2-1B checkpoint, uses float32 (float16 decodes every token to `!` on a T4), a 1540 px longest side, greedy decoding, 4096 tokens and no repetition penalty (it would change legal text). vLLM batches the pages of a chunk itself. It reads 20 pages per chunk and checkpoints after each one, and a rerun skips finished pages. A rerun never mixes dtypes. To try bfloat16 on an L4, write `bfloat16` into `/content/tier3_dtype` before the first call; that is not measured, and an L4 was never granted in 10 probes. Always pass `--timeout 900`: the 30 second default is too short for the install and the weight download. Do not wrap `colab exec` in a shorter shell timeout: it stops the client, not the work.

On a T4 this measured 13.5 s per page after a start-up of about 4.8 minutes (install 42 s, model load 189 s, image preparation 43 s), against 45.6 s per page for transformers at batch size 1. That is about 50 compute units per 10,000 pages at 1.32 CU/h, against 167. The text matched the transformers reading on 32 of 35 pages and the table cells were identical (325 of 396). See [OCR accuracy](ocr-accuracy.md#lightonocr-on-vllm).

A looping read is cut. A page that did not end on its own (token cap, or vLLM's repeat stop) is checked for one unit repeated 8 times with digits ignored, outside tables, and cut 40 tokens after the first copy completes. `vlm_timing.json` records it as `loop_stopped` beside `token_cap_reached`, and `merge-vlm --timing` passes it to the guard, which rejects the page. A page vLLM cut that this check does not confirm is read again without the stop. A page that ended on its own is never cut, so a column of identical lines is safe.

```bash
unzip /tmp/predictions.zip -d /tmp/predictions
uv run tiered-laws merge-vlm /tmp/run --predictions /tmp/predictions/vlm_predictions.json --timing /tmp/predictions/vlm_timing.json
uv run build-dataset /tmp/dataset /tmp/run
uv run export-laws /tmp/dataset --out /tmp/export
```

## Whole-archive run

`uv run python -m idn_dharmasastra_archive.ocr.run.archive_run` converts every mapped regulation that no `../dharmasastra-out/**/state.sqlite` records (hidden directories skipped, `incomplete` counts as recorded), except the held-out evaluation pages. The ledgers of the old historical Perda backlog (`perda-historical/`) count as recorded. Jenis run national first, then ministry and agency types, then regional (`perda`, `qanun`, `pergub`, `perbup`), newest year first. The regional jenis belong to the Colab driver below, so this command skips them unless started with `--regional`. Output goes to `../dharmasastra-out/archive/<jenis>/batch-NNN`. Each batch's `mappings.txt` is saved when the batch is planned and never re-planned, so a restart resumes from the saved records. Originals are downloaded per shard to `/tmp/dharmasastra-triage/archive-runner/` and removed after it. A source that cannot be fetched leaves no record and is retried up to 3 times (`runner.sqlite`); if archive.org itself is unreachable the run waits, then exits 75 without charging anyone. One writer holds `.writer.lock`; SIGTERM saves state and exits.

The run only writes records. A finished batch gets a `complete` file that lists the regulations it lacks. `build-dataset`, `export-laws` and `search-laws build` run once over all batches. Records stay plain JSON because the output filesystem compresses them (btrfs `zstd:1`, estimated 8.9 times on 600 records, and about 10 times on a 200 MiB slice of the PP index). On a filesystem without compression, 1.83 million pages would need about 70 GB. The run stops below 5 GB free on the output filesystem.

`--status` prints progress for all of `dharmasastra-out`. `--limit N` stops after N regulations.

### Colab lanes

`uv run python -m idn_dharmasastra_archive.ocr.run.colab_run --lanes N` converts the regional jenis on Colab high-RAM CPU sessions named `ocr-archive-<n>` while `archive_run` does the rest. Each lane takes a batch planned by `archive_run`, sends units of up to 48 regulations with their mapping files, downloads the originals on the session and returns the records. The driver verifies them (archive members must be plain `regulations/<id>.json` files for requested regulations whose inputs match the mapping) and installs them under `../dharmasastra-out/archive/<jenis>/batch-NNN` one atomic rename each. A lost session costs one unit: the lane opens a new session with backoff and retries a smaller unit, and a unit that keeps killing sessions is charged to its regulations. A source that cannot be fetched is charged exactly as in `archive_run` and leaves no record. Colab refused a third CPU session on 28 December, so extra lanes wait. The driver stops starting units below 170 compute units, stops only the sessions it named (also on SIGTERM) and holds `.colab.lock`, which `archive_run --regional` also needs. A high-RAM CPU session costs 0.26 compute units per hour. `--out`, `--batch-size` and `--batches` exist for smoke runs.

## One pass over finished records

`uv run records-pass` visits the PDF of every finished record once and does everything that needs the PDF again: it stores page facts for every page, reads pages Tier 1 should not have taken with Indra, adds ruled-table candidates, reads the numbers of Indra pages a second time, and renders the pages of a GPU page list. A PDF is fetched once for all of it, and a regulation whose pages all have facts and that needs nothing else fetches nothing. It plans from the records alone: `--plan` prints the work and fetches nothing.

```bash
nice -n 10 uv run records-pass --plan --gpu-pages queue-subset.json     # what is left, per output directory
nice -n 10 uv run records-pass --gpu-pages queue-subset.json            # here
nice -n 10 uv run records-pass --gpu-pages queue-subset.json --lanes 2  # on Colab CPU lanes
nice -n 10 uv run records-pass --no-second-reading                      # without the second reading of numbers
nice -n 10 uv run records-pass --table-models DIR                       # also read the automatic tables
```

`--gpu-pages` takes a JSON list of `file_id:pN` keys or queue entries such as `tier3_queue.json`. Per output directory it works through shards like `archive_run`: fetch and hash-check the PDFs that have work, read, delete the PDFs, write the records. `--scan` and `--work` name the directory of the output directories and the scratch directory. The page jobs:

- **Facts.** Every page without `pdf_facts_v1` gets them beside its readings, never inside `candidates` (field list in `ocr/read/page_facts.py`): `size`, a 12 x 16 `ink` grid of ink outside the text boxes with `ink_all`, `ink_out` and `ink_layer`, `rules` (ruling lines as `"x y w h"` at 100 DPI, an empty list meaning none found) and, for a page with a text layer, `words` (one string per printed line from `pdftotext -bbox-layout`). The file gets the Poppler version and the DPI. A page is rendered once: gray at 100 DPI from one `pdftoppm` call per chunk of 20 pages, or, on a page that Indra or the ruled reader needs, the 300 DPI render shrunk to 100 DPI.
- **Indra reading.** Pages `reroute_page` cannot take get an `indra_tiny` candidate and are routed with the furniture of their file. The new tier, `quality` and view replace the stale Tier 1 ones. The Poppler reading stays under `candidates`.
- **Image bodies.** A Tier 1 page with a text layer whose body is an image has a header or footer as its only text. `judge/page.image_body` flags it when at least 80% of its ink and 0.5% of its area lie outside the word boxes. The pass reads a flagged page with Indra in the visit that measured it, and `native_page` refuses a flagged page for good. The 80% sits between the most unread ink on any good page of the 27-regulation sample (65% of 513 Tier 1 pages, none flagged) and the least on the seven known cases (96%).
- **Ruled tables.** Only pages whose saved Indra reading has a Table block, and pages just read that get one. Every page the reader looked at gets `ruled_tables: {indra_tiny_ruled_v2: N}` and `0` means it looked and found no table, so "not run" and "none found" differ and a rerun does not fetch the page again.
- **Automatic tables.** `--table-models DIR` (the three files below; needs the second reader) gives a stored page that `table_cells.wants` selects, a scanned page (`selected_engine` is Indra, status not `failed`) whose saved Indra reading has a `Table` block with a box, the reading `candidates.indra_tiny_table_agree_v2`, and every page looked at gets `table_cells: {indra_tiny_table_agree_v2: N}` (`0`: looked, no table passed the rule), so "none found" differs from "not looked at" and a rerun lists nothing. A page Indra reads in the same pass gets its tables in the next pass. The page is rendered once for all jobs, turned upright as the ruled reader does, and the rule is `ocr/read/table_cells.py`: PP-DocLayoutV4 finds the table, the wired cell detector, SLANet_plus and the ruled lines each build a grid, no model writes a word (every cell takes the saved Indra lines), and the table is kept when the detector's grid equals one of the other two and three shape guards find nothing (a line inside the table that no cell takes, an empty cell that holds ink the second reader cannot read at 0.9, a box ruled only round the outside with unruled rows in it). The rule is frozen as `agree_v2`; another rule gets another engine name and is read anew. The candidate is read by `build-dataset` alone, which lists it as `automatic_tables` beside the text; no selection, router, guard, view, merge or evidence reads it (the page text and labels are the same with and without it; `tests/test_table_cells.py`). A failure to read a table costs nothing else on the page and leaves the page for the next pass. A page above 100 megapixels is skipped as "looked, none".
- **Second reading of numbers.** A page whose text is an Indra reading (`auto_accepted`, `needs_review` or queued for Tier 3, where it stays doubtful whatever the second reader says) and that has no `second_reading` by the pinned model gets one, beside the reading and never inside `candidates`: PP-OCRv5 mobile Latin (`ocr/read/second_reader.py`) reads only the lines that hold a digit run or a numeral, from the 300 DPI render the line boxes were made on, and the page gets `second_reading: {engine, model_sha256, lines: {<index into candidates.indra_tiny.lines>: {text, conf}}}`. A page the pass reads with Indra gets one in the same visit. The dataset makes a page `doubtful` with the reason `two_readers_disagree_on_a_number` when the numbers of a line differ, and keeps both readings in the page evidence (see [OCR accuracy](ocr-accuracy.md)). The model is not in the repository: `--second-model PATH` (default `<scan>/models/latin_PP-OCRv5_mobile_rec.onnx`) is checked against its SHA-256 before anything is planned, and a missing or other file stops the run with exit code 3 and changes nothing. `--lanes` copies the file into the session with the code, and the session checks it again. A second reading that fails leaves the other results of the page and is the only work left for the next attempt.
- **Guided reading.** `--lm-model PATH` with `--lm-sha256 HEX` (given together, checked before anything is planned) makes every page the pass reads with Indra also get `candidates.indra_tiny_lm`, the reading corrected with the pinned law-letter model (see [OCR accuracy](ocr-accuracy.md)). The same flag also gives a stored page the guided reading (the `guided` job, `--plan` prints its count as `N guided readings`): a page whose text is its Indra reading, with lines, labelled `id` by `judge.mixed.page_label`, with no `indra_tiny_lm` by this model, and that the mixed reader does not cover (one stock reading a page, never two). The pass reads the page with stock again; when the lines are what is stored, the page gets `candidates.indra_tiny_lm` if the worker proposes an edit and nothing if it does not, and the raw reading is never replaced. A page without an edit is noted in the ledger (`examined`, step `guided-<model sha256>`), so that the next plan does not list it again. When the lines are not the stored ones (the PDF was read partly here and partly on Colab, with other pixels), the page keeps its stored reading, gets no candidate, is noted (`unlike`) and is counted in the summary; neither this job nor the mixed job takes it again, and the regulation does not fail. `--lanes` copies the model into the session with the code and the unit command passes the digest.
- **Faded reading.** A page the pass reads with Indra, or a stored page it reads for a table, a second reading, a mixed or a guided reading, whose text is its Indra reading, is checked for coloured ink over black print (`ocr/read/colour_ink.py`, from the 300 DPI render the pass makes anyway). A clean page costs 30 ms: a test on a 1/8 stride. Only a page that passes it, and holds ink that is neither tinted paper, a yellow or golden emblem, a thin scanner streak, a colour fringe nor a map fill, gets the ink found at 100 DPI and its overlap with the raw Indra lines measured. When at least one line holds coloured ink over black print, the page is read once more with the ink faded (only pixels of the coloured regions change; everything else is the gray render bit for bit) and the reading is stored as `candidates.indra_tiny_faded` with `touched` (the raw lines the ink touches, with their measures) and `version`. The raw reading stays. A page of more than `colour_ink.MAX_PIXELS` (60 megapixels at 300 DPI: a map or poster) skips the step and keeps no colour copy of the render, so the step stays below 3 GB; a 490 megapixel page took 11 to 13 GB before. The second reader keeps reading the unfaded image (see [OCR accuracy](ocr-accuracy.md)).
- **Mixed reading.** `--mixed` (needs `--lm-model`, `--lm-sha256` and the second reader) reads a page of a law before 1986 a second time with `ocr/data/indra-mixed/rec.onnx` in place of Indra's recognizer (`ocr/read/mixed_reader.py` checks its SHA-256). The pages are the ones whose text is an Indra reading, whose raw lines the language model labels `id` (`judge/mixed.wants`), and that have no `indra_mixed` made with this recognizer and this language model, so stored pages are covered too. The page gets `candidates.indra_mixed`, a reading like `indra_tiny_lm` with its `edits` against the raw reading, `recognizer_sha256` and `disputed`; nothing else about the page changes. Both sides take the guided edits (the mixed side in its line texts only). `judge/mixed.combine` takes a mixed line only where stock has text, the mixed line is more confident and both have the same number of words; a word whose digits the mixed reader changes keeps stock's, unless the second reader prints the same ordered numbers on the line, and then the line takes the mixed words. Each such line is `disputed` and the page is `doubtful` (`mixed_reader_disputes_digits`). A line the raw reading cannot take (its words are not found in its markdown, or its hyphen at the end would change) keeps stock's reading. The pass reads the page again with stock first; when the stored lines are not what it reads now the page keeps its stored reading, gets no candidate, is noted as `unlike` and counted, as for the guided job. A page Indra reads in the same pass gets its mixed reading in the next; the pass ends with the number of pages that wait (`N pages that Indra read in this pass wait for their mixed reading: run the pass again`, printed only when N is above 0). A page that goes to the script reader, or whose published text is its own digital text or unread, gets no mixed reading and shows no Indra text. A session checks the mixed recognizer before it reads. The year limit is `judge/mixed.YEAR_BEFORE`: the rule passed on 50 pages of laws before 1973 and 30 of 1973 to 1985, and failed on 40 of 1986 to 1998 (tables).
- **Digital text and other alphabets.** A digital text layer the native router rejected becomes the page's text when an independent reading of the same page agrees with it (`judge/digital_text.py`). `--script-models DIR` (default `<scan>/models/script`, if it exists) also sends pages that do not look Latin through a script classifier and, by its answer, through a Cyrillic, Chinese, Korean, Arabic, Hindi, Japanese, Khmer or Georgian reader (`read/script_reader.py`). Its text is published as doubtful; below the reader's confidence floor the page is marked unread and only the PDF link stays. Needs `libtesseract` 5. `DIR` holds the 11 files of `script_reader.MODELS`, each checked by SHA-256. Download them from the `source` named there: `https://huggingface.co/<repo>/resolve/<revision>/inference.onnx` for the PP-OCRv5 models, `.../model.onnx` for the classifier, `https://github.com/tesseract-ocr/tessdata_best/raw/4.1.0/<name>` for the Tesseract data.
- **GPU renders.** A page named in the list, queued (or queued by this pass) and not read by the VLM, goes into `<out>/records-pass/gpu-bundles/bundle-*.zip`: one zip per shard, with `pages/*.png` and a `tier3_queue.json` whose entries carry `image`, which is what `scripts/colab_tier3_runner.py` reads. The pass notes the renders in `runner.sqlite` before it writes the records. The GPU render is turned upright before the runner shrinks it to 1540 px, when the evidence is clear: Indra reports a quarter or half turn, the line boxes hold clearly the most ink in that turned frame (1.25 times the next frame), and the reading is Latin script (80% of the letters, at least 30, mean confidence 0.7). A vertical Japanese or Chinese page, which Indra also "turns", fails that and stays as it lies. The turned image replaces the render in the bundle and its entry gets `turn` (degrees clockwise, 90, 180 or 270); an upright page has no `turn` and its image is the bytes `pdftoppm` made. `source_url` is unchanged.
- **Orientation.** Every page the pass reads with Indra gets `orientation: {rotation, skew, vertical, by}` beside the reading, kept once (`ocr/read/orientation.py`): the numbers Indra reports, `by: "indra"`. A page whose reading was stored before gets it when the pass renders the page for another job: the boxes of the reading and the render show a quarter or half turn (`by: "boxes"`, rotation 0 when they show none), and when they show one Indra reads the render again and its own report is stored. A page whose only job is the GPU render gets no `orientation`: its render is bundled once, so a retry after a failed record write could not store it again.

No reading under `candidates` changes, and no page other than a page just read is routed again. A PDF that cannot be fetched or fails its hash, or a reader that dies, is logged and charged as an attempt (three per start; `--retry` forgets them); the record is not touched. A page that fails keeps the other pages' readings and is the only work left for the next attempt. A lost archive.org connection stops the run as in `archive_run`, and the rerun resumes. Scratch reservation, shard size and the 5 GB free-space floor are those of `archive_run`.

Writes are ordered so that a kill at any point leaves each record whole: the bundle first, then the records, one atomic replace each, then the ledger and `tier3_queue.json` of the directory. `runner.sqlite` lists the records whose ledger is not known to be current (`unsynced`); the next start brings them up to date before it plans, and it removes the `pass-shard-*` scratch a killed run left. `tests/test_records_pass_faults.py` kills the real driver at each of these steps, in a local run and in a lane, and fills the disk, the scratch quota and the network. The run refuses to start while another pass, `archive_run` or the Colab driver holds its lock. Afterwards rerun `build-dataset`, `export-laws` and `search-laws build` for the directories whose records changed.

With `--lanes N` the lanes of `colab_run` send a session the plan and the saved readings of table pages, not the records or mapping files. The session fetches, reads and returns readings, facts, renders and failures, which the driver checks (names, sizes, reading shape, PNG signature, only pages that were asked for) and applies exactly as the local run does. A regulation that would return more than 1 GiB is left for a local run. With nothing to send, the driver opens no session and stops one a killed driver left behind. Run it with `--source-cache DIR` to keep downloads in a directory you give.

### Automatic table models and cost

The three ONNX models are Apache 2.0 files from PaddlePaddle on Hugging Face. They are not in the repository. Put them in one folder under the names below and pass it with `--table-models`; `table_cells.verify_models` checks each file against its SHA-256 before anything is planned, and a missing or other file stops the run with exit code 3 and changes nothing. The same folder is the only place the code looks; the pinned revisions are in `ocr/read/table_cells.py` (`MODELS`).

| File | Repository (revision) | SHA-256 | Size |
| --- | --- | --- | ---: |
| `PP-DocLayoutV4.onnx` | `PaddlePaddle/PP-DocLayoutV4_onnx` (`beb3488e0d7f3a3610d5dc9c2277de8fbdf40d1c`) | `47e158c877ba082674a00463e01a52aa84917f3ba5a2c77731688c85eb4b6e75` | 136.8 MB |
| `RT-DETR-L_wired_table_cell_det.onnx` | `PaddlePaddle/RT-DETR-L_wired_table_cell_det_onnx` (`b2c0720b5fe6f1c0dd40f8a7993a3f28e04252f8`) | `bf5490020512a31f43813d90feadae9526a2c3474ffe807571f2c23594f5958f` | 129.4 MB |
| `SLANet_plus.onnx` | `PaddlePaddle/SLANet_plus_onnx` (`7dbe640e127602bf506815e822c09758de73c482`) | `7790c0c13ce064782c9d22ebeb16b4da8216f83d3ba576da962c106ef58386da` | 7.8 MB |

Each file is `inference.onnx` of its repository at that revision, saved under the name in the first column: `curl -L -o PP-DocLayoutV4.onnx https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx/resolve/<revision>/inference.onnx`, and so on. Check the hash after the download. The second reader's model (`--second-model`) is needed too, because the rule asks it to read empty cells that hold ink.

`--lanes` copies the three files into the session with the code, as it does the second reader's model (about 275 MB more in the code bundle, sent once per session), and the session checks the hashes again before it reads (exit code 3 when they are wrong). Fetching from Hugging Face inside the session would need a download step, a hash check and a network rule of its own; the bundle needs none of that, so the bundle it is.

Cost, one thread, measured on the 89 pages of set G where PP-DocLayoutV4 finds a table (the pages with no table cost less: the layout model alone, about 1.9 s on an idle machine): a page where PP-DocLayoutV4 finds a table took 5.7 s of CPU and a page where it finds none 2.8 s (27 pages of 14 laws, models loaded once, one thread, on a machine at load 12 on 8 threads; an idle machine took 3.3 s and 1.9 s on the earlier measurement). Of the 315 set G pages 89 (28%) had a table, which makes about 3.6 s of CPU per selected page on a busy machine and about 2.3 s on an idle one. The condition selects 344,100 pages: 89,388 national (`dharmasastra-v1`, 9,508 laws of 302,083 pages), 89,220 ministry (18,592 laws of 547,714 pages) and 165,492 regional (26,542 laws of 1,238,175 pages) in `dharmasastra-out/archive`, where the 2,673 older national records, which `dharmasastra-v1` supersedes, are not counted. That is 220 to 344 CPU-hours: 110 to 172 hours on this computer with `--workers 2` and half of that with 4. A Colab CPU lane (2 vCPU) was not measured: at about 1.8 times the time of an idle core here (the clock ratio) it would do about 1,700 pages an hour, so 200 lane-hours, 100 hours on 2 lanes and about 50 compute units at 0.26 an hour. Regional laws are 48% of the pages and give about 1 table in 7.

Memory: about 1.05 GB resident per reader process with the three models and the second reader. Every `--workers` process that gets a table page loads its own copy, so a run with `--workers 4` holds up to four.

## Export

`export-laws DATASET --out OUT` reads the `regulations/<type>.jsonl.gz` that `build-dataset` wrote and cuts each regulation at its own `structure`. It finds no structure itself, so a hit cites the same article, annex or table that the dataset shows.

- `records.jsonl.gz` contains `clause` chunks, `table_row` chunks and `figure` chunks. A Pasal is one chunk, to the next heading or article, across pages. The text between headings (the preamble, a Bab title, an annex) is cut at the page. Each chunk has a breadcrumb of the headings above it, `text`, `search_text`, `part_role` (`body`, `explanation` or `annex`, by the division it stands in), `quality_status`, `reader`, `language` and `sources` with the file, its SHA-256, the page and the URL (`#page=N` for PDFs). An id is `bpk_id:` and the id of the structure node.
- `text` is a slice of the published text, never spelling-corrected. For documents before 1973, `search_text` also carries modern spellings (`jang` and `yang` both match).
- `language` is the dataset's language of the text the chunk stands on (the block language that covers most of its characters; `undetermined` only when nothing else is known, the page's label when the chunk has no block). `reader` is the engine of the published reading, so a page that shows an `indra_mixed` reading is exported as such.
- `quality_status` is the worst page under the chunk in the dataset's own words: `no_problem_found`, `doubtful` or `unread`.
- `table_row` chunks carry `fields: [{label, value}]` from the published `tables`. A headerless continuation inherits labels through `continues` and cites both pages. A layout kept as printed (`rows` null) has no rows; its text is in the chunks of the text.
- `figure` chunks mark a page the dataset calls a likely picture, and a page with no reading.
- `export_manifest.json` holds counts and the pages no chunk stands on. Chunks are written one regulation at a time, so memory stays flat. There is no HTML: the dataset text is Markdown.

## Dataset

`build-dataset OUT RECORD_DIR...` writes the open dataset: `index.csv`, `regulations/<type>.jsonl.gz` and `pages/<type>.jsonl.gz`. The README describes them for users. It reads `regulations/*.json` at any depth under the record directories and joins `data/facts` of the current directory.

- Every character of the chosen reading must be in the text or under `removed`. If one is missing, the regulation is left out, printed, and the exit status is 1.
- `OUT/build.sqlite` keeps what is built. A regulation is built again when its record, its facts, the file labels or the code changed.
- The checks in `ocr/judge/page.py` (`page_doubts`) can turn an accepted page into `doubtful`, never the other way round.

### Which law a file belongs to

BPK attaches one file to more than one law, and one archive of many laws to the law of its first entry. `ocr/judge/file_owner.py` compares every file with its law by the number and year printed on its first pages and by BPK's title. The laws come from `data/mapping` of the current directory, and `build-dataset` reads it when the folder is there.

- A number and year is a digit shape with its place, never a word: `3 ... 2022` on one or two lines, with any one word between. A title-like shape is in capitals, fills its line and has the word BPK prints there, which is learned from the titles (`Known.title_word`). A date or a citation is not one.
- Every reading of page 1 counts (text layer, Indra, the VLM), and pages 2 and 3 only while page 1 prints none. Outcomes: `belongs_here`, `belongs_to_another_law` (with `belongs_to`, the bpk_id, when the law is known), `covers_several_laws` (the titles of this law and of another law that shares the file are printed at the top of pages) and `cannot_tell`.
- Only a file that something else claims can belong to another law: the laws that share its SHA-256 are tried first, then a known law of the same type and region that the first page prints, then an unknown law, for a file that is shared or a member of an archive. A file nobody else claims is the law's own, however its number reads.
- `belongs_to_another_law` files stay out of the text, the structure and the tables of the regulation. They are listed under `files_of_other_laws` with the label, `archive_url`, `bpk_url` and `sha256`, and their pages are in the pages file with `left_out`. A regulation whose every file belongs to another law has no text, no file and no page, only that list. `cannot_tell` and `covers_several_laws` files stay in the text with `owner` on the file. `index.csv` counts them in `files_of_other_laws` and `files_cannot_tell`.
- The type is a word that characters do not tell: a Perbup and a Perda of one region with the same number and year are told apart only when their titles differ enough.

## Search

```bash
uv run search-laws build /tmp/export/records.jsonl.gz --out /tmp/export/corpus.sqlite
uv run search-laws query /tmp/export/corpus.sqlite "pensiun yang" --jenis perda --max-year 2000 --json
```

`build` streams `records.jsonl.gz` (or a plain `records.jsonl`) into an FTS5 index over `search_text` and `breadcrumb`, then replaces `--out` in one step. A bad or empty input leaves the old index alone. `query` ranks by BM25 and returns the verbatim `text`, `fields`, `caption`, quality, reader and `sources`. Words and `"quoted phrases"` are matched literally, so `tera 5.000` finds `tera` next to `5 000` and no punctuation reaches the FTS5 parser. `--raw-fts` passes FTS5 syntax through. Filters are `--jenis` (repeatable, a jenis or its regional base), `--tahun`, `--min-year`, `--max-year`, `--kind`, `--language`, `--bpk-id` and `--min-quality`. The pilot's 952 chunks index to 2.2 MB in under a second (one run).

## Corpus size

The archive maps 76,410 files, 75,152 of them PDFs, about 2.0 million pages by a seeded sample of 215 PDFs. About 73% of pages are native with a text layer (Tier 1), 14% are modern scans (Tier 2) and 13%, about 260,000 pages, need OCR in Tier 3. The 17,315 estimated pre-2000 Perda pages are mostly scans. On CPU, Indra tiny took about 1.1 s per page with 2 cores. On a T4, LightOnOCR took 19 s per page on the evaluation pages (24 s median on the pilot, up to 164 s for dense tariff tables) at about 1.32 compute units per hour. At that rate the pre-2000 Perda pages need about 92 T4 hours and the whole Tier 3 queue about 1,380 hours, which does not fit one Colab balance.

## Speed

Measured on the 12-regulation pilot below (204 pages, 149 read by Indra) from cached originals, with no network, on an idle 8-core machine. Every run produced the same 204 pages, the same 88-page Tier 3 queue, and the same `records.jsonl`, manifest and HTML as the pre-change run (that export has since been replaced; see Export).

| `tiered-laws local` | Before | After, `--workers 2` |
| --- | ---: | ---: |
| Wall time, median (range) | 276.6 s (273.6 to 276.8), 4 runs | 60.8 s (59.7 to 68.2), 5 runs alternated with the baseline |
| `pdftoppm` render, summed | 215.4 s as PNG | 42.7 s as raw PPM |
| Indra | 58.5 s in 9 cold processes | one warm process per worker |
| CPU time | 336 s | 264 s |

`pdftoppm` took 78% of the old run, mostly PNG compression: one scanned page took 4.9 s as PNG and 0.28 s as PPM, with the same pixels. The worker turns each PPM into an uncompressed PNG in memory before Indra converts it to gray, because OpenCV's PPM reader rounds gray one level differently and that changed OCR on degraded scans. A pdfium render was faster still but gave CER 7.87% and 36/45 fields on the 12 evaluation pages against 6.84% and 38/45, so it was dropped. The warm worker reproduces the CLI's `markdown`, `lines` and `blocks` for all 12 evaluation pages.

`--workers 1` took 130.3 s and `--workers 4` took 47.7 s (one run each). At 4 workers the machine is saturated at 7.1 busy cores, so Indra inference is the remaining limit.

| Tier 3 queue build | Before | After |
| --- | ---: | ---: |
| Peak memory | 545 MiB | 41 MiB |

| 300 random national laws, one thread | CPU time before | CPU time after |
| --- | ---: | ---: |
| `build-dataset` | 85.7 s | 68.8 s |
| `export-laws` | 11.0 s (and HTML) | 3.5 s |
| `search-laws build` | 2.0 s | 1.4 s |
| Together | 98.7 s | 73.7 s |

Before, `export-laws` read the records and found the structure a second time; now it reads the published regulations and cuts them where `structure` says. The rows are single runs at `nice -n 19`.

## Pilot, 26 December 2026

12 regulations, 204 pages: 55 in Tier 1, 61 in Tier 2, 25 in Tier 3 merged (the Colab read was capped at 25 pages) and 63 still queued. No page failed and every page is cited by at least one chunk (422 clause, 528 table row, 2 figure). The guard gave 16 `agree`, 8 `needs_review` and 1 `reject_fallback_to_ocr` (a false alarm caused by stamp noise in the Indra text). Nothing was checked against ground truth, so the pilot gives no accuracy figure. The Colab read used 0.44 compute units.

## Limits

- Tier 1 trusts a text layer that passes the native router. A layer that holds only a header and footer while the body is an image is accepted, and so is one with the right words in the wrong order.
- VLM tables have no page geometry, so they are not linked across pages. A table with no recognisable header gets `column n` labels.
- A heading the parser misses leaves the following text under the previous Pasal.
