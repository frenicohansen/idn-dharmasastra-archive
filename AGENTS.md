# Agent notes

Verify with `uv run python -m unittest discover -s tests`. Keep downloaded PDFs, renders, caches and benchmark output in `/tmp/dharmasastra-triage/`, never in the repo.

## Gotchas

- `build-release` reads `sys.argv[1]` as its output directory and has no `--help`. `build-release --help` writes a `--help/` directory of `.jsonl.gz` files into the repo. Run it as `build-release OUTDIR`.
- The archiver modules directly under `src/idn_dharmasastra_archive/` run in GitHub Actions. Change only `ocr/` for conversion work.
- Tier 1 needs both a `pdfimages` raster coverage below 0.72 of a page axis and a pass from `ocr/judge/native.py`. A clean-looking text layer under a scan is often wrong.
- Tier 2 is Indra 1.3.1 `tiny` with 2 threads per worker. Render with `pdftoppm` only. A pdfium render cost 2 of 45 exact fields, so check any new renderer on the evaluation pages first.
- `ocr/read/indra_worker.py` runs inside `uv run --with indra-ocr`. Import only the standard library and `indra_ocr` there.
- No hand-written word lists or word patterns in `ocr/`: OCR misreads words, so a pattern that names one fails in silence. Only Pasal, BAB, Bagian, Paragraf, Lampiran and Penjelasan may be named (`tests/test_repo_invariants.py` checks every `re.*` pattern). Compare by shape (digits, separators, a word of any kind) or use a learned model.
- Every engine's raw reading stays under `candidates`. `text` is never spelling-corrected. Old spellings belong in `search_text`.
- Tier 3 runs on a Colab T4 with the pinned LightOnOCR-2-1B on vLLM in `float32`, because `float16` decodes every token to `!`. Upload the runner, pass `colab exec --timeout 900` and repeat until it prints DONE. Stop only the session you named with `colab stop -s NAME`.
- The 12 pages in `docs/examples/unseen-full-page-eval.json` stay out of router tuning and training, by both `file_id` and `bpk_id`.
- `records-pass` is the one step that rereads PDFs of finished records (page facts, Indra for `needs_ocr_pages` and image-body pages, ruled tables, GPU renders). It only adds readings and facts. Check `records-pass --plan` before a run; failures need `--retry`.
- `candidates.indra_tiny_table_agree_v2` (automatic tables, `read/table_cells.py`, `--table-models`) is read only by `publish/dataset.py`, which lists it as `automatic_tables`. No selection, router, guard, view, merge or evidence may read it: the text must stay the same with and without it. `tests/test_table_cells.py` checks that.
- Stage explicit paths when committing, so scratch files stay out of the commit.

## Where to read next

- Finding where code lives, or adding a module (one folder per stage, import rule): [code layout](docs/tiered-pipeline.md#code-layout).
- Changing tiers, flags, the Colab step or speed: [tiered pipeline](docs/tiered-pipeline.md).
- Changing the router, the VLM guard or scoring, or comparing a change with stored readings (`evaluate-ocr`): [OCR accuracy](docs/ocr-accuracy.md).
- Starting a measurement, a new engine or an optimization: [AI workflow](docs/ai-workflow.md).
