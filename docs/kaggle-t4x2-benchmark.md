# Kaggle T4×2 runner for LightOnOCR-2-1B

**Status, 26 December 2026: not verified on Kaggle.** The private kernel `<kaggle-username>/dharmasastra-lighton-t4x2` stayed `QUEUED` and never ran while this was written, so there are no Kaggle measurements. The same [runner](../scripts/kaggle_lighton_t4x2.py) was run on one Colab T4 instead; see [the batched run](colab-vlm-benchmark.md#batched-run). Its two-GPU path has not executed anywhere.

The queued kernel holds the earlier two-GPU-only version of the runner and may still run later, using free quota. Cancel it in the Kaggle web UI if that is not wanted. Its output files are named `*_lighton_kaggle_t4x2.json`.

## What the runner does

1. Checks every input file against `SHA256SUMS.json`, so the pages are the same bytes as the local bundle.
2. Probes batch sizes 1, 2 and 4 in float32 on one GPU, sampled decoding, and a float16 decoder.
3. Picks the largest batch size whose text matches batch size 1.
4. Starts one worker per GPU and runs the 12 pages twice and the 15 crops once.
5. Writes predictions, `timing_lighton_batched.json` and `probe_summary.json`.

It picks the batch size by text agreement, not speed. On the Colab T4, batch size 2 was slower than 1, so change that rule before a long run.

## Run it

Keep the staging folders outside the repository. Both the dataset and the kernel are private: do not pass `--public`, and keep `is_private` set.

```bash
w=/tmp/dharmasastra-triage/kaggle
mkdir -p $w/dataset $w/kernel $w/x
unzip -oq /tmp/dharmasastra-triage/colab-eval-bundle.zip -d $w/x
(cd $w/x && python3 -I -c 'import hashlib,json,pathlib; print(json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pathlib.Path(".").rglob("*")) if p.is_file()}))') > $w/dataset/SHA256SUMS.json
cp /tmp/dharmasastra-triage/colab-eval-bundle.zip $w/dataset/
cp scripts/kaggle_lighton_t4x2.py $w/kernel/
```

`$w/dataset/dataset-metadata.json`, with your username for `OWNER`:

```json
{"title": "dharmasastra-ocr-eval", "id": "OWNER/dharmasastra-ocr-eval", "licenses": [{"name": "other"}]}
```

`$w/kernel/kernel-metadata.json`:

```json
{"id": "OWNER/dharmasastra-lighton-t4x2", "title": "dharmasastra-lighton-t4x2", "code_file": "kaggle_lighton_t4x2.py", "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "dataset_sources": ["OWNER/dharmasastra-ocr-eval"], "competition_sources": [], "kernel_sources": [], "model_sources": []}
```

```bash
kaggle datasets create -p $w/dataset
kaggle kernels push -p $w/kernel --accelerator NvidiaTeslaT4 -t 3600
kaggle kernels status OWNER/dharmasastra-lighton-t4x2
kaggle kernels output OWNER/dharmasastra-lighton-t4x2 -p /tmp/dharmasastra-triage/kaggle-t4x2-outputs
```

## Capacity estimate

Arithmetic from the Colab single-T4 rate of 19.15 s per page at batch size 1. It assumes each Kaggle T4 matches it, one worker per GPU scales linearly, and about 30 session hours a week. None of this is measured.

| | Estimate |
| --- | ---: |
| Pages per session hour, 2×T4 | 376 |
| Pages per 9 to 12 hour session | 3,380 to 4,510 |
| Pre-2000 Perda, 17,315 pages | 46 session hours, 1.5 weeks |
| Tier 3 OCR queue, up to 259,904 pages | 692 session hours, 23 weeks |
