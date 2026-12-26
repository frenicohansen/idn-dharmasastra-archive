"""Batched LightOnOCR-2-1B on a Kaggle T4x2 kernel or a Colab T4.

The input directory holds the unpacked evaluation bundle and SHA256SUMS.json:
a private dataset on Kaggle, /content/eval on Colab. The parent process probes
settings on one GPU, then starts one worker per GPU by re-running this file.
See docs/colab-vlm-benchmark.md and docs/kaggle-t4x2-benchmark.md.
"""
from __future__ import annotations

import difflib
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

MODEL_ID = "lightonai/LightOnOCR-2-1B"
REVISION = "be7c41313c30e940fe5571de59e5fabc779e00c8"
NAME = "lighton_batched"
KAGGLE = Path("/kaggle/working").is_dir()
INPUT = Path("/kaggle/input" if KAGGLE else "/content/eval")
OUT = Path("/kaggle/working" if KAGGLE else "/content/out")
LIMITS = {"full": 4096, "crops": 256}
PROBE_PAGES = ("wakatobi", "bantaeng", "kampar", "magelang")
SAMPLING = {"do_sample": True, "temperature": 0.2, "top_p": 0.9}


def find_inputs():
    root = next(INPUT.rglob("SHA256SUMS.json")).parent
    for name, digest in json.loads((root / "SHA256SUMS.json").read_text()).items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input differs from the local bundle: {name}")
    ids = {group: [case["id"] for case in json.loads((root / manifest).read_text())["cases"]]
           for group, manifest in (("full", "unseen-full-page-eval.json"),
                                   ("crops", "ocr-regression-crops.json"))}
    if (len(ids["full"]), len(ids["crops"])) != (12, 15):
        raise ValueError("Expected 12 pages and 15 crops")
    return root, ids


def load():
    import torch
    from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

    processor = LightOnOcrProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    processor.tokenizer.padding_side = "left"
    # float16 on T4 decodes every token to "!", so load in float32.
    model = LightOnOcrForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float32, attn_implementation="sdpa")
    return model.to("cuda").eval(), processor


def transcribe(model, processor, paths, limit, dtype=None, **generation):
    """Return one (text, token count, token cap reached) per image."""
    import torch
    from PIL import Image

    conversations = []
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
        image.thumbnail((1540, 1540), Image.Resampling.LANCZOS)
        conversations.append([{"role": "user", "content": [{"type": "image", "image": image}]}])
    inputs = processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt", padding=True)
    dtype = dtype or model.dtype
    inputs = {key: value.to("cuda", dtype=dtype) if value.is_floating_point() else value.to("cuda")
              for key, value in inputs.items()}
    generation.setdefault("do_sample", False)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=limit, use_cache=True, **generation)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    results = []
    for row in output[:, inputs["input_ids"].shape[1]:].tolist():
        end = next((index for index, token in enumerate(row) if token in eos), None)
        tokens = row if end is None else row[:end]
        results.append((processor.decode(tokens, skip_special_tokens=True), len(tokens),
                        end is None and len(row) == limit))
    return results


def measure(model, processor, paths, batch_size, limit, **options):
    import torch

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    results = []
    for index in range(0, len(paths), batch_size):
        results += transcribe(model, processor, paths[index:index + batch_size], limit, **options)
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter() - start, batch_size=batch_size,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                texts=[text for text, _, _ in results], tokens=[count for _, count, _ in results],
                caps=[cap for _, _, cap in results])


def probe():
    import torch

    root, _ = find_inputs()
    paths = [root / "full" / f"{case_id}.png" for case_id in PROBE_PAGES]
    summary = {"pages": PROBE_PAGES, "runs": {}}
    model, processor = load()
    transcribe(model, processor, paths[:1], 32)  # warm up
    for batch_size in (1, 2, 4):
        key = f"float32_bs{batch_size}"
        try:
            run = measure(model, processor, paths, batch_size, LIMITS["full"])
            if batch_size > 1:
                run["similarity_to_bs1"] = [
                    difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
                    for a, b in zip(summary["runs"]["float32_bs1"]["texts"], run["texts"])]
        except torch.cuda.OutOfMemoryError as error:
            run = {"error": str(error)}
        summary["runs"][key] = run
        print(key, {k: v for k, v in run.items() if k != "texts"}, flush=True)
    sampled = [root / "full" / f"{case_id}.png" for case_id in ("kampar", "bantaeng")]
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        summary["runs"][f"sampling_seed{seed}"] = measure(model, processor, sampled, 1,
                                                          LIMITS["full"], **SAMPLING)
    try:  # float32 vision tower with a float16 decoder
        model.model.language_model.half()
        model.lm_head.half()
        run = measure(model, processor, paths[:2], 1, 1024, dtype=torch.float32)
        run["similarity_to_bs1"] = [
            difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
            for a, b in zip(summary["runs"]["float32_bs1"]["texts"], run["texts"])]
    except Exception as error:  # an unsupported dtype mix is a result, not a failure
        run = {"error": f"{type(error).__name__}: {error}"}
    summary["runs"]["mixed_fp16_decoder"] = run
    print("mixed", {k: v for k, v in run.items() if k != "texts"}, flush=True)
    (OUT / "probe_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))


def worker(index, count, batch_size):
    import torch

    root, ids = find_inputs()
    start = time.perf_counter()
    model, processor = load()
    load_seconds = time.perf_counter() - start
    mine = {group: cases[index::count] for group, cases in ids.items()}
    transcribe(model, processor, [root / "full" / f"{mine['full'][0]}.png"], 32)  # warm up
    (OUT / f"ready{index}").touch()
    deadline = time.time() + 900
    while not all((OUT / f"ready{other}").exists() for other in range(count)):
        if time.time() > deadline:
            raise TimeoutError("Another worker never became ready")
        time.sleep(0.5)
    report = dict(gpu=torch.cuda.get_device_properties(0).name,
                  vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
                  torch=torch.__version__, load_seconds=load_seconds, runs={})
    # full_repeat is a second warm pass, used only for timing stability.
    for label, group in (("full", "full"), ("full_repeat", "full"), ("crops", "crops")):
        paths = [root / group / f"{case_id}.png" for case_id in mine[group]]
        began = time.time()
        run = measure(model, processor, paths, batch_size, LIMITS[group])
        report["runs"][label] = dict(run, ids=mine[group], began=began, ended=time.time())
        print(index, label, round(run["seconds"], 1), run["caps"], flush=True)
    (OUT / f"worker{index}.json").write_text(json.dumps(report, ensure_ascii=False))


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.0.0"], check=True)
    import torch
    from huggingface_hub import snapshot_download

    count = torch.cuda.device_count()
    if KAGGLE and count != 2:
        raise RuntimeError(f"Expected 2 GPUs, found {count}")
    OUT.mkdir(parents=True, exist_ok=True)
    for stale in OUT.glob("ready*"):
        stale.unlink()
    find_inputs()
    snapshot_download(MODEL_ID, revision=REVISION)  # once, before workers share the cache
    child = [sys.executable, "-u", __file__]
    environment = lambda gpu: {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    subprocess.run(child + ["probe"], env=environment(0), check=True)

    runs = json.loads((OUT / "probe_summary.json").read_text())["runs"]
    batch_size = max([1] + [size for size in (2, 4) if "error" not in runs[f"float32_bs{size}"]
                            and min(runs[f"float32_bs{size}"]["similarity_to_bs1"]) >= 0.98])
    print("Selected batch size", batch_size, flush=True)
    workers = [subprocess.Popen(child + ["worker", str(index), str(count), str(batch_size)],
                                env=environment(index)) for index in range(count)]
    codes = [process.wait() for process in workers]
    if any(codes):
        raise RuntimeError(f"Worker exit codes: {codes}")
    reports = [json.loads((OUT / f"worker{index}.json").read_text()) for index in range(count)]

    passes = {}
    for label in ("full", "full_repeat", "crops"):
        parts = [report["runs"][label] for report in reports]
        wall = max(part["ended"] for part in parts) - min(part["began"] for part in parts)
        images = sum(len(part["ids"]) for part in parts)
        passes[label] = dict(wall_seconds=wall, images=images, effective_seconds_per_image=wall / images,
                             gpu_busy_seconds=[part["seconds"] for part in parts],
                             peak_allocated_gib=[part["peak_allocated_gib"] for part in parts],
                             peak_reserved_gib=[part["peak_reserved_gib"] for part in parts],
                             token_caps=[case for part in parts
                                         for case, cap in zip(part["ids"], part["caps"]) if cap])
    for group, prefix in (("full", "full_page"), ("crops", "crops")):
        texts = {case: text for report in reports
                 for case, text in zip(report["runs"][group]["ids"], report["runs"][group]["texts"])}
        (OUT / f"{prefix}_{NAME}.json").write_text(json.dumps(texts, ensure_ascii=False, indent=2))
    first = {case: text for report in reports
             for case, text in zip(report["runs"]["full"]["ids"], report["runs"]["full"]["texts"])}
    repeat_differs = [case for report in reports for case, text in
                      zip(report["runs"]["full_repeat"]["ids"], report["runs"]["full_repeat"]["texts"])
                      if first[case] != text]
    timing = dict(model_id=MODEL_ID, revision=REVISION, dtype="float32", batch_size=batch_size,
                  gpus=[{key: report[key] for key in ("gpu", "vram_gib", "torch", "load_seconds")}
                        for report in reports], passes=passes, repeat_differs=repeat_differs)
    (OUT / f"timing_{NAME}.json").write_text(json.dumps(timing, indent=2))
    for leftover in [*OUT.glob("ready*"), *OUT.glob("worker*.json")]:
        leftover.unlink()
    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "probe":
        probe()
    elif mode == "worker":
        worker(*map(int, sys.argv[2:5]))
    else:
        main()
