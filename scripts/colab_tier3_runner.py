"""Read a Tier 3 bundle with LightOnOCR-2-1B on a Colab GPU.

Upload this file and the bundle to /content, then:

    colab exec -s NAME --timeout 900 -f scripts/colab_tier3_runner.py

Progress is checkpointed every 5 pages into the output zip. Rerunning skips
finished pages.
"""
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

MODEL_ID = "lightonai/LightOnOCR-2-1B"
REVISION = "be7c41313c30e940fe5571de59e5fabc779e00c8"
MAX_EDGE = 1540
TOKEN_LIMIT = 4096
CONTENT = Path("/content")
BUNDLE = CONTENT / "tier3_bundle.zip"
OUTPUT = CONTENT / "tier3_vlm_predictions.zip"
CHECKPOINT_EVERY = 5


def load():
    import torch
    from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

    processor = LightOnOcrProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    # float16 on T4 decodes every token to "!", so load in float32.
    model = LightOnOcrForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float32, attn_implementation="sdpa")
    return model.to("cuda").eval(), processor


def transcribe(model, processor, path):
    """Return (text, token count, token cap reached) for one page, greedy, batch size 1."""
    import torch
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
    conversation = [[{"role": "user", "content": [{"type": "image", "image": image}]}]]
    inputs = processor.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt", padding=True)
    inputs = {key: value.to("cuda", dtype=model.dtype) if value.is_floating_point() else value.to("cuda")
              for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=TOKEN_LIMIT, use_cache=True, do_sample=False)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    row = output[0, inputs["input_ids"].shape[1]:].tolist()
    end = next((index for index, token in enumerate(row) if token in eos), None)
    tokens = row if end is None else row[:end]
    return processor.decode(tokens, skip_special_tokens=True), len(tokens), end is None and len(row) == TOKEN_LIMIT


def checkpoint(predictions, timing):
    partial = OUTPUT.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w") as archive:
        archive.writestr("vlm_predictions.json", json.dumps(predictions, ensure_ascii=False, indent=2))
        archive.writestr("vlm_timing.json", json.dumps(timing, indent=2))
    partial.replace(OUTPUT)


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.0.0"], check=True)
    import torch

    work = CONTENT / "tier3"
    with zipfile.ZipFile(BUNDLE) as bundle:
        bundle.extractall(work)
    queue = json.loads((work / "tier3_queue.json").read_text())
    predictions, measurements = {}, []
    if OUTPUT.exists():
        with zipfile.ZipFile(OUTPUT) as archive:
            predictions = json.loads(archive.read("vlm_predictions.json"))
            measurements = json.loads(archive.read("vlm_timing.json"))["measurements"]
    model, processor = load()
    timing = dict(model_id=MODEL_ID, revision=REVISION, dtype="float32", batch_size=1,
                  gpu=torch.cuda.get_device_properties(0).name, torch=torch.__version__,
                  measurements=measurements)
    for index, entry in enumerate(queue, 1):
        key = entry["page_key"]
        if key in predictions:
            continue
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        text, tokens, capped = transcribe(model, processor, work / entry["image"])
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        predictions[key] = text
        measurements.append(dict(case_id=key, seconds=seconds, tokens=tokens,
                                 peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                                 token_cap_reached=capped))
        print(f"{index}/{len(queue)} {key} {seconds:.1f}s cap={capped}", flush=True)
        if len(measurements) % CHECKPOINT_EVERY == 0:
            checkpoint(predictions, timing)
    checkpoint(predictions, timing)
    print(f"DONE {len(predictions)} pages", flush=True)


if __name__ == "__main__":
    main()
