"""Read a Tier 3 bundle with LightOnOCR-2-1B on a Colab GPU.

Upload this file, kaggle_lighton_t4x2.py (model loading and decoding) and the
bundle to /content, then:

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

CONTENT = Path("/content")
BUNDLE = CONTENT / "tier3_bundle.zip"
OUTPUT = CONTENT / "tier3_vlm_predictions.zip"
CHECKPOINT_EVERY = 5


def checkpoint(predictions, timing):
    partial = OUTPUT.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w") as archive:
        archive.writestr("vlm_predictions.json", json.dumps(predictions, ensure_ascii=False, indent=2))
        archive.writestr("vlm_timing.json", json.dumps(timing, indent=2))
    partial.replace(OUTPUT)


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.0.0"], check=True)
    sys.path.insert(0, str(CONTENT))
    import torch
    from kaggle_lighton_t4x2 import LIMITS, MODEL_ID, REVISION, load, measure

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
        run = measure(model, processor, [work / entry["image"]], 1, LIMITS["full"])
        predictions[key] = run["texts"][0]
        measurements.append(dict(case_id=key, seconds=run["seconds"], tokens=run["tokens"][0],
                                 peak_allocated_gib=run["peak_allocated_gib"],
                                 token_cap_reached=run["caps"][0]))
        print(f"{index}/{len(queue)} {key} {run['seconds']:.1f}s cap={run['caps'][0]}", flush=True)
        if len(measurements) % CHECKPOINT_EVERY == 0:
            checkpoint(predictions, timing)
    checkpoint(predictions, timing)
    print(f"DONE {len(predictions)} pages", flush=True)


if __name__ == "__main__":
    main()
