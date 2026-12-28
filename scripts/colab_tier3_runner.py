"""Read a Tier 3 bundle with LightOnOCR-2-1B on vLLM, on a Colab GPU.

Upload this file and the bundle to /content, then run the same command until it
prints DONE (each call waits at most 14 minutes, which fits `--timeout 900`):

    colab upload scripts/colab_tier3_runner.py /content/colab_tier3_runner.py -s NAME
    colab exec -s NAME --timeout 900 -f scripts/colab_tier3_runner.py

The first call starts the reader as a detached process, so a dropped `exec`
does not stop it. Pages are read in chunks of CHUNK pages and checkpointed into
the output zip after each chunk. A rerun, including after a lost session with
the zip downloaded and uploaded back, skips finished pages.

Reads float32, which is the only dtype measured on a T4. Write `bfloat16` into
/content/tier3_dtype before the first call to try it on an L4. That is not
measured yet, and a run never mixes two dtypes in one output zip.
"""
import base64
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile

MODEL_ID = "lightonai/LightOnOCR-2-1B"
REVISION = "be7c41313c30e940fe5571de59e5fabc779e00c8"
VLLM = "vllm==0.36.0"
MAX_EDGE = 1540
TOKEN_LIMIT = 4096
MAX_MODEL_LEN = 8192
DEFAULT_DTYPE = "float32"  # float16 decodes every token to "!" on a T4
DTYPES = ("float32", "bfloat16")
CHUNK = 20
# A loop is one unit repeated LOOP_REPEATS times with digits ignored. Keep this many
# tokens past its first completed repeat, enough to show the guard what it was.
LOOP_REPEATS = 8
LOOP_PERIODS = range(8, 160)
LOOP_GRACE_TOKENS = 40
# vLLM ends a read early on this repeated n-gram of output tokens. The loop test
# above, not vLLM, decides what is kept, and a read vLLM ended that the test
# does not confirm is read again without it.
DETECT = dict(min_pattern_size=4, max_pattern_size=64, min_count=16)
CONTENT = Path("/content")
SOURCE = CONTENT / "colab_tier3_runner.py"
BUNDLE = CONTENT / "tier3_bundle.zip"
OUTPUT = CONTENT / "tier3_vlm_predictions.zip"
DTYPE_FILE = CONTENT / "tier3_dtype"
LOG = CONTENT / "tier3_runner.log"
DONE = CONTENT / "tier3_runner.done"
PIDFILE = CONTENT / "tier3_runner.pid"
WAIT_SECONDS = 840
TABLE = re.compile(r"(?is)<table\b.*?(?:</table>|\Z)")


def loop_onset(text):
    """Character offset where the text first ends in one unit repeated LOOP_REPEATS times, or None.

    Digits are ignored, so a counter in the unit (image_7.png, image_8.png) does not
    hide the loop. Tables are masked: identical rows of numbers are data, not a loop.
    """
    masked = re.sub(r"\d+", "#", TABLE.sub(lambda match: " " * len(match[0]), text))
    for end in range(400, len(masked) + 1, 25):
        head = masked[:end]
        for period in LOOP_PERIODS:
            unit = head[-period:]
            if sum(char.isalpha() for char in unit) >= 4 and head.endswith(unit * LOOP_REPEATS):
                return end
    return None


def settle(text, token_ids, finish_reason, encode, decode):
    """Turn one generation into a page result.

    A read vLLM stopped on its own ("stop") is kept as is. A read that ran to the
    cap, or that vLLM cut on a repeat, is cut again at the loop test's onset plus
    LOOP_GRACE_TOKENS when the test finds a loop. ``unconfirmed`` is a cut that
    the loop test does not support: the caller reads that page again without it.
    """
    result = dict(text=text, tokens=len(token_ids), generated_tokens=len(token_ids),
                  token_cap_reached=finish_reason == "length", loop_stopped=False,
                  loop_onset_tokens=None, unconfirmed=False)
    if finish_reason == "stop":
        return result
    onset = loop_onset(text)
    if onset is None:
        result["unconfirmed"] = finish_reason != "length"
        return result
    onset_tokens = len(encode(text[:onset]))
    keep = onset_tokens + LOOP_GRACE_TOKENS
    result.update(loop_stopped=True, loop_onset_tokens=onset_tokens)
    if len(token_ids) > keep:
        result.update(text=decode(token_ids[:keep]), tokens=keep)
    return result


def read_dtype():
    dtype = DTYPE_FILE.read_text().strip() if DTYPE_FILE.exists() else DEFAULT_DTYPE
    if dtype not in DTYPES:
        raise SystemExit(f"{DTYPE_FILE} must hold one of {DTYPES}, not {dtype!r}")
    return dtype


def data_uri(path):
    """The page as a PNG data URI, longest side at most MAX_EDGE, resized as the T4 pilot did."""
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def conversation(uri):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}]


def load(dtype):
    from vllm import LLM

    # The model card's serve flags: one image per prompt, no multimodal or prefix cache.
    return LLM(model=MODEL_ID, revision=REVISION, dtype=dtype, limit_mm_per_prompt={"image": 1},
               mm_processor_cache_gb=0, enable_prefix_caching=False, max_model_len=MAX_MODEL_LEN,
               gpu_memory_utilization=0.85)


def sampling(detect):
    """Greedy, no repetition penalty (it would change legal text), TOKEN_LIMIT tokens."""
    from vllm import SamplingParams

    if detect:
        try:
            from vllm.sampling_params import RepetitionDetectionParams
            return SamplingParams(temperature=0.0, max_tokens=TOKEN_LIMIT,
                                  repetition_detection=RepetitionDetectionParams(**DETECT))
        except (ImportError, TypeError, ValueError) as error:
            print(f"vLLM repetition detection unavailable ({error}); reading to the cap", flush=True)
    return SamplingParams(temperature=0.0, max_tokens=TOKEN_LIMIT)


def read_chunk(llm, uris, detect=True):
    """Return {key: settled result} for one batch of pages, read together by vLLM."""
    tokenizer = llm.get_tokenizer()

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    keys = list(uris)
    outputs = llm.chat([conversation(uris[key]) for key in keys], sampling_params=sampling(detect),
                       use_tqdm=False)
    results = {}
    for key, output in zip(keys, outputs):
        first = output.outputs[0]
        results[key] = settle(first.text, list(first.token_ids), first.finish_reason, encode, decode)
    return results


def read_pages(llm, uris):
    """Read the pages, and read again without vLLM's repeat stop any page it cut that the loop test does not confirm."""
    results = read_chunk(llm, uris)
    again = [key for key, result in results.items() if result["unconfirmed"]]
    if again:
        print(f"vLLM cut {len(again)} pages the loop test does not confirm; reading them again", flush=True)
        results.update(read_chunk(llm, {key: uris[key] for key in again}, detect=False))
        for key in again:
            results[key]["read_again"] = True
    return results


def checkpoint(predictions, timing):
    partial = OUTPUT.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w") as archive:
        archive.writestr("vlm_predictions.json", json.dumps(predictions, ensure_ascii=False, indent=2))
        archive.writestr("vlm_timing.json", json.dumps(timing, indent=2))
    partial.replace(OUTPUT)


def resume(dtype):
    """Pages already in OUTPUT, as (predictions, measurements). Never mixes dtypes."""
    if not OUTPUT.exists():
        return {}, []
    with zipfile.ZipFile(OUTPUT) as archive:
        predictions = json.loads(archive.read("vlm_predictions.json"))
        timing = json.loads(archive.read("vlm_timing.json"))
    if timing.get("dtype") not in (None, dtype):
        raise SystemExit(f"{OUTPUT} was read in {timing['dtype']}, not {dtype}; move it away first")
    return predictions, timing["measurements"]


def work():
    dtype = read_dtype()
    started = time.perf_counter()
    uv = subprocess.run(["which", "uv"], capture_output=True, text=True).stdout.strip()
    subprocess.run([uv, "pip", "install", "--system", "-q", VLLM] if uv
                   else [sys.executable, "-m", "pip", "install", "-q", VLLM], check=True)
    extracted = CONTENT / "tier3"
    with zipfile.ZipFile(BUNDLE) as bundle:
        bundle.extractall(extracted)
    queue = json.loads((extracted / "tier3_queue.json").read_text())
    predictions, measurements = resume(dtype)
    todo = [entry for entry in queue if entry["page_key"] not in predictions]
    print(f"{len(predictions)} pages already read, {len(todo)} to read", flush=True)
    if not todo:
        return
    import torch
    import vllm

    llm = load(dtype)
    timing = dict(model_id=MODEL_ID, revision=REVISION, dtype=dtype, vllm=vllm.__version__,
                  gpu=torch.cuda.get_device_properties(0).name, torch=torch.__version__,
                  batch="vLLM continuous batching, one chat call per chunk",
                  chunk=CHUNK, token_limit=TOKEN_LIMIT, repetition_detection=DETECT,
                  start_up_seconds=time.perf_counter() - started, measurements=measurements)
    for first in range(0, len(todo), CHUNK):
        chunk = todo[first:first + CHUNK]
        begin = time.perf_counter()
        uris = {entry["page_key"]: data_uri(extracted / entry["image"]) for entry in chunk}
        results = read_pages(llm, uris)
        seconds = time.perf_counter() - begin
        for key, result in results.items():
            predictions[key] = result.pop("text")
            result.pop("unconfirmed")
            measurements.append(dict(case_id=key, chunk_seconds=seconds, chunk_pages=len(chunk), **result))
        checkpoint(predictions, timing)
        print(f"{len(predictions)}/{len(queue)} pages, {seconds / len(chunk):.1f}s per page in this chunk, "
              f"{sum(r['loop_stopped'] for r in results.values())} loop stops", flush=True)
    print(f"DONE {len(predictions)} pages", flush=True)


def is_running():
    try:
        os.kill(int(PIDFILE.read_text()), 0)
    except (OSError, ValueError):
        return False
    return True


def launch_or_wait():
    """Start the reader once, then wait for it up to WAIT_SECONDS and say where it is."""
    if DONE.exists() and DONE.read_text() == "error" and not is_running():
        DONE.unlink()  # a failed reader starts again and resumes from the checkpoint
    if not DONE.exists() and not is_running():
        log = open(LOG, "a")
        worker = subprocess.Popen([sys.executable, str(SOURCE), "--worker"], stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        PIDFILE.write_text(str(worker.pid))
        print(f"started the reader, pid {worker.pid}", flush=True)
    end = time.time() + WAIT_SECONDS
    while time.time() < end and not DONE.exists():
        time.sleep(10)
    tail = LOG.read_text()[-900:] if LOG.exists() else ""
    print(tail)
    if DONE.exists():
        print(f"DONE {DONE.read_text().strip()}: download {OUTPUT}")
    else:
        print("PENDING: run the same command again")


def run_worker():
    try:
        work()
        DONE.write_text("ok")
    except BaseException:
        import traceback

        traceback.print_exc()
        DONE.write_text("error")
        raise


if __name__ == "__main__":
    if "--worker" in sys.argv:
        run_worker()
    else:
        launch_or_wait()
