"""A warm Indra tiny worker for Tier 2, and the client that drives it.

The worker loads the model once and reads page images it is sent, so a run pays
the ONNX start-up per worker, not per PDF. It reads each image as ``indra-ocr
--variant tiny`` reads a PNG from ``pdftoppm -png``, so the readings are identical.

Protocol, one JSON object per line. The worker prints ``{"ready": "indra-ocr 1.3.1"}``
after loading, then answers each ``{"images": {"3": "/tmp/p3.ppm"}}`` (page number to
image path) with ``{"pages": {"3": {"markdown", "lines", "blocks"}}, "errors": [...]}``.
A page Indra cannot read is absent and named in ``errors``. EOF on stdin ends the
worker.

Run the worker with ``uv run --no-project --with indra-ocr==VERSION python indra_worker.py``.
The client half needs only the standard library.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

KEYS = ("markdown", "lines", "blocks")


class WorkerError(RuntimeError):
    """The worker did not start, died, timed out or answered badly."""


def gray_like_png(path: str):
    """Gray pixels exactly as OpenCV's PNG decoder makes them, from a raw PPM.

    ``pdftoppm -png`` takes 5 s a page to compress, and OpenCV's PPM decoder rounds
    gray differently by one level, which changes OCR on degraded scans. An
    uncompressed PNG round trip keeps the same colors and the PNG gray conversion.
    """
    import cv2

    ok, encoded = cv2.imencode(".png", cv2.imread(path, cv2.IMREAD_COLOR), [cv2.IMWRITE_PNG_COMPRESSION, 0])
    if not ok:
        raise ValueError(f"cannot read {path}")
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def read_page(converter, image) -> dict:
    """One page read the way Tier 2 reads it: ``markdown``, ``lines`` and ``blocks`` of the reading.

    ``image`` is the path of a raw PPM, or the gray page ``gray_like_png`` made of one."""
    page = converter.ocr(gray_like_png(image) if isinstance(image, str) else image)
    if page.source == "error":
        raise ValueError(page.note)
    lines = []
    for item in page.lines:
        fields = dataclasses.asdict(item)
        if fields.get("words") is None:
            fields.pop("words", None)
        lines.append(fields)
    return {"markdown": page.markdown, "lines": lines, "blocks": page.blocks}


def serve(threads: int, stdin=sys.stdin, stdout=sys.stdout) -> None:
    import cv2
    import indra_ocr

    cv2.setNumThreads(threads)
    converter = indra_ocr.load(variant="tiny", threads=threads, math=False, furniture=True)
    stdout.write(json.dumps({"ready": f"indra-ocr {indra_ocr.__version__}"}) + "\n")
    stdout.flush()
    for line in stdin:
        pages, errors = {}, []
        for number, image in json.loads(line)["images"].items():
            try:
                pages[number] = read_page(converter, image)
            except Exception as exc:  # one bad page is an error entry, not the end of the worker
                errors.append(f"page {number}: {type(exc).__name__}: {exc}")
        stdout.write(json.dumps({"pages": pages, "errors": errors}, ensure_ascii=False) + "\n")
        stdout.flush()


class _Worker:
    def __init__(self, command: list[str], timeout: float):
        self.log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log, encoding="utf-8")
        self.timeout = timeout
        self.expect_ready()

    def ask(self, request: dict | None) -> dict:
        timer = threading.Timer(self.timeout, self.process.kill)
        timer.start()
        try:
            if request is not None:
                self.process.stdin.write(json.dumps(request) + "\n")
                self.process.stdin.flush()
            line = self.process.stdout.readline()
        except OSError as exc:
            raise WorkerError(f"worker pipe failed: {exc}") from exc
        finally:
            timer.cancel()
        if not line:
            self.log.seek(0)
            tail = self.log.read().strip().splitlines()[-1:]
            raise WorkerError(f"worker stopped: {tail[0] if tail else 'no output'}")
        try:
            reply = json.loads(line)
        except ValueError as exc:
            raise WorkerError("worker sent invalid JSON") from exc
        if not isinstance(reply, dict):
            raise WorkerError("worker reply is not an object")
        return reply

    def expect_ready(self) -> None:
        try:
            ready = self.ask(None)
            if not isinstance(ready.get("ready"), str):
                raise WorkerError("worker did not report ready")
        except WorkerError:
            self.kill()
            raise
        self.version = ready["ready"]

    def kill(self) -> None:
        self.process.kill()
        self.process.wait()
        self.release()

    def close(self) -> None:
        try:
            self.process.stdin.close()
            self.process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        self.release()

    def release(self) -> None:
        for stream in (self.process.stdin, self.process.stdout, self.log):
            stream.close()


class IndraPool:
    """Up to ``size`` warm workers, started on first use. Each serves one request at a time.

    A worker that fails is killed and the error is raised; the next request starts a
    fresh one. After ``MAX_STARTUP_FAILURES`` failed starts the pool gives up, so a
    missing runtime costs one probe, not one per PDF.
    """

    MAX_STARTUP_FAILURES = 2

    def __init__(self, command: list[str], size: int, timeout: float):
        self.command, self.size, self.timeout = command, size, timeout
        self.idle: queue.LifoQueue[_Worker] = queue.LifoQueue()
        self.started = self.startup_failures = 0
        self.lock = threading.Lock()
        self.workers: list[_Worker] = []

    @property
    def usable(self) -> bool:
        return self.startup_failures < self.MAX_STARTUP_FAILURES

    def _acquire(self) -> _Worker:
        while True:
            try:
                return self.idle.get_nowait()
            except queue.Empty:
                pass
            with self.lock:
                if not self.usable:
                    raise WorkerError("warm Indra workers are unavailable")
                if self.started < self.size:
                    self.started += 1
                    break
            try:
                return self.idle.get(timeout=0.2)
            except queue.Empty:
                continue
        try:
            worker = _Worker(self.command, self.timeout)
        except (OSError, WorkerError):
            with self.lock:
                self.started -= 1
                self.startup_failures += 1
            raise
        with self.lock:
            self.workers.append(worker)
        return worker

    def read(self, images: dict[int, Path]) -> tuple[dict[int, dict], list[str]]:
        """Readings by page number for images by page number, and the errors for pages that failed."""
        worker = self._acquire()
        try:
            reply = worker.ask({"images": {str(number): str(path.resolve()) for number, path in images.items()}})
            readings = {int(number): {key: page[key] for key in KEYS} for number, page in reply["pages"].items()}
            errors = [str(error) for error in reply["errors"]]
        except (KeyError, TypeError, ValueError, AttributeError, WorkerError) as exc:
            with self.lock:
                self.started -= 1
                self.workers.remove(worker)
            worker.kill()
            raise WorkerError(str(exc) or repr(exc)) from exc
        self.idle.put(worker)
        return readings, errors

    def close(self) -> None:
        with self.lock:
            workers, self.workers = self.workers, []
        for worker in workers:
            worker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    arguments = parser.parse_args()
    serve(arguments.threads)
