"""Script classification gate and CPU OCR readers for non-Latin pages.

Reads scanned pages and rejected digital pages printed in non-Latin scripts during
``records-pass``:
- Visual script classifier: ``davanstrien/page-script-id-agent`` (9.7 MB ONNX, Apache-2.0)
- PP-OCRv5 mobile ONNX (Apache-2.0) for Cyrillic, Chinese, and Korean
- Tesseract 5 ``tessdata_best`` (Apache-2.0) via ``libtesseract`` (ctypes) for Arabic/Persian,
  Devanagari/Hindi, Khmer, Georgian, and vertical Japanese.

All model files stay outside the repository with pinned SHA-256 digests and are verified
upfront before a run starts. No pickle weights are ever loaded. Imports of ``numpy``, ``cv2``
and ``onnxruntime`` are lazy so the module loads in a stdlib-only environment.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
import math
import os
import unicodedata
from collections import Counter
from importlib.resources import files
from pathlib import Path

from .unicode_scripts import letter_scripts

DATA = files("idn_dharmasastra_archive.ocr").joinpath("data")

# Confidence thresholds below which a non-Latin page stays unread with warning + PDF link.
MIN_CONF = 0.75
MIN_CONF_JPN_VERT = 0.85

# Visual script classifier thresholds (davanstrien/page-script-id-agent).
CLASSIFIER_SCRIPTS = (
    "Arab", "Beng", "Cyrl", "Deva", "Grek", "Hang", "Hani", "Hebr", "Jpan", "Latn",
    "Taml", "Thai", "Armn", "Ethi", "Geor", "Gujr", "Khmr", "Knda", "Mlym", "Mymr", "Telu",
)
CLASSIFIER_SIZE = 640
GATE_REVISION = 1
GATE_MIN_PROB = 0.45
LATIN_RECHECK_MIN_PROB = 0.20
LATIN_RECHECK_MAX_FOREIGN = 0.75
LATIN_RECHECK_MIN_CONF = 0.70
LATIN_RECHECK_MIN_SHARE = 0.85
LATIN_RECHECK_MIN_AGREEMENT = 0.55
CJK_READERS = ("chinese", "japanese_vertical")
CJK_MIN_AGREEMENT = 0.35
CJK_MIN_MATCHED_TRIGRAMS = 5
CJK_MIN_BODY_CONF = 0.55
GREEK_CYRILLIC_MIN_PROB = 0.18
GATE_LOW_CONF_PROB = 0.35
GATE_LOW_CONF_MAX_LATN = 0.25
GATE_LOW_CONF_INDRA = 0.70
MULTI_SCRIPT_PROB = 0.35
JPN_MIN_PROB = 0.25
VERTICAL_LAYOUT_RATIO = 1.25

PP_HEIGHT = 48
PP_MIN_WIDTH = 320
PP_MAX_WIDTH = 3200
PP_DET_LIMIT = 960

# Pinned external models (all Apache-2.0, kept outside the repository).
MODELS: dict[str, dict[str, str]] = {
    "page_script_id.onnx": {
        "sha256": "9f09be770b3d691cd34450cdab318960fd60f9ca9f18775e25285091242d71a9",
        "license": "Apache-2.0",
        "source": "davanstrien/page-script-id-agent@5b7a24769fe3ccdbd0943e1cb59a5f6f46422c33",
    },
    "PP-OCRv5_mobile_det.onnx": {
        "sha256": "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
        "license": "Apache-2.0",
        "source": "PaddlePaddle/PP-OCRv5_mobile_det_onnx@e6f4fa85f00e168c862bc462aebca69eef9b3d3d",
    },
    "PP-OCRv5_mobile_rec.onnx": {
        "sha256": "da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092",
        "license": "Apache-2.0",
        "source": "PaddlePaddle/PP-OCRv5_mobile_rec_onnx@ed152b8b495f84de93cda5709d768548a9127622",
    },
    "cyrillic_PP-OCRv5_mobile_rec.onnx": {
        "sha256": "5371ee1ddaa7983cc62d0818d99e982b6804638c85e4f960d59a574094e172e5",
        "license": "Apache-2.0",
        "source": "PaddlePaddle/cyrillic_PP-OCRv5_mobile_rec_onnx@2cef88145434beb8afa9dd82d77d799eb1ad7b29",
    },
    "korean_PP-OCRv5_mobile_rec.onnx": {
        "sha256": "92f0b7785e64fc9090106a241cf4c1eb97472824558272751b88a2a4476d3a08",
        "license": "Apache-2.0",
        "source": "PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx@5c6f574b8e2230adf4287b33e736d71b9fabd28e",
    },
    "ara.traineddata": {
        "sha256": "ab9d157d8e38ca00e7e39c7d5363a5239e053f5b0dbdb3167dde9d8124335896",
        "license": "Apache-2.0",
        "source": "tesseract-ocr/tessdata_best@4.1.0",
    },
    "eng.traineddata": {
        "sha256": "8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba",
        "license": "Apache-2.0",
        "source": "tesseract-ocr/tessdata_best@4.1.0",
    },
    "hin.traineddata": {
        "sha256": "bd2e65a2184af08a167b0be2439e91fa5edbc4394399ca2f692b843ae26e78d6",
        "license": "Apache-2.0",
        "source": "tesseract-ocr/tessdata_best@4.1.0",
    },
    "jpn_vert.traineddata": {
        "sha256": "1258be6eb2a9851f18043234ad18cca13ed32690bfff62b335c898bbea371548",
        "license": "Apache-2.0",
        "source": "tesseract-ocr/tessdata_best@4.1.0",
    },
    "kat.traineddata": {
        "sha256": "557f48b753fdbbee2c77d83bae2542af249f915be6cf80883892a579ea2a81db",
        "license": "Apache-2.0",
        "source": "tesseract-ocr/tessdata_best@4.1.0",
    },
    "khm.traineddata": {
        "sha256": "3d2d975e67a319bf1cd67626b12fdebc1e417a4ebef9c9afee01d9927b512815",
        "license": "Apache-2.0",
        "source": "tesseract-ocr/tessdata_best@4.1.0",
    },
}

PP_SCRIPTS: dict[str, dict[str, str]] = {
    "cyrillic": {
        "reader": "pp_ocrv5_cyrillic_mobile",
        "model": "cyrillic_PP-OCRv5_mobile_rec.onnx",
        "chars": "pp_cyrillic_chars.json",
    },
    "chinese": {
        "reader": "pp_ocrv5_chinese_mobile",
        "model": "PP-OCRv5_mobile_rec.onnx",
        "chars": "pp_chinese_chars.json",
    },
    "korean": {
        "reader": "pp_ocrv5_korean_mobile",
        "model": "korean_PP-OCRv5_mobile_rec.onnx",
        "chars": "pp_korean_chars.json",
    },
}

TESS_SCRIPTS: dict[str, dict] = {
    "arabic": {"reader": "tesseract_ara", "lang": "ara", "model": "ara.traineddata", "psm": 6, "unspaced": False},
    "devanagari": {"reader": "tesseract_hin", "lang": "hin+eng", "model": "hin.traineddata", "psm": 6, "unspaced": False},
    "japanese_vertical": {"reader": "tesseract_jpn_vert", "lang": "jpn_vert", "model": "jpn_vert.traineddata", "psm": 5, "unspaced": True},
    "khmer": {"reader": "tesseract_khm", "lang": "khm", "model": "khm.traineddata", "psm": 6, "unspaced": True},
    "georgian": {"reader": "tesseract_kat", "lang": "kat", "model": "kat.traineddata", "psm": 6, "unspaced": False},
}

CODE_TO_SCRIPT = {
    "Cyrl": "cyrillic",
    "Hani": "chinese",
    "Hang": "korean",
    "Arab": "arabic",
    "Deva": "devanagari",
    "Khmr": "khmer",
    "Geor": "georgian",
    "Jpan": "japanese_vertical",
}

SCRIPT_LETTERS = {script: (code,) for code, script in CODE_TO_SCRIPT.items()}
SCRIPT_LETTERS["japanese_vertical"] = ("Hani", "Hira", "Kana")

CLASSIFIER_MODEL = "page_script_id.onnx"
CLASSIFIER_SHA256 = MODELS[CLASSIFIER_MODEL]["sha256"]
DET_MODEL = "PP-OCRv5_mobile_det.onnx"
TESSERACT_SONAMES = ("libtesseract.so.5.5", "libtesseract.so.5", "libtesseract.so")


def min_conf_for(script: str | None) -> float:
    return MIN_CONF_JPN_VERT if script == "japanese_vertical" else MIN_CONF


def is_readable(candidate: dict | None) -> bool:
    """Whether a reader saw mostly letters from its script and cleared its confidence floor."""
    if not isinstance(candidate, dict):
        return False
    script = candidate.get("script")
    confidence = float(candidate.get("conf") or 0.0)
    return bool(candidate.get("reader")) and confidence >= min_conf_for(script) and has_script_letters(candidate)


def has_script_letters(candidate: dict) -> bool:
    letters = letter_scripts(candidate.get("text") or "")
    codes = SCRIPT_LETTERS.get(candidate.get("script"), ())
    return sum(letters[code] for code in codes) * 2 > letters.total()


def can_recheck_latin(gate: dict) -> bool:
    script = gate.get("routed")
    return script in CJK_READERS or (
        script not in (None, "multi")
        and gate.get("latn_prob", 0.0) >= LATIN_RECHECK_MIN_PROB
        and gate.get("top_prob", 1.0) < LATIN_RECHECK_MAX_FOREIGN
    )


def latin_agrees(probe: dict, indra_text: str, *, cjk: bool = False) -> bool:
    """An independent reader must corroborate Indra's letters to overrule the classifier."""
    letters = letter_scripts(probe["text"])
    if not letters["Latn"] or letters["Latn"] < LATIN_RECHECK_MIN_SHARE * letters.total():
        return False

    def trigrams(text):
        text = "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalpha())
        return Counter(text[i:i + 3] for i in range(len(text) - 2))

    probe_grams, indra_grams = trigrams(probe["text"]), trigrams(indra_text)
    total = probe_grams.total() + indra_grams.total()
    if not total:
        return False
    agreement = 2 * (probe_grams & indra_grams).total() / total
    if (letters["Latn"] >= 20 and probe["conf"] >= LATIN_RECHECK_MIN_CONF
            and agreement >= LATIN_RECHECK_MIN_AGREEMENT):
        return True
    # Sparse map labels can be well read even when the decorative marks around
    # them make page confidence low. Require a confidently matching printed line.
    return cjk and agreement >= CJK_MIN_AGREEMENT and any(
        line["conf"] >= MIN_CONF and (trigrams(line["text"]) & indra_grams).total() >= CJK_MIN_MATCHED_TRIGRAMS
        for line in probe.get("lines", ())
    )


def load_tesseract_lib() -> ctypes.CDLL:
    """Load libtesseract and configure C API signatures, or raise RuntimeError."""
    candidates = []
    found = ctypes.util.find_library("tesseract")
    if found:
        candidates.append(found)
    candidates.extend(name for name in TESSERACT_SONAMES if name not in candidates)
    last_error = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
        except OSError as exc:
            last_error = exc
            continue
        required = (
            "TessBaseAPICreate", "TessBaseAPIDelete", "TessBaseAPIInit3",
            "TessBaseAPISetPageSegMode", "TessBaseAPISetImage",
            "TessBaseAPISetSourceResolution", "TessBaseAPIGetTsvText", "TessDeleteText",
        )
        if not all(hasattr(lib, fn) for fn in required):
            last_error = RuntimeError(f"{name} is missing required Tesseract C API symbols")
            continue
        lib.TessBaseAPICreate.restype = ctypes.c_void_p
        lib.TessBaseAPIDelete.argtypes = [ctypes.c_void_p]
        lib.TessBaseAPIInit3.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.TessBaseAPIInit3.restype = ctypes.c_int
        lib.TessBaseAPISetPageSegMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessBaseAPISetImage.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.TessBaseAPISetSourceResolution.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessBaseAPIGetTsvText.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessBaseAPIGetTsvText.restype = ctypes.c_void_p
        lib.TessDeleteText.argtypes = [ctypes.c_void_p]
        if hasattr(lib, "TessBaseAPISetVariable"):
            lib.TessBaseAPISetVariable.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
            lib.TessBaseAPISetVariable.restype = ctypes.c_int
        return lib
    raise RuntimeError(
        f"libtesseract 5 is required for non-Latin script reading ({last_error}). "
        "Install tesseract-ocr / libtesseract5."
    )


def verify_file(path: Path, expected_sha256: str) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"{path} is not the pinned model: sha256 {digest} != {expected_sha256}")
    return digest


def verify_models(models_dir: Path, *, check_tesseract: bool = True) -> dict[str, str]:
    """Fail loudly if libtesseract or any pinned model file is missing or tampered."""
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        raise FileNotFoundError(f"script-models directory not found: {models_dir}")
    if check_tesseract:
        load_tesseract_lib()
    verified: dict[str, str] = {}
    for name, info in MODELS.items():
        path = models_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing pinned script model: {path} ({info['source']}, {info['license']})")
        verified[name] = verify_file(path, info["sha256"])
    return verified


def is_vertical_layout(gray) -> bool:
    """Whether the page's ink forms vertical text columns (tategaki) rather than horizontal lines."""
    import numpy as np

    trimmed, _, _ = trim_border(gray)
    h, w = trimmed.shape[:2]
    inner = trimmed[int(h * 0.06):int(h * 0.94), int(w * 0.06):int(w * 0.94)]
    if inner.size == 0:
        return False
    ink = (inner < 180).astype(np.float32)
    row_std = float(ink.mean(axis=1).std())
    col_std = float(ink.mean(axis=0).std())
    return col_std > VERTICAL_LAYOUT_RATIO * max(1e-6, row_std)


def competing_scripts(probs: dict[str, float]) -> set[str]:
    return {"CJK_JP" if code in ("Hani", "Jpan") else code
            for code, prob in probs.items() if code != "Latn" and prob >= MULTI_SCRIPT_PROB}


def classify_decision(
    probs: dict[str, float],
    indra_mean_conf: float = 0.0,
    *,
    vertical: bool | None = None,
) -> str | None:
    """Decide whether a page is non-Latin and which script reader to dispatch, or None for Latin."""
    latn = float(probs.get("Latn", 0.0))
    nl = {code: float(prob) for code, prob in probs.items() if code != "Latn"}
    if not nl:
        return None
    top_code, max_nl = max(nl.items(), key=lambda item: item[1])
    triggered = (
        (max_nl >= GATE_MIN_PROB and max_nl > latn)
        or (max_nl >= GATE_LOW_CONF_PROB and latn < GATE_LOW_CONF_MAX_LATN and indra_mean_conf < GATE_LOW_CONF_INDRA)
    )
    if not triggered:
        return None

    # Three or more competing scripts (Hani and Jpan count as one) is a multilingual cover no single reader
    # can read. Two are not: the classifier often gives a plain Arabic page a strong second script, so the
    # reader of the stronger one runs and its confidence floor decides.
    if len(competing_scripts(probs)) >= 3:
        return "multi"

    if top_code in ("Hani", "Jpan"):
        if vertical is not None:
            return "japanese_vertical" if vertical else "chinese"
        jpan = nl.get("Jpan", 0.0)
        hani = nl.get("Hani", 0.0)
        if jpan >= JPN_MIN_PROB and (top_code == "Jpan" or jpan >= 0.5 * hani):
            return "japanese_vertical"
        return "chinese"
    return CODE_TO_SCRIPT.get(top_code, top_code.lower())


def trim_border(gray):
    """Trim outer decorative treaty frame lines so Tesseract segments body text cleanly."""
    import numpy as np

    h, w = gray.shape[:2]
    dark = gray < 180
    row_frac = dark.mean(axis=1)
    col_frac = dark.mean(axis=0)
    y0, y1, x0, x1 = 0, h, 0, w
    top_rules = np.where(row_frac[:int(h * 0.14)] > 0.45)[0]
    if len(top_rules):
        y0 = int(top_rules[-1]) + 8
    bot_rules = np.where(row_frac[int(h * 0.86):] > 0.45)[0]
    if len(bot_rules):
        y1 = int(h * 0.86) + int(bot_rules[0]) - 8
    left_rules = np.where(col_frac[:int(w * 0.14)] > 0.45)[0]
    if len(left_rules):
        x0 = int(left_rules[-1]) + 8
    right_rules = np.where(col_frac[int(w * 0.86):] > 0.45)[0]
    if len(right_rules):
        x1 = int(w * 0.86) + int(right_rules[0]) - 8
    if y1 - y0 < h * 0.5 or x1 - x0 < w * 0.5:
        return gray, 0, 0
    return gray[y0:y1, x0:x1], x0, y0


def _ort_session(path: Path, threads: int):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class ScriptClassifier:
    """Visual page-script classifier (``davanstrien/page-script-id-agent``, ONNX, Apache-2.0)."""

    def __init__(self, model: Path, threads: int = 2, sha256: str | None = None):
        self.sha256 = verify_file(model, sha256 or CLASSIFIER_SHA256)
        self.session = _ort_session(model, threads)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, gray) -> dict[str, float]:
        import cv2
        import numpy as np

        resized = cv2.resize(gray, (CLASSIFIER_SIZE, CLASSIFIER_SIZE), interpolation=cv2.INTER_LINEAR)
        tensor = resized.astype(np.float32)[None]
        probs = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        return {code: round(float(prob), 4) for code, prob in zip(CLASSIFIER_SCRIPTS, probs)}


class PPOCRScriptReader:
    """PP-OCRv5 mobile DBNet detector (contour-mask scoring) + per-script ONNX recognizer."""

    def __init__(self, models_dir: Path, threads: int = 2):
        self.models_dir = Path(models_dir)
        self.threads = threads
        self._det = None
        self._recs: dict[str, tuple[object, list[str], str]] = {}

    def _det_session(self):
        if self._det is None:
            path = self.models_dir / DET_MODEL
            verify_file(path, MODELS[DET_MODEL]["sha256"])
            self._det = _ort_session(path, self.threads)
        return self._det

    def _rec_session(self, script: str):
        if script not in self._recs:
            spec = PP_SCRIPTS[script]
            path = self.models_dir / spec["model"]
            digest = verify_file(path, MODELS[spec["model"]]["sha256"])
            alphabet = [""] + json.loads(DATA.joinpath(spec["chars"]).read_text(encoding="utf-8")) + [" "]
            self._recs[script] = (_ort_session(path, self.threads), alphabet, digest)
        return self._recs[script]

    def detect(self, gray) -> list[list[int]]:
        import cv2
        import numpy as np

        h, w = gray.shape[:2]
        ratio = min(1.0, PP_DET_LIMIT / max(h, w))
        nh = max(32, int(round(h * ratio / 32)) * 32)
        nw = max(32, int(round(w * ratio / 32)) * 32)
        img = cv2.resize(gray, (nw, nh))
        rgb = np.stack([img, img, img], axis=2).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        inp = ((rgb - mean) / std).transpose(2, 0, 1)[None]
        prob = self._det_session().run(None, {"x": inp})[0][0, 0]
        mask = (prob > 0.3).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[list[int]] = []
        sx, sy = w / nw, h / nh
        for cnt in contours:
            if len(cnt) < 4:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if min(bw, bh) < 3:
                continue
            sub_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(sub_mask, [cnt - np.array([[x, y]])], 1)
            score = float(cv2.mean(prob[y:y + bh, x:x + bw], mask=sub_mask)[0])
            if score < 0.6:
                continue
            area = cv2.contourArea(cnt)
            peri = cv2.arcLength(cnt, True)
            dist = area * 1.5 / max(peri, 1.0)
            x0 = max(0, int(round((x - dist) * sx)))
            y0 = max(0, int(round((y - dist) * sy)))
            x1 = min(w, int(round((x + bw + dist) * sx)))
            y1 = min(h, int(round((y + bh + dist) * sy)))
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                boxes.append([x0, y0, x1, y1])
        boxes.sort(key=lambda b: (b[1], b[0]))
        for i in range(len(boxes) - 1):
            for j in range(i, -1, -1):
                bh = min(boxes[j][3] - boxes[j][1], boxes[j + 1][3] - boxes[j + 1][1])
                if abs(boxes[j + 1][1] - boxes[j][1]) < max(10, 0.5 * bh) and boxes[j + 1][0] < boxes[j][0]:
                    boxes[j], boxes[j + 1] = boxes[j + 1], boxes[j]
                else:
                    break
        return boxes

    def read(self, gray, script: str) -> dict:
        import cv2
        import numpy as np

        spec = PP_SCRIPTS[script]
        rec_sess, alphabet, digest = self._rec_session(script)
        boxes = self.detect(gray)
        lines: list[dict] = []
        for box in boxes:
            x0, y0, x1, y1 = box
            crop = gray[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            ch, cw = crop.shape[:2]
            fit = min(PP_MAX_WIDTH, max(1, math.ceil(cw * PP_HEIGHT / ch)))
            width = max(PP_MIN_WIDTH, fit)
            resized = cv2.resize(crop, (fit, PP_HEIGHT)).astype(np.float32) / 127.5 - 1.0
            inp = np.zeros((1, 3, PP_HEIGHT, width), np.float32)
            inp[0, :, :, :fit] = resized
            out = rec_sess.run(None, {"x": inp})[0][0]
            best = out.argmax(axis=1)
            keep = (best != 0) & np.r_[True, best[1:] != best[:-1]]
            conf = float(out.max(axis=1)[keep].mean()) if keep.any() else 0.0
            text = "".join(alphabet[i] for i in best[keep]).strip()
            if text:
                lines.append({"text": text, "box": box, "conf": round(conf, 4)})
        mean_conf = sum(line["conf"] for line in lines) / len(lines) if lines else 0.0
        return {
            "script": script,
            "reader": spec["reader"],
            "model_sha256": digest,
            "conf": round(mean_conf, 4),
            "text": "\n".join(line["text"] for line in lines),
            "lines": lines,
        }


class TesseractScriptReader:
    """Tesseract 5 ``tessdata_best`` reader via libtesseract C API, with border trimming."""

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        self.lib = load_tesseract_lib()
        self._apis: dict[str, int] = {}

    def _api(self, lang: str, psm: int):
        key = f"{lang}:{psm}"
        if key not in self._apis:
            api = self.lib.TessBaseAPICreate()
            if self.lib.TessBaseAPIInit3(api, str(self.models_dir).encode(), lang.encode()) != 0:
                self.lib.TessBaseAPIDelete(api)
                raise RuntimeError(f"Tesseract failed to initialize {lang!r} from {self.models_dir}")
            self.lib.TessBaseAPISetPageSegMode(api, psm)
            if hasattr(self.lib, "TessBaseAPISetVariable"):
                self.lib.TessBaseAPISetVariable(api, b"debug_file", b"/dev/null")
            self._apis[key] = api
        return self._apis[key]

    def close(self) -> None:
        for api in self._apis.values():
            self.lib.TessBaseAPIDelete(api)
        self._apis.clear()

    def read(self, gray, script: str) -> dict:
        import numpy as np

        spec = TESS_SCRIPTS[script]
        digest = MODELS[spec["model"]]["sha256"]
        trimmed, dx, dy = trim_border(gray)
        buf = np.ascontiguousarray(trimmed, dtype=np.uint8)
        api = self._api(spec["lang"], spec["psm"])
        self.lib.TessBaseAPISetImage(
            api, buf.ctypes.data_as(ctypes.c_char_p), buf.shape[1], buf.shape[0], 1, buf.shape[1],
        )
        self.lib.TessBaseAPISetSourceResolution(api, 300)
        ptr = self.lib.TessBaseAPIGetTsvText(api, 0)
        tsv = ctypes.string_at(ptr).decode("utf-8", "replace") if ptr else ""
        if ptr:
            self.lib.TessDeleteText(ptr)

        by_line: dict[tuple[int, int, int], list[tuple[str, float, list[int]]]] = {}
        for row in tsv.splitlines()[1:]:
            parts = row.split("\t")
            if len(parts) < 12 or parts[0] != "5":
                continue
            word = parts[11].strip()
            if not word:
                continue
            conf = float(parts[10]) / 100.0
            if conf < 0:
                continue
            key = (int(parts[2]), int(parts[3]), int(parts[4]))
            left, top, width, height = int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])
            box = [left + dx, top + dy, left + width + dx, top + height + dy]
            by_line.setdefault(key, []).append((word, conf, box))

        sep = "" if spec["unspaced"] else " "
        lines: list[dict] = []
        for key in sorted(by_line):
            words = by_line[key]
            text = sep.join(item[0] for item in words)
            conf = sum(item[1] for item in words) / len(words)
            box = [
                min(item[2][0] for item in words),
                min(item[2][1] for item in words),
                max(item[2][2] for item in words),
                max(item[2][3] for item in words),
            ]
            lines.append({"text": text, "box": box, "conf": round(conf, 4)})
        mean_conf = sum(line["conf"] for line in lines) / len(lines) if lines else 0.0
        return {
            "script": script,
            "reader": spec["reader"],
            "model_sha256": digest,
            "conf": round(mean_conf, 4),
            "text": "\n".join(line["text"] for line in lines),
            "lines": lines,
        }


class ScriptReaderSuite:
    """Verified classifier + PP-OCRv5 + Tesseract readers for one worker process."""

    def __init__(self, models_dir: Path, threads: int = 2):
        self.models_dir = Path(models_dir)
        verify_models(self.models_dir)
        self.classifier = ScriptClassifier(self.models_dir / CLASSIFIER_MODEL, threads=threads)
        self.ppocr = PPOCRScriptReader(self.models_dir, threads=threads)
        self.tesseract = TesseractScriptReader(self.models_dir)

    def read_page(self, gray300, *, indra_mean_conf: float = 0.0,
                  indra_text: str = "") -> tuple[dict | None, dict]:
        """Classify a 300 DPI page and check the script against the readers' output."""
        probs = self.classifier.predict(gray300)
        top_code, top_prob = max(probs.items(), key=lambda item: item[1])
        vertical = is_vertical_layout(gray300) if top_code in ("Hani", "Jpan") else None
        script = classify_decision(probs, indra_mean_conf=indra_mean_conf, vertical=vertical)
        gate = {
            "model_sha256": self.classifier.sha256,
            "revision": GATE_REVISION,
            "top_script": top_code,
            "top_prob": top_prob,
            "latn_prob": probs.get("Latn", 0.0),
            "routed": script,
        }
        if script is None:
            return None, gate
        if script in PP_SCRIPTS:
            candidate = self.ppocr.read(gray300, script)
        elif script in TESS_SCRIPTS:
            candidate = self.tesseract.read(gray300, script)
        else:
            candidate = {"script": script, "reader": None, "model_sha256": self.classifier.sha256,
                         "conf": 0.0, "text": "", "lines": []}

        # The classifier confuses Greek with Cyrillic on short titles.
        if script == "grek" and probs.get("Cyrl", 0.0) >= GREEK_CYRILLIC_MIN_PROB:
            alternate = self.ppocr.read(gray300, "cyrillic")
            if is_readable(alternate):
                gate["routed"] = "cyrillic"
                return alternate, gate
            candidate["alternatives"] = [alternate]

        cjk = script in CJK_READERS
        credible_cjk = cjk and candidate["conf"] >= CJK_MIN_BODY_CONF and has_script_letters(candidate)
        # Two plausible foreign alphabets can make both Latin readers produce
        # similar lookalike letters. Keep that ambiguity out of the Latin fallback.
        if (not credible_cjk and not is_readable(candidate) and indra_text and can_recheck_latin(gate)
                and len(competing_scripts(probs)) <= 1):
            # The pinned Han recognizer also reads Latin. A strong Latin reading on
            # a map can be evidence for Indra even when the foreign script reader fails.
            probe = candidate if script == "chinese" else self.ppocr.read(gray300, "chinese")
            if probe is not candidate:
                candidate.setdefault("alternatives", []).append(probe)
            if latin_agrees(probe, indra_text, cjk=cjk):
                gate["routed"] = None
        return candidate, gate


def invalid_script_reading(value: object) -> str | None:
    """Why ``value`` cannot be stored as ``candidates['script_reader']``, or None."""
    if not isinstance(value, dict):
        return "is not an object"
    required = {"script", "reader", "model_sha256", "conf", "text", "lines"}
    if not required <= set(value):
        return "is missing required fields"
    if not isinstance(value["script"], str) or not value["script"]:
        return "has invalid script"
    if value["reader"] is not None and not isinstance(value["reader"], str):
        return "has invalid reader"
    if not isinstance(value["model_sha256"], str) or len(value["model_sha256"]) != 64:
        return "has invalid model_sha256"
    if not isinstance(value["conf"], (int, float)) or not 0.0 <= float(value["conf"]) <= 1.0:
        return "has invalid conf"
    if not isinstance(value["text"], str):
        return "has invalid text"
    lines = value["lines"]
    if not isinstance(lines, list) or not all(
        isinstance(line, dict)
        and isinstance(line.get("text"), str)
        and isinstance(line.get("conf"), (int, float))
        and isinstance(line.get("box"), list) and len(line["box"]) == 4
        for line in lines
    ):
        return "has invalid lines"
    return None


def invalid_script_gate(value: object) -> str | None:
    """Why ``value`` cannot be stored as ``page['script_gate']``, or None."""
    if not isinstance(value, dict):
        return "is not an object"
    if value.get("model_sha256") != CLASSIFIER_SHA256:
        return "is by another classifier model"
    if not isinstance(value.get("top_script"), str) or not isinstance(value.get("top_prob"), (int, float)):
        return "has invalid classifier summary"
    if "revision" in value and (value["revision"] != GATE_REVISION or "routed" not in value):
        return "has an unsupported gate decision"
    return None
