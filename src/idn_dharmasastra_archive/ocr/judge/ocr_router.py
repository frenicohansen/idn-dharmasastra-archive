"""Features and JSON inference for routing saved Indra tiny pages."""
from __future__ import annotations

import json
import math
import struct
import unicodedata
from collections import Counter
from collections.abc import Iterable, Set
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from importlib.resources.abc import Traversable
from statistics import mean

START = "\x02"
UNKNOWN = "\x03"
FURNITURE_LABELS = {"Page-Header", "Page-Footer"}


def normalized_chars(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


class CharNGramLM:
    """Character model with an add-k unigram and a smoothed lower-order prior."""

    def __init__(self, order: int = 4, counts: list[dict[str, int]] | None = None):
        self.order = order
        self.counts = counts if counts is not None else [{} for _ in range(order)]
        self.totals = []
        for grams in self.counts:
            contexts = Counter()
            for gram, count in grams.items():
                contexts[gram[:-1]] += count
            self.totals.append(contexts)

    @classmethod
    def fit(cls, texts: Iterable[str], order: int = 4, max_ngrams: int = 9000) -> CharNGramLM:
        counts = [Counter() for _ in range(order)]
        for text in texts:
            history = START * (order - 1)
            for char in normalized_chars(text):
                run = history + char
                for n, grams in enumerate(counts, 1):
                    grams[run[-n:]] += 1
                history = run[1:]
        budget = max_ngrams // order
        return cls(order, [dict(grams.most_common(budget)) for grams in counts])

    def bits_per_char(self, text: str) -> float:
        text = normalized_chars(text)
        history, bits = START * (self.order - 1), 0.0
        unigram = self.counts[0]
        base_total = self.totals[0][""] + 0.1 * (len(unigram) + 1)
        for char in text:
            char = char if char in unigram else UNKNOWN
            run = history + char
            probability = (unigram.get(char, 0) + 0.1) / base_total
            for n in range(1, self.order):
                key = run[-(n + 1):]
                probability = (self.counts[n].get(key, 0) + 8 * probability) / (
                    self.totals[n][key[:-1]] + 8)
            bits -= math.log2(probability)
            history = run[1:]
        return bits / len(text) if text else 0.0

    def to_dict(self) -> dict:
        return {"order": self.order, "counts": self.counts}

    @classmethod
    def from_dict(cls, data: dict) -> CharNGramLM:
        return cls(**data)


@dataclass
class DualCharLM:
    id: CharNGramLM
    en: CharNGramLM | None = None

    def bits_per_char(self, text: str) -> dict[str, float]:
        id_bpc = self.id.bits_per_char(text)
        en_bpc = self.en.bits_per_char(text) if self.en else 0.0
        return {"id_bpc": id_bpc, "en_bpc": en_bpc,
                "min_bpc": min(id_bpc, en_bpc) if self.en else id_bpc}

    def to_dict(self) -> dict:
        return {"id": self.id.to_dict(), "en": self.en.to_dict() if self.en else None}

    @classmethod
    def from_dict(cls, data: dict) -> DualCharLM:
        return cls(CharNGramLM.from_dict(data["id"]),
                   CharNGramLM.from_dict(data["en"]) if data.get("en") else None)


def indra_reading(page: dict) -> dict:
    return (page.get("candidates") or {}).get("indra_tiny") or {}


def contains_line(block: dict, line: dict) -> bool:
    box, bbox = line.get("box"), block.get("bbox")
    if box and bbox:
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]
    text = normalized_chars(line["text"])
    return bool(text) and any(text == normalized_chars(part)
                              for part in block.get("text", "").splitlines())


def furniture_line_indices(pages: list[dict]) -> list[set[int]]:
    """Identify labeled furniture and recurring margin bands in one PDF."""
    marked, page_bands, positioned = [], [], 0
    for page in pages:
        reading = indra_reading(page)
        lines, blocks = reading.get("lines", []), reading.get("blocks", [])
        furniture = [block for block in blocks if block.get("label") in FURNITURE_LABELS]
        marked.append({i for i, line in enumerate(lines) if any(contains_line(b, line) for b in furniture)})
        bands = {}
        page_bands.append(bands)
        line_boxes = [(i, box) for i, line in enumerate(lines) if (box := line.get("box"))]
        if not line_boxes:
            continue
        boxes = [box for _, box in line_boxes] + [box for block in blocks if (box := block.get("bbox"))]
        width, height = max(box[2] for box in boxes), max(box[3] for box in boxes)
        if width <= 0 or height <= 0:
            continue
        positioned += 1
        for i, (x0, y0, x1, y1) in line_boxes:
            y = (y0 + y1) / (2 * height)
            if y <= 0.25 or y >= 0.85:
                bands[i] = (round(y, 2), round((x0 + x1) / (2 * width), 1))
    if positioned >= 4:
        frequency = Counter(band for bands in page_bands for band in set(bands.values()))
        for indices, bands in zip(marked, page_bands):
            indices.update(i for i, band in bands.items() if frequency[band] >= 0.30 * len(pages))
    return marked


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def fraction(count: int, total: int) -> float:
    return count / total if total else 0.0


def extract_page_features(
    page: dict, *, lm: DualCharLM | None = None, furniture_lines: Set[int] = frozenset(),
    year: int | None = None,
) -> dict[str, float]:
    reading = indra_reading(page)
    lines, blocks = reading.get("lines", []), reading.get("blocks", [])
    body = [line for i, line in enumerate(lines) if i not in furniture_lines]
    body_text = "\n".join(line["text"].strip() for line in body)
    tokens = body_text.split()
    chars = "".join(tokens)
    table_blocks = [block for block in blocks if block.get("label") == "Table"]
    table_chars = sum(len("".join(line["text"].split())) for line in body
                      if any(contains_line(block, line) for block in table_blocks))
    conf = [line["conf"] for line in body if line.get("conf") is not None]
    all_conf = [line["conf"] for line in lines if line.get("conf") is not None]
    body_bpc = lm.bits_per_char(body_text) if lm else dict(id_bpc=0.0, en_bpc=0.0, min_bpc=0.0)
    line_bpc = [lm.bits_per_char(line["text"])["min_bpc"] for line in body
                if lm and line["text"].strip()]
    features = {
        "conf_mean": mean(conf) if conf else 0.0,
        "conf_min": min(conf, default=0.0),
        "conf_p10": percentile(conf, 0.10),
        "conf_p25": percentile(conf, 0.25),
        "conf_median": percentile(conf, 0.50),
        "frac_conf_lt_70": fraction(sum(c < 0.70 for c in conf), len(conf)),
        "frac_conf_lt_80": fraction(sum(c < 0.80 for c in conf), len(conf)),
        "frac_conf_lt_90": fraction(sum(c < 0.90 for c in conf), len(conf)),
        "all_frac_conf_lt_80": fraction(sum(c < 0.80 for c in all_conf), len(all_conf)),
        **{f"body_{key}": value for key, value in body_bpc.items()},
        "line_bpc_median": percentile(line_bpc, 0.50),
        "line_bpc_p75": percentile(line_bpc, 0.75),
        "line_bpc_p90": percentile(line_bpc, 0.90),
        "line_bpc_max": max(line_bpc, default=0.0),
        "frac_lines_bpc_gt_4_5": fraction(sum(bpc > 4.5 for bpc in line_bpc), len(line_bpc)),
        "frac_lines_bpc_gt_5_5": fraction(sum(bpc > 5.5 for bpc in line_bpc), len(line_bpc)),
        "n_body_lines": len(body),
        "n_body_chars": len(chars),
        "furniture_line_frac": fraction(len(lines) - len(body), len(lines)),
        "chars_per_line": fraction(len(chars), len(body)),
        "short_line_frac": fraction(sum(len(line["text"].strip()) <= 12 for line in body), len(body)),
        "n_blocks": len(blocks),
        "has_table_block": bool(table_blocks),
        "table_char_frac": fraction(table_chars, len(chars)),
        "digit_frac": fraction(sum(char.isdigit() for char in chars), len(chars)),
        "punct_frac": fraction(sum(unicodedata.category(char).startswith("P") for char in chars), len(chars)),
        "upper_frac": fraction(sum(char.isupper() for char in chars), len(chars)),
        "non_ascii_frac": fraction(sum(not char.isascii() for char in chars), len(chars)),
        "mixed_alnum_token_frac": fraction(
            sum(any(c.isalpha() for c in token) and any(c.isdigit() for c in token) for token in tokens), len(tokens)),
        "single_char_token_frac": fraction(sum(len(token) == 1 for token in tokens), len(tokens)),
        "raster_axis_coverage": page.get("raster_axis_coverage") or 0.0,
        "is_pre_1973": year is not None and year < 1973,
    }
    return {key: float(value) for key, value in sorted(features.items())}


def sigmoid(score: float) -> float:
    if score >= 0:
        return 1 / (1 + math.exp(-score))
    odds = math.exp(score)
    return odds / (1 + odds)


class Router:
    threshold: float

    def predict_proba(self, features: dict[str, float]) -> float:
        raise NotImplementedError

    def route(self, features: dict[str, float]) -> str:
        return "escalate_hard_page" if self.predict_proba(features) >= self.threshold else "accept_local_ocr"


@dataclass
class LinearRouter(Router):
    feature_names: list[str]
    means: list[float]
    scales: list[float]
    weights: list[float]
    bias: float
    threshold: float

    def predict_proba(self, features: dict[str, float]) -> float:
        score = sum(w * (features[key] - mean) / scale for key, mean, scale, w in
                    zip(self.feature_names, self.means, self.scales, self.weights, strict=True))
        return sigmoid(self.bias + score)


@dataclass
class TreeEnsembleRouter(Router):
    feature_names: list[str]
    init_score: float
    learning_rate: float
    trees: list[dict]
    threshold: float

    def predict_proba(self, features: dict[str, float]) -> float:
        # Match the float32 inputs used by scikit-learn's tree predictor.
        values = [struct.unpack("f", struct.pack("f", features[key]))[0] for key in self.feature_names]
        score = self.init_score
        for tree in self.trees:
            node = 0
            while tree["left"][node] != -1:
                child = "left" if values[tree["feature"][node]] <= tree["threshold"][node] else "right"
                node = tree[child][node]
            score += self.learning_rate * tree["value"][node]
        return sigmoid(score)


def load_router(path: Traversable) -> LinearRouter | TreeEnsembleRouter:
    data = json.loads(path.read_text(encoding="utf-8"))
    kind = data.pop("kind")
    if kind == "linear":
        return LinearRouter(**data)
    if kind == "tree_ensemble":
        return TreeEnsembleRouter(**data)
    raise ValueError(f"Unknown router kind: {kind}")


@cache
def load_packaged_router() -> tuple[DualCharLM, LinearRouter | TreeEnsembleRouter]:
    data = files("idn_dharmasastra_archive.ocr").joinpath("data")
    lm = DualCharLM.from_dict(json.loads(data.joinpath("char_lm.json").read_text(encoding="utf-8")))
    return lm, load_router(data.joinpath("router_model.json"))


def assess_ocr_page(
    page: dict, *, lm: DualCharLM, router: Router, furniture_lines: Set[int], year: int | None,
) -> dict:
    features = extract_page_features(page, lm=lm, furniture_lines=furniture_lines, year=year)
    probability = router.predict_proba(features)
    flagged = probability >= router.threshold
    return {
        "router": "ml",
        "route": "escalate_hard_page" if flagged else "accept_local_ocr",
        "score": round(probability, 5),
        "threshold": router.threshold,
        "reasons": ["ml_router_flagged"] if flagged else [],
    }


def ocr_furniture(pages: list[dict], model: tuple[DualCharLM, Router]) -> dict[int, set[int]]:
    scanned = [page for page in pages if "indra_tiny" in page["candidates"]]
    return {page["page"]: lines for page, lines in zip(scanned, furniture_line_indices(scanned), strict=True)}


def route_ocr(page: dict, year: int, model: tuple[DualCharLM, Router], furniture: dict[int, set[int]]) -> None:
    lm, router = model
    quality = assess_ocr_page(page, lm=lm, router=router, furniture_lines=furniture[page["page"]], year=year)
    queued = quality["route"] != "accept_local_ocr"
    page.update(tier=3 if queued else 2, selected_engine="indra_tiny", quality=quality,
                status="tier3_queued" if queued else "auto_accepted")
