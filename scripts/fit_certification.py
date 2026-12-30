"""Fit copy-block opening weights from JSONL windows with labelled row indexes.

Each example page has `lines` and `reader` as stored by the paired audit.
Each `labels` entry is `[target, weight]` for its row, or null to skip it.
Run with NumPy and --iterations 55 to reproduce the frozen weights.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from idn_dharmasastra_archive.ocr.publish.certification import SIZE, features, signed


def fit(pages, iterations):
    feature_ids = []
    feature_values = []
    example_ids = []
    targets = []
    confidence = []
    for page in pages:
        layout = signed(page["lines"])
        for i in range(len(page["lines"])):
            label = page["labels"][i]
            if label is None:
                continue
            y, strength = label
            for index, value in features(i, layout, page["reader"]):
                feature_ids.append(index)
                feature_values.append(value)
                example_ids.append(len(targets))
            targets.append(y)
            confidence.append(strength)
    feature_index = np.asarray(feature_ids, dtype=np.int32)
    value = np.asarray(feature_values, dtype=np.float32)
    example_index = np.asarray(example_ids, dtype=np.int32)
    target = np.asarray(targets)
    conf = np.asarray(confidence)
    print(
        "training openings",
        len(target),
        "copy openers",
        int(sum(target)),
        "feature observations",
        len(feature_index),
        flush=True,
    )
    del feature_ids, feature_values, example_ids
    coefficients = np.zeros(SIZE, dtype=np.float64)
    momentum = np.zeros(SIZE, dtype=np.float64)
    variance = np.zeros(SIZE, dtype=np.float64)
    total_confidence = sum(conf)
    for step in range(1, iterations + 1):
        dot = np.bincount(example_index, weights=coefficients[feature_index] * value, minlength=len(target))
        probability = 1.0 / (1.0 + np.exp(-np.clip(dot, -40, 40)))
        residual = (probability - target) * conf / total_confidence
        gradient = (
            np.bincount(feature_index, weights=value * residual[example_index], minlength=SIZE)
            + 2e-5 * coefficients
        )
        momentum = 0.9 * momentum + 0.1 * gradient
        variance = 0.999 * variance + 0.001 * gradient * gradient
        coefficients -= (
            0.08 * (momentum / (1.0 - 0.9**step)) / (np.sqrt(variance / (1.0 - 0.999**step)) + 1e-8)
        )
    return [[i, round(w * 256)] for i, w in enumerate(coefficients) if abs(w) >= 0.03125]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("labels", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--iterations", type=int, default=55)
    args = parser.parse_args()
    pages = [json.loads(line) for line in args.labels.read_text().splitlines()]
    result = fit(pages, args.iterations)
    args.weights.write_text(json.dumps(result, separators=(",", ":")) + "\n")
