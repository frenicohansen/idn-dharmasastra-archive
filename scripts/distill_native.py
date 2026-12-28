"""Fit the native text-layer router from Indra agreement labels and score held-out regulations.

A sample row is one page that has a Poppler text layer. It carries ``native_text``, the Indra tiny
reading of the same 300 DPI render (``indra``, a stored reading) and the regulation it came from.
A page is labelled good when the layer and the reading agree and bad when they disagree while the
reading itself looks like text. Nothing in a label or a feature is a word list or a word pattern.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from inspect import signature
from pathlib import Path

from distill_router import EvalDocuments, export_model, write_json
from full_page_benchmark import edit_distance

from idn_dharmasastra_archive.ocr.native_ml import assess_native_page, extract_native_features
from idn_dharmasastra_archive.ocr.quality import assess_page
from idn_dharmasastra_archive.ocr.reading_order import restore_order
from idn_dharmasastra_archive.ocr.router_ml import CharNGramLM, load_router, load_packaged_router

RASTER_THRESHOLD = 0.72
GOOD_CER, GOOD_TOKEN_F1 = 0.12, 0.85
BAD_TOKEN_F1 = 0.70
READING_BPC_CEILING = 4.0
LM_CONFIDENCE = 0.95
FOLDS = 5


def read_rows(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def split_of(bpk_id: int) -> int:
    """0 tunes the model, 1 is held out. The split follows the regulation, never the page."""
    return int(hashlib.sha1(str(bpk_id).encode()).hexdigest(), 16) % 2


def squeezed(text: str) -> str:
    return "".join(unicodedata.normalize("NFC", text).casefold().split())


def tokens(text: str) -> Counter:
    """Runs of letters and digits, so ``-3-`` and ``- 3 -`` are the same token."""
    return Counter(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def reading_text(reading: dict) -> tuple[str, float | None]:
    lines = restore_order(reading)["lines"]
    confidence = [line["conf"] for line in lines if line.get("conf") is not None]
    return "\n".join(line["text"] for line in lines), sum(confidence) / len(confidence) if confidence else None


def agreement(native: str, reading: str) -> dict[str, float]:
    a, b = squeezed(native), squeezed(reading)
    shared = sum((tokens(native) & tokens(reading)).values())
    precision, recall = shared / max(1, sum(tokens(native).values())), shared / max(1, sum(tokens(reading).values()))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"cer": edit_distance(a, b) / max(1, len(b)), "token_f1": f1}


def label(scores: dict[str, float], reading_bpc: float) -> int | None:
    """1 for a bad layer, 0 for a good one, None when the two readings neither agree nor clearly differ.

    Disagreement in order alone (the same words, a high error rate) is not bad: Indra's order model is
    the likelier one to be wrong there. A page the reading itself cannot explain is left out too.
    """
    if scores["cer"] <= GOOD_CER and scores["token_f1"] >= GOOD_TOKEN_F1:
        return 0
    if scores["token_f1"] < BAD_TOKEN_F1 and reading_bpc <= READING_BPC_CEILING:
        return 1
    return None


def prepare(rows: list[dict], held_out: EvalDocuments) -> list[dict]:
    reference = load_packaged_router()[0].id
    prepared = []
    for row in rows:
        if held_out.overlaps(row["bpk_id"], [row["file_id"]]):
            continue
        text, confidence = reading_text(row["indra"])
        scores = agreement(row["native_text"], text)
        bpc = reference.bits_per_char(text[:3000])
        prepared.append({**row, "reading": text, "reading_conf": confidence, "reading_bpc": bpc, **scores,
                         "label": label(scores, bpc), "split": split_of(row["bpk_id"]),
                         "reaches": row["raster_axis_coverage"] < RASTER_THRESHOLD})
    return prepared


def fit_lm(rows: list[dict]) -> CharNGramLM:
    """Character model of the Indra readings it is sure about, so no native layer, old check or rule shapes it."""
    return CharNGramLM.fit(row["reading"] for row in rows
                           if row["reading_conf"] is not None and row["reading_conf"] >= LM_CONFIDENCE)


def features(row: dict, lm: CharNGramLM) -> dict[str, float]:
    return extract_native_features(row["native_text"], lm=lm, year=row["year"], raster=row["raster_axis_coverage"])


def folds_of(rows: list[dict]) -> list[int]:
    """Regulations stay together. A fold holds every page of its regulations."""
    return [int(hashlib.sha1(f"fold{row['bpk_id']}".encode()).hexdigest(), 16) % FOLDS for row in rows]


def wilson(count: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if not total:
        return 0.0, 1.0
    p = count / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return centre - margin, centre + margin


def error_rates(rows: list[dict], flagged: list[bool]) -> dict:
    bad = [f for row, f in zip(rows, flagged, strict=True) if row["label"] == 1]
    good = [f for row, f in zip(rows, flagged, strict=True) if row["label"] == 0]
    accepted_bad, rejected_good = bad.count(False), good.count(True)
    return {"bad": len(bad), "accepted_bad": accepted_bad, "accepted_bad_ci": wilson(accepted_bad, len(bad)),
            "good": len(good), "rejected_good": rejected_good, "rejected_good_ci": wilson(rejected_good, len(good))}


def weighted_rates(rows: list[dict], flagged: list[bool], *, resamples: int = 500) -> dict:
    """Population estimate from the sampling weights, with an interval from resampling regulations."""
    import random

    items = [(row["bpk_id"], row["weight"], row["label"], flag) for row, flag in zip(rows, flagged, strict=True)
             if row["weight"] is not None and row["label"] is not None]
    by_regulation: dict[int, list] = {}
    for item in items:
        by_regulation.setdefault(item[0], []).append(item)

    def rates(sample: list) -> tuple[float, float, float]:
        bad = sum(w for _, w, label, _ in sample if label == 1)
        good = sum(w for _, w, label, _ in sample if label == 0)
        missed = sum(w for _, w, label, flag in sample if label == 1 and not flag)
        rejected = sum(w for _, w, label, flag in sample if label == 0 and flag)
        return bad / (bad + good), missed / bad if bad else 0.0, rejected / good if good else 0.0

    estimate = rates(items)
    rng, draws = random.Random(0), []
    keys = list(by_regulation)
    for _ in range(resamples):
        draws.append(rates([item for key in rng.choices(keys, k=len(keys)) for item in by_regulation[key]]))
    interval = [[sorted(d[i] for d in draws)[int(q * (resamples - 1))] for q in (0.025, 0.975)] for i in range(3)]
    return {"bad_share": estimate[0], "accepted_bad_rate": estimate[1], "rejected_good_rate": estimate[2],
            "intervals": {"bad_share": interval[0], "accepted_bad_rate": interval[1], "rejected_good_rate": interval[2]}}


def train(args: argparse.Namespace) -> dict:
    rows = [row for row in prepare(read_rows(args.samples), EvalDocuments.load()) if row["split"] == 0]
    folds = folds_of(rows)
    cross = []
    for fold in range(FOLDS):
        lm = fit_lm([row for row, f in zip(rows, folds, strict=True) if f != fold])
        cross += [(index, features(rows[index], lm)) for index, f in enumerate(folds) if f == fold]
    by_index = dict(cross)
    labelled = [i for i, row in enumerate(rows) if row["label"] is not None]
    names = list(by_index[labelled[0]])
    matrix = [[by_index[i][name] for name in names] for i in labelled]
    labels = [rows[i]["label"] for i in labelled]
    groups = [folds[i] for i in labelled]

    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    regularization = {"alpha": 5.0} if "alpha" in signature(LogisticRegression).parameters else {"C": 0.2}
    models = {
        "linear": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **regularization)),
        "tree_ensemble": lambda: GradientBoostingClassifier(max_depth=2, n_estimators=100, random_state=42),
    }
    reaching = [rows[i]["reaches"] for i in labelled]
    old = [assess_page(rows[i]["native_text"], source="native", year=rows[i]["year"])["route"] != "accept_native"
           for i in labelled]
    scored = [(row, flag) for row, flag, r in zip((rows[i] for i in labelled), old, reaching, strict=True) if r]
    old_rates = error_rates([row for row, _ in scored], [flag for _, flag in scored])
    metrics = {}
    for kind, make in models.items():
        probabilities = [0.0] * len(labelled)
        for fold in range(FOLDS):
            fit = [j for j, g in enumerate(groups) if g != fold]
            test = [j for j, g in enumerate(groups) if g == fold]
            model = make().fit([matrix[j] for j in fit], [labels[j] for j in fit])
            for j, p in zip(test, model.predict_proba([matrix[j] for j in test])[:, 1], strict=True):
                probabilities[j] = float(p)
        metrics[kind] = {"roc_auc": float(roc_auc_score(labels, probabilities)), "probabilities": probabilities}
    if args.cv_out:
        with args.cv_out.open("w", encoding="utf-8") as stream:
            for j, i in enumerate(labelled):
                stream.write(json.dumps({"file_id": rows[i]["file_id"], "page": rows[i]["page"], "label": labels[j],
                                         "stratum": rows[i]["stratum"], "reaches": rows[i]["reaches"],
                                         "old_flagged": old[j], **{k: metrics[k]["probabilities"][j] for k in metrics}}) + "\n")
    # Accept as much as possible while missing no more than ``--bad-share`` of what the current check misses.
    target = math.floor(old_rates["accepted_bad"] * args.bad_share)
    kept = [(prob, j) for j, prob in enumerate(metrics[args.model]["probabilities"]) if reaching[j]]
    winner = args.model
    best, sweep = None, []
    kept_rows = [rows[labelled[j]] for _, j in kept]
    for threshold in sorted({prob for prob, _ in kept}, reverse=True):
        rates = error_rates(kept_rows, [prob >= threshold for prob, _ in kept])
        sweep.append((round(threshold, 5), rates["accepted_bad"], rates["rejected_good"]))
        if best is None and rates["accepted_bad"] <= target:
            best = (threshold, rates)
    sweep = sweep[:: max(1, len(sweep) // 40)]
    if best is None:
        raise ValueError("No threshold meets the target on the tuning part")
    threshold = best[0]
    final_lm = fit_lm(rows)
    final_matrix = [list(features(rows[i], final_lm).values()) for i in labelled]
    fitted = models[winner]().fit(final_matrix, labels)
    router = export_model(winner, fitted, names, threshold)
    for index, vector in list(enumerate(final_matrix))[:50]:
        feature = dict(zip(names, vector, strict=True))
        if not math.isclose(router.predict_proba(feature), float(fitted.predict_proba([vector])[0, 1]), abs_tol=1e-9):
            raise ValueError("JSON router probabilities disagree with scikit-learn")
    from dataclasses import asdict
    write_json(args.out_lm, final_lm.to_dict())
    write_json(args.out_model, {"kind": winner, **asdict(router)})
    return {"tune_pages": len(rows), "labelled": len(labelled), "bad": sum(labels), "model": winner,
            "roc_auc": {k: v["roc_auc"] for k, v in metrics.items()}, "threshold": threshold,
            "tuning_current_check": old_rates, "tuning_new_check_cv": best[1], "sweep": sweep,
            "lm_pages": sum(row["reading_conf"] is not None and row["reading_conf"] >= LM_CONFIDENCE for row in rows)}


def evaluate(args: argparse.Namespace) -> dict:
    lm = CharNGramLM.from_dict(json.loads(args.lm.read_text(encoding="utf-8")))
    router = load_router(args.model)
    rows = [row for row in prepare(read_rows(args.samples), EvalDocuments.load()) if row["split"] == 1]
    for row in rows:
        row["new"] = assess_native_page(row["native_text"], lm=lm, router=router, year=row["year"],
                                         raster=row["raster_axis_coverage"])
        row["old"] = assess_page(row["native_text"], source="native", year=row["year"])
    out = {}
    groups = {"reaches": [r for r in rows if r["reaches"]], "scan_layer": [r for r in rows if not r["reaches"]]}
    for name, part in groups.items():
        out[name] = {"pages": len(part), "labelled": sum(r["label"] is not None for r in part),
                     "current": error_rates(part, [r["old"]["route"] != "accept_native" for r in part]),
                     "new": error_rates(part, [r["new"]["route"] != "accept_native" for r in part])}
    for name, flag in (("current", lambda r: r["old"]["route"] != "accept_native"),
                       ("new", lambda r: r["new"]["route"] != "accept_native")):
        part = groups["reaches"]
        out["reaches"].setdefault("weighted", {})[name] = weighted_rates(part, [flag(r) for r in part])
    if args.errors:
        with args.errors.open("w", encoding="utf-8") as stream:
            for row in rows:
                new_flag, old_flag = row["new"]["route"] != "accept_native", row["old"]["route"] != "accept_native"
                if row["reaches"] and row["label"] is not None and (new_flag != bool(row["label"]) or old_flag != bool(row["label"])):
                    stream.write(json.dumps({key: row[key] for key in
                                             ("file_id", "page", "label", "cer", "token_f1", "reading_bpc", "stratum")}
                                            | {"new_flagged": new_flag, "old_flagged": old_flag,
                                               "new_score": row["new"]["score"]}, ensure_ascii=False) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train", help="fit the native LM and router on the tuning part")
    fit.add_argument("--samples", type=Path, required=True)
    fit.add_argument("--out-lm", type=Path, required=True)
    fit.add_argument("--out-model", type=Path, required=True)
    fit.add_argument("--model", choices=["linear", "tree_ensemble"], default="tree_ensemble")
    fit.add_argument("--bad-share", type=float, default=0.5,
                     help="accept at most this share of the bad pages the current check accepts")
    fit.add_argument("--cv-out", type=Path, help="write each tuning page's out-of-fold probabilities here")
    score = sub.add_parser("evaluate", help="score the held-out part with a frozen model")
    score.add_argument("--samples", type=Path, required=True)
    score.add_argument("--lm", type=Path, required=True)
    score.add_argument("--model", type=Path, required=True)
    score.add_argument("--errors", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(train(args) if args.command == "train" else evaluate(args)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
