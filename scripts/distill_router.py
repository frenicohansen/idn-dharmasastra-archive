"""Fit the character LM, sample pages for Colab, and distill the VLM router."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from inspect import signature
from itertools import groupby
from pathlib import Path

from full_page_benchmark import edit_distance, normalized

from idn_dharmasastra_archive.ocr.convert import cpu_text
from idn_dharmasastra_archive.ocr.judge.ocr_router import (
    CharNGramLM,
    DualCharLM,
    LinearRouter,
    TreeEnsembleRouter,
    extract_page_features,
    furniture_line_indices,
    load_packaged_router,
)
from idn_dharmasastra_archive.ocr.judge.vlm_guard import check_page, plain
from idn_dharmasastra_archive.ocr.read.poppler import render_page
from idn_dharmasastra_archive.ocr.record import base_jenis, jenis_of, year_of
from idn_dharmasastra_archive.ocr.sources import source_file
from idn_dharmasastra_archive.ocr.structure.view import VLM_TABLE

EVAL_PATH = Path(__file__).resolve().parents[1] / "docs/examples/unseen-full-page-eval.json"
# The seed models split the native training corpus before either model is fitted again (see english_page).
ENGLISH_MARGIN = 4.0     # bits per character the English model must save over the Indonesian one
ENGLISH_MIN_LETTERS = 100
ENGLISH_MAX_DIGITS = 0.05
NUMBERS = re.compile(r"(\d+(?:[.,]\d+)*)(?:\s*(%))?")
SAMPLE_ROUTES = {"accept_local_ocr", "retry_contrast", "escalate_hard_page"}
DOC_CAP = 3


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> int:
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)
    return len(encoded)


@dataclass
class EvalDocuments:
    bpk_ids: set[int]
    file_ids: set[str]

    @classmethod
    def load(cls) -> EvalDocuments:
        cases = read_json(EVAL_PATH)["cases"]
        return cls({int(case["bpk_id"]) for case in cases}, {case["file_id"] for case in cases})

    def overlaps(self, bpk_id: int, file_ids) -> bool:
        return int(bpk_id) in self.bpk_ids or not self.file_ids.isdisjoint(file_ids)

    def require_disjoint(self, bpk_id: int, file_ids) -> None:
        if self.overlaps(bpk_id, file_ids):
            raise ValueError(f"Regulation {bpk_id} overlaps the held-out evaluation documents")


def record_paths(records_dirs: list[Path]):
    for directory in records_dirs:
        records = directory / "regulations" if (directory / "regulations").is_dir() else directory
        if not records.is_dir():
            raise ValueError(f"Missing records directory: {records}")
        yield from sorted(path for path in records.glob("*.json") if path.stem.isdecimal())


def eligible_records(records_dirs: list[Path], held_out: EvalDocuments):
    for path in record_paths(records_dirs):
        try:
            record = read_json(path)
        except (json.JSONDecodeError, UnicodeDecodeError, FileNotFoundError):
            print(f"Skipping unreadable record {path}", file=sys.stderr)
            continue
        if not held_out.overlaps(record["bpk_id"], (file["id"] for file in record["files"])):
            yield path, record


def english_page(text: str, seed: DualCharLM) -> bool:
    """A page the seed models read as English: long enough, mostly letters, and the English model saves
    ``ENGLISH_MARGIN`` bits per character. Short pages and number tables are too noisy for the two models."""
    letters = sum(char.isalpha() for char in text)
    digits = sum(char.isdigit() for char in text)
    if seed.en is None or letters < ENGLISH_MIN_LETTERS or digits > ENGLISH_MAX_DIGITS * (letters + digits):
        return False
    bits = seed.bits_per_char(text[:3000])
    return bits["id_bpc"] - bits["en_bpc"] >= ENGLISH_MARGIN


def fit_lm(args: argparse.Namespace) -> dict:
    held_out = EvalDocuments.load()
    seed = DualCharLM.from_dict(read_json(args.seed_lm)) if args.seed_lm else load_packaged_router()[0]
    # Reservoir sampling keeps the cap independent of record and page order.
    rng, pages, seen = random.Random(42), [], set()
    count = 0
    for _, record in eligible_records(args.records_dir, held_out):
        for file in record["files"]:
            if file["id"] in seen or file["status"] != "processed":
                continue
            seen.add(file["id"])
            for page in file["pages"]:
                if page["tier"] != 1 or page["selected_engine"] != "poppler" or page["status"] != "auto_accepted":
                    continue
                text = page["candidates"]["poppler"]["text"]
                if not text.strip():
                    continue
                count += 1
                if len(pages) < args.max_pages:
                    pages.append(text)
                elif (slot := rng.randrange(count)) < args.max_pages:
                    pages[slot] = text
    corpora = {False: [], True: []}
    for text in pages:
        corpora[english_page(text, seed)].append(text)
    if not corpora[False]:
        raise ValueError("No eligible Indonesian Tier 1 pages")
    lm = DualCharLM(CharNGramLM.fit(corpora[False]),
                    CharNGramLM.fit(corpora[True]) if corpora[True] else None)
    data = lm.to_dict()
    while len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()) >= 250_000:
        for language in data.values():
            if language:
                for counts in language["counts"]:
                    for _ in range(len(counts) // 10):
                        counts.popitem()
    size = write_json(args.out, data)
    return {"id_pages": len(corpora[False]), "en_pages": len(corpora[True]), "model_bytes": size}


def candidates(records_dirs: list[Path], held_out: EvalDocuments):
    seen = set()
    for path, record in eligible_records(records_dirs, held_out):
        for file in record["files"]:
            if file["status"] != "processed":
                continue
            file_id, bpk_id = file["id"], int(record["bpk_id"])
            year = year_of(file_id)
            jenis = base_jenis(jenis_of(file_id))
            era = "<=2000" if year <= 2000 else "2001-2015" if year <= 2015 else "2016+"
            for page in file["pages"]:
                ocr = page["candidates"].get("indra_tiny")
                route = (page.get("quality") or {}).get("route")
                if ocr is None or page["tier"] not in (2, 3) or route not in SAMPLE_ROUTES:
                    continue
                if page["tier"] == 2 and page["status"] != "auto_accepted":
                    continue
                key = f"{file_id}:p{page['page']}"
                if key in seen:
                    continue
                seen.add(key)
                table = any(block["label"] == "Table" for block in ocr["blocks"])
                yield (route, table, era, jenis), path, {
                    "page_key": key, "bpk_id": bpk_id, "file_id": file_id, "page": page["page"],
                    "sha256": file["sha256"], "archive_url": file["archive_url"], "year": year,
                    "base_jenis": jenis, "era": era, "has_table_block": table, "route": route,
                    "reasons": page["quality"].get("reasons", []),
                }


def stratified_pages(pool, limit: int, seed: int) -> list:
    strata = defaultdict(list)
    for stratum, path, entry in pool:
        strata[stratum].append((path, entry))
    rng = random.Random(seed)
    buckets = [strata[key] for key in sorted(strata)]
    rng.shuffle(buckets)
    for bucket in buckets:
        rng.shuffle(bucket)
    active = deque(buckets)
    chosen, per_doc = [], Counter()
    while active and len(chosen) < limit:
        bucket = active.popleft()
        while bucket:
            path, entry = bucket.pop()
            bpk_id = entry["bpk_id"]
            if per_doc[bpk_id] < DOC_CAP:
                per_doc[bpk_id] += 1
                chosen.append((path, entry))
                break
        if bucket:
            active.append(bucket)
    return chosen


def source_for(entry: dict, args: argparse.Namespace) -> Path:
    file_id, sha256 = entry["file_id"], entry["sha256"]
    source = {"id": file_id, "format": "pdf", "sha256": sha256, "archive_url": entry["archive_url"]}
    cache = args.out_dir / ".source-cache"
    name = f"{file_id}.pdf"
    locals_ = args.local_dir or [Path.cwd()]
    for directory in locals_:
        if (directory / name).is_file():
            return source_file(source, directory, cache, False)
    for directory in args.records_dir:
        root = directory.parent if directory.name == "regulations" else directory
        existing = root / ".source-cache"
        if (existing / sha256 / name).is_file():
            try:
                return source_file(source, locals_[0], existing, False)
            except FileNotFoundError:
                continue
    return source_file(source, locals_[0], cache, args.fetch)


def sample(args: argparse.Namespace) -> dict:
    held_out = EvalDocuments.load()
    chosen = stratified_pages(candidates(args.records_dir, held_out), args.pages, args.seed)
    if not chosen:
        raise ValueError("No eligible scanned pages")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected = defaultdict(list)
    for path, entry in chosen:
        held_out.require_disjoint(entry["bpk_id"], (entry["file_id"],))
        selected[path].append(entry)
    order = {entry["page_key"]: i for i, (_, entry) in enumerate(chosen)}
    queue, manifest = [], []
    with tempfile.TemporaryDirectory(dir=args.out_dir) as work:
        bundle_path = Path(work) / "tier3_bundle.zip"
        with zipfile.ZipFile(bundle_path, "w") as bundle:
            for path, entries in selected.items():
                record = read_json(path)
                files = {file["id"]: file for file in record["files"]}
                held_out.require_disjoint(record["bpk_id"], files)
                for file_id, group in group_by_file(entries).items():
                    source = source_for(group[0], args)
                    pages = files[file_id]["pages"]
                    indexed = {page["page"]: (page, lines)
                               for page, lines in zip(pages, furniture_line_indices(pages), strict=True)}
                    for entry in group:
                        page, furniture = indexed[entry["page"]]
                        image = render_page(source, entry["page"], Path(work), png=True)
                        image_name = f"pages/{file_id}_p{entry['page']}.png"
                        bundle.write(image, image_name)
                        image.unlink()
                        queue.append({**entry, "image": image_name})
                        manifest.append({
                            **entry, "indra_tiny": page["candidates"]["indra_tiny"],
                            "raster_axis_coverage": page.get("raster_axis_coverage"),
                            "furniture_lines": sorted(furniture),
                            "features": extract_page_features(page, furniture_lines=furniture, year=entry["year"]),
                        })
            queue.sort(key=lambda entry: order[entry["page_key"]])
            bundle.writestr("tier3_queue.json", json.dumps(queue, ensure_ascii=False, indent=2))
        bundle_path.replace(args.out_dir / bundle_path.name)
    manifest.sort(key=lambda entry: order[entry["page_key"]])
    write_json(args.out_dir / "sample_manifest.json", {"seed": args.seed, "pages": manifest})
    return {"requested": args.pages, "sampled": len(queue),
            "regulations": len({entry["bpk_id"] for entry in queue})}


def group_by_file(entries: list[dict]) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for entry in entries:
        groups[entry["file_id"]].append(entry)
    return groups


def comparable_lines(text: str) -> list[str]:
    return [clean for line in plain(text).splitlines() if (clean := normalized(line).casefold())]


def remove_margin(predicted: list[str], margin: list[str], body: set[str]) -> bool:
    # Compact whitespace so split OCR headings can match a single VLM line.
    target = "".join("".join(margin).split())
    best = (0.0, 0, 0)
    for start in range(len(predicted)):
        window = ""
        for end in range(start, min(start + len(margin) + 1, len(predicted))):
            if predicted[end] in body:
                break
            window += "".join(predicted[end].split())
            if len(window) > 1.5 * len(target):
                break
            if len(target) >= 8 or window == target:
                score = SequenceMatcher(None, target, window, autojunk=False).ratio()
                if score > best[0]:
                    best = (score, start, end + 1)
    score, start, end = best
    if score < 0.80:
        return False
    del predicted[start:end]
    return True


def body_texts(indra: dict, vlm: str, furniture: set[int]) -> tuple[str, str]:
    body, margins = [], []
    for is_margin, group in groupby(enumerate(indra["lines"]), key=lambda item: item[0] in furniture):
        lines = [text for _, line in group for text in comparable_lines(line["text"])]
        if is_margin and lines:
            margins.append(lines)
        else:
            body.extend(lines)
    predicted = comparable_lines(vlm)
    body_lines = set(body)
    for margin in margins:
        if not remove_margin(predicted, margin, body_lines) and len(margin) > 1:
            for line in margin:
                remove_margin(predicted, [line], body_lines)
    return " ".join(body), " ".join(predicted)


def numeric_tokens(text: str) -> list[str]:
    tokens = []
    for value, percent in NUMBERS.findall(text):
        # Normalize common digit grouping while keeping decimal values and percentages.
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", value):
            value = value.replace(".", "")
        elif re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
            value = value.replace(",", "")
        whole, _, decimals = value.replace(",", ".").partition(".")
        decimals = decimals.rstrip("0")
        value = (whole.lstrip("0") or "0") + (f".{decimals}" if decimals else "")
        tokens.append(value + percent)
    return tokens


def material_numeric_mismatch(local: str, predicted: str) -> bool:
    def material_tokens(text: str) -> Counter[str]:
        return Counter(token for token in numeric_tokens(text)
                       if len(token) >= 4 or any(mark in token for mark in ".,%"))

    return material_tokens(local) != material_tokens(predicted)


def page_label(entry: dict, vlm: str, *, cer_threshold: float, token_cap_reached: bool = False) -> dict:
    indra = entry["indra_tiny"]
    guard = check_page(vlm, cpu_text(indra), token_cap_reached=token_cap_reached)
    if guard["status"] == "reject_fallback_to_ocr":
        return {"needs_tier3": None, "guard_status": guard["status"]}
    local, predicted = body_texts(indra, vlm, set(entry["furniture_lines"]))
    cer = edit_distance(predicted, local) / max(1, len(predicted))
    new_table = (not any(block["label"] == "Table" for block in indra["blocks"])
                 and any(NUMBERS.search(plain(table)) for table in VLM_TABLE.findall(vlm)))
    numeric_mismatch = material_numeric_mismatch(local, predicted)
    return {
        "needs_tier3": int(cer >= cer_threshold or new_table or numeric_mismatch),
        "guard_status": guard["status"], "cer": cer, "new_numeric_table": new_table,
        "numeric_mismatch": numeric_mismatch,
    }


def training_pages(entries: list[dict], held_out: EvalDocuments) -> dict[str, dict]:
    by_key = {}
    for entry in entries:
        held_out.require_disjoint(entry["bpk_id"], (entry["file_id"],))
        key = entry["page_key"]
        if key != f"{entry['file_id']}:p{entry['page']}" or key in by_key:
            raise ValueError(f"Invalid or duplicate manifest page key: {key}")
        by_key[key] = entry
    return by_key


def export_model(kind: str, fitted, names: list[str], threshold: float):
    if kind == "linear":
        scaler, classifier = fitted.steps[0][1], fitted.steps[1][1]
        return LinearRouter(names, scaler.mean_.tolist(), scaler.scale_.tolist(),
                            classifier.coef_[0].tolist(), float(classifier.intercept_[0]), threshold)
    trees = []
    for estimator in fitted.estimators_.flat:
        tree = estimator.tree_
        trees.append(dict(left=tree.children_left.tolist(), right=tree.children_right.tolist(),
                          feature=tree.feature.tolist(), threshold=tree.threshold.tolist(),
                          value=tree.value[:, 0, 0].tolist()))
    negative, positive = fitted.init_.class_prior_
    return TreeEnsembleRouter(names, math.log(positive / negative), fitted.learning_rate, trees, threshold)


def train(args: argparse.Namespace) -> dict:
    entries = training_pages(read_json(args.manifest)["pages"], EvalDocuments.load())
    predictions = read_json(args.predictions)
    timing = read_json(args.timing)["measurements"] if args.timing else []
    capped = {row["case_id"] for row in timing if row.get("token_cap_reached")}
    lm = DualCharLM.from_dict(read_json(args.lm))
    features, labels, groups = [], [], []
    statuses = Counter()
    for key, entry in entries.items():
        if key not in predictions:
            continue
        label = page_label(entry, predictions[key], cer_threshold=args.cer_threshold, token_cap_reached=key in capped)
        statuses[label["guard_status"]] += 1
        if label["needs_tier3"] is None:
            continue
        page = {"candidates": {"indra_tiny": entry["indra_tiny"]},
                "raster_axis_coverage": entry.get("raster_axis_coverage")}
        features.append(extract_page_features(page, lm=lm, furniture_lines=set(entry["furniture_lines"]),
                                              year=entry["year"]))
        labels.append(label["needs_tier3"])
        groups.append(int(entry["bpk_id"]))
    if len(set(labels)) < 2:
        raise ValueError("Training needs both positive and negative VLM labels")

    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_recall_curve, roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    names = list(features[0])
    rows = [[feature[key] for key in names] for feature in features]
    doc_count = len(set(groups))
    folds = list(GroupKFold(n_splits=5).split(rows, labels, groups))
    if any(len({labels[i] for i in fit}) != 2 for fit, _ in folds):
        raise ValueError("Five-fold GroupKFold needs both classes in every training split")
    regularization = {"alpha": 5.0} if "alpha" in signature(LogisticRegression).parameters else {"C": 0.2}
    models = {
        "linear": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **regularization)),
        "tree_ensemble": GradientBoostingClassifier(max_depth=2, n_estimators=50, random_state=42),
    }
    metrics = {}
    for kind, model in models.items():
        probabilities = cross_val_predict(model, rows, labels, cv=folds, method="predict_proba")[:, 1]
        precision, recall, thresholds = precision_recall_curve(labels, probabilities)
        best = max((i for i in range(len(thresholds)) if recall[i] >= args.min_recall),
                   key=lambda i: (precision[i], thresholds[i]))
        metrics[kind] = {"roc_auc": float(roc_auc_score(labels, probabilities)),
                         "precision": float(precision[best]), "recall": float(recall[best]),
                         "threshold": float(thresholds[best])}
    winner = max(metrics, key=lambda kind: (metrics[kind]["precision"], metrics[kind]["roc_auc"]))
    fitted = models[winner].fit(rows, labels)
    router = export_model(winner, fitted, names, metrics[winner]["threshold"])
    if any(not math.isclose(router.predict_proba(feature), float(expected), abs_tol=1e-12)
           for feature, expected in zip(features, fitted.predict_proba(rows)[:, 1], strict=True)):
        raise ValueError("JSON router probabilities disagree with scikit-learn")
    write_json(args.out_model, {"kind": winner, **asdict(router)})
    return {"manifest_pages": len(entries), "paired_pages": sum(statuses.values()), "guard_status": dict(statuses),
            "labeled_pages": len(labels), "positive_pages": sum(labels), "regulations": doc_count,
            "folds": len(folds), "cer_threshold": args.cer_threshold, "min_recall": args.min_recall,
            "cv": metrics, "winner": winner}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit-lm", help="fit the character LM on Tier 1 Poppler pages")
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--max-pages", type=int, default=5000)
    fit.add_argument("--seed-lm", type=Path, help="models that tell English pages apart (default: the packaged ones)")
    sampling = commands.add_parser("sample", help="render a stratified sample for the Colab runner")
    sampling.add_argument("--out-dir", type=Path, required=True)
    sampling.add_argument("--pages", type=int, default=250)
    sampling.add_argument("--seed", type=int, default=42)
    sampling.add_argument("--local-dir", type=Path, action="append")
    sampling.add_argument("--fetch", action="store_true")
    for command in (fit, sampling):
        command.add_argument("--records-dir", type=Path, action="append", required=True)
    training = commands.add_parser("train", help="distill guarded Colab predictions into a JSON router")
    training.add_argument("--manifest", type=Path, required=True)
    training.add_argument("--predictions", type=Path, required=True)
    training.add_argument("--timing", type=Path)
    training.add_argument("--lm", type=Path, required=True)
    training.add_argument("--out-model", type=Path, required=True)
    training.add_argument("--cer-threshold", type=float, default=0.08)
    training.add_argument("--min-recall", type=float, default=0.85)
    args = parser.parse_args(argv)
    if getattr(args, "max_pages", 1) < 1 or getattr(args, "pages", 1) < 1:
        parser.error("page counts must be positive")
    if args.command == "train":
        if not 0 < args.cer_threshold <= 1:
            parser.error("--cer-threshold must be in (0, 1]")
        if not 0 < args.min_recall <= 1:
            parser.error("--min-recall must be in (0, 1]")
    action = {"fit-lm": fit_lm, "sample": sample, "train": train}[args.command]
    try:
        report = action(args)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
