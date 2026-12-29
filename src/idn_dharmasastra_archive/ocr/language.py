"""Language metadata for the dataset. Classification never writes to the text."""

from functools import lru_cache
from pathlib import Path
import re
import string
import unicodedata

UNDETERMINED = "undetermined"
MIXED = "mixed"
MODEL = Path(__file__).with_name("data") / "language-id"
MODEL_FILES = ("config.json", "model.safetensors", "vocab.json")
# The source model also has Wikipedia language identifiers.
ALIASES = {"als": "gsw", "bh": "bih", "eml": None, "sh": "hbs"}
TRANSLATE = str.maketrans(dict.fromkeys(string.punctuation + string.digits, " "))
GAP = re.compile(r" {2,}(?=\S)")
EAST_ASIAN = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uf900-\ufaff]{2,}")


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    if not text.isascii():
        text = "".join(c if c.isalpha() else " " for c in text)
        # A sentence with no spaces still needs multiple model tokens.
        text = EAST_ASIAN.sub(lambda match: " ".join(
            match[0][i:i + 4] for i in range(0, len(match[0]), 4)), text)
    else:
        text = text.translate(TRANSLATE)
    return [word for word in text.split() if len(word) > 1]


def columns(text: str) -> list[str]:
    """Recover pairs of text columns from aligned whitespace in a preserved layout block."""
    lines = text.splitlines()
    gaps = [[(gap.start(), gap.end()) for gap in GAP.finditer(line)
             if line[:gap.start()].strip()] for line in lines]
    if sum(bool(row) for row in gaps) < 4:
        return []
    middle = max(len(line) for line in lines) / 2
    cuts = {right for row in gaps for left, right in row if middle * .7 < right < middle * 1.4}
    if not cuts:
        return []
    cut = max(sorted(cuts), key=lambda x: sum(any(a < x <= b for a, b in row) for row in gaps))
    paired = [line for line, row in zip(lines, gaps) if any(a < cut <= b for a, b in row)]
    if len(paired) < max(4, len(lines) / 3):
        return []
    return [" ".join(line[:cut] for line in paired), " ".join(line[cut:] for line in paired)]


def page_body(text: str, page: dict) -> str:
    """Strip the writer's leading picture link from the classification input."""
    if page["quality"] == "unread":
        return ""
    if page.get("picture") == "likely" and text.startswith("["):
        return text.partition("\n\n")[2]
    return text


class Identifier:
    def __init__(self):
        # The archive runner has no reason to import NumPy or load this model.
        import numpy as np
        from staticvectors import StaticVectors

        self.model = model = StaticVectors(str(MODEL))
        self.vector = lru_cache(maxsize=32_768)(self._vector)
        self.predict = lru_cache(maxsize=8_192)(self._predict)

        # Evaluate all paths in the model's Huffman tree using one vector operation.
        leaves, edges, offsets = [], [], []

        def visit(node, path):
            if node.left is None:
                leaves.append(model.labels[node.id].removeprefix("__label__"))
                offsets.append(len(edges))
                edges.extend(path)
            else:
                index = node.id - len(model.weights)
                visit(node.left, [*path, (index, -1)])
                visit(node.right, [*path, (index, 1)])

        visit(model.loss.root, [])
        self.labels = leaves
        self.offsets = np.array(offsets)
        self.indices, self.signs = np.array(edges, dtype=np.int16).T
        self.np = np

    def _vector(self, token: str):
        ids = self.model.cache.get(token)
        if ids is None:
            ids = self.model.tokenize(token)
        return self.model.getvectors(ids).sum(axis=0), len(ids)

    def _predict(self, words: tuple[str, ...]) -> tuple[str, float, float]:
        vectors, counts = zip(*(self.vector(word) for word in words))
        hidden = self.np.sum(vectors, axis=0) / sum(counts)
        logits = self.model.weights @ hidden
        log_edges = -self.np.logaddexp(0, -self.signs * logits[self.indices])
        scores = self.np.add.reduceat(log_edges, self.offsets)
        runner_up, best = self.np.argpartition(scores, -2)[-2:]
        return self.labels[best], float(self.np.exp(scores[best])), float(self.np.exp(scores[runner_up]))

    def score(self, words: list[str]) -> tuple[str, float, float]:
        # Broadly spaced evidence for oversized tables and long passages.
        step = max(1, (len(words) + 191) // 192)
        label, best, second = self.predict(tuple(words[::step]))
        return ALIASES.get(label, label) or UNDETERMINED, best, best - second

    def classify(self, words: list[str], *, passage: bool = False) -> str:
        if len(set(words)) < 4 or sum(map(len, words)) < 20:
            return UNDETERMINED
        label, best, margin = self.score(words)
        confidence = .35 if label == "id" else .82 if label == "ms" else .52
        if passage and len(words) < 10 and label != "id":
            confidence = .88 if label == "ms" else confidence + .12
        if best < confidence or margin < .13:
            return UNDETERMINED
        return label

    def passage(self, text: str) -> str:
        return self.contextual_passage(text, UNDETERMINED)[0]

    def direct(self, words: list[str]) -> str:
        label = self.classify(words, passage=True)
        if label == UNDETERMINED and 1 <= len(words) < 10 and sum(map(len, words)) >= 10:
            short, best, margin = self.score(words)
            if best >= (.88 if short == "ms" else .80) and margin >= .45:
                return short
        return label

    def witness(self, text: str) -> str:
        """Only substantial prose can establish a second language."""
        if len(text) < 86 or text.lstrip().startswith("|") or text.isupper():
            return UNDETERMINED
        words = tokens(text)
        if (len(words) < 14 or len(set(words)) < 10 or sum(map(len, words)) < 72
                or sum(c.isdigit() for c in text) > len(words) / 3):
            return UNDETERMINED
        label, best, margin = self.score(words)
        confidence = .42 if label == "id" else .82 if label == "ms" else .65
        return label if best >= confidence and margin >= .20 else UNDETERMINED

    def witnesses(self, text: str) -> set[str]:
        sections = text.split("```")
        for layout in sections[1::2]:
            labels = {self.witness(side) for side in columns(layout)} - {UNDETERMINED}
            if len(labels) >= 2:
                return labels
        labels = set()
        for prose in sections[::2]:
            for block in prose.split("\n\n"):
                label = self.witness(block)
                if label != UNDETERMINED:
                    labels.add(label)
                    if len(labels) >= 2:
                        return labels
        return labels

    def page(self, text: str) -> str:
        labels = self.witnesses(text)
        if len(labels) >= 2:
            return MIXED
        whole = self.classify(tokens(text))
        return next(iter(labels), UNDETERMINED) if whole == UNDETERMINED else whole

    def contextual_passage(self, text: str, page_language: str) -> tuple[str, str | None]:
        if "```" in text and len(self.witnesses(text)) >= 2:
            return UNDETERMINED, None
        words = tokens(text)
        direct = self.direct(words)
        if direct != UNDETERMINED:
            return direct, "text"
        if page_language not in (UNDETERMINED, MIXED) and len(words) < 12 and sum(map(len, words)) >= 4:
            return page_language, "page"
        return UNDETERMINED, None


def label_blocks(text: str, pages: list[dict], blocks: list[dict]) -> None:
    identifier = packaged()
    by_page = {(page["file"], page["page"]): page for page in pages}
    for block in blocks:
        page = by_page[block["file"], block["page"]]
        start, end = block["start"], block["end"]
        context = page["language"] if page["end"] is not None and end <= page["end"] else UNDETERMINED
        block["language"], block["language_from"] = identifier.contextual_passage(text[start:end], context)


@lru_cache(maxsize=1)
def packaged() -> Identifier:
    return Identifier()
