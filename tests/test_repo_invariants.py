"""Structural rules for the repository, checked from the files themselves."""
import ast
import json
import re
import subprocess
import sys
import unittest
from importlib.resources import files
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("/home/" + "frenico", "sql" + "zeus", "kag" + "gle")
# Code and docs only. data/ holds mapping YAML and listings, not prose.
SCANNED = ("src", "scripts", "tests", "docs")
SKIPPED_SUFFIXES = {".pyc", ".png", ".pdf", ".zip", ".gz"}


OCR_PACKAGE = "idn_dharmasastra_archive.ocr"
OCR_ROOT = ROOT / "src/idn_dharmasastra_archive/ocr"
# Stages that are one module each.
FLAT_STAGE = {
    "sources": "sources", "record": "record", "convert": "convert", "evaluate": "evaluate",
}
STAGE_IMPORTS = {
    "record": {"record"},
    "sources": {"record", "sources"},
    "read": {"record", "sources", "read"},
    "judge": {"record", "sources", "read", "judge"},
    "structure": {"record", "sources", "read", "structure"},
    "convert": {"record", "sources", "read", "judge", "structure", "convert"},
    "publish": {"record", "sources", "read", "judge", "structure", "publish"},
    "evaluate": {"record", "sources", "read", "judge", "structure", "convert", "publish"},
    "run": {"record", "sources", "read", "judge", "structure", "convert", "publish", "run"},
}


def import_names(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            target = resolve_name(module, package)
            yield target
            yield from (f"{target}.{alias.name}" for alias in node.names)


def ocr_stage(module):
    parts = module.split(".")
    return parts[0] if len(parts) > 1 else FLAT_STAGE.get(module, module)


def stage_violations():
    modules = {}
    for path in OCR_ROOT.rglob("*.py"):
        parts = path.relative_to(OCR_ROOT).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if module:
            modules[module] = path

    violations = set()
    for module, path in modules.items():
        stage = ocr_stage(module)
        if stage not in STAGE_IMPORTS:
            raise AssertionError(f"Unknown OCR stage for {module}")
        package = OCR_PACKAGE + ("." + module if path.stem == "__init__" else "")
        if path.stem != "__init__" and "." in module:
            package += "." + module.rsplit(".", 1)[0]
        for target in import_names(ast.parse(path.read_bytes()), package):
            imported = target.removeprefix(OCR_PACKAGE + ".")
            if target != imported and (imported in modules or imported in STAGE_IMPORTS):
                if ocr_stage(imported) not in STAGE_IMPORTS[stage]:
                    violations.add((module, imported))
    return violations

# The only words the code may know are the official headings. OCR misreads words, so a pattern that
# names one fails in silence; shapes (digits, separators, a word of any kind) and learned models do not.
HEADING_WORDS = {"pasal", "bab", "bagian", "paragraf", "lampiran", "penjelasan"}
# What a pattern may name besides: formats that other programs write, never a word of a law.
MARKUP = {"br", "div", "li", "span", "strong", "sub", "sup", "small", "em", "center", "table", "tr", "td",
          "th", "thead", "tbody",                                 # HTML tags of a reading
          "boxed", "text",                                        # LaTeX commands of a reading
          "page", "block", "line", "word", "width", "height", "xmin", "xmax", "ymin", "ymax"}  # pdftotext -bbox
LABELS = {"pages", "size", "rot", "version",                      # pdfinfo
          "balance", "current", "regulations", "failures", "results", "json", "png"}  # Colab and its files
FILE_IDS = {"kab", "kota", "prov"}                                # "perda-kab-semarang_17_1995"
SPELLING = {"ch", "dj", "nj", "oe", "sj", "tj"}                   # letter pairs of the old spelling, for search only
ROMAN = {"iv", "ix", "xl", "xc", "cd", "cm"}
ALLOWED_WORDS = HEADING_WORDS | MARKUP | LABELS | FILE_IDS | SPELLING | ROMAN
# Left to the rewrite of structure/ (its worker owns these files): delete a line when its word is gone.
UNCHECKED_FILES = {"structure/heading_model.py"}
OWED_WORDS = {"structure/tables.py": {"rp"}, "structure/text.py": {"asal"}}
RE_PATTERN_CALLS = {"compile", "search", "match", "fullmatch", "split", "findall", "finditer", "sub", "subn"}
WORD_RULE = ("The code may know only the six official heading words (Pasal, BAB, Bagian, Paragraf, Lampiran, "
             "Penjelasan) and markup such as HTML tags, pdfinfo and Colab labels or BPK file ids. Other "
             "words fail on a misread letter, in silence: compare by shape (digits, separators, one word of "
             "any kind between two readings) or use a learned model.")


def pattern_parts(node, constants):
    """The pieces of an expression that make up a pattern or a list of its parts."""
    if isinstance(node, ast.Name) and node.id in constants:
        node = constants[node.id]
    if isinstance(node, ast.Dict):
        return [key for key in node.keys if key is not None]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return node.elts
    if isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
        return [node.generators[0].iter, node.elt]
    if isinstance(node, ast.Call) and node.args:
        return pattern_parts(node.args[-1], constants)
    return [node]


def pattern_text(node, constants):
    """The literal text of a pattern: strings, f-strings, ``+``, joins, ``re.escape`` and module constants.

    What cannot be resolved by reading the module (a parameter, an import) counts as no text.
    """
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else ""
    if isinstance(node, ast.JoinedStr):
        return "".join(pattern_text(part, constants) for part in node.values)
    if isinstance(node, ast.FormattedValue):
        return pattern_text(node.value, constants)
    if isinstance(node, ast.Name):
        return pattern_text(constants[node.id], constants) if node.id in constants else ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return pattern_text(node.left, constants) + pattern_text(node.right, constants)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join" and node.args:
        return pattern_text(node.func.value, constants).join(
            pattern_text(part, constants) for part in pattern_parts(node.args[0], constants))
    if isinstance(node, ast.Call) and node.args:   # re.escape(x), sorted(x), str(x)
        return pattern_text(node.args[-1], constants)
    return ""


def pattern_words(pattern):
    """The literal words (two letters or more) a regular expression spells out, in lower case."""
    pattern = re.sub(r"\[(?:\\.|[^\]\\])+\]", " ", pattern)  # classes: [a-z], [^\W\d_]
    pattern = re.sub(r"\(\?P<\w+>|\(\?P=\w+\)|\(\?[aiLmsux]+[):]", " ", pattern)       # group names, flags
    pattern = re.sub(r"\\[xuU][0-9a-fA-F]+|\\.", " ", pattern)                              # \b, \d, \x41
    return [word.casefold() for word in re.findall(r"[^\W\d_]{2,}", pattern)]


def pattern_words_by_file():
    """``{file: {word: first line}}`` for every ``re.*`` pattern under ocr/."""
    found = {}
    for path in sorted(OCR_ROOT.rglob("*.py")):
        name = path.relative_to(OCR_ROOT).as_posix()
        if name in UNCHECKED_FILES:
            continue
        tree = ast.parse(path.read_bytes())
        constants = {node.targets[0].id: node.value for node in tree.body if isinstance(node, ast.Assign)
                     and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "re"
                    and node.func.attr in RE_PATTERN_CALLS):
                for word in pattern_words(pattern_text(node.args[0], constants)):
                    found.setdefault(name, {}).setdefault(word, node.lineno)
    return found


def tracked():
    try:
        listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        raise unittest.SkipTest("not a git checkout")
    return [Path(name) for name in listing.stdout.split("\0") if name]


def markdown_files():
    return [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").glob("*.md"))]


class RepositoryInvariantTests(unittest.TestCase):
    def test_ocr_stage_import_rules(self):
        self.assertEqual(stage_violations(), set())

    def test_patterns_name_no_word_but_the_headings(self):
        offenders = [f"{name}:{line} {word!r}" for name, words in pattern_words_by_file().items()
                     for word, line in words.items()
                     if word not in ALLOWED_WORDS and word not in OWED_WORDS.get(name, ())]
        self.assertEqual(offenders, [], WORD_RULE)

    def test_the_word_rule_reads_patterns_built_from_parts(self):
        tree = ast.parse('NAME = "bulan"\nOTHER = ("tahun", "hari")\n'
                         'A = re.compile(rf"\\d+ {NAME}(?:{\'|\'.join(OTHER)})[a-z]+(?P<kata>x)")')
        constants = {node.targets[0].id: node.value for node in tree.body[:2]}
        call = tree.body[2].value
        self.assertEqual(pattern_words(pattern_text(call.args[0], constants)), ["bulan", "tahun", "hari"])

    def test_indra_worker_runs_without_importing_the_package(self):
        worker, = OCR_ROOT.rglob("indra_worker.py")
        imports = {name.split(".")[0] for name in import_names(ast.parse(worker.read_bytes()), OCR_PACKAGE)}
        # OpenCV is already supplied by Indra, and the worker runs by file path.
        self.assertEqual(imports - sys.stdlib_module_names - {"indra_ocr", "cv2"}, set())

    def test_no_accidental_directories_or_archives_are_tracked(self):
        names = [path.as_posix() for path in tracked()]
        self.assertEqual([name for name in names if name.startswith("--")], [])
        self.assertEqual([name for name in names if re.search(r"\.(jsonl\.gz|gz|zip|pdf|png|ppm|sqlite3?|db)$", name)], [])
        self.assertFalse(any(path.name.startswith("--") for path in ROOT.iterdir()))

    def test_no_personal_paths_usernames_or_removed_services_in_code_or_docs(self):
        offenders = []
        for path in [Path("README.md"), Path("AGENTS.md"), Path("pyproject.toml"), *tracked()]:
            if path.suffix in SKIPPED_SUFFIXES or (path.parts[0] not in SCANNED and len(path.parts) > 1):
                continue
            if not (ROOT / path).is_file():
                continue
            text = (ROOT / path).read_text(encoding="utf-8", errors="ignore").lower()
            offenders += [f"{path}: {word}" for word in FORBIDDEN if word in text]
        self.assertEqual(sorted(set(offenders)), [])

    def test_router_ml_data_ships_with_the_package(self):
        from idn_dharmasastra_archive.ocr.judge.ocr_router import DualCharLM, load_router

        data = files("idn_dharmasastra_archive.ocr").joinpath("data")
        lm = DualCharLM.from_dict(json.loads(data.joinpath("char_lm.json").read_text(encoding="utf-8")))
        router = load_router(data.joinpath("router_model.json"))
        self.assertGreater(lm.bits_per_char("Peraturan daerah")["min_bpc"], 0)
        self.assertTrue(0 < router.threshold <= 1)

    def test_relative_markdown_links_resolve(self):
        broken = []
        for document in markdown_files():
            for target in re.findall(r"\]\(([^)\s]+)\)", document.read_text(encoding="utf-8")):
                path = target.split("#")[0]
                if path and not re.match(r"[a-z][a-z0-9+.-]*:", path) and not (document.parent / path).exists():
                    broken.append(f"{document.relative_to(ROOT)} -> {target}")
        self.assertEqual(broken, [])

    def test_agents_file_stays_short_and_points_at_existing_docs(self):
        text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        self.assertLessEqual(len(text.splitlines()), 55)
        self.assertGreaterEqual(len(re.findall(r"\]\(docs/[^)]+\.md\)", text)), 3)

    def test_evaluation_cases_are_distinct_documents(self):
        cases = json.loads((ROOT / "docs/examples/unseen-full-page-eval.json").read_text(encoding="utf-8"))["cases"]
        self.assertEqual(len(cases), 12)
        for key in ("id", "file_id", "bpk_id"):
            self.assertEqual(len({case[key] for case in cases}), len(cases), key)

    def test_colab_runner_pins_the_model_dtype_and_sampling(self):
        source = (ROOT / "scripts/colab_tier3_runner.py").read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn('MODEL_ID = "lightonai/LightOnOCR-2-1B"', source)
        self.assertRegex(source, r'REVISION = "[0-9a-f]{40}"')
        self.assertRegex(source, r'VLLM = "vllm==\d+\.\d+\.\d+"')
        self.assertIn('DEFAULT_DTYPE = "float32"', source)
        self.assertIn('DTYPES = ("float32", "bfloat16")', source)
        self.assertIn("MAX_EDGE = 1540", source)
        self.assertIn("temperature=0.0", source)
        self.assertNotIn("repetition_penalty", source)
        # float16 decodes every token to "!" on a T4, so it is never offered.
        self.assertNotRegex(source.replace('# float16 decodes every token to "!" on a T4', ""), r"(?<!b)float16")


if __name__ == "__main__":
    unittest.main()
