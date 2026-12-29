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
# Assign the flat modules by their eventual home until they have moved.
FLAT_STAGE = {
    "sources": "sources", "record": "record", "convert": "convert", "evaluate": "evaluate",
    "indra_worker": "read", "guided_reading": "read", "office": "read", "office_odf": "read",
    "second_reader": "read", "orientation": "read", "ruled_tables": "read", "page_facts": "read",
    "router_ml": "judge", "native_ml": "judge", "vlm_guard": "judge", "file_owner": "judge",
    "reading_order": "structure", "heading_model": "structure", "structure": "structure",
    "tables": "structure", "dataset_text": "structure",
    "export": "publish", "search": "publish", "dataset": "publish",
    "tiered": "run", "state": "run", "archive_run": "run", "colab_run": "run",
    "historical_perda": "run", "records_pass": "run",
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
# Remove an entry when its dependency is moved to the owning stage.
STAGE_EXCEPTIONS = {
    ("dataset_text", "native_ml"),
    ("dataset_text", "state"),
    ("dataset_text", "tiered"),
    ("export", "tiered"),
    ("file_owner", "state"),
    ("office_odf", "tables"),
    ("ruled_tables", "tables"),
    ("search", "state"),
    ("sources", "office"),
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
        self.assertEqual(stage_violations(), STAGE_EXCEPTIONS)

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
        from idn_dharmasastra_archive.ocr.router_ml import DualCharLM, load_router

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
