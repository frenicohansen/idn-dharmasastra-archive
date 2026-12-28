"""Structural rules for the repository, checked from the files themselves."""
import ast
import json
import re
import subprocess
import unittest
from importlib.resources import files
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("/home/" + "frenico", "sql" + "zeus", "kag" + "gle")
# Code and docs only. data/ holds mapping YAML and listings, not prose.
SCANNED = ("src", "scripts", "tests", "docs")
SKIPPED_SUFFIXES = {".pyc", ".png", ".pdf", ".zip", ".gz"}


def tracked():
    try:
        listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        raise unittest.SkipTest("not a git checkout")
    return [Path(name) for name in listing.stdout.split("\0") if name]


def markdown_files():
    return [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").glob("*.md"))]


class RepositoryInvariantTests(unittest.TestCase):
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

    def test_router_lexicon_data_ships_with_the_package(self):
        data = files("idn_dharmasastra_archive.ocr").joinpath("data")
        for name in ("id_legal_lexicon.txt", "id_legal_roots.txt"):
            self.assertGreater(len(data.joinpath(name).read_text(encoding="utf-8").split()), 100, name)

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
