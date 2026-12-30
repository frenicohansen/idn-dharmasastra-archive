"""Check that build-dataset output matches docs/dataset/schema.json."""

import contextlib
import csv
import gzip
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from idn_dharmasastra_archive.ocr.judge import mixed
from idn_dharmasastra_archive.ocr.publish import dataset
from idn_dharmasastra_archive.ocr.read import guided_reading
from test_dataset import FILL, digital, plain, record, scanned

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "docs/dataset/schema.json"
SHA = "a" * 64


def resolve(ref: str, root: dict) -> dict:
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported $ref: {ref}")
    node = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def matches_type(value, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    raise ValueError(f"unknown JSON Schema type: {expected}")


def validate(value, schema: dict, root: dict, path: str = "$") -> list[str]:
    """Validate a JSON value against the subset of Draft 2020-12 used by docs/dataset/schema.json."""
    if "$ref" in schema:
        schema = resolve(schema["$ref"], root)
    errors: list[str] = []
    if "oneOf" in schema:
        passed = sum(not validate(value, branch, root, path) for branch in schema["oneOf"])
        if passed != 1:
            errors.append(f"{path}: expected exactly 1 matching oneOf branch, got {passed}")
        return errors
    if "type" in schema:
        allowed = [schema["type"]] if isinstance(schema["type"], str) else schema["type"]
        if not any(matches_type(value, name) for name in allowed):
            errors.append(f"{path}: expected type {allowed}, got {type(value).__name__}")
            return errors
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: length {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: length {len(value)} > maxItems {schema['maxItems']}")
        if "items" in schema:
            for index, item in enumerate(value):
                errors.extend(validate(item, schema["items"], root, f"{path}[{index}]"))
    if isinstance(value, dict):
        for key in schema.get("required", ()):
            if key not in value:
                errors.append(f"{path}: missing required key {key!r}")
        properties = schema.get("properties", {})
        patterns = [(re.compile(pat), sub) for pat, sub in schema.get("patternProperties", {}).items()]
        additional = schema.get("additionalProperties", True)
        for key, child in value.items():
            matched = False
            if key in properties:
                matched = True
                errors.extend(validate(child, properties[key], root, f"{path}.{key}"))
            for pattern, sub in patterns:
                if pattern.search(key):
                    matched = True
                    errors.extend(validate(child, sub, root, f"{path}.{key}"))
            if not matched:
                if additional is False:
                    errors.append(f"{path}: unknown key {key!r}")
                elif isinstance(additional, dict):
                    errors.extend(validate(child, additional, root, f"{path}.{key}"))
    return errors


class DatasetSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    def setUp(self):
        self.cwd = Path.cwd()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, self.cwd)
        self.root = Path(folder.name)
        os.chdir(self.root)
        dataset.facts_of.cache_clear()
        self.addCleanup(dataset.facts_of.cache_clear)

    def save_record(self, bpk_id: int, content: dict) -> None:
        path = self.root / "run/regulations" / f"{bpk_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")

    def write_mapping(self, rel: str, file_id: str, bpk_id: int, sha256: str, slug: str) -> None:
        path = self.root / "data/mapping" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"id: {file_id}\nbpk_id: {bpk_id}\nsha256: {sha256}\n"
            f"bpk_detail_url: https://peraturan.bpk.go.id/Details/{bpk_id}/{slug}\n",
            encoding="utf-8",
        )

    def build_sample_dataset(self) -> tuple[list[dict], list[dict]]:
        # 1. Born-digital UU with BPK facts (relations + court_rulings), opening, structure,
        # missing_chapters, digital layout table, furniture removals, hyphens, furniture-only page, unread page.
        uu_p1 = "\n".join((
            "                    PRESIDEN",
            "               REPUBLIK INDONESIA",
            "                      - 1 -",
            "",
            "         UNDANG-UNDANG NOMOR 10 TAHUN 2005",
            "                  TENTANG CONTOH",
            "",
            "Menimbang : a. bahwa undang-",
            "               undang ini mengatur contoh;",
            "            b. bahwa perlu menetapkan undang-undang;",
            "Mengingat : 1. Pasal 5 Undang-Undang Dasar 1945;",
            "Menetapkan : UNDANG-UNDANG TENTANG CONTOH.",
            "",
            "                    BAB I",
            "               KETENTUAN UMUM",
            "",
            "                    Pasal 1",
            "(1) Peraturan ini mengatur contoh di wilayah negara.",
            "a. contoh pertama;",
            "b. contoh kedua.",
            "                                        Pasal 2 ...",
        ))
        uu_p2 = "\n".join((
            "                    PRESIDEN",
            "               REPUBLIK INDONESIA",
            "                      - 2 -",
            "",
            "                    BAB III",
            "                  TARIF",
            "",
            "                    Pasal 2",
            "No    Uraian tarif retribusi      Satuan       Besaran",
            "1     Pelayanan pasar             per hari     12.000",
            "2     Pelayanan parkir            per jam      13.500",
            "3     Pelayanan terminal          per bulan    14.250",
            "4     Pelayanan pemakaman         per makam    15.750",
        ))
        uu_p3 = "\n".join((
            "                    PRESIDEN",
            "               REPUBLIK INDONESIA",
            "                      - 3 -",
            "",
            "                   PENJELASAN",
            "                    Pasal 1",
            "Cukup jelas.",
        ))
        uu_p4 = "                      - 4 -"   # furniture-only page -> start=None, end=None
        uu_p5 = ""                             # unread page
        uu_rec = record(
            digital(1, uu_p1), digital(2, uu_p2), digital(3, uu_p3), digital(4, uu_p4), digital(5, uu_p5),
            bpk_id=10, file_id="uu_10_2005",
        )
        uu_rec["files"][0]["sha256"] = "sha10"
        self.save_record(10, uu_rec)
        self.write_mapping("uu/2005/uu_10_2005.yaml", "uu_10_2005", 10, "sha10", "uu-no-10-tahun-2005-tentang-contoh")

        Path("data/facts").mkdir(parents=True, exist_ok=True)
        Path("data/facts/uu.jsonl").write_text(json.dumps({
            "bpk_id": 10,
            "path": "/Details/10/uu-no-10-tahun-2005",
            "read_at": "2026-12-29T00:00:00+00:00",
            "meta": {
                "Judul": "Undang-undang (UU) Nomor 10 Tahun 2005 tentang Contoh",
                "T.E.U.": "Indonesia, Pemerintah Pusat",
                "Tanggal Penetapan": "10 Mei 2005",
                "Tanggal Pengundangan": "10 Mei 2005",
                "Tanggal Berlaku": "10 Mei 2005",
                "Sumber": "LN.2005/NO.10",
                "Status": "Berlaku",
            },
            "relations": {
                "Mencabut": [
                    {"bpk_id": 9, "citation": "UU No. 9 Tahun 1990", "tentang": "Contoh Lama"},
                    {"bpk_id": None, "citation": "Ordonansi 1930", "note": "Sebagian"},
                ],
            },
            "uji_materi": [
                {"putusan": "Putusan MK No. 1/PUU/2006", "url": "/Details/999/mk-1", "amar": "Menolak permohonan"},
            ],
        }) + "\n", encoding="utf-8")

        # 2. Scanned PP with structured table, indra_tiny_lm (changed_words), indra_mixed (disputed_digits),
        # second_reading with disagreement, lightonocr_2_1b, script_reader (readable + unread).
        cells = [("No", "Uraian", "Tarif"), ("1", "Parkir", "2.000"), ("2", "Pasar", "3.000")]
        t_lines = [(cell, 100 + 700 * c, 200 + 100 * r, 400 + 700 * c)
                   for r, row in enumerate(cells) for c, cell in enumerate(row)]
        t_markup = "<table>" + "".join(
            "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in cells) + "</table>"
        pp_p1 = scanned(1, [("Table", t_markup, t_lines)])

        lines_lm = [
            ("Setiap orang waji membayar pajak sebesar 15 persen.", 100, 100, 1500),
            ("Pasal 3 berlaku sejak 1 Januari 1999.", 100, 160, 1500),
        ]
        pp_p2 = scanned(2, [plain(lines_lm)])
        raw2 = pp_p2["candidates"]["indra_tiny"]
        edit2 = {"line": 0, "token": 2, "box": raw2["lines"][0]["box"], "old": "waji", "new": "wajib",
                 "min_p": 0.9, "support_p": 0.8}
        pp_p2["candidates"]["indra_tiny_lm"] = guided_reading.apply_edits(raw2, [edit2], SHA)
        pp_p2["second_reading"] = {
            "engine": "pp_ocrv5_latin_mobile", "model_sha256": "abc",
            "lines": {"1": {"text": "Pasal 3 berlaku sejak 1 Januari 1998.", "conf": 0.95}},
        }

        pp_p3 = scanned(3, [plain(lines_lm)])
        raw3 = pp_p3["candidates"]["indra_tiny"]
        found3 = mixed.edits(raw3["lines"], ["Setiap orang wajib membayar pajak sebesar 15 persen.",
                                             "Pasal 3 berlaku sejak 1 Januari 1999."])
        dispute3 = {
            "line": 1, "box": raw3["lines"][1]["box"], "stock": raw3["lines"][1]["text"],
            "mixed": "Pasal 3 berlaku sejak 1 Januari 1989.", "words": [["1999.", "1989."]],
            "second": "Pasal 3 berlaku sejak 1 Januari 1989.", "taken": True,
        }
        pp_p3["candidates"]["indra_mixed"] = {
            **guided_reading.rewrite(raw3, {0: found3}, SHA),
            "recognizer_sha256": mixed.RECOGNIZER_SHA256,
            "disputed": [dispute3],
        }

        pp_p4 = scanned(4, [plain([("Teks VLM yang bersih.", 100, 100, 900)])])
        pp_p4["selected_engine"] = "lightonocr_2_1b"
        pp_p4["candidates"]["lightonocr_2_1b"] = {"text": "Teks VLM yang bersih."}

        pp_p5 = scanned(5, [plain([("noise", 100, 100, 400)])], status="needs_review")
        pp_p5["selected_engine"] = "script_reader"
        pp_p5["candidates"]["script_reader"] = {
            "text": "Статья 1 Договора", "script": "cyrillic", "reader": "pp_ocrv5_cyrillic", "conf": 0.96,
        }

        pp_p6 = scanned(6, [plain([("noise", 100, 100, 400)])], status="needs_review")
        pp_p6["selected_engine"] = None
        pp_p6["candidates"]["script_reader"] = {
            "text": "", "script": "georgian", "reader": "tesseract_kat", "conf": 0.40,
        }

        pp_p7 = scanned(7, [plain([
            ("Pasal 9", 1100, 1000, 1310),
            ("Peraturan ini berlaku sejak tanggal diundangkan.", 340, 1120, 1850),
            ("Ditetapkan di Jakarta pada tanggal 19 Mei 1980", 560, 1700, 1900),
            ("PRESIDEN REPUBLIK INDONESIA,", 560, 1800, 1800),
            ("NAMA PENANDATANGAN", 700, 2070, 1250),
            ("LEMBARAN NEGARA REPUBLIK INDONESIA TAHUN 1980 NOMOR 40", 250, 2300, 2100),
            ("Salinan sesuai dengan aslinya", 550, 2590, 1200),
            ("KEMENTERIAN SEKRETARIAT NEGARA", 430, 2660, 1320),
            ("REPUBLIK INDONESIA", 520, 2730, 1100),
            ("Nama Pejabat Penyalin", 480, 2940, 950),
        ])])
        pp_p7["pdf_facts_v1"] = {"size": "595 842 0", "ink": "0" * 158 + "3" + "0" * 33,
                                "ink_all": 0.04, "ink_out": 0.001, "rules": {"h": [], "v": []}}
        pp_rec = record(pp_p1, pp_p2, pp_p3, pp_p4, pp_p5, pp_p6, pp_p7, bpk_id=20, file_id="pp_20_1980")
        pp_rec["files"][0]["sha256"] = "sha20"
        self.save_record(20, pp_rec)

        # 3. Regional Perda with file ownership: belongs_here + belongs_to_another_law (files_of_other_laws + left_out),
        # plus a regulation whose every file belongs to another law, plus covers_several_laws.
        self.write_mapping("perda-kab-kudus/2026/perda-kab-kudus_5_2026.yaml",
                           "perda-kab-kudus_5_2026", 30, "sha30", "perda-kab-kudus-no-5-tahun-2026-pajak")
        self.write_mapping("perda-kab-kudus/2026/perda-kab-kudus_5_2026_2.yaml",
                           "perda-kab-kudus_5_2026_2", 30, "sha31", "perda-kab-kudus-no-5-tahun-2026-pajak")
        self.write_mapping("perda-kab-kudus/2026/perda-kab-kudus_6_2026.yaml",
                           "perda-kab-kudus_6_2026", 31, "sha31", "perda-kab-kudus-no-6-tahun-2026-cukai")
        self.write_mapping("perda-kab-kudus/2026/perda-kab-kudus_7_2026.yaml",
                           "perda-kab-kudus_7_2026", 32, "sha31", "perda-kab-kudus-no-7-tahun-2026-retribusi")
        self.write_mapping("perda-kab-kudus/2026/perda-kab-kudus_8_2026.yaml",
                           "perda-kab-kudus_8_2026", 33, "sha33", "perda-kab-kudus-no-8-tahun-2026-pasar")
        self.write_mapping("perda-kab-kudus/2026/perda-kab-kudus_9_2026.yaml",
                           "perda-kab-kudus_9_2026", 34, "sha33", "perda-kab-kudus-no-9-tahun-2026-parkir")

        perda_own = record(
            digital(1, f"PERATURAN DAERAH KABUPATEN KUDUS\nNOMOR 5 TAHUN 2026\nTENTANG PAJAK\n\nPasal 1\n{FILL}."),
            bpk_id=30, file_id="perda-kab-kudus_5_2026",
        )
        perda_other = record(
            digital(1, "PERATURAN DAERAH KABUPATEN KUDUS\nNOMOR 6 TAHUN 2026\nTENTANG CUKAI\n\nPasal 1\nIsi cukai."),
            bpk_id=30, file_id="perda-kab-kudus_5_2026_2",
        )
        perda_own["files"][0]["sha256"] = "sha30"
        perda_own["files"].append({**perda_other["files"][0], "sha256": "sha31", "part": 2})
        self.save_record(30, perda_own)

        # Every file belongs to another law (bpk_id 32 holds bpk_id 31's file -> empty text, pages=[])
        perda_empty = record(
            digital(1, "PERATURAN DAERAH KABUPATEN KUDUS\nNOMOR 6 TAHUN 2026\nTENTANG CUKAI\n"),
            bpk_id=32, file_id="perda-kab-kudus_7_2026",
        )
        perda_empty["files"][0]["sha256"] = "sha31"
        self.save_record(32, perda_empty)

        # Covers several laws (owner.also present)
        perda_both = record(
            digital(1, "PERATURAN DAERAH KABUPATEN KUDUS\nNOMOR 8 TAHUN 2026\nTENTANG PASAR\n"),
            digital(2, "PERATURAN DAERAH KABUPATEN KUDUS\nNOMOR 9 TAHUN 2026\nTENTANG PARKIR\n"),
            bpk_id=33, file_id="perda-kab-kudus_8_2026",
        )
        perda_both["files"][0]["sha256"] = "sha33"
        self.save_record(33, perda_both)

        with contextlib.redirect_stdout(io.StringIO()):
            status = dataset.main(["out", "run"])
        self.assertEqual(0, status)

        regs, pages = [], []
        for path in sorted((self.root / "out/regulations").glob("*.jsonl.gz")):
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                regs.extend(json.loads(line) for line in stream)
        for path in sorted((self.root / "out/pages").glob("*.jsonl.gz")):
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                pages.extend(json.loads(line) for line in stream)
        return regs, pages

    def test_published_regulations_and_pages_match_schema(self):
        regs, pages = self.build_sample_dataset()
        self.assertEqual(5, len(regs))
        self.assertGreaterEqual(len(pages), 14)

        with (self.root / "out/index.csv").open(encoding="utf-8", newline="") as stream:
            header = next(csv.reader(stream))
        self.assertEqual(list(dataset.COLUMNS), header)

        reg_schema = self.schema["$defs"]["regulation"]
        page_schema = self.schema["$defs"]["page"]

        for reg in regs:
            with self.subTest(regulation=reg["id"]):
                self.assertEqual([], validate(reg, reg_schema, self.schema))
                self.assertEqual([], validate(reg, self.schema, self.schema))
        for page in pages:
            with self.subTest(page=page["id"]):
                self.assertEqual([], validate(page, page_schema, self.schema))
                self.assertEqual([], validate(page, self.schema, self.schema))

        # Confirm the built sample exercised optional keys that real datasets carry.
        self.assertTrue(any("files_of_other_laws" in reg for reg in regs))
        self.assertTrue(any(f.get("owner", {}).get("also") for reg in regs for f in reg["files"]))
        self.assertTrue(any(reg["text"] == "" and reg["pages"] == [] for reg in regs))
        self.assertTrue(any(p.get("left_out") == "belongs_to_another_law" for p in pages))
        self.assertTrue(any(p["changed_words"] for p in pages))
        self.assertTrue(any(p["disputed_digits"] for p in pages))
        self.assertTrue(any(p["second_reading"] and p["second_reading"]["disagreements"] for p in pages))
        page = next(p for p in pages if p["id"] == "pp_20_1980:p2")
        law = next(reg for reg in regs if reg["id"] == page["regulation"])
        summary = next(p for p in law["pages"] if p["page"] == 2)
        self.assertEqual(page["doubts"], summary["doubts"])
        dispute = next(mark for mark in page["doubts"] if mark["reason"] == "two_readers_disagree_on_a_number")
        self.assertIn("1 Januari 1999", law["text"][dispute["start"]:dispute["end"]])
        self.assertEqual([100, 160, 1500, 200], dispute["box"])
        closing = next(p for p in pages if p["id"] == "pp_20_1980:p7")
        self.assertIn({"text": "Nama Pejabat Penyalin", "why": "copy_certification"}, closing["removed"])
        self.assertIn("NAMA PENANDATANGAN", law["text"])
        self.assertIn("LEMBARAN NEGARA REPUBLIK INDONESIA TAHUN 1980 NOMOR 40", law["text"])
        self.assertNotIn("Nama Pejabat Penyalin", law["text"])

    def test_schema_rejects_changed_fields(self):
        regs, pages = self.build_sample_dataset()
        reg = json.loads(json.dumps(regs[0]))
        page = json.loads(json.dumps(pages[0]))
        reg_schema = self.schema["$defs"]["regulation"]
        page_schema = self.schema["$defs"]["page"]

        # Removing a required key fails.
        missing_reg = {k: v for k, v in reg.items() if k != "missing_chapters"}
        self.assertTrue(validate(missing_reg, reg_schema, self.schema))
        missing_page = {k: v for k, v in page.items() if k != "doubts"}
        self.assertTrue(validate(missing_page, page_schema, self.schema))

        # Adding an unknown key fails (top-level and nested).
        extra_reg = {**reg, "unexpected_field": 1}
        self.assertTrue(validate(extra_reg, reg_schema, self.schema))
        extra_bpk = {**reg, "bpk": {**reg["bpk"], "abstract": "should not exist"}}
        self.assertTrue(validate(extra_bpk, reg_schema, self.schema))
        extra_page = {**page, "extra_flag": True}
        self.assertTrue(validate(extra_page, page_schema, self.schema))

        # Changing a field type fails (including bool vs int).
        wrong_type = {**reg, "year": "2005"}
        self.assertTrue(validate(wrong_type, reg_schema, self.schema))
        bool_as_int = {**reg, "quality": {**reg["quality"], "pages": True}}
        self.assertTrue(validate(bool_as_int, reg_schema, self.schema))

        # Invalid enum value fails.
        bad_quality = {**page, "quality": "verified"}
        self.assertTrue(validate(bad_quality, page_schema, self.schema))
        bad_doubt = {**page, "doubts": [{"reason": "invented_doubt_reason", "start": None, "end": None, "box": None}]}
        self.assertTrue(validate(bad_doubt, page_schema, self.schema))
        old_doubt = {**page, "doubts": ["reader_check"]}
        self.assertTrue(validate(old_doubt, page_schema, self.schema))


if __name__ == "__main__":
    unittest.main()
