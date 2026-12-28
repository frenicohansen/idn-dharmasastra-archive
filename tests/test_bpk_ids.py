"""Ids of regulations: the numbers BPK prints with a slash (148/PMK.02/2021) and what keeps them
apart from every id that exists."""
import contextlib
import os
import tempfile
import unittest
from pathlib import Path

import yaml

from idn_dharmasastra_archive import archive_bpk, build_release, naming, peraturan_bpk as bpk

ROOT = Path(__file__).resolve().parents[1]


def work(nomor, tahun, jenis="peraturan-menteri-keuangan", region=None, **meta):
    return bpk.work_id({"Nomor": nomor, "Tahun": tahun, **meta}, jenis, region)


@contextlib.contextmanager
def chdir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class SlashNumberTests(unittest.TestCase):
    def test_a_number_with_a_slash_becomes_its_parts_joined_by_hyphens(self):
        self.assertEqual(work("148/PMK.02/2021", "2021"), "peraturan-menteri-keuangan_148-pmk-02-2021_2021")
        self.assertEqual(work("13/2/PBI/2011", "2011", "peraturan-bank-indonesia"), "peraturan-bank-indonesia_13-2-pbi-2011_2011")
        self.assertEqual(work("Nomor HK.03.03/Menkes/631/2014", "2014", "surat-edaran-menteri-kesehatan"),
                         "surat-edaran-menteri-kesehatan_hk-03-03-menkes-631-2014_2014")

    def test_spacing_case_and_accents_do_not_change_the_id(self):
        self.assertEqual(work("148 / PMK.02 / 2021", "2021"), work("148/pmk.02/2021", "2021"))
        self.assertEqual(work("4/Perg/İV/2016", "2016"), "peraturan-menteri-keuangan_4-perg-iv-2016_2016")

    def test_a_regional_id_carries_its_region_and_a_central_one_its_citation(self):
        self.assertEqual(work("12/DPRD/2020", "2020", "perda", "kab-kudus"), "perda-kab-kudus_12-dprd-2020_2020")
        self.assertEqual(work("3/A/2020", "2020", "pp", **{"Bentuk Singkat": "PP"}), "pp_3-a-2020_2020")

    def test_the_id_is_valid_as_an_id_and_as_an_archive_org_name(self):
        for nomor in ("148/PMK.02/2021", "04/PRT/M/2017", "No.4/ 2020/A"):
            doc_id = work(nomor, "2020")
            self.assertEqual(naming.validate_id(doc_id), doc_id)
            self.assertRegex(f"{doc_id}_2_1.docx", r"^[a-z0-9_.-]+$")
            self.assertTrue(naming.REGULATION_RE.match(doc_id), doc_id)

    def test_a_number_that_is_one_part_after_all_cannot_take_a_plain_number_id(self):
        # "12/" would be "12", the id of regulation 12 itself
        for nomor in ("12/", "/12", "/", "//"):
            with self.assertRaisesRegex(ValueError, "^invalid id"):
                work(nomor, "2020")

    def test_too_long_a_number_is_cut_at_a_part_and_closed_by_a_digest_of_the_whole(self):
        jenis = "surat-edaran-menteri-kesehatan"
        long_a = "HK.03.03/Menkes/631/2014/" + "/".join(["tambahan"] * 12)
        long_b = long_a + "/x"
        a, b = work(long_a, "2014", jenis), work(long_b, "2014", jenis)
        self.assertLessEqual(len(a), naming.ID_MAX)
        self.assertNotEqual(a, b)                             # the digest tells them apart
        self.assertEqual(a, work(long_a, "2014", jenis))      # and is the same on every run
        self.assertEqual(naming.validate_id(a), a)
        self.assertRegex(a, r"^surat-edaran-menteri-kesehatan_hk-03-03-menkes-631-2014-tambahan.*-[0-9a-f]{6}_2014$")

    def test_a_type_with_no_room_left_has_no_id(self):
        with self.assertRaisesRegex(ValueError, "^invalid id"):
            work("1/2/3", "2020", "a" * 98)


class PlainNumberTests(unittest.TestCase):
    def test_numbers_without_a_slash_give_the_ids_they_always_gave(self):
        cases = [("4", "uu", "uu_4_2009"), ("Nomor 5", "uu", "uu_5_2009"), ("6 Tahun 2009", "uu", "uu_6_2009"),
                 ("4.a", "uu", "uu_4a_2009"), ("12 A", "uu", "uu_12a_2009"), ("00", "uu", "uu_00_2009")]
        for nomor, jenis, expected in cases:
            self.assertEqual(work(nomor, "2009", jenis, **{"Bentuk Singkat": jenis}), expected)

    def test_other_numbers_the_form_cannot_hold_are_still_invalid(self):
        for nomor in ("4-5", "4_5", "a", ""):
            with self.assertRaisesRegex(ValueError, "^invalid"):
                work(nomor, "2009", "uu")

    def test_the_plain_form_never_has_a_hyphen_and_the_slash_form_always_does(self):
        self.assertEqual(naming.REGULATION_RE.match("uu_12a_2009")["nomor"], "12a")
        self.assertEqual(naming.REGULATION_RE.match("pmk_148-pmk-02-2021_2021")["nomor"], "148-pmk-02-2021")
        self.assertIsNone(naming.REGULATION_RE.match("pmk_148_pmk_2021"))

    def test_a_hyphen_in_the_number_of_an_id_in_the_repository_is_only_a_slash_number_with_its_exact_number(self):
        # the plain ids (everything archived before) have none; a slash id keeps the number it came from
        mapping = ROOT / "data/mapping"
        if not mapping.is_dir():
            self.skipTest("no data/mapping")
        wrong = []
        for p in mapping.rglob("*.yaml"):
            parts = p.stem.split("_")
            if "-" not in parts[1]:
                continue
            entry = yaml.safe_load(p.read_text())
            jenis = p.relative_to(mapping).parts[0]
            nomor = entry.get("bpk_nomor", "")
            region = parts[0][len(jenis) + 1:] if parts[0] != jenis else None
            if "/" not in nomor or "_".join(parts[:3]) != bpk.work_id({"Nomor": nomor, "Tahun": parts[2]}, jenis, region):
                wrong.append(p.stem)
        self.assertEqual(wrong, [])


class TagTests(unittest.TestCase):
    def listing(self, tag):
        return bpk.Listing("/Details/1/x", 1, tag)

    def test_a_number_that_still_has_no_id_gets_a_new_tag(self):
        self.assertEqual(archive_bpk.permanent_tag(ValueError("invalid id 'x_a_2020': ...")), "no-id")
        self.assertEqual(archive_bpk.permanent_tag(ValueError("invalid regulation id 'x'")), "no-id")
        self.assertIsNone(archive_bpk.permanent_tag(ValueError("something else")))

    def test_the_old_tag_is_read_again_and_the_others_are_left_alone(self):
        for tag, left in (("", False), ("invalid-id", False), ("no-id", True), ("no-files", True),
                          ("archive", True), ("rejected", True), ("no-metadata", True)):
            self.assertEqual(archive_bpk.left_alone(self.listing(tag), False), left, tag)
            self.assertFalse(archive_bpk.left_alone(self.listing(tag), True), tag)   # --retry-skipped


class ReleaseTests(unittest.TestCase):
    def test_a_release_line_gives_the_number_as_printed_when_the_id_changed_it(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            folder = Path("data/mapping/peraturan-menteri-keuangan/2021")
            folder.mkdir(parents=True)
            for file_id, extra in (("peraturan-menteri-keuangan_148-pmk-02-2021_2021", "bpk_nomor: 148/PMK.02/2021\n"),
                                   ("peraturan-menteri-keuangan_12_2021", ""),
                                   ("peraturan-menteri-keuangan_148-pmk-02-2021_2021_2", "bpk_nomor: 148/PMK.02/2021\n")):
                (folder / f"{file_id}.yaml").write_text(
                    f"id: {file_id}\nbpk_id: 5\n{extra}bpk_detail_url: u\nbpk_url: u\nbpk_filename: f\n"
                    f"archive_url: https://archive.org/download/i/{file_id}.pdf\nsha256: s\nbytes: 1\n")
            rows = {p.stem: build_release.line(p) for p in folder.glob("*.yaml")}
        slash = rows["peraturan-menteri-keuangan_148-pmk-02-2021_2021"]
        self.assertEqual((slash["nomor"], slash["tahun"], slash["part"]), ("148/PMK.02/2021", 2021, 1))
        self.assertEqual(rows["peraturan-menteri-keuangan_148-pmk-02-2021_2021_2"]["part"], 2)
        self.assertEqual(rows["peraturan-menteri-keuangan_12_2021"]["nomor"], "12")


if __name__ == "__main__":
    unittest.main()
