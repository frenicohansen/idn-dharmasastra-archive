import tempfile
import unittest
from pathlib import Path

from idn_dharmasastra_archive.ocr.judge import file_owner as owner


def law(bpk_id, file_id, title):
    jenis, number, year = owner.identity(file_id)
    return owner.Law(bpk_id, file_id, jenis, number, year, title)


def page(text):
    return {"candidates": {"poppler": {"text": text}, "indra_tiny": {"markdown": text}}}


def title_page(kind, number, year, subject):
    return page(f"{kind}\nNOMOR {number} TAHUN {year}\nTENTANG\n{subject}\nDENGAN RAHMAT TUHAN YANG MAHA ESA\n")


def known_of(*laws, shared=()):
    known = owner.Known(title_word="tahun")
    for item in laws:
        known.laws[item.bpk_id] = item
        known.by_key[(item.jenis, item.number, item.year)].append(item.bpk_id)
    for sha, bpk_ids in shared:
        known.by_sha[sha] = set(bpk_ids)
    return known


THREE = law(1, "perda-kota-sungai-penuh_3_2022", "perda kota sungai penuh no 3 tahun 2022")
FOUR = law(2, "perda-kota-sungai-penuh_4_2022", "perda kota sungai penuh no 4 tahun 2022")
CITY = "PERATURAN DAERAH KOTA SUNGAI PENUH"


class Pairs(unittest.TestCase):
    def test_a_title_is_told_from_a_date_and_a_citation(self):
        text = (f"{CITY}\nNOMOR 3 TAHUN 2022\nTENTANG PAJAK\nSungai Penuh, 6 Desember 2022\n"
                "Undang-Undang Nomor 8 Tahun 1981 tentang Hukum Acara Pidana\n")
        found = owner.pairs(text, None, "tahun")
        self.assertEqual([("3", "2022", 1, True)], [pair for pair in found if pair[3]])
        self.assertIn("8", [pair[0] for pair in found if not pair[3]])

    def test_the_word_a_file_prints_most_between_number_and_year_drops_dates(self):
        text = "NOMOR 3 TAHUN 2022\nNOMOR 4 TAHUN 2022\n6 DESEMBER 2022"
        self.assertEqual("tahun", owner.common_connector([text]))
        self.assertEqual(["3", "4"], [pair[0] for pair in owner.pairs(text, "tahun")])

    def test_leading_zeros_do_not_matter(self):
        self.assertEqual("3", owner.pairs("NOMOR 03 TAHUN 2022", None)[0][0])


class Decide(unittest.TestCase):
    def file(self, *pages, sha="a", **more):
        return {"id": "x", "sha256": sha, "pages": list(pages), **more}

    def test_the_number_and_year_of_the_law_belong_here(self):
        result = owner.decide(self.file(title_page(CITY, 3, 2022, "PAJAK")), THREE)
        self.assertEqual((owner.HERE, None), (result["outcome"], result["belongs_to"]))

    def test_a_file_shared_with_a_law_that_it_prints_belongs_to_that_law(self):
        known = known_of(THREE, FOUR, shared=[("a", [1, 2])])
        file = self.file(title_page(CITY, 4, 2022, "RETRIBUSI"))
        self.assertEqual((owner.OTHER, 2), tuple(owner.decide(file, THREE, known)[key] for key in ("outcome", "belongs_to")))
        self.assertEqual(owner.HERE, owner.decide(file, FOUR, known)["outcome"])

    def test_a_shared_file_that_prints_no_known_law_belongs_to_a_law_we_do_not_know(self):
        known = known_of(THREE, FOUR, shared=[("a", [1, 2])])
        file = self.file(title_page("PERATURAN WALIKOTA SUNGAI PENUH", 47, 2022, "TUNJANGAN"))
        result = owner.decide(file, THREE, known)
        self.assertEqual((owner.OTHER, None), (result["outcome"], result["belongs_to"]))

    def test_a_file_nobody_else_claims_is_never_taken_from_its_law(self):
        known = known_of(THREE)
        file = self.file(title_page(CITY, 2, 2022, "PAJAK"), sha="alone")
        self.assertNotEqual(owner.OTHER, owner.decide(file, THREE, known)["outcome"])

    def test_a_member_of_an_archive_that_prints_another_number_belongs_to_another_law(self):
        known = known_of(THREE)
        file = self.file(title_page("PERATURAN WALIKOTA SUNGAI PENUH", 47, 2022, "TUNJANGAN"), sha="m", inner_path="b/47.pdf")
        self.assertEqual(owner.OTHER, owner.decide(file, THREE, known)["outcome"])

    def test_another_number_with_a_partly_alike_subject_is_still_another_law(self):
        hotel = law(3, "perda-kota-sungai-penuh_3_2022", "perda kota sungai penuh no 3 tahun 2022 tentang pajak hotel")
        member = lambda subject: self.file(title_page("PERATURAN DAERAH KOTA SUNGAI PENUH", 47, 2022, subject),
                                           sha="m", inner_path="b/47.pdf")
        self.assertEqual(owner.OTHER, owner.decide(member("RETRIBUSI PARKIR"), hotel, known_of(hotel))["outcome"])
        self.assertNotEqual(owner.OTHER, owner.decide(member("PAJAK RESTORAN"), hotel, known_of(hotel))["outcome"])

    def test_nothing_printed_cannot_be_told(self):
        result = owner.decide(self.file(page("....\n")), THREE, known_of(THREE))
        self.assertEqual((owner.UNCLEAR, "no_number_and_year_printed"), (result["outcome"], result["reason"]))
        self.assertEqual(owner.UNCLEAR, owner.decide(self.file(), THREE)["outcome"])

    def test_a_misread_number_is_doubt_not_another_law(self):
        file = self.file(page(f"{CITY}\nNOMOR 8 TAHUN 2022\nTENTANG PAJAK\n"))
        self.assertEqual(owner.HERE, owner.decide(file, THREE, known_of(THREE))["outcome"])   # the title fits, nobody else claims it

    def test_either_reading_may_carry_the_number(self):
        poor = {"candidates": {"poppler": {"text": "PERATURAN\nN0M0R 3 TAHLN\n"}, "indra_tiny": {"markdown": f"{CITY}\nNOMOR 3 TAHUN 2022\n"}}}
        self.assertEqual(owner.HERE, owner.decide(self.file(poor), THREE)["outcome"])

    def test_a_file_that_prints_two_laws_covers_both(self):
        known = known_of(THREE, FOUR, shared=[("a", [1, 2])])
        file = self.file(title_page(CITY, 3, 2022, "PAJAK"), page("text\n"), title_page(CITY, 4, 2022, "RETRIBUSI"))
        result = owner.decide(file, THREE, known)
        self.assertEqual((owner.SEVERAL, [2]), (result["outcome"], result["also"]))

    def test_the_same_number_and_year_of_another_type_goes_by_the_title(self):
        bupati = law(3, "perbup-kab-x_19_2023", "perbup kab x no 19 tahun 2023 tentang pajak hotel")
        daerah = law(4, "perda-kab-x_19_2023", "perda kab x no 19 tahun 2023 tentang retribusi parkir")
        known = known_of(bupati, daerah, shared=[("a", [3, 4])])
        file = self.file(title_page("PERATURAN DAERAH KABUPATEN X", 19, 2023, "RETRIBUSI PARKIR"))
        self.assertEqual(owner.OTHER, owner.decide(file, bupati, known)["outcome"])
        self.assertEqual(owner.HERE, owner.decide(file, daerah, known)["outcome"])


class Mapping(unittest.TestCase):
    def test_known_reads_the_laws_and_the_files_they_share(self):
        with tempfile.TemporaryDirectory() as folder:
            for bpk_id, number in ((1, 3), (2, 4)):
                path = Path(folder, "perda", f"{bpk_id}.yaml")
                path.parent.mkdir(exist_ok=True)
                path.write_text(f"id: perda-kota-sungai-penuh_{number}_2022\nbpk_id: {bpk_id}\n"
                                f"bpk_detail_url: https://x/Details/{bpk_id}/perda-kota-sungai-penuh-no-{number}-tahun-2022\n"
                                "sha256: abc\n")
            known = owner.Known.load(Path(folder))
        self.assertEqual({1, 2}, known.by_sha["abc"])
        self.assertEqual("perda kota sungai penuh no 4 tahun 2022", known.laws[2].title)
        self.assertEqual([1], known.by_key[("perda-kota-sungai-penuh", "3", "2022")])
        self.assertEqual("tahun", known.title_word)


if __name__ == "__main__":
    unittest.main()
