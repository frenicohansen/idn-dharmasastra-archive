import json
import unittest
from pathlib import Path

from idn_dharmasastra_archive.ocr.read import second_reader as second

try:
    import numpy
    import onnxruntime  # noqa: F401
except ImportError:   # they come with indra-ocr, not with the project environment
    numpy = None


class Numbers(unittest.TestCase):
    def test_digit_runs_keep_their_separators(self):
        self.assertEqual(["12", "3"], second.numbers("Pasal 12 ayat (3)"))
        self.assertEqual(["1.250.000,50"], second.numbers("sebesar Rp1.250.000,50"))
        self.assertEqual(["7", "74"], second.numbers("No 7/Pd/74"))

    def test_spaces_around_a_slash_between_digits_do_not_split_a_number(self):
        self.assertEqual(second.numbers("Nomor 061/16/1985"), second.numbers("Nomor 061 / 16 /1985"))

    def test_letters_that_look_like_digits_are_folded_only_inside_a_number(self):
        self.assertEqual(["2023", "5"], second.numbers("LEMBARAN NEGARA 2O23 Nomor 5"))
        self.assertEqual(second.numbers("Pasal 15"), second.numbers("Pasal l5"))
        self.assertEqual([], second.numbers("Pasal Satu OBSESI"))

    def test_numerals_count_at_a_line_end_start_or_beside_a_slash(self):
        self.assertEqual(["XII"], second.numbers("Daerah Tingkat XII"))
        self.assertIn("IV", second.numbers("SK/IV/1995"))
        self.assertEqual(["II"], second.numbers("II. KETENTUAN"))
        self.assertEqual([], second.numbers("Peraturan yang mengatur DI daerah itu"))
        self.assertEqual([], second.numbers("tentang Tingkat Pertama"))

    def test_only_lines_with_a_number_are_sent(self):
        self.assertTrue(second.wants_second_reading("Tahun 1974"))
        self.assertTrue(second.wants_second_reading("III"))
        self.assertFalse(second.wants_second_reading("Dengan Rahmat Tuhan Yang Maha Esa"))

    def test_same_numbers_ignores_everything_but_the_numbers(self):
        self.assertTrue(second.same_numbers("Nomor 5 Tahun 1974 tentang Pokok", "Nomor 5 Tahun 1974 tentang Pokck"))
        self.assertFalse(second.same_numbers("Nomor 5 Tahun 1974", "Nomor 5 Tahun 1914"))
        self.assertFalse(second.same_numbers("SK/XII/1993", "SK/XI/1993"))
        self.assertFalse(second.same_numbers("SK/I/1995", "SK//1995"))

    def test_same_numbers_ignores_spacing_and_raised_digits_that_change_no_number(self):
        for first, second_text in (("BAB V..", "BABV..."), ("BAB II..", "BAB II.. ."), ("2.000 Km2", "2.000 Km²"),
                                   ("Definisi Umum37", "Definisi Umum³⁷"), ("(D) instrumen", "(D)instrumen")):
            self.assertTrue(second.same_numbers(first, second_text), first)
        for first, second_text in (("51 1.4.", "511.4."), ("10² orang", "102 orang"), ("BAB V", "BAB IV"),
                                   ("LAMPIRAN III", "LAMPIRAN HII"), ("penundaan;56", "penundaan;58")):
            self.assertFalse(second.same_numbers(first, second_text), first)


class Disagreements(unittest.TestCase):
    lines = [{"text": "Nomor 5 Tahun 1974"}, {"text": "Dengan ini"}, {"text": "SK/XII/1993"}]

    def test_names_the_line_and_both_readings(self):
        found = second.disagreements(self.lines, {"0": {"text": "Nomor 5 Tahun 1974"}, "2": {"text": "SK/XIV/1993"}})
        self.assertEqual([2], [d["line"] for d in found])
        self.assertEqual(("SK/XII/1993", "SK/XIV/1993"), (found[0]["indra"], found[0]["second"]))
        self.assertIn("XII", found[0]["indra_numbers"])
        self.assertIn("XIV", found[0]["second_numbers"])

    def test_agreement_gives_nothing_and_keys_may_be_numbers(self):
        self.assertEqual([], second.disagreements(self.lines, {0: {"text": "Nomor 5 Tahun 1974"}}))


@unittest.skipIf(numpy is None, "numpy and onnxruntime are not installed")
class Images(unittest.TestCase):
    BOX = [40, 50, 200, 90]

    class Reader:
        """Reads "Pasal 1" where the line's ink is in the crop and noise elsewhere."""
        def __init__(self):
            self.pages = 0

        def read(self, crops):
            self.pages += 1
            return [("Pasal 1", 0.9) if (crop == 0).mean() > 0.5 and crop.min(axis=0).max() == 255 else ("4Z", 0.9)
                    for crop in crops]

    def page(self):
        gray = numpy.full((400, 300), 255, dtype=numpy.uint8)
        gray[50:90, 40:200] = 0
        return gray

    def read(self, gray):
        reader = self.Reader()
        return second.read_page(reader, gray, [{"text": "Pasal 1", "box": self.BOX}]), reader.pages

    def test_a_page_whose_boxes_hold_the_ink_is_read_once_as_it_lies(self):
        self.assertEqual(({0: {"text": "Pasal 1", "conf": 0.9}}, 1), self.read(self.page()))

    def test_a_page_stored_in_a_quarter_turned_frame_is_turned(self):
        turned = numpy.ascontiguousarray(numpy.rot90(self.page(), 1))
        self.assertEqual("Pasal 1", self.read(turned)[0][0]["text"])

    def test_more_ink_in_a_turned_frame_does_not_turn_an_upright_page(self):
        gray = self.page()
        gray[50:90, 40:60] = 255                  # the line does not fill its box
        gray[40:201, 200:260] = 0                 # a dark block where a turned frame puts the box
        self.assertEqual(2, len(second.frames(gray, [{"text": "Pasal 1", "box": self.BOX}])))
        self.assertEqual("Pasal 1", self.read(gray)[0][0]["text"])

    def test_a_box_that_ends_before_it_starts_leaves_only_its_own_line_out(self):
        lines = [{"text": "Pasal 1", "box": self.BOX}, {"text": "1", "box": [290, 60, 260, 90]}]
        self.assertEqual({0: {"text": "Pasal 1", "conf": 0.9}}, second.read_page(self.Reader(), self.page(), lines))
        self.assertEqual({}, second.read_page(self.Reader(), self.page(), lines[1:]))

    def test_a_page_that_cannot_be_upright_is_tried_in_both_sideways_frames(self):
        lines = [{"text": "Pasal 1", "box": [10, 50, 390, 90]}]      # wider than the page as it lies
        gray = numpy.full((400, 300), 255, dtype=numpy.uint8)
        gray[10:390, 50:90] = 0
        self.assertEqual([(300, 400)] * 2, [frame.shape for frame in second.frames(gray, lines)])

    def test_crop_is_clipped_to_the_page(self):
        crop = second.crop_line(numpy.zeros((100, 200), dtype=numpy.uint8), [190, 90, 199, 99])
        self.assertEqual((10 + 4, 10 + 8), crop.shape)

    def test_alphabet_file_is_a_list_of_strings(self):
        characters = json.loads(Path(second.CHARACTERS).read_text(encoding="utf-8"))
        self.assertTrue(all(isinstance(c, str) for c in characters))


if __name__ == "__main__":
    unittest.main()
