import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr.convert import readings as conversion
from idn_dharmasastra_archive.ocr.convert import pass_jobs as pagejobs
from idn_dharmasastra_archive.ocr.read import orientation as turn

try:
    import cv2  # noqa: F401
    import numpy
except ImportError:   # they come with indra-ocr, not with the project environment
    numpy = None

LATIN = "Pasal 1 Dalam peraturan ini yang dimaksud dengan daerah adalah daerah kabupaten dan kota"


def lines(text=LATIN, conf=0.95, count=3, box=(40, 20, 400, 60)):
    return [{"text": text, "conf": conf, "box": list(box)} for _ in range(count)]


def page(rotation=0, skew=0.0, vertical=False):
    class Page:
        pass
    result = Page()
    result.rotation, result.skew, result.vertical = rotation, skew, vertical
    return result


def stored(rotation=90, by="indra", skew=0.0, vertical=False):
    return {"rotation": rotation, "skew": skew, "vertical": vertical, "by": by}


class Values(unittest.TestCase):
    def test_what_indra_reports_is_kept_as_it_is(self):
        self.assertEqual(turn.report(page(270, -1.5)), {"rotation": 270, "skew": -1.5, "vertical": False, "by": "indra"})

    def test_only_a_quarter_turn_and_a_known_source_can_be_stored(self):
        self.assertIsNone(turn.invalid(stored()))
        self.assertIsNone(turn.invalid(stored(0, "boxes", None, None)))
        for bad in (None, {}, stored(45), stored(True), stored(by="guess"), stored(skew="x"), stored(vertical=1),
                    {**stored(), "extra": 1}):
            self.assertIsNotNone(turn.invalid(bad), bad)

    def test_script_share_counts_letters_of_the_latin_script_only(self):
        self.assertEqual(turn.latin_share("Pasal 12, ayat (3)"), (1.0, 9))
        share, latin = turn.latin_share("条約 第一条 Pasal")
        self.assertEqual(latin, 5)
        self.assertEqual(share, 0.5)
        self.assertEqual(turn.latin_share("12 345 ... 6"), (0.0, 0))


@unittest.skipIf(numpy is None, "numpy and OpenCV are not installed")
class Frames(unittest.TestCase):
    def page(self, wide=1200, high=800):
        """A page with three dark text-line bands at the top left."""
        gray = numpy.full((high, wide), 255, dtype=numpy.uint8)
        for top in (100, 160, 220):
            gray[top:top + 30, 80:700] = 0
        return gray

    def boxes(self):
        return [{"text": LATIN, "conf": 0.95, "box": [80, top, 700, top + 30]} for top in (100, 160, 220)]

    def test_boxes_on_the_page_as_it_lies_give_no_turn(self):
        turns, margin = turn.quarter_turns(self.page(), self.boxes())
        self.assertEqual(turns, 0)
        self.assertGreater(margin, 1.25)

    def test_a_page_stored_in_a_quarter_turned_frame_is_found(self):
        gray = self.page()
        for rotation in (90, 270):   # the content of the PDF page lies turned by this much, counter-clockwise
            lying = numpy.ascontiguousarray(numpy.rot90(gray, rotation // 90))
            turns, margin = turn.quarter_turns(lying, self.boxes())
            self.assertEqual(90 * turns, rotation)
            self.assertGreater(margin, 1.25)
            self.assertEqual(turn.derive(lying, self.boxes())["rotation"], rotation)

    def test_boxes_that_reach_over_the_edge_speak_against_a_frame(self):
        gray = numpy.full((800, 1200), 255, dtype=numpy.uint8)
        gray[100:130, 80:1180] = 0
        lying = numpy.ascontiguousarray(numpy.rot90(gray, 1))   # 800 wide: the box reaches over its edge
        lying[100:130, 80:800] = 0                             # what is left of the box there is as dark as the line
        self.assertEqual(turn.derive(lying, [{"text": LATIN, "conf": 0.95, "box": [80, 100, 1180, 130]}])["rotation"], 90)

    def test_boxes_that_hold_no_more_ink_in_one_frame_name_no_turn(self):
        blank = numpy.full((800, 1200), 255, dtype=numpy.uint8)   # no ink anywhere: every frame scores the same
        self.assertEqual(turn.derive(blank, self.boxes())["rotation"], 0)
        shown_through = self.page()
        shown_through[:, :] = 90   # grey paper: every box is full of "ink"
        self.assertEqual(turn.derive(shown_through, self.boxes())["rotation"], 0)

    def test_the_gpu_render_is_turned_upright_in_place_and_an_upright_one_is_not_touched(self):
        import cv2
        gray = self.page()
        with tempfile.TemporaryDirectory() as directory:
            sideways, upright = Path(directory) / "a.png", Path(directory) / "b.png"
            cv2.imwrite(str(sideways), numpy.ascontiguousarray(numpy.rot90(gray, 1)))   # a quarter turn counter-clockwise
            cv2.imwrite(str(upright), gray, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            before = upright.read_bytes()
            done = pagejobs.turn_upright(sideways, {"orientation": stored(90), "indra": {"lines": self.boxes()}},
                                             {"lines": None, "orientation": None})
            self.assertEqual(done, 90)
            self.assertTrue((cv2.imread(str(sideways), cv2.IMREAD_GRAYSCALE) == gray).all())
            for known in ({"orientation": stored(0)}, {}):
                self.assertEqual(pagejobs.turn_upright(upright, {**known, "indra": {"lines": self.boxes()}},
                                                           {"lines": None, "orientation": None}), 0)
            self.assertEqual(upright.read_bytes(), before)

    def test_the_gpu_turn_needs_every_kind_of_evidence(self):
        gray = self.page()
        lying = numpy.ascontiguousarray(numpy.rot90(gray, 1))
        boxes = self.boxes()
        self.assertEqual(turn.gpu_turn(stored(90), lying, boxes), 90)
        self.assertEqual(turn.gpu_turn(stored(0), lying, boxes), 0)            # Indra reports no turn
        self.assertEqual(turn.gpu_turn(stored(90, vertical=True), lying, boxes), 0)   # vertical Japanese or Chinese
        self.assertEqual(turn.gpu_turn(stored(270), lying, boxes), 0)          # a turn the boxes do not show
        self.assertEqual(turn.gpu_turn(stored(90), lying, lines("条約第一条の規定により、締約国は次のとおり合意した" * 3)), 0)   # not Latin
        self.assertEqual(turn.gpu_turn(stored(90), lying, [{**line, "conf": 0.4} for line in boxes]), 0)   # read badly
        self.assertEqual(turn.gpu_turn(stored(90), lying, boxes[:1] and [{**boxes[0], "text": "No 1"}]), 0)   # too little
        self.assertEqual(turn.gpu_turn(None, lying, boxes), 0)
        self.assertEqual(turn.gpu_turn(stored(90), lying, []), 0)


try:
    import cv2  # noqa: F811
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, "OpenCV is not installed")
class Confirmation(unittest.TestCase):
    """``read_chunk`` for a page with a stored reading and no orientation: the boxes point, only Indra decides."""

    def chunk(self, pointed, reports, fail=False):
        job = {"page": 3, "facts": False, "indra": False, "saved": None, "gpu": False, "flag": False, "boxes": None,
               "second": False, "mixed": False, "lines": lines(), "orient": True, "orientation": None}
        task = {"pdf": "a.pdf", "file_id": "f", "pages_dir": "unused", "second_model": None, "sizes": {}, "pages": [job]}
        calls = []

        def read(converter, image, turn=None):
            calls.append(image)
            if fail:
                raise ValueError("unreadable")
            turn.update(reports)
            return {}

        derived = {"rotation": pointed, "skew": None, "vertical": None, "by": "boxes"}
        with patch.object(conversion, "render_page", return_value=Path("a.ppm")), \
                patch.object(conversion, "gray_like_png", return_value="gray"), \
                patch.object(conversion, "engines", return_value={"read": object()}), \
                patch.object(conversion, "read_page", read), \
                patch.object(conversion.orientation, "derive", return_value=derived):
            result = conversion.read_chunk(task)["pages"][3]
        return result, calls

    def test_boxes_that_show_no_turn_are_kept_and_indra_is_not_asked(self):
        result, calls = self.chunk(0, {})
        self.assertEqual((result["orientation"]["rotation"], result["orientation"]["by"], calls), (0, "boxes", []))

    def test_a_turn_the_boxes_show_is_stored_as_indra_reports_it(self):
        result, calls = self.chunk(90, {"rotation": 90, "skew": -1.5, "vertical": False})
        self.assertEqual(result["orientation"], {"rotation": 90, "skew": -1.5, "vertical": False, "by": "indra"})
        self.assertEqual(calls, ["gray"])

    def test_a_turn_indra_does_not_see_is_not_stored(self):
        result, _ = self.chunk(90, {"rotation": 0, "skew": 0.0, "vertical": False})
        self.assertEqual(result["orientation"], {"rotation": 0, "skew": 0.0, "vertical": False, "by": "indra"})

    def test_a_page_indra_cannot_read_again_fails_alone_and_keeps_no_orientation(self):
        result, _ = self.chunk(90, {}, fail=True)
        self.assertNotIn("orientation", result)
        self.assertEqual(len(result["errors"]), 1)


if __name__ == "__main__":
    unittest.main()
