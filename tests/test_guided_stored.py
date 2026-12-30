"""The guided reading of stored pages inside ``read_chunk``: a page read once more, the page that is not the stored
reading, and the one 300 DPI render a page visit makes."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import cv2
    import numpy
except ImportError:
    cv2 = None

from idn_dharmasastra_archive.ocr.convert import readings as conversion
from idn_dharmasastra_archive.ocr.convert.pass_jobs import PNG

STORED = [{"text": "Pasal 2", "conf": 0.99, "box": [10, 0, 500, 40]},
          {"text": "Pemerintah daerah berlaku.", "conf": 0.99, "box": [10, 50, 500, 90]}]
EDIT = {"line": 1, "token": 2, "box": [10, 50, 500, 90], "old": "berlaku.", "new": "berlaku,", "min_p": .9, "support_p": .8}


@unittest.skipIf(cv2 is None, "OpenCV is not installed")
class Visit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pages = Path(temp.name)
        self.renders, self.reads = [], []
        self.image = numpy.random.default_rng(1).integers(0, 255, (60, 40, 3), dtype=numpy.uint8)

    def render(self, pdf, number, temp, png):
        self.renders.append(png)
        target = temp / f"p{number:05}.{'png' if png else 'ppm'}"
        cv2.imwrite(str(target), self.image)
        return target

    def chunk(self, *, lines=STORED, guided=False, mixed=False, gpu=False, lm=True, again=STORED, quiet=False):
        job = {"page": 3, "facts": False, "indra": False, "saved": None, "gpu": gpu, "flag": False, "boxes": None,
               "second": False, "mixed": mixed, "guided": guided, "lines": lines, "orient": False, "orientation": None}
        task = {"pdf": "a.pdf", "file_id": "f", "pages_dir": str(self.pages), "second_model": "second" if mixed else None,
                "lm_model": "lm.npz" if lm else None, "lm_sha256": "a" * 64, "sizes": {}, "pages": [job]}

        def read(converter, gray, turn=None, rotation=None, lm_model=None, edits_out=None):
            self.reads.append(converter)
            turn.update(rotation=0) if turn is not None else None
            if edits_out is not None and not quiet:
                edits_out.append(EDIT)
            return {"lines": again, "markdown": "", "blocks": []}

        with patch.object(conversion, "render_page", self.render), \
                patch.object(conversion, "engines", return_value={"read": "stock"}), \
                patch.object(conversion, "mixed_engine", return_value="mixed"), \
                patch.object(conversion, "lm_engine", return_value="lm" if lm else None), \
                patch.object(conversion, "read_page", read), \
                patch.object(conversion, "invalid_page", return_value=None), \
                patch.object(conversion.mixed, "disputed_lines", return_value=[]):
            return conversion.read_chunk(task)["pages"][3]

    def test_a_stored_page_read_again_gives_its_edits_and_nothing_else(self):
        result = self.chunk(guided=True)
        self.assertEqual(({"errors": [], "again": [EDIT]}, ["stock"], [False]), (result, self.reads, self.renders))

    def test_a_page_without_edits_says_so_with_an_empty_list(self):
        self.assertEqual({"errors": [], "again": []}, self.chunk(guided=True, quiet=True))

    def test_lines_that_are_not_the_stored_ones_are_no_failure_and_no_reading(self):
        other = [{**STORED[0], "text": "Pasal 3"}, STORED[1]]
        moved = [STORED[0], {**STORED[1], "box": [10, 52, 500, 90]}]
        for name in ("guided", "mixed"):
            for again in (other, moved, STORED[:1]):
                with self.subTest(job=name, lines=len(again)):
                    self.reads.clear()
                    result = self.chunk(**{name: True}, again=again)
                    self.assertEqual({"errors": [], "unlike": True}, result)
                    self.assertEqual(["stock"], self.reads)   # the mixed recognizer is not run for it

    def test_a_job_without_the_language_model_fails_alone(self):
        result = self.chunk(guided=True, lm=False)
        self.assertEqual((1, "again" in result), (len(result["errors"]), False))
        self.assertIn("guided reading failed", result["errors"][0])

    def test_the_gpu_image_comes_from_the_render_the_reading_made(self):
        result = self.chunk(guided=True, gpu=True)
        self.assertEqual(([False], True), (self.renders, result["png"]))   # one render, at 300 DPI, no second one for the PNG
        data = (self.pages / "f_p3.png").read_bytes()
        self.assertEqual(PNG, data[:8])
        self.assertTrue((cv2.imread(str(self.pages / "f_p3.png")) == self.image).all())   # lossless: the same pixels

    def test_a_page_that_is_only_rendered_for_the_gpu_is_rendered_as_png_by_poppler(self):
        self.chunk(gpu=True, lines=None)
        self.assertEqual([True], self.renders)


if __name__ == "__main__":
    unittest.main()
