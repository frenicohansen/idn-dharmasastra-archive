import unittest
from pathlib import Path
from unittest.mock import patch

from idn_dharmasastra_archive.ocr.read.poppler import raster_coverage


class RasterCoverageTests(unittest.TestCase):
    def test_fractional_ppi_and_invalid_density(self):
        boxes = "Page 1 size: 720 x 360 pts\nPage 2 size: 720 x 360 pts\n"
        images = "header\nseparator\n1 0 image 1 400 rgb 3 8 jpeg no 1 0 0.215 150.5 1K 1%\n"
        for index, (xppi, yppi) in enumerate(
            [("nan", "72"), ("72", "nan"), ("inf", "72"), ("72", "inf"), ("0", "72"), ("72", "-1")], 1
        ):
            images += f"2 {index} image 720 360 rgb 3 8 jpeg no 1 0 {xppi} {yppi} 1K 1%\n"
        with patch("idn_dharmasastra_archive.ocr.read.poppler.capture", side_effect=[boxes, images]):
            coverage = raster_coverage(Path("scan.pdf"), 2)
        self.assertAlmostEqual(coverage[1], 0.46511627906976744)
        self.assertEqual(coverage[2], 0.0)
