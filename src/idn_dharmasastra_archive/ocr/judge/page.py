"""Judgments on a page's PDF facts: whether its body is an image, and whether it carries a chart or a picture."""

from __future__ import annotations

from ..read.page_facts import KEY

IMAGE_BODY_SHARE = 0.8    # share of a page's ink that lies outside its word boxes: a header over an image body
IMAGE_BODY_INK = 0.005    # and the least ink there, so that a nearly blank page is not flagged
UNVERIFIED_RASTER = 0.2   # one raster spans at least this much of both page axes
SPARSE_RASTER = 0.1       # a smaller raster warrants review when very little native layout is visible
SPARSE_LINES = 5
VISUAL_INK = 0.007        # share of the inner page that is ink outside every text box: a chart, a seal or a photograph


def image_body(page: dict) -> bool:
    """The text layer leaves a lot of ink unread: its body is probably an image, so Tier 1 cannot take the page."""
    facts = page.get(KEY)
    if not facts or "ink_layer" not in facts:
        return False
    return facts["ink_layer"] >= IMAGE_BODY_INK and facts["ink_layer"] >= IMAGE_BODY_SHARE * facts["ink_all"]


def unverified_image_body(page: dict) -> bool:
    """A legacy text layer over an appreciable raster has no pixel evidence to clear it."""
    raster = page.get("raster_axis_coverage") or 0
    if page.get(KEY) is not None or raster < SPARSE_RASTER:
        return False
    if raster >= UNVERIFIED_RASTER:
        return True
    layer = page["candidates"]["poppler"]["text"]
    return sum(bool(line.strip()) for line in layer.splitlines()) <= SPARSE_LINES


def image_body_remaining(page: dict) -> bool:
    """Even after OCR, at least half the image body's original ink is still outside text boxes."""
    return image_body(page) and page[KEY]["ink_out"] >= max(IMAGE_BODY_INK, page[KEY]["ink_layer"] / 2)


def drawn_visual(page: dict) -> bool:
    """The page carries ink that no text box covers, so it holds a chart or a picture that needs a crop.

    Indra labels no pictures, so this is how a chart without a printed title is found. A page without
    facts says nothing."""
    facts = page.get(KEY)
    return bool(facts) and facts["ink_out"] >= VISUAL_INK
