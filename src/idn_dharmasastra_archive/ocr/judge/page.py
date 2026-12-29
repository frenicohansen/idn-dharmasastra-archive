"""Judgments on one page: whether its body is an image or carries a chart, which tier takes it, whether Indra must read it."""

from __future__ import annotations

from collections import Counter

from ..read import office
from ..read.page_facts import KEY
from ..record import VLM, year_of
from .native import RASTER_THRESHOLD, native_quality
from .ocr_router import DualCharLM, Router, ocr_furniture, route_ocr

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


def native_page(page: dict, year: int) -> dict | None:
    """The quality of a page that Tier 1 accepts from its Poppler reading, or None.

    A page whose PDF facts say the text layer leaves much of the ink unread is not accepted."""
    candidates = page["candidates"]
    if "poppler" in candidates and page["raster_axis_coverage"] < RASTER_THRESHOLD and not image_body(page):
        quality = native_quality(candidates["poppler"]["text"], year, page["raster_axis_coverage"])
        if quality["route"] == "accept_native":
            return quality
    return None


def needs_indra(page: dict, year: int) -> bool:
    """A page ``reroute`` counts as ``needs_ocr_pages``: no engine can take it until Indra has read it."""
    candidates = page["candidates"]
    return (page["status"] != "failed" and "indra_tiny" not in candidates and VLM not in candidates
            and not any(engine in candidates for engine in office.ENGINES) and native_page(page, year) is None)


def reroute_page(page: dict, year: int, model: tuple[DualCharLM, Router], furniture: dict[int, set[int]]) -> bool:
    """Choose a stored page's tier again from its saved readings. False means no engine can take it."""
    quality = native_page(page, year)
    if quality is not None:
        page.update(tier=1, selected_engine="poppler", status="auto_accepted", quality=quality)
        return True
    if "indra_tiny" not in page["candidates"]:
        return False
    route_ocr(page, year, model, furniture)
    return True


def reroute_file(file: dict, model: tuple[DualCharLM, Router]) -> Counter:
    """Re-route every page of one file in place. Merged VLM readings and failed pages stay as saved."""
    year, stats = year_of(file["id"]), Counter()
    furniture = ocr_furniture(file["pages"], model)
    for page in file["pages"]:
        if any(engine in page["candidates"] for engine in office.ENGINES):
            continue
        if page["status"] == "failed":
            continue
        if VLM in page["candidates"]:
            stats["preserved_vlm_pages"] += 1
        else:
            keys = ("tier", "selected_engine", "status", "quality")
            before = {key: page[key] for key in keys}
            if not reroute_page(page, year, model, furniture):
                stats["needs_ocr_pages"] += 1
            was_queued, is_queued = before["status"] == "tier3_queued", page["status"] == "tier3_queued"
            stats["engine_changes"] += before["selected_engine"] != page["selected_engine"]
            stats["changed_pages"] += before != {key: page[key] for key in keys}
            stats["dequeued_pages"] += was_queued and not is_queued
            stats["newly_queued_pages"] += is_queued and not was_queued
    return stats
