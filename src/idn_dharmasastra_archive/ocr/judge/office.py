"""Judge an Office reading from its saved conversion and picture facts."""

from __future__ import annotations

from ..read.office import ENGINES, FALLBACK_ENGINE

VISUAL_DOUBT = "office_picture_may_contain_unread_text"
# The 75-picture calibration set had no crest image above 46 mm. The shape check keeps small, wide map labels doubtful.
DECORATION_MAX_MM = 46
DECORATION_MAX_RATIO = 1.5


def office_page(page: dict) -> bool:
    return any(engine in page["candidates"] for engine in ENGINES)


def may_contain_unread_text(visual: dict) -> bool:
    width, height = visual["width_mm"], visual["height_mm"]
    if visual["kind"] != "image" or width is None or height is None:
        return True
    long_side = max(width, height)
    return long_side > DECORATION_MAX_MM or long_side > DECORATION_MAX_RATIO * min(width, height)


def visuals(page: dict) -> list[dict]:
    facts = page.get("office_visuals")
    if facts is None:
        legacy = "embedded_office_visual" in page["quality"]["reasons"]
        facts = [{"kind": "unknown", "width_mm": None, "height_mm": None}] if legacy else []
    return [{**fact, "may_contain_unread_text": may_contain_unread_text(fact)} for fact in facts]


def doubts(page: dict) -> list[str]:
    reasons = set(page["quality"]["reasons"]) - {
        "embedded_office_visual", VISUAL_DOUBT, "office_raster_ocr_from_sandbox",
    }
    if any(visual["may_contain_unread_text"] for visual in visuals(page)):
        reasons.add(VISUAL_DOUBT)
    if FALLBACK_ENGINE in page["candidates"]:
        reasons.add("office_converter_fallback")
    return sorted(reasons)


def judge(page: dict) -> None:
    reasons = doubts(page)
    page["quality"].update(route="review_office" if reasons else "accept_native", reasons=reasons)
    page["status"] = "needs_review" if reasons else "auto_accepted"
