"""Ordered reading steps for one visit to a PDF page.

The shared page holds the original render, the current reading and turn. Facts may replace
that reading; the script gate then decides whether the second and colour readers run.
GPU rendering has its own failure boundary after these steps.
"""

from __future__ import annotations

import shutil
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import cpu_text, has_table
from ..judge import mixed
from ..judge.digital_text import wants_script_gate_from_reading
from ..judge.ocr_router import load_packaged_router
from ..judge.page import image_body, image_body_remaining
from ..read import colour_ink, orientation, page_facts, second_reader, table_cells
from ..read.indra import invalid_page
from ..read.indra_worker import gray_like_png, read_page
from .pass_jobs import (
    KEY,
    PNG,
    cpu,
    engines,
    line_boxes,
    lm_engine,
    mixed_engine,
    pdf_frame_boxes,
    reading_strength,
    render_gray,
    ruled_strip,
    save_png,
    script_engine,
    second_engine,
    table_engine,
    turn_upright,
)
from ..read.poppler import render_page
from ..read.ruled_tables import read_tables, review_candidate
from ..structure.tables import markdown_rows


def render300(page):
    begun = cpu()
    page.ppm = render_page(page.pdf, page.number, page.temp, png=False)
    page.bgr300 = page.cv2.imread(str(page.ppm), page.cv2.IMREAD_COLOR)
    gray = gray_like_png(page.bgr300)
    if page.bgr300 is not None and page.bgr300.shape[0] * page.bgr300.shape[1] > colour_ink.MAX_PIXELS:
        page.bgr300 = None
    page.seconds["render"] += cpu() - begun
    page.seconds["renders"] += 1
    return gray


def read_indra(page, gray, rotation=None):
    begun = cpu()
    turn = {}
    lm, edits = (lm_engine(page.task), [])
    found = read_page(engines()["read"], gray, turn, rotation=rotation, lm_model=lm, edits_out=edits if lm else None)
    page.seconds["indra"] += cpu() - begun
    if problem := invalid_page(found):
        raise ValueError(f"Indra reading {problem}")
    return (found, {**turn, "by": "indra"}, edits if lm else None)


def read_second(page, gray, lines):
    """The second reading of the lines of an Indra reading, kept apart: its failure costs nothing else."""
    if not page.task["second_model"]:
        return
    try:
        begun = cpu()
        page.result["second"] = second_reader.second_reading(second_engine(page.task["second_model"]), gray, lines)
        page.seconds["second"] += cpu() - begun
    except Exception as exc:
        page.result["errors"].append(
            f"{page.task['file_id']} page {page.number}: second reading failed: {type(exc).__name__}: {exc}"
        )


def read_stock(page, gray, stored, job):
    """Indra's reading of a stored page now: its turn, the guided edits and the lines, or None when
    the lines are not the stored ones (the PDF was read somewhere else, with other pixels). The page
    then keeps its stored reading and no job adds anything to it."""
    begun = cpu()
    turn, edits = ({}, [])
    again = read_page(engines()["read"], gray, turn, lm_model=lm_engine(page.task), edits_out=edits)
    page.seconds[job] += cpu() - begun
    if [(line["text"], line["box"]) for line in again["lines"]] != [(l["text"], l["box"]) for l in stored]:
        page.result["unlike"] = True
        return None
    return (again, turn, edits)


def read_guided(page, gray, stored):
    """The guided edits of a stored page: kept apart like the mixed reading, so a failure costs nothing
    else. A page read without an edit is told so with an empty list."""
    if not page.task["lm_model"]:
        raise ValueError("the guided reading needs the language model")
    if found := read_stock(page, gray, stored, "guided"):
        page.result["again"] = found[2]


def read_mixed(page, gray, stored):
    """The reading of a page with the mixed recognizer, and what the guided reading and the second
    reader add to it. The page is read with stock again, because its guided edits and its turn are
    needed, and that reading must be the one the record keeps."""
    if not (page.task["lm_model"] and page.task["second_model"]):
        raise ValueError("the mixed reader needs the language model and the second reader")
    if not (stock := read_stock(page, gray, stored, "mixed")):
        return
    again, turn, stock_edits = stock
    begun, edits = (cpu(), [])
    found = read_page(mixed_engine(), gray, rotation=turn["rotation"], lm_model=lm_engine(page.task), edits_out=edits)
    if problem := invalid_page(found):
        raise ValueError(f"mixed reading {problem}")
    second = {}
    if wanted := mixed.disputed_lines(again["lines"], found["lines"]):
        frame = page.np.ascontiguousarray(page.np.rot90(gray, -turn["rotation"] // 90))
        second = {
            str(number): reading["text"]
            for number, reading in second_reader.read_page(
                second_engine(page.task["second_model"]), frame, again["lines"], only=wanted
            ).items()
        }
    page.seconds["mixed"] += cpu() - begun
    page.result["mixed"] = {
        "rotation": turn["rotation"],
        "stock_edits": stock_edits,
        "reading": found,
        "edits": edits,
        "second": second,
    }


def read_faded(page, bgr, gray, indra_lines, degrees):
    """Read the page once more with coloured ink faded when genuine coloured ink touches black print."""
    try:
        begun = cpu()
        if not colour_ink.has_colour_fast(bgr):
            page.seconds["colour_check"] += cpu() - begun
            return
        col_clean, black, tiles = colour_ink.colour_masks(bgr)
        touched = colour_ink.touched_lines(col_clean, black, indra_lines, gray.shape[:2], rotation=degrees)
        page.seconds["colour_check"] += cpu() - begun
        if not touched:
            return
        begun = cpu()
        faded_gray = colour_ink.fade_image(bgr, gray, col_clean, tiles)
        found = read_page(engines()["read"], faded_gray, rotation=degrees)
        page.seconds["faded"] += cpu() - begun
        if problem := invalid_page(found):
            raise ValueError(f"faded reading {problem}")
        page.result["faded"] = {**found, "touched": touched, "version": colour_ink.VERSION}
    except Exception as exc:
        page.result["errors"].append(
            f"{page.task['file_id']} page {page.number}: faded reading failed: {type(exc).__name__}: {exc}"
        )


def facts_of(page, boxes):
    begun = cpu()
    gray = page.small.get(page.number)
    if gray is None:
        if page.gray300 is None:
            raise ValueError(page.cause or "no render")
        shrink = page_facts.DPI / 300
        gray = page.cv2.resize(
            page.gray300,
            (round(page.gray300.shape[1] * shrink), round(page.gray300.shape[0] * shrink)),
            interpolation=page.cv2.INTER_AREA,
        )
    found = page_facts.page_facts(
        gray, page.task["sizes"].get(str(page.number), "0.0 0.0 0"), page.words.get(page.number), boxes
    )
    page.seconds["facts"] += cpu() - begun
    return found


def render_for_readings(page):
    if (
        page.job["indra"]
        or page.job["second"]
        or page.job["mixed"]
        or page.job["orient"]
        or page.job.get("script")
        or page.job.get("guided")
        or page.job.get("cells")
        or (page.reading is not None)
    ):
        page.gray300 = render300(page)


def initial_reading(page):
    if page.job["indra"]:
        page.reading, page.turn, page.edits = read_indra(page, page.gray300)
        page.result.update(indra=page.reading, orientation=page.turn)
        if page.edits is not None:
            page.result["guided"] = page.edits
    elif page.job["second"]:
        read_second(page, page.gray300, page.job["lines"])


def stored_readings(page):
    for name, read_again in (("mixed", read_mixed), ("guided", read_guided)):
        if page.job.get(name):
            try:
                read_again(page, page.gray300, page.job["lines"])
            except Exception as exc:
                page.result["errors"].append(
                    f"{page.task['file_id']} page {page.number}: {name} reading failed: {type(exc).__name__}: {exc}"
                )


def derive_orientation(page):
    if page.job["orient"] and (not page.job["indra"]) and page.job["lines"]:
        page.result["orientation"] = orientation.derive(page.gray300, page.job["lines"])
        if page.result["orientation"]["rotation"]:
            page.turn = {}
            read_page(engines()["read"], page.gray300, page.turn)
            page.result["orientation"] = {**page.turn, "by": "indra"}


def read_facts(page):
    if page.job["facts"]:
        boxes = page.job["boxes"] if page.job["boxes"] is not None else line_boxes(page.reading)
        known = page.result.get("orientation") or page.job["orientation"]
        if known and known["rotation"] and boxes:
            if page.gray300 is None:
                page.gray300 = render300(page)
            boxes = pdf_frame_boxes(boxes, known["rotation"], page.gray300.shape)
        facts = facts_of(page, boxes)
        if page.job["flag"] and page.reading is None and image_body({KEY: facts}):
            page.seconds["flagged_pages"] += 1
            page.gray300 = render300(page)
            page.reading, page.turn, page.edits = read_indra(page, page.gray300)
            page.result.update(indra=page.reading, orientation=page.turn)
            if page.edits is not None:
                page.result["guided"] = page.edits
            facts = facts_of(page, pdf_frame_boxes(line_boxes(page.reading), page.turn["rotation"], page.gray300.shape))
        if (
            "indra" in page.result
            and (not page.turn["rotation"])
            and image_body_remaining({KEY: facts})
            and ruled_strip(facts, page.gray300.shape)
        ):
            for degrees in (90, 270):
                try:
                    alternative, direction, alternative_edits = read_indra(page, page.gray300, rotation=degrees)
                except ValueError:
                    continue
                if not has_table(alternative) or reading_strength(alternative) <= reading_strength(page.reading):
                    continue
                revised = facts_of(
                    page, pdf_frame_boxes(line_boxes(alternative), direction["rotation"], page.gray300.shape)
                )
                if revised["ink_out"] < facts["ink_out"]:
                    page.reading, page.turn, facts = (alternative, direction, revised)
                    page.result.update(indra=page.reading, orientation=page.turn)
                    if alternative_edits is not None:
                        page.result["guided"] = alternative_edits
        page.result["facts"] = facts


def read_script(page):
    if page.job.get("script") or ("indra" in page.result and page.task.get("script_models")):
        run_script, mc = (bool(page.job.get("script")), float(page.job.get("indra_mc", 0.0)))
        if "indra" in page.result and (not run_script):
            run_script, mc = wants_script_gate_from_reading(page.result["indra"], load_packaged_router()[0])
        if run_script and page.task.get("script_models"):
            try:
                begun = cpu()
                indra_text = (
                    cpu_text(page.result["indra"]) if "indra" in page.result else page.job.get("indra_text", "")
                )
                cand, gate = script_engine(page.task["script_models"]).read_page(
                    page.gray300, indra_mean_conf=mc, indra_text=indra_text
                )
                page.result["script_gate"] = gate
                if cand is not None:
                    page.result["script"] = cand
                page.seconds["script"] += cpu() - begun
            except Exception as exc:
                page.result["errors"].append(
                    f"{page.task['file_id']} page {page.number}: script reading failed: {type(exc).__name__}: {exc}"
                )


def fresh_second(page):
    if "indra" in page.result and (not (page.result.get("script_gate") or {}).get("routed")):
        frame = page.np.ascontiguousarray(page.np.rot90(page.gray300, -page.turn["rotation"] // 90))
        read_second(page, frame, page.reading["lines"])


def read_colour(page):
    if page.bgr300 is not None and (not (page.result.get("script_gate") or {}).get("routed")):
        if "indra" in page.result and page.reading.get("lines"):
            read_faded(page, page.bgr300, page.gray300, page.reading["lines"], page.turn["rotation"])
        elif page.job.get("faded") and page.job["lines"]:
            known = page.result.get("orientation") or page.job["orientation"]
            degrees = known["rotation"] if known else orientation.quarter_turns(page.gray300, page.job["lines"])[0] * 90
            read_faded(page, page.bgr300, page.gray300, page.job["lines"], degrees)


def read_cells(page):
    if page.job.get("cells"):
        try:
            begun = cpu()
            degrees = (page.result.get("orientation") or page.job["orientation"] or {}).get("rotation", 0)
            frame = page.np.ascontiguousarray(page.np.rot90(page.gray300, -degrees // 90))
            page.result["cells"] = table_cells.read_page(
                table_engine(page.task["table_models"], page.task["second_model"]), frame, page.job["lines"]
            )
            page.seconds["cells"] += cpu() - begun
        except Exception as exc:
            page.result["errors"].append(
                f"{page.task['file_id']} page {page.number}: table cells failed: {type(exc).__name__}: {exc}"
            )


def read_ruled(page):
    if page.reading is not None and (page.job["saved"] is not None or has_table(page.reading)):
        begun = cpu()
        degrees = (page.result.get("orientation") or page.job["orientation"] or {}).get("rotation", 0)
        frame = page.np.ascontiguousarray(page.np.rot90(page.gray300, -degrees // 90))
        page.result["ruled"] = review_candidate(
            read_tables(frame, engines()["ruled"]),
            markdown_rows(page.reading["markdown"]),
            page.reading.get("lines", ()),
        )
        page.seconds["ruled"] += cpu() - begun


READINGS = (
    render_for_readings,
    initial_reading,
    stored_readings,
    derive_orientation,
    read_facts,
    read_script,
    fresh_second,
    read_colour,
    read_cells,
    read_ruled,
)


def render_gpu(page):
    if page.job["gpu"]:
        try:
            begun = cpu()
            png = (
                save_png(page.ppm, page.temp / f"p{page.number:05}.png")
                if page.ppm
                else render_page(page.pdf, page.number, page.temp, png=True)
            )
            if png.read_bytes()[:8] != PNG:
                raise ValueError("not a PNG")
            turned = turn_upright(png, page.result, page.job)
            if turned:
                page.result["turn"] = turned
            if not (page.job["indra"] or page.job["facts"] or page.job["second"] or (page.job["saved"] is not None)):
                page.result.pop("orientation", None)
            shutil.move(png, Path(page.task["pages_dir"]) / f"{page.task['file_id']}_p{page.number}.png")
            page.seconds["png"] += cpu() - begun
            page.result["png"] = True
        except Exception as exc:
            page.result["errors"].append(
                f"{page.task['file_id']} page {page.number}: render failed: {type(exc).__name__}: {exc}"
            )


def read_chunk(task: dict) -> dict:
    """Read a chunk, sharing a render within each page and isolating failures between pages."""
    import cv2
    import numpy as np

    pdf, seconds, results = Path(task["pdf"]), Counter(), {}
    jobs, cause = task["pages"], None
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        words, small = {}, {}
        asked = [job["page"] for job in jobs if job["facts"]]
        if asked:
            try:
                begun = cpu()
                words = page_facts.read_words(pdf, min(asked), max(asked))
                seconds["words"] += cpu() - begun
                direct = [job["page"] for job in jobs if job["facts"] and not (job["indra"] or job["saved"])]
                if direct:
                    begun = cpu()
                    small = render_gray(pdf, direct, temp)
                    seconds["facts_render"] += cpu() - begun
            except Exception as exc:
                cause = f"{type(exc).__name__}: {exc}"
        for job in jobs:
            number = job["page"]
            result = results[number] = {"errors": []}
            page = SimpleNamespace(
                task=task,
                pdf=pdf,
                seconds=seconds,
                cause=cause,
                temp=temp,
                words=words,
                small=small,
                job=job,
                number=number,
                result=result,
                ppm=None,
                reading=job["saved"],
                gray300=None,
                bgr300=None,
                turn=None,
                edits=None,
                cv2=cv2,
                np=np,
            )
            try:
                for step in READINGS:
                    step(page)
            except Exception as exc:
                for key in ("indra", "guided", "facts", "ruled", "second", "mixed", "faded", "orientation", "script",
                            "script_gate", "again", "unlike", "cells"):
                    result.pop(key, None)
                result["errors"].append(f"{task['file_id']} page {number}: {type(exc).__name__}: {exc}")
            render_gpu(page)
            if page.ppm:
                page.ppm.unlink(missing_ok=True)
            # Drop this page's pixels before the next page is rendered.
            del page
    return {"pages": results, "seconds": seconds}
