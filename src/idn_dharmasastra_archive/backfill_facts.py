"""Save the facts (see facts.py) of regulations that were archived before the archiver kept them.

For every regulation in data/mapping without a line in data/facts, read its page on BPK, one page
at a time, --delay seconds apart (3 at least), and append its facts at once, so a stop at any
moment loses nothing and the next run goes on where this one ended.

It passes Cloudflare the way archive-bpk does (bpk_session.py, the same number of clearances per
run). It stops by itself when those are used up, with exit status 0 if it saved pages before that.
It stops with exit status 1 when Cloudflare lets it save nothing, when the site answers with an HTTP
status that is not "gone" (403, 429, 5xx) or the connection fails for good, and after 5 pages in a
row that could not be read (gone, or a layout facts.py does not know), which would mean BPK changed
its page.

Usage: xvfb-run -a uv run --extra bpk backfill-facts [jenis] [--limit N] [--budget-minutes M] [--delay S]
Do not run it while an archive-bpk run works on the same type: both would append to its facts files
(git merges two such appends, see .gitattributes, but the pages would be read twice).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from . import facts, peraturan_bpk as bpk
from .bpk_session import BASE, Challenged, Session

MAPPING = Path("data/mapping")
MIN_DELAY = 3.0
STOP_AFTER = 5          # pages in a row that could not be read
GONE = (404, 410)       # the page is not there any more: not a refusal


class Target(NamedTuple):
    jenis: str
    region: str | None
    bpk_id: int
    path: str           # /Details/38578/uu-no-4-tahun-2009


def region_of(jenis: str, file_id: str) -> str | None:
    """perda-kab-kudus_5_2026 in perda -> kab-kudus; None for an id that carries no region."""
    work = file_id.split("_")[0]
    return work[len(jenis) + 1:] if work.startswith(f"{jenis}-") else None


def jenis_order(name: str) -> tuple[int, str]:
    """Sort by name within each group, with central types first and regional types last."""
    return (name not in bpk.CENTRAL) + 2 * (name in bpk.REGIONAL), name


def targets(mapping: Path = MAPPING, jenis: str = "") -> Iterator[Target]:
    """Every archived regulation once (its files share a bpk_id), in a fixed order."""
    seen: set[int] = set()
    folders = [mapping / jenis] if jenis else sorted((p for p in mapping.iterdir() if p.is_dir()),
                                                      key=lambda p: jenis_order(p.name))
    for folder in folders:
        for path in sorted(folder.rglob("*.yaml")):
            m = re.search(r"^bpk_detail_url: (\S+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
            if not m:
                continue
            page = m[1].removeprefix(BASE)
            bpk_id = facts.bpk_id_of(page)
            if bpk_id not in seen:
                seen.add(bpk_id)
                yield Target(folder.name, region_of(folder.name, path.stem), bpk_id, page)


def backfill(session, store: facts.Store, todo: list[Target], limit: int = 0, deadline: float = 0.0,
             log=print) -> tuple[int, str]:
    """Read the pages of ``todo`` one at a time; returns (pages saved, why it stopped early, or "")."""
    saved = failed = 0
    for target in todo:
        if limit and saved >= limit or deadline and time.monotonic() >= deadline:
            break
        try:
            page = session.get(target.path, retries=3).text
            detail = bpk.parse_detail(page)
            store.add(target.jenis, target.region, facts.record(
                target.path, page, detail, datetime.now(UTC).isoformat(timespec="seconds")))
        except Challenged as e:
            return saved, f"Cloudflare: {e}"
        except facts.FactsError as e:
            reason = f"{target.path}: {e}"
        except Exception as e:   # noqa: BLE001 - classified below
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status not in GONE:
                return saved, f"the site refused {target.path}: {type(e).__name__}: {e}"
            reason = f"{target.path}: gone (HTTP {status})"
        else:
            saved, failed = saved + 1, 0
            log(f"ok   {target.jenis} {target.bpk_id}")
            continue
        failed += 1
        log(f"skip {reason}")
        if failed >= STOP_AFTER:
            return saved, f"{STOP_AFTER} pages in a row could not be read; has BPK changed its page?"
    return saved, ""


def delay_arg(text: str) -> float:
    value = float(text)
    if value < MIN_DELAY:
        raise argparse.ArgumentTypeError(f"{text}: at least {MIN_DELAY:g} seconds between requests")
    return value


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("jenis", nargs="?", default="", help="only this type (a folder of data/mapping); default: all")
    ap.add_argument("--limit", type=int, default=0, help="stop after N pages saved (0 = all)")
    ap.add_argument("--budget-minutes", type=float, default=0, help="stop starting pages after this long (0 = no limit)")
    ap.add_argument("--delay", type=delay_arg, default=MIN_DELAY, help="seconds between requests (3 at least)")
    args = ap.parse_args()

    store = facts.Store()
    todo = [t for t in targets(MAPPING, args.jenis) if not store.has(t.jenis, t.region, t.bpk_id)]
    print(f"{len(todo)} regulation(s) without facts", flush=True)
    if not todo:
        return 0
    session = Session(delay=args.delay, state=Path(os.environ.get("BPK_STATE_FILE", "bpk-state.json")))
    deadline = time.monotonic() + args.budget_minutes * 60 if args.budget_minutes else 0.0
    saved, why = backfill(session, store, todo, args.limit, deadline, log=lambda m: print(m, flush=True))
    print(f"done {saved} saved, {len(todo) - saved} left" + (f"; STOP {why}" if why else ""))
    # running out of clearances after saving pages is how a run normally ends
    return 1 if why and not (saved and why.startswith("Cloudflare:")) else 0


if __name__ == "__main__":
    sys.exit(main())
