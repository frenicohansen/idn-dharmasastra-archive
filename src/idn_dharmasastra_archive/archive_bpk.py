"""BPK PDF -> archive.org -> mapping file.

For each regulation of one jenis on peraturan.bpk.go.id: download its PDFs, upload each to the
archive.org item of its jenis and year, and write one mapping file per PDF:

    data/mapping/<jenis>/<id>.yaml

Ids: <jenis>_<nomor>_<tahun> for the first PDF
of a regulation (uu_4_2009), <id>_2, <id>_3 for further PDFs. The id is also the file name on
archive.org: https://archive.org/download/peraturan-indonesia-<jenis>-<tahun>/<id>.pdf

Regulations with a mapping file are skipped, so runs resume. Needs a virtual display (xvfb).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import internetarchive
import yaml
from . import peraturan_bpk as bpk
from .bpk_session import BASE, Challenged, Session
from .peraturan_bpk import Listing

MAPPING = Path("data/mapping")
LISTING = Path("data/listing")
PAGE_SIZE = 10   # regulations on a page of BPK's listing
TYPE_TITLE = bpk.JENIS_TITLE


MAX_FILES = 9000   # archive.org advises fewer than 10,000 files an item
_items: dict[str, dict] = {}


def item_info(item: str) -> dict:
    """archive.org's view of an item, read once per run: ``dark`` (taken offline) and ``files``
    (how many it holds; 0 for an item that does not exist yet)."""
    if item not in _items:
        with urllib.request.urlopen(f"https://archive.org/metadata/{item}", timeout=60) as r:
            meta = json.load(r)
        _items[item] = {"dark": bool(meta.get("is_dark")), "files": int(meta.get("files_count") or 0)}
    return _items[item]


def pick_item(jenis: str, year: str, count: int = 1) -> str:
    """The archive.org item for a type and year: peraturan-indonesia-<jenis>-<year>, or its
    -part2, -part3, ... once the one before cannot take ``count`` more files."""
    base = f"peraturan-indonesia-{jenis}-{year}"
    part = 1
    while True:
        item = base if part == 1 else f"{base}-part{part}"
        info = item_info(item)
        if info["dark"] or info["files"] + count <= MAX_FILES:
            return item
        part += 1


def item_is_dark(item: str) -> bool:
    """True when archive.org took the item offline ("Access Denied - This item has been taken
    offline"): every upload to it is refused, so its regulations are left alone, unmapped."""
    info = item_info(item)
    if info["dark"] and not info.get("reported"):
        info["reported"] = True
        print(f"skip {item}: taken offline by archive.org; its regulations stay unmapped", flush=True)
    return info["dark"]


def mapping_file(jenis: str, file_id: str) -> Path:
    """data/mapping/<jenis>/<year>/<id>.yaml (the year is the third part of the id, uu_4_2009).
    Files of the flat layout, data/mapping/<jenis>/<id>.yaml, are still read."""
    parts = file_id.split("_")
    year = parts[2] if len(parts) > 2 and re.fullmatch(r"\d{4}", parts[2]) else "other"
    return MAPPING / jenis / year / f"{file_id}.yaml"


def mapped(jenis: str) -> tuple[set[str], set[str]]:
    """(ids, BPK detail URLs) already in the mapping."""
    ids, urls = set(), set()
    for p in (MAPPING / jenis).rglob("*.yaml"):
        ids.add(p.stem)
        urls.add(yaml.safe_load(p.read_text())["bpk_detail_url"])
    return ids, urls


def fetch_page(session, jenis: str, page: int) -> list[Listing]:
    return bpk.parse_listing(session.get(f"/Search?jenis={bpk.JENIS_ID[jenis]}&p={page}").text)


def catalog(session, jenis: str) -> Iterator[Listing]:
    """Every regulation of ``jenis`` on BPK, newest first, without walking the pages again.

    Walking BPK's listing costs ~3 s a page, and it used to start from page 1 on every run just
    to skip what was done (12 minutes a run at 2000 mapped, and growing). The regulations seen
    so far are kept in data/listing/<jenis>.txt, one detail path per line in listing order. A run
    reads the front of the listing for new regulations, yields the saved ones, then goes on
    walking where the last run stopped. The file is saved when the generator ends, however
    it ends."""
    path = LISTING / f"{jenis}.txt"
    items = [Listing(p, int(p.split("/")[2])) for p in path.read_text().split()] if path.exists() else []
    known = {i.path for i in items}
    try:
        saved, new = list(items), []
        if saved:                               # new regulations come first: read until a page has none
            page = 1
            while fresh := [i for i in fetch_page(session, jenis, page) if i.path not in known]:
                new += fresh
                known |= {i.path for i in fresh}
                page += 1
            items = new + items
            yield from new
        yield from saved
        page = max(1, len(items) // PAGE_SIZE)  # one page back: what is known is skipped
        while fetched := fetch_page(session, jenis, page):
            fresh = [i for i in fetched if i.path not in known]
            known |= {i.path for i in fresh}
            items += fresh
            yield from fresh
            page += 1
    finally:
        LISTING.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{i.path}\n" for i in items))


REJECTED_SYNTAX = "Syntax error detected in pdf data"
SPAM_OR_RATE_ERRORS = ("Please reduce your request rate", "appears to be spam", "503", "429", "Slow Down")
_last_ia_upload = 0.0


def repair_pdf(pdf: Path) -> None:
    """Rebuild the PDF in place with Ghostscript: archive.org refuses some BPK files as broken."""
    if shutil.which("gs") is None:
        raise RuntimeError("Ghostscript (gs) is needed to repair PDFs that archive.org rejects")
    rebuilt = pdf.with_suffix(".gs.pdf")
    subprocess.run(["gs", "-o", str(rebuilt), "-sDEVICE=pdfwrite", "-dPDFSETTINGS=/prepress",
                    "-dNOPAUSE", "-dQUIET", "-dBATCH", str(pdf)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if rebuilt.stat().st_size <= 100:
        raise RuntimeError(f"Ghostscript produced an empty file for {pdf.name}")
    rebuilt.replace(pdf)


def upload_batch(jenis: str, year: str, files_map: dict[str, Path]) -> tuple[str, set[str]]:
    """Upload all PDFs of a regulation in one batch; returns (item, repaired_keys)."""
    global _last_ia_upload
    item = pick_item(jenis, year, len(files_map))
    metadata = {
        "title": f"Peraturan Indonesia: {TYPE_TITLE[jenis]} Tahun {year}",
        "creator": "Pemerintah Republik Indonesia",
        "mediatype": "texts",
        "collection": "opensource",
        "language": "ind",
        "coverage": "Indonesia",
        "subject": ["peraturan perundang-undangan", "hukum indonesia", TYPE_TITLE[jenis].lower(),
                    jenis, f"tahun {year}"],
    }
    if part := re.search(r"-part(\d+)$", item):
        metadata["title"] += f" (Bagian {part[1]})"
    repaired_keys: set[str] = set()
    for attempt in range(1, 6):
        elapsed = time.monotonic() - _last_ia_upload
        if elapsed < 3.0:
            time.sleep(3.0 - elapsed)
        try:
            responses = internetarchive.upload(
                item,
                files={k: str(p) for k, p in files_map.items()},
                metadata=metadata,
                headers={"X-Accept-Reduced-Priority": "1"},
                retries=3,
                retries_sleep=30,
                checksum=True,
                access_key=os.environ["IA_ACCESS_KEY"],
                secret_key=os.environ["IA_SECRET_KEY"],
            )
            _last_ia_upload = time.monotonic()
            if not all(r.status_code in (200, None) for r in responses):
                raise RuntimeError(f"{item}: upload rejected ({[r.status_code for r in responses]})")
            item_info(item)["files"] += len(files_map)
            return item, repaired_keys
        except Exception as e:
            _last_ia_upload = time.monotonic()
            msg = str(e)
            if "taken offline" in msg:
                item_info(item)["dark"] = True   # taken down while we were uploading: leave the rest of its year
                raise
            if REJECTED_SYNTAX in msg:
                any_repaired = False
                for k, p in files_map.items():
                    if k not in repaired_keys:
                        repair_pdf(p)
                        repaired_keys.add(k)
                        any_repaired = True
                if any_repaired:
                    continue
            if any(err in msg for err in SPAM_OR_RATE_ERRORS) and attempt < 5:
                wait_sec = 60 * attempt
                print(f"  ⏳ Rate-limit/spam guard on {item}, waiting {wait_sec}s (attempt {attempt}/5)...", flush=True)
                time.sleep(wait_sec)
                continue
            raise
    raise RuntimeError(f"Failed uploading to {item} after 5 attempts")


def process(session, listing, jenis: str, only: set[str], done_ids: set[str]) -> list[str]:
    detail_url = BASE + listing.path
    # the listing path names the year (/Details/4947/pp-no-29-tahun-2009): no request for a dead item
    if (m := re.search(r"-tahun-(\d{4})$", listing.path)) and item_is_dark(pick_item(jenis, m[1])):
        return []
    d = bpk.parse_detail(session.get(listing.path).text)
    if not d["meta"].get("Nomor"):
        return [f"skip {listing.path}: no metadata"]
    work = bpk.work_id(d["meta"], jenis)
    if only and work not in only:
        return []
    if not d["files"]:
        return [f"skip {work}: no PDF on BPK"]
    year = d["meta"]["Tahun"]
    entries = []
    with tempfile.TemporaryDirectory() as tmp:
        downloaded: list[tuple[str, dict, bytes, Path]] = []
        for n, f in enumerate(d["files"], start=1):
            file_id = work if n == 1 else f"{work}_{n}"
            if file_id in done_ids:
                continue
            content = session.get(f["url"]).content
            if not content.startswith(b"%PDF"):
                raise RuntimeError(f"{f['url']}: not a PDF")
            pdf = Path(tmp) / f"{file_id}.pdf"
            pdf.write_bytes(content)
            downloaded.append((file_id, f, content, pdf))

        if not downloaded:
            return []

        files_map = {f"{file_id}.pdf": pdf for file_id, _, _, pdf in downloaded}
        item, repaired_keys = upload_batch(jenis, year, files_map)

        for file_id, f, content, pdf in downloaded:
            uploaded = pdf.read_bytes()   # what archive.org has: differs from BPK's when repaired
            entries.append((file_id, {
                "id": file_id,
                "bpk_detail_url": detail_url,
                "bpk_url": f["url"],
                "bpk_filename": f["filename"],
                "bpk_sha256": hashlib.sha256(content).hexdigest(),
                "archive_item": item,
                "archive_url": f"https://archive.org/download/{item}/{file_id}.pdf",
                "sha256": hashlib.sha256(uploaded).hexdigest(),
                "bytes": len(uploaded),
                "repaired": f"{file_id}.pdf" in repaired_keys,
                "uploaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }))
    # written only once every PDF of the regulation is up, so a crash re-does the whole regulation
    for file_id, entry in entries:
        path = mapping_file(jenis, file_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(entry, sort_keys=False, allow_unicode=True))
    return [f"ok   {e[0]} -> {e[1]['archive_url']}" for e in entries]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("jenis", choices=sorted(bpk.JENIS_ID))
    ap.add_argument("--limit", type=int, default=0, help="stop after N regulations uploaded (0 = all)")
    ap.add_argument("--only", default="", help="comma-separated ids (uu_4_2009,...): just these")
    ap.add_argument("--budget-minutes", type=float, default=0,
                    help="stop starting new regulations after this long (0 = no limit)")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between BPK requests")
    args = ap.parse_args()

    only = {i for i in args.only.split(",") if i}
    done_ids, done_urls = mapped(args.jenis)
    session = Session(delay=args.delay, state=Path(os.environ.get("BPK_STATE_FILE", "bpk-state.json")))
    uploaded, left, blocked = 0, False, False
    deadline = time.monotonic() + args.budget_minutes * 60
    try:
        for listing in catalog(session, args.jenis):
            if BASE + listing.path in done_urls:
                continue
            if args.budget_minutes and time.monotonic() >= deadline:
                left = True
                break
            try:
                lines = process(session, listing, args.jenis, only, done_ids)
            except Challenged:
                raise
            except Exception as e:
                print(f"FAIL {listing.path}: {type(e).__name__}: {e}")
                continue
            print("\n".join(lines), flush=True)
            uploaded += sum(l.startswith("ok") for l in lines) > 0
            if args.limit and uploaded >= args.limit:
                break
    except Challenged as e:
        print(f"STOP Cloudflare: {e}")
        left = blocked = True
    print(f"done {uploaded} regulation(s)" + ("; work left" if left else ""))
    # for the workflow: it starts the next run while work is left (out of time, or Cloudflare)
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a") as f:
            f.write(f"uploaded={uploaded}\nleft={'yes' if left else 'no'}\n")
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
