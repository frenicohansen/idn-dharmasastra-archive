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
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
import urllib.request
import zipfile
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import internetarchive
import yaml
from . import peraturan_bpk as bpk
from .bpk_session import BASE, Challenged, Session
from .peraturan_bpk import Listing

MAPPING = Path("data/mapping")
LISTING = Path("data/listing")
PAGE_SIZE = 10   # regulations on a page of BPK's listing
RECHECK_DAYS = 3   # a finished listing is not looked at again for this long
TYPE_TITLE = bpk.JENIS_TITLE


def item_for(jenis: str, year: str) -> str:
    return f"peraturan-indonesia-{jenis}-{year}"


_dark: dict[str, bool] = {}


def item_is_dark(item: str) -> bool:
    """True when archive.org took the item offline ("Access Denied - This item has been taken
    offline"): every upload to it is refused, so its regulations are left alone, unmapped."""
    if item not in _dark:
        with urllib.request.urlopen(f"https://archive.org/metadata/{item}", timeout=60) as r:
            _dark[item] = bool(json.load(r).get("is_dark"))
        if _dark[item]:
            print(f"skip {item}: taken offline by archive.org; its regulations stay unmapped", flush=True)
    return _dark[item]


def mapping_file(jenis: str, file_id: str) -> Path:
    """data/mapping/<jenis>/<year>/<id>.yaml (the year is the third part of the id, uu_4_2009).
    Files of the flat layout, data/mapping/<jenis>/<id>.yaml, are still read."""
    parts = file_id.split("_")
    year = parts[2] if len(parts) > 2 and re.fullmatch(r"\d{4}", parts[2]) else "other"
    return MAPPING / jenis / year / f"{file_id}.yaml"


def mapped(jenis: str) -> dict[str, str]:
    """id -> BPK detail URL of everything already in the mapping (only the file is read, not parsed:
    a type can have 100,000 files)."""
    out = {}
    for p in (MAPPING / jenis).rglob("*.yaml"):
        m = re.search(r"^bpk_detail_url: (\S+)$", p.read_text(), re.MULTILINE)
        out[p.stem] = url = m[1] if m else yaml.safe_load(p.read_text())["bpk_detail_url"]
        if re.search(r"_\d{4}_\d+_\d+$", p.stem):   # <work>_<n>_<k>: taken from archive <n>, which is done
            out[p.stem.rsplit("_", 1)[0]] = url
    return out


def fetch_page(session, jenis: str, page: int, entity: int | None = None) -> list[Listing]:
    where = f"&entitas={entity}" if entity else ""   # a regional type is listed one region at a time
    return bpk.parse_listing(session.get(f"/Search?jenis={bpk.JENIS_ID[jenis]}{where}&p={page}").text)


def catalog(session, jenis: str, entity: int | None = None, region: str | None = None,
            rescan: bool = False) -> Iterator[Listing]:
    """Every regulation of ``jenis`` on BPK, newest first, without walking the pages again.

    Walking BPK's listing costs ~3 s a page, and it used to start from page 1 on every run just
    to skip what was done (12 minutes a run at 2000 mapped, and growing). The regulations seen
    so far are kept in data/listing/<jenis>.txt, one detail path per line in listing order. A run
    reads the front of the listing for new regulations, yields the saved ones, then goes on
    walking where the last run stopped. A line can carry a tag after the path (`/Details/… no-files`):
    the reason a run left that regulation alone for good, so the next runs do not look at it again. The file is saved when the generator ends, however
    it ends.

    ``rescan`` walks the whole listing again from page 1 instead of trusting the saved file: it
    finds regulations that BPK added in the middle of the list, and drops removed ones.

    A listing that is complete and was checked for new regulations less than RECHECK_DAYS ago
    (`#checked <date>` in the file) is not asked about again: a pass over ~550 regions would
    otherwise spend a request on each of them to find nothing."""
    path = LISTING / f"{jenis}.txt" if not region else LISTING / jenis / f"{region}.txt"
    rows = [l.split(None, 1) for l in path.read_text().splitlines() if l.strip()] if path.exists() and not rescan else []
    complete = ["#complete"] in rows   # the walk reached the end once: only the front is read again
    checked = next((r[1] for r in rows if r[0] == "#checked" and len(r) > 1), "")
    items = [Listing(r[0], int(r[0].split("/")[2]), r[1] if len(r) > 1 else "") for r in rows if not r[0].startswith("#")]
    known = {i.path for i in items}
    today = date.today()
    recent = complete and checked >= (today - timedelta(days=RECHECK_DAYS)).isoformat()
    try:
        saved, new = list(items), []
        if saved and not recent:                # new regulations come first: read until a page has none
            page = 1
            while fresh := [i for i in fetch_page(session, jenis, page, entity) if i.path not in known]:
                new += fresh
                known |= {i.path for i in fresh}
                page += 1
            items = new + items
            checked = today.isoformat()
            yield from new
        yield from saved
        page = first = max(1, len(items) // PAGE_SIZE)  # one page back: what is known is skipped
        while not complete and (fetched := fetch_page(session, jenis, page, entity)):
            fresh = [i for i in fetched if i.path not in known]
            if not fresh and page > first:      # past the end BPK may repeat a page instead of an empty one
                break
            known |= {i.path for i in fresh}
            items += fresh
            yield from fresh
            page += 1
        if not complete:
            checked = today.isoformat()
        complete = True
    finally:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{i.path} {i.tag}".rstrip() + "\n" for i in items) + ("#complete\n" if complete else "")
                        + (f"#checked {checked}\n" if checked else ""))


ARCHIVES = {"zip", "rar", "7z"}   # not uploaded: their files are
OFFICE_ZIP = {"docx", "xlsx", "pptx", "odt", "ods", "odp"}


def extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def detect_format(content: bytes, filename: str) -> str:
    """What a downloaded file really is, from its first bytes (BPK's names are sometimes cut off,
    ".do"); the name only tells docx from xlsx from a plain zip, and doc from xls."""
    hint = extension(filename)
    if b"%PDF-" in content[:1024]:   # the PDF spec lets the header follow some junk (BOM, blank lines)
        return "pdf"
    if content.startswith(b"{\\rtf"):
        return "rtf"
    if content.startswith(b"Rar!"):
        return "rar"
    if content.startswith(b"7z\xbc\xaf\x27\x1c"):
        return "7z"
    if content.startswith(bytes.fromhex("d0cf11e0a1b11ae1")):   # the old Office formats
        return hint if hint in {"doc", "xls", "ppt"} else "doc"
    if content.startswith(b"PK\x03\x04"):                       # zip, and the new Office formats in it
        if hint in OFFICE_ZIP:
            return hint
        try:
            names = zipfile.ZipFile(io.BytesIO(content)).namelist()
        except zipfile.BadZipFile:
            return "zip"
        for folder, fmt in (("word/", "docx"), ("xl/", "xlsx"), ("ppt/", "pptx")):
            if any(n.startswith(folder) for n in names):
                return fmt
        return "zip"
    raise RuntimeError(f"{filename!r} is not a PDF, Office, RTF or archive file (starts with {content[:16]!r})")


MAX_EXTRACTED_BYTES = 500 * 1024 * 1024
MAX_EXTRACTED_FILES = 300
JUNK = {".ds_store", "thumbs.db", "desktop.ini"}


def unpack(content: bytes, fmt: str, dest: Path) -> list[tuple[str, Path]]:
    """Extract a zip, rar or 7z one level deep into ``dest``: [(path inside the archive, file)] in
    path order. Refuses archives that are too big before extracting; symlinks and junk are left out."""
    exe = next((e for e in ("7zz", "7z") if shutil.which(e)), None)
    if exe is None:
        raise RuntimeError("7zip (7zz or 7z) is needed to extract archives")
    dest.mkdir(parents=True)
    archive = dest.parent / f"{dest.name}.{fmt}"
    archive.write_bytes(content)
    # no stdin: an encrypted archive must fail, not wait for a password
    run = dict(stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
    try:
        listing = subprocess.run([exe, "l", "-slt", "-bd", "-y", str(archive)], text=True, check=True, **run).stdout
    except subprocess.CalledProcessError:
        raise RuntimeError("cannot read it (password protected headers, or damaged)") from None
    if re.search(r"^Encrypted = \+", listing, re.MULTILINE):
        raise RuntimeError("password protected")
    sizes = [int(n) for n in re.findall(r"^Size = (\d+)$", listing, re.MULTILINE)]
    if sum(sizes) > MAX_EXTRACTED_BYTES or len(sizes) > MAX_EXTRACTED_FILES:
        raise RuntimeError(f"too big to extract ({len(sizes)} entries, {sum(sizes)} bytes)")
    try:
        subprocess.run([exe, "x", "-y", "-bd", f"-o{dest}", str(archive)], check=True, **run)
    except subprocess.CalledProcessError:
        raise RuntimeError("extraction failed (wrong or missing password, or damaged)") from None
    found = [p for p in dest.rglob("*") if p.is_file() and not p.is_symlink()
             and p.name.lower() not in JUNK and "__MACOSX" not in p.parts]
    return sorted(((str(p.relative_to(dest)).encode("utf-8", "replace").decode(), p) for p in found),
                  key=lambda x: x[0].lower())


# why a run leaves a regulation alone for good (written after its path in data/listing, until
# --retry-skipped); anything else that goes wrong (network, rate limit, Cloudflare) is tried again
def permanent_tag(e: Exception) -> str | None:
    msg = str(e)
    if isinstance(e, ValueError) and msg.startswith(("invalid id", "invalid regulation id")):
        return "invalid-id"
    if "Uploaded content is unacceptable" in msg:
        return "rejected"
    return None


REJECTED_SYNTAX = "Syntax error detected in pdf data"
SPAM_OR_RATE_ERRORS = ("Please reduce your request rate", "appears to be spam", "503", "429", "Slow Down")
_last_ia_upload = 0.0
# archive.org's spam guard ("appears to be spam") judges the whole account by how fast uploads
# arrive, however many shards send them. One archiver went ~1 regulation a minute without trouble,
# so all the shards together aim at one upload per UPLOAD_SECONDS; each shard waits that times the
# shards. The gap doubles whenever the guard fires and shrinks back after uploads that pass.
UPLOAD_SECONDS = 20.0
_base_gap = 3.0
_gap = 3.0


def wait_for_capacity(item: str, max_wait: int = 1800) -> None:
    """Block while archive.org says this key or item has too many tasks queued.

    Its S3 endpoint answers 503 "Please reduce your request rate" when the account's (or the item's)
    task queue is over its ration; asking first (?check_limit=1) is free, and retrying blind just
    burns time. Gives up quietly after max_wait: the upload then runs its own backoff.
    """
    url = (f"https://s3.us.archive.org/?check_limit=1&accesskey={os.environ['IA_ACCESS_KEY']}"
           f"&bucket={item}")
    deadline = time.monotonic() + max_wait
    while True:
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                info = json.load(r)
        except Exception:
            return   # cannot tell: just try the upload
        if not info.get("over_limit"):
            return
        d = info.get("detail", {})
        if time.monotonic() >= deadline:
            return
        wait = 30 + random.uniform(0, 30)
        print(f"  ⏳ archive.org queue full for {item} ({d.get('limit_reason') or 'over limit'}: "
              f"key {d.get('accesskey_tasks_queued')}/{d.get('accesskey_ration')}, "
              f"item {d.get('bucket_tasks_queued')}/{d.get('bucket_ration')}); waiting {wait:.0f}s",
              flush=True)
        time.sleep(wait)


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
    global _last_ia_upload, _gap
    item = item_for(jenis, year)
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
    repaired_keys: set[str] = set()
    for attempt in range(1, 6):
        elapsed = time.monotonic() - _last_ia_upload
        if elapsed < _gap:
            time.sleep(_gap - elapsed)
        wait_for_capacity(item)
        try:
            responses = internetarchive.upload(
                item,
                files={k: str(p) for k, p in files_map.items()},
                metadata=metadata,
                headers={"X-Accept-Reduced-Priority": "1"},
                queue_derive=False,   # no OCR/derive task per file: those fill the task queue that triggers the 503s
                retries=3,
                retries_sleep=30,
                checksum=True,
                access_key=os.environ["IA_ACCESS_KEY"],
                secret_key=os.environ["IA_SECRET_KEY"],
            )
            _last_ia_upload = time.monotonic()
            _gap = max(_base_gap, _gap * 0.9)
            if not all(r.status_code in (200, None) for r in responses):
                raise RuntimeError(f"{item}: upload rejected ({[r.status_code for r in responses]})")
            return item, repaired_keys
        except Exception as e:
            _last_ia_upload = time.monotonic()
            msg = str(e)
            if "taken offline" in msg:
                _dark[item] = True   # taken down while we were uploading: leave the rest of its year
                raise
            if REJECTED_SYNTAX in msg:
                any_repaired = False
                for k, p in files_map.items():
                    if k not in repaired_keys and k.endswith(".pdf"):
                        repair_pdf(p)
                        repaired_keys.add(k)
                        any_repaired = True
                if any_repaired:
                    continue
            if any(err in msg for err in SPAM_OR_RATE_ERRORS) and attempt < 5:
                if "spam" in msg:
                    _gap = min(_gap * 2, 900.0)
                wait_sec = int(60 * attempt + random.uniform(0, 60))
                print(f"  ⏳ Rate-limit/spam guard on {item}, waiting {wait_sec}s (attempt {attempt}/5), gap {_gap:.0f}s...", flush=True)
                time.sleep(wait_sec)
                continue
            raise
    raise RuntimeError(f"Failed uploading to {item} after 5 attempts")


def process(session, listing, jenis: str, region: str | None, done: dict[str, str]) -> tuple[list[str], str]:
    """Archive the files of one regulation; returns (log lines, tag).

    Every file goes to the item of its jenis and year under its real extension (<id>.pdf,
    <id>_2.docx, ...). A zip, rar or 7z is not uploaded: its files are, one level deep. A single
    file takes the archive's place (<work>_<n>.<ext>); several are <work>_<n>_<k>.<ext> (n: the
    archive's place among BPK's files, k: counted in path order). The
    regulation gets the tag "archive" when an archive could not be extracted or held files that
    are not PDF, Office or RTF. Other tags: no-metadata, no-files."""
    detail_url = BASE + listing.path
    # the listing path names the year (/Details/4947/pp-no-29-tahun-2009): no request for a dead item
    if (m := re.search(r"-tahun-(\d{4})$", listing.path)) and item_is_dark(item_for(jenis, m[1])):
        return [], ""
    d = bpk.parse_detail(session.get(listing.path).text)
    if not d["meta"].get("Nomor"):
        return [f"skip {listing.path}: no metadata"], "no-metadata"
    work = bpk.work_id(d["meta"], jenis, region)
    if not d["files"]:
        return [f"skip {work}: no files on BPK"], "no-files"
    if done.get(work, detail_url) != detail_url:   # two regulations, one id: never overwrite
        return [f"skip {detail_url}: id {work} is taken by {done[work]}"], ""
    year = d["meta"]["Tahun"]
    lines: list[str] = []
    tag = ""
    with tempfile.TemporaryDirectory() as tmp:
        # (file id, format, BPK file, sha256 of the BPK file, path to upload, path inside its archive)
        downloaded: list[tuple[str, str, dict, str, Path, str | None]] = []
        for n, f in enumerate(d["files"], start=1):
            file_id = work if n == 1 else f"{work}_{n}"
            if file_id in done or f"{work}_{n}" in done:   # the second: an archive whose files are up
                continue
            content = session.get(f["url"]).content
            fmt = detect_format(content, f["filename"])
            bpk_sha = hashlib.sha256(content).hexdigest()
            if fmt not in ARCHIVES:
                path = Path(tmp) / f"{file_id}.{fmt}"
                path.write_bytes(content)
                downloaded.append((file_id, fmt, f, bpk_sha, path, None))
                continue
            try:
                inner = unpack(content, fmt, Path(tmp) / f"unpack{n}")
            except Exception as e:   # encrypted, damaged, too big, no 7zip
                lines.append(f"skip {work}_{n}: cannot extract {f['filename']}: {str(e)[:120]}")
                tag = "archive"
                continue
            usable: list[tuple[str, Path, str]] = []   # (path inside, file, format)
            for rel, src in inner:
                try:
                    inner_fmt = detect_format(src.read_bytes(), src.name)
                except RuntimeError:
                    lines.append(f"skip {rel} of {f['filename']}: not a PDF, Office or RTF file")
                    tag = "archive"
                    continue
                if inner_fmt in ARCHIVES:
                    lines.append(f"skip {rel} of {f['filename']}: an archive in an archive")
                    tag = "archive"
                    continue
                usable.append((rel, src, inner_fmt))
            for k, (rel, src, inner_fmt) in enumerate(usable, start=1):
                # one file in the archive takes the archive's own place (<work>_<n>); several are numbered
                fid = file_id if len(usable) == 1 else f"{work}_{n}_{k}"
                path = Path(tmp) / f"{fid}.{inner_fmt}"
                path.write_bytes(src.read_bytes())
                downloaded.append((fid, inner_fmt, f, bpk_sha, path, rel))

        if not downloaded:
            return lines, tag
        item, repaired_keys = upload_batch(jenis, year, {p.name: p for *_, p, _ in downloaded})
        entries = []
        for file_id, fmt, f, bpk_sha, path, rel in downloaded:
            uploaded = path.read_bytes()   # what archive.org has: differs from BPK's when repaired
            entry = {
                "id": file_id,
                "bpk_id": int(re.search(r"/Details/(\d+)", detail_url)[1]),   # shared by the files of a regulation
                "bpk_detail_url": detail_url,
                "bpk_url": f["url"],
                "bpk_filename": f["filename"],
                "bpk_sha256": bpk_sha,   # of BPK's file: for one taken from an archive, the archive
            }
            if rel:
                entry["inner_path"] = rel
            entry |= {
                "archive_item": item,
                "archive_url": f"https://archive.org/download/{item}/{path.name}",
                "sha256": hashlib.sha256(uploaded).hexdigest(),
                "bytes": len(uploaded),
                "repaired": path.name in repaired_keys,
                "uploaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            entries.append((file_id, entry))
    # written only once every file of the regulation is up, so a crash re-does the whole regulation
    for file_id, entry in entries:
        path = mapping_file(jenis, file_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(entry, sort_keys=False, allow_unicode=True))
    return lines + [f"ok   {e[0]} -> {e[1]['archive_url']}" for e in entries], tag


def walk(session, jenis: str, regions: dict[int, str], args) -> Iterator[tuple[str | None, Listing]]:
    """(region, regulation) of one jenis in BPK's listing (a regional type one region at a time)."""
    scopes = list(regions.items()) if jenis in bpk.REGIONAL else [(None, None)]
    for entity, region in scopes:
        if region and not owns(args.shard, f"{jenis}/{region}"):
            continue
        for listing in catalog(session, jenis, entity, region, args.rescan):
            yield region, listing


def shard_spec(text: str) -> tuple[int, int]:
    """'3/8' -> (3, 8): this archiver is shard 3 of 8."""
    i, n = (int(x) for x in text.split("/"))
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError(f"{text!r}: want i/n with 0 <= i < n")
    return i, n


def owns(shard: tuple[int, int], scope: str) -> bool:
    """Whether this shard works on ``scope`` (a jenis, or '<jenis>/<region>'). A scope has one
    listing file and its own mapping files, so no two shards touch the same file."""
    i, n = shard
    return n == 1 or zlib.crc32(scope.encode()) % n == i


def every_jenis() -> list[str]:
    """Central and ministry/agency types first, the (large) regional ones last."""
    return sorted(bpk.JENIS_ID, key=lambda j: j in bpk.REGIONAL)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("jenis", help="uu, perppu, pp, perpres, the slug of a BPK type (e.g. "
                    "peraturan-menteri-keuangan), or 'all' for every type, central and ministry/agency ones first")
    ap.add_argument("--limit", type=int, default=0, help="stop after N regulations uploaded (0 = all)")
    ap.add_argument("--budget-minutes", type=float, default=0,
                    help="stop starting new regulations after this long (0 = no limit)")
    ap.add_argument("--rescan", action="store_true",
                    help="walk the listing of BPK again from page 1, not just its front (finds late additions)")
    ap.add_argument("--retry-skipped", action="store_true",
                    help="look again at regulations tagged in data/listing (no-files, invalid-id, archive, ...)")
    ap.add_argument("--shard", type=shard_spec, default=(0, 1),
                    help="i/n: work only on the scopes (a jenis, or a region of a regional jenis) that hash to i of n; "
                         "n archivers with i = 0 … n-1 never touch the same regulation")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between BPK requests")
    args = ap.parse_args()

    session = Session(delay=args.delay, state=Path(os.environ.get("BPK_STATE_FILE", "bpk-state.json")))
    uploaded, left, blocked = 0, False, False
    global _base_gap, _gap
    _base_gap = _gap = max(3.0, UPLOAD_SECONDS * args.shard[1])
    deadline = time.monotonic() + args.budget_minutes * 60
    try:
        if args.jenis == "all" or args.jenis not in bpk.JENIS_ID:
            bpk.load_jenis(session)   # the types of BPK's /Jenis page, besides uu, perppu, pp, perpres
        if args.jenis != "all" and args.jenis not in bpk.JENIS_ID:
            sys.exit(f"unknown jenis {args.jenis!r}; try 'all' or e.g. peraturan-menteri-keuangan")
        regions = bpk.load_regions()
        for jenis in (every_jenis() if args.jenis == "all" else [args.jenis]):
            if jenis not in bpk.REGIONAL and not owns(args.shard, jenis):
                continue
            print(f"== {jenis}", flush=True)
            done = mapped(jenis)
            done_urls = set(done.values())
            for region, listing in walk(session, jenis, regions, args):
                if listing.tag and not args.retry_skipped:
                    continue
                if BASE + listing.path in done_urls and not listing.tag:
                    continue
                if args.budget_minutes and time.monotonic() >= deadline:
                    left = True
                    break
                try:
                    lines, tag = process(session, listing, jenis, region, done)
                except Challenged:
                    raise
                except Exception as e:
                    print(f"FAIL {listing.path}: {type(e).__name__}: {e}")
                    if tag := permanent_tag(e):
                        listing.tag = tag
                    continue
                listing.tag = tag
                print("\n".join(lines), flush=True)
                uploaded += sum(l.startswith("ok") for l in lines) > 0
                if args.limit and uploaded >= args.limit:
                    break
            if left or (args.limit and uploaded >= args.limit):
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
