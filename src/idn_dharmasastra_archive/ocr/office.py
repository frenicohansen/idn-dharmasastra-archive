"""Read structured Office content without assigning print pages to the original."""

from __future__ import annotations

import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path
from xml.parsers import expat
from .office_odf import read_flat_odf

FORMATS = frozenset({"doc", "docx", "rtf", "xls", "xlsx"})
SPREADSHEETS = frozenset({"xls", "xlsx"})
ENGINE = "libreoffice"
MIB = 1024 * 1024
INPUT_LIMIT = 32 * MIB
MEMBER_LIMIT = 32 * MIB
OUTPUT_LIMIT = 64 * MIB
PROFILE = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry">
  <item oor:path="/org.openoffice.Office.Common/Security/Scripting">
    <prop oor:name="DisableMacrosExecution" oor:op="fuse"><value>true</value></prop>
  </item>
  <item oor:path="/org.openoffice.Office.Writer/Content/Update">
    <prop oor:name="Link" oor:op="fuse"><value>0</value></prop>
    <prop oor:name="Field" oor:op="fuse"><value>false</value></prop>
    <prop oor:name="Chart" oor:op="fuse"><value>false</value></prop>
  </item>
  <item oor:path="/org.openoffice.Office.Calc/Content/Update">
    <prop oor:name="Link" oor:op="fuse"><value>1</value></prop>
  </item>
</oor:items>
"""


def reject_doctype(*args):
    raise ValueError("Office XML contains a DTD")


def validate_source(path: Path, fmt: str) -> set[str]:
    """Bound OOXML expansion before LibreOffice sees it, and detect packaged visuals."""
    if path.stat().st_size > INPUT_LIMIT:
        raise ValueError("Office source exceeds 32 MiB")
    with path.open("rb") as stream:
        signature = stream.read(8)
    if fmt in {"doc", "xls"}:
        if signature != bytes.fromhex("d0cf11e0a1b11ae1"):
            raise ValueError("expected an OLE Office file")
        return set()
    if fmt == "rtf":
        if not signature.startswith(b"{\\rtf"):
            raise ValueError("expected RTF")
        # Picture destinations sometimes survive even when a converter drops their contents.
        return {"embedded_office_visual"} if re.search(rb"\\(?:pict|object)(?![a-zA-Z])", path.read_bytes()) else set()

    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if len(members) > 4096 or sum(member.file_size for member in members) > 96 * MIB:
                raise ValueError("Office ZIP exceeds 4,096 entries or 96 MiB uncompressed")
            names, reasons = set(), set()

            def relationship(tag, attrs):
                if tag.rsplit("|", 1)[-1] == "Relationship" and attrs.get("TargetMode") == "External":
                    kind = attrs.get("Type", "").rsplit("/", 1)[-1]
                    if kind in {"image", "oleObject", "package"}:
                        reasons.add("embedded_office_visual")
                    if kind != "hyperlink":
                        reasons.add("office_external_content_omitted")

            for member in members:
                name = member.filename
                if (name in names or name.startswith("/") or "\\" in name or ".." in name.split("/")
                        or member.flag_bits & 1 or stat.S_ISLNK(member.external_attr >> 16)
                        or member.file_size > MEMBER_LIMIT
                        or member.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}):
                    raise ValueError(f"unsafe or oversized Office ZIP member: {name!r}")
                names.add(name)
                if name.lower().endswith((".xml", ".rels")):
                    parser = expat.ParserCreate(namespace_separator="|")
                    parser.StartDoctypeDeclHandler = reject_doctype
                    if name.lower().endswith(".rels"):
                        parser.StartElementHandler = relationship
                    with archive.open(member) as stream:
                        while chunk := stream.read(65536):
                            parser.Parse(chunk, False)
                        parser.Parse(b"", True)
            main = "word/document.xml" if fmt == "docx" else "xl/workbook.xml"
            if main not in names or "[Content_Types].xml" not in names:
                raise ValueError(f"expected a {fmt.upper()} package")
    except (zipfile.BadZipFile, expat.ExpatError, RuntimeError) as exc:
        raise ValueError(f"invalid Office ZIP: {exc}") from exc
    media = ("word/media/", "xl/media/", "word/embeddings/", "xl/embeddings/")
    if any(n.startswith(media) and not n.endswith("/") for n in names):
        reasons.add("embedded_office_visual")
    return reasons


def convert(path: Path, fmt: str, target: str) -> bytes:
    """Run LibreOffice with an isolated, networkless mount namespace and profile."""
    tools = [shutil.which(name) for name in ("prlimit", "bwrap", "libreoffice")]
    if not all(tools):
        raise ValueError("Office conversion requires LibreOffice, bubblewrap and prlimit")
    limits, sandbox, office = tools
    office = Path(office).resolve()
    input_name = f"source.{fmt}"
    extension = target.split(":", 1)[0]
    with tempfile.TemporaryDirectory(prefix="laws-office-") as work:
        root = Path(work)
        profile = root / "profile"
        profile.mkdir()
        (profile / "registrymodifications.xcu").write_text(PROFILE, encoding="utf-8")
        out = root / "out"
        out.mkdir()
        command = [
            limits, f"--fsize={OUTPUT_LIMIT}", "--as=2147483648", "--cpu=85", "--",
            sandbox, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--ro-bind-try", "/bin", "/bin", "--ro-bind-try", "/lib", "/lib",
            "--ro-bind-try", "/lib64", "/lib64", "--ro-bind-try", "/etc/fonts", "/etc/fonts",
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--proc", "/proc", "--dev", "/dev", "--size", str(128 * MIB), "--tmpfs", "/tmp",
            "--bind", str(profile), "/profile/user", "--bind", str(out), "/out",
            "--ro-bind", str(path.resolve()), f"/in/{input_name}", "--chdir", "/tmp",
            "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin", "--setenv", "LANG", "C.UTF-8",
            "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "MAX_CONCURRENCY", "1",
        ]
        if not office.is_relative_to("/usr"):
            install = office.parent.parent
            command += ["--ro-bind", str(install), "/opt/office"]
            office = Path("/opt/office") / office.relative_to(install)
        command += [
            str(office), "-env:UserInstallation=file:///profile", "--headless", "--nologo", "--nodefault",
            "--norestore", "--convert-to", target, "--outdir", "/out", f"/in/{input_name}",
        ]
        with (root / "stderr").open("w+b") as errors:
            result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=errors, timeout=90)
            output = out / f"source.{extension}"
            if result.returncode or output.is_symlink() or not output.is_file() or output.stat().st_size == 0:
                errors.seek(0)
                detail = errors.read(2048).decode("utf-8", "replace").strip()
                fallback = f"exit {result.returncode}" if result.returncode else "no usable output"
                raise ValueError(f"LibreOffice conversion failed: {detail or fallback}")
        if output.stat().st_size >= OUTPUT_LIMIT:
            raise ValueError("Office conversion output exceeds 64 MiB")
        return output.read_bytes()


def read_document(path: Path, entry: dict) -> dict:
    fmt = entry["format"]
    spreadsheet = fmt in SPREADSHEETS
    reasons = validate_source(path, fmt)
    raw = convert(path, fmt, "fods" if spreadsheet else "fodt")
    blocks, reading_reasons = read_flat_odf(raw, spreadsheet)
    reasons.update(reading_reasons)
    text = "\n\n".join(block["text"] for block in blocks if block["text"].strip())
    if not text.strip():
        reasons.add("office_no_extractable_text")
    if "embedded_office_visual" in reasons:
        blocks.append({"label": "Picture", "text": ""})
    return {
        # The schema's sequence slot is used by outline and table IDs, not as a source page.
        "page": 1, "source_page": None, "source_url": entry["archive_url"], "tier": 1,
        "selected_engine": ENGINE, "status": "needs_review" if reasons else "auto_accepted",
        "quality": {"route": "review_office" if reasons else "accept_native", "reasons": sorted(reasons)},
        "candidates": {ENGINE: {"text": text, "blocks": blocks}},
    }
