"""Shared source handling: mapping YAMLs and verified source PDFs."""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import yaml

from ..build_release import ID, Loader
from .record import OFFICE_FORMATS, OFFICE_INPUT_LIMIT

def load_mapping(path: Path) -> dict:
    entry = yaml.load(path.read_text(encoding="utf-8"), Loader)
    if not isinstance(entry, dict):
        raise ValueError(f"{path}: expected a mapping")
    file_id = entry.get("id")
    if not isinstance(file_id, str) or file_id != path.stem or not ID.fullmatch(file_id):
        raise ValueError(f"{path}: invalid file ID")
    if type(entry.get("bpk_id")) is not int or entry["bpk_id"] < 1:
        raise ValueError(f"{path}: invalid BPK ID")
    sha256 = entry.get("sha256")
    if not isinstance(sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", sha256):
        raise ValueError(f"{path}: invalid SHA-256")
    url = entry.get("archive_url")
    if not isinstance(url, str):
        raise ValueError(f"{path}: missing Archive URL")
    source = urlsplit(url)
    if (
        source.scheme != "https"
        or source.netloc != "archive.org"
        or not source.path.startswith("/download/")
        or Path(source.path).stem != file_id
        or not re.fullmatch(r"\.[a-z0-9]+", Path(source.path).suffix)
    ):
        raise ValueError(f"{path}: expected a mapped archive.org download for {file_id}")
    match = ID.fullmatch(file_id)
    return {
        "id": file_id,
        "bpk_id": entry["bpk_id"],
        "bpk_detail_url": entry.get("bpk_detail_url"),
        "bpk_url": entry.get("bpk_url"),
        "bpk_filename": entry.get("bpk_filename"),
        "archive_url": url,
        "sha256": sha256,
        "format": Path(source.path).suffix[1:],
        "part": int(match["part"] or 1),
        "inner": int(match["inner"]) if match["inner"] else None,
        "inner_path": entry.get("inner_path"),
    }

def select_mappings(paths: list[Path]) -> dict[int, list[dict]]:
    groups = defaultdict(list)
    seen = {}
    for path in paths:
        entry = load_mapping(path)
        # Match the archive's base ID and its numbered file and member suffixes.
        base = entry["id"][:ID.fullmatch(entry["id"]).end("tahun")]
        main_path = path.with_name(f"{base}.yaml")
        relatives = [main_path, *path.parent.glob(f"{base}_*.yaml")]
        for candidate in (entry, *(load_mapping(p) for p in relatives if p != path and p.is_file())):
            if candidate["bpk_id"] != entry["bpk_id"]:
                continue
            key = candidate["id"]
            if key in seen and seen[key] != candidate:
                raise ValueError(f"conflicting mappings for {key}")
            if key not in seen:
                seen[key] = candidate
                groups[candidate["bpk_id"]].append(candidate)
    for files in groups.values():
        files.sort(key=lambda item: (item["part"], item["inner"] or 0, item["id"]))
    return groups

def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_file(entry: dict, local_dir: Path, cache: Path, fetch: bool) -> Path:
    name = f"{entry['id']}.{entry['format']}"
    expected = entry["sha256"]
    local = local_dir / name
    if local.is_file():
        if file_hash(local) != expected:
            raise ValueError(f"SHA-256 mismatch for {local}")
        return local
    cached = cache / expected / name
    if cached.is_file() and file_hash(cached) == expected:
        return cached
    if not fetch:
        raise FileNotFoundError(f"{local} is absent. Supply the original or use --fetch.")
    cached.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cached.parent) as temp:
        downloaded = Path(temp) / name
        with urlopen(entry["archive_url"], timeout=60) as response, downloaded.open("wb") as stream:
            if entry["format"] in OFFICE_FORMATS:
                remaining = OFFICE_INPUT_LIMIT
                while chunk := response.read(1024 * 1024):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("Office source exceeds 32 MiB")
                    stream.write(chunk)
            else:
                shutil.copyfileobj(response, stream)
        if file_hash(downloaded) != expected:
            raise ValueError(f"SHA-256 mismatch for downloaded {name}")
        downloaded.replace(cached)
    return cached
