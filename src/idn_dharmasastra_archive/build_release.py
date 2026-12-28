"""Bundle data/mapping into the files of a GitHub release.

Writes to the output directory (default `dist`):
  mapping.jsonl.gz          every mapping, one JSON object per line
  mapping-<jenis>.jsonl.gz  the same, one file per type of regulation
  SHA256SUMS

Line: id, jenis, nomor, tahun, part, inner, inner_path, bpk_id, bpk_detail_url, bpk_url, bpk_filename, archive_url, format, sha256,
bytes, verified (true when the file was checked on archive.org). `part` is 1 for a regulation's
first file, 2 for `<id>_2`, ... A file taken from an archive is `<work>_<part>_<inner>`: `part` is the
archive's place among BPK's files, `inner` its number in it and `inner_path` its path inside; the
BPK fields are the archive's. `nomor` is the number in the id, or, for a number BPK prints with a slash (148/PMK.02/2021,
which the id has as 148-pmk-02-2021), the number as printed (`bpk_nomor` of the mapping). `bpk_id` is the number in the detail URL (/Details/<bpk_id>/...):
the PDFs of one regulation share it.

Usage: build-release [outdir]
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

MAPPING = Path("data/mapping")
ID = re.compile(r"^.+?_(?P<nomor>[^_]+)_(?P<tahun>\d{4})(?:_(?P<part>\d+)(?:_(?P<inner>\d+))?)?$")
Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def line(path: Path) -> dict:
    e = yaml.load(path.read_text(), Loader)
    m = ID.match(e["id"])
    return {
        "id": e["id"],
        "jenis": path.relative_to(MAPPING).parts[0],
        "nomor": e.get("bpk_nomor") or (m["nomor"] if m else None),   # the printed number when the id changed it
        "tahun": int(m["tahun"]) if m else None,
        "part": int(m["part"] or 1) if m else 1,
        "inner": int(m["inner"]) if m and m["inner"] else None,   # n-th file taken from the archive that is `part`
        "inner_path": e.get("inner_path"),
        "bpk_id": e["bpk_id"],
        "bpk_detail_url": e["bpk_detail_url"],
        "bpk_url": e["bpk_url"],
        "bpk_filename": e["bpk_filename"],
        "archive_url": e["archive_url"],
        "format": e["archive_url"].rsplit(".", 1)[-1],   # pdf, docx, xlsx, ...
        "sha256": e["sha256"],
        "bytes": e["bytes"],
        "verified": "verified_at" in e,
    }


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    out.mkdir(parents=True, exist_ok=True)
    allfile = gzip.open(out / "mapping.jsonl.gz", "wt", encoding="utf-8")
    total = 0
    for folder in sorted(p for p in MAPPING.iterdir() if p.is_dir()):
        with gzip.open(out / f"mapping-{folder.name}.jsonl.gz", "wt", encoding="utf-8") as f:
            for path in sorted(folder.rglob("*.yaml")):
                row = json.dumps(line(path), ensure_ascii=False) + "\n"
                f.write(row)
                allfile.write(row)
                total += 1
    allfile.close()
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.glob("*.gz"))]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"done {total} mapping(s) in {len(sums)} file(s) in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
