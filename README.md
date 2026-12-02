# idn-dharmasastra-archive

Archive of Indonesian regulation PDFs from [peraturan.bpk.go.id](https://peraturan.bpk.go.id)
(JDIH BPK) on [archive.org](https://archive.org), with a mapping from each archive.org copy back
to its BPK original.

## How it works

The workflow `.github/workflows/archive-bpk.yml` (manual run) does, for one type of regulation
(`uu`, `perppu`, `pp`, `perpres`, a regional type such as `perda`, a ministry or agency type, or `all` of them):

1. Walks BPK's listing (the pages already walked are kept in `data/listing/<jenis>.txt`, or
   `data/listing/<jenis>/<region>.txt` for regional types, so a run only reads what is new) and downloads each regulation's PDFs.
2. Uploads each PDF to archive.org.
3. Commits one mapping file per PDF to this repo.

Regulations that already have a mapping are skipped, so runs resume. A run stops starting new
regulations after 5 h 25 min (GitHub stops jobs at 6 h), commits, and starts the next run by
itself while work is left. Runs started with `only` or by failing do not chain.

## Ids and layout

Ids are `<jenis>_<nomor>_<tahun>`, e.g. `uu_4_2009` or `peraturan-menteri-keuangan_12_2020`. Regional ids carry the region, since every region has its own no. 5: `perda-kab-kudus_5_2026`. Regional types are walked one region at a time with BPK's `entitas` filter; `data/regions.yaml` maps each entitas id to its slug (`517: kab-aceh-timur`). Two regulations never share an id: the second is reported and left out. A
regulation with several PDFs gets `uu_4_2009_2`, `uu_4_2009_3`, …

| What | Where |
|---|---|
| archive.org item (one per type and year) | `peraturan-indonesia-<jenis>-<tahun>` |
| file in the item | `<id>.pdf` |
| download URL | `https://archive.org/download/peraturan-indonesia-<jenis>-<tahun>/<id>.pdf` |
| mapping | `data/mapping/<jenis>/<tahun>/<id>.yaml` |

A mapping file:

```yaml
id: uu_4_2009
bpk_id: 38578   # the number in bpk_detail_url; the PDFs of one regulation share it
bpk_detail_url: https://peraturan.bpk.go.id/Details/38578/uu-no-4-tahun-2009
bpk_url: https://peraturan.bpk.go.id/Download/...
bpk_filename: ...
archive_item: peraturan-indonesia-uu-2009
archive_url: https://archive.org/download/peraturan-indonesia-uu-2009/uu_4_2009.pdf
sha256: ...
bytes: 123456
uploaded_at: '2026-11-27T10:00:00+00:00'
```

## Running

Actions → *Archive BPK PDFs* → Run workflow.

| Input | Meaning |
|---|---|
| `jenis` | `uu`, `perppu`, `pp`, `perpres`, the regional `perda`, `perbup`, `pergub`, `perwali`, `qanun`, `perdasus-papua`, `perda-istimewa`, any other type of BPK's *Jenis* page as lowercase words with dashes (`peraturan-menteri-keuangan`), or `all` (the regional ones come last) |
| `limit` | max regulations to upload (0 = all; runs chain by themselves) |
| `rescan` | walk BPK's whole listing again (slow, ~3 s a page), to find regulations added in the middle of it; a normal run only reads the front and what is new. Chained runs do not repeat it |
| `only` | just these ids, comma-separated (e.g. `uu_4_2009,uu_31_1999`); never chains |

Try `only=uu_4_2009`, `limit=1` first.

## Using the mapping from another repo

Actions → *Release mapping* → Run workflow (when an *Archive BPK PDFs* chain has finished) publishes
the mapping as a GitHub release tagged with the date. Always the newest:

```
https://github.com/frenicohansen/idn-dharmasastra-archive/releases/latest/download/mapping.jsonl.gz
https://github.com/frenicohansen/idn-dharmasastra-archive/releases/latest/download/mapping-uu.jsonl.gz   # one type
```

One JSON object per line: `id`, `jenis`, `nomor`, `tahun`, `part` (1, or 2 for `<id>_2`, …),
`bpk_id` (the number in the detail URL; every PDF of a regulation shares it, so group by it),
`bpk_detail_url` (the regulation's page on BPK, the lookup key), `bpk_url` (the PDF on BPK, where
it came from; it may stop working, so do not rely on it staying live), `bpk_filename`,
`archive_url`, `sha256`, `bytes`, `verified` (checked on archive.org). `SHA256SUMS` is in the release too.

```
curl -sL .../releases/latest/download/mapping.jsonl.gz | zcat | jq -r 'select(.verified) | .archive_url'
```

## License

See [LICENSE](LICENSE).
