# Legal status, comparable dataset cards, and hosting options

Research notes prepared for publishing the Indonesian Regulations Open Dataset. None of this document is legal advice.

## 1. Legal status of law texts in Indonesia

Under **Law No. 28 of 2014 on Copyright** (*Undang-Undang Nomor 28 Tahun 2014 tentang Hak Cipta*), **Article 42** (*Pasal 42*) excludes statutory regulations from copyright protection.

Indonesian text, from the official BPK record ([Details/38690](https://peraturan.bpk.go.id/Details/38690/uu-no-28-tahun-2014)) and the archived scan ([`uu_28_2014.pdf`, page 20](https://archive.org/download/peraturan-indonesia-uu-2014/uu_28_2014.pdf#page=20)):

> **Pasal 42**
> Tidak ada Hak Cipta atas hasil karya berupa:
> a. hasil rapat terbuka lembaga negara;
> b. peraturan perundang-undangan;
> c. pidato kenegaraan atau pidato pejabat pemerintah;
> d. putusan pengadilan atau penetapan hakim; dan
> e. kitab suci atau simbol keagamaan.

Plain-English translation:

> **Article 42**
> There is no copyright in works in the form of:
> (a) results of open meetings of state institutions;
> (b) statutory regulations (*peraturan perundang-undangan*);
> (c) state speeches or speeches of government officials;
> (d) court decisions or judicial determinations; and
> (e) holy scriptures or religious symbols.

The official explanation (*Penjelasan*) for Article 42 reads only *"Cukup jelas"* ("Sufficiently clear").

### Practical caveats to keep in mind

1. **Annexes created by third parties.** Some regulations attach maps, technical standards, or international treaties in their *Lampiran*. Whether Article 42 covers third-party works incorporated into an annex can be fact-specific. This dataset keeps maps as links to `archive.org` rather than redistributing extracted images.
2. **Non-regulatory instruments.** Article 42 letter b names *peraturan perundang-undangan* (statutory regulations as categorized under Law No. 12 of 2011). Some archived items are presidential decrees (*Keputusan Presiden*) or instructions (*Instruksi Presiden*) whose administrative character differs from general regulations.
3. **BPK metadata and abstracts.** While statutory text has no copyright, Law No. 28 of 2014 protects compilations of works or data (*kompilasi Ciptaan atau data*, Article 40 paragraph 1 letter r). BPK's website lists no explicit reuse licence and displays a BPK copyright notice in its footer. For that reason, this project omits BPK's prose abstracts and keeps only factual bibliographic fields, status, and citation relations, attributed to BPK with `read_at`.
4. **Licences of tools and models.** Code in this repository is Apache-2.0; compiled dataset metadata is CC0 1.0 (`data/LICENSE`). Every OCR engine used to produce published text (Indra 1.3.1 `tiny`, `indra-mixed`, LightOnOCR-2-1B, PP-OCRv5 mobile models, `page-script-id-agent`, Tesseract `tessdata_best`) is Apache-2.0. Indra's `default` model has a restrictive output licence and is never used. The fastText language-ID model (`NeuML/language-id-quantized`, CC BY-SA 3.0) is used only to emit ISO 639 tags and is not packaged into the dataset files.

## 2. What comparable open law datasets put in their cards

| Dataset | Source | Key card sections | What we match or add |
| --- | --- | --- | --- |
| **Pile of Law** | [huggingface.co/datasets/pile-of-law/pile-of-law](https://huggingface.co/datasets/pile-of-law/pile-of-law) | Summary, supported tasks, languages, data instances/fields/splits, curation rationale, source data, annotations, PII/sensitive info, social impact, biases, known limitations, curators, licensing, citation | Plain summary, explicit field table and JSON Schema, honest known-gaps file, licence separation (law texts vs compilation), citation block |
| **MultiEURLEX** | [huggingface.co/datasets/nlpaueb/multi_eurlex](https://huggingface.co/datasets/nlpaueb/multi_eurlex) | Overview of EU legislation across 23 languages, label taxonomy, data structure, splits, creation/source provenance, licensing, citation | Explicit regulation-type taxonomy, ISO 639 language labels for multilingual treaty annexes, BPK provenance |
| **Caselaw Access Project (CAP)** | [huggingface.co/datasets/free-law/Caselaw_Access_Project](https://huggingface.co/datasets/free-law/Caselaw_Access_Project) | Digitization overview (volume and coverage), OCR/post-processing pipeline notes, schema/fields, public-domain / CC0 licensing and bulk access | Plain 10-sentence pipeline description, explicit OCR quality tiers, raw readings preserved in `pages/` |
| **Open Australian Legal Corpus** | [huggingface.co/datasets/isaacus/open-australian-legal-corpus](https://huggingface.co/datasets/isaacus/open-australian-legal-corpus) | Multijurisdictional coverage (federal + states), JSONL schema and keys, supported tasks, collection pipeline link, licensing | National + regional coverage breakdown, JSONL schema with automated test enforcement |
| **Existing Indonesian HF corpora** (`horelulus/ID_REG_Parsed`, `Azzindani/ID_REG_RAG_2611`, `horelulus/ID_Regulations`) | [ID_REG_Parsed](https://huggingface.co/datasets/horelulus/ID_REG_Parsed), [ID_REG_RAG_2611](https://huggingface.co/datasets/Azzindani/ID_REG_RAG_2611) | Coverage counts, Parquet/PDF format, brief licensing tag | Adds what those lack: per-page `archive.org` scan links, explicit quality/doubt labels with blind-audited error rates, raw OCR evidence, BPK status/relations, and honest coverage gaps |

Common expectations across strong legal dataset cards:
1. State clearly whether text is **as-enacted** or **consolidated**, and whether any human proofread it.
2. Document **exact provenance** (source portal, capture date, file hashes, page links).
3. Separate **legal status of primary law** from the **licence of the dataset compilation and code**.
4. Give **copy-pasteable loading code** and a **machine-checkable schema**.
5. Report **coverage gaps and measured OCR error rates** up front.

## 3. Hosting requirements: Hugging Face vs Zenodo

### Expected size and file count

- **Measured on the 120-law rehearsal sample (5,195 pages):** `regulations/` is 2.28 MB and `pages/` is 2.47 MB (`4.75 MB` total, ~0.91 KB/page combined; `index.csv` is 27 KB).
- **Projected for ~2.0 million pages (current ~79k mapped laws):** roughly **2 GB** compressed (estimated ~1 GB `regulations/` + ~1 GB `pages/` in earlier 3,308-page sizing; larger long annexes could push this to **2–4 GB**).
- **Projected if scaled to all ~310,438 BPK laws:** roughly **8–15 GB** compressed.
- **File count:** The mapping already spans **103 base regulation types**, so an unpacked dataset holds **~211 files** (`103` regulation `.jsonl.gz` + `103` page `.jsonl.gz` + `index.csv`, `README.md`, `schema.json`, `known-gaps.md`, `LICENSE`).

### Platform comparison

| Requirement | Hugging Face Datasets | Zenodo |
| --- | --- | --- |
| **Storage limit** | No hard repo cap; free accounts include generous public storage (~5 TB public quota). Individual files up to 50 GB via Git LFS/Xet (5 GB via browser); chunks under 20 GB recommended ([Storage limits](https://huggingface.co/docs/hub/storage-limits)). | **50 GB** default per record; users can self-allocate up to **150 GB** extra allowance (up to **200 GB** per record) via *Manage storage* ([Zenodo Help](https://help.zenodo.org)). |
| **File count limit** | Up to **100,000 files** per repository and **10,000 per folder** ([Storage limits](https://huggingface.co/docs/hub/storage-limits)). Fits ~211 unpacked files directly. | **100 files maximum per record.** More than 100 files must be packaged into `.zip` or `.tar` archives ([Zenodo Help](https://help.zenodo.org)). **Unpacked ~211 files will not upload directly.** |
| **Card / metadata** | Root `README.md` with YAML frontmatter (`license`, `language`, `task_categories`, `tags`, `configs`, `size_categories`) ([Dataset Cards](https://huggingface.co/docs/hub/datasets-cards)). Needs explicit `configs` (`regulations` and `pages`) so the Dataset Viewer does not merge incompatible schemas. | Structured DataCite JSON metadata (upload type `Dataset`, title, creators, publication date, description, license `cc0-1.0`, optional keywords and related URLs). |
| **DOI and versioning** | Optional DataCite DOI generated from repository settings; locks repository against deletion or rename ([DOI docs](https://huggingface.co/docs/hub/doi)). New DOI per version. | Automatic permanent DataCite **Version DOI** for each immutable snapshot plus a **Concept DOI** that always resolves to the newest version. DOIs can be reserved before upload. |
| **Preservation & audience** | Strongest discovery for NLP/ML engineers; supports per-type downloads, HTTP streaming, and Python `datasets`. Commercial platform. | CERN-backed long-term academic archive; standard for legal scholars, libraries, and formal citations. No streaming or per-type browsing inside bundled archives. |

## 4. Recommendation

**Publish on both Hugging Face and Zenodo, with one canonical DOI (Zenodo's):**

1. **Primary access on Hugging Face** — upload the unpacked dataset (`index.csv`, `regulations/<type>.jsonl.gz`, `pages/<type>.jsonl.gz`, `README.md`, `schema.json`, `known-gaps.md`, `LICENSE`).
   - Users can download a single regulation type (for example `regulations/uu.jsonl.gz`) or stream without unpacking a multi-gigabyte archive.
   - Keep the two explicit `configs` (`regulations` and `pages`) in the `README.md` YAML header so the Dataset Viewer handles both schemas cleanly.
   - Fill `size_categories` and all `TO FILL` fields before upload. Do **not** mint a second conflicting DOI on Hugging Face if publishing a Zenodo mirror.
2. **Archival release snapshot on Zenodo** — package the two directories into uncompressed `.tar` archives (`regulations.tar` and `pages.tar`, since the files inside are already `.jsonl.gz`) alongside loose `index.csv`, `README.md`, `schema.json`, `known-gaps.md`, and `LICENSE`.
   - That keeps the deposit to **7 files** (well below Zenodo's 100-file cap) and **2–15 GB** (well below Zenodo's 50 GB default quota).
   - Reserve the Zenodo DOI before uploading so the final `README.md` citation block on both Zenodo and Hugging Face carries the exact same Concept/Version DOI.

If the owner prefers **a single platform** for the initial preview release, start with **Hugging Face** (unpacked per-type files, zero archive bundling overhead, direct access for programmers and existing Indonesian legal dataset users, and optional DataCite DOI support when ready to lock the release).
