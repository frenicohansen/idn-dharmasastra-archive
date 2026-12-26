"""Export checksum-verified benchmark images and manifests for Google Colab."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from corpus_triage import ROOT, SCRATCH, acquire

MANIFESTS = {"full": "unseen-full-page-eval.json", "crops": "ocr-regression-crops.json"}


def render_inputs(manifests, root, source_for):
    """Render the full pages with Poppler and the frozen crops with PDFium."""
    import pypdfium2 as pdfium
    from PIL import Image

    seen = set()
    for group, manifest in manifests.items():
        out = root / group
        out.mkdir(parents=True, exist_ok=True)
        for case in manifest["cases"]:
            case_id = case["id"]
            if not case_id or Path(case_id).name != case_id or (group, case_id) in seen:
                raise ValueError(f"Invalid or duplicate case ID: {case_id}")
            seen.add((group, case_id))
            source = source_for(case)
            target = out / f"{case_id}.png"
            page = case["page"]
            dpi = manifest["dpi"]
            if group == "full":
                subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi),
                                "-singlefile", "-png", str(source), str(target.with_suffix(""))],
                               check=True, timeout=120, capture_output=True)
            else:
                with closing(pdfium.PdfDocument(str(source))) as document:
                    with closing(document[page - 1]) as pdf_page:
                        width, height = pdf_page.get_size()
                        scale = min(dpi / 72, (100e6 / max(width * height, 1)) ** 0.5)
                        with closing(pdf_page.render(scale=scale, grayscale=True)) as bitmap:
                            image = bitmap.to_pil()
                            x1, y1, x2, y2 = case["box"]
                            if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
                                raise ValueError(f"{case_id}: crop outside the rendered page")
                            image.crop(case["box"]).save(target)
            with Image.open(target) as image:
                image.verify()
            yield target


def export_bundle(examples, output):
    if not output.resolve().is_relative_to(SCRATCH):
        raise ValueError(f"Output must be beneath {SCRATCH}")
    manifests = {group: json.loads((examples / name).read_text()) for group, name in MANIFESTS.items()}
    for group, count in (("full", 12), ("crops", 15)):
        if len(manifests[group]["cases"]) != count or manifests[group]["dpi"] != 300:
            raise ValueError(f"Unexpected {group} benchmark size or DPI")
    verified = {}

    def source_for(case):
        key = case["file_id"], case["sha256"]
        if key not in verified:
            row = {**case, "archive_url": case.get("archive_url") or case["url"]}
            verified[key] = acquire(row, SCRATCH / "sources", 90)
        return verified[key]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        root = Path(work)
        staged = root / "bundle.zip"
        with ZipFile(staged, "w") as archive:
            for path in render_inputs(manifests, root, source_for):
                archive.write(path, path.relative_to(root))
            for name in MANIFESTS.values():
                archive.write(examples / name, name)
        staged.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=SCRATCH / "colab-eval-bundle.zip")
    args = parser.parse_args()
    export_bundle(ROOT / "docs/examples", args.out)
    print(args.out)
