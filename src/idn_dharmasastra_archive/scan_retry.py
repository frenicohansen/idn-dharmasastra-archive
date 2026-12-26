"""Generate alternate readings for difficult scan pages using the pinned Indra model."""

import argparse
import json
from contextlib import closing
from pathlib import Path


def retry_pages(pages: list[dict], outline: list[dict]) -> dict[int, str]:
    targets = {}
    seen = {node["id"]: node for node in outline}
    by_page = {page["page"]: page for page in pages}
    for node in outline:
        gap = node.get("review", {})
        if gap.get("reason") != "possible_article_number_gap":
            continue
        earlier = seen[gap["after"]]["page"]
        for number in range(max(earlier, node["page"] - 2), node["page"] + 1):
            page = by_page.get(number, {})
            if page.get("extraction_source") == "ocr":
                targets[number] = "rendered_scan"
    for page in pages:
        if page.get("extraction_source") != "ocr":
            continue
        confidence = [line["conf"] for line in page["lines"] if isinstance(line.get("conf"), (int, float))]
        if len(confidence) >= 8 and sum(value < 0.7 for value in confidence) / len(confidence) >= 0.28:
            targets[page["page"]] = "strong_ink_contrast"
    return targets


def run(pdf: Path, targets: dict[str, str], dpi: int, cores: int) -> dict:
    import indra_ocr
    import numpy as np
    import pypdfium2
    from indra_ocr.cli import line_json

    converter = indra_ocr.load(threads=cores, dpi=dpi, math=False, words=True, furniture=True)
    records = {}
    with pypdfium2.PdfDocument(str(pdf)) as document:
        for number, variant in targets.items():
            index = int(number) - 1
            with closing(document[index]) as page:
                scale = converter.page_scale(page)
                with closing(page.render(scale=scale, grayscale=True)) as bitmap:
                    image = bitmap.to_numpy()
                    if image.ndim == 3:
                        image = image[..., 0]
                    if variant == "strong_ink_contrast":
                        image = np.clip(np.rint((image.astype(np.float32) - 110) * (255 / 68)), 0, 255).astype(np.uint8)
                    result = converter.ocr(np.ascontiguousarray(image))
            records[number] = {
                "page": index, "source": result.source, "note": result.note,
                "rotation": result.rotation, "skew": result.skew,
                "blocks": result.blocks, "markdown": result.markdown,
                "lines": [line_json(line) for line in result.lines],
                "variant": variant, "render_dpi": scale * 72,
            }
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("targets", type=Path)
    parser.add_argument("--dpi", type=int, required=True)
    parser.add_argument("--cores", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.pdf, json.loads(args.targets.read_text()), args.dpi, args.cores), ensure_ascii=False))
