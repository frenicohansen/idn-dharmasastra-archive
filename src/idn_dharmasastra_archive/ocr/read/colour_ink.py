"""Detect coloured ink over black print and fade only the coloured ink out of a scanned page.

Stamps and signatures are mostly blue, purple, red or green; the law itself is printed in black. On a
page without coloured ink ``has_colour_fast`` returns False in a couple of milliseconds on a 1/8 stride.
Pages with tinted or yellowed paper, golden coats of arms, coloured logos/URLs without black text,
scanner colour fringes, narrow vertical streaks, or solid coloured map fills are left alone.

When genuine coloured ink overlaps black print on at least one Indra text line, ``fade_image`` fades
only the pixels inside the connected coloured-ink regions (smoothly pushing light coloured ink toward
paper white while keeping dark print under the ink at ``max(R, G, B)``). Pixels outside coloured ink
stay bit-for-bit identical to the original gray render.

Imports of ``cv2`` and ``numpy`` are lazy so the module loads in environments without OpenCV.
"""

from __future__ import annotations

from .indra import invalid_page

VERSION = 1

# Pages above this many pixels at 300 DPI (maps and posters: a 490 MP page took 11 to 13 GB) skip the colour step
MAX_PIXELS = 60_000_000

# Fast pre-check thresholds (on 1/8 stride of 300 DPI, ~37 DPI)
FAST_STRIDE = 8
FAST_SAT = 30
FAST_MIN_PIXELS = 6

# Local white balance & colour ink detection (~100 DPI)
GRID = (8, 10)          # columns, rows of local background tiles
PAPER_FLOOR = 150.0     # darker tiles (black scanner border) fall back to page paper
COL_SAT = 32            # white-balanced max-min chroma floor for coloured ink (catches faint purple stamps)
COL_MIN_MAX = 215       # coloured ink must be darker than paper in at least one channel
DARK_BORDER = 60        # pixels darker than this in all channels are scanner borders, not coloured ink
BLACK_MAX = 145         # neutral dark print: max channel below this and low saturation
BLACK_SAT = 32

# Connected-component filters at ~100 DPI (drops chromatic fringes, narrow scanner streaks, solid map fills)
MIN_CC_AREA = 16
MAX_SOLID_SHARE = 0.05
MAX_SOLID_FILL = 0.40

# Per-line criteria for coloured ink touching black print (~100 DPI)
LINE_MIN_PIXELS = 12
LINE_MIN_COLOUR = 0.015
LINE_MIN_OVERLAP = 4
LINE_MIN_BLACK = 0.04
LINE_MIN_BLACK_RATIO = 0.40
LINE_MIN_ALNUM = 2

# Smooth selective fade (300 DPI): blend saturation 28..58, ramp brightness 135..180 toward paper white
FADE_SAT_LO = 28.0
FADE_SAT_SPAN = 30.0
FADE_LUM_LO = 135.0
FADE_LUM_HI = 180.0


def _warm_yellow(b, g, r):
    """Aged yellowed/tan/sepia paper and golden emblems: R > B, G > B, with G well above B."""
    return (r > b) & (g > b) & ((g - b) * 10 > 3 * (r - b)) & (r >= g - 10)


def has_colour_fast(bgr) -> bool:
    """Quick ~2 ms check on a 1/8 stride of a 300 DPI BGR image: False means the page has no coloured ink."""
    import numpy as np

    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        return False
    small = bgr[::FAST_STRIDE, ::FAST_STRIDE]
    if small.size == 0:
        return False
    paper = np.maximum(np.percentile(small.reshape(-1, 3), 85, axis=0), PAPER_FLOOR)
    wb = np.clip(small.astype(np.float32) * (255.0 / paper), 0, 255).astype(np.uint8)
    b, g, r = wb[:, :, 0].astype(np.int16), wb[:, :, 1].astype(np.int16), wb[:, :, 2].astype(np.int16)
    mx = wb.max(axis=2).astype(np.int16)
    mn = wb.min(axis=2).astype(np.int16)
    col = ((mx - mn) >= FAST_SAT) & (mn < COL_MIN_MAX) & ~_warm_yellow(b, g, r) & (small.max(axis=2) >= DARK_BORDER)
    return int(col.sum()) >= FAST_MIN_PIXELS


def colour_masks(bgr):
    """Compute ``(col_clean, black, tiles)`` at ~100 DPI from a BGR page render.

    ``col_clean`` is a boolean mask of genuine connected coloured ink (excluding tinted/yellowed paper,
    scanner chromatic fringes, narrow vertical streaks, and giant solid map fills). ``black`` is neutral
    dark print. ``tiles`` is the 8x10 local paper white-balance table.
    """
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1300:
        scale = 1000.0 / max_dim
        small = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    sh, sw = small.shape[:2]
    paper_global = np.maximum(np.percentile(small[::2, ::2].reshape(-1, 3), 85, axis=0), PAPER_FLOOR)
    gx, gy = GRID
    ys = np.linspace(0, sh, gy + 1).astype(int)
    xs = np.linspace(0, sw, gx + 1).astype(int)
    tiles = np.empty((gy, gx, 3), dtype=np.float32)
    for row in range(gy):
        for col_idx in range(gx):
            patch = small[ys[row]:ys[row + 1], xs[col_idx]:xs[col_idx + 1]]
            if patch.size:
                sample = patch[::2, ::2] if patch.shape[0] >= 4 and patch.shape[1] >= 4 else patch
                est = np.percentile(sample.reshape(-1, 3), 85, axis=0)
                tiles[row, col_idx] = est if est.min() >= PAPER_FLOOR else paper_global
            else:
                tiles[row, col_idx] = paper_global
    bg = cv2.resize(tiles, (sw, sh), interpolation=cv2.INTER_LINEAR)
    wb = np.clip(small.astype(np.float32) * (255.0 / bg), 0, 255).astype(np.uint8)
    b, g, r = wb[:, :, 0].astype(np.int16), wb[:, :, 1].astype(np.int16), wb[:, :, 2].astype(np.int16)
    mx = wb.max(axis=2).astype(np.int16)
    mn = wb.min(axis=2).astype(np.int16)
    sat = mx - mn
    raw_col = (sat >= COL_SAT) & (mn < COL_MIN_MAX) & ~_warm_yellow(b, g, r) & (small.max(axis=2) >= DARK_BORDER)
    black = (mx < BLACK_MAX) & (sat < BLACK_SAT)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(raw_col.astype(np.uint8), connectivity=8)
    col_clean = np.zeros((sh, sw), dtype=bool)
    page_area = max(sh * sw, 1)
    for k in range(1, n_cc):
        x, y, cw, ch, area = stats[k]
        if area < MIN_CC_AREA:
            continue
        if (cw <= 2 and ch >= 10) or (cw <= 3 and ch >= 5 * cw) or (ch <= 2 and cw >= 20):
            continue
        if area > MAX_SOLID_SHARE * page_area and area / max(cw * ch, 1) > MAX_SOLID_FILL:
            continue
        col_clean[y:y + ch, x:x + cw] |= (labels[y:y + ch, x:x + cw] == k)
    return col_clean, black, tiles


def touched_lines(col_clean, black, lines: list[dict], shape300: tuple[int, int], rotation: int = 0) -> dict[str, dict]:
    """Raw Indra lines whose box holds genuine coloured ink overlapping black print, keyed by line index string.

    ``shape300`` is ``(height, width)`` of the 300 DPI render in its raw (PDF) frame; ``rotation`` is the
    quarter-turn rotation (0, 90, 180, 270) Indra applied to reach the upright frame of ``lines``.
    """
    import cv2
    import numpy as np

    if not lines or not col_clean.any():
        return {}
    rot = rotation % 360
    col_al = np.ascontiguousarray(np.rot90(col_clean, -rot // 90)) if rot else col_clean
    blk_al = np.ascontiguousarray(np.rot90(black, -rot // 90)) if rot else black
    sh, sw = col_al.shape[:2]
    h300, w300 = (shape300[1], shape300[0]) if rot in (90, 270) else shape300[:2]
    if h300 <= 0 or w300 <= 0:
        return {}
    sx, sy = sw / w300, sh / h300
    col_dil = cv2.dilate(col_al.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    cob = col_dil & blk_al
    found: dict[str, dict] = {}
    for idx, line in enumerate(lines):
        box = line.get("box")
        if not box or len(box) != 4:
            continue
        if sum(ch.isalnum() for ch in line.get("text", "")) < LINE_MIN_ALNUM:
            continue
        x0 = max(0, int(box[0] * sx) - 3)
        y0 = max(0, int(box[1] * sy) - 2)
        x1 = min(sw, int(box[2] * sx) + 3)
        y1 = min(sh, int(box[3] * sy) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        area = (x1 - x0) * (y1 - y0)
        cpx = int(col_al[y0:y1, x0:x1].sum())
        if cpx < LINE_MIN_PIXELS:
            continue
        cfrac = cpx / area
        if cfrac < LINE_MIN_COLOUR:
            continue
        cobpx = int(cob[y0:y1, x0:x1].sum())
        if cobpx < LINE_MIN_OVERLAP:
            continue
        bpx = int(blk_al[y0:y1, x0:x1].sum())
        bfrac = bpx / area
        if bfrac < LINE_MIN_BLACK or bfrac < LINE_MIN_BLACK_RATIO * cfrac:
            continue
        found[str(idx)] = {"colour": round(cfrac, 4), "black": round(bfrac, 4), "pixels": cpx, "overlap": cobpx}
    return found


def fade_image(bgr, orig_gray, col_clean, tiles):
    """Fade only pixels inside the dilated ``col_clean`` regions; everything else stays ``orig_gray``.

    Memory stays near 30 bytes a pixel of the box around the coloured ink, which is why ``MAX_PIXELS``
    bounds the pages this runs on.
    """
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    dil = cv2.dilate(col_clean.astype(np.uint8), np.ones((7, 7), np.uint8))
    region = cv2.resize(dil, (w, h), interpolation=cv2.INTER_LINEAR) > 0
    rows, cols = np.flatnonzero(region.any(axis=1)), np.flatnonzero(region.any(axis=0))
    if not rows.size:
        return orig_gray.copy()
    out = orig_gray.copy()
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    sub_bgr = bgr[y0:y1, x0:x1]
    sub_reg = region[y0:y1, x0:x1]
    sub_orig = orig_gray[y0:y1, x0:x1].astype(np.float32)

    wb = sub_bgr.astype(np.float32)
    wb *= 255.0 / cv2.resize(tiles, (w, h), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
    np.clip(wb, 0, 255, out=wb)
    t = wb.max(axis=2)
    t -= wb.min(axis=2)
    t -= FADE_SAT_LO
    t /= FADE_SAT_SPAN
    np.clip(t, 0.0, 1.0, out=t)
    t[~sub_reg | _warm_yellow(wb[:, :, 0], wb[:, :, 1], wb[:, :, 2])] = 0.0
    del wb

    m = sub_bgr.max(axis=2).astype(np.float32)
    hi = float(np.percentile(orig_gray[::8, ::8], 50))
    ramp = np.clip((m - FADE_LUM_LO) / max(FADE_LUM_HI - FADE_LUM_LO, 1.0), 0.0, 1.0)
    target = m + np.maximum(hi - m, 0.0) * ramp
    out[y0:y1, x0:x1] = np.clip(sub_orig * (1.0 - t) + target * t, 0, 255).astype(np.uint8)
    return out


def invalid_faded_reading(value: object) -> str | None:
    """Why ``value`` cannot be stored as ``candidates['indra_tiny_faded']``, or None."""
    if not isinstance(value, dict):
        return "is not an object"
    if problem := invalid_page(value):
        return problem
    if value.get("version") != VERSION:
        return "has an unknown version"
    touched = value.get("touched")
    if not isinstance(touched, dict) or not touched:
        return "has no touched lines"
    for key, info in touched.items():
        if not (isinstance(key, str) and key.isdigit() and isinstance(info, dict)):
            return "has invalid touched line entry"
        if not (isinstance(info.get("colour"), (int, float)) and isinstance(info.get("black"), (int, float))
                and isinstance(info.get("pixels"), int) and isinstance(info.get("overlap"), int)):
            return "has malformed touched line metrics"
    return None
