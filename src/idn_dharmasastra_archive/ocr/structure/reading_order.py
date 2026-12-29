"""Put the right-hand fragments of split printed lines back after their left-hand fragments.

On justified scans Indra cuts one printed line into fragments at wide gaps, and its
learned order model sometimes emits a right-hand fragment after the next printed
line: "yang mengatur perseroan terbatas. mengenai". The boxes and words are right and
only the order is wrong. This repairs the order from the boxes and moves existing
text only: nothing is added, dropped or edited except whitespace. When a moved line
cannot be found exactly once in the markdown and the blocks, the page is left as it is.
"""

from __future__ import annotations

import re

WINDOW = 8              # fragments of one printed line lie at most this many readable lines apart
SAME_ROW = 0.4          # centres closer than this many line heights share a printed line
MAX_GAP = 6.0           # widest gap, in line heights, that still splits one printed line
NEIGHBOUR = (0.6, 3.4)  # rows this many heights above or below may span the gap
INLINE = r"(?:[^\S\n]+|[^\S\n]*\n[^\S\n]*)"  # whitespace without a blank line


def fragment_groups(items: list[list[float]]) -> list[list[int]]:
    """Groups of boxes that are fragments of one printed line, each by first position.

    Two boxes are fragments of one printed line when they sit on the same row, lie close
    together in the stored order, and the empty strip between them is spanned by the boxes of the
    row above or below. The gutter between real columns is empty on every row, so a row that
    shows the same strip unspanned, between boxes that are not fragments themselves, vetoes the pair.
    """
    def centre(k: int) -> float:
        return (items[k][1] + items[k][3]) / 2

    def sides(first: int, second: int):
        """The strip between two boxes and, for the row above and below, whether it is spanned and what shows it empty."""
        unit = max(items[first][3] - items[first][1], items[second][3] - items[second][1])
        left, right = sorted((first, second), key=lambda k: items[k][0])
        low, high = items[left][2], items[right][0]
        if unit <= 0 or abs(centre(first) - centre(second)) > SAME_ROW * unit or not -0.25 * unit <= high - low <= MAX_GAP * unit:
            return None
        low, high = min(low, high), max(low, high)
        row = (centre(first) + centre(second)) / 2
        found = []
        for side in (-1, 1):
            near = sorted((box[0], k) for k, box in enumerate(items) if k not in (first, second)
                          and NEIGHBOUR[0] * unit <= side * (centre(k) - row) <= NEIGHBOUR[1] * unit)
            reach = low
            for left_edge, k in near:
                if left_edge > reach + unit:
                    break
                reach = max(reach, items[k][2])
            holes = [(items[b][0] - items[a][2], a, b) for _, a in near for _, b in near
                     if items[a][2] <= low + 0.5 * unit and items[b][0] >= high - 0.5 * unit
                     and abs(centre(a) - centre(b)) <= SAME_ROW * unit]
            hole = min(holes)[1:] if holes else None
            found.append((reach >= high - 0.5 * unit, hole))
        return found

    pairs = {}
    for first in range(len(items)):
        for second in range(first + 1, min(first + WINDOW + 1, len(items))):
            found = sides(first, second)
            if found:
                pairs[first, second] = found
    spanned = {pair for pair, found in pairs.items() if any(span for span, _ in found)}
    while True:  # a veto can leave another pair's veto standing, so repeat until nothing changes
        vetoed = {pair for pair in spanned
                  if any(hole and not span and tuple(sorted(hole)) not in spanned for span, hole in pairs[pair])}
        if not vetoed:
            break
        spanned -= vetoed
    parent = list(range(len(items)))

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for first, second in spanned:
        parent[find(second)] = find(first)
    groups: dict[int, list[int]] = {}
    for k in range(len(items)):
        groups.setdefault(find(k), []).append(k)
    return sorted(groups.values())


def line_order(lines: list[dict], tables: list[list[float]]) -> list[int]:
    """Indices of ``lines`` in reading order, changed only where one printed line was split.

    Each group of fragments becomes one unit at the place of its first fragment, left to right.
    A fragment may only move ahead of lines printed below its own row; a group that would jump
    a line above or beside it keeps the stored order. Lines without text or box, and lines
    inside a table box, keep their places.
    """
    kept = [index for index, line in enumerate(lines)
            if (line.get("text") or "").strip() and line.get("box") and not any(
                box[0] <= (line["box"][0] + line["box"][2]) / 2 <= box[2]
                and box[1] <= (line["box"][1] + line["box"][3]) / 2 <= box[3] for box in tables)]
    boxes = [lines[index]["box"] for index in kept]
    groups = fragment_groups(boxes)
    while True:
        moved = [k for group in groups for k in sorted(group, key=lambda k: boxes[k][0])]
        place = {k: position for position, k in enumerate(moved)}
        owner = {k: number for number, group in enumerate(groups) for k in group}
        bad = {owner[later] for later in range(len(boxes)) for earlier in range(later)
               if place[later] < place[earlier]
               and (boxes[earlier][1] + boxes[earlier][3] - boxes[later][1] - boxes[later][3]) / 2
               < SAME_ROW * 1.5 * (boxes[later][3] - boxes[later][1])}
        if not bad:
            break
        groups = [[k] for number, group in enumerate(groups) for k in group if number in bad] + [
            group for number, group in enumerate(groups) if number not in bad]
        groups.sort()
    order = list(range(len(lines)))
    for slot, k in zip(kept, moved):
        order[slot] = kept[k]
    return order


def changed_runs(order: list[int]) -> list[tuple[int, int]]:
    """Ranges ``(start, end)`` that ``order`` shuffles within themselves."""
    runs, start, top = [], 0, -1
    for position, index in enumerate(order):
        top = max(top, index)
        if top == position:
            if order[start:position + 1] != list(range(start, position + 1)):
                runs.append((start, position))
            start = position + 1
    return runs


def swap_in(text: str, before: list[str], after: list[str], separator: str) -> list[tuple[int, int, str]]:
    """Every place in ``text`` where the lines ``before`` read in a row, with their text in the order ``after``."""
    words = [r"\s+".join(map(re.escape, line.split())) for line in before]
    spans = []
    for found in re.finditer(f"({separator})".join(words), text):
        gaps = found.groups()
        spans.append((found.start(), found.end(), "".join(
            " ".join(line.split()) + (gaps[k] if k < len(gaps) else "") for k, line in enumerate(after))))
    return spans


def restore_order(reading: dict) -> dict:
    """The reading with split lines back in order, or the reading itself when nothing can move safely.

    ``reading`` holds Indra's ``markdown``, ``lines`` and ``blocks``. The result has the same keys.
    """
    lines, blocks = reading["lines"], reading["blocks"]
    tables = [block["bbox"] for block in blocks if block.get("label") == "Table" and block.get("bbox")]
    order = line_order(lines, tables)
    runs = changed_runs(order)
    if not runs:
        return reading
    fixes = [([lines[index]["text"] for index in range(start, end + 1) if lines[index]["text"].strip()],
              [lines[index]["text"] for index in order[start:end + 1] if lines[index]["text"].strip()])
             for start, end in runs]
    markdown = reading["markdown"]
    replacements = [swap_in(markdown, before, after, INLINE) for before, after in fixes]
    if any(len(found) != 1 for found in replacements):
        return reading
    for found in sorted((found[0] for found in replacements), reverse=True):
        markdown = markdown[:found[0]] + found[2] + markdown[found[1]:]
    new_blocks = [dict(block) for block in blocks]
    for before, after in fixes:
        homes = [(number, found) for number, block in enumerate(new_blocks)
                 for found in swap_in(block["text"], before, after, r"\s+")]
        if len(homes) != 1:
            return reading
        number, (start, end, text) = homes[0]
        new_blocks[number]["text"] = new_blocks[number]["text"][:start] + text + new_blocks[number]["text"][end:]
    return {**reading, "markdown": markdown, "lines": [lines[index] for index in order], "blocks": new_blocks}
