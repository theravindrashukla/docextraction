"""Reading order on pages with text columns. A column gutter is an empty vertical strip in the middle of the page with
long text lines on both sides. Lines that cross a gutter (titles, abstracts, wide captions) cut the page into bands;
inside a band the left column is read first, then the next one. Pages without gutters keep the order of the PDF.

Input: lines = list of dict(bbox=(x0, y0, x1, y1), text=str, dir=(cos, sin)); W = page width in points.
  gutters(lines, W) -> list of x positions of gutters ([] = one column)
  order(lines, W)   -> the same line dicts in reading order
Self-test: python columns.py --selftest"""

# ---- settings
MIN_LINES = 14           # fewer lines than this: no columns
MAX_LINE_FRAC = 0.62     # lines wider than this share of the page cross the gutter and are ignored when looking for it
MIN_GUTTER = 10          # points of empty strip
SEARCH = (0.2, 0.8)      # gutters are looked for in this part of the page width
PROSE_LINES = 6          # long text lines needed on each side of a gutter (table cells are short)
PROSE_FRAC = 0.6         # a prose line fills this share of its column
PROSE_CHARS = 25
CROSS_TOL = 0.03         # share of lines that may cross a gutter (centred titles, notes) without closing it


def gutters(lines, W):
    """x positions of column gutters, or []"""
    body = [l for l in lines if abs(l["dir"][0]) > 0.99 and (l["bbox"][2] - l["bbox"][0]) < MAX_LINE_FRAC * W]
    if len(body) < MIN_LINES:
        return []
    cover = [0] * (int(W) + 2)
    for l in body:
        for x in range(int(l["bbox"][0]), int(l["bbox"][2]) + 1):
            cover[x] += 1
    tol = max(2, CROSS_TOL * len(body))
    cuts, x = [], int(SEARCH[0] * W)
    while x < SEARCH[1] * W:
        if cover[x] <= tol:
            x1 = x
            while x1 < SEARCH[1] * W and cover[x1] <= tol:
                x1 += 1
            if x1 - x >= MIN_GUTTER:
                cuts.append((x + x1) / 2)
            x = x1
        x += 1
    out = []
    for c in cuts:
        left = [l for l in body if l["bbox"][2] <= c]
        right = [l for l in body if l["bbox"][0] >= c]
        # prose columns: several long lines on each side (table cells are short)
        def prose(ls, lo, hi):
            return sum((l["bbox"][2] - l["bbox"][0]) >= PROSE_FRAC * (hi - lo) and len(l["text"]) > PROSE_CHARS for l in ls)
        lo, hi = min(l["bbox"][0] for l in body), max(l["bbox"][2] for l in body)
        if prose(left, lo, c) >= PROSE_LINES and prose(right, c, hi) >= PROSE_LINES:
            out.append(c)
    return out


def order(lines, W):
    cuts = gutters(lines, W)
    if not cuts:
        return lines
    def col(l):
        mid = (l["bbox"][0] + l["bbox"][2]) / 2
        return sum(mid > c for c in cuts)
    def crosses(l):
        return any(l["bbox"][0] < c - 3 and l["bbox"][2] > c + 3 for c in cuts) or abs(l["dir"][0]) <= 0.99
    idx = sorted(range(len(lines)), key=lambda i: (lines[i]["bbox"][1], lines[i]["bbox"][0]))
    out, band = [], []
    def flush():
        for c in range(len(cuts) + 1):
            out.extend(sorted((i for i in band if col(lines[i]) == c), key=lambda i: (lines[i]["bbox"][1], lines[i]["bbox"][0])))
        band.clear()
    for i in idx:
        if crosses(lines[i]):
            flush(); out.append(i)
        else:
            band.append(i)
    flush()
    return [lines[i] for i in out]


def _selftest():
    mk = lambda x0, y, x1, t: dict(bbox=(x0, y, x1, y + 10), text=t, dir=(1.0, 0.0))
    left = [mk(50, 100 + 12 * i, 285, "left column line number %d with enough text" % i) for i in range(10)]
    right = [mk(310, 100 + 12 * i, 545, "right column line number %d with enough text" % i) for i in range(10)]
    title = [mk(50, 60, 545, "A title that crosses both columns of the page and is long")]
    mixed = title + [x for pair in zip(left, right) for x in pair]          # interleaved row by row
    out = order(mixed, 595)
    texts = [l["text"] for l in out]
    assert texts[0].startswith("A title") and texts[1:11] == [l["text"] for l in left] and texts[11:] == [l["text"] for l in right], texts[:3]
    assert order(left, 595) == left and gutters(left, 595) == []
    print("columns.py selftest ok")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
