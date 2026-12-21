"""Table image + word boxes -> cell grid, using the fine-tuned Table Transformer for structure only.

Text always comes from the source words (PDF text layer, or OCR), never from the model.
  python tatr_extract.py synthetic            # held-out generated tables, exact gold
  python tatr_extract.py real --pdf X.pdf [--ocr] [--ref digital.json] --out out.json
"""
from . import _paths
import argparse, os, difflib, json, re, time

import pymupdf
import torch
from PIL import Image
from . import gap_model
from . import pdf_words
from transformers import AutoImageProcessor, TableTransformerForObjectDetection

TABLE, COLUMN, ROW, COLHEADER, PROJECTED, SPANNING = range(6)
CANVAS = 1008
INTERVAL = re.compile(r"\(-?\d[\d.]*,-?\d[\d.]*\)")      # '(-7.58,5.78)' is a cell of its own, next to its estimate
FOOTNOTE = re.compile(r"(Notes?:|NOTES?:|Source:|End of treatment |\[\d+\] )")


class Extractor:
    def __init__(self, path, device):
        self.proc = AutoImageProcessor.from_pretrained(path)
        self.model = TableTransformerForObjectDetection.from_pretrained(path).to(device).eval()
        self.device = device
        self.line_rows = True
        self.gap_cols = True
        self.rescue = not os.environ.get("NO_RESCUE")     # scans: read cells that hold ink but no detected word
        self.overlap = not os.environ.get("NO_OVERLAP")               # a word goes to the column it overlaps most, not the one with the nearest centre
        self.splitter = None              # a model from gap_model.py replaces the hand-written column rules

    def boxes(self, img, thr=0.5):
        px = self.proc(images=img, return_tensors="pt")["pixel_values"]
        h, w = px.shape[2:]
        canvas = torch.zeros(1, 3, CANVAS, CANVAS); canvas[:, :, :h, :w] = px      # same framing as in training
        mask = torch.zeros(1, CANVAS, CANVAS, dtype=torch.long); mask[:, :h, :w] = 1
        with torch.no_grad():
            out = self.model(pixel_values=canvas.to(self.device), pixel_mask=mask.to(self.device))
        size = (CANVAS * img.height / h, CANVAS * img.width / w)
        r = self.proc.post_process_object_detection(out, threshold=thr, target_sizes=[size])[0]
        return [(int(c), float(s), [float(v) for v in b]) for s, c, b in zip(r["scores"], r["labels"], r["boxes"])]

    def grid(self, img, words, exact=True):
        """words: [text, x0, y0, x1, y1] in image pixels. Returns (header names, body rows)."""
        det = self.boxes(img)
        rows = nms([d for d in det if d[0] == ROW], 1)
        cols = nms([d for d in det if d[0] == COLUMN], 0)
        model_rows, model_cols = list(rows), list(cols)      # what the model alone saw (layout_check compares sources)
        if self.line_rows and words:      # rows are the text lines themselves; the model only supplies columns/header
            rows = text_lines(words)
        heads = [d[2] for d in det if d[0] == COLHEADER]
        spans = [d[2] for d in det if d[0] == SPANNING]
        self.review = False
        self.rule_cols = None
        self.ambiguous = []               # words that straddle two columns: look at these first
        if self.gap_cols and exact and words:      # exact word positions: columns come from the whitespace
            if self.splitter:
                gc, glued = gap_model.columns(self.splitter, words, heads, gap_model.column_edges(det))
            else:
                gc, glued = gap_columns(words, heads)
            self.rule_cols = gc
            if gc:
                self.review = len(gc) != len(cols)      # the two column methods disagree: have a person look
                cols, words = gc, glued
                rows = text_lines(words)
                if READER is not None and self.rescue:
                    words = words + rescue_cells(img, rows, cols, words)
        if getattr(self, "force_cols", None):          # layout_check: columns added after a cross-check, used for one re-run
            cols = self.force_cols
        self.sources = dict(model_rows=model_rows, model_cols=model_cols, rule_cols=self.rule_cols, rows=rows, cols=cols,
                            heads=heads, spans=spans, words=words, img=img)
        if not rows or not cols:
            return [], []
        cells = [[[] for _ in cols] for _ in rows]
        is_head = [any(h[1] <= (r[1] + r[3]) / 2 <= h[3] for h in heads) for r in rows]
        for w in words:                      # a line that holds results is never part of the heading
            if re.search(r"\d \(\s*<?[\d.]+%\)", w[0]):
                is_head[nearest(rows, (w[2] + w[4]) / 2, 1)] = False
        nums = {}
        for w in words:                      # so is a line of bare numbers: the model's header box can run over the whole table
            if re.fullmatch(r"-?\d+(\.\d+)?", w[0]):
                i = nearest(rows, (w[2] + w[4]) / 2, 1)
                nums[i] = nums.get(i, 0) + 1
        for i, n in nums.items():
            if n >= 3:
                is_head[i] = False
        for w in words:
            cx, cy = (w[1] + w[3]) / 2, (w[2] + w[4]) / 2
            i, j = nearest(rows, cy, 1), nearest(cols, cx, 0)
            if self.gap_cols and exact and not is_head[i] and not re.search(r"\d", w[0]):
                j = nearest(cols, w[1] + 1, 0)
            if self.overlap and not is_head[i]:
                j, amb = by_overlap(cols, w, j)
                if amb:
                    self.ambiguous.append(w[0])
            targets = [j]
            if is_head[i]:      # a group label belongs to every column its spanning cell covers
                for s in spans:
                    if s[0] <= cx <= s[2] and s[1] <= cy <= s[3]:
                        targets = [k for k, c in enumerate(cols) if s[0] <= (c[0] + c[2]) / 2 <= s[2]] or [j]
            for k in targets:
                cells[i][k].append(w)
        text = [[join(c) for c in r] for r in cells]
        for r in text:                       # dotted leaders and stray marks after a row label are not part of the label
            r[0] = LEADER.sub("", r[0])
        self.layout = layout_text(rows, words)
        header = [" ".join(t[k] for t, h in zip(text, is_head) if h and t[k]) for k in range(len(cols))]
        body = [i for i in range(len(rows)) if not is_head[i] and any(text[i])]
        return header, merge_wrapped([text[i] for i in body], [[w for c in cells[i] for w in c] for i in body])


LEADER = re.compile(r"(?<=[A-Za-z0-9\)\]])(?:\s*[.•·_~:\-]){2,}\s*$|(?<=[A-Za-z])\s*[•·_~\-]\s*$")


NUMBER = re.compile(r"-?\d+(\.\d+)?")


def rescue_cells(img, rows, cols, words):
    """The box detector misses single digits that sit between drawn rules. Rows and columns are known, so look into each
    empty cell of a number row: with the drawn rules masked out, any ink left is read by our own reader and kept only if it
    is a plain number the reader is sure of."""
    import numpy as np
    grey = np.asarray(img.convert("L"), np.float32)
    H, W = grey.shape
    h = sorted(w[4] - w[2] for w in words)[len(words) // 2]
    got = []
    for r in rows:
        inrow = [w for w in words if r[1] <= (w[2] + w[4]) / 2 <= r[3]]
        if sum(bool(NUMBER.fullmatch(w[0])) for w in inrow) < 3:
            continue
        y0, y1 = int(max(r[1] - 0.15 * h, 0)), int(min(r[3] + 0.15 * h, H))
        for c in cols:
            if any(c[0] <= (w[1] + w[3]) / 2 <= c[2] for w in inrow):
                continue
            x0, x1 = int(max(c[0] - 0.3 * h, 0)), int(min(c[2] + 0.3 * h, W))
            if x1 - x0 < 4 or y1 - y0 < 8:
                continue
            tile = grey[y0:y1, x0:x1].copy()
            dark = (np.percentile(grey[y0:y1], 98) + np.percentile(grey[y0:y1], 1)) / 2
            ink = tile < dark
            ink[:, ink.mean(0) > 0.92] = False                    # a drawn vertical rule spans the whole height
            ink[ink.mean(1) > 0.8, :] = False                     # and a horizontal one the whole width
            for w in inrow:                                       # ink that belongs to a word already read is not new
                if w[1] < x1 and w[3] > x0:
                    ink[:, max(int(w[1]) - 3 - x0, 0):max(int(w[3]) + 3 - x0, 0)] = False
            cols_on, rows_on = np.flatnonzero(ink.sum(0)), np.flatnonzero(ink.sum(1))
            if len(cols_on) < 3 or len(rows_on) < 6 or ink.sum() < 25:
                continue
            a, b = max(cols_on[0] - 3, 0), min(cols_on[-1] + 4, tile.shape[1])
            top, bot = max(rows_on[0] - 3, 0), min(rows_on[-1] + 4, tile.shape[0])
            clean = np.where(ink, tile, 255.0)[top:bot, a:b]
            chars, centres, score = READER.read(clean.astype(np.uint8))
            text = "".join(chars).strip()
            if NUMBER.fullmatch(text) and score >= 0.8 and len(text) <= 4:
                got.append([text, x0 + a, y0 + top, x0 + b, y0 + bot])
    return got


def by_overlap(cols, w, default):
    """Column with the largest horizontal overlap with the word; also says whether a second column takes >25% of it."""
    ov = [max(0.0, min(w[3], c[2]) - max(w[1], c[0])) for c in cols]
    best = max(range(len(cols)), key=lambda k: ov[k])
    if ov[best] <= 0:
        return default, False
    rest = sorted(ov)[-2] if len(ov) > 1 else 0
    return best, rest > 0.25 * (w[3] - w[1])


def layout_text(rows, words):
    """The table as monospace text: every word at its scaled x-position, one line per row. Reads and prints back as laid out."""
    if not words:
        return ""
    cw = sorted((w[3] - w[1]) / max(len(w[0]), 1) for w in words)[len(words) // 2]
    x0 = min(w[1] for w in words)
    out = []
    for r in rows:
        line = ""
        for w in sorted((w for w in words if r[1] <= (w[2] + w[4]) / 2 <= r[3]), key=lambda w: w[1]):
            pos = max(int(round((w[1] - x0) / cw)), len(line) + (1 if line else 0))
            line += " " * (pos - len(line)) + w[0]
        out.append(line.rstrip())
    return "\n".join(out)


def glue(words):
    """Join words of one line that belong to one cell: a bracketed part such as '16 ( 19%)', or a text phrase."""
    cw = sorted((w[3] - w[1]) / max(len(w[0]), 1) for w in words)[len(words) // 2]
    h = sorted(w[4] - w[2] for w in words)[len(words) // 2]
    lines = []
    for w in sorted(words, key=lambda w: (w[2] + w[4]) / 2):
        c = (w[2] + w[4]) / 2
        if lines and c - lines[-1][0] < 0.5 * h:
            lines[-1][1].append(w)
        else:
            lines.append([c, [w]])
    out = []
    for _, line in lines:
        # '...TRANSFERASEn': the statistic column starts with no space after a long name
        line = [part for w in line for part in
                ([[w[0][:-1], w[1], w[2], w[3] - 1.5 * cw, w[4]], ["n", w[3] - cw, w[2], w[3], w[4]]]
                 if re.fullmatch(r"[A-Z]{6,}n", w[0]) else [w])]
        cur = []
        for w in sorted(line, key=lambda w: w[1]):
            if cur:
                a, gap = cur[-1], (w[1] - cur[-1][3]) / cw
                bracket = (a[0].endswith("(") and gap < 3.5) or (w[0].startswith("(") and gap < 1.5 and not INTERVAL.fullmatch(w[0]) and not a[0].endswith(")"))
                phrase = gap < 1.5 and not re.search(r"\d", a[0] + w[0]) and w[0] != "n"
                ref = w[0].startswith("[") and not a[0].endswith("%)") and 0.5 < gap < 1.5      # footnote marker
                number = re.fullmatch(r"\d{1,2}", w[0]) and a[0] in ("Week", "Visit") and gap < 1.5
                counted = re.fullmatch(r"\d+", a[0]) and re.fullmatch(r"\(<?\d+(\.\d+)?%\)", w[0]) and gap < 6   # '4  (4%)'
                unit = w[0] in ("x", "ULN") and gap < 1.5                              # '1.5 x ULN'
                if bracket or phrase or ref or number or counted or unit:
                    cur[-1] = [a[0] + " " + w[0], a[1], min(a[2], w[2]), w[3], max(a[4], w[4])]
                    continue
            cur.append(list(w))
        for i in range(len(cur) - 1, 0, -1):       # 'Transaminase 1.5 x ULN' is one name
            a, b = cur[i - 1], cur[i]
            if re.fullmatch(r"[\d.]+ x ULN", b[0]) and (b[1] - a[3]) / cw < 1.5:
                cur[i - 1:i + 1] = [[a[0] + " " + b[0], a[1], min(a[2], b[2]), b[3], max(a[4], b[4])]]
        out.append(cur)
    return out, cw


def trim(lines, cw):
    """Leave out the page number and everything from the first footnote down."""
    margin = min(w[1] for l in lines for w in l) + 3 * cw
    lines = [l for l in lines if not re.search(r"\bPage ?\d+ ?of ?\d+\b", " ".join(w[0] for w in l))]
    for i, l in enumerate(lines):      # the table area can reach into the footnotes: stop there
        if i and l[0][1] <= margin and FOOTNOTE.match(" ".join(w[0] for w in l)):
            lines = lines[:i]
            break
    return lines


def gap_columns(words, heads):
    """Columns are the stretches between vertical strips that no word of a data line crosses."""
    lines, cw = glue(words)
    lines = trim(lines, cw)
    bare = lambda l: sum(bool(re.fullmatch(r"-?\d+(\.\d+)?", w[0])) for w in l) >= 3       # a line of numbers is data, whatever the model says
    in_head = lambda l: any(b[1] <= (l[0][2] + l[0][4]) / 2 <= b[3] for b in heads) and not bare(l)
    numish = lambda w: re.fullmatch(r"[<>(+\-~]*\d[\d.,]*\s*(\(.*\)?|%\)?|\))?|\(?N\s*=\s*\d+\)?", w[0]) is not None
    data = [l for l in lines if not in_head(l) and sum(bool(re.search(r"\d", w[0])) for w in l) >= 2
            and (sum(numish(w) for w in l) >= 2 or os.environ.get("NO_NUMISH"))]   # '12 months ... 12-24 months' is a heading
    if len(data) < 2:
        return None, words
    def strips(rows_words):
        out = []
        for x0, x1 in sorted(rows_words):
            if out and x0 - out[-1][1] < 0.4 * cw:
                out[-1][1] = max(out[-1][1], x1)
            else:
                out.append([x0, x1])
        return out
    merged = strips((w[1], w[3]) for l in data for w in l)
    counts = [sum(bool(re.search(r"\d", w[0])) for w in l) for l in data]
    sparse = [l for l, c in zip(data, counts) if c < float(os.environ.get("CORE_THR", "0.5")) * max(counts)]
    if len(sparse) < len(data) and sparse and not os.environ.get("NO_CORE"):
        # Rows that fill every column set the columns. A value centred under two columns (a p-value between 'n' and 'mean',
        # a confidence interval) must not join them: in sparse rows only the label column and words with letters count.
        label_end = merged[0][1]
        keep = lambda w: w[1] < label_end or re.search(r"[A-Za-z]", w[0])
        fine = strips((w[1], w[3]) for l, c in zip(data, counts) for w in l if c >= float(os.environ.get("CORE_THR", "0.5")) * max(counts) or keep(w))
        whole = merged
        merged = [list(fine[0])]
        for a in fine[1:]:      # split only across a clear gap; a narrow one was bridged by whole cells such as '0.4 ( 0.04)'
            joined = any(w0 <= merged[-1][0] and a[1] <= w1 for w0, w1 in whole)
            if joined and a[0] - merged[-1][1] < float(os.environ.get("GAP_CW", "1.8")) * cw:
                merged[-1][1] = a[1]
            else:
                merged.append(list(a))
    merged = [part for m in merged for part in split_touching(m, data, cw)]
    free = lambda w: all(w[3] <= a or w[1] >= b for a, b in merged)
    first = [i for i, l in enumerate(lines) if l in data][0]
    headed = [w for l in lines[:first] for w in l if re.search(r"[A-Za-z0-9]", w[0])]          # not drawn rules
    # one centred value, such as a p-value between two arms, is not a column of its own
    lone = [m for m in merged[1:] if sum(any(m[0] <= (w[1] + w[3]) / 2 <= m[1] for w in l) for l in data) == 1
            and len(data) > 3 and not any(w[1] < m[1] and w[3] > m[0] for w in headed)]
    merged = [m for m in merged if m not in lone]
    left = min((l[0][1] for l in lines if not in_head(l)), default=merged[0][0])
    entries = [w[0] for l in data for w in l if merged[0][0] <= (w[1] + w[3]) / 2 <= merged[0][1]]
    if left < merged[0][0] - 3 * cw and entries and all(re.search(r"\d", e) for e in entries):
        merged.insert(0, [left, merged[0][0] - cw])          # names printed only on lines of their own
    for w in lines[first - 1] if first and in_head(lines[first - 1]) else []:   # a headed column with no values here
        if free(w) and all(w[1] - b > 1.2 * cw or a - w[3] > 1.2 * cw for a, b in merged):
            merged = sorted(merged + [[w[1], w[3]]])
    return [[x0, 0, x1, 0] for x0, x1 in merged], [w for l in lines for w in l]


def split_touching(span, data, cw):
    """Two columns that touch on a few lines only: split where almost no line has text but most do on both sides."""
    x0, x1 = span
    inside = [[w for w in l if x0 <= (w[1] + w[3]) / 2 <= x1] for l in data]
    n = sum(map(bool, inside))
    step = cw / 4
    xs = [x0 + k * step for k in range(int((x1 - x0) / step) + 1)]
    cover = [sum(any(w[1] <= x < w[3] for w in l) for l in inside) for x in xs]
    runs = []
    for x, c in zip(xs, cover):
        if c <= 0.12 * n:
            if runs and x - runs[-1][1] <= step * 1.5:
                runs[-1][1] = x
            else:
                runs.append([x, x])
    for a, b in runs:
        if b - a >= 0.4 * cw and a > x0 + cw and b < x1 - cw:
            sides = [sum(any((w[1] + w[3]) / 2 < a for w in l) for l in inside),
                     sum(any((w[1] + w[3]) / 2 > b for w in l) for l in inside)]
            paired = [any((w[1] + w[3]) / 2 > b for w in l) for l in inside if any((w[1] + w[3]) / 2 < a for w in l)]
            if min(sides) >= 0.4 * n or len(paired) >= 3 and all(paired):      # e.g. a group name before the visit
                return split_touching([x0, a], data, cw) + split_touching([b, x1], data, cw)
    return [span]


def merge_wrapped(text, words):
    """Join the second line of a wrapped label: only column 0 filled, tight under a row that has values, and not a
    section heading (a heading is followed by rows indented further than itself)."""
    out, last = [], []
    for i, (t, ws) in enumerate(zip(text, words)):
        if out and t[0] and not any(t[1:]) and any(out[-1][1:]):
            h = max(w[4] - w[2] for w in ws)
            tight = min(w[2] for w in ws) - max(w[4] for w in last) < 0.45 * h
            x = min(w[1] for w in ws)
            if x < min(w[1] for w in last) - 0.3 * h:      # printed further left than the row above: a new group, not a wrapped line
                tight = False
            heading = i + 1 < len(words) and any(text[i + 1][1:]) and min(w[1] for w in words[i + 1]) > x + 0.5 * h \
                and min(w[1] for w in last) <= x + 0.5 * h
            if tight and not heading:
                out[-1][0] += " " + t[0]
                last = ws
                continue
        out.append(list(t))
        last = ws
    return out


def text_lines(words):
    h = sorted(w[4] - w[2] for w in words)[len(words) // 2]
    lines = []
    for w in sorted(words, key=lambda w: (w[2] + w[4]) / 2):
        c = (w[2] + w[4]) / 2
        if lines and c - lines[-1][0] < 0.5 * h:
            lines[-1][1].append(w)
        else:
            lines.append([c, [w]])
    return [[0, min(w[2] for w in ws), 0, max(w[4] for w in ws)] for _, ws in lines]


def nms(det, axis):
    """Keep the best-scoring of rows (axis=1) or columns (axis=0) that cover each other by more than half."""
    kept = []
    for _, s, b in sorted(det, key=lambda d: -d[1]):
        a0, a1 = b[axis], b[axis + 2]
        if all(max(0, min(a1, k[axis + 2]) - max(a0, k[axis])) < 0.5 * min(a1 - a0, k[axis + 2] - k[axis]) for k in kept):
            kept.append(b)
    return sorted(kept, key=lambda b: b[axis])


def nearest(boxes, p, axis):
    return min(range(len(boxes)), key=lambda k: (max(boxes[k][axis] - p, p - boxes[k][axis + 2], 0),
                                                  abs((boxes[k][axis] + boxes[k][axis + 2]) / 2 - p)))


def join(ws):
    if not ws:
        return ""
    h = max(w[4] - w[2] for w in ws)
    lines = []
    for w in sorted(ws, key=lambda w: (w[2], w[1])):
        if lines and abs(w[2] - lines[-1][0][2]) < 0.6 * h:
            lines[-1].append(w)
        else:
            lines.append([w])
    return " ".join(w[0] for l in lines for w in sorted(l, key=lambda w: w[1]))


def key(s):
    return re.sub(r"\s+", "", s)


def compare(gold, pred):
    """Cells in the right row and column. Rows are aligned first so one extra row is not counted twice."""
    g = [tuple(key(c) for c in r) for r in gold]
    p = [tuple(key(c) for c in r) for r in pred]
    sm = difflib.SequenceMatcher(None, ["|".join(r) for r in g], ["|".join(r) for r in p], autojunk=False)
    right = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        for a, b in zip(g[i1:i2], p[j1:j2]):
            if len(a) == len(b):
                right += sum(x == y for x, y in zip(a, b))
    return right, sum(map(len, g)), sum(map(len, p))


def md_rows(md):
    lines = [l for l in md.splitlines() if l.startswith("|")]
    return [[c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", l.strip()[1:-1])] for l in lines[2:]]


def to_md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] +
                     ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows])


# ------------------------------------------------------------------------- inputs
def synthetic(ex, data):
    from .train_structure import load
    _, test = load(data)
    tot = [0, 0, 0]; exact = ncol = nrow = 0; secs = 0
    by = {}
    for r in test:
        img = Image.open(f"{data}/{r['image']}").convert("RGB")
        t = time.time(); header, rows = ex.grid(img, r["words"]); secs += time.time() - t
        gold = r["grid"][1:]
        c = compare(gold, rows)
        tot = [a + b for a, b in zip(tot, c)]
        ok = c[0] == c[1] == c[2]
        exact += ok; ncol += len(header) == len(r["grid"][0]); nrow += len(rows) == len(gold)
        k = r["kind"] + ("/scan" if r["scanned"] else "/clean")
        by.setdefault(k, []).append(ok)
    n = len(test)
    print(f"tables={n} cell_recall={tot[0] / tot[1]:.4f} cell_precision={tot[0] / max(tot[2], 1):.4f} "
          f"exact_table={exact / n:.3f} column_count_ok={ncol / n:.3f} row_count_ok={nrow / n:.3f} sec/table={secs / n:.2f}")
    print("exact_table by kind:", {k: round(sum(v) / len(v), 2) for k, v in sorted(by.items())})


READER = None


def scanned_words(img, gap=0.9):
    """OCR with the engine's box detector and our recogniser, page straightened. -> (image, words)"""
    global READER
    from . import gap_ocr_data as o
    from . import rec_infer
    if READER is None:
        from rapidocr_onnxruntime import RapidOCR
        READER = rec_infer.Reader(RapidOCR())
    pad = Image.new("RGB", (img.width + 40, img.height + 40), "white")
    pad.paste(img, (20, 20))
    words, skew = o.ocr_words(READER, pad, gap)
    flat = pad.rotate(skew, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    return flat, [o.turn_box(w, skew, pad.width / 2, pad.height / 2) for w in words]


def page_words(page, dpi, ocr, reader="pymupdf", box=None):
    """Table crop and its words in crop pixels. The table area comes from the line-role rules of digital_path."""
    import pickle
    import numpy as np
    from . import digital_path as d
    pdf = pymupdf.open(); pdf.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
    tmp = pdf[0]
    if tmp.rotation:
        tmp.remove_rotation()
    pix = tmp.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    z = dpi / 72
    clf = pickle.load(open(_paths.data("digital_model.pkl"), "rb"))
    if box is not None:                              # a table area from the detector (pixels of the page image)
        cap, crop, area = "", img.crop([int(v) for v in box]), list(box)
        return _crop_words(tmp, crop, area, z, ocr, reader, page, cap)
    if ocr and not page.get_text().strip():          # a true scan: no text layer to find the table area with
        cap, crop = f"page {page.number + 1}", img
        return (cap, *scanned_words(crop))
    items = d.doc_features(page.parent.name)[page.number]
    pred = clf.predict(np.array([i["f"] for i in items["items"]], float))
    roles = {n: [i for i, p in zip(items["items"], pred) if d.ROLES[p] == n] for n in d.ROLES}
    if not roles["caption"]:
        roles = d.listing_roles(items["items"], items["W"])
    cap = " ".join(i["text"].strip() for l in d.cluster_lines(roles["caption"]) for i in l["items"])
    t = roles["table"]
    area = [min(i["x0"] for i in t) * z - 10, min(i["y0"] for i in t) * z - 8,
            max(i["x1"] for i in t) * z + 10, max(i["y1"] for i in t) * z + 8]
    crop = img.crop([int(v) for v in area])
    global LAST_AREA
    LAST_AREA = list(area)
    return _crop_words(tmp, crop, area, z, ocr, reader, page, cap)


def _crop_words(tmp, crop, area, z, ocr, reader, page, cap):
    if ocr:   # pretend there is no text layer: words come from the picture only
        return (cap, *scanned_words(crop))
    else:
        found = [(w[4], *w[:4]) for w in tmp.get_text("words")] if reader == "pymupdf" else \
            pdf_words.page_words(page.parent.name, page.number)
        words = [[w[0], w[1] * z - int(area[0]), w[2] * z - int(area[1]), w[3] * z - int(area[0]),
                  w[4] * z - int(area[1])] for w in found]
        words = [w for w in words if 0 <= (w[1] + w[3]) / 2 <= crop.width and 0 <= (w[2] + w[4]) / 2 <= crop.height]
        side = [pymupdf.Rect(l["bbox"]) * z for b in tmp.get_text("dict")["blocks"] for l in b.get("lines", [])
                if l["dir"][0] < 0.99]                          # vertical margin stamps such as CONFIDENTIAL
        words = [w for w in words if not any(r.contains(pymupdf.Point((w[1] + w[3]) / 2 + int(area[0]),
                                                                      (w[2] + w[4]) / 2 + int(area[1]))) for r in side)]
    return cap, crop, words


def ruled_tables(page):
    """Tables drawn with a full grid are read from the PDF's own lines; no model is involved. A table needs at
    least three vertical rules, so that SAS output with only a rule under the heading is left to the other route."""
    if page.rotation:
        return []
    drawn = []
    for d in page.get_drawings():
        for i in d["items"]:
            if i[0] == "l" and abs(i[1].x - i[2].x) < 1:
                drawn.append((i[1].x, min(i[1].y, i[2].y), max(i[1].y, i[2].y)))
            elif i[0] == "re":
                r = i[1]
                drawn += [(r.x0, r.y0, r.y1), (r.x1, r.y0, r.y1)] if r.width > 2 else [(r.x0, r.y0, r.y1)]
    out = []
    for t in page.find_tables(strategy="lines_strict", use_layout=False).tables:      # use_layout=True runs a native ONNX model that segfaults on some pages
        x0, y0, x1, y1 = t.bbox
        xs = {round(x / 3) for x, a, b in drawn if x0 - 2 <= x <= x1 + 2 and b > y0 + 2 and a < y1 - 2}
        if len(xs) < 3 or t.row_count < 2 or t.col_count < 2:
            continue
        above = [l.strip() for l in page.get_text(clip=pymupdf.Rect(0, 0, page.rect.width, y0)).splitlines()]
        start = max((k for k, l in enumerate(above) if re.match(r"Table\s+\d", l)), default=None)
        out.append(dict(caption=" ".join(above[start:]) if start is not None else f"page {page.number + 1} continued",
                        bbox=[x0, y0, x1, y1],
                        xs=sorted({round(c[0], 1) for c in t.cells} | {round(c[2], 1) for c in t.cells}),     # column lines (layout_check)
                        rows=[[" ".join((c or "").split()) for c in r] for r in t.extract()]))
    return out


def render(page, dpi):
    one = pymupdf.open(); one.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
    if one[0].rotation:
        one[0].remove_rotation()
    pix = one[0].get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def real(ex, a):
    doc = pymupdf.open(a.pdf)
    res, t = {}, time.time()
    for page in doc:
        drawn = [] if a.ocr else ruled_tables(page)
        if drawn:
            for d in drawn:
                r = res.setdefault(f"p{page.number + 1}: {d['caption']}", dict(header=d["rows"][0], rows=[]))
                r["rows"] += d["rows"][1:]
            continue
        dpi = 200 if a.ocr else 150
        tables = page_tables(page, dpi, a.ocr) if not a.no_detector else [page_words(page, dpi, a.ocr)]
        for k, (cap, img, words) in enumerate(tables):
            header, rows = ex.grid(img, words)
            r = res.setdefault(cap or f"p{page.number + 1} table {k + 1}", dict(header=header, rows=[]))
            r["rows"] += rows
            r.setdefault("layout", []).append(ex.layout)
            r.setdefault("ambiguous", []).extend(ex.ambiguous)
    secs = (time.time() - t) / doc.page_count
    json.dump({k: to_md(v["header"], v["rows"]) for k, v in res.items()}, open(a.out, "w"), indent=1, ensure_ascii=False)
    open(a.out + ".layout.txt", "w").write("\n\n".join(f"== {k}\n" + "\n".join(v.get("layout", [])) +
                                                       (f"\n!! straddle two columns: {v['ambiguous']}" if v.get("ambiguous") else "")
                                                       for k, v in res.items()))
    line = f"pages={doc.page_count} sec/page={secs:.2f}"
    if a.ref:
        gold = [r for v in json.load(open(a.ref)).values() for r in md_rows(v)]
        pred = [r for v in res.values() for r in v["rows"]]
        gold = [r for r in gold if any(r)]
        right, ng, np_ = compare(gold, pred)
        line += f" cell_recall={right / ng:.3f} cell_precision={right / max(np_, 1):.3f} rows gold/pred={len(gold)}/{len(pred)}"
    print(line)


_DET = None
def detect_tables(page_img, thr=0.7, pad=12):
    """Table boxes (pixels) from the pretrained Table Transformer detector, top to bottom."""
    global _DET
    import torch
    from transformers import AutoImageProcessor, TableTransformerForObjectDetection
    if _DET is None:
        _DET = (AutoImageProcessor.from_pretrained(_paths.model("tatr-detection")),
                TableTransformerForObjectDetection.from_pretrained(_paths.model("tatr-detection")).eval())
    proc, m = _DET
    with torch.no_grad():
        out = m(**proc(images=page_img, return_tensors="pt"))
    r = proc.post_process_object_detection(out, threshold=thr, target_sizes=[page_img.size[::-1]])[0]
    W, H = page_img.size
    # the detector sometimes clips columns at the side; table rows run the full page width, so only top and bottom are kept
    boxes = [[0, max(0, b[1] - pad), W, min(H, b[3] + pad)] for b in r["boxes"].tolist()]
    boxes, kept = sorted(boxes, key=lambda b: b[1]), []
    for b in boxes:                                   # the detector sometimes reports the same table twice
        if not any(iou(b, k) > 0.5 for k in kept):
            kept.append(b)
    return kept


LAST_AREA = None
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)


CAPTION = re.compile(r"(?i)^(table|tab\.?|listing|figure)\s*[\dA-Z][\w.\-]*\s*\W*$")


def split_at_captions(tables):
    """Two tables can share one crop. A short line that is only 'TABLE 22b' starts a new table, if enough lies above it."""
    out = []
    for cap, img, words in tables:
        if not words:
            out.append((cap, img, words)); continue
        lines, _ = glue(words)
        cuts = []
        for k, l in enumerate(lines):
            text = " ".join(w[0] for w in l)
            above = sum(sum(bool(re.search(r"\d", w[0])) for w in m) >= 3 for m in lines[:k])
            if CAPTION.match(text) and len(l) <= 4 and above >= 3 and all(c[0] < l[0][2] - 5 for c in cuts[-1:]):
                cuts.append((min(w[2] for w in l) - 6, text))
        if not cuts or os.environ.get("NO_CAPSPLIT"):
            out.append((cap, img, words)); continue
        edges = [0] + [c[0] for c in cuts] + [img.height]
        names = [cap] + [c[1] for c in cuts]
        for (a, b), nm in zip(zip(edges, edges[1:]), names):
            part = [[w[0], w[1], w[2] - a, w[3], w[4] - a] for w in words if a <= (w[2] + w[4]) / 2 < b]
            if part:
                out.append((nm, img.crop((0, int(a), img.width, int(b))), part))
    return out


def page_tables(page, dpi, ocr, hybrid=True):
    return split_at_captions(_page_tables(page, dpi, ocr, hybrid))


def _page_tables(page, dpi, ocr, hybrid=True):
    """[(caption, crop, words)] for a page. Pages with a text layer keep the line-role table area when exactly one
    table is detected and the rules' top edge is within 150 px (1 inch) of it; otherwise every detected table is cropped. True scans use the detector."""
    has_text = bool(page.get_text().strip())
    boxes = detect_tables(render(page, dpi))
    if has_text and hybrid:
        out = page_words(page, dpi, ocr)
        if len(boxes) <= 1 and (not boxes or abs(LAST_AREA[1] - boxes[0][1]) <= 150):
            return [out]
    if not has_text and boxes:                      # a scan whose table the detector mostly missed: keep the whole page
        import numpy as np
        grey = np.asarray(render(page, dpi).convert("L"), np.float32)
        rows = np.flatnonzero((grey < 128).sum(1) > 2)
        if len(rows) and sum(b[3] - b[1] for b in boxes) < 0.3 * (rows[-1] - rows[0]):
            return [page_words(page, dpi, ocr)]
    if not boxes:
        return [page_words(page, dpi, ocr)]
    return [page_words(page, dpi, ocr, box=b) for b in boxes]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synthetic", "real"])
    ap.add_argument("--model", default="../models/tatr-tfl-v2")
    ap.add_argument("--data", default="../tfl_struct")
    ap.add_argument("--pdf"); ap.add_argument("--ref"); ap.add_argument("--out", default="tatr.json")
    ap.add_argument("--ocr", action="store_true")
    ap.add_argument("--no-detector", action="store_true", help="use the line-role rules for the table area instead of the detector")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    ex = Extractor(a.model, a.device)
    synthetic(ex, a.data) if a.cmd == "synthetic" else real(ex, a)
