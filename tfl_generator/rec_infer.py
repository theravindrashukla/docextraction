"""The OCR engine's box detector with our recogniser, as a drop-in for RapidOCR: call it with an image array and get
[quad, text, score, character boxes, characters] per detected line. Runs on the CPU, offline."""
import os

import numpy as np
import torch

import rec_common as rc

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../models/tfl-rec/best.pt")


def blank_runs(crop):
    """Stretches of the crop with no ink, as (start, end) fractions of its width. Table rules are not ink."""
    g = crop if crop.ndim == 2 else crop.mean(2)
    ink = g < (np.percentile(g, 95) + np.percentile(g, 2)) / 2
    ink = ink[ink.mean(1) < 0.8].any(0)
    edges = np.flatnonzero(np.diff(np.r_[1, ink.astype(np.int8), 1]))          # where blank/ink changes
    inked = np.flatnonzero(ink)
    if not len(inked):
        return [], 0.0, 1.0
    w = g.shape[1]
    runs, start = [], None
    for x in range(inked[0], inked[-1] + 1):
        if not ink[x] and start is None:
            start = x
        elif ink[x] and start is not None:
            runs.append((start / w, x / w))
            start = None
    return runs, inked[0] / w, (inked[-1] + 1) / w


def snap(chars, spans, crop, pitch):
    """Move the edges next to each space onto the blank stretch that is really there."""
    runs, first, last = blank_runs(crop)
    # the detector's box often reaches into the next word: a narrow piece of ink on the edge, set apart, is not ours
    px = 1 / crop.shape[1]
    if runs and first <= px and runs[0][0] - first < 0.7 * pitch and runs[0][1] - runs[0][0] > 0.5 * pitch:
        first = runs.pop(0)[1]
    if runs and last >= 1 - px and last - runs[-1][1] < 0.7 * pitch and runs[-1][1] - runs[-1][0] > 0.5 * pitch:
        last = runs.pop()[0]
    solid = [i for i, c in enumerate(chars) if c != " "]
    if not solid:
        return spans
    spans[solid[0]][0], spans[solid[-1]][1] = first, last
    for a, b in zip(solid, solid[1:]):
        if b == a + 1:
            continue
        lo, hi = (spans[a][0] + spans[a][1]) / 2, (spans[b][0] + spans[b][1]) / 2
        inside = [r for r in runs if r[1] > lo and r[0] < hi and r[1] - r[0] > 0.35 * pitch]
        if inside:
            spans[a][1], spans[b][0] = max(inside, key=lambda r: r[1] - r[0])
    bearing = 0.15 * pitch          # PDF word boxes include the blank margin of each letter's cell; ink does not
    return [[x0 - bearing, x1 + bearing] if i in ends else [x0, x1] for i, (x0, x1) in enumerate(spans)
            for ends in [{solid[0], solid[-1]} | {k for a, b in zip(solid, solid[1:]) if b > a + 1 for k in (a, b)}]]


def cover_strays(img, boxes):
    """The detector can miss a thin mark standing alone, such as the '(' of '(  3%)'. Where a gap beside a box holds
    ink that no box covers, stretch the box over it. Boxes are not joined, so lines stay short."""
    grey = img if img.ndim == 2 else img.mean(2)
    boxes = [np.array(b, np.float32) for b in boxes]
    ext = [(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()) for q in boxes]
    for q, (x0, y0, x1, y1) in zip(boxes, ext):
        h = y1 - y0
        if h < 6 or x1 - x0 < h / 2:                                        # sideways text
            continue
        near = [e for e in ext if min(e[3], y1) - max(e[1], y0) > 0.5 * min(e[3] - e[1], h)]
        stop = max([e[2] for e in near if e[0] < x0], default=0.0)          # the box before this one on the line
        lo, hi = int(max(stop + 2, x0 - 3 * h, 0)), int(x0) - 1
        top, bottom = int(y0 + 0.2 * h), int(y1 - 0.2 * h)
        if hi - lo < 3 or bottom - top < 3:
            continue
        own = grey[top:bottom, int(max(x0, 0)):int(x1)]
        if not own.size:
            continue
        dark = (np.percentile(own, 95) + np.percentile(own, 2)) / 2
        ink = grey[top:bottom, lo:hi] < dark
        ink = ink[ink.mean(1) < 0.8]                                        # a drawn horizontal rule
        if not len(ink):
            continue
        count = ink.sum(0)
        cols = np.flatnonzero((count >= max(3, 0.2 * len(ink))) & (count < 0.95 * len(ink)))      # not a vertical rule
        if len(cols) < 2:
            continue
        new = max(lo + cols[0] - 0.2 * h, stop + 1)
        shift = x0 - new
        q[0, 0] -= shift
        q[3, 0] -= shift
    return [q.tolist() for q in boxes]


def split_stacked(img, boxes, line):
    """The detector joins short entries that sit one above the other (a column of counts) into one tall box, which a
    line reader cannot read. Cut such a box into lines where the rows of the crop hold no ink."""
    grey = img if img.ndim == 2 else img.mean(2)
    out = []
    centres = []                                   # line positions of the ordinary boxes: neighbouring columns show where the rows are
    for quad in boxes:
        q = np.array(quad, np.float32)
        if 0 < q[:, 1].max() - q[:, 1].min() < 1.6 * line:
            centres.append((q[:, 1].min() + q[:, 1].max()) / 2)
    rows = []
    for c in sorted(centres):
        if rows and c - rows[-1][-1] < 0.4 * line:
            rows[-1].append(c)
        else:
            rows.append([c])
    rows = [sum(r) / len(r) for r in rows]
    for quad in boxes:
        q = np.array(quad, np.float32)
        x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        h, w = y1 - y0, x1 - x0
        edge = min(x0, grey.shape[1] - x1) < 0.08 * grey.shape[1]       # stamps and rules in the page margin stay whole
        if line <= 0 or h < 1.6 * line or w > 4 * line or h > 25 * line or edge:
            out.append(quad); continue
        inside = [c for c in rows if y0 - 0.3 * line <= c <= y1 + 0.3 * line]
        if len(inside) >= 2 and len(inside) >= h / (1.6 * line):
            cut = [y0] + [(a + b) / 2 for a, b in zip(inside, inside[1:])] + [y1]
            for ya, yb in zip(cut, cut[1:]):
                if yb - ya >= 0.4 * line:
                    out.append([[x0, ya], [x1, ya], [x1, yb], [x0, yb]])
            continue
        crop = grey[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
        if crop.size == 0:
            out.append(quad); continue
        ink = crop < (np.percentile(crop, 95) + np.percentile(crop, 2)) / 2
        rows = ink.sum(1)
        blank = rows <= max(1, 0.05 * rows.max())
        cuts, start = [], None
        for i, b in enumerate(blank):
            if b and start is None: start = i
            if (not b or i == len(blank) - 1) and start is not None:
                if start > 0.3 * line and i < len(blank) - 0.3 * line and (i - start) >= 2:
                    cuts.append((start + i) // 2)
                start = None
        if not cuts:
            n = int(round(h / line)); cuts = [int(h * k / n) for k in range(1, n)]
        edges = [0] + cuts + [int(h)]
        for a, b in zip(edges, edges[1:]):
            if b - a < 0.4 * line:
                continue
            ya, yb = y0 + a, y0 + b
            out.append([[x0, ya], [x1, ya], [x1, yb], [x0, yb]])
    return out


class Reader:
    def __init__(self, detector, weights=WEIGHTS):
        self.detector = detector
        self.model = rc.CRNN().eval()
        self.model.load_state_dict(torch.load(weights, map_location="cpu")["model"])

    def read(self, crop):
        """-> characters, their centres as fractions of the crop width, mean probability."""
        a = rc.to_input(crop)
        x = torch.from_numpy(a.copy()).float()[None, None] / 127.5 - 1
        x = torch.nn.functional.pad(x, (0, -a.shape[1] % 4 + 8, 0, 0), mode="replicate")
        with torch.no_grad():
            prob, best = self.model(x)[0].softmax(1).max(1)
        chars, where, sure, prev = [], [], [], 0
        for t, (k, p) in enumerate(zip(best.tolist(), prob.tolist())):
            if k and k != prev:
                chars.append(rc.CHARS[k - 1])
                where.append([t, t])
                sure.append(p)
            elif k:
                where[-1][1] = t
            prev = k
        centres = [min((a0 + a1 + 1) * 2 / a.shape[1], 1.0) for a0, a1 in where]
        return chars, centres, float(np.mean(sure)) if sure else 0.0

    def __call__(self, img, **_):
        found, _t = self.detector(img, use_det=True, use_cls=False, use_rec=False)
        out = []
        found = cover_strays(img, found) if found is not None else []
        tall = [max(p[1] for p in b) - min(p[1] for p in b) for b in found]
        line = float(np.median(tall)) if tall else 0.0
        found = split_stacked(img, found, line)
        for quad in found:
            q = np.array(quad, np.float32)
            crop = rc.crop_quad(img, quad)
            if crop is None:
                continue
            # sideways text is far taller than a line; a lone '(' or '1' is only narrow
            if crop.shape[0] > 2 * crop.shape[1] and crop.shape[0] > 2.5 * line:
                out.append([quad, "????", 0.0, [], []])
                continue
            chars, centres, score = self.read(crop)
            if not "".join(chars).strip():
                continue
            solid = [i for i, c in enumerate(chars) if c != " "]
            steps = [centres[b] - centres[a] for a, b in zip(solid, solid[1:]) if b == a + 1]
            pitch = float(np.median(steps)) if steps else crop.shape[0] * 0.5 / crop.shape[1]
            # CTC places characters slightly early: measured against true boxes on held-out pages
            left, right = pitch * 0.32, pitch * 0.81
            along = lambda f, i, j: (q[i] + (q[j] - q[i]) * min(max(f, 0.0), 1.0)).tolist()
            spans = snap(chars, [[c - left, c + right] for c in centres], crop, pitch)
            boxes = [[along(x0, 0, 1), along(x1, 0, 1), along(x1, 3, 2), along(x0, 3, 2)] for x0, x1 in spans]
            out.append([quad, "".join(chars), score, boxes, chars])
        return out, None
