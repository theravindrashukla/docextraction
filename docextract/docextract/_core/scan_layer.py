"""Scanned PDF -> searchable PDF. Our own OCR (box detector + CRNN) puts an invisible text layer on a straightened
copy of each page, so the whole-document extractor (doc_extract.py) can work on scans like on digital PDFs.
Also lists blobs of ink that are not text (charts, drawings) in a side file, for figure finding.
Usage: python scan_layer.py scan.pdf out.pdf [--pages 1-10]"""
import argparse, json, re, statistics, sys
import numpy as np
import pymupdf
from PIL import Image
from . import tatr_extract as t
DPI = 150
Z = DPI / 72
GAP = float(__import__('os').environ.get('SCAN_GAP', 0.3))   # a gap wider than this (x character height) is a space


def is_scan(page):
    return len(page.get_text().strip()) < 20 and bool(page.get_images())


def word_lines(words):
    ws = sorted(words, key=lambda w: (w[2] + w[4]) / 2)
    lines = []
    for w in ws:
        c, h = (w[2] + w[4]) / 2, w[4] - w[2]
        if lines and abs(c - lines[-1]["c"]) < 0.5 * max(h, lines[-1]["h"]):
            lines[-1]["w"].append(w)
            lines[-1]["c"] = statistics.mean((x[2] + x[4]) / 2 for x in lines[-1]["w"])
        else:
            lines.append(dict(c=c, h=h, w=[w]))
    return lines


def ink_blobs(flat, words, min_w=50, min_h=50):
    """Ink that is not text and not a thin rule: charts and drawings. Boxes in pixels of `flat`."""
    import cv2
    g = np.array(flat.convert("L"))
    rgb = np.array(flat.convert("RGB"))
    ink = ((rgb.min(axis=2) < 225)).astype(np.uint8)              # dark and coloured marks (light bars, pale lines too)
    for w in words:
        pad = 3
        ink[max(0, int(w[2]) - pad):int(w[4]) + pad, max(0, int(w[1]) - pad):int(w[3]) + pad] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    my, mx = int(0.025 * ink.shape[0]), int(0.025 * ink.shape[1])         # scanner shadows and black page edges
    ink[:my, :] = 0; ink[-my:, :] = 0; ink[:, :mx] = 0; ink[:, -mx:] = 0
    near = cv2.dilate(ink, np.ones((61, 61), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(near, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        sub = (lab[y:y + h, x:x + w] == i) & (ink[y:y + h, x:x + w] > 0)      # the ink itself, not the grown area
        ys, xs = np.nonzero(sub)
        if len(ys) < 400:
            continue
        tx0, tx1, ty0, ty1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        tw, th, pts = tx1 - tx0, ty1 - ty0, len(ys)
        if tw / Z < min_w or th / Z < min_h:
            continue
        if pts / (tw * th) < 0.004 or pts / (tw * th) > 0.6 or tw * th > 0.55 * ink.shape[0] * ink.shape[1]:
            continue                                     # a rule, a black redaction box, or the whole page: not a chart
        out.append([(x + tx0) / Z, (y + ty0) / Z, (x + tx1) / Z, (y + ty1) / Z])
    return out


_VOCAB = None
FUNC = {"of", "to", "in", "is", "it", "on", "or", "as", "at", "by", "be", "if", "no", "an"}


def vocab():
    global _VOCAB
    if _VOCAB is None:
        _VOCAB = set()
        for f in ("/usr/share/dict/american-english", "/usr/share/dict/words"):
            try:
                _VOCAB |= {w.strip().lower() for w in open(f, errors="ignore") if w.strip().isalpha()}
            except OSError:
                pass
        _VOCAB -= {w for w in _VOCAB if len(w) == 1 and w not in "ai"}
        _VOCAB -= {w for w in _VOCAB if len(w) == 2 and w not in
                   {"of", "to", "in", "is", "it", "on", "or", "as", "at", "by", "be", "if", "no", "so", "we", "an", "up", "do", "he", "me", "my", "us", "am"}}
    return _VOCAB


CLINICAL = {"exacerbation", "exacerbations", "eosinophil", "eosinophils", "placebo", "baseline", "endpoint", "endpoints",
            "subjects", "subject", "randomized", "randomised", "adverse", "efficacy", "safety", "pharmacokinetic",
            "antibody", "antibodies", "hospitalization", "hospitalisation", "treatment", "patients", "analysis", "sensitivity",
            "percentage", "reduction", "annualized", "annualised", "requiring", "according", "mepolizumab", "week", "weeks"}


COMMON = set("""the and for with from that this these those after before during between over under into than then when where which
while within without against among about above below also each every other such only both either neither more most less least
one two three four five six seven eight nine ten year years month months week weeks day days time times number rate rates
mean median total all any not are was were been being have has had can may must will would should could per via vs
by of to in on or as at is it be if no an we group groups patients subjects data study results table figure analysis""".split())


def known(w):
    v = vocab()
    w = w.lower()
    if w in v or w in CLINICAL:
        return True
    for suf, rep in (("s", ""), ("es", ""), ("ed", ""), ("ing", ""), ("ing", "e"), ("ed", "e"), ("ly", ""), ("ies", "y"), ("ied", "y")):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and (w[: -len(suf)] + rep) in v | CLINICAL:
            return True
    return False


def respace(text):
    """OCR often glues words together ('ofreduction', 'Table19.Proportion'). A long unknown letter run is cut into
    known words; one piece may stay unknown (a drug name, an abbreviation in capitals) but not many."""
    text = re.sub(r"(?i)\b(table|figure|fig|listing)(\d)", r"\1 \2", text)
    text = re.sub(r"(?<=[a-z0-9])\.(?=[A-Z][a-z])", ". ", text)

    def fix(m):
        w = m.group(0)
        if len(w) < 7 or known(w):
            return w
        low, n = w.lower(), len(w)
        INF = 1e9
        best = [(INF, 0)] * (n + 1)
        best[0] = (0.0, 0)
        for i in range(1, n + 1):
            for j in range(max(0, i - 30), i):
                if best[j][0] >= INF:
                    continue
                piece, L = low[j:i], i - j
                if known(piece) and (L >= 3 or piece in FUNC or piece in ("a", "i")):
                    c = 0.6 if piece in COMMON else 1.0
                elif (L >= 8 and piece.isalpha()) or (2 <= L <= 4 and w[j:i].isupper()):
                    c = 4.0 + L                        # an unknown word: allowed, but dear
                else:
                    continue
                if best[j][0] + c < best[i][0]:
                    best[i] = (best[j][0] + c, j)
        if best[n][0] >= INF or best[n][0] >= 4.0 + n:     # no better than leaving the run whole
            return w
        cuts, i = [], n
        while i > 0:
            j = best[i][1]
            cuts.append(w[j:i]); i = j
        cuts.reverse()
        unknown = [c for c in cuts if not known(c)]
        if unknown and sum(1 for c in cuts if known(c) and len(c) >= 4) < 2:   # short known bits around an unknown piece: a long real word
            return w
        return " ".join(cuts)
    return re.sub(r"[A-Za-z]{7,}", fix, text)


def engine():
    if t.READER is None:
        from . import rec_infer
        from rapidocr_onnxruntime import RapidOCR
        t.READER = rec_infer.Reader(RapidOCR())
    return t.READER.detector


def straighten(img):
    from . import gap_ocr_data as o
    skew = o.skew_of(img)
    if abs(skew) < 0.05:
        return img
    return img.rotate(skew, resample=Image.BICUBIC, fillcolor=(255, 255, 255))


def stroke_ratio(flat_gray, box):
    """Share of dark pixels in a line box; headings in bold have more."""
    x0, y0, x1, y1 = [int(v) for v in box]
    c = flat_gray[max(0, y0):y1, max(0, x0):x1]
    return float((c < 140).mean()) if c.size else 0.0


def make_searchable(pdf, out, pages=None, log=print):
    """Prose is read with the engine's own recogniser (spaces, proportional fonts); table crops are read again later
    by our CRNN in doc_extract (scan mode)."""
    src = pymupdf.open(pdf)
    eng = engine()
    sel = list(range(src.page_count)) if pages is None else [p for p in pages if p < src.page_count]
    dst = pymupdf.open()
    side = {}
    for n, p in enumerate(sel):
        img = t.render(src[p], DPI)
        # a monospace page (SAS listings and tables) is read with our own reader, which is trained on it;
        # prose in proportional fonts is read with the engine's recogniser (it keeps the spaces)
        flat, cw = t.scanned_words(img, 0.9)
        flat = flat.crop((20, 20, 20 + img.width, 20 + img.height))
        cw = [[w[0], w[1] - 20, w[2] - 20, w[3] - 20, w[4] - 20] for w in cw]
        per = [(w[3] - w[1]) / len(w[0]) for w in cw if len(w[0]) >= 4 and w[0].isalnum()]
        mono = len(per) >= 12 and statistics.pstdev(per) / statistics.mean(per) < 0.07
        page = dst.new_page(width=flat.width / Z, height=flat.height / Z)
        buf = __import__("io").BytesIO(); flat.save(buf, "PNG")
        page.insert_image(page.rect, stream=buf.getvalue())
        rows = []
        mono_pitch = statistics.median(per) if per else 8
        if mono:
            for L in word_lines(cw):
                pit = [(w[3] - w[1]) / len(w[0]) for w in L["w"] if len(w[0]) >= 2]
                fs = (statistics.median(pit) if pit else mono_pitch) / 0.6 / Z      # monospace: character width gives the size
                base = statistics.median(w[4] for w in L["w"]) / Z - 0.21 * fs
                for w in sorted(L["w"], key=lambda w: w[1]):
                    tw = pymupdf.get_text_length(w[0], "helv", fs)
                    sx = max(0.3, min(3.0, (w[3] - w[1]) / Z / tw)) if tw else 1
                    page.insert_text((w[1] / Z, base), w[0], fontname="helv", fontsize=fs, render_mode=3,
                                     morph=(pymupdf.Point(w[1] / Z, base), pymupdf.Matrix(sx, 1)))
            rows = [(w[0], w[1], w[2], w[3], w[4]) for w in cw]
        else:
            res, _ = eng(np.array(flat), use_det=True, use_cls=False, use_rec=True)
            for quad, text, score in res or []:
                xs, ys = [q[0] for q in quad], [q[1] for q in quad]
                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                if (y1 - y0) > 2.2 * (x1 - x0) and len(text) > 3:          # sideways stamp (CONFIDENTIAL in the margin)
                    continue
                rows.append((text.strip(), x0, y0, x1, y1))
            for text, x0, y0, x1, y1 in rows:
                text = respace(text)
                if not text:
                    continue
                fs = (y1 - y0) / 1.25 / Z                                    # detector boxes are padded
                tw = pymupdf.get_text_length(text, "helv", fs)
                sx = max(0.3, min(3.0, (x1 - x0) / Z / tw)) if tw else 1
                base = y1 / Z - 0.3 * fs
                page.insert_text((x0 / Z, base), text, fontname="helv", fontsize=fs, render_mode=3,
                                 morph=(pymupdf.Point(x0 / Z, base), pymupdf.Matrix(sx, 1)))
        side[p] = ink_blobs(flat, [[w[0], w[1], w[2], w[3], w[4]] for w in
                                   [(r[0], r[1], r[2], r[3], r[4]) for r in rows]])
        log(f"page {p + 1} ({'monospace' if mono else 'prose'}): {len(rows)} lines, {len(side[p])} ink blobs")
    dst.save(out)
    json.dump({str(i): side[p] for i, p in enumerate(sel)}, open(out + ".blobs.json", "w"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf"); ap.add_argument("out"); ap.add_argument("--pages")
    a = ap.parse_args()
    pg = None
    if a.pages:
        pg = []
        for part in a.pages.split(","):
            lo, _, hi = part.partition("-")
            pg += list(range(int(lo) - 1, int(hi or lo)))
    make_searchable(a.pdf, a.out, pg)
