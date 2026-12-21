"""Marks that are not content: rubber stamps, barcodes, signature pictures.
Input: a PyMuPDF page, `lines` = list of line dicts (text, bbox, size, bold, color, dir) of that page, `body` = body font size.
  regions(page, lines, body) -> [dict(bbox=(x0, y0, x1, y1), kind='stamp'|'barcode'|'signature', text=bool)]
      `text` is True when text lines inside the region are part of the mark (stamp words, barcode digits).
  inside(box, regions, frac) -> True when `box` lies mostly inside one of the regions
The caller (doc_extract) flags the text lines inside text regions and keeps pictures/drawings inside any region out of
the figures. Nothing is stored here.   Self-test: python junk.py --selftest"""
import re
import pymupdf

# ---- settings
STAMP_SIZE_X_BODY = 1.4      # stamp text is at least this many times the body size ...
STAMP_BOLD_X_BODY = 1.15     # ... or bold, rotated and at least this many times
STAMP_MAX_WORDS = 4
STAMP_CAPS = 0.8             # share of capital letters
COLOUR_SPREAD = 110          # max(r,g,b) - min(r,g,b): saturated, not grey
BAR_MAX_WIDTH = 3.5          # barcode bars: thin and tall
BAR_MIN_HEIGHT = 12
BAR_MIN_COUNT = 12
BAR_DIGITS_BELOW = 14        # points under the bars that belong to the barcode (the digits)
SIGN_MAX_AREA = 30000        # signature pictures are small
SIGN_NEAR = 40               # points between the picture and its label

SIGN_WORDS = re.compile(r"(?i)signature|signed|initials|approved by|investigator|date,? sign|witness|authori[sz]ed")


def _rgb(c):
    return (c >> 16 & 255, c >> 8 & 255, c & 255)


def coloured(c):
    r, g, b = _rgb(c)
    return max(r, g, b) - min(r, g, b) >= COLOUR_SPREAD and max(r, g, b) >= 120


def stamp_regions(page, lines, body):
    """Saturated (red, blue, green) bold capital text that is much bigger than the body, short: RECEIVED, APPROVED, COPY."""
    out = []
    for l in lines:
        t = l["text"].strip()
        letters = [ch for ch in t if ch.isalpha()]
        if not letters or len(t.split()) > STAMP_MAX_WORDS or not coloured(l["color"]):
            continue
        if sum(ch.isupper() for ch in letters) < STAMP_CAPS * len(letters):
            continue
        if l["size"] >= STAMP_SIZE_X_BODY * body or (l["bold"] and l["size"] >= STAMP_BOLD_X_BODY * body and abs(l["dir"][0]) < 0.99):
            x0, y0, x1, y1 = l["bbox"]
            out.append(dict(bbox=(x0 - 4, y0 - 4, x1 + 4, y1 + 4), kind="stamp", text=True, color=l["color"]))
    return out


def frame_regions(page, stamps):
    """Drawn frames (rectangle or rounded box) in the stamp's colour around a stamp text."""
    out = []
    if not stamps:
        return out
    m = page.rotation_matrix
    for d in page.get_drawings():
        col = d.get("color")
        if col is None:
            continue
        r = pymupdf.Rect(d["rect"]) * m
        for s in stamps:
            sb = pymupdf.Rect(s["bbox"])
            if r.contains(sb) and r.width < 4 * sb.width + 40 and r.height < 4 * sb.height + 40:
                same = abs(col[0] * 255 - _rgb(s["color"])[0]) < 60 and abs(col[1] * 255 - _rgb(s["color"])[1]) < 60 and abs(col[2] * 255 - _rgb(s["color"])[2]) < 60
                if same:
                    out.append(dict(bbox=tuple(r), kind="stamp", text=False))
    return out


def barcode_regions(page, lines):
    """Many thin filled bars of the same height side by side."""
    m = page.rotation_matrix
    bars = []
    for d in page.get_drawings():
        if d["type"] not in ("f", "fs"):
            continue
        for it in d["items"]:
            if it[0] == "re":
                r = pymupdf.Rect(it[1]) * m
            elif it[0] == "qu":
                r = it[1].rect * m
            else:
                continue
            if r.width < BAR_MAX_WIDTH and r.height >= BAR_MIN_HEIGHT and r.height / max(r.width, 0.1) >= 4:
                bars.append(r)
    out = []
    bars.sort(key=lambda r: (round(r.y0), r.x0))
    used = [False] * len(bars)
    for i, r in enumerate(bars):
        if used[i]:
            continue
        grp = [r]
        used[i] = True
        for j in range(i + 1, len(bars)):
            q = bars[j]
            if not used[j] and abs(q.y0 - r.y0) < 3 and abs(q.y1 - r.y1) < 3 and q.x0 - grp[-1].x1 < 6:
                grp.append(q); used[j] = True
        if len(grp) >= BAR_MIN_COUNT:
            u = pymupdf.Rect(grp[0])
            for q in grp:
                u |= q
            out.append(dict(bbox=(u.x0 - 3, u.y0 - 3, u.x1 + 3, u.y1 + BAR_DIGITS_BELOW), kind="barcode", text=True))     # the digits under it
    return out


def signature_regions(page, lines, body):
    """A small picture or hand-drawn curve cluster next to a signature label."""
    out = []
    m = page.rotation_matrix
    cands = []
    for im in page.get_image_info():
        r = pymupdf.Rect(im["bbox"]) * m
        if r.width * r.height < SIGN_MAX_AREA and r.width > 20 and r.height > 10:
            cands.append(r)
    near = [l for l in lines if SIGN_WORDS.search(l["text"])]
    for r in cands:
        for l in near:
            b = pymupdf.Rect(l["bbox"])
            if abs(b.y0 - r.y1) < SIGN_NEAR or abs(b.y1 - r.y0) < SIGN_NEAR or r.intersects(b):
                if b.x1 > r.x0 - 30 and b.x0 < r.x1 + 30:
                    out.append(dict(bbox=tuple(r), kind="signature", text=False)); break
    return out


def regions(page, lines, body):
    st = stamp_regions(page, lines, body)
    out = st + frame_regions(page, st) + barcode_regions(page, lines) + signature_regions(page, lines, body)
    return out


def inside(box, regs, kinds=None, frac=0.6):
    """Share of `box` that lies inside one of the regions."""
    b = pymupdf.Rect(box)
    if b.is_empty:
        return False
    for g in regs:
        r = pymupdf.Rect(g["bbox"])
        i = b & r
        if not i.is_empty and i.get_area() >= frac * b.get_area():
            return True
    return False


def _selftest():
    import io
    from PIL import Image, ImageDraw
    d = pymupdf.open(); p = d.new_page(width=595, height=842)
    p.insert_text((50, 80), "Body text of the page goes here and runs on.", fontname="helv", fontsize=10)
    p.insert_text((300, 160), "RECEIVED", fontname="hebo", fontsize=26, color=(0.8, 0, 0))
    for k in range(30):
        p.draw_rect(pymupdf.Rect(400 + k * 3, 780, 401.2 + k * 3, 815), fill=(0, 0, 0), color=None)
    im = Image.new("RGBA", (200, 60), (255, 255, 255, 0)); ImageDraw.Draw(im).line([(5, 30), (100, 10), (190, 50)], fill=(0, 0, 100, 255), width=3)
    b = io.BytesIO(); im.save(b, "PNG")
    p.insert_image(pymupdf.Rect(300, 700, 500, 760), stream=b.getvalue())
    p.insert_text((300, 775), "Signature of investigator", fontname="helv", fontsize=8)
    lines = []
    for blk in p.get_text("dict")["blocks"]:
        for l in blk.get("lines", []):
            sp = l["spans"][0]
            lines.append(dict(text=sp["text"], bbox=tuple(l["bbox"]), size=sp["size"], bold="Bold" in sp["font"], color=sp["color"], dir=l["dir"]))
    kinds = sorted(r["kind"] for r in regions(p, lines, 10.0))
    assert kinds == ["barcode", "signature", "stamp"], kinds
    print("junk.py selftest ok")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
