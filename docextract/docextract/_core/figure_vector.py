"""A figure as one SVG string (vector, text stays text), so it can be stored in JSON.
Digital PDF: the page's own paths, text and pictures inside the figure box are copied (nothing outside the box).
Raster figure (a picture, or any scanned page): the picture is traced into coloured shapes; text found by OCR in the
figure is written as <text> and its pixels are not traced."""
import base64, html, math
import numpy as np
import pymupdf

R = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")


def _hex(c):
    if c is None:
        return "none"
    return "#%02x%02x%02x" % tuple(int(round(max(0, min(1, v)) * 255)) for v in c[:3])


def _path(d, m, ox, oy):
    pt = lambda p: (R((pymupdf.Point(p) * m).x - ox), R((pymupdf.Point(p) * m).y - oy))
    out, cur = [], None
    for it in d["items"]:
        k = it[0]
        if k == "l":
            a, b = pt(it[1]), pt(it[2])
            out.append(("M%s %s" % a if cur != a else "") + "L%s %s" % b); cur = b
        elif k == "c":
            a, b, c, e = pt(it[1]), pt(it[2]), pt(it[3]), pt(it[4])
            out.append(("M%s %s" % a if cur != a else "") + "C%s %s %s %s %s %s" % (b + c + e)); cur = e
        elif k == "re":
            r = pymupdf.Rect(it[1]); q = [pt((r.x0, r.y0)), pt((r.x1, r.y0)), pt((r.x1, r.y1)), pt((r.x0, r.y1))]
            out.append("M%s %sL%s %sL%s %sL%s %sZ" % tuple(v for p in q for v in p)); cur = None
        elif k == "qu":
            q = it[1]; ps = [pt(p) for p in (q.ul, q.ur, q.lr, q.ll)]
            out.append("M%s %sL%s %sL%s %sL%s %sZ" % tuple(v for p in ps for v in p)); cur = None
    s = "".join(out)
    return s + ("Z" if d.get("closePath") and s and not s.endswith("Z") else "")


_LAYERS = {}


def images_layer(page):
    key = (id(page.parent), page.number)
    if key not in _LAYERS:
        if len(_LAYERS) > 3:
            _LAYERS.clear()
        one = pymupdf.open()
        one.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        pg = one[0]
        pg.add_redact_annot(pg.rect)
        pg.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED)
        _LAYERS[key] = pg
        pg._owner = one                                    # keep the document alive
    return _LAYERS[key]


def digital_parts(page, box):
    m = page.rotation_matrix
    box = pymupdf.Rect(box)
    ox, oy = box.x0, box.y0
    parts, n_paths = [], 0
    for d in page.get_drawings():
        r = pymupdf.Rect(d["rect"]) * m
        if not r.intersects(box) or (r.width > 0.9 * page.rect.width and r.height > 0.9 * page.rect.height):
            continue
        dd = _path(d, m, ox, oy)
        if not dd:
            continue
        fill = d.get("fill") if d["type"] in ("f", "fs") else None
        stroke = d.get("color") if d["type"] in ("s", "fs") else None
        a = [f'd="{dd}"', f'fill="{_hex(fill)}"']
        if fill is not None and d.get("fill_opacity", 1) not in (None, 1):
            a.append(f'fill-opacity="{R(d["fill_opacity"])}"')
        if d.get("even_odd"):
            a.append('fill-rule="evenodd"')
        if stroke is not None:
            a += [f'stroke="{_hex(stroke)}"', f'stroke-width="{R(d.get("width") or 1)}"']
            if d.get("stroke_opacity", 1) not in (None, 1):
                a.append(f'stroke-opacity="{R(d["stroke_opacity"])}"')
            if d.get("dashes") and d["dashes"].strip() not in ("[] 0", ""):
                nums = d["dashes"].split("]")[0].strip("[ ").split()
                if nums:
                    a.append(f'stroke-dasharray="{" ".join(nums)}"')
            if d.get("lineCap") and d["lineCap"][0] == 1:
                a.append('stroke-linecap="round"')
        parts.append("<path " + " ".join(a) + "/>"); n_paths += 1
    layer = None
    for im in page.get_image_info():
        r = pymupdf.Rect(im["bbox"]) * m
        if not r.intersects(box) or (r.width > 0.9 * page.rect.width and r.height > 0.9 * page.rect.height):
            continue
        c = r & box
        pix = page.get_pixmap(clip=c, dpi=200)           # the picture as drawn on the page (it can be a shading or a masked image)
        b64 = base64.b64encode(pix.tobytes("png")).decode()
        parts.insert(0, f'<image x="{R(c.x0 - ox)}" y="{R(c.y0 - oy)}" width="{R(c.width)}" height="{R(c.height)}" '
                        f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{b64}"/>')
    texts = 0
    for b in page.get_text("dict", clip=box / m if False else None)["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            lr = pymupdf.Rect(l["bbox"]) * m
            if not box.intersects(lr) or not (box.x0 - 2 <= (lr.x0 + lr.x1) / 2 <= box.x1 + 2 and box.y0 - 2 <= (lr.y0 + lr.y1) / 2 <= box.y1 + 2):
                continue
            dx, dy = m.a * l["dir"][0] + m.c * l["dir"][1], m.b * l["dir"][0] + m.d * l["dir"][1]
            ang = math.degrees(math.atan2(dy, dx))
            for s in l["spans"]:
                if not s["text"].strip():
                    continue
                o = pymupdf.Point(s["origin"]) * m
                f = s["font"].lower()
                fam = "monospace" if any(k in f for k in ("courier", "mono", "consol")) else "serif" if any(k in f for k in ("times", "serif", "roman", "georgia")) else "sans-serif"
                a = [f'x="{R(o.x - ox)}" y="{R(o.y - oy)}"', f'font-size="{R(s["size"])}"', f'font-family="{fam}"',
                     f'fill="#%06x"' % s["color"]]
                if "bold" in f or s["flags"] & 16:
                    a.append('font-weight="bold"')
                if "italic" in f or "oblique" in f or s["flags"] & 2:
                    a.append('font-style="italic"')
                if abs(ang) > 1:
                    a.append(f'transform="rotate({R(ang)} {R(o.x - ox)} {R(o.y - oy)})"')
                parts.append("<text " + " ".join(a) + ' xml:space="preserve">' + html.escape(s["text"]) + "</text>"); texts += 1
    return parts, n_paths, texts


def trace(img, texts, scale, ox, oy, max_colors=8, eps=1.0):
    """img: PIL RGB of the figure at `scale` pixels per point. texts: boxes (px) to leave out. -> svg path strings"""
    import cv2
    a = np.array(img.convert("RGB"))
    for x0, y0, x1, y1 in texts:
        a[max(0, int(y0) - 1):int(y1) + 2, max(0, int(x0) - 1):int(x1) + 2] = 255
    small = cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) if max(a.shape[:2]) > 1400 else a
    k = 0.5 if small is not a else 1.0
    px = small.reshape(-1, 3).astype(np.float32)
    nonwhite = (small.min(axis=2) < 235).reshape(-1)
    if nonwhite.sum() < 30:
        return []
    km = cv2.kmeans(px[nonwhite][::max(1, int(nonwhite.sum() // 20000))], min(max_colors, 8), None,
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0), 2, cv2.KMEANS_PP_CENTERS)[2]
    d = ((px[:, None, :] - km[None]) ** 2).sum(2)
    lab = d.argmin(1).reshape(small.shape[:2])
    lab[~nonwhite.reshape(small.shape[:2])] = -1
    out = []
    for ci, col in sorted(enumerate(km), key=lambda t: -t[1].mean()):          # light colours first, dark on top
        mask = (lab == ci).astype(np.uint8) * 255
        if mask.sum() < 255 * 6:
            continue
        cs, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        segs = []
        for c in cs:
            if len(c) < 3 or cv2.contourArea(c) < 1 and len(c) < 6:
                continue
            c = cv2.approxPolyDP(c, eps, True)[:, 0, :] / (scale * k)
            if len(c) >= 2:
                segs.append("M" + "L".join(f"{R(x - ox)} {R(y - oy)}" for x, y in c) + "Z")
        if segs:
            h = "#%02x%02x%02x" % tuple(int(v) for v in col[:3])
            out.append(f'<path d="{"".join(segs)}" fill="{h}" fill-rule="evenodd" stroke="{h}" stroke-width="0.3"/>')
    return out


def figure_svg(page, box, ocr_lines=None, force_trace=False, dpi=200):
    """-> (svg string, kind) kind: 'vector' (paths copied from the PDF) or 'traced' (raster outlined).
    ocr_lines: [(text, (x0, y0, x1, y1), size)] in points, used when the figure is a picture."""
    box = pymupdf.Rect(box) & page.rect
    W, H = box.width, box.height
    head = f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{R(W)}" height="{R(H)}" viewBox="0 0 {R(W)} {R(H)}">'
    parts, n_paths, texts = ([], 0, 0) if force_trace else digital_parts(page, box)
    kind = "vector"
    if force_trace or (n_paths < 3 and not any(p.startswith("<image") for p in parts)) or (n_paths < 3 and texts == 0):
        kind = "traced"
    elif n_paths < 3 and any(p.startswith("<image") for p in parts):
        kind = "traced"
    if kind == "traced":
        z = dpi / 72
        pix = page.get_pixmap(clip=box, dpi=dpi)
        from PIL import Image
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        tb = [((r[0] - box.x0) * z, (r[1] - box.y0) * z, (r[2] - box.x0) * z, (r[3] - box.y0) * z) for t, r, s in (ocr_lines or [])]
        parts = [p for p in trace(img, tb, z, 0, 0)]
        for t, r, s in ocr_lines or []:
            parts.append(f'<text x="{R(r[0] - box.x0)}" y="{R(r[3] - box.y0 - 0.2 * s)}" font-size="{R(s)}" font-family="sans-serif" '
                         f'xml:space="preserve">{html.escape(t)}</text>')
    return head + "".join(parts) + "</svg>", kind
