"""Words of a PDF page read with pypdfium2, as [text, x0, y0, x1, y1] in points with the origin at the top left of the
page as the reader sees it. Text printed sideways (margin stamps) is left out."""
import math

import pypdfium2 as pdfium
import pypdfium2.raw as raw


def page_words(path, number):
    pdf = pdfium.PdfDocument(path)
    page = pdf[number]
    rot = page.get_rotation()
    x0, y0, x1, y1 = page.get_cropbox()
    text = page.get_textpage()

    def seen(l, b, r, t):                       # PDF space (y up, unrotated) -> reading space (y down)
        a = [l - x0, b - y0, r - x0, t - y0]
        w, h = x1 - x0, y1 - y0
        if rot == 0:
            return a[0], h - a[3], a[2], h - a[1]
        if rot == 90:
            return a[1], a[0], a[3], a[2]
        if rot == 180:
            return w - a[2], a[1], w - a[0], a[3]
        return h - a[3], w - a[2], h - a[1], w - a[0]

    words, cur = [], None
    for i in range(text.count_chars()):
        c = text.get_text_range(i, 1)
        angle = math.degrees(raw.FPDFText_GetCharAngle(text.raw, i))
        if not c.strip() or min((angle + rot) % 360, -(angle + rot) % 360) > 5:
            cur = None
            continue
        bx = seen(*text.get_charbox(i, loose=True))
        size = bx[3] - bx[1]
        if cur and abs(bx[1] - cur[2]) < 0.3 * size and -0.5 * size < bx[0] - cur[3] < 0.2 * size:
            cur[0] += c
            cur[3], cur[4] = max(cur[3], bx[2]), max(cur[4], bx[3])
        else:
            cur = [c, bx[0], bx[1], bx[2], bx[3]]
            words.append(cur)
    pdf.close()
    return words
