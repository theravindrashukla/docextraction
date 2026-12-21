"""Whole-document extraction for PDFs that have a text layer (TFL, CSR, Word/PowerPoint/Excel exported to PDF).

  python doc_extract.py file.pdf out.json [--pages 1-40] [--figdir figs] [--no-tables]

Output items, in reading order:
  section : key = heading, value = the text up to the next heading
  table   : key = caption, header + rows (cells from tatr_extract), notes under the table
  figure  : key = caption, image (png), vector drawing (svg), words inside it, box
Everything printed on every page (running headers/footers, page numbers, stamps, watermarks, logos) is listed under
"removed" and left out of the items, also when the text changes from page to page.
Vision models give layout only; every character comes from the PDF's own text layer.
"""
import argparse, collections, json, os, re
import pymupdf
from . import running
from . import junk
from . import columns
from . import text_fmt
from . import despace
from . import numlabel
from . import leftovers
DPI = 150
Z = DPI / 72
_TAB = r"(table|tab\.?|listing|appendix table)"
_FIG = r"(figure|fig\.?|chart|graph|exhibit|illustration|diagram)"
CAPTION = re.compile(rf"(?i)^{_TAB}\s*[\dA-Z][\w.\-]*\s*[.:\u2013\u2014\-]")      # 'Table 14.1. Title' (not 'Table 17 describes')
FIGURE = re.compile(rf"(?i)^{_FIG}\s*[\dA-Z][\w.\-]*\s*[.:\u2013\u2014\-]")
CAPTION_ANY = re.compile(rf"(?i)^{_TAB}\s*[\dA-Z][\w.\-]*")
FIGURE_ANY = re.compile(rf"(?i)^{_FIG}\s*[\dA-Z][\w.\-]*")


def is_cap(l, kind):
    """A caption starts with the word and a number followed by a full stop, colon or dash, or is bold. Not a sentence."""
    rx, rxa = (CAPTION, CAPTION_ANY) if kind == "table" else (FIGURE, FIGURE_ANY)
    t = l["text"].strip()
    if kind == "figure" and not l["bold"]:
        # a sentence that refers to a figure is not a caption: 'Figure 12.3). Absorption ...', 'Figure 12.8.' ending a wrapped line,
        # 'Figure 12.13, Figure 12.14 and ...'
        if re.match(rf"(?i)^{_FIG}\s*[\dA-Z][\w.\-]*\s*[),;]", t) or re.fullmatch(rf"(?i){_FIG}\s*[\dA-Z][\w.\-]*[.:]?", t):
            return False
        # 'Figure 6.17. The trend is similar ...': a full stop after the number, then a sentence that starts with an ordinary word
        if re.match(rf"(?i)^{_FIG}\s*[\dA-Z][\w.\-]*\.\s+(the|this|these|it|in|for|as|there|we|compared|a|an)\s+[a-z]+\s+(is|are|was|were|has|have|had|shows?|showed|appears?|remains?)\b", t):
            return False
    if rx.match(l["text"]) or (l["bold"] and rxa.match(l["text"])):
        return True
    if re.fullmatch(rxa.pattern + r"\s*[.:]?", l["text"].strip(), re.I) and len(l["text"].split()) <= 3 and (kind == "table" or l["bold"]):
        return True                                            # 'Table 14-1.03' alone on its line, title on the next
    m = rxa.match(l["text"])
    return bool(m and re.match(r"\s+[A-Z0-9(]", l["text"][m.end():]) and len(l["text"].split()) <= 40)
PAGENO = re.compile(r"(?i)^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$")
APPENDIX_NO = re.compile(r"^[A-Z](\.\d{1,3}){1,5}\.?\s+[A-Z]")      # A.3.1. Title (appendix of a guideline)
NUMBERED = re.compile(r"^[1-9]\d{0,2}(\.\d{1,3}){0,5}\.?\s+[^a-z\s]")      # 1 / 1.2.3 then a capital or digit: not "24 serum cortisol", not "0.26 for"
TOCLINE = re.compile(r"\.{4,}\s*\d+\s*$|(?:\.\s){4,}\d+\s*$")
NUMISH = re.compile(r"[<>(+\-~]*\d[\d.,]*\s*(\(.*\)?|%\)?|\))?")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", s.lower())).strip()


CHANGING = re.compile(r"(?i)\bpage\b|\b\d+\s*(of|/)\s*\d+\b|^\d{1,4}$|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\b\d{1,2}[:/-]\d{1,2}([:/-]\d{2,4})?\b")


def norm_rep(s):
    """Text for 'same line on many pages': digits are masked only where a page number or a date is meant."""
    t = re.sub(r"\s+", " ", s.lower()).strip()
    return re.sub(r"\d+", "#", t) if CHANGING.search(t) else t


def toks(s):
    return [x for x in (re.sub(r"[^0-9A-Za-z]", "", w) for w in s.split()) if x]


def page_lines(page):
    raw = _page_lines(page)
    cuts = columns.gutters(raw, page.rect.width)                 # fragments are not joined across a column gutter
    out = []
    for l in raw:
        q = out[-1] if out else None
        if q and q["block"] == l["block"] and abs(q["bbox"][1] - l["bbox"][1]) < 0.3 * q["size"] \
                and abs(q["bbox"][3] - l["bbox"][3]) < 0.4 * q["size"] and l["bbox"][0] >= q["bbox"][0] \
                and l["bbox"][0] - q["bbox"][2] < 3 * q["size"] and q["dir"] == l["dir"] \
                and not any(q["bbox"][2] <= c <= l["bbox"][0] for c in cuts):
            q["text"] += " " + l["text"]
            q["spans"] = q.get("spans", []) + [dict(text=" ", bold=False, italic=False, pos="")] + l.get("spans", [])
            q["bbox"] = (min(q["bbox"][0], l["bbox"][0]), min(q["bbox"][1], l["bbox"][1]),
                         max(q["bbox"][2], l["bbox"][2]), max(q["bbox"][3], l["bbox"][3]))
            q["size"] = max(q["size"], l["size"])
            q["bold"] = q["bold"] and l["bold"]
        else:
            out.append(dict(l))
    return numlabel.join(out)


def _page_lines(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        isb = [all("bold" in s["font"].lower() or s["flags"] & 16 for s in l["spans"] if s["text"].strip()) for l in b["lines"]]
        isb = [x and not TOCLINE.search("".join(s["text"] for s in l["spans"])) for x, l in zip(isb, b["lines"])]     # a dotted contents line is no heading text
        run = []                                   # a bold line in a block with plain lines: count only the bold lines in a row
        for i in range(len(isb)):
            if not isb[i]:
                run.append(0)
            else:
                j = i
                while j > 0 and isb[j - 1]:
                    j -= 1
                k = i
                while k + 1 < len(isb) and isb[k + 1]:
                    k += 1
                below = k + 1 >= len(isb) or b["lines"][k + 1]["bbox"][1] >= b["lines"][k]["bbox"][3] - 2     # the text under a heading lies below it; a table label has its text beside it
                run.append(k - j + 1 if below else len(isb))
        for li, l in enumerate(b["lines"]):
            spans = [s for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            m = page.rotation_matrix
            box = tuple(pymupdf.Rect(l["bbox"]) * m)
            box = (min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3]))
            dr = (m.a * l["dir"][0] + m.c * l["dir"][1], m.b * l["dir"][0] + m.d * l["dir"][1])
            raw_text = "".join(s["text"] for s in l["spans"]).strip()
            fixed = despace.despace(raw_text)
            sp = text_fmt.span_list(l["spans"])
            if fixed != raw_text:                                   # letter-spaced text layer: one repaired span
                sp = [dict(sp[0], text=fixed, pos="")] if sp else sp
            out.append(dict(text=fixed, bbox=box,
                            size=round(max(s["size"] for s in spans), 1),
                            bold=all("bold" in s["font"].lower() or s["flags"] & 16 for s in spans),
                            dir=dr, block=b["number"], color=spans[0]["color"], nlines=(run[li] if run[li] and run[li] < len(b["lines"]) else len(b["lines"])),
                            spans=sp))
    return out


def numeric_row(text):
    return sum(bool(NUMISH.fullmatch(w)) for w in text.split()) >= 3


# ---------------------------------------------------------------- running headers, footers, stamps, watermarks
T_ZONE = 0.20                          # template headers/footers are looked for in this top and bottom share of the page (landscape tables: tall header)
META_SHARE = 0.8                       # a label whose most common value fills this share of its lines is a header, not page information
LOCAL_MIN, LOCAL_DENSE = 6, 0.8      # template header: pages in a row needed, share of the pages between first and last
def find_running(doc, lines_by_page):
    """-> {page: {line index: reason}}, report. Counts how many pages repeat a line at the same place."""
    n = doc.page_count
    flags = {p: {} for p in lines_by_page}
    A, B, C, T = (collections.defaultdict(set) for _ in range(4))
    Btx = collections.defaultdict(list)
    body_ref = body_size([l for ls in lines_by_page.values() for l in ls])
    keys = {}
    LABEL = re.compile(r"^([A-Za-z][A-Za-z ]{1,24}):\s*(\S.{0,60})$")
    values = collections.defaultdict(collections.Counter)
    for p_, ls in lines_by_page.items():
        H_ = doc[p_].rect.height
        for l in ls:
            m = LABEL.match(l["text"].strip())
            if m and (l["bbox"][1] + l["bbox"][3]) / 2 < T_ZONE * H_ + 2 * l["size"] or m and (l["bbox"][1] + l["bbox"][3]) / 2 > (1 - T_ZONE) * H_:   # only labels in the header/footer zone
                values[m.group(1).lower()][re.sub(r"\b(page|of)\b|[#\s]", "", running.template(m.group(2)))] += 1   # numbers and dates do not make a label informative
    # 'Population: Efficacy' / 'Population: Safety': the value changes, so the line says something about its page
    import difflib

    def distinct(vs):                                    # OCR reads one value in slightly different ways: those count once
        keep = []
        for v in sorted(vs):
            if not any(difflib.SequenceMatcher(None, v, k).ratio() > 0.75 for k in keep):
                keep.append(v)
        return len(keep)
    meta = lambda t: bool((m := LABEL.match(t.strip())) and distinct(values[m.group(1).lower()]) >= 2
                          and max(values[m.group(1).lower()].values()) < META_SHARE * sum(values[m.group(1).lower()].values()))   # one value on most pages = a plain header
    for p, lines in lines_by_page.items():
        W, H = doc[p].rect.width, doc[p].rect.height
        seen = set()
        for i, l in enumerate(lines):
            x0, y0, x1, y1 = l["bbox"]
            yc = (y0 + y1) / 2
            cap = is_cap(l, "table") or is_cap(l, "figure")
            zone = yc < 0.11 * H or yc > 0.89 * H
            row = [m for m in lines if abs((m["bbox"][1] + m["bbox"][3]) / 2 - yc) < 0.5 * l["size"]]
            tablelike = len(row) >= 4 or (len(row) >= 3 and sum(bool(re.search(r"\d", m["text"])) for m in row) >= 2 and
                                          not any(re.search(r"(?i)confidential|protocol|page", m["text"]) for m in row))
            nrm = norm_rep(l["text"])
            ka = ("A", nrm, round(y0 / H * 100)) if zone and not cap and not (nrm == "#" and len(row) > 1) and not meta(l["text"]) else None
            head_like = l["size"] >= 1.15 * body_ref or (l["bold"] and l["size"] >= 1.02 * body_ref and NUMBERED.match(l["text"]))
            kb = ("B", round(y0 / H * 200), l["size"], round(x0 / W * 50)) if zone and not cap and len(l["text"]) < 200 \
                and not numeric_row(l["text"]) and not tablelike and len(row) <= 3 and not head_like else None
            tpl = running.template(l["text"])
            kt = ("T", tpl, round(y0 / H * 200)) if (yc < T_ZONE * H or yc > (1 - T_ZONE) * H) and not cap and len(l["text"]) < 200 \
                and not (numeric_row(l["text"]) and len(re.findall(r"[A-Za-z]{3,}", l["text"])) < 2) and not tablelike and len(row) <= 3 and not head_like and not meta(l["text"]) \
                and not re.match(r"^(\[\w+\]|\(\w{1,2}\)|[*\u2020\u2021]|note\b|abbreviation)", l["text"], re.I) \
                and (running.informative(tpl) or "~" in tpl) and abs(l["dir"][0]) > 0.99 else None
            band = yc < 0.18 * H or yc > 0.82 * H
            footnote = meta(l["text"]) or re.match(r"^(\[\w+\]|\(\w{1,2}\)|[*\u2020\u2021]|note\b|abbreviation)", l["text"], re.I)
            kc = ("C", nrm, round(x0 / W * 100), round(y0 / H * 100)) if not cap and re.search(r"[A-Za-z]{3}", l["text"]) \
                and not numeric_row(l["text"]) and not tablelike and (len(row) < 2 or band) and not footnote else None   # a stamp stands alone on its row
            keys[(p, i)] = (ka, kb, kc, kt)
            if kb:
                Btx[kb].append(l["text"])
            for k, c in ((ka, A), (kb, B), (kc, C), (kt, T)):
                if k:
                    c[k].add(p)
    import math
    big = n >= 3
    floor = 3 if n >= 8 else 2                     # a three-page file can only show a header twice or more
    thrA, thrB = (max(floor, math.ceil(f * n)) for f in (0.4, 0.6))
    thrC = max(3, math.ceil(0.5 * n))

    def pages_of(c, k):                       # a scanned line sits a pixel higher or lower on each page: look one step around
        if k is None:
            return 0
        if k[0] == "A":
            ks = [("A", k[1], k[2] + dy) for dy in (-1, 0, 1)]
        elif k[0] == "C":
            ks = [("C", k[1], k[2] + dx, k[3] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        elif k[0] == "T":
            ks = [("T", k[1], k[2] + dy) for dy in (-2, -1, 0, 1, 2)]
        else:
            ks = [k]
        return len(set().union(*[c.get(x, set()) for x in ks]))

    def local_run(k, c=None):                 # a header that sits on one stretch of pages only (the tables of a report)
        if k is None:
            return False
        c = T if c is None else c
        pg = set().union(*[c.get((k[0], k[1], k[2] + dy), set()) for dy in (-2, -1, 0, 1, 2)]) if k[0] in "TA" else set()
        pg, run_, best = sorted(pg), [], False
        for q in pg + [None]:                                  # stretches of pages that are close together (gap of at most 2 pages)
            if run_ and (q is None or q - run_[-1] > 3):
                best = best or (len(run_) >= LOCAL_MIN and len(run_) / (run_[-1] - run_[0] + 1) >= LOCAL_DENSE)
                run_ = []
            if q is not None:
                run_.append(q)
        return best
    removed = collections.defaultdict(lambda: [set(), ""])
    for p, lines in lines_by_page.items():
        W, H = doc[p].rect.width, doc[p].rect.height
        for i, l in enumerate(lines):
            ka, kb, kc, kt = keys[(p, i)]
            x0, y0, x1, y1 = l["bbox"]
            c, s = l["dir"]
            yc = (y0 + y1) / 2
            band = yc < 0.2 * H or yc > 0.8 * H        # a page-local run only counts for a header or footer line, not for table row labels
            why = None
            if abs(c) < 0.99 and abs(s) < 0.99 and l["size"] >= 20:
                why = "stamp:diagonal"
            elif abs(c) < 0.5 and (x1 < 0.08 * W or x0 > 0.92 * W) and len(l["text"]) > 3 and not CAPTION_ANY.match(l["text"]) and not FIGURE_ANY.match(l["text"]):
                why = "stamp:margin"
            elif (l["color"] >> 16 & 255) > 200 and (l["color"] >> 8 & 255) > 200 and (l["color"] & 255) > 200 and l["size"] >= 24:
                why = "watermark:light"
            elif re.match(r"(?i)^(source:\s*)?[a-z]:\\.*\.(sas|r|sql|py|rtf)\b", l["text"]):
                why = "footer:program-stamp"
            elif big and ka and (pages_of(A, ka) >= thrA or (band and local_run(ka, A))):
                why = "header/footer:repeat"
            elif big and kt and (pages_of(T, kt) >= thrA or (band and local_run(kt))):
                why = "header/footer:template"
            elif big and kb and len(B[kb]) >= thrB and running.alike(Btx[kb]):
                why = "header/footer:changing"
            elif big and kc and pages_of(C, kc) >= thrC:
                why = "stamp:repeat"
            elif PAGENO.match(l["text"]) and (yc < 0.11 * H or yc > 0.89 * H) and not any(
                    m is not l and abs((m["bbox"][1] + m["bbox"][3]) / 2 - yc) < 0.5 * l["size"] for m in lines):
                why = "header/footer:pagenumber"
            if why:
                flags[p][i] = why
                r = removed[(norm(l["text"]), why)]
                r[0].add(p + 1)
                r[1] = r[1] or l["text"]
    report = [dict(text=v[1], reason=k[1], pages=len(v[0])) for k, v in sorted(removed.items(), key=lambda kv: -len(kv[1][0]))]
    return flags, report


def apply_junk(doc, lines, flags):
    """Stamps, barcodes, signature pictures: flag their text lines, remember their boxes for the figure finder."""
    JUNK.clear()
    body = body_size([l for ls in lines.values() for l in ls])
    seen = collections.defaultdict(set)
    for p in range(doc.page_count):
        regs = junk.regions(doc[p], lines[p], body)
        JUNK[p] = regs
        for i, l in enumerate(lines[p]):
            if i in flags[p]:
                continue
            for g in regs:
                if g["text"] and junk.inside(l["bbox"], [g], frac=0.5):
                    flags[p][i] = "junk:" + g["kind"]
                    seen[(l["text"], "junk:" + g["kind"])].add(p + 1)
                    break
        for g in regs:
            if not g["text"]:
                seen[("(picture or frame)", "junk:" + g["kind"])].add(p + 1)
    return [dict(text=k[0], reason=k[1], pages=len(v)) for k, v in seen.items()]


def apply_leftovers(lines, flags):
    """Contents-page entries (dotted leaders), link-only and "(continued)" stamps (leftovers.py)."""
    seen = collections.defaultdict(set)
    stamps = leftovers.stamp_lines({p: [l["text"] for l in ls] for p, ls in lines.items()})
    for p, ls in lines.items():
        tocs = leftovers.toc_lines([l["text"] for l in ls])
        for i in sorted(tocs | stamps.get(p, set())):
            if i not in flags[p]:
                kind = "toc" if i in tocs else "stamp"
                flags[p][i] = "leftover:" + kind
                seen[(leftovers.template(ls[i]["text"]) if kind == "stamp" else "(contents entries)", "leftover:" + kind)].add(p + 1)
    return [dict(text=k[0], reason=k[1], pages=len(v)) for k, v in seen.items()]


def running_images(doc, pages):
    """Images that sit at the same place on at least half of the pages are logos or watermarks."""
    c = collections.Counter()
    info = {}
    for p in pages:
        seen = set()
        for im in doc[p].get_image_info(xrefs=True):
            k = (im.get("xref"), tuple(round(v / 4) for v in im["bbox"]))
            if k not in seen:
                c[k] += 1
                seen.add(k)
        info[p] = None
    n = len(pages)
    return {k for k, v in c.items() if k[0] and v >= max(3, 0.5 * n)}


# ---------------------------------------------------------------- tables
def caption_block(lines, idx, limit=3):
    """A caption line and the lines that continue it (same size and boldness, tight below)."""
    block = [idx]
    base = lines[idx]
    for j in range(idx + 1, min(idx + 1 + limit, len(lines))):
        l = lines[j]
        gap = l["bbox"][1] - lines[block[-1]]["bbox"][3]
        same = abs(l["size"] - base["size"]) <= (0.3 * base["size"] if base.get("scan") else 0)      # OCR sizes are not exact
        if same and l["bold"] == base["bold"] and gap < (0.3 if base.get("scan") else 0.5) * base["size"] and not is_cap(l, "table") and not is_cap(l, "figure"):
            block.append(j)
        else:
            break
    return block


def _same_words(a_rows, b_rows, need=0.97):
    """True when the drawn grid (a) holds the words the text reader found (b): then fewer columns only mean fewer splits."""
    ca = collections.Counter(ch for r in a_rows for c in r for ch in (c or "") if ch.isalnum())     # letters and digits, order and spacing aside
    cb = collections.Counter(ch for r in b_rows for c in r for ch in (c or "") if ch.isalnum())
    n = sum(cb.values())
    return n > 0 and sum(min(v, ca[k]) for k, v in cb.items()) >= need * n


def extract_tables(doc, p, lines, flagged, ex, detect, scan=False):
    """-> table items, set of line indices that belong to them."""
    from . import tatr_extract as t
    from . import layout_check
    page = doc[p]
    W, H = page.rect.width, page.rect.height
    img = t.render(page, DPI)
    boxes = [(b[1] / Z, b[3] / Z) for b in detect(img)]
    items, used = [], set()
    drawn = t.ruled_tables(page) if not page.rotation else []
    for dt in drawn:                                    # tables drawn with rules: exact cells, no model involved
        by0, by1 = dt["bbox"][1], dt["bbox"][3]
        if not any(min(by1, y1) - max(by0, y0) > 0.5 * (by1 - by0) for y0, y1 in boxes):
            boxes.append((by0 - 2, by1 + 2))
    drawn_rows = {}
    for y0, y1 in list(boxes):
        for dt in drawn:
            by0, by1 = dt["bbox"][1], dt["bbox"][3]
            if min(by1, y1) - max(by0, y0) > 0.5 * (by1 - by0):
                drawn_rows[(y0, y1)] = dt
    for y0, y1 in boxes:
        reach = 120 if scan else 70                  # OCR boxes start later than the real table
        cap_idx = [i for i, l in enumerate(lines) if i not in flagged and is_cap(l, "table")
                   and y0 - reach <= l["bbox"][1] <= y0 + 70 and l["bbox"][3] <= y1]
        if len(cap_idx) > 1:                         # several: the one nearest the table
            cap_idx = [max(cap_idx, key=lambda i: lines[i]["bbox"][1])]
        cap_lines = []
        if cap_idx:
            cap_lines = caption_block(lines, min(cap_idx))
            y0 = max(y0, lines[cap_lines[-1]]["bbox"][3] + 1)
        inside = [i for i, l in enumerate(lines) if i not in flagged and i not in cap_lines
                  and y0 - 1 <= (l["bbox"][1] + l["bbox"][3]) / 2 <= y1 and i not in used]
        if len(inside) < 3:
            continue
        dt = drawn_rows.get((y0, y1)) if not cap_lines else drawn_rows.get((y0, y1)) or next(
            (d for k, d in drawn_rows.items() if abs(k[1] - y1) < 1), None)
        area = [0, int(y0 * Z), int(W * Z), int(y1 * Z)]
        _, crop, words = t.page_words(page, DPI, scan, box=area)       # scan: our own reader on the crop
        pad = 20 if scan else 0                                        # the reader pads the crop by 20 px
        gone = [pymupdf.Rect(*lines[i]["bbox"]) for i in flagged]
        if flagged:
            words = [w for w in words if not any(r.contains(pymupdf.Point(((w[1] + w[3]) / 2 + area[0] - pad) / Z,
                                                                          ((w[2] + w[4]) / 2 + area[1] - pad) / Z)) for r in gone)]
        header, rows = ex.grid(crop, words) if words else ([], [])
        layout = layout_check.annotate(getattr(ex, "sources", None), words,
                                        [x * Z - area[0] + pad for x in dt["xs"]] if dt and dt.get("xs") else None) if words else {}      # independent layout sources compared
        if layout.get("layout_add") and not os.environ.get("NO_LAYOUT_FIX"):      # a column that the sources show and the text supports
            ex.force_cols = layout_check.apply_gutters(ex.sources["cols"], layout["layout_add"])
            h2, r2 = ex.grid(crop, words)
            ex.force_cols = None
            if r2 and len(r2) >= len(rows) - 1:
                header, rows, layout["layout_fixed"] = h2, r2, True
        used_dt = None
        # a table drawn with rules gives exact cells, but only when each drawn row is a table row (not a few big cells)
        if dt and any(re.fullmatch(r"-?\d[\d,.]*(?:\s*\(\s*[<>]?[\d.]+\s*%?\s*\))?(?:\s+-?\d[\d,.]*(?:\s*\(\s*[<>]?[\d.]+\s*%?\s*\))?)+", c or "") for r in dt["rows"][1:] for c in r[1:]):
            dt = None                                 # one drawn cell holds several value lines: the rules do not split the rows, the text reader does
        if dt and abs(len(dt["rows"]) - 1 - len(rows)) <= 1 and len(dt["rows"]) >= 2 \
                and (max(len(r) for r in dt["rows"]) >= max((len(r) for r in [header] + rows), default=0)
                     or _same_words(dt["rows"], [header] + rows)):    # fewer columns than the text reader shows: a rule is missing, unless it holds all the same words
            header, rows, used_dt = dt["rows"][0], dt["rows"][1:], dt
        if not words and not used_dt:
            continue
        cols = max((sum(bool(c) for c in r) for r in rows), default=0)
        if len(rows) < 2 or cols < 2:
            continue
        if not used_dt:
            from . import table_post
            if table_post.list_like(header, rows, bool(cap_lines)):                  # a bullet list or indented paragraph stays text
                continue
        have = collections.Counter(x for r in rows + [header] for c in r for x in toks(c))
        notes = []
        for i in inside:
            need = collections.Counter(toks(lines[i]["text"]))
            ok = sum(min(have[k], v) for k, v in need.items())
            if (ok >= 0.6 * max(1, sum(need.values())) if scan else all(have[k] >= v for k, v in need.items())):
                have.subtract(need)
            else:
                notes.append(lines[i]["text"])
        # a heading is a heading even inside the model's box: a short line alone above the first row stays with the table
        key = " ".join(lines[i]["text"] for i in cap_lines)
        used |= set(inside) | set(cap_lines)
        items.append(dict(type="table", key=key, page=p + 1, bbox=[0, y0, W, y1], header=header, rows=rows,
                          notes=notes, y0=y0, source="ruled" if used_dt else "model", **layout))
    return items, used


# ---------------------------------------------------------------- figures
def clusters(rects, gap=6.0):
    """Union of rectangles that touch or lie within `gap` points of each other."""
    parent = list(range(len(rects)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    grid = collections.defaultdict(list)
    for i, r in enumerate(rects):
        for gx in range(int((r[0] - gap) // 40), int((r[2] + gap) // 40) + 1):
            for gy in range(int((r[1] - gap) // 40), int((r[3] + gap) // 40) + 1):
                for j in grid[(gx, gy)]:
                    q = rects[j]
                    if r[0] - gap <= q[2] and q[0] - gap <= r[2] and r[1] - gap <= q[3] and q[1] - gap <= r[3]:
                        parent[find(i)] = find(j)
                grid[(gx, gy)].append(i)
    out = collections.defaultdict(list)
    for i in range(len(rects)):
        out[find(i)].append(i)
    return list(out.values())


JUNK = {}                # page index -> marks that are not content (junk.py)
SCAN_BLOBS = {}          # page index -> ink blobs of a scanned page (from scan_layer)


def _covers(r, b):
    """True when the text box b lies (mostly) inside the rectangle r."""
    w, h = b[2] - b[0], b[3] - b[1]
    if w <= 0 or h <= 0:
        return False
    iw = min(r[2], b[2]) - max(r[0], b[0]); ih = min(r[3], b[3]) - max(r[1], b[1])
    return iw > 0 and ih > 0 and iw * ih >= 0.6 * w * h


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _overlap(a, b):
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def _curves(page, box):
    """Number of drawing path items (curve segments, bars, markers) inside the box: a measure of how much it is a chart."""
    n = 0
    for dr in page.get_drawings():
        r = dr["rect"]
        if box[0] - 2 <= (r[0] + r[2]) / 2 <= box[2] + 2 and box[1] - 2 <= (r[1] + r[3]) / 2 <= box[3] + 2 and dr["type"] in ("s", "fs", "f"):
            n += len(dr["items"]) if max(r[2] - r[0], r[3] - r[1]) > 1.5 else 0
    return n


def find_figures(doc, p, lines, flagged, used, tables, logos):
    page = doc[p]
    W, H = page.rect.width, page.rect.height
    inside_table = lambda r: any(t["bbox"][1] - 2 <= (r[1] + r[3]) / 2 <= t["bbox"][3] + 2 for t in tables)
    injunk = lambda r: p in JUNK and junk.inside(r, JUNK[p], frac=0.5)          # stamps, barcodes, signatures: not figures
    rects, weight = [], []
    vis = lambda r: (lambda q: (min(q[0], q[2]), min(q[1], q[3]), max(q[0], q[2]), max(q[1], q[3])))(tuple(pymupdf.Rect(r) * page.rotation_matrix))
    for im in page.get_image_info(xrefs=True):
        r = vis(im["bbox"])
        if (im.get("xref"), tuple(round(v / 4) for v in r)) in logos or r[2] - r[0] < 30 or r[3] - r[1] < 30:
            continue
        if (r[2] - r[0]) * (r[3] - r[1]) > 0.85 * W * H and p in SCAN_BLOBS:
            continue                                              # the scan itself (its drawings come from SCAN_BLOBS)
        if not inside_table(r) and not injunk(r):
            rects.append(r); weight.append(10)
    for b in SCAN_BLOBS.get(p, []):
        if not inside_table(b):
            rects.append(tuple(b)); weight.append(10)
    for d in page.get_drawings():
        r = vis(d["rect"])
        if (r[2] - r[0] > 0.9 * W and r[3] - r[1] > 0.9 * H) or inside_table(r) or injunk(r):
            continue
        thin = (r[2] - r[0] < 1.5 or r[3] - r[1] < 1.5)
        if thin and max(r[2] - r[0], r[3] - r[1]) > 150:
            continue                                    # a long ruling line (table grid, page rule) does not make or join a figure
        blank = d["type"] == "f" and len(d["items"]) <= 6 and all(i[0] in ("l", "re", "qu") for i in d["items"]) \
            and max(d.get("fill") or (1, 1, 1)) < 0.25                 # a solid black box: redaction, not a picture
        backdrop = d["type"] in ("f", "fs") and len(d["items"]) <= 6 and all(i[0] in ("l", "re", "qu") for i in d["items"]) \
            and any(_covers(r, l["bbox"]) for l in lines)              # a coloured box behind text (highlight, shaded row): not a picture
        # a frame round paragraphs of text (a boxed instruction, a call-out) is a container, not a picture
        sentences = sum(1 for l in lines if len(l["text"]) >= 25 and _covers(r, l["bbox"])) if len(d["items"]) <= 8 else 0
        backdrop = backdrop or sentences >= 2
        rects.append((r[0] - 0.5, r[1] - 0.5, r[2] + 0.5, r[3] + 0.5)); weight.append(0.5 if (thin or blank or backdrop) else len(d["items"]))
    figs = []
    for c in clusters(rects):
        w = sum(weight[i] for i in c)
        solid = sum(weight[i] for i in c if weight[i] >= 1)
        if solid < 4:                                           # only thin rules: table lines and underlines
            continue
        x0, y0 = min(rects[i][0] for i in c), min(rects[i][1] for i in c)
        x1, y1 = max(rects[i][2] for i in c), max(rects[i][3] for i in c)
        if (x1 - x0) < 50 or (y1 - y0) < 30 or w < 6:
            continue
        figs.append([x0, y0, x1, y1])
    # axis labels, ticks and legends belong to the figure
    free = [i for i, l in enumerate(lines) if i not in flagged and i not in used]
    cores = [list(f) for f in figs]
    for f in figs:
        for _ in range(2):
            for i in free:
                b = lines[i]["bbox"]
                if b[0] < f[2] + 8 and b[2] > f[0] - 8 and b[1] < f[3] + 8 and b[3] > f[1] - 8 \
                        and not is_cap(lines[i], "table") and not is_cap(lines[i], "figure") \
                        and not NUMBERED.match(lines[i]["text"]) and not (lines[i]["bold"] and lines[i]["size"] >= 12) \
                        and (b[3] - b[1]) < 40:                       # a heading right above a picture stays a heading
                    f[0], f[1], f[2], f[3] = min(f[0], b[0]), min(f[1], b[1]), max(f[2], b[2]), max(f[3], b[3])
    inb = lambda b, R: R[0] <= (b[0] + b[2]) / 2 <= R[2] and R[1] <= (b[1] + b[3]) / 2 <= R[3]
    for k, f in enumerate(figs):                       # picture + paragraphs grown into one box: keep the picture, give the text back
        sentences = [i for i in free if len(lines[i]["text"]) >= 30 and inb(lines[i]["bbox"], f) and not inb(lines[i]["bbox"], cores[k])]
        if len(sentences) >= 4:
            c = list(cores[k])
            for i in free:
                b = lines[i]["bbox"]
                if len(lines[i]["text"]) <= 20 and b[0] < c[2] + 8 and b[2] > c[0] - 8 and b[1] < c[3] + 8 and b[3] > c[1] - 8:
                    c = [min(c[0], b[0]), min(c[1], b[1]), max(c[2], b[2]), max(c[3], b[3])]
            figs[k] = c
    def numeric_inside(f):
        ls = [lines[i]["text"] for i in free if f[0] <= (lines[i]["bbox"][0] + lines[i]["bbox"][2]) / 2 <= f[2]
              and f[1] <= (lines[i]["bbox"][1] + lines[i]["bbox"][3]) / 2 <= f[3]]
        return len(ls) >= 4 and sum(numeric_row(x) for x in ls) >= 0.5 * len(ls)
    def drawn_weight(f):                               # how much real drawing (curves, bars, pictures) lies in the box
        return sum(w for r, w in zip(rects, weight) if f[0] - 2 <= (r[0] + r[2]) / 2 <= f[2] + 2 and f[1] - 2 <= (r[1] + r[3]) / 2 <= f[3] + 2 and w >= 1)
    figs = [f for f in figs if not numeric_inside(f) or drawn_weight(f) >= 40]    # numbers around many curves = a chart with axis labels, not a table
    if p in SCAN_BLOBS:                              # a form or a block of text with ink marks is not a chart
        def texty(f):
            ls = [lines[i]["text"] for i in free if f[0] <= (lines[i]["bbox"][0] + lines[i]["bbox"][2]) / 2 <= f[2]
                  and f[1] <= (lines[i]["bbox"][1] + lines[i]["bbox"][3]) / 2 <= f[3]]
            avg = sum(map(len, ls)) / len(ls) if ls else 0
            return (len(ls) >= 8 and avg >= 22) or (f[2] - f[0]) * (f[3] - f[1]) > 0.45 * W * H
        figs = [f for f in figs if not texty(f)]
    merged = []
    for f in sorted(figs, key=lambda f: f[1]):          # figures that overlap after the labels were added are one figure
        if merged and f[0] < merged[-1][2] and f[2] > merged[-1][0] and f[1] < merged[-1][3] + 4:
            m = merged[-1]
            m[:] = [min(m[0], f[0]), min(m[1], f[1]), max(m[2], f[2]), max(m[3], f[3])]
        else:
            merged.append(list(f))
    def is_cap_between(a, b):                              # a caption line between two boxes means two figures
        y0, y1, x0, x1 = min(a[3], b[3]), max(a[1], b[1]), max(a[0], b[0]), min(a[2], b[2])
        return any((is_cap(lines[i], "figure") or is_cap(lines[i], "table")) and y0 - 2 <= lines[i]["bbox"][1] <= y1 + 2 for i in free) if y1 > y0 else False
    def body_text_between(A, B):                          # sentences lying in the joined box but in neither part: do not join
        U = (min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3]))
        inbox = lambda b, R: R[0] <= (b[0] + b[2]) / 2 <= R[2] and R[1] <= (b[1] + b[3]) / 2 <= R[3]
        return sum(1 for i in free if len(lines[i]["text"]) >= 30 and inbox(lines[i]["bbox"], U)
                   and not inbox(lines[i]["bbox"], A) and not inbox(lines[i]["bbox"], B)) >= 2
    changed = True
    while changed and len(merged) > 1:                     # panels of one chart: close together, side by side or stacked
        changed = False
        for a in range(len(merged)):
            for b in range(a + 1, len(merged)):
                A, B = merged[a], merged[b]
                gx, gy = max(A[0], B[0]) - min(A[2], B[2]), max(A[1], B[1]) - min(A[3], B[3])
                ox = min(A[2], B[2]) - max(A[0], B[0]); oy = min(A[3], B[3]) - max(A[1], B[1])
                side = gx <= 90 and gy < 0 and oy >= 0.5 * min(A[3] - A[1], B[3] - B[1])
                stack = gy <= 30 and gx < 0 and ox >= 0.5 * min(A[2] - A[0], B[2] - B[0]) and not is_cap_between(A, B)
                if (side or stack) and body_text_between(A, B):
                    side = stack = False
                if side or stack:
                    merged[a] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])]
                    del merged[b]; changed = True
                    break
            if changed:
                break
    items, taken = [], set()
    for f in merged:
        words = [i for i in free if f[0] - 1 <= (lines[i]["bbox"][0] + lines[i]["bbox"][2]) / 2 <= f[2] + 1
                 and f[1] - 1 <= (lines[i]["bbox"][1] + lines[i]["bbox"][3]) / 2 <= f[3] + 1]
        cap = None
        for kinds in (("figure",), ("table",)):                  # a Figure caption first; TFL chart pages are titled 'Table ...'
            for lo, hi, sign in ((f[3], f[3] + 60, 1), (f[1] - 120, f[1], -1)):          # below first, then above
                c = [i for i in free if any(is_cap(lines[i], k) for k in kinds) and i not in taken
                     and lo - 2 <= lines[i]["bbox"][1] <= hi and lines[i]["bbox"][0] < f[2] and lines[i]["bbox"][2] > f[0]]
                if c:
                    cap = min(c, key=lambda i: abs(lines[i]["bbox"][1] - (f[3] if sign > 0 else f[1])))
                    break
            if cap is not None:
                break
        cap_lines = caption_block(lines, cap) if cap is not None else []
        taken |= set(cap_lines)
        items.append(dict(type="figure", key=" ".join(lines[i]["text"] for i in cap_lines), page=p + 1, bbox=f,
                          words=[lines[i]["text"] for i in words], has_caption=bool(cap_lines), y0=f[1], idx=words + cap_lines, widx=list(words)))
        taken |= set(words)
    return items, taken


def page_idx_is_scan(p):
    return p in SCAN_BLOBS


def save_figure(doc, p, item, figdir, n, lines=()):
    """PNG file, and the figure as one SVG string inside the item (vector paths and real text; a picture is traced)."""
    from . import figure_vector as fv
    page = doc[p]
    r = pymupdf.Rect(*item["bbox"]) & page.rect
    os.makedirs(figdir, exist_ok=True)
    base = os.path.join(figdir, f"p{p + 1}_f{n}")
    page.get_pixmap(clip=r, dpi=200).save(base + ".png")
    inside = [(lines[i]["text"], lines[i]["bbox"], lines[i]["size"]) for i in item.get("widx", [])]
    svg, kind = fv.figure_svg(page, r, ocr_lines=inside, force_trace=page_idx_is_scan(p))
    item["image"], item["svg"], item["svg_kind"] = base + ".png", svg, kind
    from . import figure_text
    item["labels"] = figure_text.figure_labels(inside, tuple(r))      # axis ticks, axis titles, legend as fields
    open(base + ".svg", "w").write(svg)
    item["svg_file"] = base + ".svg"


# ---------------------------------------------------------------- text and headings
def body_size(all_lines):
    c = collections.Counter()
    for l in all_lines:
        c[l["size"]] += len(l["text"])
    return c.most_common(1)[0][0] if c else 10.0


def heading_info(l, body):
    t = l["text"]
    if len(t) > 160 or re.fullmatch(r"[\d\s.,\-]+", t) or TOCLINE.search(t):
        return None
    if len(re.findall(r"[A-Za-z0-9]", t)) < 3:                    # a drop cap or a stray character is not a heading
        return None
    numbered = NUMBERED.match(t) and not t.rstrip().endswith((".", ";", ",")) or re.match(r"^[1-9]\d{0,2}(\.\d{1,3})+\.?\s+[^a-z\s]", t)
    scan = l.get("scan")
    big = l["size"] >= body * (1.3 if scan else 1.12) and (not scan or len(t) <= 100 and len(t.split()) <= 14
                                                           and not t.endswith((".", ";", ":")) and sum(c.isalpha() for c in t) >= 0.6 * len(t))
    letters = [c for c in t if c.isalpha()]
    caps = bool(scan or l.get("nlines") == 1) and len(letters) >= 6 and len(t.split()) >= 2 and len(t) <= 90 and sum(c.isupper() for c in letters) >= 0.85 * len(letters) \
        and not t.endswith((".", ",", ";")) and not numeric_row(t)             # a scan has no bold: a line in capitals is a heading
    bold = l["bold"] and len(t) <= 100 and l["size"] >= body * 0.95 and l["nlines"] <= 3
    appendix = bool(APPENDIX_NO.match(t)) and l["bold"] and not t.rstrip().endswith((".", ";", ","))   # bold, so a sentence "A.3. is ..." is not taken
    num = (bool(numbered) and len(t) <= 110 and l["size"] >= body * 0.95 and not l.get("_li")) or (appendix and len(t) <= 130 and l["size"] >= body * 0.85)
    if not (big or bold or num or caps):
        return None
    if t.endswith(",") or numeric_row(t):
        return None
    depth = len(re.match(r"^\d+(?:\.\d+)*", t).group(0).split(".")) if num and re.match(r"^\d", t) else (len(re.match(r"^[A-Z](?:\.\d+)+", t).group(0).split(".")) if num and APPENDIX_NO.match(t) else None)
    return dict(style=(l["size"], l["bold"]), depth=depth)


def build_text(entries, body):
    """entries: ('line', page, line) | ('table'/'figure', page, item) in reading order -> list of items.
    Section = heading (key) and the text up to the next heading (value). Tables and figures are their own items."""
    styles = sorted({h["style"] for k, p, x in entries if k == "line" for h in [heading_info(x, body)] if h},
                    key=lambda s: (-s[0], not s[1]))
    rank = {s: i + 1 for i, s in enumerate(styles)}
    out = []
    st = dict(cur=None, prev=None, pending=None)

    def new_section(key="", level=0, page=1, cont=False):
        st["cur"] = dict(type="section", key=key, level=level, page=page, paras=[], continued=cont)
        if key:
            st["last"] = (key, level)

    def flush():
        cur = st["cur"]
        if cur is not None and cur["paras"] or (cur is not None and cur["key"] and not cur.get("continued")):
            cur["value"] = "\n\n".join(cur.pop("paras"))
            cur["value_fmt"] = text_fmt.join_paras(cur.pop("fparas", []))
            out.append(cur)
        st["cur"] = None

    def drop_caption(p):
        if st["pending"]:
            out.append(dict(type="figure", key=st["pending"][0], page=st["pending"][1] + 1, bbox=None, words=[],
                            has_caption=True, image=None, svg=None))
            st["pending"] = None

    new_section()
    text_fmt.list_flags(entries)                                    # numbered / bulleted lines that are list items, not headings
    by_page = collections.defaultdict(list)                         # a page with a run of 'Figure n ...' lines and no graphic is a list of figures, not captions
    for e in entries:
        by_page[e[1]].append(e)
    for p_, es in by_page.items():
        capl = [x for k, _, x in es if k == "line" and is_cap(x, "figure")]
        if len(capl) >= 3 and not any(k == "figure" for k, _, x in es):
            for x in capl:
                x["not_cap"] = True
    for kind, p, x in entries:
        if st["cur"] is None:                       # text that goes on after a table or figure keeps its heading as the key
            last = st.get("last")
            st["cur"] = dict(type="section", key=last[0] if last else "", level=last[1] if last else 0, page=p + 1,
                             paras=[], continued=bool(last))
        if kind != "line":
            if kind == "figure" and not x["key"] and st["pending"]:
                x["key"], x["has_caption"] = st["pending"][0], True
                st["pending"] = None
            elif kind == "figure" and not x["key"] and st.get("lastfig", (None, ""))[0] == p:
                x["key"], x["has_caption"], x["panel_of_previous"] = st["lastfig"][1], True, True     # a second panel under a captioned figure on the same page
            if kind == "figure" and x["key"] and not x.get("panel_of_previous"):
                st["lastfig"] = (p, x["key"])
            drop_caption(p)
            flush(); out.append(x); st["prev"] = None
            continue
        prev = st["prev"]
        # a figure caption line that has no graphic next to it: it belongs to the figure that follows (maybe on the next page)
        if is_cap(x, "figure") and not x.get("not_cap"):
            drop_caption(p)
            st["pending"] = (x["text"], p)
            st["prev"] = ("cap", x["size"], x["bbox"][3], x["bold"])
            continue
        if st["pending"] and prev and prev[0] == "cap" and x["size"] == prev[1] and x["bold"] == prev[3] \
                and x["bbox"][1] - prev[2] < 0.5 * x["size"]:
            st["pending"] = (st["pending"][0] + " " + x["text"], st["pending"][1])      # the caption goes on to a second line
            st["prev"] = ("cap", x["size"], x["bbox"][3], x["bold"])
            continue
        h = heading_info(x, body)
        if h:
            if prev and prev[0] == "heading" and prev[1] == h["style"] and x["bbox"][1] - prev[2] < 0.7 * x["size"] \
                    and h["depth"] is None and prev[3] == p:               # same page only (y values of two pages are not comparable)
                st["cur"]["key"] += " " + x["text"]                      # a wrapped heading
                st["prev"] = ("heading", h["style"], x["bbox"][3], p)
                continue
            drop_caption(p)
            flush()
            new_section(x["text"], h["depth"] or rank[h["style"]], p + 1)
            st["prev"] = ("heading", h["style"], x["bbox"][3], p)
            continue
        starts = prev is None or prev[0] != "line" or x["block"] != prev[3] or x["bbox"][1] - prev[2] > 1.1 * x["size"]
        ri = text_fmt.run_in(x) if starts and x.get("spans") and not x.get("scan") else None
        if ri:                                                        # 'Methods. Text goes on on the same line'
            drop_caption(p)
            flush()
            new_section(ri[0], ((st.get("last") or ("", 0))[1] or 0) + 1, p + 1)
            st["cur"]["paras"].append(ri[1]); st["cur"].setdefault("fparas", []).append([ri[2], False])
            st["prev"] = ("line", None, x["bbox"][3], x["block"])
            continue
        cur = st["cur"]
        gap = x["bbox"][1] - prev[2] if prev and prev[0] == "line" else None
        fresh = prev is None or prev[0] != "line" or x["block"] != prev[3] or gap > 1.1 * x["size"] \
            or re.match(r"^([\u2022\-\u2013\u00b7]|\(?[a-z0-9]{1,2}[.)])\s", x["text"])
        fm, fp = text_fmt.fmt_line(x), cur.setdefault("fparas", [])
        if fresh or not cur["paras"]:
            cur["paras"].append(x["text"]); fp.append([fm, text_fmt.is_item(x["text"])])
        else:
            a = cur["paras"][-1]
            cur["paras"][-1] = (a[:-1] if a.endswith("-") and x["text"][:1].islower() else a + " ") + x["text"]
            if fp:
                fp[-1][0] = text_fmt.join_fmt(fp[-1][0], fm)
        st["prev"] = ("line", None, x["bbox"][3], x["block"])
    drop_caption(entries[-1][1] if entries else 0)
    flush()
    return out


# ---------------------------------------------------------------- driver
def run(pdf, pages=None, figdir="figs", tables=True, figures=True, scan=None, log=None):
    """Whole-document extraction. The stages live in pipeline.py (this file keeps the page-level helpers)."""
    from . import pipeline
    return pipeline.run(pdf, pages, figdir, tables, figures, scan, log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf"); ap.add_argument("out")
    ap.add_argument("--pages", help="e.g. 1-40 or 3,5,9")
    ap.add_argument("--figdir", default="figs")
    ap.add_argument("--no-tables", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    pg = None
    if a.pages:
        pg = []
        for part in a.pages.split(","):
            lo, _, hi = part.partition("-")
            pg += list(range(int(lo) - 1, int(hi or lo)))
    res = run(a.pdf, pg, a.figdir, not a.no_tables, not a.no_figures)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(a.pdf, res["stats"], "removed kinds:", len(res["removed"]), "items:", len(res["items"]))
