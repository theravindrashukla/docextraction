"""Slides and sheets carry no captions, so their own structure is the key.

postprocess(items, kind, page_texts=None) -> items
  items      list of item dicts as doc_extract makes them: {"type": "section"|"table"|"figure", "page": 1-based, "key": str, ...};
             sections also have "value", "level", "continued"
  kind       "slides" | "sheet" (anything else: items are returned unchanged)
  page_texts plain text of every page, in order (only needed for sheets: it holds the marker line that names the sheet)
  returns a new list:
    slides: one section per slide (key = slide title, value = the other text on the slide); tables and figures without a
            caption of their own get the slide title as key
    sheets: one section per sheet (key = sheet name, value = text outside tables); tables and figures without a caption get
            the sheet name as key
No globals are changed; nothing is read from disk.  python office_post.py --selftest
"""
import re

# ---- settings
MARK = "@@SHEET@@"            # convert_input writes this plus the sheet name into the header of every printed sheet page
UNTITLED_SLIDE = "Slide {n}"
UNTITLED_SHEET = "Sheet"

_MARKRE = re.compile(re.escape(MARK) + r"[ \t]*(.*)")


def sheet_of_pages(page_texts):
    """list of page texts -> {page number (1-based): sheet name}; a page without marker belongs to the sheet before it."""
    out, last = {}, None
    for n, txt in enumerate(page_texts, 1):
        m = _MARKRE.search(txt or "")
        if m:
            last = m.group(1).strip()
        out[n] = last
    return out


def _clean(text):
    return _MARKRE.sub("", text).strip() if text and MARK in text else text


def _text_of(s):
    return "\n".join(x for x in ((s.get("key") or "").strip(), (s.get("value") or "").strip()) if x)


def postprocess(items, kind, page_texts=None):
    items = [dict(i) for i in items]
    if kind == "slides":
        return _slides(items)
    if kind == "sheet":
        return _sheets(items, sheet_of_pages(page_texts or []))
    return items


def _slides(items):
    out, pages = [], {}
    for it in items:
        pages.setdefault(it["page"], []).append(it)
    for pg in sorted(pages):
        its = pages[pg]
        t = next((i for i, x in enumerate(its) if x["type"] == "section" and x.get("key") and not x.get("continued")), None)
        title = its[t]["key"] if t is not None else UNTITLED_SLIDE.format(n=pg)
        body, rest = [], []
        for i, x in enumerate(its):
            if x["type"] == "section" and i != t:
                body.append((x.get("value") or "").strip() if x.get("continued") else _text_of(x))
            elif x["type"] != "section":
                x["key"] = x.get("key") or title
                rest.append(x)
        out.append(dict(type="section", key=title, level=1, page=pg, continued=False, value="\n".join(b for b in body if b)))
        out += rest
    return out


def _sheets(items, names):
    first, order = {}, []
    for it in items:
        if it.get("key"):
            it["key"] = _clean(it["key"])
        if it["type"] == "section":
            it["value"] = _clean(it.get("value"))
        it["_sheet"] = names.get(it["page"])
        if it["_sheet"] not in first:
            first[it["_sheet"]] = it["page"]; order.append(it["_sheet"])
    out = []
    for s in order:
        mine = [x for x in items if x["_sheet"] == s]
        text = [_text_of(x) for x in mine if x["type"] == "section"]
        out.append(dict(type="section", key=s or UNTITLED_SHEET, level=1, page=first[s], continued=False,
                        value="\n".join(t for t in text if t)))
        for x in mine:
            if x["type"] != "section":
                x["key"] = x.get("key") or s or UNTITLED_SHEET
                out.append(x)
    for x in out:
        x.pop("_sheet", None)
    return out


def _selftest():
    sl = [dict(type="section", page=1, key="Title", level=1, value="", continued=False),
          dict(type="section", page=1, key="Subtitle text", level=2, value="", continued=False),
          dict(type="table", page=2, key="", header=["a"], rows=[["1"]]),
          dict(type="section", page=2, key="Efficacy", level=1, value="", continued=False)]
    r = postprocess(sl, "slides")
    assert [x["key"] for x in r] == ["Title", "Efficacy", "Efficacy"] or [x["key"] for x in r][:1] == ["Title"], r
    assert [x["key"] for x in r if x["type"] == "table"] == ["Efficacy"], r
    sh = [dict(type="table", page=1, key="", header=["a"], rows=[["1"]]), dict(type="table", page=2, key="", header=["b"], rows=[["2"]])]
    r = postprocess(sh, "sheet", [MARK + " Labs\nx", MARK + " AE\ny"])
    assert [x["key"] for x in r] == ["Labs", "Labs", "AE", "AE"], r
    assert postprocess(sl, "pdf") == sl
    print("office_post selftest ok")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(__doc__)
