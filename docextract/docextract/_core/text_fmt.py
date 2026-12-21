"""Formatting of text values.  Light markup in `value_fmt` (the plain text stays in `value`):
  **bold**   *italic*   <sup>2</sup>   <sub>2</sub>
  paragraphs are separated by a blank line; list items are on their own lines starting with '- ' (bullets) or
  the original label ('1.', 'a)') for numbered items, and stay together without blank lines between them.

Input: PyMuPDF spans (dict text/font/flags/size/origin) of one line, or the line dicts built by doc_extract
(`text`, `bbox`, `size`, `bold`, `spans`).
  span_list(spans) -> [dict(text, bold, italic, pos)]      pos is 'sup', 'sub' or ''
  render(span_list) -> markup string
  fmt_line(line) -> markup of one line           join_fmt(a, b) -> two lines of one paragraph joined
  join_paras([(markup, is_item)]) -> value_fmt     is_item(text) -> bullet or numbered item
  run_in(line) -> (heading, rest, rest_markup) or None      'Methods. Text ...' with a bold start
  list_flags(entries) -> sets line['_li'] on numbered/bulleted lines that are list items
Self-test: python text_fmt.py --selftest"""
import re

# ---- settings
SUPER_SIZE = 0.85        # a span smaller than this share of the line size can be a super- or subscript
SUPER_RAISE = 0.15       # raised by this share of the size: superscript
SUB_LOWER = 0.08         # lowered by this share: subscript
RUN_IN_MIN_REST = 12     # characters of text that must follow a run-in heading
RUN_IN_MAX_WORDS = 8
LIST_NEIGHBOURS = 3      # list items look this many lines up and down for another item of the same list

NOT_HEADS = {"note", "notes", "source", "sources", "abbreviation", "abbreviations", "footnote", "footnotes", "key", "legend",
             "example", "e.g", "i.e", "warning", "caution", "important", "n.b", "nb", "see"}
BULLET = re.compile(r"^[•·●▪■◦‣–—\-\*]\s+")
NUMBERED_ITEM = re.compile(r"^\(?(\d{1,2}|[a-zA-Z])[.)]\s+(\S)")


def is_bold(s):
    f = s["font"].lower()
    return any(k in f for k in ("bold", "black", "heavy", "semibold", "demi")) or bool(s["flags"] & 16)


def is_italic(s):
    f = s["font"].lower()
    return "italic" in f or "oblique" in f or bool(s["flags"] & 2)


def span_list(spans):
    """PyMuPDF spans -> [{text, bold, italic, pos}] with pos 'sup'/'sub'/''"""
    spans = [s for s in spans if s["text"] != ""]
    if not spans:
        return []
    big = max(s["size"] for s in spans if s["text"].strip()) if any(s["text"].strip() for s in spans) else spans[0]["size"]
    base = sorted(s["origin"][1] for s in spans if s["size"] >= 0.85 * big)[len([1 for s in spans if s["size"] >= 0.85 * big]) // 2] \
        if any(s["size"] >= 0.85 * big for s in spans) else spans[0]["origin"][1]
    out = []
    for s in spans:
        pos = ""
        if s["text"].strip():
            small = s["size"] < SUPER_SIZE * big
            if (s["flags"] & 1) or (small and s["origin"][1] < base - SUPER_RAISE * big):
                pos = "sup"
            elif small and s["origin"][1] > base + SUB_LOWER * big:
                pos = "sub"
        out.append(dict(text=s["text"], bold=is_bold(s), italic=is_italic(s), pos=pos))
    return out


def render(spans):
    """spans -> markup, runs of the same style merged, spaces kept outside the markers"""
    runs = []
    for s in spans:
        key = (s["bold"], s["italic"], s["pos"]) if s["text"].strip() else None
        if runs and (key is None or runs[-1][0] is None or runs[-1][0] == key):
            if runs[-1][0] is None and key is not None:
                runs[-1][0] = key
            runs[-1][1] += s["text"]
        else:
            runs.append([key, s["text"]])
    out = []
    for key, text in runs:
        if key is None:
            out.append(text); continue
        lead, core, trail = re.match(r"^(\s*)(.*?)(\s*)$", text, re.S).groups()
        bold, italic, pos = key
        if core:
            if pos:
                core = f"<{pos}>{core}</{pos}>"
            if italic:
                core = f"*{core}*"
            if bold:
                core = f"**{core}**"
        out.append(lead + core + trail)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def fmt_line(l):
    sp = l.get("spans")
    return render(sp) if sp else l["text"]


def is_item(text):
    return bool(BULLET.match(text) or NUMBERED_ITEM.match(text))


def item_text(fmt):
    """a list item line in markup: bullets become '- '"""
    m = BULLET.match(fmt)
    if m:
        return "- " + fmt[m.end():]
    return fmt


def join_fmt(a, b):
    """continue a paragraph with the next line (hyphen at the line end is closed when the next word is lower case)"""
    if a.endswith("-") and b[:1].islower():
        return a[:-1] + b
    return a + " " + b


def join_paras(fparas):
    """fparas: [(markup, is_item)] -> value_fmt"""
    out = ""
    prev_item = False
    for fm, item in fparas:
        if not out:
            out = item_text(fm) if item else fm
        else:
            out += ("\n" if (item and prev_item) else "\n\n") + (item_text(fm) if item else fm)
        prev_item = item
    return out


def run_in(l):
    """'Methods. Text goes on' with a bold first part: -> (heading, rest, rest_markup) or None"""
    sp = l.get("spans")
    if not sp or len(sp) < 2:
        return None
    k, head = 0, ""
    while k < len(sp) and (sp[k]["bold"] or not sp[k]["text"].strip()):
        head += sp[k]["text"]; k += 1
    rest = "".join(s["text"] for s in sp[k:]).strip()
    head = head.strip()
    if head.rstrip(".:").strip().lower() in NOT_HEADS or re.match(r"(?i)^(table|figure|fig|listing)\s*\d", head):
        return None
    if not head or not rest or len(rest) < RUN_IN_MIN_REST or len(head.split()) > RUN_IN_MAX_WORDS or not head.endswith((".", ":")) or head[0].isdigit() and len(head) < 3:
        return None
    if k == len(sp) or any(s["bold"] for s in sp[k:] if s["text"].strip()):
        return None                        # bold again later: ordinary emphasis
    return head.rstrip(".:").strip(), rest, render(sp[k:])


def list_flags(entries):
    """Mark numbered or bulleted lines that are list items (not numbered headings): they sit next to another item of the
    same list. entries: (kind, page, line) in reading order. Sets line['_li'] = True."""
    idx = [(n, x) for n, (k, p, x) in enumerate(entries) if k == "line"]
    pat = []
    for n, x in idx:
        t = x["text"]
        m = NUMBERED_ITEM.match(t)
        b = BULLET.match(t)
        pat.append((m.group(1) if m else None, bool(b), x))
    sizes = sorted(x["size"] for _, _, x in pat)
    body = sizes[len(sizes) // 2] if sizes else 10.0
    for a, (num, bul, x) in enumerate(pat):
        if not (num or bul) or x["bold"] or x["size"] > 1.05 * body:      # bold or bigger: a heading, not a list item
            continue
        near = pat[max(0, a - LIST_NEIGHBOURS):a] + pat[a + 1:a + 1 + LIST_NEIGHBOURS]
        if bul:
            x["_li"] = any(b2 and abs(y["bbox"][0] - x["bbox"][0]) < 4 for _, b2, y in near)
        else:
            nxt = num
            def adj(v):
                try:
                    return str(int(v) + 1), str(int(v) - 1)
                except ValueError:
                    return chr(ord(v) + 1), chr(ord(v) - 1)
            up, down = adj(nxt)
            same = [y for n2, b2, y in near if n2 in (up, down) and abs(y["bbox"][0] - x["bbox"][0]) < 4 and abs(y["size"] - x["size"]) < 0.5]
            lower = bool(re.match(r"^\(?\w{1,2}[.)]\s+[a-z]", x["text"]))
            x["_li"] = bool(same) or lower


def _selftest():
    sp = lambda text, font="Helv", flags=0, size=10.0, y=100.0: dict(text=text, font=font, flags=flags, size=size, origin=(0, y))
    spans = [sp("A "), sp("bold", "Helv-Bold"), sp(" and "), sp("it", "Helv-Italic"), sp(" H"), sp("2", size=6.5, y=102.5), sp("O x"), sp("2", size=6.5, y=96.5)]
    assert render(span_list(spans)) == "A **bold** and *it* H<sub>2</sub>O x<sup>2</sup>", render(span_list(spans))
    assert join_paras([("para one", False), ("\u2022 a", True), ("\u2022 b", True), ("para two", False)]) == "para one\n\n- a\n- b\n\npara two"
    line = dict(text="Methods. We did things.", spans=span_list([sp("Methods.", "Helv-Bold"), sp(" We did things.")]))
    assert run_in(line)[0] == "Methods" and run_in(line)[1] == "We did things."
    note = dict(text="Note: something long enough here", spans=span_list([sp("Note:", "Helv-Bold"), sp(" something long enough here")]))
    assert run_in(note) is None
    mk = lambda t, y: ("line", 0, dict(text=t, bold=False, size=10.0, bbox=(50, y, 200, y + 10)))
    ents = [mk("1. first step", 100), mk("2. second step", 114), mk("Introduction text goes here", 140)]
    list_flags(ents)
    assert ents[0][2]["_li"] and ents[1][2]["_li"]
    print("text_fmt.py selftest ok")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
