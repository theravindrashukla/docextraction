"""Table post-processing stage (pure: plain dicts in, plain dicts out; stdlib only; no state kept between calls).

  process(items, sizes=None, cfg=None, vocab=None) -> (items, stats)
    items : list of item dicts in reading order, as made by doc_extract:
              table  {type, key, page, bbox [x0,y0,x1,y1], header [str], rows [[str]], notes [str], source}
              section{type, key, page, value, continued}      figure {type, ...}  (figures are passed through)
    sizes : {page_no (1-based): (width, height)} in points, optional (default letter)
    cfg   : dict overriding any key of CONFIG
    vocab : {page_no: set of words of the page's text layer}, optional: used to repair words that a table reader split
    out   : the same list; every table item additionally has
              pages [int], page_rows [{page, rows}]  (rows of each original piece, header first)
              footnotes [{marker, text, cells [[row, col]]}]   (row -1 = header)
              header_rows_n, columns [str], group_rows [int], subtables [{header, rows, at}] (if stacked),
              quality {ragged_rows, suspect_merged_cells, n_suspect}, merged_cells_split, dedup_dropped,
              nested [{at [row,col], header, rows}]  (a table inside a cell is taken out of the grid)
            continuation tables are merged into the first piece; stats = counters.
  What it does: multipage tables -> one item; orphan captions; footnotes (+ the cells that carry the marker);
  duplicate header/rows/text; header lines, group rows, stacked sub-tables; nested tables; merged-cell checks and
  repair; rows of a table that went on at the next page but were read as text are taken back into the table.
  Self-test: python table_post.py --selftest"""

import collections, copy, re

CONFIG = dict(
    low_start=0.55,        # a table piece that ends below this share of the page height may go on at the next page
    high_start=0.40,       # ... and the next piece must start above this share
    header_sim=0.5,        # share of header words shared with the previous piece = same table
    header_sim_dup=0.6,    # header words (Jaccard) above this = a repeated header
    col_slack=1,           # columns may differ by this many when the headers match
    dup_text_share=0.9,    # a paragraph whose words are this share inside the table is a duplicate of it
    dup_text_numeric=0.5,  # ... and at least this share of its words contain digits
    footnote_max_len=700, footnote_wrap_len=240,
    list_first_share=0.6,
    list_prose_share=0.6,
    axis_num_share=0.75,
    axis_max_words=4,
    group_min_value_rows=1,
    sub_filled_share=0.6,  # a sub-table header fills at least this share of the columns
)

NUM = re.compile(r"^[<>(+\-~≤≥]*\s*\d")
NA = re.compile(r"^(NA|ND|NC|NE|NR|N/A|-|—|–)$", re.I)
FOOT = re.compile(r"^\s*(\[\w{1,3}\]|\(\w{1,3}\)|\w\)|[*†‡§¶#]+|\d{1,2}\.\s|(?:notes?|source|sources|abbreviations?|key|legend|footnotes?)\s*[:.]|[¹²³⁴-⁹]+)", re.I)
CONT = re.compile(r"(?i)[\s(\[]*(continued|cont\.?|cont'd)[\s)\].:]*$|[\s(\[]*(continued|cont\.?|cont'd)\b[^a-z]*")
SUPER = str.maketrans("¹²³⁴⁵⁶⁷⁸⁹⁰", "1234567890")
nz = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
toks = lambda s: re.findall(r"[A-Za-z0-9]+", s or "")


def is_num(c):
    c = (c or "").strip()
    return bool(NUM.match(c) or NA.match(c))


def rowkey(r):
    return tuple(nz(c) for c in r)


def base_caption(k):
    k = CONT.sub("", k or "")
    return nz(k)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def head_tokens(t):
    ts = set()
    for r in [t["header"]] + t["rows"][:t.get("header_rows_n", 0) + 2]:
        for c in r:
            ts |= {x.lower() for x in toks(c)}
    return ts


def pad(rows, n):
    return [list(r) + [""] * (n - len(r)) for r in rows]


# ---------------------------------------------------------------- structure
def header_rows_after(t):
    """How many leading rows of t['rows'] go on with the header (several header lines): no value cell and text
    somewhere besides the first column."""
    n = 0
    for r in t["rows"][:4]:
        filled = [i for i, c in enumerate(r) if (c or "").strip()]
        if not filled or any(is_num(c) for c in r):
            break
        if len(filled) >= 2 or (filled and filled[0] >= 1):
            n += 1
        else:
            break
    return n


def column_names(t):
    hs = [t["header"]] + t["rows"][:t.get("header_rows_n", 0)]
    n = max((len(r) for r in hs), default=0)
    out = []
    for c in range(n):
        parts = []
        for r in hs:
            v = (r[c] if c < len(r) else "").strip()
            if v and v not in parts:
                parts.append(v)
        out.append(" ".join(parts))
    return out


def group_rows(t):
    """Rows that only carry a label in the first column and are followed by value rows: group headings."""
    rows, g = t["rows"], []
    for i, r in enumerate(rows):
        if i < t.get("header_rows_n", 0):
            continue
        filled = [j for j, c in enumerate(r) if (c or "").strip()]
        if len(filled) == 1 and filled[0] == 0 and not is_num(r[0]) and i + 1 < len(rows) and any(is_num(c) for c in rows[i + 1]):
            g.append(i)
    return g


def subtables(t):
    """A header-like row after value rows (several words, no values, most columns filled) starts a stacked sub-table."""
    rows, cuts = t["rows"], []
    seen_val = False
    ncol = max((len(r) for r in rows), default=0)
    for i, r in enumerate(rows):
        if i < t.get("header_rows_n", 0):
            continue
        has_val = any(is_num(c) for c in r)
        filled = sum(bool((c or "").strip()) for c in r)
        if seen_val and not has_val and filled >= max(3, CONFIG["sub_filled_share"] * ncol) and i + 1 < len(rows) and any(is_num(c) for c in rows[i + 1]) \
                and i - 1 >= 0 and any(is_num(c) for c in rows[i - 1]):
            cuts.append(i)
        seen_val = seen_val or has_val
    return cuts


VAL = re.compile(r"\d[\d.,]*\s*[-\u2013;]\s*\d[\d.,]*|[<>]?-?\d[\d.,]*\s*(?:\([^)]*\)|%)?|NA|ND|NC|NE")


def value_tokens(v):
    """Values inside one cell: '12 (3.4%)' is one value; '1 (0.4%) 0 0' are three. None if the cell has words."""
    v = (v or "").strip()
    if len(re.findall(r"[A-Za-z]{3,}", v)) >= 1:
        return None
    out, pos = [], 0
    for m in VAL.finditer(v):
        if v[pos:m.start()].strip(" ,;"):
            return None
        out.append(m.group(0).strip()); pos = m.end()
    return out if not v[pos:].strip(" ,;") else None


def split_wide_columns(t):
    """One column that holds two real columns: most of its value cells carry exactly two values ('0 0', '2 3') and the
    row has one value cell fewer than the header says. The column is split in two; a cell with three values and an
    empty cell on its left spreads over left, itself and a new column. Header text with two '(N=' parts is cut."""
    rows, n = t["rows"], 0
    ncol = len(t["header"])
    c = 1
    while c < ncol:
        counts = [k for k in (len(value_tokens(r[c]) or []) for r in rows if c < len(r) and (r[c] or "").strip()) if k]
        two = sum(1 for k in counts if k == 2)
        if len(counts) >= 4 and two >= 0.5 * len(counts) and all(k in (1, 2, 3) for k in counts) \
                and sum(1 for k in counts if k == 1) <= 0.3 * len(counts):
            for r in rows:
                r.extend([""] * (ncol - len(r)))
                vt = value_tokens(r[c]) or []
                left = c - 1 >= 1 and not (r[c - 1] or "").strip()
                if len(vt) == 3 and left:
                    r[c - 1], r[c], new = vt[0], vt[1], vt[2]
                elif len(vt) == 2:
                    r[c], new = vt[0], vt[1]
                else:
                    new = ""
                r.insert(c + 1, new)
            h = t["header"][c] or ""
            parts = re.split(r"(?=\(N=)", h)
            parts = [p.strip() for p in parts if p.strip()]
            t["header"][c:c + 1] = parts[:2] if len(parts) == 2 else [h, h]
            ncol += 1
            n += 1
            c += 1
        c += 1
    return n


def spread_merged(t):
    """Two or three values in one cell with empty cells to the right: the columns were read as one. Put each value
    back into its own column (only when every column it moves into is empty)."""
    n = 0
    ncol = len(t["header"])
    for r in t["rows"]:
        if len(r) == ncol and ncol >= 3:                      # all values of the row, one per column: the cells that were read shifted are put in order
            vts = [value_tokens(c) if (c or "").strip() else [] for c in r[1:]]
            if all(v is not None for v in vts) and any(len(v) >= 2 for v in vts) and sum(len(v) for v in vts) == ncol - 1:
                flat = [x for v in vts for x in v]
                r[1:] = flat
                n += 1
                continue
        for c in range(len(r)):
            vt = value_tokens(r[c])
            if vt and len(vt) >= 2 and c + len(vt) - 1 < len(r) and all(not (r[c + j] or "").strip() for j in range(1, len(vt))) \
                    and c >= 1:
                for j, v in enumerate(vt):
                    r[c + j] = v
                n += 1
            elif vt and len(vt) >= 2 and c - len(vt) + 1 >= 1 and all(not (r[c - j] or "").strip() for j in range(1, len(vt))) \
                    and not (c + 1 < len(r) and not (r[c + 1] or "").strip()):
                for j, v in enumerate(vt):          # empty cells on the left, a filled cell on the right: spread to the left
                    r[c - len(vt) + 1 + j] = v
                n += 1
    return n


def quality(t):
    """Cells that may hold values of different columns; rows narrower or wider than the header."""
    rows = t["rows"]
    ncol = len(t["header"]) or max((len(r) for r in rows), default=0)
    ragged = sum(1 for r in rows if len(r) != ncol)
    sus = []
    for c in range(1, ncol):
        counts = [len(value_tokens((r[c] if c < len(r) else "")) or []) for r in rows]
        base = collections.Counter(x for x in counts if x).most_common(1)
        if base and base[0][0] == 1:
            sus += [(i, c, rows[i][c]) for i, k in enumerate(counts) if k >= 2]
    return dict(ragged_rows=ragged, suspect_merged_cells=sus[:20], n_suspect=len(sus))


# ---------------------------------------------------------------- split words (ligatures, kerning)
def repair_words(t, vocab):
    """A table reader can break or scramble one word of the text layer (ligature 'fl': 'Inful enza' for 'Influenza').
    A token, or two neighbouring tokens, that is not a page word but has exactly the letters of one page word
    (5+ letters, a single such word) is replaced by that page word."""
    words = vocab.get(t["page"])
    if not words:
        return 0
    key = lambda w: "".join(sorted(w))
    by_key = collections.defaultdict(set)
    for w in words:
        if len(w) >= 5 and w.isalpha():
            by_key[key(w)].add(w)
    n = 0

    def fix(cell):
        nonlocal n
        parts = (cell or "").split(" ")
        out, i = [], 0
        while i < len(parts):
            done = False
            for width in (2, 1):
                if i + width > len(parts):
                    continue
                piece = parts[i:i + width]
                cand = "".join(piece)
                if all(p not in words for p in piece) and len(cand) >= 5 and cand.isalpha():
                    hit = by_key.get(key(cand), ())
                    if len(hit) == 1 and cand not in words:
                        out.append(next(iter(hit))); i += width; n += 1; done = True
                        break
                    if cand in words and width == 2:
                        out.append(cand); i += width; n += 1; done = True
                        break
            if not done:
                out.append(parts[i]); i += 1
        return " ".join(out)
    for r in [t["header"]] + t["rows"]:
        for c in range(len(r)):
            r[c] = fix(r[c])
    return n


# ---------------------------------------------------------------- rows that went on at the next page but were read as text
def column_kinds(t):
    kinds = []
    for c in range(len(t["header"]) or max((len(r) for r in t["rows"]), default=0)):
        cells = [r[c] for r in t["rows"] if c < len(r) and (r[c] or "").strip()]
        num = sum(1 for v in cells if is_num(v) or value_tokens(v))
        kinds.append("num" if cells and num >= 0.6 * len(cells) else "text")
    return kinds


def parse_row(line, kinds):
    """'AST U/L 24 26 2' -> cells following the kinds of the table above (numbers from the right); None if it does not fit."""
    tk = line.split()
    merged = []
    for w in tk:
        if merged and w.startswith("(") and not merged[-1].endswith(")"):
            merged[-1] += " " + w
        else:
            merged.append(w)
    tk = merged
    n_text = kinds.count("text")
    cells = [None] * len(kinds)
    for c in range(len(kinds) - 1, -1, -1):
        if kinds[c] == "num":
            if not tk or not (is_num(tk[-1]) or value_tokens(tk[-1])):
                return None
            cells[c] = tk.pop()
    if len(tk) < n_text or not n_text:
        return None
    text_cols = [c for c, k in enumerate(kinds) if k == "text"]
    for j, c in enumerate(text_cols):
        if j == 0:
            take = len(tk) - (n_text - 1)
            cells[c] = " ".join(tk[:take]); tk = tk[take:]
        else:
            cells[c] = tk.pop(0)
    return cells


def cut_by_labels(para, t):
    """One paragraph that is really several rows of the table above ('ORG 134006 b (Paroxetine) N 143 144 136 LS Means
    (SE) -7.31 ...'): cut it before each first-column label that the table above uses at least twice. Text before the
    first label is a group row. Returns rows or None."""
    cnt = collections.Counter((r[0] or "").strip() for r in t["rows"] if (r[0] or "").strip())
    labels = sorted((l for l, k in cnt.items() if k >= 2 and len(l) <= 40), key=len, reverse=True)
    ncol = len(t["header"]) or max((len(r) for r in t["rows"]), default=0)
    if not labels or ncol < 3:
        return None
    pat = re.compile(r"(?<!\S)(" + "|".join(re.escape(l) for l in labels) + r")(?=\s|$)")
    ms = list(pat.finditer(para))
    if len(ms) < 2:
        return None
    rows = []
    if para[:ms[0].start()].strip():
        rows.append([para[:ms[0].start()].strip()] + [""] * (ncol - 1))
    for j, m in enumerate(ms):
        rest = para[m.end():(ms[j + 1].start() if j + 1 < len(ms) else len(para))].split()
        vals = []
        for w in rest:
            if vals and w.startswith("(") and not vals[-1].endswith(")"):
                vals[-1] += " " + w
            else:
                vals.append(w)
        if not vals or len(vals) > ncol - 1 or sum(bool(re.search(r"\d", v)) for v in vals) < 0.6 * len(vals):
            return None
        rows.append([m.group(1)] + [""] * (ncol - 1 - len(vals)) + vals)
    return rows


def absorb_leaked_rows(items, sizes):
    """After a table that reaches the foot of its page, the next page's text may start with the table's own rows
    (the table reader found no table there). Rows that fit the column kinds go back into a continuation piece."""
    out, n = [], 0
    for k, it in enumerate(items):
        out.append(it)
        if it["type"] != "table" or not it["rows"]:
            continue
        W, H = sizes.get(it["page"], (612, 792))
        if it["bbox"][3] < CONFIG["low_start"] * H:
            continue
        kinds = column_kinds(it)
        if "num" not in kinds or "text" not in kinds:
            continue
        for s in items[k + 1:k + 6]:
            if s["type"] != "section" or s["page"] > it["page"] + 1:
                break
            if s["page"] != it["page"] + 1:
                continue
            paras = (s.get("value") or "").split("\n\n")
            rows = []
            while paras and paras[0].strip():
                r = parse_row(paras[0].strip(), kinds)
                if r is None:
                    break
                rows.append(r); paras.pop(0)
            if not rows and paras and paras[0].strip():
                rows = cut_by_labels(paras[0], it)
                if rows:
                    paras.pop(0)
            if rows:
                s["value"] = "\n\n".join(paras)
                cont = dict(type="table", key="", page=s["page"], bbox=[0, 60, W, 60 + 14 * len(rows)], header=list(it["header"]),
                            rows=rows, notes=[], source="leaked-text")
                out.append(cont); n += len(rows)
            break
    return out, n


# ---------------------------------------------------------------- header over an empty column
def fold_empty_columns(t):
    """A header phrase that was cut in two ('Responders' | 'n (%)') leaves its second half over a column with no
    data. When that column is empty in every row and its header starts like a continuation (lower case, a bracket,
    'n (%)'), the text goes back to the header of the column on its left and the empty column is dropped."""
    n = 0
    c = len(t["header"]) - 1
    while c >= 1:
        h = (t["header"][c] or "").strip()
        if h and all(c >= len(r) or not (r[c] or "").strip() for r in t["rows"]) and t["rows"] \
                and re.match(r"^(n\s*\(%\)|\(|%|[a-z])", h) and (t["header"][c - 1] or "").strip():
            t["header"][c - 1] = (t["header"][c - 1].strip() + " " + h).strip()
            for r in [t["header"]] + t["rows"]:
                if c < len(r):
                    del r[c]
            n += 1
        c -= 1
    return n


# ---------------------------------------------------------------- nested tables
def split_nested(t):
    """A cell whose words are exactly the words of the rows printed right under it, in columns to its right, holds a
    small table: take those rows out of the grid ('nested'), clear the cell, drop columns that became empty."""
    rows = t["rows"]
    found, drop = [], set()
    for i, r in enumerate(rows):
        for c in range(1, len(r)):
            words = sorted(x.lower() for x in toks(r[c]))
            if len(words) < 3 or i in drop:
                continue
            sub = []
            for j in range(i + 1, min(i + 8, len(rows))):
                if any((v or "").strip() for v in rows[j][:c + 1]):
                    break
                sub.append(j)
                got = sorted(x.lower() for j2 in sub for v in rows[j2][c + 1:] for x in toks(v))
                if got == words:
                    cols = [cc for cc in range(c + 1, len(r)) if any((rows[j2][cc] or "").strip() for j2 in sub)]
                    lo, hi = min(cols), max(cols) + 1
                    found.append(dict(at=[i, c], header=rows[sub[0]][lo:hi], rows=[rows[j2][lo:hi] for j2 in sub[1:]]))
                    drop |= set(sub); r[c] = ""
                    break
    if not found:
        return 0
    t["nested"] = found
    t["rows"] = [r for i, r in enumerate(rows) if i not in drop]
    keep = [c for c in range(len(t["header"])) if (t["header"][c] or "").strip() or any(c < len(r) and (r[c] or "").strip() for r in t["rows"])]
    if len(keep) < len(t["header"]):
        t["header"] = [t["header"][c] for c in keep]
        t["rows"] = [[r[c] if c < len(r) else "" for c in keep] for r in t["rows"]]
    return len(found)


# ---------------------------------------------------------------- footnotes
def split_notes(lines):
    """Lines under a table -> [(marker, text)]; a line without marker goes on with the line before."""
    out = []
    for ln in lines:
        s = (ln or "").strip()
        if not s:
            continue
        m = FOOT.match(s)
        if m:
            mk = m.group(1).strip()
            mk = re.sub(r"[:.]$", "", mk).strip()
            out.append([mk, s])
        elif out:
            out[-1][1] += " " + s
        else:
            out.append(["", s])
    return out


def marker_regex(mk):
    mk = mk.translate(SUPER)
    if not mk or re.fullmatch(r"(notes?|source|sources|abbreviations?|key|legend|footnotes?)", mk, re.I):
        return None
    if mk[0] in "[(":
        return re.compile(re.escape(mk))
    if re.fullmatch(r"[*†‡§¶#]+", mk):
        return re.compile(r"(?<![*\w])" + re.escape(mk) + r"(?![*])")
    if re.fullmatch(r"\w\)?", mk):
        ch = mk[0]
        return re.compile(rf"(?:\({ch}\)|\b{ch}\)|\s{ch}$|\^{ch}\b)")
    return None


def link_footnotes(t):
    for f in t.get("footnotes", []):
        rx = marker_regex(f["marker"])
        f["cells"] = []
        if rx is None:
            continue
        for ri, r in enumerate([t["header"]] + t["rows"]):
            for ci, c in enumerate(r):
                if rx.search((c or "").translate(SUPER)):
                    f["cells"].append([ri - 1, ci])          # -1 is the header row
    return t


def add_footnotes(t, lines):
    have = {nz(f["text"]) for f in t.setdefault("footnotes", [])}
    for mk, tx in split_notes(lines):
        if nz(tx) not in have:
            t["footnotes"].append(dict(marker=mk, text=tx))
            have.add(nz(tx))


def foot_prefix(paras):
    """Number of leading paragraphs that are footnotes (a footnote may wrap onto lines that carry no marker)."""
    n = 0
    for i, p in enumerate(paras):
        p = p.strip()
        if not p:
            break
        if FOOT.match(p) and len(p) < CONFIG["footnote_max_len"]:
            n = i + 1
        elif n == i and n > 0 and len(p) < CONFIG["footnote_wrap_len"] and (p[0].islower() or paras[i - 1].strip()[-1:] not in ".:;)"):
            n = i + 1                                          # a wrapped footnote line
        else:
            break
    return n


def take_footnote_paragraphs(sec):
    """Leading paragraphs of a section value that are footnotes -> list (wrapped lines joined); the section keeps the rest."""
    paras = (sec.get("value") or "").split("\n\n")
    n = foot_prefix(paras)
    got = []
    for p in paras[:n]:
        p = p.strip()
        if FOOT.match(p):
            got.append(p)
        elif got:
            got[-1] += " " + p
    sec["value"] = "\n\n".join(paras[n:])
    return got


# ---------------------------------------------------------------- multipage
def merge_pages(items, sizes):
    out, stats = [], collections.Counter()
    last = None                                              # index in out of the open table chain
    for it in items:
        if it["type"] != "table":
            out.append(it)
            if it["type"] == "figure":
                last = None
            continue
        t = it
        t.setdefault("pages", [t["page"]])
        t["page_rows"] = [dict(page=t["page"], rows=([t["header"]] if t["header"] else []) + t["rows"])]
        P = out[last] if last is not None else None
        if not t["key"] and orphan_caption(out, t):
            stats["orphan_caption"] += 1
            P = None                                          # it has its own caption (printed at the foot of the page before)
        if P is not None and continues(P, t, out, last, sizes):
            join(P, t)
            stats["merged"] += 1
            continue
        out.append(t); last = len(out) - 1
    return out, stats


CAPSTART = re.compile(r"(?i)^(table|tab\.?|listing|appendix table)\s*[\dA-Z][\w.\-]*\s*[.:\u2013\u2014\-]?(\s|$)")


CAPMID = re.compile(r"\b(?:Table|Listing)\s+\d[\w.\-]*\s+(?=[A-Z])")


def orphan_caption(out, t):
    """A caption (with the header strip under it) that stayed at the foot of the previous page while the table
    itself starts on the next page: it goes to the table as its key."""
    if not out or out[-1]["type"] != "section" or out[-1]["page"] not in (t["page"] - 1, t["page"]):
        return False
    s = out[-1]
    if s.get("key") and not s.get("continued") and CAPSTART.match(s["key"].strip()) and s["page"] == t["page"] - 1:
        t["key"] = s["key"].strip()                           # the caption was taken for a heading; its lines under it belong to the table
        strip = [p.strip() for p in (s.get("value") or "").split("\n\n") if p.strip()]
        if strip and len(strip) <= 3:
            t["rows"] = [[p] + [""] * (len(t["header"]) - 1) for p in strip] + t["rows"]
            s["value"] = ""
            t["page_rows"] = [dict(page=t["page"], rows=([t["header"]] if t["header"] else []) + t["rows"])]
        s["key"] = ""
        return True
    m = CAPMID.search(s.get("key") or "")
    if m and m.start() > 0 and s["page"] == t["page"] and not s.get("continued"):
        t["key"] = s["key"][m.start():].strip()                # 'Population: All Subjects Table 14-1.03 Summary of ...': the heading holds the caption
        s["key"] = s["key"][:m.start()].strip()
        return True
    paras = [p for p in (s.get("value") or "").split("\n\n")]
    cap = max((i for i, p in enumerate(paras) if CAPSTART.match(p.strip())), default=None)
    if cap is None or len(paras) - cap > 6:
        return False
    th = {x.lower() for c in t["header"] for x in toks(c)}
    key = [paras[cap].strip()]
    j = cap + 1
    while j < len(paras):
        tk = {x.lower() for x in toks(paras[j])}
        if tk and th and len(tk & th) >= 0.5 * len(tk):
            break                                             # the header strip of the table
        key.append(paras[j].strip()); j += 1
    t["key"] = " ".join(key)
    s["value"] = "\n\n".join(paras[:cap])
    return True


SUBTITLE = re.compile(r"(?i)(population|analysis set|analysis population)\s*:\s*[^\n]{2,60}")


def only_notes(items):
    """The items between two table pieces may only be footnotes / empty remains."""
    for s in items:
        if s["type"] != "section":
            return False
        paras = [p.strip() for p in (s.get("value") or "").split("\n\n") if p.strip()]
        if not paras:
            continue                                          # a heading line with nothing under it (a running header left over)
        if s.get("key") and not s.get("continued"):
            return False
        paras = [p for p in paras if not SUBTITLE.fullmatch(p)]      # 'Population: Intent-to-Treat' printed under the page header (a scan has no bold: it is plain text)
        if not paras:
            continue
        if foot_prefix(paras) != len(paras) and not all(CONT.fullmatch(p) or len(p) < 4 for p in paras[foot_prefix(paras):]):
            return False
    return True


BULLETS = set("•·▪■□◦○●-–—*\uf0b7\uf0a7\uf020")


def list_like(header, rows, captioned=False):
    """A bullet list or an indented paragraph read as a 'table': in most rows the first cell is empty or a bullet
    glyph, the other cell is prose (5+ words), and there are no numbers. Used by doc_extract to keep such text as text."""
    allrows = [r for r in [header] + list(rows) if any((c or "").strip() for c in r)]
    if len(allrows) < 3:
        return False
    first_empty = sum(1 for r in allrows if not (r[0] or "").strip() or (r[0] or "").strip() in BULLETS)
    prose = sum(1 for r in allrows if any(len((c or "").split()) >= 5 for c in r[1:]))
    cells = [c for r in allrows for c in r[1:] if (c or "").strip()]
    nums = sum(1 for c in cells if value_tokens(c))
    if nums > 0.05 * max(1, len(cells)):
        return False
    if first_empty >= CONFIG["list_first_share"] * len(allrows) and prose >= CONFIG["list_prose_share"] * len(allrows):
        return True
    # no caption, no number at all, prose nearly everywhere and no header words: running text split in two pieces per line
    return (not captioned) and not any(re.search(r"[A-Za-z]", c or "") for c in header) and prose >= CONFIG["list_prose_share"] * len(allrows) \
        and all(len((r[0] or "").split()) <= 3 for r in allrows)


def drop_axis_tables(items):
    """Axis tick labels of a chart read as a table: no caption, almost only bare numbers (a few legend words), and a
    figure on the same page. The table is removed (the figure item keeps the chart)."""
    figs = {i["page"] for i in items if i["type"] == "figure"}
    out, n = [], 0
    for it in items:
        if it["type"] == "table" and not it["key"] and it["page"] in figs and len(it["pages"]) == 1:
            cells = [c.strip() for r in [it["header"]] + it["rows"] for c in r if (c or "").strip()]
            words = [c for c in cells if re.search(r"[A-Za-z]{2,}", c)]
            nums = [c for c in cells if all(re.fullmatch(r"[-\d.,%]+", w) for w in c.split())]
            if cells and len(nums) >= CONFIG["axis_num_share"] * len(cells) and len(words) <= CONFIG["axis_max_words"]:
                n += 1
                continue
        out.append(it)
    return out, n


def header_only(P):
    """The piece holds only header lines (the body starts on the next page)."""
    return bool(P["rows"]) and not any(is_num(c) for r in P["rows"] for c in r[1:]) and not any(is_num(c) for c in P["header"])


def continues(P, t, out, last, sizes):
    if t["page"] != P["pages"][-1] + 1:
        return False
    if not only_notes(out[last + 1:]):
        return False
    W, H = sizes.get(P["pages"][-1], (612, 792))
    W2, H2 = sizes.get(t["page"], (612, 792))
    if P["bbox"][3] < CONFIG["low_start"] * H or t["bbox"][1] > CONFIG["high_start"] * H2:
        return False
    kb, kp = base_caption(t["key"]), base_caption(P["key"])
    if t["key"] and kb != kp:
        return False                                          # a new caption is a new table
    th = {x.lower() for c in t["header"] for x in toks(c)}
    ph = head_tokens(P)
    sim = len(th & ph) / len(th) if th else 0.0
    nc, pc = len(t["header"]), len(P["header"])
    if not t["key"] and header_only(P) and any(c.strip() for c in t["header"]):
        return True                                           # header at the foot of the page, body on the next: the new page has the full header
    if abs(nc - pc) > (CONFIG["col_slack"] if sim >= CONFIG["header_sim"] or not th else 0):
        return False
    if t["key"]:                                              # same caption again (CDISC repeats it on every page)
        return sim >= CONFIG["header_sim"] or not th
    # no caption: the page goes on with the same columns (repeated header, or a header without words)
    return sim >= CONFIG["header_sim"] or not th or nc == pc


def join(P, t):
    stub = header_only(P) and not t["key"] and any(c.strip() for c in t["header"])
    P["pages"].append(t["page"])
    P["page_rows"] += t["page_rows"]
    if stub:
        P["header"], P["rows"] = list(t["header"]), []
    hdr_same = jaccard({x.lower() for c in P["header"] for x in toks(c)}, {x.lower() for c in t["header"] for x in toks(c)}) >= CONFIG["header_sim_dup"]
    rows = list(t["rows"])
    # the repeated header (and header continuation lines) at the top of the new page
    if t["header"] and not hdr_same and any(c.strip() for c in t["header"]) and (len(t["header"]) == len(P["header"])):
        th = {x.lower() for c in t["header"] for x in toks(c)}
        if any(is_num(c) for c in t["header"]) or len(th & {x.lower() for c in P["header"] for x in toks(c)}) < 0.3 * max(1, len(th)):
            rows.insert(0, t["header"])                       # not a repeated header: a data row
    hn = P.get("header_rows_n", header_rows_after(P))
    prev_hr = [rowkey(r) for r in P["rows"][:hn]]
    k = 0
    while k < len(rows) and k < len(prev_hr) and rowkey(rows[k]) == prev_hr[k]:
        k += 1
    dropped = k
    rows = rows[k:]
    # a row printed again at the top of the page after being the last row below the break
    if rows and P["rows"] and rowkey(rows[0]) == rowkey(P["rows"][-1]) and any(is_num(c) for c in rows[0]):
        rows = rows[1:]; dropped += 1
    rows = [r for r in rows if any((c or "").strip() for c in r)]
    n = len(P["header"])
    P["rows"] = P["rows"] + pad(rows, n)
    P["bbox"] = P["bbox"]
    P["bbox_last"] = t["bbox"]
    P["dedup_dropped"] = P.get("dedup_dropped", 0) + dropped
    for nt in t.get("notes", []):
        P.setdefault("notes", []).append(nt)


# ---------------------------------------------------------------- text lines that repeat table cells
def squeeze(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def drop_squeezed_copies(it, sec):
    """A paragraph that is a second copy of the table's text with the spaces lost ('White 2(100%) 2(100%)'): at least
    90% of its 5-character pieces are pieces of the table text. Returns how many paragraphs were removed."""
    have = squeeze(" ".join(c for r in [it["header"]] + it["rows"] for c in r))
    shingles = {have[i:i + 5] for i in range(len(have) - 4)}
    keep, n = [], 0
    for p in (sec.get("value") or "").split("\n\n"):
        q = squeeze(p)
        pieces = [q[i:i + 5] for i in range(len(q) - 4)]
        if len(q) >= 60 and pieces and sum(x in shingles for x in pieces) >= CONFIG["dup_text_share"] * len(pieces):
            n += 1
        else:
            keep.append(p)
    if n:
        sec["value"] = "\n\n".join(keep)
    return n


def drop_duplicate_text(items):
    n = 0
    for k, it in enumerate(items):
        if it["type"] != "table":
            continue
        have = collections.Counter(x.lower() for r in [it["header"]] + it["rows"] for c in r for x in toks(c))
        for s in items[k + 1:k + 3]:
            if s["type"] != "section" or s["page"] not in it["pages"]:
                continue
            paras, keep = (s.get("value") or "").split("\n\n"), []
            for p in paras:
                tk = [x.lower() for x in toks(p)]
                if len(tk) >= 4 and sum(min(1, have[x]) for x in tk) >= CONFIG["dup_text_share"] * len(tk) and sum(bool(re.search(r"\d", x)) for x in tk) >= CONFIG["dup_text_numeric"] * len(tk):
                    n += 1
                else:
                    keep.append(p)
            s["value"] = "\n\n".join(keep)
    return n


# ---------------------------------------------------------------- entry
def process(items, sizes=None, cfg=None, vocab=None):
    saved = dict(CONFIG)
    if cfg:
        CONFIG.update(cfg)
    try:
        return _process(items, sizes or {}, vocab or {})
    finally:
        CONFIG.clear(); CONFIG.update(saved)


def _process(items, sizes, vocab):
    repaired = sum(repair_words(it, vocab) for it in items if it["type"] == "table") if vocab else 0
    items, leaked = absorb_leaked_rows(items, sizes)
    items, st = merge_pages(items, sizes)
    items, axis = drop_axis_tables(items)
    if axis:
        st["axis_dropped"] = axis
    if leaked:
        st["leaked_rows"] = leaked
    if repaired:
        st["words_repaired"] = repaired
    out = []
    k = 0
    for i, it in enumerate(items):
        if it["type"] == "table":
            if fold_empty_columns(it):
                st["header_folded"] += 1
            if split_nested(it):
                st["nested"] += 1
            it["header_rows_n"] = header_rows_after(it)
            it["columns"] = column_names(it)
            for lst in (it.pop("notes", []),):
                tmp = dict(value=" ".join(lst))                      # lines inside the table box that are a second copy of the table text are not notes
                if lst and drop_squeezed_copies(it, tmp):
                    st["dup_text"] += 1
                    lst = []
                add_footnotes(it, lst)
            # footnotes printed right under the table (own section paragraphs)
            for s in items[i + 1:i + 2 + 4 * len(it["pages"])]:
                if s["type"] != "section" or s["page"] not in it["pages"] or s.get("key") and not s.get("continued") and (s.get("value") or "").strip():
                    break
                st["dup_text"] += drop_squeezed_copies(it, s)
                got = take_footnote_paragraphs(s)
                if got:
                    add_footnotes(it, got); st["footnote_paras"] += len(got)
                if (s.get("value") or "").strip():
                    break
            link_footnotes(it)
            it["group_rows"] = group_rows(it)
            cuts = subtables(it)
            if cuts:
                it["subtables"] = [dict(header=it["rows"][c], rows=it["rows"][c + 1:(cuts[j + 1] if j + 1 < len(cuts) else len(it["rows"]))], at=c)
                                   for j, c in enumerate(cuts)]
            st["columns_split"] += split_wide_columns(it)
            it["merged_cells_split"] = spread_merged(it)
            it["quality"] = quality(it)
            st["tables"] += 1
            st["footnotes"] += len(it["footnotes"])
        out.append(it)
    out = [s for s in out if not (s["type"] == "section" and not (s.get("value") or "").strip() and not s.get("key"))]
    st["dup_text"] += drop_duplicate_text(out)
    return out, dict(st)


def selftest():
    def tab(page, key, header, rows, y0=100, y1=700):
        return dict(type="table", key=key, page=page, bbox=[0, y0, 612, y1], header=header, rows=rows, notes=[], source="model")
    sec = lambda page, value, key="", cont=True: dict(type="section", key=key, page=page, value=value, continued=cont)
    items = [tab(1, "Table 1. Demo", ["", "A (N=3)", "B (N=4)", "p-value [1]"], [["Age", "1", "2", "0.5"], ["Sex", "3", "4", "0.6"]]),
             sec(1, "[1] Wilcoxon test\n\nover two lines."),
             tab(2, "", ["", "A (N=3)", "B (N=4)", "p-value [1]"], [["Weight", "5", "6", "0.7"]], y0=60, y1=200),
             sec(2, "Plain text after the table.", key="2. Next", cont=False)]
    out, st = process(items, {1: (612, 792), 2: (612, 792)})
    tabs = [i for i in out if i["type"] == "table"]
    assert len(tabs) == 1 and tabs[0]["pages"] == [1, 2], tabs
    assert [r[0] for r in tabs[0]["rows"]] == ["Age", "Sex", "Weight"], tabs[0]["rows"]
    assert tabs[0]["footnotes"] and tabs[0]["footnotes"][0]["marker"] == "[1]" and tabs[0]["footnotes"][0]["cells"] == [[-1, 3]], tabs[0]["footnotes"]
    assert "over two lines" in tabs[0]["footnotes"][0]["text"], tabs[0]["footnotes"]
    assert len(tabs[0]["page_rows"]) == 2
    t2 = tab(1, "T", ["", "a", "b"], [["x", "1 (2%) 3", ""], ["y", "4", "5"]])
    r2, _ = process([t2], {1: (612, 792)})
    assert r2[0]["rows"][0][1:] == ["1 (2%)", "3"], r2[0]["rows"]
    # rows of the table printed as text at the top of the next page are taken back
    t3 = tab(1, "Table 3. Labs", ["Parameter", "Unit", "Base"], [["ALT", "U/L", "27"], ["AST", "U/L", "24"]], y0=500, y1=760)
    r3, s3 = process([t3, sec(2, "Sodium mmol/L 140\n\nSource: lab.", key="2. Results", cont=True)], {1: (612, 792), 2: (612, 792)})
    tt = [i for i in r3 if i["type"] == "table"][0]
    assert [r[0] for r in tt["rows"]] == ["ALT", "AST", "Sodium"] and tt["pages"] == [1, 2], tt["rows"]
    # a table inside a cell comes out of the grid
    t4 = tab(1, "Table 5", ["Group", "Visits", "", ""], [["Drug", "Visit Day V1 1", "", ""], ["", "", "Visit", "Day"], ["", "", "V1", "1"], ["Other", "V1, V2", "", ""]])
    r4, s4 = process([t4], {1: (612, 792)})
    assert r4[0]["rows"] == [["Drug", ""], ["Other", "V1, V2"]] and r4[0]["nested"][0]["rows"] == [["V1", "1"]], r4[0]
    # a word the reader scrambled is put back from the page text
    t5 = tab(1, "T", ["a", "b"], [["Inful enza", "1"]])
    r5, s5 = process([t5], {1: (612, 792)}, vocab={1: {"Influenza", "1", "a", "b"}})
    assert r5[0]["rows"][0][0] == "Influenza", r5[0]["rows"]
    t6 = tab(1, "T", ["Arm", "N", "Responders", "n (%)"], [["P", "80", "18 (22.5)", ""], ["D", "79", "31 (39.2)", ""]])
    r6, _ = process([t6], {1: (612, 792)})
    assert r6[0]["header"] == ["Arm", "N", "Responders n (%)"] and r6[0]["rows"][0] == ["P", "80", "18 (22.5)"], r6[0]
    rowsA = [["ORG 1", "", "", ""], ["N", "1", "2", "3"], ["LS Means (SE)", "-7.3", "-7.1", "-8.9"], ["p-values", "", "", "P=0.1"],
             ["ORG 2", "", "", ""], ["N", "4", "5", "6"], ["LS Means (SE)", "-1.0", "-2.0", "-3.0"], ["p-values", "", "", "P=0.2"]]
    t7 = tab(1, "Table 9", ["Study", "A", "B", "C"], rowsA, y0=500, y1=760)
    r7, s7 = process([t7, sec(2, "ORG 3 N 7 8 9 LS Means (SE) -1.5 -2.5 (0.7) -3.5 p-values P=0.3\n\nSource: x.", key="2. R", cont=True)], {1: (612, 792), 2: (612, 792)})
    tt7 = [i for i in r7 if i["type"] == "table"][0]
    assert tt7["rows"][-3][0] == "N" and tt7["rows"][-1][-1] == "P=0.3" and tt7["pages"] == [1, 2], tt7["rows"][-4:]
    ax = tab(1, "", ["80 80", ""], [["70 70", ""], ["60 60", ""], ["", "ACT"]])
    fg = dict(type="figure", key="Figure 1", page=1, bbox=[0, 0, 1, 1])
    r8, s8 = process([ax, fg], {1: (612, 792)})
    assert not [i for i in r8 if i["type"] == "table"] and s8["axis_dropped"] == 1, r8
    assert list_like(["•", "Proportion of days at the dose when no relief was used"], [["•", "Mean morning PEF over the last 7 days of dosing"], ["•", "Mean evening PEF over the last 7 days of dosing"]])
    assert not list_like(["Parameter", "Description"], [["Age", "Age in years at screening visit of the subject"], ["Sex", "Sex of the subject as recorded in the form"]])
    t9 = tab(1, "", ["a", "b"], [["x", "1"], ["y", "2"]])
    r9, s9 = process([sec(1, "", key="Population: All Subjects Table 14-1.03 Summary of Subjects By Site", cont=False), t9], {1: (612, 792)})
    assert [i for i in r9 if i["type"] == "table"][0]["key"] == "Table 14-1.03 Summary of Subjects By Site", r9
    t10 = tab(1, "T", ["R", "a", "b", "c"], [["x", "1", "2", "3"], ["White", "", "2 (100%)", "2 (100%) 3 (100%)"]])
    r10, _ = process([t10], {1: (612, 792)})
    assert r10[0]["rows"][1] == ["White", "2 (100%)", "2 (100%)", "3 (100%)"], r10[0]["rows"]
    print("table_post selftest ok", st)


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
