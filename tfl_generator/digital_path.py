"""Digital (text-layer) path: PDF -> {caption: markdown}.  CPU only.

Pipeline: PyMuPDF spans -> per-span role classifier -> table reconstruction (rules + whitespace columns)
-> multipage stitching.  Run `python digital_path.py train --data ../tfl_data` then
`python digital_path.py eval --data ../tfl_data`.
"""
import argparse, glob, json, os, pickle, re, statistics as st
from collections import Counter, defaultdict

import numpy as np
import pymupdf as fitz

ROLES = ["other", "header", "footer", "watermark", "signature", "caption", "table", "footnote"]
NB = " "
CONT_RE = re.compile(r"\s*[\(\[]\s*(continued|cont\.?|cont['’]d|contd\.?)\s*[\)\]]\s*$|\s*[-–—]\s*continued\s*$|\s*,\s*continued\s*$", re.I)


# ----------------------------------------------------------------------------- extraction
def extract_page(page):
    """Spans from rawdict without synthetic spaces; a span is split wherever the next glyph starts after a
    positional jump (> 0.12 em), which separates adjacent table cells that PyMuPDF would otherwise glue."""
    items = []
    flags = fitz.TEXT_INHIBIT_SPACES | fitz.TEXT_PRESERVE_WHITESPACE
    for b in page.get_text("rawdict", flags=flags)["blocks"]:
        for l in b.get("lines", []):
            rot = int(abs(l["dir"][1]) > 0.01 or l["dir"][0] < 0.99)
            for s in l["spans"]:
                chars, size = s["chars"], s["size"]
                groups, cur = [], []
                for c in chars:
                    if cur and c["bbox"][0] - cur[-1]["bbox"][2] > 0.12 * size and not rot:
                        groups.append(cur); cur = []
                    cur.append(c)
                if cur:
                    groups.append(cur)
                if not rot:  # fixed-width (SAS) output separates cells with runs of spaces
                    split = []
                    for g in groups:
                        part = []
                        for i, c in enumerate(g):
                            if c["c"].isspace() and (g[i - 1]["c"].isspace() if i else False):
                                continue
                            if part and not c["c"].isspace() and i >= 2 and g[i - 1]["c"].isspace() and g[i - 2]["c"].isspace():
                                split.append(part); part = []
                            part.append(c)
                        split.append(part)
                    # trailing padding must not widen the cell
                    groups = []
                    for g in split:
                        while g and g[-1]["c"].isspace():
                            g = g[:-1]
                        while len(g) > 1 and g[0]["c"].isspace() and g[1]["c"].isspace():
                            g = g[1:]
                        groups.append(g)
                for g in groups:
                    t = "".join(c["c"] for c in g)
                    if not t.strip():
                        continue
                    x0 = min(c["bbox"][0] for c in g); x1 = max(c["bbox"][2] for c in g)
                    y0 = min(c["bbox"][1] for c in g); y1 = max(c["bbox"][3] for c in g)
                    items.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, text=t, size=size,
                                      bold=int("bold" in s["font"].lower() or bool(s["flags"] & 16)),
                                      color=s["color"], rot=rot))
    rules = []
    for d in page.get_drawings():
        r = d["rect"]
        if r.height < 1.5 and r.width > 20:
            rules.append((r.x0, (r.y0 + r.y1) / 2, r.x1))
    return items, rules


def norm_text(t):
    return re.sub(r"\d+", "#", t.strip().lower())


def doc_features(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []
    for p in doc:
        if p.rotation:  # work in the coordinates the reader sees, not the stored unrotated ones
            p.remove_rotation()
        items, rules = extract_page(p)
        pages.append(dict(items=items, rules=rules, W=p.rect.width, H=p.rect.height))
    # repetition statistics across pages
    cnt, cnt_pos = Counter(), Counter()
    for pg in pages:
        seen = set()
        for it in pg["items"]:
            k = norm_text(it["text"]); kp = (k, round(it["y0"] / 3), round(it["x0"] / 3))
            if (k, 0) not in seen:
                cnt[k] += 1; seen.add((k, 0))
            if (kp, 1) not in seen:
                cnt_pos[kp] += 1; seen.add((kp, 1))
    n = max(len(pages), 1)
    for pg in pages:
        W, H = pg["W"], pg["H"]
        sizes = [i["size"] for i in pg["items"]] or [8]
        med = st.median(sizes)
        ys = sorted({round(i["y0"], 1) for i in pg["items"]})
        for it in pg["items"]:
            line = [j for j in pg["items"] if abs(j["y0"] - it["y0"]) < 0.4 * it["size"]]
            above = [y for y in ys if y < it["y0"] - 0.4 * it["size"]]
            below = [y for y in ys if y > it["y0"] + 0.4 * it["size"]]
            gp = (it["y0"] - above[-1]) / it["size"] if above else 20
            gn = (below[0] - it["y0"]) / it["size"] if below else 20
            rabove = [abs(it["y0"] - r[1]) for r in pg["rules"] if r[1] <= it["y0"]]
            rbelow = [abs(r[1] - it["y1"]) for r in pg["rules"] if r[1] >= it["y1"]]
            t = it["text"].strip()
            k = norm_text(t)
            it["f"] = [
                it["x0"] / W, it["x1"] / W, it["y0"] / H, it["y1"] / H, (it["x1"] - it["x0"]) / W,
                it["size"], it["size"] / med, it["bold"], it["rot"], (it["color"] >> 16 & 255) / 255,
                len(t), sum(c.isdigit() for c in t) / max(len(t), 1), sum(c.isupper() for c in t) / max(len(t), 1),
                abs((it["x0"] + it["x1"]) / 2 - W / 2) / W,
                len(line), min(gp, 20), min(gn, 20),
                min(rabove) / H if rabove else 1, min(rbelow) / H if rbelow else 1,
                cnt[k] / n, cnt_pos[(k, round(it["y0"] / 3), round(it["x0"] / 3))] / n, n,
                int(bool(re.match(r"(table|listing|figure)\b", t, re.I))),
                int(bool(re.search(r"page\s+\d+", t, re.I))), int(bool(re.search(r"\bof\s+\d+\b", t))),
                int(bool(re.match(r"(note|source|abbrev|\[?\d+\]|[a-z]\)|\*|†|‡|§)", t, re.I))),
                int("\\" in t or "/" in t and ".sas" in t.lower() or ".sas" in t.lower()),
                int(bool(re.search(r"run|program|database|protocol|confidential|draft|signature|date:", t, re.I))),
                int(bool(re.search(r"\(\s*N\s*=", t))), len(re.findall(r"\s{2,}", it["text"])),
                int(it["text"].startswith(" ")),
            ]
    return pages


# ----------------------------------------------------------------------------- labels
def label_items(pages, layout):
    for pg, lp in zip(pages, layout["pages"]):
        for it in pg["items"]:
            cx, cy = (it["x0"] + it["x1"]) / 2, (it["y0"] + it["y1"]) / 2
            best, barea = "other", 1e18
            for e in lp["elements"]:
                x0, y0, x1, y1 = e["bbox"]
                if x0 - 2 <= cx <= x1 + 2 and y0 - 2 <= cy <= y1 + 2:
                    a = (x1 - x0) * (y1 - y0)
                    if e["role"] == "watermark":
                        if it["size"] < 20:
                            continue
                        a = -1
                    if a < barea:
                        best, barea = e["role"], a
            it["y"] = ROLES.index(best)


def build_xy(data, ids):
    X, y, grp = [], [], []
    for i in ids:
        try:
            pages = doc_features(f"{data}/pdfs/{i}.pdf")
            layout = json.load(open(f"{data}/layout/{i}.json"))
        except Exception as ex:
            print("skip", i, ex); continue
        label_items(pages, layout)
        for pg in pages:
            for it in pg["items"]:
                X.append(it["f"]); y.append(it["y"]); grp.append(i)
    return np.array(X, float), np.array(y), grp


def doc_ids(data):
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{data}/pdfs/*.pdf"))


def train(data, model_path, n_test=100):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import classification_report
    ids = doc_ids(data)
    tr, te = ids[:-n_test], ids[-n_test:]
    X, y, _ = build_xy(data, tr)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(X, y)
    Xt, yt, _ = build_xy(data, te)
    print(classification_report(yt, clf.predict(Xt), labels=range(len(ROLES)), target_names=ROLES, zero_division=0))
    pickle.dump(clf, open(model_path, "wb"))


# ----------------------------------------------------------------------------- table reconstruction
def cluster_lines(items, tol_f=0.45):
    items = sorted(items, key=lambda i: (i["y0"], i["x0"]))
    lines = []
    for it in items:
        if lines and abs(it["y0"] - lines[-1]["y"]) < tol_f * it["size"]:
            lines[-1]["items"].append(it)
        else:
            lines.append(dict(y=it["y0"], items=[it]))
    for l in lines:
        l["items"].sort(key=lambda i: i["x0"])
        l["bold"] = all(i["bold"] for i in l["items"])
        l["y1"] = max(i["y1"] for i in l["items"])
    return lines


def find_columns(body_items, gap):
    """Column x-ranges from the union of item intervals; split at whitespace gaps >= gap."""
    iv = sorted((i["x0"], i["x1"]) for i in body_items)
    cols = []
    for a, b in iv:
        if cols and a - cols[-1][1] < gap:
            cols[-1][1] = max(cols[-1][1], b)
        else:
            cols.append([a, b])
    return cols


def col_of(it, cols):
    """Pick the column an item belongs to: candidates are columns that contain the item's centre or share its
    left edge (left-aligned text wider than the body); among candidates the largest overlap wins."""
    cx = (it["x0"] + it["x1"]) / 2
    ov = [max(0.0, min(it["x1"], c[1] + 1) - max(it["x0"], c[0] - 1)) for c in cols]
    cand = [k for k, c in enumerate(cols) if c[0] - 1 <= cx <= c[1] + 1 or abs(c[0] - it["x0"]) <= 2.0]
    if cand:
        left = [k for k in cand if abs(cols[k][0] - it["x0"]) <= 2.0]
        pool = left or cand
        return max(pool, key=lambda k: ov[k])
    if max(ov) > 0:
        return int(np.argmax(ov))
    return min(range(len(cols)), key=lambda k: min(abs(cx - cols[k][0]), abs(cx - cols[k][1])))


def esc(t):
    return t.replace("|", "\\|")


def reconstruct_table(items, rules, fixed_cols=None, listing=False):
    """items: table-role spans of one page. Returns dict(header=[str], aligns=[str], rows=[[str]], ncols)."""
    if not items:
        return None
    size = st.median(i["size"] for i in items)
    lines = cluster_lines(items)
    xmin, xmax = min(i["x0"] for i in items), max(i["x1"] for i in items)
    ymin = lines[0]["y"]
    pitch = size * 1.25

    # ---- header extent: leading all-bold lines; stop at first line containing non-bold text
    h_end = 0
    while h_end < len(lines) and lines[h_end]["bold"]:
        h_end += 1
    # a full-width rule below the first line (not the top rule) marks the header bottom
    full = sorted(r[1] for r in rules if r[0] <= xmin + 3 * size and r[2] >= xmax - 3 * size and ymin - 1 < r[1] < lines[-1]["y1"] + 1)
    full = [y for y in full if y > lines[0]["y"] + 1]
    if full and h_end:
        hb = full[0]
        h_end = min(h_end, sum(1 for l in lines if l["y1"] <= hb + 1)) or h_end
    elif h_end:
        # no rule: the header ends at the first clearly larger vertical gap (bigger than any gap inside the header)
        prev_max = 0.0
        for k in range(1, h_end):
            g = lines[k]["y"] - lines[k - 1]["y"]
            if g >= 2.2 * size or (prev_max > 0 and g >= 1.75 * size and g > 1.6 * prev_max):
                h_end = k
                break
            prev_max = max(prev_max, g)
    header_lines = lines[:h_end]
    body_lines = lines[h_end:]
    body_items = [i for l in body_lines for i in l["items"]]
    if not body_items:
        body_items = [i for l in header_lines for i in l["items"]]
    cols = find_columns(body_items, gap=size * 0.25)
    leaf_idx, grp_lines, leaf_lines = 0, [], list(header_lines)
    if header_lines:
        counts = [len(l["items"]) for l in header_lines]
        leaf_idx = max(range(len(header_lines)), key=lambda k: (counts[k], -k)) if max(counts) > 1 else 0
        grp_lines = [l for k, l in enumerate(header_lines) if k < leaf_idx and counts[k] < counts[leaf_idx]]
        leaf_lines = [l for l in header_lines if l not in grp_lines]
        # columns with no body text on this page (e.g. blank continuation columns) come from the header
        for l in leaf_lines:
            for it in l["items"]:
                cx = (it["x0"] + it["x1"]) / 2
                if not any(c[0] - 1 <= cx <= c[1] + 1 or (it["x0"] < c[1] and it["x1"] > c[0]) for c in cols):
                    cols.append([it["x0"], it["x1"]])
        cols.sort()
    ncols = len(cols)

    # ---- header names
    hnames = [""] * ncols
    if header_lines:
        for l in leaf_lines:
            for it in l["items"]:
                c = col_of(it, cols)
                hnames[c] = (hnames[c] + " " + it["text"].strip()).strip()
        if grp_lines:
            # stack group lines whose items share centres into one level; assign by underline rules or nearest centre
            levels = []
            for l in grp_lines:
                for it in l["items"]:
                    cxm = (it["x0"] + it["x1"]) / 2
                    for lv in levels:
                        if abs(lv["c"] - cxm) < size * 3 and abs(lv["y"] - it["y0"]) < pitch * 2.2:
                            lv["t"] += " " + it["text"].strip(); lv["y"] = it["y0"]; lv["x0"] = min(lv["x0"], it["x0"]); lv["x1"] = max(lv["x1"], it["x1"])
                            break
                    else:
                        levels.append(dict(c=cxm, y=it["y0"], t=it["text"].strip(), x0=it["x0"], x1=it["x1"]))
            gy = grp_lines[-1]["y1"]
            ul = [r for r in rules if gy - 1 <= r[1] <= gy + size * 2 and r[2] - r[0] < (xmax - xmin) * 0.95]
            prefix = [""] * ncols
            for lv in sorted(levels, key=lambda v: v["c"]):
                covered = []
                hit = [r for r in ul if r[0] - 2 <= lv["c"] <= r[2] + 2]
                if hit:
                    r = hit[0]
                    covered = [k for k in range(ncols) if r[0] - 2 <= (cols[k][0] + cols[k][1]) / 2 <= r[2] + 2]
                else:
                    cs = sorted(v["c"] for v in levels)
                    if len(cs) > 1:
                        half = st.median(np.diff(cs)) / 2
                        covered = [k for k in range(1, ncols) if abs((cols[k][0] + cols[k][1]) / 2 - lv["c"]) <= half + 1]
                    else:
                        # lone spanning header: the longest run of columns (excluding column 0) centred under it
                        tol = 0.04 * (xmax - xmin)
                        best = None
                        for a_ in range(1, ncols):
                            for b_ in range(a_, ncols):
                                mid = (cols[a_][0] + cols[b_][1]) / 2
                                if abs(mid - lv["c"]) <= tol and (best is None or b_ - a_ > best[1] - best[0]):
                                    best = (a_, b_)
                        covered = list(range(best[0], best[1] + 1)) if best else []
                for k in covered:
                    prefix[k] = (prefix[k] + " " + lv["t"]).strip() if prefix[k] else lv["t"]
            hnames = [f"{p} / {n}" if p and n else (p or n) for p, n in zip(prefix, hnames)]

    if listing and header_lines:  # stacked headers: give each column the nearest label on every header line
        parts = [[] for _ in range(ncols)]
        for l in header_lines:
            for c, (a, b) in enumerate(cols):
                near = min(l["items"], key=lambda i: abs((i["x0"] + i["x1"]) / 2 - (a + b) / 2))
                if col_of(near, cols) == c or (c and abs((near["x0"] + near["x1"]) / 2 - (a + b) / 2) <= 5 * size):
                    parts[c].append(near["text"].strip())
        hnames = [" ".join(p) for p in parts]

    # ---- body rows (merge wrapped lines into previous row)
    rows, row_y, row_lines = [], [], []
    base_pitch = None
    for l in body_lines:
        cells = [""] * ncols
        for it in l["items"]:
            c = col_of(it, cols)
            cells[c] = (cells[c] + " " + it["text"].strip()).strip()
        wrapped = rows and l["y"] - row_lines[-1]["y"] < size * 1.45 and any(cells)
        if listing:  # one row per line; only an outdented, label-only line continues the row above
            wrapped = bool(wrapped and not any(cells[1:]) and l["items"][0]["x0"] < row_lines[-1]["items"][0]["x0"] - 1)
        if wrapped:
            # wrapped continuation of the previous physical line
            for c in range(ncols):
                if cells[c]:
                    rows[-1][c] = (rows[-1][c] + " " + cells[c]).strip()
            row_lines.append(l)
            continue
        rows.append(cells); row_lines.append(l); row_y.append(l["y"])

    # ---- indentation of the first column: keep raw offsets, levels are resolved per document
    hdr0 = [i["x0"] for l in header_lines for i in l["items"] if col_of(i, cols) == 0]
    base = min(hdr0) if hdr0 and not listing else min([i["x0"] for l in body_lines for i in l["items"] if col_of(i, cols) == 0] or [xmin])
    ln_index = {id(l): k for k, l in enumerate(body_lines)}
    row_off = []
    for r_i in range(len(rows)):
        fl = row_lines_first(row_lines, row_y, r_i, rows)
        c0 = [i["x0"] for i in fl["items"] if col_of(i, cols) == 0]
        row_off.append(c0[0] - base if c0 else 0.0)

    # ---- alignments (ties between left/centre are broken with the header text)
    hdr_leaf = {}
    for l in header_lines:
        for i in l["items"]:
            hdr_leaf.setdefault(col_of(i, cols), i)
    aligns, evid = [], []
    for c in range(ncols):
        its = [i for l in body_lines for i in l["items"] if col_of(i, cols) == c]
        evid.append(len(its))
        if len(its) < 2:
            aligns.append("left" if c == 0 else "center"); continue
        s0 = np.std([i["x0"] for i in its]); s1 = np.std([i["x1"] for i in its]); sc = np.std([(i["x0"] + i["x1"]) / 2 for i in its])
        m = min(s0, s1, sc)
        if s0 <= m + 0.6 and sc <= m + 0.6:           # ambiguous: all cells (nearly) equally wide
            h = hdr_leaf.get(c)
            if h is not None and c > 0:
                bx0 = np.mean([i["x0"] for i in its]); bxc = np.mean([(i["x0"] + i["x1"]) / 2 for i in its])
                aligns.append("left" if abs(h["x0"] - bx0) <= abs((h["x0"] + h["x1"]) / 2 - bxc) + 0.3 else "center")
            else:
                aligns.append("left" if c == 0 else "center")
        else:
            aligns.append("left" if s0 <= m + 0.6 else ("right" if s1 <= m + 0.1 and s1 < sc else "center"))
    return dict(header=hnames, aligns=aligns, evid=evid, rows=rows, ncols=ncols, row_off=row_off, size=size)


def apply_indent(pages_tables):
    """Resolve hierarchy levels with one indent unit per document (smallest positive offset step)."""
    offs = sorted({round(o, 1) for t in pages_tables if t for o in t["row_off"]})
    pos = [o for o in offs if o > 0.5]
    steps = [b - a for a, b in zip([0.0] + pos, pos) if b - a > 0.5]
    unit = min(steps) if steps else 1.0
    if pos and unit > 0:   # a smallest step that is a multiple of a smaller true unit is unlikely; accept
        pass
    for t in pages_tables:
        if not t:
            continue
        for r, o in zip(t["rows"], t["row_off"]):
            if r and r[0]:
                r[0] = NB * 2 * int(round(o / unit)) + r[0]


def row_lines_first(row_lines, row_y, r_i, rows):
    # the first physical line of row r_i: the line whose y equals row_y[r_i]
    y = row_y[r_i]
    for l in row_lines:
        if l["y"] == y:
            return l
    return row_lines[0]


def table_to_md(t, with_header=True):
    sep = {"left": ":---", "center": ":---:", "right": "---:"}
    out = []
    if with_header:
        out.append("| " + " | ".join(esc(h) for h in t["header"]) + " |")
        out.append("| " + " | ".join(sep[a] for a in t["aligns"]) + " |")
    for r in t["rows"]:
        out.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------- page + document
MARKER_RE = re.compile(r"^\s*(note|source|abbrev|\[?\d+\]|\(?[a-z]\)|[*†‡§]|[a-z]\s*[:=])", re.I)


def join_footnotes(lines, rmax, size):
    """lines: [(text, x1)] top->bottom. A line that runs to the right margin and is followed by a line that
    does not start with a footnote marker is a wrapped footnote -> merge."""
    out = []
    for text, x1, x0 in lines:
        if out and out[-1][1] >= rmax - 5 * size and not out[-1][0].rstrip().endswith((".", "!", "?")) and not MARKER_RE.match(text) and abs(x0 - out[-1][2]) < 2:
            out[-1] = (out[-1][0] + " " + text.strip(), x1, out[-1][2])
        else:
            out.append((text, x1, x0))
    return [t for t, _, _ in out]


def listing_roles(items, W):
    """Fallback for SAS-style pages the classifier cannot read: use the usual TFL line conventions."""
    lines = cluster_lines(items)
    text = [" ".join(i["text"].strip() for i in l["items"]) for l in lines]
    start = next((k for k, t in enumerate(text) if re.match(r"(table|listing)\s+\d", t, re.I)), None)
    if start is None:
        return None
    end = start + 1
    while end < len(lines) and len(lines[end]["items"]) == 1:
        it = lines[end]["items"][0]
        if abs((it["x0"] + it["x1"]) / 2 - W / 2) > 0.03 * W:
            break
        end += 1
    left = min(i["x0"] for i in items) + 0.03 * W      # a footnote starts at the margin; "[1]" can also sit in a heading
    note = next((k for k in range(end, len(lines)) if min(i["x0"] for i in lines[k]["items"]) <= left
                 and re.match(r"(note|source:|abbreviation|\[\d+\])", text[k], re.I)), len(lines))
    by = defaultdict(list)
    for k, l in enumerate(lines):
        role = "header" if k < start else "caption" if k < end else "table" if k < note else "footnote"
        if re.match(r"source:", text[k], re.I):
            role = "footer"
        by[role] += l["items"]
    return by


def parse_pages(pdf_path, clf):
    pages = doc_features(pdf_path)
    out = []
    preds = []
    for pg in pages:
        preds.append(clf.predict(np.array([i["f"] for i in pg["items"]], float)) if pg["items"] else [])
    rmax = max([it["x1"] for pg, pr in zip(pages, preds) for it, p in zip(pg["items"], pr) if ROLES[p] == "footnote"] or [0])
    for pg, pred in zip(pages, preds):
        by = defaultdict(list)
        for it, p in zip(pg["items"], pred):
            by[ROLES[p]].append(it)
        listing = None if by["caption"] else listing_roles(pg["items"], pg["W"])
        by = listing or by
        cap_lines = cluster_lines(by["caption"]) if by["caption"] else []
        cap = " ".join(" ".join(i["text"].strip() for i in l["items"]) for l in cap_lines)
        cont = bool(CONT_RE.search(cap))
        cap = CONT_RE.sub("", cap).strip()
        cap = re.sub(r"\s+", " ", cap)
        tbl = reconstruct_table(by["table"], pg["rules"], listing=bool(listing))
        fl = [(" ".join(i["text"].strip() for i in l["items"]), l["items"][-1]["x1"], l["items"][0]["x0"]) for l in cluster_lines(by["footnote"])] if by["footnote"] else []
        fn = join_footnotes(fl, rmax, by["footnote"][0]["size"]) if fl else []
        out.append(dict(caption=cap, continued=cont, table=tbl, footnotes=fn))
    apply_indent([p["table"] for p in out])
    return out


def stitch(pages):
    docs, cur = {}, None
    for p in pages:
        if p["table"] is None and not p["caption"]:
            continue
        key = p["caption"]
        if cur is None or key != cur["key"]:
            cur = dict(key=key, header=p["table"]["header"] if p["table"] else [], aligns=list(p["table"]["aligns"]) if p["table"] else [],
                       evid=list(p["table"]["evid"]) if p["table"] else [], rows=[], fn=[])
            docs.setdefault(key, cur) if key not in docs else docs.__setitem__(key + " ", cur)
        if p["table"]:
            t = p["table"]
            if t["ncols"] == len(cur["header"]):
                for c in range(t["ncols"]):
                    if t["evid"][c] > cur["evid"][c]:
                        cur["evid"][c] = t["evid"][c]; cur["aligns"][c] = t["aligns"][c]
            cur["rows"] += t["rows"]
        for f in p["footnotes"]:
            if f not in cur["fn"]:
                cur["fn"].append(f)
    res = {}
    for k, d in docs.items():
        md = table_to_md(dict(header=d["header"], aligns=d["aligns"], rows=d["rows"]))
        if d["fn"]:
            md += "\n\n" + "\n".join(d["fn"])
        res[k.strip()] = md
    return res


def convert(pdf_path, model_path="digital_model.pkl"):
    clf = pickle.load(open(model_path, "rb"))
    return stitch(parse_pages(pdf_path, clf))


# ----------------------------------------------------------------------------- evaluation
def cells(md):
    out = []
    for ln in md.splitlines():
        if ln.startswith("|") and not re.match(r"^\|\s*:?-{3}", ln):
            out += [c.strip() for c in re.split(r"(?<!\\)\|", ln.strip("|"))]
    return Counter(c for c in out if c)


def evaluate(data, model_path, n_test=100, show=3):
    clf = pickle.load(open(model_path, "rb"))
    ids = doc_ids(data)[-n_test:]
    tot = em = key_ok = 0; tp = fp = fn = 0; shown = 0
    for i in ids:
        gt = json.load(open(f"{data}/labels/{i}.json"))
        try:
            pr = stitch(parse_pages(f"{data}/pdfs/{i}.pdf", clf))
        except Exception as ex:
            print("ERR", i, repr(ex)); pr = {}
        for k, v in gt.items():
            tot += 1
            p = pr.get(k)
            if p is not None:
                key_ok += 1
            p = p or ""
            if p == v:
                em += 1
            elif shown < show:
                shown += 1
                import difflib
                print("=" * 30, i, k[:60])
                print("\n".join(list(difflib.unified_diff(v.replace(NB, "~").splitlines(), p.replace(NB, "~").splitlines(), "gt", "pred", lineterm="", n=0))[:14]))
            a, b = cells(v), cells(p)
            inter = sum((a & b).values()); tp += inter; fp += sum(b.values()) - inter; fn += sum(a.values()) - inter
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print(f"tables={tot} caption-key match={key_ok / tot:.3f} exact-match={em / tot:.3f} cell P={P:.3f} R={R:.3f} F1={2 * P * R / max(P + R, 1e-9):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "convert"])
    ap.add_argument("--data", default="../tfl_data")
    ap.add_argument("--model", default="digital_model.pkl")
    ap.add_argument("--pdf")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.data, a.model)
    elif a.cmd == "eval":
        evaluate(a.data, a.model)
    else:
        print(json.dumps(convert(a.pdf, a.model), indent=1, ensure_ascii=False))
