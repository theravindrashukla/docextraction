"""Small learned column splitter for unruled tables. It never writes text: it only decides, for each space between
two neighbouring words, whether they belong to the same cell, and cells are then grouped into columns.

  python gap_model.py data                    synthetic unruled tables -> ../tfl_gap/{train,test}.jsonl
  python gap_model.py train [--no-vision]     [--ocr] -> gap_model[_ocr][_novision].pkl

"vision" = one extra feature: does the Table Transformer see a column edge between the two words?
Training data is synthetic only; no real report is used.
"""
from . import _paths
import argparse, io, json, os, pickle, random, re
from multiprocessing import Pool

import numpy as np
import pymupdf
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "../tfl_gap")


# ------------------------------------------------------------------ lines and features
def lines_of(words):
    """words: [text, x0, y0, x1, y1]. Returns text lines, each sorted left to right."""
    h = sorted(w[4] - w[2] for w in words)[len(words) // 2]
    lines = []
    for w in sorted(words, key=lambda w: (w[2] + w[4]) / 2):
        c = (w[2] + w[4]) / 2
        if lines and c - lines[-1][0] < 0.5 * h:
            lines[-1][1].append(w)
        else:
            lines.append([c, [w]])
    return [sorted(l, key=lambda w: w[1]) for _, l in lines]


def char_width(words):
    return sorted((w[3] - w[1]) / max(len(w[0]), 1) for w in words)[len(words) // 2]


def kind(s):
    for k, pat in enumerate((r"\d+", r"-?\d*\.\d+\*?", r"\(.*\)", r"\(.*", r".*\)", r"\[.*\]", r"[<>]=?[\d.]+\*?",
                             r"\d.*", r"[A-Z][a-z]+.*", r"[A-Z]+", r"[a-z]+.*")):
        if re.fullmatch(pat, s):
            return k
    return 11


def features(lines, head, cw, edges):
    """One row per gap of the body lines. head: set of line indices in the heading. edges: x positions of the
    Table Transformer's column boundaries, or None."""
    body = [i for i in range(len(lines)) if i not in head and any(re.search(r"\d", w[0]) for w in lines[i])]
    body = body or [i for i in range(len(lines)) if i not in head]
    L = [np.array([[w[1], w[3]] for w in lines[i]], float) for i in body]
    n = max(len(L), 1)
    heads = [w for i in sorted(head) for w in lines[i] if re.search(r"[A-Za-z0-9]", w[0])]
    left = min(w[1] for l in lines for w in l)
    X, where = [], []
    for i, line in enumerate(lines):
        if i in head:
            continue
        for j, (a, b) in enumerate(zip(line, line[1:])):
            g0, g1 = a[3], b[1]
            others = [m for k, m in zip(body, L) if k != i]
            m = max(len(others), 1)
            xs = np.arange(g0, max(g1, g0 + 1e-3) + 1e-6, max((g1 - g0) / 8, cw / 8))
            cover = np.zeros(len(xs))
            blank = both = end_a = start_b = end_b = start_a = center = 0
            for o in others:
                hit = ((o[:, 0][None] <= xs[:, None]) & (xs[:, None] < o[:, 1][None])).any(1)
                cover += hit
                free = not ((o[:, 0] < g1) & (o[:, 1] > g0)).any()
                blank += free
                both += free and (o[:, 1] <= g0).any() and (o[:, 0] >= g1).any()
                end_a += (np.abs(o[:, 1] - a[3]) < 0.4 * cw).any()
                start_a += (np.abs(o[:, 0] - a[1]) < 0.4 * cw).any()
                end_b += (np.abs(o[:, 1] - b[3]) < 0.4 * cw).any()
                start_b += (np.abs(o[:, 0] - b[1]) < 0.4 * cw).any()
                center += (np.abs((o[:, 0] + o[:, 1]) / 2 - (b[1] + b[3]) / 2) < 0.6 * cw).any()
            cover /= m
            widest = {}
            for t in (0.0, 0.12, 0.35):
                run = best = 0
                for c in cover:
                    run = run + 1 if c <= t else 0
                    best = max(best, run)
                widest[t] = best * (xs[1] - xs[0] if len(xs) > 1 else 0) / cw
            over = sum(w[1] < g0 and w[3] > g1 for w in heads)
            ha = [w for w in heads if w[1] < a[3] and w[3] > a[1]]
            hb = [w for w in heads if w[1] < b[3] and w[3] > b[1]]
            split = int(bool(ha) and bool(hb) and not any(x is y for x in ha for y in hb))
            v = -1 if edges is None else int(any((a[1] + a[3]) / 2 < e < (b[1] + b[3]) / 2 for e in edges))
            X.append([(g1 - g0) / cw, kind(a[0]), kind(b[0]), int(bool(re.search(r"\d", a[0]))),
                      int(bool(re.search(r"\d", b[0]))), len(a[0]), len(b[0]), j, len(line), len(line) - j - 2,
                      (a[1] - left) / cw, (b[1] - left) / cw, len(L), blank / m, both / m, end_a / m, start_a / m,
                      end_b / m, start_b / m, center / m, float(cover.min()), float(cover.mean()), widest[0.0],
                      widest[0.12], widest[0.35], over, split, int(a[0].endswith("(")), int(b[0].startswith("(")), v])
            where.append((i, j))
    return X, where


# ------------------------------------------------------------------ inference
def load(path=None):
    with open(path or os.path.join(HERE, "gap_model.pkl"), "rb") as f:
        return pickle.load(f)


def columns(model, words, heads, edges):
    """Same contract as tatr_extract.gap_columns: (column boxes, words joined into cells)."""
    from .tatr_extract import trim
    cw = char_width(words)
    lines = trim(lines_of(words), cw)
    cy = lambda l: (l[0][2] + l[0][4]) / 2
    head = {i for i, l in enumerate(lines) if any(b[1] <= cy(l) <= b[3] for b in heads)
            and not any(re.search(r"\d \(\s*<?[\d.]+%\)|^\(\s*<?\d+%\)$", w[0]) for w in l)}
    X, where = features(lines, head, cw, edges if model["vision"] else None)
    join_p = dict(zip(where, model["clf"].predict_proba(np.array(X))[:, 1])) if X else {}
    cells = []
    for i, line in enumerate(lines):
        cur = [list(line[0])]
        for j, w in enumerate(line[1:]):
            same = join_p[(i, j)] >= 0.5 if (i, j) in join_p else (w[1] - cur[-1][3]) / cw < 1.5
            if re.fullmatch(r"(\[\d+\])+", w[0]) and not re.search(r"\d", cur[-1][0]) and (w[1] - cur[-1][3]) / cw < 3:
                same = True                                         # a footnote marker belongs to its label
            if same:
                c = cur[-1]
                cur[-1] = [c[0] + " " + w[0], c[1], min(c[2], w[2]), w[3], max(c[4], w[4])]
            else:
                cur.append(list(w))
        cells.append(cur)
    data = [i for i, l in enumerate(cells) if i not in head and sum(bool(re.search(r"\d", c[0])) for c in l) >= 2]
    if len(data) < 2:
        data = [i for i, l in enumerate(cells) if i not in head and len(l) > 1]
    if not data:
        return None, words
    cols = group([(i, c) for i in data for c in cells[i]])
    # one centred value (a p-value between two arms) is not a column of its own
    headed = [w for i in head for w in cells[i] if re.search(r"[A-Za-z0-9]", w[0])]
    if len(data) > 3:
        cols = [c for k, c in enumerate(cols) if k == 0 or c[2] > 1 or any(w[1] < c[1] and w[3] > c[0] for w in headed)]
    spans = [[c[0], c[1]] for c in cols]
    left = min(l[0][1] for i, l in enumerate(cells) if i not in head)
    if left < spans[0][0] - 3 * cw:                       # names printed only on lines of their own
        entries = [w[0] for i in data for w in cells[i] if spans[0][0] <= (w[1] + w[3]) / 2 <= spans[0][1]]
        if entries and all(re.search(r"\d", e) for e in entries):
            spans.insert(0, [left, spans[0][0] - cw])
    first = data[0]
    for w in cells[first - 1] if first and first - 1 in head else []:      # a headed column with no values here
        if all(w[1] - b > 1.2 * cw or a - w[3] > 1.2 * cw for a, b in spans) and re.search(r"[A-Za-z]", w[0]):
            spans = sorted(spans + [[w[1], w[3]]])
    return [[a, 0, b, 0] for a, b in spans], [w for l in cells for w in l]


def group(items):
    """Cells into columns: merge the most overlapping first, never two cells of one line. -> [x0, x1, cells]"""
    parent = list(range(len(items)))
    rows = [{i} for i, _ in items]

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    pairs = []
    for a in range(len(items)):
        for b in range(a):
            p, q = items[a][1], items[b][1]
            o = min(p[3], q[3]) - max(p[1], q[1])
            if o > 0:
                pairs.append((o / min(p[3] - p[1], q[3] - q[1]), o / max(p[3] - p[1], q[3] - q[1]), a, b))
    for _, _, a, b in sorted(pairs, reverse=True):
        x, y = find(a), find(b)
        if x != y and not rows[x] & rows[y]:
            parent[y] = x
            rows[x] |= rows[y]
    found = {}
    for k, (_, c) in enumerate(items):
        found.setdefault(find(k), []).append(c)
    return sorted([[min(c[1] for c in v), max(c[3] for c in v), len(v)] for v in found.values()],
                  key=lambda c: c[0] + c[1])


# ------------------------------------------------------------------ synthetic data
TERMS = ("Nausea|Headache|Application Site Erythema|Upper Respiratory Tract Infection|Skin and subcutaneous tissue"
         " disorders|Alanine Aminotransferase Increased|Intent-to-Treat Population|Systolic Blood Pressure|Age (years)|"
         "Weight (kg)|Corticosteroids|Fluticasone propionate|Consent withdrawn|Reason for Withdrawal:|CALCIUM|Total"
         " Population|Transaminase 1.5 x ULN|Mean daily dose (mg)|Prof|Dr|ANY EVENT|Any Event").split("|")
STATS = ["n", "Mean", "SD", "Median", "Min", "Max", "Mean (SD)", "Median (Range)", "Normal", "High", "Low", "95% CI",
         "p-value", "Yes", "No", "Difference (se)"]
VISITS = ["Baseline", "Week 2", "Week 24", "End of Trt.", "Bsln", "Wk 12", "End[1]", "Trough", "Peak"]
GROUPS = ["Placebo", "Xan.Low", "Xan.High", "SFC", "FP", "Total", "Seretide vs Placebo", "Salmeterol vs FP"]


def number(rng, d=None, positive=False):
    d = rng.choice([0, 0, 1, 2]) if d is None else d
    lo = -30 if not positive and rng.random() < .15 else 0
    return f"{rng.uniform(lo, rng.choice([9, 99, 400])):.{d}f}"


def interval(rng, d, sep):
    lo, hi = sorted((float(number(rng, d)), float(number(rng, d))))
    return f"({lo:.{d}f}{sep}{rng.choice(['', ' '])}{hi:.{d}f})"


def cell_maker(rng, fmt):
    """Returns a function giving one cell; the format, spacing included, is fixed per column as programs do."""
    sp, pad = " " * rng.randint(1, 3), rng.choice([3, 4, 5])
    n = lambda: rng.choice([0, 1, 2, rng.randint(0, 99), rng.randint(0, 400)])
    pct = lambda: rng.choice([str(rng.randint(1, 100)), f"{rng.uniform(0, 100):.1f}", "<1"])
    di = rng.choice([1, 2])
    make = {
        "count_pct": lambda: (lambda v: f"{v:>3}" if v == 0 else f"{v:>3}{sp}{'(' + pct() + '%)':>{pad}}")(n()),
        "count_pct_in": lambda: (lambda v: f"{v:>3} ({rng.randint(0, 100):>{pad - 1}}%)")(n()),
        "mean_sd": lambda: f"{number(rng, 1):>5} ({number(rng, 2, True):>{pad + 1}})",
        "est": lambda: f"{number(rng, 2):>6}",
        "int": lambda: f"{n():>3}",
        "p": lambda: rng.choice(["<.0001", ">0.99", f"{rng.random():.3f}", f"{rng.random():.4f}*", ""]),
        "ci": lambda: interval(rng, di, ","),
        "range": lambda: interval(rng, di, ";"),
        "events": lambda: rng.choice(["", f"[{rng.randint(1, 40)}]"]),
        "visit": lambda: rng.choice(VISITS), "stat": lambda: rng.choice(STATS), "group": lambda: rng.choice(GROUPS),
        "week": lambda: str(rng.choice([2, 4, 6, 8, 12, 24, 26])),
    }
    return make[fmt]


HEADINGS = {"count_pct": ["n (%)", "n(%)", "Subjects"], "count_pct_in": ["n (%)", "n(%)", "Normal at Baseline"],
            "mean_sd": ["Mean (SD)", "Change from Bsln Mean (SD)"], "est": ["Mean", "SD", "Median", "Diff", "LS Mean",
            "Test Treatment"], "int": ["n", "N", "Min.", "Max."], "p": ["p-value", "p-value [1]"], "ci": ["90% CI",
            "95% CI"], "range": ["Range", "(Min; Max)", "(P25; P75)"], "events": ["[AEs]", "Events"],
            "visit": ["Visit", "Time", "Planned Relative Time"], "stat": ["", "Statistic"],
            "group": ["Treatment", "Comparison", "Group"], "week": ["Week"]}
ARMS = ["Placebo (N=86)", "SFC (N=93)", "Total (N=254)", "Xanomeline Low Dose (N=84)", "FP (N=93)",
        "High Dose (N=84)", "Placebo", "Salmeterol (N=15)", "Pre Treatment", "12 months"]


def spec(rng):
    """-> list of columns (format, heading, minimum space before it, share of blank cells, align, arm over it)."""
    num = ["count_pct", "count_pct_in", "mean_sd", "est", "int", "p", "ci", "range", "events"]
    cols = []
    head = lambda f: rng.choice(HEADINGS[f])
    for _ in range(rng.choice([0, 0, 0, 1, 1, 2, 3])):                    # text sub-columns next to the names
        f = rng.choice(["visit", "stat", "group", "week", "int"])
        cols.append((f, head(f), 1, .0, "left", None))
    if rng.random() < 0.55:                                                # repeated treatment-arm blocks
        block = [rng.choice(num) for _ in range(rng.choice([1, 1, 2, 2, 3]))]
        subs = [head(f) for f in block]
        for a, name in enumerate(rng.sample(ARMS, rng.randint(2, 4))):
            for k, f in enumerate(block):
                blank = .6 if f in ("events", "p") else .06
                if len(block) == 1:
                    cols.append((f, name, 2, blank, None, None))
                else:
                    cols.append((f, subs[k], 1 if k else 2, blank, None, (a, name)))
        if rng.random() < 0.4:
            cols.append(("p", head("p"), 2, .5, None, None))
    else:                                                                  # unlike columns: vitals, statistics
        for _ in range(rng.randint(2, 11)):
            f = rng.choice(num[3:5] + num)
            cols.append((f, head(f), 1, rng.choice([0, 0, .1, .7]), None, None))
    return cols


def render(rng):
    cols = spec(rng)
    makers = [cell_maker(rng, c[0]) for c in cols]
    nrows = rng.choice([rng.randint(4, 9), rng.randint(9, 32)])
    body = []
    for _ in range(nrows):
        if rng.random() < 0.12:
            body.append((rng.choice(TERMS), None))                          # heading line without values
            continue
        name = rng.choice(["", rng.choice(TERMS), rng.choice(TERMS), rng.choice(STATS), "  " + rng.choice(TERMS)])
        body.append((name, [("" if rng.random() < c[3] else m()) for c, m in zip(cols, makers)]))
    if rng.random() < 0.12:                                                # a column with no values on this page
        k = rng.randrange(len(cols))
        for _, v in body:
            if v:
                v[k] = ""
    tight = rng.random() < 0.5
    fam = rng.choice(["cour", "cour", "cour", "helv", "tiro"])
    fs = rng.uniform(7, 10)
    cw = fs * (0.6 if fam == "cour" else 0.5)
    measure = lambda s: pymupdf.get_text_length(s, fam, fs) / cw           # width in character cells

    def wrap(s, room):
        """Headings wrap between words; nothing is ever cut inside a word."""
        out = [""]
        for part in s.split(" "):
            t = (out[-1] + " " + part).strip()
            if out[-1] and measure(t) > room:
                out.append(part)
            else:
                out[-1] = t
        return out

    indent = 4                                                             # left margin, in character cells
    names = max([measure(name) for name, v in body if v is not None] + [4])
    widths, starts, x = [], [], indent + names
    for k, c in enumerate(cols):
        word = max([measure(w) for w in c[1].split(" ")] + [1])
        w = max([measure(v[k]) for _, v in body if v] + [word, 1])
        gap = c[2] if tight and rng.random() < 0.6 else c[2] + rng.randint(1, 5)
        if tight and rng.random() < 0.1:
            gap = rng.choice([0.6, 0.8, 1]) if c[2] == 1 else 1
        starts.append(x + gap)
        widths.append(w)
        x += gap + w
    lead = fs * rng.uniform(1.15, 1.5)
    heading = [wrap(c[1], widths[k] + 0.5) for k, c in enumerate(cols)]
    arms = {}
    for k, c in enumerate(cols):
        if c[5]:
            arms.setdefault(c[5], []).append(k)
    arm_lines = {a: wrap(a[1], starts[ks[-1]] + widths[ks[-1]] - starts[ks[0]]) for a, ks in arms.items()}
    top_rows = max([len(v) for v in arm_lines.values()] + [0])
    leaf_rows = max([len(v) for v in heading] + [1])
    doc = pymupdf.open()
    page = doc.new_page(width=max((x + 8) * cw, 200), height=(len(body) + top_rows + leaf_rows + 6) * lead + 40)
    words, owner = [], []

    def put(col, x0, y, s):
        """Draw s (spaces kept) and record each of its words as belonging to column col."""
        for m in re.finditer(r"\S+", s):
            a = x0 + pymupdf.get_text_length(s[:m.start()], fam, fs)
            b = a + pymupdf.get_text_length(m.group(), fam, fs)
            page.insert_text((a, y), m.group(), fontname=fam, fontsize=fs)
            words.append([m.group(), a, y - 0.8 * fs, b, y + 0.2 * fs])
            owner.append(col)

    y = 20 + lead
    for a, ks in arms.items():                                             # arm name centred over its columns
        lo, hi = starts[ks[0]], starts[ks[-1]] + widths[ks[-1]]
        for r, line in enumerate(arm_lines[a]):
            put(ks[0] + 1, (lo + (hi - lo - measure(line)) / 2) * cw,
                y + (top_rows - len(arm_lines[a]) + r) * lead, line)
    y += top_rows * lead
    for k, lines in enumerate(heading):
        for r, line in enumerate(lines):
            if line:
                put(k + 1, (starts[k] + (widths[k] - measure(line)) / 2) * cw, y + (leaf_rows - len(lines) + r) * lead, line)
    y += (leaf_rows - 1) * lead
    head_bottom = y + 0.4 * fs
    if rng.random() < 0.7:
        page.draw_line((indent * cw, head_bottom), (x * cw, head_bottom), width=0.5)
    y += lead * rng.uniform(1.2, 1.9)
    align = [c[4] or rng.choice(["left", "right", "center", "pad", "pad"]) for c in cols]
    for name, vals in body:
        if name:
            put(0, indent * cw, y, name)
        for k, s in enumerate(vals or []):
            if not s:
                continue
            w = pymupdf.get_text_length(s, fam, fs)
            full = widths[k] * cw
            dx = 0 if align[k] in ("left", "pad") else full - w if align[k] == "right" else (full - w) / 2
            put(k + 1, starts[k] * cw + max(dx, 0), y, s)
        y += lead
    return page, words, owner, head_bottom, zoom_for(page)


def zoom_for(page):
    return min(150 / 72, 1500 / max(page.rect.width, page.rect.height))


def record(rng, ex):
    """One synthetic digital table as a readable record: words in image pixels, the true column of every word, the
    bottom of the heading, and the column edges Table Transformer sees in the picture."""
    page, words, owner, head_bottom, z = render(rng)
    if len(words) < 6:
        return None
    px = [[w[0], w[1] * z, w[2] * z, w[3] * z, w[4] * z] for w in words]
    left, top = min(w[1] for w in px) - 10, min(w[2] for w in px) - 8
    box = (int(left), int(top), int(max(w[3] for w in px) + 10), int(max(w[4] for w in px) + 8))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).crop(box)
    shift = [[w[0], round(w[1] - box[0], 1), round(w[2] - box[1], 1), round(w[3] - box[0], 1),
              round(w[4] - box[1], 1)] for w in px]
    return dict(words=shift, owner=owner, head_bottom=round(head_bottom * z - box[1], 1),
                edges=[round(e, 1) for e in column_edges(ex.boxes(img))])


def one_page(line):
    r = json.loads(line)
    words = r["words"]
    if len(words) < 6:
        return [], []
    who = {id(w): o for w, o in zip(words, r["owner"])}
    lines = lines_of(words)
    head = {i for i, l in enumerate(lines) if (l[0][2] + l[0][4]) / 2 <= r["head_bottom"]}
    f, where = features(lines, head, char_width(words), r["edges"] or None)
    X, y = [], []
    for row, (i, j) in zip(f, where):
        a, b = who[id(lines[i][j])], who[id(lines[i][j + 1])]
        if a is not None and b is not None:
            X.append(row)
            y.append(int(a == b))
    return X, y


def examples(path):
    """records file -> (features, labels). A gap counts only where both words have a known column."""
    X, y = [], []
    with Pool(8) as pool:
        for f, lab in pool.imap(one_page, open(path), chunksize=8):
            X += f
            y += lab
    return np.array(X, np.float32), np.array(y)


def column_edges(det):
    """Table Transformer detections -> x positions between neighbouring columns."""
    from . import tatr_extract as t
    cols = t.nms([d for d in det if d[0] == t.COLUMN], 0)
    return [(a[2] + b[0]) / 2 for a, b in zip(cols, cols[1:])]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train"])
    ap.add_argument("--num", type=int, default=9000)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ocr", action="store_true", help="also learn from the OCR records")
    ap.add_argument("--pubtables", action="store_true", help="also learn from the PubTables-1M slice")
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    if a.cmd == "data":
        from . import tatr_extract as t
        ex = t.Extractor(_paths.model("tatr-tfl-v2"), a.device)
        for split, first, n in (("train", 0, a.num), ("test", 10_000_000, 800)):
            with open(f"{DATA}/{split}.jsonl", "w") as f:
                for i in range(n):
                    r = record(random.Random(first + i), ex)
                    if r:
                        f.write(json.dumps(r) + "\n")
            print(split, "written", flush=True)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        sources = [DATA] + ([f"{DATA}_pt"] if a.pubtables else []) + ([f"{DATA}_ocr"] if a.ocr else [])
        X, y = (np.concatenate(v) for v in zip(*[examples(f"{d}/train.jsonl") for d in sources]))
        if a.no_vision:
            X[:, -1] = -1
        clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.08, max_leaf_nodes=127,
                                             min_samples_leaf=50, random_state=0).fit(X, y)
        for test in (DATA, f"{DATA}_pt", f"{DATA}_ocr"):
            Xt, yt = examples(f"{test}/test.jsonl")
            if a.no_vision:
                Xt[:, -1] = -1
            p = clf.predict(Xt)
            hard = (Xt[:, 0] < 1.5) != (yt == 1)
            print(f"{os.path.basename(test):10} gaps {len(yt):7}  correct {np.mean(p == yt):.4f}  where a width threshold is "
                  f"wrong: {np.mean(p[hard] == yt[hard]):.4f} of {hard.sum()}", flush=True)
        tags = ("_pt" if a.pubtables else "") + ("_ocr" if a.ocr else "") + ("_novision" if a.no_vision else "")
        out = os.path.join(HERE, f"gap_model{tags}.pkl")
        pickle.dump(dict(clf=clf, vision=not a.no_vision), open(out, "wb"))
        print(out, os.path.getsize(out) // 1024, "KB")
