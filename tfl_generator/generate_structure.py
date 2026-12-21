"""Training data for Table Transformer (structure recognition) on TFL layouts.

Each sample is a table crop plus exact boxes (table, column, row, column header, projected row header,
spanning cell), the words with their positions, and the gold cell grid.  No model output is used anywhere.
Usage: python generate_structure.py --out ../tfl_struct --num 8000
"""
import argparse, io, json, os, random

import pymupdf
from PIL import Image, ImageFilter

TABLE, COLUMN, ROW, COLHEADER, PROJECTED, SPANNING = range(6)
FONTS = {"cour": ("cour", "cobo"), "helv": ("helv", "hebo"), "times": ("tiro", "tibo")}
TERMS = """Nausea|Headache|Dizziness|Fatigue|Pruritus|Application Site Erythema|Upper Respiratory Tract Infection
Sinus Bradycardia|Myocardial Infarction|Atrial Fibrillation|Diarrhoea|Vomiting|Back Pain|Insomnia|Pyrexia|Rash
Gastrooesophageal Reflux Disease|Atrioventricular Block Second Degree|Blood Creatinine Increased|Hypertension
Nervous system disorders|Cardiac disorders|Skin and subcutaneous tissue disorders|Infections and infestations
General disorders and administration site conditions|Ventricular Septal Defect|Alanine Aminotransferase Increased
Age (years)|Sex|Race|Weight (kg)|Height (cm)|BMI (kg/m2)|Region|Baseline Score|Duration of Disease (months)
Safety Population|Intent-to-Treat|Completed Study|Discontinued|Adverse Event|Lost to Follow-up|Protocol Violation""".replace("\n", "|").split("|")
SUBS = ["n", "Mean", "SD", "Median", "Min", "Max", "Male", "Female", "<65 yrs", "65-80 yrs", ">80 yrs", "Yes", "No",
        "Mild", "Moderate", "Severe", "Q1, Q3", "95% CI", "Missing", "Other"]
ARMS = ["Placebo", "Xanomeline Low", "Xanomeline High", "Drug 10 mg", "Drug 20 mg", "Active", "Total", "Vehicle",
        "Low Dose", "High Dose", "Cohort A", "Cohort B", "Comparator", "Overall"]
LIST_COLS = ["Subject ID", "Treatment", "Age/Sex", "System Organ Class", "Preferred Term", "Start Date", "End Date",
             "Severity", "Related", "Serious", "Outcome", "Visit", "Value", "Unit", "Flag", "Study Day"]


def value(rng, kind):
    n = rng.choice([0, 0, 1, 2, rng.randint(0, 9), rng.randint(10, 99), rng.randint(100, 400)])
    if kind == "npct":
        return "0" if n == 0 else f"{n} ({rng.uniform(0.3, 100):5.1f}%)"
    if kind == "npct0":
        return "0" if n == 0 else f"{n} ({rng.randint(1, 100):3d}%)"
    if kind == "events":
        return "" if n == 0 else f"[{n}]"
    if kind == "p":
        return rng.choice(["", ">0.99", "<0.001", f"{rng.random():.4f}", f"{rng.random():.3f}*"])
    if kind == "num":
        return rng.choice([str(n), f"{rng.uniform(-50, 200):.1f}", f"{rng.uniform(-5, 5):.2f}", "NE", "-"])
    if kind == "wpct":       # count and percentage set apart inside one cell, as some SAS programs print them
        pct = rng.choice([f"({rng.randint(1, 99)}%)", "(<1%)"])
        return "0" if n == 0 else f"{n}{' ' * rng.randint(2, 4)}{pct}"
    if kind == "estci":      # estimate with the interval on a second line of the same cell
        x = rng.uniform(0, 5)
        return f"{x:.2f}\n[95%CI: {x * .7:.2f}-{x * 1.3:.2f}]"
    if kind == "range":
        return rng.choice([f"({rng.uniform(0, 9):.1f}; {rng.uniform(10, 99):.1f})", f"{n} ({rng.uniform(0, 30):.2f})", "-"])
    return f"({rng.uniform(-9, 2):.2f}, {rng.uniform(2, 19):.2f})"


def listing_value(rng, name):
    return {"Subject ID": f"{rng.randint(1, 30):02d}-{rng.randint(1, 999):03d}", "Treatment": rng.choice(ARMS),
            "Age/Sex": f"{rng.randint(18, 89)}/{rng.choice('MF')}", "System Organ Class": rng.choice(TERMS),
            "Preferred Term": rng.choice(TERMS),
            "Start Date": f"20{rng.randint(10, 24)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            "End Date": rng.choice(["", f"20{rng.randint(10, 24)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"]),
            "Severity": rng.choice(["Mild", "Moderate", "Severe"]), "Related": rng.choice("YN"),
            "Serious": rng.choice(["Y", "N", ""]), "Outcome": rng.choice(["Recovered", "Not Recovered", "Fatal", ""]),
            "Visit": rng.choice(["Baseline", "Week 2", "Week 24", "End of Treatment"]), "Value": value(rng, "num"),
            "Unit": rng.choice(["mg/dL", "U/L", "g/L", "mmol/L", "%"]), "Flag": rng.choice(["H", "L", "", ""]),
            "Study Day": str(rng.randint(-14, 200))}[name]


def make_spec(rng):
    """columns: list of dict(name, group, align). rows: list of dict(cells, indent, projected)."""
    if rng.random() < 0.2:      # Word-report layout: variable (first row of a block only), statistic, one column per visit
        visits = rng.sample(["Baseline", "6 months", "12 months", "18 months", "24 months", "Week 4", "Week 12",
                             "Pre Treatment", "Post Treatment", "Total", "p-value"], rng.randint(1, 6))
        cols = [dict(name="Variable", group="", align="left"), dict(name="", group="", align="left")] + \
               [dict(name=v, group="", align="center") for v in visits]
        rows = []
        for _ in range(rng.randint(1, 5)):
            head = rng.choice(TERMS + ["Change from baseline (cat)", "Visits linked to asthma", "Blood eosinophil count"])
            stats = rng.sample(["Valid N", "Mean (SD)", "Median", "(P25; P75)", "(Min; Max)", "Missing N", "No", "Yes"],
                               rng.randint(2, 7))
            for i, st in enumerate(stats):
                k = "range" if st[0] == "(" or "SD" in st else rng.choice(["num", "npct", "wpct"])
                rows.append(dict(cells=[head if i == 0 else "", st] + [value(rng, k) for _ in visits], indent=0,
                                 projected=False))
        return "variable", cols, rows
    kind = rng.choices(["summary", "ae", "listing", "stub2"], [3, 4, 2, 2])[0]
    cols, rows = [], []
    if kind == "listing":
        names = rng.sample(LIST_COLS, rng.randint(4, 9))
        names.sort(key=LIST_COLS.index)
        cols = [dict(name=n, group="", align="left") for n in names]
        for _ in range(rng.randint(5, 30)):
            rows.append(dict(cells=[listing_value(rng, n) for n in names], indent=0, projected=False))
        return kind, cols, rows
    arms = rng.sample(ARMS, rng.randint(2, 5 if kind != "ae" else 4))
    arms = [f"{a} (N={rng.randint(10, 400)})" for a in arms]
    if kind == "ae":
        events = rng.random() < 0.7
        sub = ["n(%)", "[AEs]"] if events else (["n (%)", "Events"] if rng.random() < 0.3 else ["n (%)"])
        kinds = ["npct" if i == 0 else "events" for i in range(len(sub))]
        data = [(a, s, k) for a in arms for s, k in zip(sub, kinds)]
    else:
        fmt = rng.choice(["npct", "npct0", "num", "ci", "wpct", "wpct", "estci", "range"])
        data = [("", a, fmt) for a in arms]
    npv = rng.choice([0, 0, 1, 2]) if len(data) <= 8 else 0
    data += [("Fisher's Exact p-values" if npv == 2 else "", f"Placebo vs. {x}" if npv == 2 else "p-value", "p")
             for x in ["Low Dose", "High Dose"][:npv]]
    stub = [dict(name=rng.choice(["System Organ Class/ Preferred Term", "Parameter", "Category", ""]), group="",
                 align="left")]
    if kind == "stub2":
        stub.append(dict(name=rng.choice(["", "Statistic"]), group="", align="left"))
    align = rng.choice(["center", "center", "right", "dec"])
    cols = stub + [dict(name=s, group=g, align=align) for g, s, _ in data]
    zero_cols = rng.random() < 0.5
    for _ in range(rng.randint(2, 8)):
        head = rng.choice(TERMS)
        section_only = kind == "summary" and rng.random() < 0.4
        if kind == "stub2":
            for i, s in enumerate(rng.sample(SUBS, rng.randint(2, 7))):
                rows.append(dict(cells=[head if i == 0 else "", s] + [value(rng, k) if rng.random() > .08 else ""
                                                                      for _, _, k in data], indent=0, projected=False))
        else:
            if section_only:
                rows.append(dict(cells=[head] + [""] * len(data), indent=0, projected=True))
            for i in range(rng.randint(1, 8)):
                label = rng.choice(SUBS) if kind == "summary" else rng.choice(TERMS)
                if i == 0 and not section_only:
                    label = head
                cells = [label] + [value(rng, k) for _, _, k in data]
                if zero_cols:    # "0" in the count column leaves the events column blank
                    for j in range(1, len(data)):
                        if data[j][2] == "events" and cells[j] == "0":
                            cells[j + 1] = ""
                rows.append(dict(cells=cells, indent=int(i > 0 or section_only), projected=False))
        if len(rows) > 34:
            break
    return kind, cols, rows


def wrap(text, font, fs, width):
    out, cur = [], ""
    for w in text.split(" "):
        t = f"{cur} {w}" if cur else w
        if cur and pymupdf.get_text_length(t, font, fs) > width:
            out.append(cur); cur = w
        else:
            cur = t
    return out + [cur]


def render(rng):
    kind, cols, rows = make_spec(rng)
    fam = rng.choice(["cour", "cour", "helv", "times"])
    font, bold = FONTS[fam]
    fs = rng.uniform(6.5, 10)
    L = lambda s, f=font: pymupdf.get_text_length(s, f, fs)
    space = L(" ")
    stub_w = rng.uniform(14, 24) * fs
    style = rng.choices(["plain", "grid", "hlines"], [5, 3, 2])[0]
    n = len(cols)
    widths = []
    for j, c in enumerate(cols):
        longest = max([L(p) for r in rows for p in r["cells"][j].split("\n")] + [0])
        head = max(L(w, bold) for w in (c["name"] or "x").split(" "))
        if j == 0 and kind != "listing":
            widths.append(min(max(longest + 2 * space, head), stub_w))
        elif kind == "listing":
            widths.append(min(max(longest, head), 13 * fs))
        else:
            widths.append(max(longest, head))
    # gaps down to a single space between sub-columns: the hard case on real SAS output
    tight = rng.random() < 0.35
    gaps = [space * (rng.uniform(1.0, 1.6) if tight and cols[j]["group"] and cols[j]["group"] == cols[j - 1]["group"]
                     else rng.uniform(1.6, 5)) for j in range(1, n)]
    if style == "grid":
        gaps = [max(g, space * 2) for g in gaps]
    xs, x = [], 30.0
    for j in range(n):
        xs.append(x)
        x += widths[j] + (gaps[j] if j < n - 1 else 0)
    x_end = x
    doc = pymupdf.open()
    page = doc.new_page(width=x_end + 30, height=2400)
    lead = fs * rng.uniform(1.15, 1.6)
    words, boxes = [], []

    def put(x0, y, s, f):
        page.insert_text((x0, y), s, fontname=f, fontsize=fs)

    def aligned(j, s, f, a):
        w = L(s, f)
        if a == "left":
            return xs[j]
        if a == "right":
            return xs[j] + widths[j] - w
        if a == "dec" and "(" in s:      # counts right-aligned in front of the bracket, as SAS does
            full = max(L(p, f) for r in rows for p in r["cells"][j].split("\n"))
            return xs[j] + (widths[j] - full) / 2 + full - w
        return xs[j] + (widths[j] - w) / 2

    y = 40.0
    top = y - fs
    # ---- header: optional group level(s), then leaf names (wrapped, bottom aligned)
    groups = []
    for j, c in enumerate(cols):
        if c["group"]:
            if groups and groups[-1][0] == c["group"] and groups[-1][2] == j - 1:
                groups[-1][2] = j
            else:
                groups.append([c["group"], j, j])
    group_lines = {g[0] + str(g[1]): wrap(g[0], bold, fs, xs[g[2]] + widths[g[2]] - xs[g[1]]) for g in groups}
    ng = max([len(v) for v in group_lines.values()] + [0])
    for name, a, b in groups:
        ls = group_lines[name + str(a)]
        for k, s in enumerate(ls):
            put((xs[a] + xs[b] + widths[b] - L(s, bold)) / 2, y + (ng - len(ls) + k) * lead, s, bold)
        if b > a:
            boxes.append((SPANNING, [xs[a], y - fs, xs[b] + widths[b], y + ng * lead - fs + 2], (a, b)))
    group_bottom = y + ng * lead - fs + 2
    if ng and rng.random() < 0.4:
        for _, a, b in groups:
            page.draw_line((xs[a], group_bottom), (xs[b] + widths[b], group_bottom), width=0.5)
    y += ng * lead
    leaf = [wrap(c["name"], bold, fs, widths[j] + space) if c["name"] else [] for j, c in enumerate(cols)]
    nl = max([len(v) for v in leaf] + [1])
    for j, ls in enumerate(leaf):
        for k, s in enumerate(ls):
            a = "left" if cols[j]["align"] == "left" else "center"
            put(aligned(j, s, bold, a), y + (nl - len(ls) + k) * lead, s, bold)
    y += (nl - 1) * lead
    header_bottom = y + fs * 0.35
    rule = rng.random() < 0.6
    if rule:
        page.draw_line((30, header_bottom), (x_end, header_bottom), width=0.6)
    y += lead * rng.uniform(1.0, 1.8)
    if style != "plain" and rng.random() < 0.5:      # shaded heading band
        page.draw_rect((30, top - 1, x_end, header_bottom), color=None, fill=(0.88, 0.88, 0.88), overlay=False)
    # ---- body
    row_spans = [(top, header_bottom)]
    indent_w = space * rng.randint(2, 3) if fam == "cour" else fs * 0.9
    grid = []
    block_gap = rng.random() < 0.6 and style == "plain"
    zebra = style != "grid" and rng.random() < 0.1
    for i, r in enumerate(rows):
        if block_gap and i and r["indent"] == 0 and rows[i - 1]["indent"] == 1:
            y += lead * 0.8
        y0 = y - fs * 0.85
        lines = []
        for j, s in enumerate(r["cells"]):
            if not s:
                continue
            ind = r["indent"] * indent_w if j == 0 else 0
            limit = x_end - 30 if r["projected"] else widths[j] - ind + space
            ls = s.split("\n") if "\n" in s else wrap(s, font, fs, limit) if cols[j]["align"] == "left" else [s]
            for k, t in enumerate(ls):
                # wrapped stub labels continue at the margin (SAS) or keep their indent
                x0 = aligned(j, t, font, cols[j]["align"]) + (ind if k == 0 or fam != "cour" else 0)
                put(x0, y + k * lead, t, font)
            lines.append(len(ls))
        h = max(lines + [1])
        row_spans.append((y0, y + (h - 1) * lead + fs * 0.25))
        if r["projected"]:
            boxes.append((PROJECTED, [30, y0, x_end, y + (h - 1) * lead + fs * 0.25], i))
        grid.append([c.replace("\n", " ") for c in r["cells"]])
        if zebra and i % 2:
            page.draw_rect((30, y0, x_end, y + (h - 1) * lead + fs * 0.25), color=None, fill=(0.93, 0.93, 0.93), overlay=False)
        y += h * lead
    bottom = row_spans[-1][1] + 1
    if rule:
        page.draw_line((30, top - 1), (x_end, top - 1), width=0.6)
        page.draw_line((30, bottom), (x_end, bottom), width=0.6)

    # ---- boxes: rows and columns tile the table (boundaries halfway between neighbours)
    cuts = [top - 2] + [(row_spans[i][1] + row_spans[i + 1][0]) / 2 for i in range(len(row_spans) - 1)] + [bottom]
    x0s, x1s = [30.0] * n, [x_end] * n
    for j in range(1, n):
        mid = xs[j] - gaps[j - 1] / 2
        x1s[j - 1] = x0s[j] = mid
    table = [28, top - 2, x_end + 2, bottom]
    boxes.append((TABLE, table, None))
    boxes.append((COLHEADER, [30, cuts[0], x_end, cuts[1]], None))
    shade = (rng.uniform(0, 0.7),) * 3
    if style != "plain":
        lw = rng.uniform(0.3, 0.8)
        for c in cuts[1:-1]:
            page.draw_line((30, c), (x_end, c), width=lw, color=shade)
        page.draw_line((30, cuts[0]), (x_end, cuts[0]), width=lw, color=shade)
        page.draw_line((30, bottom), (x_end, bottom), width=lw, color=shade)
    if style == "grid":
        for x in [30.0] + x0s[1:] + [x_end]:
            inside = any(x0s[a] < x < x1s[b] - 1 and x != x0s[a] for _, a, b in groups)
            page.draw_line((x, group_bottom if inside else cuts[0]), (x, bottom), width=lw, color=shade)
    # footnotes that a table detector may leave inside the crop: the model must not make rows of them
    foot = 0
    if rng.random() < 0.25:
        fy = bottom + lead * rng.uniform(1.0, 2.0)
        for k in range(rng.randint(1, 3)):
            note = rng.choice(["Note: Percentages are based on the number of subjects.", "[1] Fisher's exact test.",
                               "Source: adsl.sas", "[2] CMH test controlling for status at baseline.",
                               "NOTE: Valid N: number of patients with data."])
            put(30, fy + k * lead, note, font)
        foot = fy + k * lead + 4 - bottom
    for j in range(n):
        boxes.append((COLUMN, [x0s[j], top - 2, x1s[j], bottom], j))
    for i in range(len(row_spans)):     # header counts as one row
        boxes.append((ROW, [30, cuts[i], x_end, cuts[i + 1]], i))
    for w in page.get_text("words"):
        words.append([w[4], round(w[0], 2), round(w[1], 2), round(w[2], 2), round(w[3], 2)])
    header = [(c["group"] + " " + c["name"]).strip() for c in cols]
    return doc, page, table, boxes, words, [header] + grid, kind, style, foot


def scanify(img, rng):
    img = img.rotate(rng.uniform(-0.3, 0.3), resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.9)))
    img = Image.blend(img, Image.effect_noise(img.size, rng.uniform(8, 25)).convert("RGB"), rng.uniform(0.03, 0.10))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=rng.randint(40, 85))
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../tfl_struct")
    ap.add_argument("--num", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/images", exist_ok=True)
    f = open(f"{a.out}/data.jsonl", "w")
    for i in range(a.num):
        rng = random.Random(a.seed * 1_000_003 + i)
        doc, page, table, boxes, words, grid, kind, style, foot = render(rng)
        pad = [rng.uniform(3, 22) for _ in range(4)]
        pad[3] += foot
        clip = pymupdf.Rect(table[0] - pad[0], table[1] - pad[1], table[2] + pad[2], table[3] + pad[3]) & page.rect
        zoom = min(rng.uniform(1.4, 2.2), 1400 / max(clip.width, clip.height))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        scanned = rng.random() < 0.4
        if scanned:
            img = scanify(img, rng)
        name = f"images/{i:05d}.{'jpg' if scanned else 'png'}"
        img.save(f"{a.out}/{name}")
        px = lambda b: [(b[0] - clip.x0) * zoom, (b[1] - clip.y0) * zoom, (b[2] - clip.x0) * zoom, (b[3] - clip.y0) * zoom]
        f.write(json.dumps(dict(image=name, kind=kind, style=style, scanned=scanned,
                                boxes=[[c, [round(v, 1) for v in px(b)]] for c, b, _ in boxes],
                                words=[[w[0]] + [round(v, 1) for v in px(w[1:])] for w in words], grid=grid)) + "\n")
    print("samples", a.num)


if __name__ == "__main__":
    main()
