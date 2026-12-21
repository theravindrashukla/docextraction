#!/usr/bin/env python
"""
Synthetic TFL (Tables / Listings) PDF generator with ground truth.

For every PDF it writes:
  pdfs/<id>.pdf          the document (1..N outputs, each output starts on a new page)
  labels/<id>.json       TARGET:  { "<table caption>": "<markdown table + footnotes>" }
                         - one key per output, multipage tables merged into ONE value
                         - repeated column headers / repeated footnotes / "(continued)" are NOT repeated
                         - footnotes appear once, appended at the end of the value
  layout/<id>.json       per-page element boxes (role = header | footer | watermark | signature |
                         caption | table | footnote), in PDF points, origin top-left
  images/<id>_p<n>.png   (optional, --render) page images, scale = dpi/72
  dataset.jsonl          one line per PDF: pdf path, images, target (ready for fine-tuning)

Tables deliberately have NO grid lines (mostly): layouts use SAS-style whitespace columns,
optional top/bottom/header rules, indentation for hierarchy, spanning headers, wrapped cells.

Usage:
  python generate_tfl.py --out ./data --num-docs 200 --render --dpi 150
  python generate_tfl.py --out ./data --num-docs 20 --from-json my_real_tables.json
"""
import argparse
import json
import math
import os
import random
from dataclasses import dataclass, field, replace

from reportlab.lib.pagesizes import A4, landscape, letter
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

NBSP = "\u00a0"
MD_OPTS = {"indent": True, "bold": False}

# --------------------------------------------------------------------------- data model


@dataclass
class Row:
    cells: list
    indent: int = 0
    bold: bool = False
    keep_next: bool = False      # don't leave this row alone at the bottom of a page
    spacer_before: bool = False  # layout-only blank line (never appears in markdown)


@dataclass
class TableSpec:
    kind: str                    # "Table" | "Listing" | "Figure"
    number: str
    title: str
    population: str | None
    header: list                 # list of header levels; level = list of (text, span)
    weights: list                # relative column widths
    aligns: list                 # 'left' | 'center' | 'right' per column
    rows: list
    footnotes: list = field(default_factory=list)
    wide: bool = False           # force landscape

    @property
    def ncols(self):
        return len(self.weights)


# --------------------------------------------------------------------------- content helpers

ARM_SETS = [
    ["Placebo", "Drug X 10 mg", "Drug X 20 mg"],
    ["Placebo", "Study Drug 50 mg", "Study Drug 100 mg"],
    ["Placebo", "ABC-123 5 mg", "ABC-123 10 mg"],
    ["Comparator", "Test Product"],
    ["Placebo", "Xanomeline Low Dose", "Xanomeline High Dose"],
    ["Arm A", "Arm B", "Arm C", "Arm D"],
]
POPULATIONS = ["Safety Analysis Set", "Full Analysis Set", "Intent-to-Treat Population",
               "Per-Protocol Population", "All Randomized Subjects", "Safety Population"]
SPONSORS = ["Acme Pharmaceuticals", "Zenith Therapeutics", "Orion BioSciences", "Nimbus Pharma Inc.",
            "Helix Clinical Research", "Veridian Life Sciences"]
SOC_PT = {
    "Gastrointestinal disorders": ["Nausea", "Diarrhoea", "Vomiting", "Abdominal pain", "Constipation", "Dyspepsia", "Dry mouth"],
    "Nervous system disorders": ["Headache", "Dizziness", "Somnolence", "Tremor", "Syncope", "Paraesthesia"],
    "Infections and infestations": ["Nasopharyngitis", "Upper respiratory tract infection", "Urinary tract infection", "Influenza", "Sinusitis", "Bronchitis"],
    "General disorders and administration site conditions": ["Fatigue", "Pyrexia", "Application site erythema", "Oedema peripheral", "Asthenia", "Chest pain"],
    "Skin and subcutaneous tissue disorders": ["Rash", "Pruritus", "Erythema", "Hyperhidrosis", "Dermatitis contact"],
    "Musculoskeletal and connective tissue disorders": ["Back pain", "Arthralgia", "Myalgia", "Muscle spasms", "Pain in extremity"],
    "Respiratory, thoracic and mediastinal disorders": ["Cough", "Dyspnoea", "Oropharyngeal pain", "Nasal congestion", "Epistaxis"],
    "Psychiatric disorders": ["Insomnia", "Anxiety", "Depression", "Agitation", "Confusional state"],
    "Cardiac disorders": ["Palpitations", "Tachycardia", "Bradycardia", "Atrial fibrillation", "Sinus arrhythmia"],
    "Investigations": ["Alanine aminotransferase increased", "Weight decreased", "Blood creatinine increased", "Electrocardiogram QT prolonged"],
    "Metabolism and nutrition disorders": ["Decreased appetite", "Hyperglycaemia", "Hypokalaemia", "Dehydration"],
    "Vascular disorders": ["Hypertension", "Hypotension", "Flushing", "Orthostatic hypotension"],
}
RACES = ["White", "Black or African American", "Asian", "American Indian or Alaska Native", "Other"]
LAB_PARAMS = ["Alanine Aminotransferase (U/L)", "Creatinine (umol/L)", "Hemoglobin (g/dL)", "Potassium (mmol/L)",
              "Sodium (mmol/L)", "Platelets (10^9/L)", "Glucose (mmol/L)"]
EFF_PARAMS = ["Systolic Blood Pressure (mmHg)", "Diastolic Blood Pressure (mmHg)", "HbA1c (%)", "Body Weight (kg)",
              "Total Cholesterol (mg/dL)", "ADAS-Cog Total Score", "FEV1 (L)", "Pain NRS Score"]
VISITS = ["Week 2", "Week 4", "Week 8", "Week 12", "Week 16", "Week 24", "Week 36", "Week 52"]
SEVERITY = ["MILD", "MODERATE", "SEVERE"]
RELATION = ["NOT RELATED", "UNLIKELY", "POSSIBLY", "PROBABLY", "DEFINITELY"]
OUTCOME = ["RECOVERED", "RECOVERING", "NOT RECOVERED", "RECOVERED WITH SEQUELAE", "ONGOING"]
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def npct(n, N, dec=1):
    if N == 0:
        return "0"
    if n == 0:
        return "0"
    return f"{n} ({100.0 * n / N:.{dec}f})"


def split_counts(rng, N, k):
    ps = [rng.random() + 0.15 for _ in range(k)]
    s = sum(ps)
    counts = [int(N * p / s) for p in ps]
    counts[0] += N - sum(counts)
    return counts


def make_ctx(rng):
    names = rng.choice(ARM_SETS)
    ns = [rng.randint(30, 220) for _ in names]
    return {"arms": list(zip(names, ns)), "total": rng.random() < 0.7,
            "pop": rng.choice(POPULATIONS), "dec": rng.choice([1, 1, 2])}


def arm_cols(ctx):
    cols = list(ctx["arms"])
    if ctx["total"]:
        cols.append(("Total", sum(n for _, n in ctx["arms"])))
    return cols


def header_with_span(rng, first, cols, span_label="Treatment Group"):
    labels = [(f"{n}\n(N={N})", 1) for n, N in cols]
    if rng.random() < 0.4 and len(cols) > 2:
        arm_n = len(cols) - (1 if cols[-1][0] == "Total" else 0)
        top = [("", 1), (span_label, arm_n)] + ([("", 1)] if arm_n < len(cols) else [])
        return [top, [(first, 1)] + labels]
    return [[(first, 1)] + labels]


# --------------------------------------------------------------------------- table generators


def gen_demographics(rng, ctx, number):
    cols = arm_cols(ctx)
    k = len(cols)
    rows = []
    stat_names = rng.choice([("n", "Mean (SD)", "Median", "Min, Max"),
                             ("n", "Mean (STD)", "Median", "Min - Max"),
                             ("N", "Mean (SD)", "Median", "Q1, Q3", "Min, Max")])
    dec = ctx["dec"]

    def cont(label, mean, sd, marker=""):
        out = [Row([label + marker] + [""] * k, bold=True, keep_next=True, spacer_before=True)]
        vals = []
        for _, N in cols:
            m = rng.gauss(mean, sd * 0.1)
            s = sd * rng.uniform(0.85, 1.15)
            vals.append((N, m, s))
        for st in stat_names:
            cells = []
            for N, m, s in vals:
                if st in ("n", "N"):
                    cells.append(str(N))
                elif st.startswith("Mean"):
                    cells.append(f"{m:.{dec}f} ({s:.{dec + 1}f})")
                elif st == "Median":
                    cells.append(f"{m + rng.uniform(-1, 1):.{dec}f}")
                elif st == "Q1, Q3":
                    cells.append(f"{m - s * 0.67:.{dec}f}, {m + s * 0.67:.{dec}f}")
                else:
                    sep = ", " if "," in st else " - "
                    cells.append(f"{m - 2.2 * s:.{dec}f}{sep}{m + 2.2 * s:.{dec}f}")
            out.append(Row([st] + cells, indent=1))
        return out

    def cat(label, levels, marker=""):
        out = [Row([label + marker] + [""] * k, bold=True, keep_next=True, spacer_before=True)]
        per = [split_counts(rng, N, len(levels)) for _, N in cols]
        for i, lv in enumerate(levels):
            out.append(Row([lv] + [npct(per[j][i], cols[j][1]) for j in range(k)], indent=1))
        return out

    rows += [Row(["Number of subjects"] + [str(N) for _, N in cols], bold=True)]
    rows += cont("Age (years)", rng.uniform(45, 68), rng.uniform(9, 14), " [1]")
    rows += cat("Age group, n (%)", ["<18 years", "18-64 years", ">=65 years"] if rng.random() < .5 else ["<65 years", ">=65 years"])
    rows += cat("Sex, n (%)", ["Male", "Female"])
    rows += cat("Race, n (%)", rng.sample(RACES, rng.randint(3, 5)), " [2]")
    rows += cat("Ethnicity, n (%)", ["Hispanic or Latino", "Not Hispanic or Latino", "Not reported"])
    rows += cont("Weight (kg)", rng.uniform(65, 90), rng.uniform(11, 17))
    rows += cont("Height (cm)", rng.uniform(160, 175), rng.uniform(7, 10))
    rows += cont("BMI (kg/m^2)", rng.uniform(25, 30), rng.uniform(3.5, 5.5))
    fn = ["[1] Age is calculated as (date of informed consent - date of birth + 1) / 365.25.",
          "[2] Subjects who reported multiple races are counted once under 'Other'.",
          "SD = standard deviation; Q1 = first quartile; Q3 = third quartile.",
          "Percentages are based on the number of subjects in each treatment group."]
    if rng.random() < .5:
        fn.append("Source: ADSL. Data cut-off: %02d%s2025." % (rng.randint(1, 28), rng.choice(MONTHS)))
    return TableSpec("Table", number, "Summary of Demographic and Baseline Characteristics", ctx["pop"],
                     header_with_span(rng, "Characteristic", cols), [2.6] + [1] * k, ["left"] + ["center"] * k, rows, fn)


def gen_disposition(rng, ctx, number):
    cols = arm_cols(ctx)
    k = len(cols)
    rows = []

    def line(label, frac, indent=0, bold=False):
        cells = []
        for _, N in cols:
            n = int(N * frac * rng.uniform(.9, 1.0))
            cells.append(npct(n, N))
        return Row([label] + cells, indent=indent, bold=bold)

    rows.append(Row(["Screened"] + [""] * (k - 1) + [str(rng.randint(400, 900))]))
    rows.append(line("Randomized", 1.0, bold=True))
    rows.append(line("Treated", .98))
    rows.append(line("Completed study", .82, bold=True))
    rows.append(Row(["Discontinued from study"] + [npct(rng.randint(5, 30), N) for _, N in cols], bold=True, keep_next=True, spacer_before=True))
    for r in rng.sample(["Adverse event", "Withdrawal by subject", "Lost to follow-up", "Protocol deviation",
                         "Lack of efficacy", "Physician decision", "Death", "Sponsor decision"], rng.randint(4, 7)):
        rows.append(Row([r], indent=1))
        rows[-1].cells += [npct(rng.randint(0, 9), N) for _, N in cols]
    fn = ["Percentages are based on the number of randomized subjects.",
          "Screened subjects are summarised in the Total column only."]
    return TableSpec("Table", number, "Summary of Subject Disposition", "All Randomized Subjects",
                     header_with_span(rng, "Disposition", cols), [2.6] + [1] * k, ["left"] + ["center"] * k, rows, fn)


def gen_ae(rng, ctx, number):
    arms = ctx["arms"]
    k = len(arms)
    events = rng.random() < 0.5
    sev = rng.random() < 0.45
    socs = rng.sample(list(SOC_PT), rng.randint(6, len(SOC_PT)))
    body = []
    for soc in socs:
        pts = rng.sample(SOC_PT[soc], rng.randint(2, len(SOC_PT[soc])))
        pt_rows = []
        for pt in pts:
            rate = rng.uniform(0.01, 0.25)
            cnts = [min(N, int(N * rate * rng.uniform(.4, 1.6))) for _, N in arms]
            pt_rows.append((pt, cnts))
        pt_rows.sort(key=lambda x: -sum(x[1]))
        soc_c = [min(N, int(sum(p[1][j] for p in pt_rows) * .7) + 1) for j, (_, N) in enumerate(arms)]
        body.append((soc, soc_c, pt_rows))
    body.sort(key=lambda x: -sum(x[1]))

    def cells(cnts):
        out = []
        for j, (_, N) in enumerate(arms):
            out.append(npct(cnts[j], N))
            if events:
                out.append(str(int(cnts[j] * rng.uniform(1, 2.2))))
        return out

    rows = [Row(["Subjects with at least one TEAE [1]"] + cells([int(N * .6) for _, N in arms]), bold=True)]
    for soc, soc_c, pt_rows in body:
        rows.append(Row([soc] + cells(soc_c), bold=True, keep_next=True, spacer_before=True))
        for pt, c in pt_rows:
            rows.append(Row([pt] + cells(c), indent=1, keep_next=sev))
            if sev:
                for si, sv in enumerate(["Mild", "Moderate", "Severe"]):
                    sc = [int(x * (.6, .3, .1)[si]) for x in c]
                    rows.append(Row([sv] + cells(sc), indent=2, keep_next=si < 2))
    if events:
        top = [("", 1)] + [(f"{n} (N={N})", 2) for n, N in arms]
        sub = [("System Organ Class\n  Preferred Term", 1)] + [("n (%)", 1), ("Events", 1)] * k
        header, weights, aligns = [top, sub], [3.4] + [1, .8] * k, ["left"] + ["center"] * (2 * k)
    else:
        header = header_with_span(rng, "System Organ Class\n  Preferred Term", arms)
        weights, aligns = [3.4] + [1] * k, ["left"] + ["center"] * k
    fn = ["[1] TEAE = treatment-emergent adverse event: onset on or after first dose of study drug.",
          "Coded using MedDRA version %s." % rng.choice(["24.1", "25.0", "26.0", "26.1"]),
          "Subjects are counted once per SOC and once per preferred term. SOCs sorted by descending total incidence.",
          "n (%) = number (percentage) of subjects with at least one event; Events = total number of events."]
    title = rng.choice(["Treatment-Emergent Adverse Events by System Organ Class and Preferred Term",
                        "Summary of Adverse Events by System Organ Class and Preferred Term",
                        "Treatment-Related Adverse Events by SOC and PT"])
    return TableSpec("Table", number, title, ctx["pop"], header, weights, aligns, rows, fn)


def gen_efficacy(rng, ctx, number):
    arms = ctx["arms"]
    k = len(arms)
    params = rng.sample(EFF_PARAMS, rng.choice([1, 2, 3, 4]))
    param = params[0] if len(params) == 1 else "Key Efficacy Parameters"
    rows = []
    for prm in params:
      base = rng.uniform(20, 140)
      if len(params) > 1:
        rows.append(Row([prm] + [""] * k, bold=True, keep_next=True, spacer_before=True))
      visits = sorted(rng.sample(VISITS, rng.randint(4, len(VISITS))), key=VISITS.index)
      for v in visits:
        rows.append(Row([v] + [""] * k, bold=True, keep_next=True, spacer_before=True))
        rows.append(Row(["n"] + [str(N - rng.randint(0, 6)) for _, N in arms], indent=1))
        rows.append(Row(["Mean (SD)"] + [f"{base + rng.gauss(0, 2):.1f} ({rng.uniform(8, 15):.2f})" for _ in arms], indent=1))
        rows.append(Row(["Change from baseline, mean (SD)"] + [f"{rng.gauss(-3, 2):.1f} ({rng.uniform(5, 9):.2f})" for _ in arms], indent=1))
        rows.append(Row(["LS mean (SE) [1]"] + [f"{rng.gauss(-3, 1.5):.2f} ({rng.uniform(.4, 1.1):.3f})" for _ in arms], indent=1))
        rows.append(Row(["Diff vs. " + arms[0][0] + ", LS mean (95% CI)", "--"] +
                       [f"{rng.gauss(-2, 1):.2f} ({rng.gauss(-3.5, .5):.2f}, {rng.gauss(-.5, .5):.2f})" for _ in arms[1:]], indent=1))
        rows.append(Row(["p-value [2]", "--"] + [("<0.0001" if rng.random() < .2 else f"{rng.uniform(0, .2):.4f}") for _ in arms[1:]], indent=1))
    fn = ["[1] LS mean from MMRM with treatment, visit, treatment-by-visit interaction, baseline value and region as fixed effects.",
          "[2] Two-sided p-value for the comparison with " + arms[0][0] + ".",
          "SD = standard deviation; SE = standard error; CI = confidence interval; LS = least squares; MMRM = mixed model for repeated measures."]
    return TableSpec("Table", number, f"Change from Baseline in {param} by Visit", ctx["pop"],
                     header_with_span(rng, "Visit\n  Statistic", arms), [3.2] + [1.3] * k, ["left"] + ["center"] * k, rows, fn)


def gen_lab_shift(rng, ctx, number):
    arms = ctx["arms"][:3]
    k = len(arms)
    cats = ["Low", "Normal", "High"]
    top = [("", 1)] + [(f"{n}\n(N={N})", 3) for n, N in arms]
    sub = [("Parameter\n  Baseline Category", 1)] + [(c, 1) for _ in arms for c in cats]
    rows = []
    for p in rng.sample(LAB_PARAMS, rng.randint(3, len(LAB_PARAMS))):
        rows.append(Row([p] + [""] * (3 * k), bold=True, keep_next=True, spacer_before=True))
        for b in cats:
            cells = []
            for _, N in arms:
                cnt = split_counts(rng, max(5, N // 3), 3)
                cells += [str(x) for x in cnt]
            rows.append(Row([b], indent=1))
            rows[-1].cells += cells
        rows.append(Row(["Missing"], indent=1))
        rows[-1].cells += [str(rng.randint(0, 6)) if j % 3 == 0 else "" for j in range(3 * k)]
    fn = ["Shift from baseline to worst post-baseline value during the treatment period.",
          "Normal ranges are laboratory specific. Subjects with missing baseline or post-baseline values are excluded from the shift cells."]
    return TableSpec("Table", number, "Shift from Baseline to Worst Post-Baseline Value in Laboratory Parameters", ctx["pop"],
                     [top, sub], [2.8] + [1] * (3 * k), ["left"] + ["center"] * (3 * k), rows, fn, wide=True)


def gen_ae_listing(rng, ctx, number):
    arms = [a for a, _ in ctx["arms"]]
    n_subj = rng.choice([25, 40, 60, 90, 130, 170])
    rows = []
    study = rng.randint(100, 999)
    for s in range(n_subj):
        subj = f"{study}-{rng.randint(1, 20):02d}-{rng.randint(1, 999):03d}"
        arm = rng.choice(arms)
        dem = f"{rng.randint(25, 85)}/{rng.choice('MF')}/{rng.choice(['W', 'B', 'A', 'O'])}"
        for e in range(rng.choice([1, 1, 2, 3, 4])):
            soc = rng.choice(list(SOC_PT))
            term = rng.choice(SOC_PT[soc])
            d0 = rng.randint(1, 28)
            m = rng.randint(0, 11)
            start = f"{d0:02d}{MONTHS[m]}2025"
            end = "" if rng.random() < .15 else f"{min(28, d0 + rng.randint(0, 14)):02d}{MONTHS[m]}2025"
            first = e == 0
            rows.append(Row([arm if first else "", subj if first else "", dem if first else "",
                             f"{term} ({soc.split(' ')[0]})", start, end or "Ongoing",
                             rng.choice(SEVERITY), rng.choice(RELATION), rng.choice(OUTCOME)],
                            spacer_before=first and s > 0))
        rows[-1].keep_next = False
    hdr = [[("Treatment", 1), ("Subject ID", 1), ("Age/Sex/Race", 1), ("Adverse Event\n(Preferred Term (SOC))", 1),
            ("Start Date", 1), ("End Date", 1), ("Severity", 1), ("Relationship", 1), ("Outcome", 1)]]
    fn = ["Age/Sex/Race: M = Male, F = Female; W = White, B = Black, A = Asian, O = Other.",
          "Relationship = investigator assessed relationship to study drug.",
          "Source: ADAE. SOC abbreviated to first word."]
    return TableSpec("Listing", number, "Listing of Adverse Events", ctx["pop"], hdr,
                     [1.5, 1.4, 1.1, 2.8, 1.1, 1.1, 1.0, 1.4, 1.7], ["left"] * 9, rows, fn, wide=True)


GENERATORS = [(gen_demographics, "14.1", 2), (gen_disposition, "14.1", 1), (gen_ae, "14.3", 3),
              (gen_efficacy, "14.2", 3), (gen_lab_shift, "14.3", 2), (gen_ae_listing, "16.2", 3)]


def load_json_tables(path):
    """Custom tables, e.g. converted from public TFL shells (CDISC pilot / PHUSE).
    JSON: [{"kind":"Table","number":"14.1.1","title":"...","population":"...",
            "header":["Col1","Col2",...] or [[["",1],["Group",2]], [["Col1",1],...]],
            "rows":[["a","b",...] or {"cells":[...],"indent":1,"bold":true}], "footnotes":["..."]}]"""
    specs = []
    for t in json.load(open(path, encoding="utf-8")):
        hdr = t["header"]
        if hdr and isinstance(hdr[0], str):
            hdr = [[(h, 1) for h in hdr]]
        else:
            hdr = [[(a, b) for a, b in lvl] for lvl in hdr]
        n = sum(s for _, s in hdr[-1])
        rows = [Row(r) if isinstance(r, list) else Row(**r) for r in t["rows"]]
        specs.append(TableSpec(t.get("kind", "Table"), t["number"], t["title"], t.get("population"), hdr,
                               t.get("weights", [2.5] + [1] * (n - 1)), t.get("aligns", ["left"] + ["center"] * (n - 1)),
                               rows, t.get("footnotes", []), t.get("wide", n > 7)))
    return specs


# --------------------------------------------------------------------------- ground truth markdown


def _clean(s):
    return " ".join(str(s).replace("|", "\\|").split())


def flatten_header(header, ncols):
    paths = [[] for _ in range(ncols)]
    for level in header:
        c = 0
        for text, span in level:
            t = _clean(text)
            for j in range(c, min(c + span, ncols)):
                if t and t not in paths[j]:
                    paths[j].append(t)
            c += span
    return [" / ".join(p) for p in paths]


def table_markdown(spec, md_indent=True, md_bold=False):
    n = spec.ncols
    head = flatten_header(spec.header, n)
    sep = {"left": ":---", "center": ":---:", "right": "---:"}
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(sep[a] for a in spec.aligns) + " |"]
    for r in spec.rows:
        cells = [_clean(c) for c in r.cells] + [""] * (n - len(r.cells))
        if cells[0]:
            if md_bold and r.bold:
                cells[0] = f"**{cells[0]}**"
            if md_indent and r.indent:
                cells[0] = NBSP * 2 * r.indent + cells[0]
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    if spec.footnotes:
        md += "\n\n" + "\n".join(spec.footnotes)
    return md


def caption_lines(spec, style):
    first = f"{spec.kind} {spec.number}"
    if style["title_style"] == "single":
        lines = [f"{first}: {spec.title}"]
    else:
        lines = [first, spec.title]
    if spec.population:
        lines.append(f"({spec.population})")
    return lines


# --------------------------------------------------------------------------- style


FONTS = {"courier": ("Courier", "Courier-Bold"), "helvetica": ("Helvetica", "Helvetica-Bold"),
         "times": ("Times-Roman", "Times-Bold")}


def make_style(rng, tables, doc_idx):
    fam = rng.choice(["courier", "courier", "helvetica", "times"])
    wide = any(t.wide or t.ncols > 7 for t in tables)
    land = wide or rng.random() < 0.5
    base = (letter if rng.random() < .6 else A4)
    page = landscape(base) if land else base
    fs = rng.choice([7, 7.5, 8, 8.5, 9]) if not land else rng.choice([7, 7.5, 8, 9])
    if fam == "courier":
        fs = min(fs, 8 if land else 7.5)
    proto = f"{rng.choice(['ABC', 'XYZ', 'CT', 'NVX', 'ONC', 'DM'])}-{rng.randint(100, 999)}"
    prog = rng.choice(["t_dm.sas", "t_ae_soc_pt.sas", "l_ae.sas", "t_eff.sas", "t_lb_shift.sas"])
    stamp = f"{rng.randint(1, 28):02d}{rng.choice(MONTHS)}202{rng.randint(4, 6)} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"
    repeat_fn = rng.random() < 0.5
    return {
        "page": page, "font": FONTS[fam][0], "bold": FONTS[fam][1], "fs": fs, "family": fam,
        "rules": rng.choice(["none", "tb", "tb", "header", "header", "grid" if rng.random() < .12 else "tb"]),
        "repeat_fn": repeat_fn, "fn_pin": True if repeat_fn else rng.random() < .5,
        "title_align": rng.choice(["center", "left"]), "title_style": rng.choice(["multi", "single"]),
        "cont_text": rng.choice(["(continued)", "(Cont'd)", "(cont.)", ""]),
        "page_mode": rng.choice(["global", "per_table"]),
        "page_pos": rng.choice(["hdr", "ftr"]),
        "hdr_rule": rng.random() < .5, "ftr_rule": rng.random() < .5,
        "watermark": rng.choice([None, None, "DRAFT", "CONFIDENTIAL", "FOR REVIEW ONLY", "PRELIMINARY", "SAMPLE"]),
        "wm_gray": rng.uniform(.82, .93), "wm_size": rng.choice([70, 90, 110]), "wm_angle": rng.choice([45, 35, 30, 0]),
        "signature": rng.random() < .45,
        "sponsor": rng.choice(SPONSORS), "proto": proto, "prog": prog, "stamp": stamp,
        "hdr_center": rng.choice(["", "CONFIDENTIAL", "Clinical Study Report", "DRAFT - Not for distribution"]),
        "ftr_path": rng.choice([f"/stat/{proto.lower()}/prod/tfl/{prog}", f"Program: {prog}", f"C:\\{proto}\\output\\{prog}"]),
        "col_pad": rng.choice([3, 4, 5]), "rows_zebra": False, "sign_date": f"{rng.randint(1, 28):02d}-{rng.choice(MONTHS).title()}-2025",
        "names": rng.sample(["J. Smith", "A. Kumar", "L. Chen", "M. Rossi", "P. Novak", "S. Okafor"], 2),
    }


# --------------------------------------------------------------------------- layout + rendering


def wrap(text, font, fs, width):
    out = []
    for para in str(text).split("\n"):
        lead = len(para) - len(para.lstrip(" "))
        lines = simpleSplit(para.strip(), font, fs, max(width, 10)) or [""]
        if lead:
            lines[0] = " " * lead + lines[0]
        out += lines
    return out


class Geo:
    def __init__(self, style, spec):
        self.W, self.H = style["page"]
        self.mt, self.mb = 62, 60
        self.L, self.R = 40, self.W - 40
        self.fs = style["fs"]
        self.lead = self.fs * 1.25
        w = sum(spec.weights)
        usable = self.R - self.L
        self.edges = [self.L]
        for x in spec.weights:
            self.edges.append(self.edges[-1] + usable * x / w)
        self.top_body = self.H - self.mt
        self.bot_body = self.mb


def paginate(spec, style, with_sig):
    g = Geo(style, spec)
    fs, lead, font, pad = g.fs, g.lead, style["font"], style["col_pad"]
    cw = [g.edges[i + 1] - g.edges[i] for i in range(spec.ncols)]
    ind = fs * 1.0

    def cell_lines(r, j, bold):
        f = style["bold"] if bold else font
        w = cw[j] - 2 * pad - (r.indent * ind if j == 0 else 0)
        return wrap(r.cells[j] if j < len(r.cells) else "", f, fs, w)

    def row_h(r):
        n = max(len(cell_lines(r, j, r.bold)) for j in range(spec.ncols))
        return n * lead + 3

    # header geometry
    hdr_levels = []
    for lvl in spec.header:
        c, nmax = 0, 1
        for text, span in lvl:
            w = g.edges[c + span] - g.edges[c] - 2 * pad
            nmax = max(nmax, len(wrap(text, style["bold"], fs, w)))
            c += span
        hdr_levels.append(nmax * lead + 4)
    hdr_h = sum(hdr_levels) + 6
    t_lines = caption_lines(spec, style)
    title_h = len(t_lines) * (fs + 3) + 12
    fn_lines = []
    for f in spec.footnotes:
        fn_lines += wrap(f, font, fs, g.R - g.L)
    fn_h = (len(fn_lines) * lead + 10) if fn_lines else 0
    sig_h = 78 if with_sig else 0
    total_h = g.top_body - g.bot_body
    heights = [row_h(r) for r in spec.rows]
    sp = lead * 0.7

    def rh(i, first):
        return heights[i] + (sp if (spec.rows[i].spacer_before and not first) else 0)

    pages, i, n = [], 0, len(spec.rows)
    while i < n:
        avail_last = total_h - title_h - hdr_h - fn_h - sig_h - 6
        need = sum(rh(k, k == i) for k in range(i, n))
        if need <= avail_last:
            pages.append((i, n)); break
        avail = total_h - title_h - hdr_h - (fn_h if style["repeat_fn"] else 0) - 6
        j, used = i, 0
        while j < n and used + rh(j, j == i) <= avail:
            used += rh(j, j == i); j += 1
        if j == n:   # would swallow everything but signature/footnote does not fit -> push last row
            j = n - 1
        while j > i + 1 and spec.rows[j - 1].keep_next:
            j -= 1
        j = max(j, i + 1)
        pages.append((i, j)); i = j
    return {"geo": g, "pages": pages, "heights": heights, "hdr_levels": hdr_levels, "hdr_h": hdr_h,
            "t_lines": t_lines, "fn_lines": fn_lines, "fn_h": fn_h, "sig_h": sig_h, "cw": cw, "ind": ind,
            "title_h": title_h, "sp": sp}


class Page:
    """Draws one PDF page and records element boxes."""

    def __init__(self, c, style, rng, W, H):
        self.c, self.s, self.rng, self.W, self.H, self.els = c, style, rng, W, H, []

    def emit(self, role, x0, y0, x1, y1, text=None, **kw):
        # input in reportlab coords (origin bottom-left) -> record top-left origin
        d = {"role": role, "bbox": [round(x0, 1), round(self.H - y1, 1), round(x1, 1), round(self.H - y0, 1)]}
        if text is not None:
            d["text"] = text
        d.update(kw)
        self.els.append(d)

    def text(self, x, y, s, role=None, bold=False, size=None, align="left", font=None, **kw):
        c = self.c
        f = font or (self.s["bold"] if bold else self.s["font"])
        size = size or self.s["fs"]
        w = stringWidth(s, f, size)
        if align == "center":
            x -= w / 2
        elif align == "right":
            x -= w
        c.setFont(f, size)
        c.drawString(x, y, s)
        if role and s.strip():
            self.emit(role, x, y - size * .22, x + w, y + size * .85, s, **kw)
        return w


def scribble(c, x, y, w, rng):
    p = c.beginPath()
    p.moveTo(x, y)
    n, step, cx = rng.randint(6, 10), w / 9, x
    for _ in range(n):
        p.curveTo(cx + step * .3, y + rng.uniform(-3, 20), cx + step * .7, y + rng.uniform(-8, 16),
                  cx + step, y + rng.uniform(-2, 8))
        cx += step
    c.setLineWidth(rng.uniform(.8, 1.4))
    c.drawPath(p, stroke=1, fill=0)
    return x, y - 8, min(cx, x + w * 1.1), y + 22


def draw_furniture(pg, style, pageno, total, g):
    s, c = style, pg.c
    fs = s["fs"]
    c.setFillGray(0)
    y0 = g.H - 32
    pg.text(g.L, y0, s["sponsor"], "header")
    pg.text(g.L, y0 - fs * 1.3, f"Protocol: {s['proto']}", "header")
    if s["hdr_center"]:
        pg.text(g.W / 2, y0, s["hdr_center"], "header", bold=True, align="center")
    page_txt = f"Page {pageno} of {total}"
    if s["page_pos"] == "hdr":
        pg.text(g.R, y0, page_txt, "header", align="right")
        pg.text(g.R, y0 - fs * 1.3, f"Database lock: {s['stamp'][:9]}", "header", align="right")
    if s["hdr_rule"]:
        c.setLineWidth(.5); c.line(g.L, y0 - fs * 1.3 - 5, g.R, y0 - fs * 1.3 - 5)
    y1 = 30
    pg.text(g.L, y1, s["ftr_path"], "footer")
    pg.text(g.R, y1, f"Run: {s['stamp']}", "footer", align="right")
    if s["page_pos"] == "ftr":
        pg.text(g.W / 2, y1 - fs * 1.3, page_txt, "footer", align="center")
    if s["ftr_rule"]:
        c.setLineWidth(.5); c.line(g.L, y1 + fs + 4, g.R, y1 + fs + 4)


def draw_watermark(pg, style, g):
    if not style["watermark"]:
        return
    c = pg.c
    c.saveState()
    c.setFillGray(style["wm_gray"])
    c.setFont("Helvetica-Bold", style["wm_size"])
    ang = style["wm_angle"]
    c.translate(g.W / 2, g.H / 2)
    c.rotate(ang)
    c.drawCentredString(0, -style["wm_size"] * .3, style["watermark"])
    c.restoreState()
    w = stringWidth(style["watermark"], "Helvetica-Bold", style["wm_size"]) / 2
    h = style["wm_size"] * .4
    a = math.radians(ang)
    xs = [g.W / 2 + dx * math.cos(a) - dy * math.sin(a) for dx in (-w, w) for dy in (-h, h)]
    ys = [g.H / 2 + dx * math.sin(a) + dy * math.cos(a) for dx in (-w, w) for dy in (-h, h)]
    pg.emit("watermark", min(xs), min(ys), max(xs), max(ys), style["watermark"])


def draw_signature(pg, style, g, y_bottom):
    c, rng = pg.c, pg.rng
    xs = [g.L + 10, g.L + (g.R - g.L) * .55]
    labels = ["Prepared by", "Approved by"]
    for k in range(2):
        x = xs[k]
        c.setFillGray(0)
        pg.text(x, y_bottom + 42, labels[k] + ":", None, size=style["fs"])
        c.setStrokeColorRGB(.1, .1, .45)
        bx0, by0, bx1, by1 = scribble(c, x + 62, y_bottom + 44, 90, rng)
        c.setStrokeGray(0)
        c.setLineWidth(.5)
        c.line(x + 55, y_bottom + 42, x + 175, y_bottom + 42)
        c.setFillGray(0)
        pg.text(x + 55, y_bottom + 31, style["names"][k], None, size=style["fs"] - .5)
        pg.text(x + 185, y_bottom + 42, "Date: " + style["sign_date"], None, size=style["fs"])
        pg.emit("signature", x, y_bottom + 28, x + 270, max(by1, y_bottom + 52), f"{labels[k]}: {style['names'][k]}")


def draw_table_page(pg, spec, style, L, pno, total, first, last, ci, ntab_pages):
    g, c, s = L["geo"], pg.c, style
    fs, lead, pad = g.fs, g.lead, s["col_pad"]
    draw_watermark(pg, s, g)
    draw_furniture(pg, s, pno, total, g)
    c.setFillGray(0)
    # titles
    y = g.top_body
    lines = list(L["t_lines"])
    if not first and s["cont_text"]:
        lines[-1] = lines[-1] + " " + s["cont_text"]
    for ln in lines:
        y -= fs + 3
        if s["title_align"] == "center":
            pg.text((g.L + g.R) / 2, y, ln, "caption", bold=True, align="center", size=fs + 1)
        else:
            pg.text(g.L, y, ln, "caption", bold=True, size=fs + 1)
    y -= 12
    t_top = y
    grid = s["rules"] == "grid"
    if s["rules"] in ("tb", "grid"):
        c.setLineWidth(.8); c.line(g.L, y, g.R, y)
    y -= 2
    # header levels
    n_lv = len(spec.header)
    for li, lvl in enumerate(spec.header):
        col = 0
        h = L["hdr_levels"][li]
        for text, span in lvl:
            x0, x1 = g.edges[col], g.edges[col + span]
            lines = wrap(text, s["bold"], fs, x1 - x0 - 2 * pad) if text else []
            for k, ln in enumerate(lines):
                yy = y - fs - k * lead - 1
                if col == 0:
                    pg.text(x0 + pad, yy, ln, None, bold=True)
                elif span > 1 or spec.aligns[col] == "center":
                    pg.text((x0 + x1) / 2, yy, ln, None, bold=True, align="center")
                elif spec.aligns[col] == "right":
                    pg.text(x1 - pad, yy, ln, None, bold=True, align="right")
                else:
                    pg.text(x0 + pad, yy, ln, None, bold=True)
            if span > 1 and text and s["rules"] != "none":
                c.setLineWidth(.5); c.line(x0 + 3, y - h + 1, x1 - 3, y - h + 1)
            col += span
        y -= h
    y -= 3
    if s["rules"] in ("tb", "header", "grid"):
        c.setLineWidth(.8); c.line(g.L, y, g.R, y)
    y -= 3
    # rows
    a, b = ci
    row_ys = []
    for i in range(a, b):
        r = spec.rows[i]
        if r.spacer_before and i != a:
            y -= L["sp"]
        f = s["bold"] if r.bold else s["font"]
        row_top = y
        for j in range(spec.ncols):
            txt = r.cells[j] if j < len(r.cells) else ""
            w = g.edges[j + 1] - g.edges[j] - 2 * pad - (r.indent * L["ind"] if j == 0 else 0)
            for k, ln in enumerate(wrap(txt, f, fs, w)):
                yy = y - fs - 1.5 - k * lead
                if j == 0:
                    pg.text(g.L + pad + r.indent * L["ind"], yy, ln, None, bold=r.bold)
                else:
                    al = spec.aligns[j]
                    xx = {"left": g.edges[j] + pad, "center": (g.edges[j] + g.edges[j + 1]) / 2, "right": g.edges[j + 1] - pad}[al]
                    pg.text(xx, yy, ln, None, bold=r.bold, align=al)
        y -= L["heights"][i]
        row_ys.append(y)
        if grid:
            c.setLineWidth(.3); c.line(g.L, y, g.R, y)
    y -= 2
    if grid:
        for x in g.edges:
            c.setLineWidth(.3); c.line(x, t_top, x, y)
    if s["rules"] in ("tb", "grid"):
        c.setLineWidth(.8); c.line(g.L, y, g.R, y)
    pg.emit("table", g.L, y, g.R, t_top, table_id=spec.number, part=f"{pno}/{ntab_pages}")
    # footnotes
    show_fn = last or s["repeat_fn"]
    sig_here = last and L["sig_h"] > 0
    if show_fn and L["fn_lines"]:
        if s["fn_pin"]:
            fy = g.bot_body + (L["sig_h"] if sig_here else 0) + L["fn_h"] - 4
        else:
            fy = y - 6 - fs
        fy_start = fy
        if s["rules"] != "none" or s["fn_pin"]:
            c.setLineWidth(.4); c.line(g.L, fy + fs + 1, g.L + (g.R - g.L) * (.25 if s["rules"] == "none" else 1), fy + fs + 1)
        for ln in L["fn_lines"]:
            pg.text(g.L, fy - 2, ln, "footnote")
            fy -= lead
    if sig_here:
        draw_signature(pg, s, g, g.bot_body)


def render_pdf(path, specs, style, rng, with_sig_last=True):
    W, H = style["page"]
    c = canvas.Canvas(path, pagesize=(W, H))
    layouts = [paginate(t, style, with_sig_last and style["signature"] and ti == len(specs) - 1) for ti, t in enumerate(specs)]
    total_all = sum(len(L["pages"]) for L in layouts)
    page_no = 0
    page_els, gt = [], {}
    for t, L in zip(specs, layouts):
        n = len(L["pages"])
        for pi, rng_rows in enumerate(L["pages"]):
            page_no += 1
            pg = Page(c, style, rng, W, H)
            pno, tot = (page_no, total_all) if style["page_mode"] == "global" else (pi + 1, n)
            draw_table_page(pg, t, style, L, pno, tot, pi == 0, pi == n - 1, rng_rows, n)
            c.showPage()
            a, b = rng_rows
            last = pi == n - 1
            sub = replace(t, rows=t.rows[a:b], footnotes=t.footnotes if (last or style["repeat_fn"]) else [])
            page_els.append({"page": page_no, "width": W, "height": H, "elements": pg.els,
                             "caption": " ".join(caption_lines(t, style)), "page_in_table": pi + 1, "n_pages": n,
                             "continued": pi > 0, "has_footnotes": bool(sub.footnotes),
                             "markdown": table_markdown(sub, MD_OPTS["indent"], MD_OPTS["bold"])})
    c.save()
    return page_els


# --------------------------------------------------------------------------- main


def build_tables(rng, args, custom):
    if custom:
        k = min(len(custom), rng.randint(args.min_tables, args.max_tables))
        return rng.sample(custom, k)
    ctx = make_ctx(rng)
    k = rng.randint(args.min_tables, args.max_tables)
    out, used = [], set()
    for _ in range(k):
        fn, sec, w = rng.choices(GENERATORS, weights=[g[2] for g in GENERATORS])[0]
        num = f"{sec}.{rng.randint(1, 9)}"
        if num in used:
            continue
        used.add(num)
        out.append(fn(rng, ctx, num))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tfl_data")
    ap.add_argument("--num-docs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-tables", type=int, default=1)
    ap.add_argument("--max-tables", type=int, default=3)
    ap.add_argument("--from-json", help="custom table specs (see load_json_tables docstring)")
    ap.add_argument("--render", action="store_true", help="also write PNG page images (needs PyMuPDF)")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--md-bold", action="store_true", help="wrap bold row labels in **..**")
    ap.add_argument("--md-no-indent", action="store_true", help="drop hierarchy indentation (NBSP) in markdown")
    args = ap.parse_args()
    MD_OPTS.update(indent=not args.md_no_indent, bold=args.md_bold)

    for d in ("pdfs", "labels", "layout") + (("images",) if args.render else ()):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    custom = load_json_tables(args.from_json) if args.from_json else None
    manifest = open(os.path.join(args.out, "dataset.jsonl"), "w", encoding="utf-8")
    pages_out = open(os.path.join(args.out, "dataset_pages.jsonl"), "w", encoding="utf-8")
    fitz = None
    if args.render:
        import fitz

    for d in range(args.num_docs):
        rng = random.Random(args.seed * 100003 + d)
        specs = build_tables(rng, args, custom)
        if not specs:
            continue
        style = make_style(rng, specs, d)
        doc_id = f"doc_{d:05d}"
        pdf_path = os.path.join(args.out, "pdfs", doc_id + ".pdf")
        pages = render_pdf(pdf_path, specs, style, rng)
        target = {}
        for t in specs:
            key = " ".join(caption_lines(t, style))
            target[key] = table_markdown(t, not args.md_no_indent, args.md_bold)
        json.dump(target, open(os.path.join(args.out, "labels", doc_id + ".json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        meta = {"style": {k: v for k, v in style.items() if k not in ("page",)}, "page_size": list(style["page"]), "pages": pages}
        json.dump(meta, open(os.path.join(args.out, "layout", doc_id + ".json"), "w", encoding="utf-8"), indent=1)
        imgs = []
        if fitz:
            pdf = fitz.open(pdf_path)
            for i, p in enumerate(pdf):
                ip = os.path.join(args.out, "images", f"{doc_id}_p{i + 1}.png")
                p.get_pixmap(dpi=args.dpi).save(ip)
                imgs.append(os.path.relpath(ip, args.out).replace("\\", "/"))
        for pi, pm in enumerate(pages):
            pages_out.write(json.dumps({"id": f"{doc_id}_p{pi + 1}", "doc": doc_id, "pdf": f"pdfs/{doc_id}.pdf", "page": pi,
                                        "image": imgs[pi] if imgs else None, "caption": pm["caption"],
                                        "continued": pm["continued"], "page_in_table": pm["page_in_table"],
                                        "n_pages": pm["n_pages"], "target_markdown": pm["markdown"]}, ensure_ascii=False) + "\n")
        manifest.write(json.dumps({"id": doc_id, "pdf": f"pdfs/{doc_id}.pdf", "images": imgs, "layout": f"layout/{doc_id}.json",
                                   "target": target}, ensure_ascii=False) + "\n")
        print(f"{doc_id}: {len(specs)} output(s), {len(pages)} page(s)")
    manifest.close()
    pages_out.close()


if __name__ == "__main__":
    main()
