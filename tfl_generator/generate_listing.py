"""SAS-style (fixed-width) TFL pages: the layouts the main generator lacks.

Stresses exact column placement: blank cells, "0" without percentage, count + [events] sub-columns, p-value
columns left empty on some rows, wrapped labels with an outdented second line, stacked multi-line headers.
Writes images/sas_*.png (or images_scan/sas_*.jpg) and dataset_pages_sas.jsonl with the same fields as the
main dataset.  Usage: python generate_listing.py --data ../tfl_data --num-docs 600
"""
import argparse, io, json, os, random, textwrap

import pymupdf
from PIL import Image, ImageFilter

NB = "\u00a0"
SOC = {
    "CARDIAC DISORDERS": ["SINUS BRADYCARDIA", "MYOCARDIAL INFARCTION", "ATRIAL FIBRILLATION", "PALPITATIONS",
                          "SUPRAVENTRICULAR EXTRASYSTOLES", "ATRIOVENTRICULAR BLOCK SECOND DEGREE",
                          "BUNDLE BRANCH BLOCK RIGHT", "VENTRICULAR HYPERTROPHY", "TACHYCARDIA"],
    "GASTROINTESTINAL DISORDERS": ["NAUSEA", "DIARRHOEA", "VOMITING", "ABDOMINAL PAIN", "DYSPEPSIA",
                                   "GASTROOESOPHAGEAL REFLUX DISEASE", "STOMACH DISCOMFORT", "CONSTIPATION"],
    "NERVOUS SYSTEM DISORDERS": ["DIZZINESS", "HEADACHE", "SYNCOPE", "SOMNOLENCE", "TRANSIENT ISCHAEMIC ATTACK",
                                 "COMPLEX PARTIAL SEIZURES", "BALANCE DISORDER", "AMNESIA"],
    "SKIN AND SUBCUTANEOUS TISSUE DISORDERS": ["PRURITUS", "ERYTHEMA", "RASH", "HYPERHIDROSIS", "SKIN IRRITATION",
                                               "RASH MACULO-PAPULAR", "URTICARIA", "DERMATITIS CONTACT"],
    "GENERAL DISORDERS AND ADMINISTRATION SITE CONDITIONS": ["FATIGUE", "APPLICATION SITE PRURITUS", "PYREXIA",
                                                             "APPLICATION SITE VESICLES", "OEDEMA PERIPHERAL"],
    "INFECTIONS AND INFESTATIONS": ["NASOPHARYNGITIS", "UPPER RESPIRATORY TRACT INFECTION", "INFLUENZA",
                                    "URINARY TRACT INFECTION", "LOWER RESPIRATORY TRACT INFECTION", "CYSTITIS"],
    "PSYCHIATRIC DISORDERS": ["CONFUSIONAL STATE", "AGITATION", "INSOMNIA", "ANXIETY", "HALLUCINATION, VISUAL"],
    "EYE DISORDERS": ["VISION BLURRED", "EYE ALLERGY", "CONJUNCTIVITIS", "DRY EYE"],
    "EAR AND LABYRINTH DISORDERS": ["VERTIGO", "CERUMEN IMPACTION", "EAR PAIN", "TINNITUS"],
    "CONGENITAL, FAMILIAL AND GENETIC DISORDERS": ["VENTRICULAR SEPTAL DEFECT", "PHIMOSIS"],
}
ARMS = [["Placebo", "Xanomeline Low", "Xanomeline High"], ["Placebo", "Drug 10 mg", "Drug 20 mg"],
        ["Placebo", "Active"], ["Vehicle", "Low Dose", "Mid Dose", "High Dose"], ["Comparator", "Test Product"],
        ["Cohort A", "Cohort B", "Cohort C"]]
TITLES = ["Incidence of Treatment Emergent Adverse Events by Treatment Group",
          "Incidence of Treatment Emergent Serious Adverse Events by Treatment Group",
          "Adverse Events Related to Study Drug by System Organ Class",
          "Summary of Treatment Emergent Adverse Events", "Adverse Events Leading to Discontinuation"]
NOTES = ["Treatment emergent events are defined as events which start on or after the start of treatment.",
         "Adverse events are coded using MedDRA.",
         "Percentages are based on the number of subjects in the safety population within each treatment group.",
         "P-values are based on Fisher's Exact test for the comparison of placebo versus each active treatment group.",
         "An asterisk is appended to p-values that are less than 0.15.",
         "The column [AE] represents the total number of times an event was recorded.",
         "Subjects are counted once within each system organ class and preferred term."]


def cell(rng, n_arm, hi):
    """(n(%), [events]) for one arm; small counts and zeros are common, as in real AE tables."""
    k = 0 if rng.random() < 0.35 else rng.randint(1, max(1, hi))
    if k == 0:
        return "0", ""
    pct = f"{100 * k / n_arm:.1f}%"
    return f"{k} ({pct:>5})", f"[{k + (rng.randint(0, k) if rng.random() < .5 else 0)}]"


def pval(rng, a, b):
    if a == "0" and b == "0":
        return ""
    r = rng.random()
    if r < 0.45:
        return ">0.99"
    p = rng.random() ** 2
    return f"{p:.3f}" + ("*" if p < 0.15 else "")


def make_doc(rng, di):
    arms = rng.choice(ARMS)
    ns = [rng.randint(24, 320) for _ in arms]
    events = rng.random() < 0.75
    pv = len(arms) > 1 and len(arms) <= 3 and rng.random() < 0.7
    title = rng.choice(TITLES)
    number = f"Table 14-{rng.randint(1, 7)}.{rng.randint(1, 30):02d}"
    rows = []
    for soc in rng.sample(list(SOC), rng.randint(3, 7)):
        for term, indent in [(soc, 0)] + [(t, 1) for t in rng.sample(SOC[soc], rng.randint(1, len(SOC[soc])))]:
            if rng.random() < 0.25:
                term, indent = term.title() if rng.random() < .2 else term, indent
            cells = [cell(rng, n, n // (3 if indent == 0 else 8)) for n in ns]
            ps = [pval(rng, cells[0][0], c[0]) for c in cells[1:]] if pv else []
            rows.append((term, indent, cells, ps))
        rows.append(None)
    return dict(id=f"sas_{di:05d}", arms=arms, ns=ns, events=events, pv=pv, title=title, number=number, rows=rows,
                notes=rng.sample(NOTES, rng.randint(1, 5)), style=dict(
                    fs=rng.choice([7.5, 8, 8.5, 9]), label_w=rng.randint(24, 40), gap=rng.randint(2, 5),
                    italic=rng.random() < .5, per_page=rng.randint(14, 30), proto=f"STUDY{rng.randint(100, 999)}"))


def columns(d):
    """Leaf columns: (width in characters, header parts top->bottom, markdown name)."""
    cols = []
    for a, n in zip(d["arms"], d["ns"]):
        group = f"{a} (N={n})"
        cols.append((12, group, "n(%)"))
        if d["events"]:
            cols.append((6, group, "[AEs]"))
    if d["pv"]:
        for a in d["arms"][1:]:
            short = a.split()[-2] + " " + a.split()[-1] if a.endswith("Dose") or a.endswith("mg") else a.split()[-1]
            cols.append((9, "Fisher's Exact p-values", f"{d['arms'][0]} vs. {short}"))
    return cols


def render(d, page_rows, pageno, total):
    st = d["style"]
    fs, cw = st["fs"], st["fs"] * 0.6
    cols = columns(d)
    widths = [st["label_w"]] + [c[0] for c in cols]
    xs, x = [], 0
    for w in widths:
        xs.append(x)
        x += w + (st["gap"] if len(xs) == 1 else 1 if len(xs) < len(widths) else 0)
    W = max(792, x * cw + 80)
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=612)
    left = (W - x * cw) / 2
    bold, ital = ("cobi", "coit") if st["italic"] else ("cobo", "cour")
    lead = fs * 1.2

    def put(col_x, y, s, font="cour"):
        page.insert_text((left + col_x * cw, y), s, fontname=font, fontsize=fs)

    def centre(a, b, y, s, font):
        put((a + b) / 2 - len(s) / 2, y, s, font)

    y = 54
    put(0, y, f"Protocol: {st['proto']}", bold)
    put(x - 16, y, f"Page {pageno:>2} of {total}", bold)
    put(0, y + lead, "Population: Safety", bold)
    y += 2.4 * lead
    centre(0, x, y, d["number"], bold)
    centre(0, x, y + lead, d["title"], bold)
    y += 3 * lead
    # stacked headers: group labels, then sub-labels
    groups = {}
    for i, (w, g, _) in enumerate(cols, 1):
        groups.setdefault(g, []).append(i)
    for g, idx in groups.items():
        a, b = xs[idx[0]], xs[idx[-1]] + widths[idx[-1]]
        if g.startswith("Fisher"):
            centre(a, b, y, "Fisher's Exact", bold); centre(a, b, y + lead, "p-values", bold)
        else:
            name, n = g.rsplit(" (", 1)
            centre(a, b, y, name, bold); centre(a, b, y + lead, "(" + n, bold)
    y += 2 * lead
    for i, (w, g, sub) in enumerate(cols, 1):
        parts = sub.split(" vs. ") if " vs. " in sub else None
        lines = [parts[0], "vs.", parts[1]] if parts else ["", "", sub]
        for k, s in enumerate(lines):
            centre(xs[i], xs[i] + widths[i], y + k * lead, s, bold)
    centre(0, st["label_w"], y + lead, "System Organ Class/", bold)
    centre(0, st["label_w"], y + 2 * lead, "Preferred Term", bold)
    y += 2 * lead + 3
    page.draw_line((left, y), (left + x * cw, y), width=0.6)
    y += 1.5 * lead
    md_rows = []
    for r in page_rows:
        if r is None:
            y += lead
            continue
        term, indent, cells, ps = r
        pieces = textwrap.wrap(term, st["label_w"] - 2 * indent) or [term]
        put(2 * indent, y, pieces[0])
        values = []
        for npc, ev in cells:
            values.append(npc)
            if d["events"]:
                values.append(ev)
        values += ps
        for i, v in enumerate(values, 1):
            if not v:
                continue
            if "(" in v:      # SAS right-aligns the count, so "2" and "12" end in the same place
                k = v.index(" (")
                put(xs[i] + 3 - k, y, v)
            elif v == "0":
                put(xs[i] + 2, y, v)
            else:
                put(xs[i] + 1, y, v)
        for extra in pieces[1:]:   # wrapped label: second line starts at the margin
            y += lead
            put(0, y, extra)
        md_rows.append([NB * 2 * indent + term] + values)
        y += lead
    y += 1.5 * lead
    notes = []
    for n in d["notes"]:
        for line in textwrap.wrap(f"Note:  {n}", int(x)):
            put(0, y, line, ital); y += lead
        notes.append(f"Note: {n}")
    put(0, y, f"Source: C:\\{st['proto'].lower()}\\programs\\ae{rng_tag(d)}.sas", ital)
    names = ["System Organ Class/ Preferred Term"] + [f"{g} / {s}" if s != "n(%)" or d["events"] else g
                                                     for _, g, s in cols]
    md = ["| " + " | ".join(names) + " |", "| :--- |" + " :---: |" * len(cols)]
    md += ["| " + " | ".join(r) + " |" for r in md_rows]
    return doc, "\n".join(md) + "\n\n" + "\n".join(notes)


def rng_tag(d):
    return d["id"][-3:]


def scanify(img, rng):
    img = img.rotate(rng.uniform(-0.8, 0.8), resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.8)))
    noise = Image.effect_noise(img.size, rng.uniform(8, 22)).convert("RGB")
    img = Image.blend(img, noise, rng.uniform(0.04, 0.10))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=rng.randint(45, 85))
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../tfl_data")
    ap.add_argument("--num-docs", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(f"{a.data}/images", exist_ok=True); os.makedirs(f"{a.data}/images_scan", exist_ok=True)
    out, n_pages = open(f"{a.data}/dataset_pages_sas.jsonl", "w"), 0
    for di in range(a.num_docs):
        d = make_doc(rng, di)
        chunks, cur = [], []
        for r in d["rows"]:
            cur.append(r)
            if len(cur) >= d["style"]["per_page"]:
                chunks.append(cur); cur = []
        if any(r is not None for r in cur):
            chunks.append(cur)
        for p, chunk in enumerate(chunks[:3]):
            doc, md = render(d, chunk, p + 1, len(chunks))
            pix = doc[0].get_pixmap(dpi=150)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            scanned = rng.random() < 0.6
            rel = f"images_scan/{d['id']}_p{p + 1}.jpg" if scanned else f"images/{d['id']}_p{p + 1}.png"
            (scanify(img, rng) if scanned else img).save(f"{a.data}/{rel}")
            out.write(json.dumps(dict(doc=d["id"], image=rel, caption=f"{d['number']} {d['title']}",
                                      continued=p > 0, target_markdown=md, scanned=scanned)) + "\n")
            n_pages += 1
    print(f"docs={a.num_docs} pages={n_pages}")


if __name__ == "__main__":
    main()
