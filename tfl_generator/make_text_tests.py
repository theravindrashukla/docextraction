"""Synthetic PDFs for the TEXT thread: changing footers, watermarks/stamps/junk, two columns, formatting.
python make_text_tests.py  -> ../real_test/plan_runs/text_synth/*.pdf and truth json"""
import json, math, os, random, io
import pymupdf
from PIL import Image, ImageDraw, ImageFont

OUT = "../real_test/plan_runs/text_synth"
os.makedirs(OUT, exist_ok=True)
random.seed(7)
LOREM = ("The study enrolled adult participants who met the inclusion criteria and received the assigned treatment for twelve weeks. "
         "Safety was assessed at every visit and adverse events were coded using the current dictionary. Efficacy was analysed in the "
         "intent to treat population using a mixed model for repeated measures with treatment and visit as fixed effects. ").split()


def para(n, seed):
    r = random.Random(seed)
    return " ".join(r.choice(LOREM) for _ in range(n))


def wrap(page, text, x, y, w, size=10, font="helv", color=(0, 0, 0), lead=1.25):
    rc = pymupdf.Rect(x, y, x + w, y + 400)
    words, line, lines = text.split(), "", []
    for wd in words:
        t = (line + " " + wd).strip()
        if pymupdf.get_text_length(t, font, size) > w:
            lines.append(line); line = wd
        else:
            line = t
    lines.append(line)
    for i, l in enumerate(lines):
        page.insert_text((x, y + size + i * size * lead), l, fontname=font, fontsize=size, color=color)
    return y + (len(lines)) * size * lead


# ---------------------------------------------------------------- A: changing headers and footers
def doc_footers():
    d = pymupdf.open(); truth = []
    n = 12
    for i in range(n):
        p = d.new_page(width=595, height=842)
        # header: constant text plus a changing version stamp and subject
        p.insert_text((50, 40), "Study XYZ-301 - Confidential", fontname="helv", fontsize=8)
        p.insert_text((400, 40), f"Subject {1000 + 7 * i}-{random.randint(10, 99):02d}  Visit {i % 4 + 1}", fontname="helv", fontsize=8)
        p.insert_text((50, 800), f"Protocol ABC-123 | Listing 16.2.{i + 1} | Printed {12 + i % 3}DEC2026 {10 + i}:{random.randint(10, 59)}", fontname="helv", fontsize=8)
        p.insert_text((480, 800), f"Page {i + 1} of {n}", fontname="helv", fontsize=8)
        p.insert_text((50, 815), f"Source: /prod/study/xyz301/output/l_{i + 1:03d}.sas", fontname="helv", fontsize=7)
        p.insert_text((50, 90), f"{i + 1}. Section number {i + 1} heading", fontname="hebo", fontsize=14)
        wrap(p, para(120, i), 50, 105, 495)
        truth.append(f"{i + 1}. Section number {i + 1} heading")
    d.save(f"{OUT}/footers.pdf")
    json.dump(dict(headings=truth, forbid=["Study XYZ", "Protocol ABC", "Printed", "Subject", "Page ", "Source:", "Listing 16"]), open(f"{OUT}/footers.json", "w"))


# ---------------------------------------------------------------- B: watermarks, stamps, junk (over text and over a table)
def png_bytes(img):
    b = io.BytesIO(); img.save(b, "PNG"); return b.getvalue()


def doc_junk(kind):
    d = pymupdf.open(); truth = dict(body=[], table=[], forbid=[])
    for i in range(6):
        p = d.new_page(width=595, height=842)
        p.insert_text((50, 70), f"{i + 1}. Results part {i + 1}", fontname="hebo", fontsize=14)
        end = wrap(p, para(70, 100 + i), 50, 85, 495)
        truth["body"].append(f"{i + 1}. Results part {i + 1}")
        # a small ruled table
        y0 = end + 20
        rows = [["Arm", "N", "Mean"], ["Placebo", str(80 + i), f"{5.1 + i / 10:.1f}"], ["Active", str(78 + i), f"{7.4 + i / 10:.1f}"]]
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                p.insert_text((60 + c * 120, y0 + 14 + r * 20), v, fontname="helv", fontsize=10)
        for r in range(4):
            p.draw_line((50, y0 + r * 20), (410, y0 + r * 20), width=0.6)
        for c in range(4):
            p.draw_line((50 + c * 120, y0), (50 + c * 120, y0 + 60), width=0.6)
        truth["table"].append(rows)
        end2 = wrap(p, para(60, 200 + i), 50, y0 + 90, 495)
        if kind == "diagonal":                       # big light diagonal text over everything
            p.insert_text((90, 650), "DRAFT", fontname="hebo", fontsize=130, color=(0.85, 0.85, 0.85),
                          morph=(pymupdf.Point(90, 650), pymupdf.Matrix(1, 1).prerotate(40)))
            truth["forbid"] = ["DRAFT"]
        elif kind == "lightbig":                     # big horizontal light grey text
            p.insert_text((70, 450), "CONFIDENTIAL", fontname="hebo", fontsize=72, color=(0.88, 0.88, 0.88))
            truth["forbid"] = ["CONFIDENTIAL"]
        elif kind == "imagewm":                      # picture watermark: faint text drawn into an image, same on every page
            im = Image.new("RGBA", (500, 200), (255, 255, 255, 0))
            ImageDraw.Draw(im).text((20, 60), "SAMPLE COPY", fill=(150, 150, 150, 90), font=ImageFont.load_default(size=70))
            p.insert_image(pymupdf.Rect(60, 300, 540, 492), stream=png_bytes(im), overlay=True)
        elif kind == "signature":                    # a hand drawn signature image that differs on every page
            im = Image.new("RGBA", (260, 90), (255, 255, 255, 0)); dr = ImageDraw.Draw(im)
            pts = [(10 + k * 10, 45 + int(30 * math.sin(k / 2 + i))) for k in range(24)]
            dr.line(pts, fill=(20, 20, 120, 255), width=3)
            p.insert_image(pymupdf.Rect(300, 700 + i, 520, 770 + i), stream=png_bytes(im))
            p.insert_text((300, 785), "Signature of investigator", fontname="helv", fontsize=8)
        elif kind == "stamp":                        # red rubber stamp: rectangle plus rotated text, on the first and some pages
            if i in (0, 2, 3):
                sh = p.new_shape()
                sh.draw_rect(pymupdf.Rect(300, 120, 480, 170)); sh.finish(color=(0.8, 0, 0), width=2.5, fill=None)
                sh.commit()
                p.insert_text((312, 154), "RECEIVED", fontname="hebo", fontsize=26, color=(0.8, 0, 0))
                truth["forbid"] = ["RECEIVED"]
        elif kind == "dirt":                         # specks and a page border, a scanner shadow line
            r = random.Random(i)
            sh = p.new_shape()
            for _ in range(60):
                x, y = r.uniform(5, 590), r.uniform(5, 835)
                sh.draw_circle(pymupdf.Point(x, y), r.uniform(0.4, 1.4))
            sh.finish(color=(0, 0, 0), fill=(0, 0, 0)); sh.commit()
            p.draw_rect(pymupdf.Rect(12, 12, 583, 830), width=1.2)
        elif kind == "barcode":
            x = 400
            r = random.Random(i)
            for _ in range(60):
                w = r.choice([0.6, 1.2, 1.8]); p.draw_rect(pymupdf.Rect(x, 790, x + w, 825), fill=(0, 0, 0), color=None); x += w + r.choice([0.8, 1.4])
            p.insert_text((400, 835), f"*{123456 + i}*", fontname="cour", fontsize=7)
    d.save(f"{OUT}/junk_{kind}.pdf")
    json.dump(truth, open(f"{OUT}/junk_{kind}.json", "w"))


# ---------------------------------------------------------------- C: two columns
def split_lines(text, w, size=10, font="helv"):
    line, lines = "", []
    for wd in text.split():
        t = (line + " " + wd).strip()
        if pymupdf.get_text_length(t, font, size) > w:
            lines.append(line); line = wd
        else:
            line = t
    lines.append(line)
    return lines


def doc_columns(interleave=False, name="columns"):
    d = pymupdf.open(); truth = []
    for i in range(4):
        p = d.new_page(width=595, height=842)
        p.insert_text((50, 60), f"Journal of Test Results {i + 1}", fontname="hebo", fontsize=18)
        p.insert_text((50, 85), "Abstract", fontname="hebo", fontsize=12)
        wrap(p, para(40, 300 + i), 50, 92, 495, size=10)
        cols = []
        for c, x in enumerate((50, 310)):
            p.insert_text((x, 190), f"{c + 1}.{i + 1} Column {c + 1} heading", fontname="hebo", fontsize=12)
            cols.append(split_lines(para(110, 400 + 2 * i + c), 235))
        for k in range(max(map(len, cols))):                 # interleave: row by row across both columns; otherwise column by column
            pass
        order = [(c, k) for k in range(max(map(len, cols))) for c in (0, 1)] if interleave else [(c, k) for c in (0, 1) for k in range(len(cols[c]))]
        for c, k in order:
            if k < len(cols[c]):
                p.insert_text((50 + 260 * c, 212 + k * 12.5), cols[c][k], fontname="helv", fontsize=10)
        truth.append(dict(page=i, left_head=f"1.{i + 1} Column 1 heading", right_head=f"2.{i + 1} Column 2 heading",
                          left_first=" ".join(cols[0][0].split()[:4]), left_last=" ".join(cols[0][-1].split()[-3:]),
                          right_first=" ".join(cols[1][0].split()[:4])))
    d.save(f"{OUT}/{name}.pdf")
    json.dump(truth, open(f"{OUT}/{name}.json", "w"))


# ---------------------------------------------------------------- D: formatting
def doc_format():
    d = pymupdf.open(); p = d.new_page(width=595, height=842)
    y = 60
    p.insert_text((50, y), "1. Introduction", fontname="hebo", fontsize=16); y += 28
    # mixed runs on one line
    x = 50
    for txt, f in (("This sentence has ", "helv"), ("bold", "hebo"), (" and ", "helv"), ("italic", "heit"), (" words and water H", "helv")):
        p.insert_text((x, y), txt, fontname=f, fontsize=10); x += pymupdf.get_text_length(txt, f, 10)
    p.insert_text((x, y + 2.5), "2", fontname="helv", fontsize=6.5); x += pymupdf.get_text_length("2", "helv", 6.5)
    p.insert_text((x, y), "O and x", fontname="helv", fontsize=10); x += pymupdf.get_text_length("O and x", "helv", 10)
    p.insert_text((x, y - 3.5), "2", fontname="helv", fontsize=6.5)
    y += 30
    for line in ("A second paragraph starts after a blank gap and runs over", "two lines of ordinary text for the test."):
        p.insert_text((50, y), line, fontname="helv", fontsize=10); y += 12.5
    y += 14
    for b in ("first bullet item", "second bullet item with more words"):
        p.insert_text((60, y), "•", fontname="helv", fontsize=10); p.insert_text((75, y), b, fontname="helv", fontsize=10); y += 14
    y += 10
    for k, b in enumerate(("first numbered step", "second numbered step")):
        p.insert_text((60, y), f"{k + 1}.", fontname="helv", fontsize=10); p.insert_text((78, y), b, fontname="helv", fontsize=10); y += 14
    y += 16
    p.insert_text((50, y), "Methods.", fontname="hebo", fontsize=10)
    p.insert_text((50 + pymupdf.get_text_length("Methods. ", "hebo", 10), y), "Run-in heading text goes on the same line as its heading.", fontname="helv", fontsize=10); y += 30
    p.insert_text((50, y), "Study Population", fontname="hebo", fontsize=11); y += 16          # bold, body size: heading without numbering
    p.insert_text((50, y), "Patients were adults.", fontname="helv", fontsize=10); y += 26
    p.insert_text((50, y), "STATISTICAL ANALYSIS", fontname="helv", fontsize=10); y += 16       # all caps, not bold
    p.insert_text((50, y), "A mixed model was used.", fontname="helv", fontsize=10); y += 26
    p.insert_text((50, y), "Safety Results", fontname="helv", fontsize=13); y += 16               # bigger, not bold
    p.insert_text((50, y), "No deaths occurred.", fontname="helv", fontsize=10)
    d.save(f"{OUT}/format.pdf")


if __name__ == "__main__":
    doc_footers()
    for k in ("diagonal", "lightbig", "imagewm", "signature", "stamp", "dirt", "barcode"):
        doc_junk(k)
    doc_columns(); doc_columns(True, 'columns_inter'); doc_format()
    print(sorted(os.listdir(OUT)))
