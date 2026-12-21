"""Text inside a figure as structured fields (rules only, no model).
figure_labels(lines, box) -> {"ticks": [...], "x_label": str, "y_label": str, "legend": [...], "other": [...]}
  lines = [(text, (x0, y0, x1, y1), size)] taken from the PDF text layer (or OCR) inside the figure box.
  ticks   : short pure numbers / percentages (axis scale values)
  y_label : a tall narrow line (rotated text) at the left side
  x_label : the lowest wide text line under the plot that is not a tick row
  legend  : short text lines that sit in a column or row of a corner / right side (3 or fewer words each)
  other   : everything else (panel titles, annotations, p-values)
"""
import re

NUM = re.compile(r"[-−+]?\(?\d[\d.,]*\)?\s*%?")


def figure_labels(lines, box):
    x0, y0, x1, y1 = box
    W, H = max(x1 - x0, 1), max(y1 - y0, 1)
    out = dict(ticks=[], x_label="", y_label="", legend=[], other=[])
    rest = []
    for t, b, s in lines:
        t = (t or "").strip()
        if not t:
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        if NUM.fullmatch(t) and len(t) <= 8:
            out["ticks"].append(t)
        elif h > 2 * w and len(t) > 3 and (b[0] - x0) < 0.25 * W:
            out["y_label"] = (out["y_label"] + " " + t).strip()
        else:
            rest.append((t, b, s))
    mid = lambda b: 0.25 * W < (b[0] + b[2]) / 2 - x0 < 0.75 * W
    low = [r for r in rest if r[1][1] > y0 + 0.8 * H and 2 <= len(r[0].split()) <= 8 and mid(r[1])
           and not re.match(r"(?i)\s*(\[|\(?\d+\)|source|note|\*)", r[0]) and not r[0].rstrip().endswith(".")]
    if low:
        t, b, s = max(low, key=lambda r: r[1][3])
        out["x_label"] = t
        rest = [r for r in rest if r[0] != t]
    for t, b, s in rest:
        right = (b[0] - x0) > 0.65 * W
        if len(t.split()) <= 3 and len(t) <= 30 and right:
            out["legend"].append(t)
        else:
            out["other"].append(t)
    return out
