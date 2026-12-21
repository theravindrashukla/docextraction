"""layout_check: compare independent layout evidence for one table and judge it by the words themselves.

Stage contract (pure functions, plain dict/list in and out, no globals):
  check(sources, words, drawn_xs=None, cfg=None) -> dict
    sources  dict  columns/rows the other stages found, boxes are [x0, y0, x1, y1] in crop pixels:
                   model_cols  [box]   Table Transformer columns            (optional)
                   model2_cols [box]   second structure model's columns    (optional)
                   rule_cols   [box]   whitespace columns from word gaps    (optional)
                   cols        [box]   the columns finally used             (needed)
    words    [[text, x0, y0, x1, y1]]   words of the table in crop pixels
    drawn_xs [x]    x of the vertical rules of a ruled table in crop pixels (optional, needs >= 3)
    returns  dict(layout_conf float|None, layout_conflicts [dict(kind, x, sources, ...)], add_gutters [x], n_sources int)
      layout_conf 1.0 = every gutter drawn by any source agrees with the text, lower = disagreements.
      kinds: missing_gutter   a source draws a gutter, no word crosses it, words sit on both sides, but the final columns lack it
             straddling_gutter a final gutter that words cross (a cell straddles two columns)
      add_gutters: x of gutters that >= cfg['min_sources_to_add'] sources draw and the text supports (a safe split)
  apply_gutters(cols, xs) -> cols   split the column containing each x (used for one re-run of the grid)
      Policy for add_gutters: a gutter that >= 2 sources draw, or that the Table Transformer alone draws while it has more
      columns than the final grid (at most that many are added, best supported first), no word crosses it, and words sit
      on both sides in >= 80% of the value rows. 205021 p78: 6 -> 1 wrong value line. A second model (pretrained
      tatr-structure, layout_model2.py) over-splits TFL tables (10-11 columns for 6) and is NOT used for adds.
  region_check(box, text_lines, line_art, cfg=None) -> dict(kind, y0, y1)    table/figure region against its content
  annotate(...) is the thin adapter used by doc_extract.extract_tables (adds the keys to a table item).
  python layout_check.py --selftest   runs the built-in checks."""
import re
import statistics
import sys

CFG = dict(
    tol_cw=2.0,               # gutters of two sources are the same when closer than this many character widths
    clean_both_frac=0.5,      # a clean gutter has words on both sides in at least this share of the value rows
    cross_frac=0.25,          # a gutter is crossed when this share of the value rows (at least 2) has a word over it
    min_rows=2,               # fewer value rows than this: no judgement
    min_sources_to_add=2,     # sources that must draw a clean gutter before it is added as a column split
    model_only_both_frac=0.8, # one source (the model) is enough when words sit on both sides in this share of the rows ...
    edge_cw=0.3,              # words must reach this far over a gutter line to count as crossing it
)
NUM = re.compile(r"\d")
NUMISH = re.compile(r"[<>(+\-~]*\d[\d.,]*\s*(\(.*\)?|%\)?|\))?|\(?N\s*=\s*\d+\)?")      # a value, not a word that holds a digit


def _gutters(cols):
    cs = sorted(cols, key=lambda c: c[0])
    return [(a[2] + b[0]) / 2 for a, b in zip(cs, cs[1:])]


def _lines(words):
    ws = sorted(words, key=lambda w: (w[2] + w[4]) / 2)
    if not ws:
        return []
    h = statistics.median(w[4] - w[2] for w in ws)
    out = []
    for w in ws:
        c = (w[2] + w[4]) / 2
        if out and c - out[-1][0] < 0.5 * h:
            out[-1][1].append(w)
        else:
            out.append([c, [w]])
    return [sorted(ws, key=lambda w: w[1]) for _, ws in out]


def data_rows(words):
    """Rows of values (two or more words with digits): header words legitimately cross gutters, these do not."""
    return [l for l in _lines(words) if sum(bool(NUMISH.fullmatch(w[0])) for w in l) >= 2
            and sum(bool(re.search(r"[A-Za-z]{3}", w[0])) for w in l) <= len(l) // 2]


def text_evidence(rows, g, cw, edge=0.3):
    """Words against a vertical line at x=g -> (rows crossed, rows with words on both sides, rows)."""
    cross = both = 0
    for l in rows:
        if any(w[1] < g - edge * cw and w[3] > g + edge * cw for w in l):
            cross += 1
        if any(w[3] <= g + edge * cw for w in l) and any(w[1] >= g - edge * cw for w in l):
            both += 1
    return cross, both, len(rows)


def same_band(a, b, rows, tol):
    """Two gutter positions are one gutter when no word of a value row lies between them."""
    lo, hi = min(a, b), max(a, b)
    if hi - lo <= tol:
        return True
    return not any(w[1] < hi - 1 and w[3] > lo + 1 for l in rows for w in l)


def check(sources, words, drawn_xs=None, cfg=None):
    c = dict(CFG, **(cfg or {}))
    if not words or not sources or not sources.get("cols"):
        return dict(layout_conf=None, layout_conflicts=[], add_gutters=[], n_sources=0)
    cw = statistics.median((w[3] - w[1]) / max(len(w[0]), 1) for w in words)
    rows = data_rows(words)
    sets = {}
    if sources.get("model_cols"):
        sets["model"] = _gutters(sources["model_cols"])
    if sources.get("model2_cols"):                  # a second, independently trained structure model (tatr-structure)
        sets["model2"] = _gutters(sources["model2_cols"])
    if sources.get("rule_cols"):
        sets["rule"] = _gutters(sources["rule_cols"])
    if drawn_xs and len(drawn_xs) >= 3:
        sets["drawn"] = sorted(drawn_xs)[1:-1]
    final = _gutters(sources["cols"])
    tol = c["tol_cw"] * cw
    clusters = []
    for g, k in sorted((g, k) for k, gs in sets.items() for g in gs):
        if clusters and same_band(g, clusters[-1]["x"], rows, tol):
            cl = clusters[-1]; cl["srcs"].add(k); cl["xs"].append(g); cl["x"] = statistics.mean(cl["xs"])
        else:
            clusters.append(dict(x=g, xs=[g], srcs={k}))
    conflicts, add, support, model_only = [], [], [], []
    for cl in clusters:
        cross, both, n = text_evidence(rows, cl["x"], cw, c["edge_cw"])
        in_final = any(same_band(cl["x"], f, rows, tol) for f in final)
        clean = n >= c["min_rows"] and cross == 0 and both >= max(2, c["clean_both_frac"] * n)
        crossed = n >= c["min_rows"] and cross >= max(2, c["cross_frac"] * n)
        support.append(1.0 if (clean and in_final) or (crossed and not in_final) else
                       0.0 if (clean and not in_final) or (crossed and in_final) else 0.5)
        if clean and not in_final:
            conflicts.append(dict(kind="missing_gutter", x=round(cl["x"]), sources=sorted(cl["srcs"]), cross=cross, both=both, rows=n))
            if len(cl["srcs"]) >= c["min_sources_to_add"]:
                add.append(cl["x"])
            elif "model" in cl["srcs"] and both >= c["model_only_both_frac"] * n:
                model_only.append((both / n, cl["x"]))
        elif crossed and in_final:
            conflicts.append(dict(kind="straddling_gutter", x=round(cl["x"]), sources=sorted(cl["srcs"]), cross=cross, rows=n))
    spare = len(sources.get("model_cols") or []) - len(sources["cols"]) - len(add)       # columns the model has and the final lacks
    for _, x in sorted(model_only, reverse=True)[:max(0, spare)]:
        add.append(x)
    for f in final:
        if not any(same_band(f, cl["x"], rows, tol) for cl in clusters):
            cross, both, n = text_evidence(rows, f, cw, c["edge_cw"])
            if n >= c["min_rows"] and cross >= max(2, c["cross_frac"] * n):
                conflicts.append(dict(kind="straddling_gutter", x=round(f), sources=["final"], cross=cross, rows=n))
    return dict(layout_conf=round(statistics.mean(support), 3) if support else 1.0, layout_conflicts=conflicts,
                add_gutters=add, n_sources=len(sets))


def apply_gutters(cols, xs):
    """Split the column that contains each x in two. cols/boxes as in check(); returns the new sorted column list."""
    out = [list(c) for c in sorted(cols, key=lambda c: c[0])]
    for x in sorted(xs):
        for i, c in enumerate(out):
            if c[0] < x < c[2]:
                out[i:i + 1] = [[c[0], c[1], x, c[3]], [x, c[1], c[2], c[3]]]
                break
        else:                                  # x lies between two columns: the right one starts at x
            for i, c in enumerate(out):
                if c[0] >= x:
                    c[0] = x
                    break
    return out


def region_check(box, text_lines, line_art=(), cfg=None):
    """Detector box [y0, y1] against its content. text_lines: [[x0, y0, x1, y1, is_value_row]] lines near the box;
    line_art: [[x0, y0, x1, y1]] rules and shapes. -> dict(y0, y1, changed bool, notes [str]).
    The box grows to a value row or rule that lies within 1.5 line heights outside it and shrinks to its first/last content."""
    y0, y1 = box
    ls = sorted(text_lines, key=lambda l: l[1])
    if not ls:
        return dict(y0=y0, y1=y1, changed=False, notes=[])
    h = statistics.median(l[3] - l[1] for l in ls)
    notes, n0, n1 = [], y0, y1
    for l in ls:
        if l[4] and y1 < l[1] <= y1 + 1.5 * h:
            n1 = max(n1, l[3]); notes.append("grown_down")
        if l[4] and y0 - 1.5 * h <= l[3] < y0:
            n0 = min(n0, l[1]); notes.append("grown_up")
    inside = [l for l in ls if n0 - 1 <= (l[1] + l[3]) / 2 <= n1 + 1]
    if inside:
        top = min(l[1] for l in inside) - 0.5 * h
        bot = max(l[3] for l in inside) + 0.5 * h
        art_top = min([a[1] for a in line_art if n0 <= a[1] <= n1] or [top])
        art_bot = max([a[3] for a in line_art if n0 <= a[3] <= n1] or [bot])
        if min(top, art_top) - n0 > 3 * h:
            n0 = min(top, art_top); notes.append("shrunk_top")
        if n1 - max(bot, art_bot) > 3 * h:
            n1 = max(bot, art_bot); notes.append("shrunk_bottom")
    return dict(y0=n0, y1=n1, changed=(n0, n1) != (y0, y1), notes=sorted(set(notes)))


def annotate(sources, words, drawn_xs=None, cfg=None):
    """Adapter for doc_extract: never raises. drawn_xs already in crop pixels."""
    try:
        out = check(sources, words, drawn_xs, cfg)
        return dict(layout_conf=out["layout_conf"], layout_conflicts=out["layout_conflicts"],
                    layout_add=[round(v, 1) for v in out["add_gutters"]])
    except Exception as e:
        return dict(layout_conf=None, layout_conflicts=[dict(kind="check_failed", error=str(e)[:80])], layout_add=[])


def _selftest():
    W = lambda t, x0, y, x1: [t, x0, y, x1, y + 10]
    words = []
    for i, y in enumerate((10, 30, 50, 70)):          # label | 10 20 | 30 40: gutters near x=100, 200, 300
        words += [W("Row%d" % i, 0, y, 60), W("11", 120, y, 140), W("12", 220, y, 240), W("13", 320, y, 340)]
    cols_final = [[0, 0, 80, 0], [110, 0, 150, 0], [210, 0, 250, 0], [310, 0, 350, 0]]
    src = dict(cols=cols_final, model_cols=cols_final, rule_cols=cols_final)
    r = check(src, words)
    assert r["layout_conf"] == 1.0 and not r["layout_conflicts"], r
    # final lacks the middle gutter that model and drawn rules show -> missing_gutter, safe to add
    bad = dict(cols=[[0, 0, 80, 0], [110, 0, 350, 0]], model_cols=cols_final, rule_cols=[[0, 0, 80, 0], [110, 0, 350, 0]])
    r = check(bad, words, drawn_xs=[80, 180, 280, 360])
    kinds = [c["kind"] for c in r["layout_conflicts"]]
    assert "missing_gutter" in kinds and r["add_gutters"], r
    # a final gutter that words cross
    over = [W("A%d" % i, 90, y, 140) for i, y in enumerate((10, 30, 50, 70))]
    r = check(dict(cols=cols_final), words + over + [["99", 95, 10, 105, 20]])
    assert any(c["kind"] == "straddling_gutter" for c in r["layout_conflicts"]), r
    reg = region_check((100, 200), [[0, 80, 50, 90, 0], [0, 105, 50, 115, 1], [0, 205, 50, 215, 1]], [])
    assert reg["y1"] >= 215 and reg["changed"], reg
    print("layout_check selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(__doc__)
