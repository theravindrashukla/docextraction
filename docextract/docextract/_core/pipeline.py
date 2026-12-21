"""The extraction as stages. Each stage is a small function  stage(job) -> None  that reads and fills one Job.
doc_extract.py keeps the page-level helpers (find_running, extract_tables, find_figures, build_text ...); this file only wires them in order:

  open_source -> ocr_layer (scan only) -> read_lines -> mark_running -> analyse_pages -> assemble -> post -> result

STAGES is the list that run() walks; a caller may insert, replace or remove a stage:
    pipeline.STAGES.insert(pipeline.STAGES.index(pipeline.post), my_stage)
"""
from . import _paths
import collections, json, os
from dataclasses import dataclass, field
import pymupdf


@dataclass
class Job:
    """Everything that travels between the stages."""
    pdf: str
    pages: list = None                  # 0-based pages to process, None = all
    figdir: str = "figs"
    tables: bool = True
    figures: bool = True
    scan: bool = None                   # None = decide per document
    log: object = None
    src_name: str = ""
    src_kind: str = "pdf"               # pdf / docx / slides / sheet ...
    doc: object = None                  # the pymupdf document that is read (the OCR copy for a scan)
    sel: list = field(default_factory=list)
    lines: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)
    removed: list = field(default_factory=list)
    entries: list = field(default_factory=list)
    stats: collections.Counter = field(default_factory=collections.Counter)
    items: list = field(default_factory=list)
    body: float = 10.0
    out: dict = None


def open_source(j):
    """Office file -> PDF, open it, decide scan or digital."""
    from . import convert_input
    j.src_name, j.src_kind = os.path.basename(j.pdf), convert_input.kind_of(j.pdf)
    j.pdf = convert_input.ensure_pdf(j.pdf)
    j.doc = pymupdf.open(j.pdf)
    if j.scan is None:
        probe = [j.doc[i] for i in range(min(j.doc.page_count, 5))]
        j.scan = sum(len(pg.get_text().strip()) < 20 and bool(pg.get_images()) for pg in probe) > len(probe) / 2


def ocr_layer(j):
    """Scan only: OCR the pages into a searchable copy, remember picture blobs (charts) per page."""
    if not j.scan:
        return
    from . import scan_layer
    import tempfile
    d = _d()
    tmp = os.path.join(tempfile.mkdtemp(), "ocr.pdf")
    sel0 = list(range(j.doc.page_count)) if j.pages is None else [p for p in j.pages if p < j.doc.page_count]
    scan_layer.make_searchable(j.pdf, tmp, sel0, log=j.log or (lambda *a: None))
    blobs = json.load(open(tmp + ".blobs.json"))
    j.doc = pymupdf.open(tmp)
    for k, v in blobs.items():                         # panels of one chart lie close together
        d.SCAN_BLOBS[int(k)] = [[min(v[i][0] for i in c), min(v[i][1] for i in c), max(v[i][2] for i in c), max(v[i][3] for i in c)]
                                for c in d.clusters(v, gap=20.0)]
    j.pages = None                                     # the OCR copy holds only the chosen pages


def read_lines(j):
    """Text lines of every page, columns in reading order."""
    from . import columns
    d = _d()
    j.sel = list(range(j.doc.page_count)) if j.pages is None else [p for p in j.pages if p < j.doc.page_count]
    j.lines = {p: columns.order(d.page_lines(j.doc[p]), j.doc[p].rect.width) for p in range(j.doc.page_count)}
    if j.scan:
        for ls in j.lines.values():
            for l in ls:
                l["scan"] = True


def mark_running(j):
    """Flag header/footer/watermark/stamp/leftover lines (flags[page][line index] = reason) and list them in `removed`."""
    d = _d()
    j.flags, j.removed = d.find_running(j.doc, j.lines)
    if not j.scan:
        j.removed += d.apply_junk(j.doc, j.lines, j.flags)
        j.removed += d.apply_leftovers(j.lines, j.flags)
    if j.src_kind == "sheet":                          # the sheet-name marker line is a key, not text (office_post.py)
        from . import office_post
        for p, ls in j.lines.items():
            for i, l in enumerate(ls):
                if office_post.MARK in l["text"]:
                    j.flags[p][i] = "header:sheet-name"


def analyse_page(j, p, ex, logos):
    """One page: tables, figures, and the lines in reading order -> j.entries."""
    from . import tatr_extract as t
    d = _d()
    doc, L, flagged = j.doc, j.lines[p], set(j.flags[p])
    tabs, used = ([], set())
    if j.tables and ex is not None:
        tabs, used = d.extract_tables(doc, p, L, flagged, ex, t.detect_tables, j.scan)
    figs, taken = (d.find_figures(doc, p, L, flagged, used, tabs, logos) if j.figures else ([], set()))
    if j.figures and tabs:                             # a 'table' that lies inside a chart (numbers at risk, axis numbers) belongs to the chart
        alt, alt_taken = d.find_figures(doc, p, L, flagged, set(), [], logos)
        for g in alt:
            inside = [x for x in tabs if d._overlap(x["bbox"], g["bbox"]) >= 0.6 * d._area(x["bbox"])]
            gb = g["bbox"]
            figcap = any(d.is_cap(l, "figure") and gb[1] - 130 <= l["bbox"][1] <= gb[1] + 20 for l in L)       # a figure caption sits over it ...
            tabcap = any(d.is_cap(l, "table") and gb[1] - 130 <= l["bbox"][1] <= gb[3] for l in L)             # ... and no table caption
            if inside and figcap and not tabcap and d._curves(doc[p], g["bbox"]) >= 40 and not any(d._overlap(f["bbox"], g["bbox"]) > 0.5 * d._area(g["bbox"]) for f in figs):
                figs.append(g); taken |= alt_taken
                tabs = [x for x in tabs if x not in inside]
                used = set()                           # the lines of the dropped table go back to the chart / text
    for k, f in enumerate(figs):
        if j.figures:
            f["bbox"] = [round(v, 1) for v in f["bbox"]]
            if f["has_caption"] or (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]) > 150 * 100:
                d.save_figure(doc, p, f, j.figdir, k + 1, L)
    figs = [f for f in figs if "image" in f]
    taken = {i for f in figs for i in f.get("idx", [])}                  # lines of a dropped small figure go back to the text
    gone = used | taken | flagged
    events = [("line", L[i]["bbox"][1], i) for i in range(len(L)) if i not in gone]
    events += [("table", x["y0"], x) for x in tabs] + [("figure", x["y0"], x) for x in figs]
    # lines keep the order the PDF gives them; tables and figures go before the first line that is lower than them
    seq = [e for e in events if e[0] == "line"]
    for e in events:
        if e[0] != "line":
            pos = next((k for k, s in enumerate(seq) if s[0] == "line" and s[1] > e[1]), len(seq))
            seq.insert(pos, e)
    for kind, _, x in seq:
        j.entries.append((kind, p, L[x] if kind == "line" else x))
    j.stats["pages"] += 1
    j.stats["flagged_lines"] += len(flagged)
    j.stats["tables"] += len(tabs)
    j.stats["figures"] += len(figs)


def analyse_pages(j):
    from . import tatr_extract as t
    d = _d()
    logos = d.running_images(j.doc, list(range(j.doc.page_count)))
    ex = t.Extractor(_paths.model("tatr-tfl-v2"), "cpu") if j.tables else None
    for p in j.sel:
        analyse_page(j, p, ex, logos)


def assemble(j):
    """Lines + tables + figures -> sections (heading = key)."""
    d = _d()
    j.body = d.body_size([x for k, p, x in j.entries if k == "line"])
    j.items = d.build_text(j.entries, j.body)
    for it in j.items:
        it.pop("y0", None); it.pop("idx", None); it.pop("widx", None); it.pop("words", None)      # chart words live inside the SVG


def post(j):
    """Multipage tables, footnotes, duplicates (table_post.py); slide titles / sheet names (office_post.py)."""
    doc = j.doc
    if j.tables and not os.environ.get("NO_TABLE_POST"):
        from . import table_post
        j.items, st = table_post.process(j.items, {i + 1: (doc[i].rect.width, doc[i].rect.height) for i in range(doc.page_count)},
                                         vocab={i + 1: {w[4] for w in doc[i].get_text("words")} for i in range(doc.page_count)})
        j.stats.update({"post_" + k: v for k, v in st.items()})
    if j.src_kind in ("slides", "sheet"):
        from . import office_post
        j.items = office_post.postprocess(j.items, j.src_kind, [doc[i].get_text() for i in range(doc.page_count)])


def result(j):
    j.out = dict(file=j.src_name if j.src_kind != "pdf" else os.path.basename(j.pdf), source_kind=j.src_kind, scan=bool(j.scan),
                 pages_total=j.doc.page_count, pages_done=len(j.sel), body_size=j.body, removed=j.removed, items=j.items, stats=dict(j.stats))


STAGES = [open_source, ocr_layer, read_lines, mark_running, analyse_pages, assemble, post, result]


def run(pdf, pages=None, figdir="figs", tables=True, figures=True, scan=None, log=None):
    """scan: None = decide per document (pages without a text layer), True/False to force."""
    j = Job(pdf=pdf, pages=pages, figdir=figdir, tables=tables, figures=figures, scan=scan, log=log)
    _d().SCAN_BLOBS.clear()
    for stage in STAGES:
        stage(j)
    return j.out


def _d():
    from . import doc_extract
    return doc_extract
