"""Public API. Keep this file small: it only wires the stages in docextract/_core (see docs/ARCHITECTURE.md)."""
import json
import os

__version__ = "0.1.0"


def configure(models_dir=None):
    """Tell docextract where the model folders are (tatr-tfl-v2, tatr-detection). Same as env DOCEXTRACT_MODELS."""
    from ._core import _paths
    _paths.set_models(models_dir)


def tune(**rules):
    """Change a table rule threshold (see docs/RULES.md), e.g. tune(header_sim=0.6). Returns the new rule table.
    Unknown names raise KeyError, so a typo never passes silently."""
    from ._core import table_post
    for k, v in rules.items():
        if k not in table_post.CONFIG:
            raise KeyError(f"unknown rule {k!r}; known: {sorted(table_post.CONFIG)}")
        table_post.CONFIG[k] = v
    return dict(table_post.CONFIG)


def parse_pages(spec):
    """'1-40' / '3' / '1,4,7-9' -> sorted list of 1-based page numbers (None -> None = all pages)."""
    if spec is None:
        return None
    if isinstance(spec, (list, tuple, set, range)):
        return sorted(int(p) for p in spec)
    out = set()
    for part in str(spec).split(","):
        a, _, b = part.strip().partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


class Result(dict):
    """The extraction as a dict (same JSON as doc_extract.py) plus helpers."""

    @property
    def items(self):
        return self["items"]

    def _of(self, kind):
        return [i for i in self["items"] if i["type"] == kind]

    @property
    def tables(self):
        return self._of("table")

    @property
    def figures(self):
        return self._of("figure")

    @property
    def sections(self):
        return self._of("section")

    def to_json(self, path=None, indent=1):
        s = json.dumps(dict(self), indent=indent, ensure_ascii=False, default=str)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(s)
        return s


def extract(path, pages=None, figdir="figs", tables=True, figures=True, scan=None, models_dir=None, log=None):
    """Extract one document.
    path      PDF / DOCX / PPTX / XLSX (Office files need LibreOffice: `soffice`)
    pages     None = all, or '1-40' / '1,3,5-7' / list of 1-based page numbers
    figdir    folder for figure PNG/SVG files
    tables    False = skip table model (faster; text and figures only)
    scan      None = decide per document, True/False = force the scan (OCR) route
    models_dir  folder with tatr-tfl-v2 and tatr-detection (else env DOCEXTRACT_MODELS)
    -> Result"""
    if models_dir:
        configure(models_dir)
    from ._core import doc_extract
    pg = parse_pages(pages)
    res = doc_extract.run(os.fspath(path), None if pg is None else [p - 1 for p in pg], figdir=figdir, tables=tables, figures=figures, scan=scan, log=log)
    return Result(res)
