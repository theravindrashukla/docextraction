"""command line:  docextract FILE [-o out.json] [--pages 1-40] [--figdir figs] [--models DIR] [--no-tables] [--no-figures] [--scan|--digital]"""
import argparse
import sys

from . import extract


def main(argv=None):
    ap = argparse.ArgumentParser(prog="docextract", description=__doc__)
    ap.add_argument("file")
    ap.add_argument("-o", "--out", default=None, help="JSON file (default: print to stdout)")
    ap.add_argument("--pages", default=None)
    ap.add_argument("--figdir", default="figs")
    ap.add_argument("--models", default=None, help="model folder (or env DOCEXTRACT_MODELS)")
    ap.add_argument("--no-tables", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--scan", action="store_true", help="force the scan (OCR) route")
    g.add_argument("--digital", action="store_true", help="force the text-layer route")
    a = ap.parse_args(argv)
    r = extract(a.file, pages=a.pages, figdir=a.figdir, tables=not a.no_tables, figures=not a.no_figures,
                scan=True if a.scan else (False if a.digital else None), models_dir=a.models,
                log=lambda m: print(m, file=sys.stderr, flush=True))
    s = r.to_json(a.out)
    if not a.out:
        print(s)
    else:
        print(f"{len(r.tables)} tables, {len(r.figures)} figures, {len(r.sections)} sections -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
