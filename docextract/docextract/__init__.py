"""docextract - documents (PDF, scanned PDF, DOCX, PPTX, XLSX) -> JSON of tables, figures and text sections.

    import docextract
    docextract.configure(models_dir="/path/to/models")      # or env DOCEXTRACT_MODELS
    result = docextract.extract("report.pdf", pages="1-40", figdir="figs")
    for item in result.tables: print(item["key"], len(item["rows"]))

Offline, CPU only, no LLM. Vision models give layout only; every character comes from the PDF text layer or OCR.
"""
from .api import configure, extract, tune, Result, parse_pages, __version__

__all__ = ["configure", "extract", "tune", "Result", "parse_pages", "__version__"]
