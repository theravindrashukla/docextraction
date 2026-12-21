"""Any input document -> a PDF that doc_extract.py can read.

ensure_pdf(path, outdir=None) -> path of a PDF   (a PDF is returned as it is; others are converted by LibreOffice, headless, offline)
kind_of(path) -> "pdf" | "slides" | "sheet" | "document" | "unknown"      (from the file extension only)
prepare_xlsx(src_xlsx, dst_xlsx) -> dst_xlsx     (copy of a workbook that prints one page wide, with widths that fit the text and
                                                  "@@SHEET@@ <sheet name>" in every page header, see office_post.py)

Supported: pdf, docx doc docm dot dotx odt rtf txt html, pptx ppt pptm odp ppsx, xlsx xls xlsm ods csv.
Converted PDFs keep the original base name and are cached by file content in CACHE_DIR.  Nothing is changed in the source file.
python convert_input.py file ...        convert and print the PDF paths
python convert_input.py --selftest      converts a small CSV and checks the sheet marker
"""
import hashlib, os, re, shutil, subprocess, sys, tempfile, zipfile
import xml.etree.ElementTree as ET

# ---- settings
DOC = {".docx", ".doc", ".docm", ".dot", ".dotx", ".odt", ".rtf", ".txt", ".html", ".htm"}
SLIDES = {".pptx", ".ppt", ".pptm", ".odp", ".ppsx", ".pps"}
SHEET = {".xlsx", ".xls", ".xlsm", ".ods", ".csv"}
CACHE_DIR = os.path.join(tempfile.gettempdir(), "tfl_convert_cache")
TIMEOUT = 300                          # seconds for one LibreOffice conversion
MAX_TEXT_WIDTH = 60                    # characters used to size a column from its longest cell
WIDTH_PAD, MAX_COL_WIDTH = 4.0, 62.0
LANDSCAPE_ABOVE = 95                   # total column width (characters) above which a sheet prints landscape
MARK = "@@SHEET@@"                     # printed at the top of every page of a sheet: office_post.py turns it into the key


def kind_of(path):
    e = os.path.splitext(path)[1].lower()
    return "pdf" if e == ".pdf" else "slides" if e in SLIDES else "sheet" if e in SHEET else "document" if e in DOC else "unknown"


def soffice():
    for n in ("soffice", "libreoffice"):
        p = shutil.which(n)
        if p:
            return p
    raise RuntimeError("LibreOffice (soffice) was not found; it is needed for docx/pptx/xlsx input")


_AFTER_SETUP = ["headerFooter", "rowBreaks", "colBreaks", "customProperties", "cellWatches", "ignoredErrors", "smartTags", "drawing",
                "legacyDrawing", "legacyDrawingHF", "picture", "oleObjects", "controls", "webPublishItems", "tableParts", "extLst"]


def _colnum(letters):
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def _shared_strings(z):
    try:
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    return ["".join(t.text or "" for t in si.iter(ns + "t")) for si in root.iter(ns + "si")]


def _prepare_sheet(xml, strings):
    """Make a worksheet print well and say which sheet it is: widths that fit the text, one page wide, the sheet name in the page header."""
    m = re.search(r"<((?:\w+:)?)worksheet\b", xml)
    pre = m.group(1) if m else ""
    T = lambda t: pre + t
    merged = []
    for r in re.findall(r'<(?:\w+:)?mergeCell\s+ref="([A-Z]+)(\d+):([A-Z]+)(\d+)"', xml):
        merged.append((_colnum(r[0]), int(r[1]), _colnum(r[2]), int(r[3])))
    wide = {}
    for ref, attrs, body in re.findall(r'<(?:\w+:)?c\s+r="([A-Z]+\d+)"([^>]*?)(?:/>|>(.*?)</(?:\w+:)?c>)', xml, re.S):
        col, row = _colnum(re.match(r"[A-Z]+", ref).group(0)), int(re.search(r"\d+", ref).group(0))
        if any(c0 <= col <= c1 and r0 <= row <= r1 and c1 > c0 for c0, r0, c1, r1 in merged):
            continue                                                  # titles over several columns do not set a width
        if 't="s"' in attrs:
            v = re.search(r"<(?:\w+:)?v>(\d+)</", body or "")
            txt = strings[int(v.group(1))] if v and int(v.group(1)) < len(strings) else ""
        elif "inlineStr" in attrs:
            txt = "".join(re.findall(r"<(?:\w+:)?t[^>]*>(.*?)</(?:\w+:)?t>", body or "", re.S))
        else:
            v = re.search(r"<(?:\w+:)?v>(.*?)</", body or "")
            txt = v.group(1) if v else ""
        wide[col] = max(wide.get(col, 0), min(len(txt), MAX_TEXT_WIDTH))
    if f"<{T('cols')}>" not in xml and wide:
        cols = "".join(f'<{T("col")} min="{c}" max="{c}" width="{min(w + WIDTH_PAD, MAX_COL_WIDTH):.1f}" customWidth="1"/>' for c, w in sorted(wide.items()))
        xml = re.sub(rf"<{T('sheetData')}\b", f"<{T('cols')}>{cols}</{T('cols')}><{T('sheetData')}", xml, count=1)
    total = sum(w + WIDTH_PAD for w in wide.values())
    # one page wide (a wide sheet is not cut into pieces side by side); any length
    pr = f'<{T("pageSetUpPr")} fitToPage="1"/>'
    if re.search(rf"<{T('sheetPr')}\s*/>", xml):
        xml = re.sub(rf"<{T('sheetPr')}\s*/>", f"<{T('sheetPr')}>{pr}</{T('sheetPr')}>", xml, count=1)
    elif f"<{T('sheetPr')}" in xml:
        if f"<{T('pageSetUpPr')}" in xml:
            xml = re.sub(rf"<{T('pageSetUpPr')}[^>]*/>", pr, xml, count=1)
        else:
            xml = re.sub(rf"</{T('sheetPr')}>", pr + f"</{T('sheetPr')}>", xml, count=1)
    else:
        xml = re.sub(rf"(<{T('worksheet')}\b[^>]*>)", rf"\1<{T('sheetPr')}>{pr}</{T('sheetPr')}>", xml, count=1)
    orient = "landscape" if total > LANDSCAPE_ABOVE else "portrait"
    setup = f'<{T("pageSetup")} orientation="{orient}" fitToWidth="1" fitToHeight="0"/>'
    xml = re.sub(rf"<{T('pageSetup')}\b[^>]*/>", "", xml)
    xml = re.sub(rf"<{T('headerFooter')}\b.*?</{T('headerFooter')}>|<{T('headerFooter')}\b[^>]*/>", "", xml, flags=re.S)
    hf = f"<{T('headerFooter')}><{T('oddHeader')}>&amp;C{MARK} &amp;A</{T('oddHeader')}></{T('headerFooter')}>"
    pos = [i for i in (xml.find(f"<{T(t)}") for t in _AFTER_SETUP) if i >= 0]
    at = min(pos) if pos else xml.rfind(f"</{T('worksheet')}>")
    return xml[:at] + setup + hf + xml[at:]


def prepare_xlsx(src, dst):
    zin = zipfile.ZipFile(src)
    strings = _shared_strings(zin)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", item.filename):
                data = _prepare_sheet(data.decode("utf-8"), strings).encode("utf-8")
            zout.writestr(item, data)
    return dst


def _soffice_run(args, out, timeout):
    prof = tempfile.mkdtemp(prefix="lo_profile_")                      # own profile: no clash with an open LibreOffice
    try:
        return subprocess.run([soffice(), f"-env:UserInstallation=file://{prof}", "--headless", "--norestore", *args],
                              capture_output=True, text=True, timeout=timeout)
    finally:
        shutil.rmtree(prof, ignore_errors=True)


def ensure_pdf(path, outdir=None, timeout=TIMEOUT):
    """-> path of a PDF for `path`. The PDF keeps the original base name; converted files are cached by content.
    Sheets are made to print one page wide with the sheet name in every page header (see office_post.py)."""
    path = os.path.abspath(path)
    kind = kind_of(path)
    if kind == "pdf":
        return path
    if kind == "unknown":
        raise ValueError(f"cannot read {os.path.basename(path)}: use pdf, docx, pptx, xlsx or an OpenDocument file")
    h = hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]
    out = os.path.join(outdir or CACHE_DIR, h)
    base = os.path.splitext(os.path.basename(path))[0]
    pdf = os.path.join(out, base + ".pdf")
    if os.path.exists(pdf) and os.path.getsize(pdf) > 0:
        return pdf
    os.makedirs(out, exist_ok=True)
    src = path
    if kind == "sheet":
        xlsx = path
        if not path.lower().endswith((".xlsx", ".xlsm")):             # xls / ods / csv -> xlsx first
            r = _soffice_run(["--convert-to", "xlsx", "--outdir", out, path], out, timeout)
            xlsx = os.path.join(out, base + ".xlsx")
            if not os.path.exists(xlsx):
                raise RuntimeError(f"conversion failed for {path}: {r.stdout[-300:]} {r.stderr[-300:]}")
        src = os.path.join(out, base + ".prepared.xlsx")
        prepare_xlsx(xlsx, src)
    r = _soffice_run(["--convert-to", "pdf", "--outdir", out, src], out, timeout)
    made = os.path.join(out, os.path.splitext(os.path.basename(src))[0] + ".pdf")
    if os.path.exists(made) and made != pdf:
        os.replace(made, pdf)
    if not os.path.exists(pdf):
        raise RuntimeError(f"conversion failed for {path}: {r.stdout[-300:]} {r.stderr[-300:]}")
    return pdf


def _selftest():
    import pymupdf
    d = tempfile.mkdtemp()
    f = os.path.join(d, "tiny.csv")
    open(f, "w").write("Arm,N\nPlacebo,80\nDrug,79\n")
    pdf = ensure_pdf(f, outdir=os.path.join(d, "out"))
    txt = pymupdf.open(pdf)[0].get_text()
    assert MARK in txt and "Placebo" in txt and "79" in txt, txt
    assert kind_of("a.PPTX") == "slides" and kind_of("a.pdf") == "pdf" and kind_of("a.xyz") == "unknown"
    assert ensure_pdf(pdf) == pdf
    shutil.rmtree(d, ignore_errors=True)
    print("convert_input selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        for f in sys.argv[1:]:
            print(f, "->", ensure_pdf(f), kind_of(f))
