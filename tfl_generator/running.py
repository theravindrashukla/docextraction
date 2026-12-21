"""Running headers and footers by template: the whole line is mostly fixed, some tokens change from page to page
(page numbers, dates, times, subject and report ids, file names). The changing tokens are masked and lines whose
masked text is the same on many pages at the same place are running lines.

Pure functions, plain str in / str or bool out:
  template(text)            -> masked, lower-case template string ('page # of #')
  informative(template)     -> True when the template has enough letters to be a running line
  alike(texts, need=0.5)    -> True when texts that change from page to page still look like one line
The page counting and the zones are decided by the caller (doc_extract.find_running).
Self-test: python running.py --selftest"""
import re

# ---- settings
MIN_LETTERS = 3          # letters a template needs before it can be a running line
ALIKE_NEED = 0.5         # mean similarity of the masked texts of one position over many pages
ALIKE_SAMPLE = 12        # how many pages are compared

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
_RULES = [
    (re.compile(rf"(?i)\b\d{{1,2}}[-/ .]?{_MONTH}[-/ .]?\d{{2,4}}\b"), "#"),           # 12DEC2026, 12-Dec-2026
    (re.compile(rf"(?i)\b{_MONTH}[-/ .]?\d{{1,2}}(?:st|nd|rd|th)?,?[-/ .]?\d{{2,4}}\b"), "#"),   # June 26, 2006
    (re.compile(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b"), "#"),                            # 2026-12-14
    (re.compile(r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b"), "#"),                          # 14/12/2026
    (re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]m)?\b", re.I), "#"),              # 14:03
    (re.compile(r"(?i)\b(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\b,?"), "~"),              # weekday names
    (re.compile(r"\b[A-Za-z]*\d[A-Za-z0-9]*(?:[-_./][A-Za-z0-9]+)*\b"), "#"),           # ids and file names with a digit
    (re.compile(r"\d+(?:[.,]\d+)*"), "#"),
]


def template(text):
    t = re.sub(r"\s+", " ", text).strip()
    for rx, rep in _RULES:
        t = rx.sub(rep, t)
    t = re.sub(r"(?:#\s*[-/.,:]?\s*)+#", "#", t)                                         # runs of masks
    return re.sub(r"\s+", " ", t).strip().lower()


def informative(tpl):
    """A template with letters in it (not just masks and punctuation) can be a running line."""
    return len(re.findall(r"[a-z]", tpl.replace("~", ""))) >= MIN_LETTERS or ("#" in tpl and len(tpl) >= 5 and "page" in tpl)


def alike(texts, need=ALIKE_NEED):
    """Texts that change from page to page but are still the same line (a header with other ids) look alike;
    ordinary body lines that happen to start every page at the same place do not."""
    import difflib
    ts = [t for t in texts][:ALIKE_SAMPLE]
    if len(ts) < 3:
        return True
    ref = ts[0]
    r = [difflib.SequenceMatcher(None, template(ref), template(t)).ratio() for t in ts[1:]]
    return sum(r) / len(r) >= need


def _selftest():
    assert template("Page 5 of 12") == "page # of #"
    assert template("Protocol ABC-123 | Listing 16.2.5 | Printed 14DEC2026 12:41") == template("Protocol ABC-123 | Listing 16.2.6 | Printed 15DEC2026 09:02")
    assert template("Subject 1007-23  Visit 2") == "subject # visit #"
    assert informative(template("Study XYZ-301 - Confidential"))
    assert not informative(template("12"))
    assert alike(["Subject 101-01 Visit 1", "Subject 102-07 Visit 2", "Subject 103-13 Visit 3"])
    assert not alike(["The study enrolled adults", "Safety was assessed at every visit", "Efficacy was analysed in the population"])
    print("running.py selftest ok")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
