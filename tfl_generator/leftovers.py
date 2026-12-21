"""leftovers.py - two small cleaners for text that is not content.

toc_lines(texts)        input: list of line texts of ONE page            output: set of indexes (table-of-contents entries)
stamp_lines(per_page)   input: {page: [line text, ...]} for the document   output: {page: set(indexes)}
Stamp = a line that is only a link/DOI, or only "(continued)", and that comes back on several pages.
Pure functions, no globals. python leftovers.py --selftest
"""
import re
import sys

# ---- thresholds
TOC_MIN = 3             # a page needs at least this many dotted-leader lines to count as a contents page
STAMP_PAGES = 3         # a stamp must come back on at least this many pages
LEADER = re.compile(r"(?:\.{4,}|(?:\.\s){4,})\s*[\divxlc]{1,5}\s*$", re.I)
LINK = re.compile(r"^(?:https?://|www\.|doi:?\s*10\.)\S+$", re.I)
CONT = re.compile(r"^\(?\s*(?:table|figure|fig\.?)?\s*\d*\s*continued\s*\)?\.?$", re.I)


def template(t):
    return re.sub(r"\d+", "#", t.strip().lower())


def toc_lines(texts):
    idx = {i for i, t in enumerate(texts) if LEADER.search(t.strip())}
    if len(idx) < TOC_MIN:
        return set()
    return idx


def stamp_lines(per_page):
    seen = {}
    for p, ts in per_page.items():
        for i, t in enumerate(ts):
            t = t.strip()
            if LINK.match(t) or CONT.match(t):
                seen.setdefault(template(t), []).append((p, i))
    out = {p: set() for p in per_page}
    for k, v in seen.items():
        if len({p for p, _ in v}) >= STAMP_PAGES:
            for p, i in v:
                out[p].add(i)
    return out


def selftest():
    toc = ["TABLE OF CONTENTS", "1 Intro ................ 5", "2 Methods ......... 7", "3 Results ........ 9", "Some text."]
    assert toc_lines(toc) == {1, 2, 3}, toc_lines(toc)
    assert toc_lines(["Intro .... 5", "text"]) == set()
    pp = {p: ["text", "https://doi.org/10.1371/journal.pmed.00%d.g00%d" % (p, p), "(continued)"] for p in range(4)}
    pp[9] = ["https://doi.org/10.1/abc", "other"]
    r = stamp_lines(pp)
    assert r[0] == {1, 2} and r[9] == set(), r
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
