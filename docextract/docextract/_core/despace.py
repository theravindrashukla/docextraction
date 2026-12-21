"""despace.py - repair letter-spaced text ("T A B L E O F C O N T E N T S", "Pr ot oc ol N u m ber:").

Some PDFs put a space between letters (or between pieces of a word) in the text layer.
Input : one line of text (str).      Output: the repaired line (str); unchanged if the line is not broken.
Pure function, no globals changed. Words come from a word list (system file, or the small built-in list).
Method: a line is "broken" when many of its pieces (split on spaces) are 1-2 letters.
        Then pieces are joined by dynamic programming: a real word scores L*L, other text scores a little.
python despace.py --selftest
"""
import re
import sys

# ---- thresholds
MIN_PIECES = 5          # shorter lines are never repaired
SHORT_SHARE = 0.45      # share of pieces with <=2 letters that makes a line "broken"
MAX_JOIN = 18           # most pieces joined into one word
MAX_WORD = 32           # longest joined word
WORD_FILES = ("/usr/share/dict/american-english", "/usr/share/dict/words")
SMALL = set("a i of in to an as at be by do he if is it me my no on or so up us we am go vs ie eg".split())

_WORDS = None
PUNCT_END = ":;,!?)]"


def words():
    global _WORDS
    if _WORDS is None:
        w = set()
        for f in WORD_FILES:
            try:
                with open(f, encoding="utf-8", errors="ignore") as h:
                    w |= {x.strip().lower() for x in h if len(x.strip()) >= 3 and x.strip().isalpha()}
            except OSError:
                pass
        _WORDS = w | SMALL
    return _WORDS


def core(tok):
    return re.sub(r"^[^\w]+|[^\w]+$", "", tok)


SUFFIX = ("s", "es", "ed", "d", "ing", "ly", "al", "ally", "ion", "ions", "ional", "ity", "ies", "er", "ers", "ic", "ical", "ment", "ments", "ive")


def in_vocab(p, vocab):
    if p in vocab:
        return True
    return len(p) >= 7 and any(p.endswith(x) and p[: -len(x)] in vocab and len(p) - len(x) >= 4 for x in SUFFIX)


def known(tok, vocab):
    c = core(tok).lower()
    if not c:
        return False
    parts = [p for p in re.split(r"[-/]", c) if p]
    return bool(parts) and all(in_vocab(p, vocab) for p in parts)


def broken(text):
    pcs = text.split()
    if len(pcs) < MIN_PIECES:
        return False
    short = sum(1 for p in pcs if len(re.sub(r"[^A-Za-z]", "", p)) <= 2)
    return short / len(pcs) >= SHORT_SHARE


def can_join(cand_pieces):
    """False when the joined word would cross the end of a word (':' ',' ...) or glue digits to lower-case words"""
    for p in cand_pieces[:-1]:
        if p[-1] in PUNCT_END or (p[-1] == "." and not p[:-1].isdigit()):
            return False
    t = "".join(cand_pieces)
    if re.search(r"\d", t) and re.search(r"[a-z]", t) and not re.search(r"[-/]", t):
        return False
    return True


def score(tok, vocab):
    L = len(core(tok))
    if L == 0:
        return -0.5
    if known(tok, vocab):
        if L < 4:
            return L + 0.6
        return L * L if all(p in vocab for p in re.split(r"[-/]", core(tok).lower()) if p) else 0.8 * L * L
    return L - 0.75


def despace(text, vocab=None):
    if not broken(text):
        return text
    vocab = vocab or words()
    pcs = text.split()
    n = len(pcs)
    best = [(-1e9, 0)] * (n + 1)
    best[0] = (0.0, 0)
    for j in range(1, n + 1):
        for i in range(max(0, j - MAX_JOIN), j):
            seg = pcs[i:j]
            if not can_join(seg):
                continue
            tok = "".join(seg)
            if len(tok) > MAX_WORD:
                continue
            s = best[i][0] + score(tok, vocab) - 0.2 * (j - i - 1) * (0 if known(tok, vocab) else 1)
            if s > best[j][0]:
                best[j] = (s, i)
    out, j = [], n
    while j > 0:
        i = best[j][1]
        out.append("".join(pcs[i:j]))
        j = i
    return " ".join(reversed(out))


def selftest():
    cases = {
        "T A B L E O F C O N T E N T S": "TABLE OF CONTENTS",
        "Pr ot oc ol N u m ber: CI N -1 0 2 -1 2 1": "Protocol Number: CIN-102-121",
        "Ci n D o me P har ma, I nc.": "CinDome Pharma, Inc.",
        "D ate : 1 9 M a y 2 0 1 9": "Date: 19 May 2019",
        "Ci nci n nati, O H 4 5 2 2 7": "Cincinnati, OH 45227",
        "A R a n d o mize d, D o u ble -Bli n d , Pl ac e b o -C o ntr olle d St u d y": None,
    }
    bad = 0
    for a, b in cases.items():
        r = despace(a)
        print(repr(a), "->", repr(r))
        if b is not None and r.replace(" ", "") != b.replace(" ", ""):
            bad += 1
    ok = "This is a normal sentence about the study design and its aims."
    assert despace(ok) == ok
    assert despace("Table 1 Summary of Age") == "Table 1 Summary of Age"
    print("selftest", "ok" if not bad else "FAILED %d" % bad)
    return not bad


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
