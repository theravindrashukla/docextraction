"""Garbled text layer: some PDFs store text with a shifted character code (e.g. 'Healthy' is stored as '+HDOWK').
One job: find out if a text is shifted, find the shift, and decode it. Pure functions on strings, no PDF access.

  word_ratio(text)      share of letter words (4+ letters) that are known English or clinical words
  best_shift(text)      (shift, ratio) with the best ratio over shifts -40..+40 (0 = text is fine)
  is_garbled(text)      True when the text is not readable but some shift makes it readable
  decode(text, shift)   text with every character code moved by shift (0x03 + 29 gives a space)
  fix(text)             decode with the best shift if is_garbled, else the same text

Settings: MIN_WORDS, GOOD, GAIN.
usage: python garbled.py --selftest   |   python garbled.py file.pdf [page]"""
import re, sys

MIN_WORDS = 8          # fewer words than this: do not decide
GOOD = 0.5             # a readable text has at least this share of known words
GAIN = 0.25            # a shift must beat the plain text by this much

_WORDS = None


def words():
    global _WORDS
    if _WORDS is None:
        w = set()
        try:
            w = {x.strip().lower() for x in open("/usr/share/dict/words", errors="ignore") if x.strip().isalpha()}
        except OSError:
            pass
        w |= set("""the and for with that this from were was are not have has had been study subjects patients treatment
            dose part analysis period screening visit data table figure healthy adult drug placebo concentration time
            parameters pharmacokinetic population safety day days hour hours sequence primary secondary""".split())
        _WORDS = w
    return _WORDS


def word_ratio(text):
    ws = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", text)]
    if len(ws) < MIN_WORDS:
        return None
    k = words()
    return sum(w in k for w in ws) / len(ws)


def decode(text, shift):
    out = []
    for ch in text:
        c = ord(ch) + shift
        out.append(chr(c) if 32 <= c < 127 and ord(ch) < 127 and ch not in "\n\r\t" else ch)      # \x03 + 29 = space
    return "".join(out)


def best_shift(text):
    base = word_ratio(text)
    best = (0, base or 0.0)
    for s in range(-40, 41):
        if s == 0:
            continue
        r = word_ratio(decode(text, s))
        if r is not None and r > best[1]:
            best = (s, r)
    return best


def is_garbled(text):
    base = word_ratio(text)
    if base is None or base >= GOOD:
        return False
    s, r = best_shift(text)
    return s != 0 and r >= GOOD and r - base >= GAIN


def fix(text):
    if not is_garbled(text):
        return text
    return decode(text, best_shift(text)[0])


def _selftest():
    plain = "Healthy Adult Subjects will receive the study drug in a fixed sequence. The screening period is followed by treatment period one."
    shifted = "".join(chr(ord(c) - 29) if 32 <= ord(c) < 127 else c for c in plain)
    assert not is_garbled(plain)
    assert is_garbled(shifted), word_ratio(shifted)
    assert best_shift(shifted)[0] == 29, best_shift(shifted)
    assert fix(shifted).lower().startswith("healthy adult subjects"), fix(shifted)[:40]
    assert fix(plain) == plain
    assert "\n" in fix(shifted.replace("\x03", "\n", 1)) and "'" not in fix(shifted.replace("\x03", "\n", 1))
    assert word_ratio("12 34") is None
    print("garbled selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        import pymupdf
        d = pymupdf.open(sys.argv[1])
        for i in ([int(sys.argv[2]) - 1] if len(sys.argv) > 2 else range(d.page_count)):
            t = d[i].get_text()
            print(i + 1, "garbled" if is_garbled(t) else "ok", word_ratio(t), best_shift(t)[0])
