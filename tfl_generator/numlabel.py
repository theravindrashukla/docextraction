"""numlabel.py - join a section number that stands alone ("6." at the left margin) with the heading text on the same row.

Input : lines = list of dict(text, bbox, size, bold, dir, spans?)   Output: new list, number lines merged into the heading line.
Pure function. Only bold, same-size pairs are joined, so row labels of tables are left alone.
python numlabel.py --selftest
Also joins a caption label ("Table 5") that stands apart from its title.
"""
import re
import sys

# ---- thresholds
MAX_GAP = 14.0          # most distance between number and text, in font sizes
SAME_SIZE = 0.6         # points of size difference allowed
NUM = re.compile(r"^(\d{1,2}(\.\d{1,3}){0,4}\.?|(?i:table|figure|listing|fig\.?)\s*[\dA-Z][\w.\-]*)$")


def join(lines):
    out, gone = [], set()
    for i, q in enumerate(lines):
        if i in gone:
            continue
        if NUM.match(q["text"].strip()) and q.get("bold") and abs(q["dir"][0]) > 0.99:
            yc = (q["bbox"][1] + q["bbox"][3]) / 2
            cand = [j for j, r in enumerate(lines) if j != i and j not in gone and r.get("bold")
                    and abs((r["bbox"][1] + r["bbox"][3]) / 2 - yc) < 0.35 * q["size"]
                    and 0 <= r["bbox"][0] - q["bbox"][2] <= MAX_GAP * q["size"]
                    and abs(r["size"] - q["size"]) <= SAME_SIZE and re.match(r"[A-Za-z]", r["text"])]
            others = [r for j, r in enumerate(lines) if j != i and j not in cand and
                      abs((r["bbox"][1] + r["bbox"][3]) / 2 - yc) < 0.35 * q["size"]]
            if cand and not any(q["bbox"][2] <= o["bbox"][0] <= lines[cand[0]]["bbox"][0] for o in others):
                r = lines[min(cand, key=lambda j: lines[j]["bbox"][0])]
                gone.add(lines.index(r))
                m = dict(r)
                m["text"] = q["text"].strip() + " " + r["text"]
                m["bbox"] = (q["bbox"][0], min(q["bbox"][1], r["bbox"][1]), r["bbox"][2], max(q["bbox"][3], r["bbox"][3]))
                m["spans"] = q.get("spans", []) + [dict(text=" ", bold=False, italic=False, pos="")] + r.get("spans", [])
                out.append(m)
                continue
        out.append(q)
    return out


def selftest():
    mk = lambda t, x0, x1, y, b=True: dict(text=t, bbox=(x0, y, x1, y + 14), size=14.0, bold=b, dir=(1.0, 0.0))
    ls = [mk("6.", 58, 70, 60), mk("SAFETY RESULTS", 148, 300, 60), mk("text", 58, 100, 120, False)]
    r = join(ls)
    assert [x["text"] for x in r] == ["6. SAFETY RESULTS", "text"], r
    r3 = join([mk("Table 5", 98, 136, 158), mk("Reasons for eDRC", 170, 300, 158)])
    assert r3[0]["text"] == "Table 5 Reasons for eDRC", r3
    ls2 = [mk("1", 58, 66, 60, False), mk("Mean", 148, 180, 60, False)]
    assert len(join(ls2)) == 2
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
