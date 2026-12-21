"""Checks for the TEXT thread on the synthetic PDFs. python text_check.py [footers junk columns format]"""
import sys, json, re, os, collections
import doc_extract as d

OUT = "../real_test/plan_runs/text_synth"
FIG = "/tmp/claude-1000/s/913613800340/scratchpad/text_figs"


def flat(res):
    parts = []
    for it in res["items"]:
        if it["type"] == "section":
            parts.append(it["key"]); parts.append(it.get("value") or "")
        elif it["type"] == "table":
            parts.append(it["key"]); parts += [c for r in [it["header"]] + it["rows"] for c in r]; parts += it.get("notes", [])
        else:
            parts.append(it["key"])
    return "\n".join(parts)


def run(name, **kw):
    return d.run(f"{OUT}/{name}.pdf", None, FIG, **kw)


def footers():
    t = json.load(open(f"{OUT}/footers.json")); res = run("footers", tables=False, figures=False)
    text = flat(res)
    left = [f for f in t["forbid"] if f in text]
    keys = [i["key"] for i in res["items"] if i["type"] == "section" and i["key"]]
    hit = sum(any(h in k for k in keys) for h in t["headings"])
    words = collections.Counter(re.findall(r"[a-z]+", text.lower()))
    print(f"footers: leftover marks {left}; headings found {hit}/{len(t['headings'])}; sections {len(keys)}")
    return not left and hit == len(t["headings"])


def junk(kind):
    t = json.load(open(f"{OUT}/junk_{kind}.json")); res = run(f"junk_{kind}")
    text = flat(res)
    left = [f for f in t["forbid"] if f in text]
    heads = sum(h in text for h in t["body"])
    tabs = [i for i in res["items"] if i["type"] == "table"]
    cells = sum(1 for tb in t["table"] for r in tb for c in r if c in text)
    tot = sum(len(r) for tb in t["table"] for r in tb)
    figs = [i for i in res["items"] if i["type"] == "figure"]
    ok_tab = 0
    for tb in t["table"]:
        for x in tabs:
            if [x["header"]] + x["rows"] == tb:
                ok_tab += 1; break
    print(f"junk_{kind}: leftover {left}; headings {heads}/{len(t['body'])}; table cells {cells}/{tot}; tables exact {ok_tab}/{len(t['table'])}; figure items {len(figs)}; removed {[r['text'][:20] for r in res['removed']][:4]}")
    return not left and heads == len(t["body"]) and ok_tab == len(t["table"]) and not figs


def columns(name="columns"):
    t = json.load(open(f"{OUT}/{name}.json")); res = run(name, tables=False, figures=False)
    secs = {i["key"]: re.sub(r"\s+", " ", i.get("value") or "") for i in res["items"] if i["type"] == "section"}
    good = 0
    for q in t:
        l, r = secs.get(q["left_head"], ""), secs.get(q["right_head"], "")
        good += l.startswith(q["left_first"]) and l.endswith(q["left_last"]) and r.startswith(q["right_first"]) and len(l.split()) > 100
    print(f"{name}: column text complete and in order on {good}/{len(t)} pages")
    return good == len(t)


def fmt():
    res = run("format", tables=False, figures=False)
    for it in res["items"]:
        print(json.dumps({k: it[k] for k in it if k in ("key", "level", "value", "value_fmt")}, ensure_ascii=False)[:600])


if __name__ == "__main__":
    which = sys.argv[1:] or ["footers", "junk", "columns", "format"]
    ok = {}
    if "footers" in which: ok["footers"] = footers()
    if "junk" in which:
        for k in ("diagonal", "lightbig", "imagewm", "signature", "stamp", "dirt", "barcode"):
            ok["junk_" + k] = junk(k)
    if "columns" in which:
        ok["columns"] = columns(); ok["columns_inter"] = columns("columns_inter")
    if "format" in which: fmt()
    print(ok)
