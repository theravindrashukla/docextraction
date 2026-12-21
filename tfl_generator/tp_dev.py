"""Try table_post on saved pre-post JSON: python tp_dev.py name"""
import sys, json, copy, pymupdf, table_post as tp
PDF = {"213172": "gsk_213172_csr.pdf", "201097": "gsk_201097_csr.pdf", "cdisc": "cdisc_pilot_csr.pdf", "sas10014": "gsk_sas10014_csr.pdf", "sam40008": "gsk_sam40008_csr.pdf", "205021": "gsk_205021_csr.pdf"}
for n in sys.argv[1:] or PDF:
    a = json.load(open(f"../real_test/plan_runs/tables_pre/{n}.json"))
    doc = pymupdf.open("../real_test/public/" + PDF[n])
    sizes = {i + 1: (doc[i].rect.width, doc[i].rect.height) for i in range(doc.page_count)}
    before = [i for i in a["items"] if i["type"] == "table"]
    items, st = tp.process(copy.deepcopy(a["items"]), sizes)
    after = [i for i in items if i["type"] == "table"]
    print(f"== {n}: tables {len(before)} -> {len(after)}  stats {st}")
    for t in after:
        multi = len(t["pages"]) > 1
        flag = t["quality"]["n_suspect"] or t["quality"]["ragged_rows"]
        if multi or flag or t["footnotes"] and "-v" in sys.argv:
            print(f"   pages {t['pages']} {t['key'][:45]!r} rows {len(t['rows'])} hdr_rows+{t['header_rows_n']} foot {len(t['footnotes'])} groups {len(t['group_rows'])} sub {len(t.get('subtables', []))} dropped {t.get('dedup_dropped',0)} suspect {t['quality']['n_suspect']} ragged {t['quality']['ragged_rows']}")
