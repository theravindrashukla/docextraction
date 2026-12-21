# Rules and thresholds (`docextract.tune`)

| name | default | meaning |
|---|---|---|
| low_start / high_start | 0.55 / 0.40 | a table piece ending below `low_start` of the page height may continue on the next page, which must start above `high_start` |
| header_sim | 0.5 | share of header words shared with previous piece = same table |
| header_sim_dup | 0.6 | header Jaccard above this = repeated header |
| col_slack | 1 | columns may differ by this many when headers match |
| dup_text_share / dup_text_numeric | 0.9 / 0.5 | paragraph whose words lie in the table (and are numeric) is a duplicate of it |
| footnote_max_len / footnote_wrap_len | 700 / 240 | max length of a footnote / of a wrapped footnote line |
| list_first_share / list_prose_share | 0.6 / 0.6 | bullet list read as table: share of rows with empty first cell / prose |
| axis_num_share / axis_max_words | 0.75 / 4 | chart axis numbers read as a table |
| group_min_value_rows | 1 | rows under a sub-heading row |
| sub_filled_share | 0.6 | a sub-table header fills at least this share of columns |

Heading rules (`doc_extract.heading_info`): a line is a heading if it is larger than body (×1.12; scan ×1.3), or bold (≤100 chars, ≤3 bold lines in a row), or numbered (`1.2.3 Title`, appendix `A.3.1. Title` in bold), or all capitals (scan, one line).
Caption rules: `Table|Listing|Figure N...` at line start, not a sentence (`Figure 6.17. The trend is ...` is body text).
