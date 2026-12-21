# Output JSON

`extract()` returns a `Result` (a dict). Top level:

| field | meaning |
|---|---|
| `file`, `source_kind` | input name; `pdf`, `docx`, `slides`, `sheet` |
| `scan` | true if the OCR route was used |
| `pages_total`, `pages_done` | pages in file / pages processed |
| `removed` | text removed as running header/footer/stamp/watermark: `{text, reason, pages}` |
| `items` | reading-order list of section / table / figure |
| `stats` | counters (`tables`, `figures`, `post_merged`, ...) |

## section
`{type:"section", key, level, page, continued, value, value_fmt}` — `key` = heading, `value` = text up to the next heading (paragraphs split by blank line), `value_fmt` = same with simple formatting marks.

## table
`{type:"table", key, page, pages, bbox, header, rows, page_rows, columns, footnotes, group_rows, quality, source, layout_conf, ...}`
- `key` = caption (e.g. "Table 14-2.01 ..."); `header` list of cells; `rows` list of lists (cells are strings, copied from the text layer/OCR)
- `pages` all pages of a multipage table (joined); `page_rows` rows per page
- `footnotes` notes under the table with links to cells; `group_rows` indexes of sub-heading rows; `nested` nested table if any
- `quality` ragged rows, suspected merged cells

## figure
`{type:"figure", key, page, bbox, has_caption, image, svg, svg_kind, svg_file, labels}`
- `svg` = the figure as one SVG string (vector copied; pictures traced; text stays text); `image` = PNG path
- `labels` = `{ticks, x_label, y_label, legend, other}` text found inside the figure (rule based, see `_core/figure_text.py`)
