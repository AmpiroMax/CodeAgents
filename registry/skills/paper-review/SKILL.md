---
name: paper-review
description: Literature review of scientific papers on a topic — find them with paper_search, read the key sections with read_pdf, write report.md with [n] citations and a comparison table.
---
# Paper review

## 1. Find (2-4 searches)
- `paper_search {"query": "<topic>", "limit": 8}`; for recent work add `"sort": "date"` and
  `"year_from": 2024`. Retry with synonyms / the method's name if results are off-topic.
- Pick 5-8 papers from title + abstract: on-topic first, then a mix of highly cited and
  recent. Keep each one's arxiv_id or pdf_url, authors, year, venue.

## 2. Read in pieces — never the whole PDF
- `read_pdf {"url": "<arxiv_id>", "find": "Abstract", "max_chars": 3000}`, then
  `"find": "Method"` (or Approach), `"Results"` (or Experiments), `"Conclusion"`.
  A miss returns the paper outline — retry with a heading from it.
- Right after each paper, APPEND a block to `notes.md` (write_file/edit_file):
  exact title, authors (copy them from `header`/paper_search — never from memory),
  year, arXiv id/URL, problem, method, data/benchmarks, key numbers with units,
  limitations. Old tool output gets cut from your context as you go, so the notes
  file is your only reliable memory. Don't re-read a paper you already noted.
- Many papers and you can use `task`? Delegate one paper per call: "Read arXiv <id> with
  read_pdf (Abstract, Method, Results). Return problem, method, datasets, main numbers,
  limitations in ≤150 words."

## 3. Write report.md
- First `read_file notes.md` and write the report ONLY from it: anything that is not in
  the notes (authors, numbers, hardware) is unknown — say so or re-read the paper.
- Sections: title; Summary (3-5 sentences); Background; one section per theme or
  approach (not per paper); Comparison table; Open problems; References.
- Every factual claim cites its source: "… reaches 92% success [3]". Numbers only from
  what you actually read — never invent results, authors or years.
- Comparison table:
  `| Paper | Year | Method | Data / setting | Key result | Limitations |`
- References numbered in order of first citation:
  `[n] Authors (Year). Title. Venue. URL`
- Save it (write_file report.md; in research mode save_report), then read it back and
  check: every [n] in the text is in References and vice versa, every table row has the
  same number of `|` columns.
