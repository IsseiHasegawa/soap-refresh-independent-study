# The report

`main.pdf` is the report of this study; this folder holds its LaTeX source. The report was not submitted to a
journal or conference. It uses the TMLR LaTeX style files, copied unchanged from the official template
([`TMLR_STYLE.md`](TMLR_STYLE.md)), with the `[preprint]` option.

## Building

```
cd paper
latexmk -pdf main.tex
```

Checked with TeX Live 2022 (pdfTeX 1.40.22) and latexmk 4.76. To rebuild the tables and figures first, run
`python3 paper/scripts/make_tables.py` and `python3 paper/scripts/make_figures.py` from the repository root; see
[`../REPLICATION.md`](../REPLICATION.md) for which script makes which table and figure.

## Layout

| File | Contents |
|---|---|
| `main.tex` | Preamble and the order of the sections |
| `sections/` | One file per section |
| `tables/` | Tables (`.tex` tabular bodies) and `numbers.tex`, one macro per number quoted in the text, all written by `scripts/make_tables.py` (and `movement.tex` by `scripts/make_figures.py`) from the result files |
| `figures/` | Figures (PDF for LaTeX, PNG for viewing), all written by `scripts/make_figures.py` from the result files |
| `references.bib` | References. Each entry was checked against the original source |
| `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty`, `math_commands.tex`, `TMLR_STYLE_LICENSE` | The TMLR style files and their license, unchanged |

## Rules followed

- Every result value, table and figure comes from the project's own runs through a script; no result value is typed
  by hand (counts in the text, such as "in all six pairs", are written by hand).
- Exploratory results (Section 5 and Appendix D) are reported but not claimed until confirmed on new seeds.
