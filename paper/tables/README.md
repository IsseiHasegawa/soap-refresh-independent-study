# Tables of the report

Every file here is written by `paper/scripts/make_tables.py` (and `movement.tex` by `paper/scripts/make_figures.py`)
from the result files; nothing is typed by hand. The files hold only the tabular environments or LaTeX macros; the
captions are in `paper/sections/`. To rebuild them, run `python3 paper/scripts/make_tables.py` from the repository root.

| File | In the report | Contents | From |
|---|---|---|---|
| `tab1_design.tex` | Table 1 (Section 3) | Values fixed before the confirmatory runs: tolerance, post-branch factors of A and B, rotation speeds | `results/regression_r2/R2_numbers.json` |
| `tab2_verdicts.tex` | Table 2 (Section 4) | Preregistered judgments of H3 and H4, manipulation checks, pairs meeting the preregistered condition for "tracks the curvature"; `s` marks judgments sensitive to the choice of the factor (decision D11) | `R2_numbers.json` |
| `tabB1_h2.tex` | Table 3 (Appendix B) | The other preregistered test (H2, arm C) | `R2_numbers.json` |
| `tabC1_multipliers.tex` | Table 4 (Appendix C) | Post-branch learning-rate factors | `R2_numbers.json` |
| `tabA1_numbers.tex` | Table 5 (Appendix C) | Means and 99% intervals of Delta_BA and E | `R2_numbers.json` |
| `tabC2_ratio.tex` | Table 6 (Appendix C) | Tolerance and Delta_BA (H fixed) as changes of the geometric-mean area; added after the results | `R2_numbers.json` |
| `tabD1_x1.tex` | Table 7 (Appendix D) | Judgments under re-chosen factors (exploration X1) | `R2_numbers.json` and the X1 outputs in `results/explore_mult_2026-11-27/` |
| `numbers.tex` | text | One macro for every result value quoted in the text | `R2_numbers.json`, the X1 outputs, the run records and `env.json` files |
| `movement.tex` | Section 2.2 | Medians of the basis movement quoted in the text | the run records of `results/regression_r2/` |
