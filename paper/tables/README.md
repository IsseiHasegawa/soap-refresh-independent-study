# Tables of the report

Every file here is written by `paper/scripts/make_tables.py` (and `movement.tex` by `paper/scripts/make_figures.py`)
from the result files; nothing is typed by hand. The files hold only the tabular environments or LaTeX macros; the
captions are in `paper/sections/`. To rebuild them, run `python3 paper/scripts/make_tables.py` from the repository root.

| File | In the report | Contents | From |
|---|---|---|---|
| `tab1_design.tex` | Table 1 (Section 3) | Values fixed before the confirmatory runs: tolerance, post-branch multipliers of A and B, rotation speeds | `results/regression_r2/R2_numbers.json` |
| `tab2_verdicts.tex` | Table 2 (Section 4) | Preregistered judgments of H3 and H4, manipulation checks, pairs meeting the preregistered condition for "tracks the curvature"; `s` marks judgments sensitive to the choice of the multiplier (and H4 where it is no longer interpreted then) | `R2_numbers.json` |
| `tabE1_kappa.tex` | Table 3 (Section 5.4) | log10 kappa of each basis at the last call; added after the results | `results/explore_extra_2026-12-02/extra_numbers.json` |
| `tabA2_speeds.tex` | Table 4 (Appendix A) | Rotation effect, fit of each basis and manipulation check at every speed of the pilot | `extra_numbers.json` (from `results/regression_r1/manipulation_check.json`) and `R2_numbers.json` |
| `tabB1_h2.tex` | Table 5 (Appendix B) | The other preregistered test (H2, arm C) | `R2_numbers.json` |
| `tabC1_multipliers.tex` | Table 6 (Appendix C) | Post-branch learning-rate multipliers | `R2_numbers.json` |
| `tabA1_numbers.tex` | Table 7 (Appendix C) | Means and 99% intervals of Delta_BA (H fixed and, added after the results, at the primary speed) and E | `R2_numbers.json`, `extra_numbers.json` |
| `tabC2_ratio.tex` | Table 8 (Appendix C) | Tolerance and Delta_BA (H fixed) as changes of the geometric-mean area; added after the results | `R2_numbers.json` |
| `tabC3_basis.tex` | Table 9 (Appendix C) | Value of the basis, reset effect and the tolerance measured again on the confirmatory seeds | `R2_numbers.json` |
| `tabD1_x1.tex` | Table 11 (Appendix D) | Judgments under re-chosen multipliers (exploration X1) | `R2_numbers.json` and the X1 outputs in `results/explore_mult_2026-11-27/` |
| `numbers.tex` | text | One macro for every result value quoted in the text | `R2_numbers.json`, `extra_numbers.json`, the X1 outputs, the run records and `env.json` files |
| `movement.tex` | Section 2.2 | Medians of the basis movement quoted in the text | the run records of `results/regression_r2/` |

Table 10 (Appendix C: values of the design and how each was set) holds no results and is written in `paper/sections/appendix.tex`.
