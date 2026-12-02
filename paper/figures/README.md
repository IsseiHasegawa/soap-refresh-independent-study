# Figures of the report

Every figure here is drawn by `paper/scripts/make_figures.py` from the result files; no figure is drawn or edited by
hand. Each figure is saved as PDF (used by LaTeX) and PNG (for viewing). To redraw them, run
`python3 paper/scripts/make_figures.py` from the repository root.

| File | In the report | Contents | From |
|---|---|---|---|
| `fig1_design` | Figure 1 (Section 1) | Schematic of the branching design (no data) | none |
| `fig2_basis_movement` | Figure 2 (Section 2.2) | With H fixed, the basis of arm A still moves at every refresh (descriptive, no test) | the run records of `results/regression_r2/` |
| `fig3_h3_h4` | Figure 3 (Sections 4.1, 4.2) | Delta_BA with H fixed (H4) and the rotation effect E (H3) at the registered multipliers | `results/regression_r2/R2_numbers.json` |
| `fig4_manipulation_check` | Figure 4 (Section 4.3) | Manipulation check d | `R2_numbers.json` |
| `fig5_multiplier_one` | Figure 5 (Section 5.1) | Delta_BA with the post-branch learning rate tuned and unchanged (multiplier 1) | `R2_numbers.json` |
| `figA1_new_seeds` | Figure 6 (Appendix D) | The registered analysis on new seeds (exploration X1b) against the confirmatory seeds | `R2_numbers.json`, `results/explore_mult_2026-11-27/X1b_registered_numbers.json` |
