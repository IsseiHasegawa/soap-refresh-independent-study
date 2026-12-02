# Pinned reference implementation of SOAP

`soap.py` and `LICENSE` in this folder are verbatim copies from the official repository. They are not edited
(research rule 4); all interventions live in `src/srf/optim.py`, which inherits from the class in `soap.py`.

| Item | Value |
|---|---|
| Repository | https://github.com/nikhilvyas/SOAP |
| Commit | `a1e553530fde97d0e6b307d7c82ac6d38b072340` (2024-12-02, "Merge pull request #18 from nikhilvyas/mkwun") |
| Copied on | 2026-11-18, from a clone made the same day (HEAD of the default branch) |
| SHA-256 of `soap.py` | `9e9021335ad02371584622fa256e73fe75f3eb74446a8d8a216e956534148f6b` |
| SHA-256 of `LICENSE` | `c77e3df866b9eed32fa87976d0d9f1912d8a6fb697ce522cecdc0d5dee309188` |
| License | MIT (Copyright (c) 2024 Nikhil Vyas) |

`tests/test_acceptance.py` fails if the SHA-256 of `soap.py` changes.

## What the pinned code does (read on 2026-11-18)

- Defaults: `lr=3e-3`, `betas=(0.95, 0.95)`, `shampoo_beta=-1` (the factors use `betas[1]`), `eps=1e-8`,
  `weight_decay=0.01`, `precondition_frequency=10`, `max_precond_dim=10000`, `merge_dims=False`,
  `precondition_1d=False`, `normalize_grads=False`, `correct_bias=True`.
- The first call only initializes the factors and the eigenbases (exact `eigh`); it makes no parameter update.
- Each later call projects the gradient with the current bases, updates the first and second moments in the
  projected coordinates, applies the update, and only then updates the factors with the same gradient.
- Every `precondition_frequency` updates, each basis is refreshed by one power-iteration step followed by QR.
  Before that step the columns are re-sorted by the estimated eigenvalues, and the second moment
  (`exp_avg_sq`) is permuted with the same order. It is not rotated into the new basis.
- The first moment is rotated: it is projected back to the original coordinates before the refresh and
  projected again with the new bases.
- The eigenbases are computed in float32 whatever the parameter dtype is.
