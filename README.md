# soap-refresh-independent-study

Code, data and report of a preregistered branching study of SOAP's eigenbasis refresh in linear regression.

Issei Hasegawa, Allegheny College. Final deliverables of CMPSC 590-01 Independent Study, Fall 2026.

## Deliverables

| Required | Where |
|---|---|
| (a) Report | [`paper/main.pdf`](paper/main.pdf) (LaTeX source in [`paper/`](paper/)) |
| (b) Data | [`results/`](results/): the record of every run and the outputs of every analysis. The data are synthetic and are generated from seeds by the code; nothing is downloaded |
| (c) Source code | [`src/srf/`](src/srf/), [`scripts/`](scripts/), [`tests/`](tests/), and the pinned official SOAP implementation in [`third_party/soap/`](third_party/soap/) |
| (d) Running and replicating | this README and [`REPLICATION.md`](REPLICATION.md) |

## The study in brief

SOAP runs Adam in the eigenbasis of Shampoo's preconditioner and recomputes ("refreshes") that basis every few
steps. The study asks whether the benefit of the refresh depends on what drives the change in the gradient
statistics: the curvature or the residuals. In a 1 x 64 linear regression with Gaussian inputs, SOAP is branched
from identical optimizer states into an arm that keeps refreshing the basis (A) and an arm that freezes it (B),
while the input covariance H is either held fixed or rotated after the branch point. The results were judged by
rules preregistered before the confirmatory runs (180 seeds, 2,340 jobs, CPU only).

In the primary task, at the rotation speed chosen in a pilot as the one with the largest effect, rotating H
increased the cost of stopping the refresh, relative to fixed H, by more than the preregistered tolerance, and with
H fixed the cost of stopping was smaller than the tolerance. At that speed, however, the refreshed basis could not be
shown to follow the curvature in the primary task (neither basis fit the rotating covariance well), and because rotating H also keeps the residual term of the
gradient statistics large, the design does not separate the curvature from the residual. The conditions of these
claims (post-branch learning rate tuned per arm, the official refresh, the 1 x 64 regression, the area metric),
the judgments that are sensitive to the choice of the learning rate, and the exploratory robustness checks are in
the report.

## Quick start

Requirements: Python 3.10, PyTorch 2.14.1 (CPU build), NumPy 2.2.6, Matplotlib (figures only), a TeX distribution
with `latexmk` (report only). Install them with `pip install numpy==2.2.6 matplotlib==3.10.9` and `pip install
torch==2.14.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu` (on macOS: `pip install torch==2.14.1`).
The exact environment of the runs is in [`REPLICATION.md`](REPLICATION.md). The clone downloads about 190 MB and
takes about 800 MB of disk space. The `--deviation` option is needed because the runs were made at commits of the
private research repository (see below).

```
git clone https://github.com/IsseiHasegawa/soap-refresh-independent-study.git
cd soap-refresh-independent-study
PYTHONPATH=src python3 -m unittest discover -s tests
python3 scripts/regression/analyze_r2.py --out /tmp/r2_check --deviation "submission repository"
python3 scripts/replication/compare_r2_numbers.py /tmp/r2_check/R2_numbers.json
python3 scripts/replication/spot_check.py
```

The four steps run the tests (58 tests, one of which is skipped here because it reads the preregistration document;
about 40 s), recompute every preregistered number of the report from the committed run records (a few seconds),
check that they equal the committed analysis output, and re-train the 13 jobs of seed 1000 and compare them with
the committed records (about 40 s on 4 cores). The last step is bit-for-bit only in a Linux aarch64 environment;
on a Mac, run it in Docker as `REPLICATION.md` shows (natively on macOS the re-trained runs differ from the records).
[`REPLICATION.md`](REPLICATION.md)
explains each level of replication, up to re-training all 2,340 jobs, and which script makes each table and figure
of the report.

## Repository layout

| Folder | Contents |
|---|---|
| `src/srf/` | The implementation: `optim.py` (SOAP arms with interventions, subclassing the official class), `regression.py` (the regression task, training and branching), `jobs.py` (resumable runner that records commit, settings, seed and environment of every run) |
| `third_party/soap/` | The official SOAP implementation, copied verbatim at a fixed commit and never edited ([`PINNED.md`](third_party/soap/PINNED.md)) |
| `tests/` | Acceptance tests (for example: with no intervention the subclass matches the official SOAP bit for bit; a run restored from a checkpoint equals the uninterrupted run) and tests of the preregistered decision rules |
| `configs/` | `regression_r2.json`: every value the confirmatory experiments hold fixed, written by `scripts/regression/make_r2_config.py` from the pilot's outputs |
| `scripts/regression/` | Drivers and analyses of the regression experiments: pilots (`run_pilot.py`, `run_r1.py`, `analyze_r1.py`), confirmatory experiments (`run_r2.py`, `analyze_r2.py`, `r2_design.py`) |
| `scripts/explore/` | Exploration X1 (`x1_mult.py`): range of the learning-rate multipliers, and the whole design on new seeds; descriptive numbers added to the report after its last review (`extra_r2.py`: fit of each basis, Delta_BA under rotation, pilot speeds) |
| `scripts/replication/` | `spot_check.py` re-runs committed jobs and compares them with their records; `compare_r2_numbers.py` compares a re-run of the analysis with the committed numbers |
| `scripts/design_checks/` | Checks of the design without SOAP (NumPy) |
| `results/` | Run records and analysis outputs (see below) |
| `paper/` | The report: LaTeX source, figures and tables written by `paper/scripts/`, and the built PDF |

### Results

| Folder | Contents |
|---|---|
| `results/regression_r2/` | The confirmatory experiments: R2 (H fixed, `01_static`) and R3 (H rotating, `02_rot_*` at the primary speeds, `03_rot2_*` at the secondary speeds). `R2_numbers.md` and `R2_numbers.json` are the output of the preregistered analysis; every number of the report comes from them |
| `results/regression_r1/` | Pilot R1 (seeds 120-149), from which the learning rate, the post-branch multipliers and the tolerances were fixed |
| `results/regression_pilot/` | Earlier pilot runs |
| `results/explore_mult_2026-11-27/` | Exploration X1 (not confirmatory): wider multiplier ranges, and the registered design re-run on new seeds 200-379. Three of its summaries (`X1a_numbers.md`, `X1a_numbers_before_X1b.md`, `X1b_numbers.md`) are written in Japanese; the tables and figures of the report are made from its `.json` files |
| `results/explore_extra_2026-12-02/` | Descriptive numbers added to the report after its last review (`extra_numbers.md`, `.json`; no judgment) |
| `results/design_checks/` | Outputs of the NumPy design checks |

Each experiment folder has `results.jsonl` (one JSON line per job; files over 50 MB are gzipped as
`results.jsonl.gz`) and `env.json` (commit, command, Python, PyTorch and NumPy versions, platform and timing of
every run session). A line holds the job (task, seed, learning rate, branch points, arms and multipliers), its
status, and its result: for the prefix run and every branch, the excess loss at every recorded step, the metric M,
divergence flags and a digest of the final parameters. Failed or excluded runs are kept.

## How the work was done

Research decisions (questions, claims, scope) were made by Issei Hasegawa. An AI assistant (Claude, by Anthropic)
wrote the code and the tests. The independent reviews described in Appendix A of the report were also done by AI
agents: in each review before the final check, one agent (a different model) received only the repository and the
review procedure, and the other knew the whole history. The final check before submission added a third agent, which
re-ran the documented steps in a fresh clone and checked the repository. The agents reported findings and changed
nothing.

## What this repository does not contain

The working documents of the project (plans, the preregistration document, the decision log, the records of the
reviews) are kept in the project's private research repository and are not part of this repository. Comments in the
code that cite `docs/` refer to them. The folders of runs that were made during the reviews and are not used in the
report (`results/regression_pilot/09_*` to `12_*` and `results/regression_r2_review2_repro/`) are also kept only
there. Because the analysis scripts check that the runs were made at commits of that repository, two steps of the
replication need an option or cannot be repeated here; `REPLICATION.md` says which.
