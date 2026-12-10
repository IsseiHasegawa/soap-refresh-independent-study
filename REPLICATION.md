# Running and replicating the results

This document explains how to check every number, table and figure of the report (`paper/main.pdf`) against the
code and the data in this repository. There are three levels, from seconds to hours:

1. **Re-derive the numbers** from the committed run records (seconds).
2. **Rebuild the tables, the figures and the report** from those numbers (seconds).
3. **Re-train** some or all of the runs and compare them with the committed records (about 40 s for one seed,
   about 1.6 hours for all 2,340 jobs on 4 cores).

All commands are run from the repository root. The experiments were run in the project's private research
repository, and the preregistered analysis checks that the code, the configuration and the runs are the committed and
pushed ones of that repository. Here it is therefore run with `--deviation`, which overrides only these checks and
records the reason in its output.

The last section lists what was checked in a fresh clone of this repository.

## Environment

The runs were made on CPU in a Linux virtual machine on a Mac:

| Item | Value |
|---|---|
| Machine | Ubuntu 22.04 (Linux 6.8.0), aarch64, 4 cores |
| Python | 3.10.12 |
| PyTorch | 2.14.1+cpu (wheel `torch-2.14.1+cpu-cp310-cp310-manylinux_2_28_aarch64.whl`, SHA-256 `b869fe9358c90dd82d02db89aef89729df93a89a48b7c3e21a7719abf55586b3`) |
| NumPy | 2.2.6 |
| Matplotlib | 3.10.9 (figures only) |
| LaTeX | TeX Live 2022 (pdfTeX 1.40.22), latexmk 4.76 (report only) |
| Threads | one thread per process, 4 processes |

No other package is needed (the statistics are computed with the standard library). Every run session records its
own environment in the `env.json` of its folder.

- Levels 1 and 2 do not use PyTorch: Python 3.10 with NumPy and Matplotlib, and LaTeX for the report.
- Level 3 reproduces the records **bit for bit** only in a Linux aarch64 environment with the versions above. The
  simplest way to get one on a Mac with Apple silicon is Docker (next section). On other platforms the re-trained runs
  differ from the records (see "Checked on macOS" below).
- The original drivers (`scripts/regression/run_r2.py`) refuse to start unless Python, PyTorch and NumPy have
  exactly the versions above (`configs/regression_r2.json`, key `environment`).

## The environment in Docker

On a Mac with Apple silicon (or any arm64 Linux machine with Docker), this command runs the level-3 spot check in a
Linux aarch64 container with the versions above, from the repository root:

```
docker run --rm --platform linux/arm64 -v "$PWD":/work -w /work python:3.10.12-slim bash -c "pip install -q numpy==2.2.6 && pip install -q torch==2.14.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu && python -c 'import platform,torch,numpy; print(platform.machine(), platform.python_version(), torch.__version__, numpy.__version__)' && python scripts/replication/spot_check.py"
```

Replace the last command (`python scripts/replication/spot_check.py`) to run any other step in the same environment.
On a machine with an x86-64 processor, Docker runs this arm64 image under emulation, which is much slower; this was not
tested.

## Checked on macOS

On 2026-12-02, the steps were also run natively on macOS (Apple silicon, arm64) with Python 3.10.12 and the macOS
wheels of PyTorch 2.14.1, NumPy 2.2.6 and Matplotlib 3.10.9, in a fresh clone of this repository:

- Levels 1 and 2 reproduced the report. The tests passed. The re-run analysis differed from the committed numbers in 37
  values, by at most 1.1e-16, and every judgment, label and flag was identical. The tables were unchanged; the PNG
  figures differed in their bytes (rendering), and the PDF figures that the report uses were unchanged.
- Level 3 did not reproduce the records. In all 13 jobs of seed 1000, the inputs generated for training already
  differed at the level of bits (the `digest` of the batches differs), and the differences grew during training. The
  metric M of a branch differed from the record by up to 0.36 at branch point 200, 0.13 at 600 and 0.09 at 1500, and
  M of the whole prefix run by up to 0.008. No value was infinite or undefined.
- In Docker on the same Mac (the command above), all 13 jobs were identical to the records.

## Level 1: re-derive the numbers

```
python3 scripts/regression/make_r2_config.py --check
python3 scripts/regression/analyze_r2.py --out /tmp/r2_check --deviation "submission repository"
python3 scripts/replication/compare_r2_numbers.py /tmp/r2_check/R2_numbers.json
python3 scripts/explore/extra_r2.py --out /tmp/extra_check
cmp /tmp/extra_check/extra_numbers.json results/explore_extra_2026-12-02/extra_numbers.json
```

- `make_r2_config.py --check` confirms that every value fixed before the confirmatory runs (learning rate,
  post-branch multipliers, tolerances, rotation speeds) follows from the pilot R1 outputs in `results/regression_r1/`.
- `analyze_r2.py` is the preregistered analysis (frozen since the preregistration). It reads every run of R2 and R3,
  stops without printing a number if any record is missing, failed or inconsistent (for example if a null pair, two
  identical runs, differ), and writes `R2_numbers.md` and `R2_numbers.json`. Always pass `--out`: by default it
  overwrites the committed output. With `--deviation`, the Markdown file starts with a note listing the overridden
  checks, and the JSON file records them under `deviation`; `compare_r2_numbers.py` compares everything else with
  `results/regression_r2/R2_numbers.json` and should print `identical`. On another platform the last digits of
  floating-point results can differ; the script then reports how many numbers differ, by how much at most, and
  whether every judgment, label and flag is the same. With another Python version, the last digits of some numbers
  can differ: with Python 3.13, 523 numbers of `R2_numbers.json` differed by at most 2.1e-15 while every judgment,
  label and flag was the same, and the two tests of `tests/test_r2_rules.py` that compare files byte for byte
  (`test_manipulation_check_file_is_reproduced_from_the_r1_results`,
  `test_planning_files_are_reproduced_from_the_r1_results`) failed.
- The exploratory analysis X1 (`scripts/explore/x1_mult.py analyze a` and `analyze b`, Appendix D of the report)
  checks the same commits and has no override, so it cannot be re-run in this repository. Its outputs are in
  `results/explore_mult_2026-11-27/`, and level 2 rebuilds the tables and figures of the report from them.
- `extra_r2.py` computes the numbers that the report added after its last independent review (2026-12-02;
  descriptive, no judgment): log10 kappa of each basis at the last call and along the branch, Delta_BA under rotation
  itself, the share of the area behind M in the first calls after the branch point, the range of the post-branch
  multipliers, the rotation speeds tried in the pilot, and how far the alternative analyses of X1 coincide. It reads
  the run records through the loader of the frozen analysis (imported, not changed) and needs no override; `cmp`
  should print nothing.

## Level 2: rebuild the tables, the figures and the report

```
python3 paper/scripts/make_tables.py
python3 paper/scripts/make_figures.py
git status --short paper/
cd paper && latexmk -pdf main.tex
```

- `make_tables.py` writes the LaTeX tables and `paper/tables/numbers.tex`, which defines one macro for every result
  value quoted in the text (no result value in the report is typed by hand; counts such as "in all six pairs" are
  written in the text). `make_figures.py` writes the figures as PDF (for
  LaTeX) and PNG. With Matplotlib 3.10.9, `git status` shows no change: the files are byte-identical.
- `latexmk` builds `paper/main.pdf` (25 pages). The new file differs in its bytes from the committed one, because the
  build date is embedded, so `git status` then shows `paper/main.pdf` as modified; its text is the same (compare the
  output of `pdftotext`). The first LaTeX pass prints undefined-reference warnings that the later passes resolve.

Where each part of the report comes from:

| Report | File | Made by | From |
|---|---|---|---|
| Table 1 (values fixed before the confirmatory runs) | `paper/tables/tab1_design.tex` | `make_tables.py` | `results/regression_r2/R2_numbers.json` |
| Table 2 (preregistered judgments) | `paper/tables/tab2_verdicts.tex` | `make_tables.py` | `R2_numbers.json` |
| Table 3 (fit of each basis, log10 kappa; added after the results) | `paper/tables/tabE1_kappa.tex` | `make_tables.py` | `results/explore_extra_2026-12-02/extra_numbers.json` |
| Table 4 (rotation speeds tried in the pilot) | `paper/tables/tabA2_speeds.tex` | `make_tables.py` | `extra_numbers.json` (from `results/regression_r1/manipulation_check.json`), `R2_numbers.json` |
| Tables 5-7 (other preregistered test, multipliers, all means and intervals) | `paper/tables/tabB1_h2.tex`, `tabC1_multipliers.tex`, `tabA1_numbers.tex` | `make_tables.py` | `R2_numbers.json`; the column of Table 7 with Delta_BA at the primary speed from `extra_numbers.json` |
| Table 8 (tolerances and H4 as area ratios; added after the results) | `paper/tables/tabC2_ratio.tex` | `make_tables.py` | `R2_numbers.json` |
| Table 9 (value of the basis, reset effect and tolerances measured again on the confirmatory seeds) | `paper/tables/tabC3_basis.tex` | `make_tables.py` | `R2_numbers.json` |
| Table 10 (values of the design and how each was set) | in `paper/sections/appendix.tex` | written by hand (no results) | — |
| Table 11 (exploration X1) | `paper/tables/tabD1_x1.tex` | `make_tables.py` | `R2_numbers.json`, `X1a_numbers.json`, `X1b_numbers.json`, `X1b_registered_numbers.json` in `results/explore_mult_2026-11-27/` |
| Numbers quoted in the text | `paper/tables/numbers.tex`, `paper/tables/movement.tex` | `make_tables.py`, `make_figures.py` | `R2_numbers.json`, `extra_numbers.json`, the X1 outputs, the run records and `env.json` files of `results/` |
| Figure 1 (design) | `paper/figures/fig1_design.*` | `make_figures.py` | none (schematic) |
| Figure 2 (basis movement with H fixed) | `paper/figures/fig2_basis_movement.*` | `make_figures.py` | the run records of `results/regression_r2/` |
| Figure 3 (H3 and H4) | `paper/figures/fig3_h3_h4.*` | `make_figures.py` | `R2_numbers.json` |
| Figure 4 (manipulation check) | `paper/figures/fig4_manipulation_check.*` | `make_figures.py` | `R2_numbers.json` |
| Figure 5 (post-branch learning rate not tuned) | `paper/figures/fig5_multiplier_one.*` | `make_figures.py` | `R2_numbers.json` |
| Figure 6 (new seeds, exploration) | `paper/figures/figA1_new_seeds.*` | `make_figures.py` | `R2_numbers.json`, `results/explore_mult_2026-11-27/X1b_registered_numbers.json` |

## Level 3: re-train and compare

```
python3 scripts/replication/spot_check.py                         # the 13 jobs of seed 1000 (about 40 s)
python3 scripts/replication/spot_check.py --seeds 1000 1001 1002  # any confirmatory seeds (1000-1179)
python3 scripts/replication/spot_check.py --all                   # all 2,340 jobs (about 1.6 h on 4 cores)
```

`spot_check.py` reads the committed records of R2 and R3, re-runs each selected job with exactly the arguments it
was run with (the same call as the driver `scripts/regression/run_pilot.py` makes), and compares every recorded
value (the excess loss at every recorded step of every arm, M, the divergence flags and the parameter digest) with
the committed one. It prints `identical` or the number and size of the differences for each job, writes nothing to
`results/`, and exits with status 0 only if every job is identical. The time for `--all` is the sum of the
recorded wall times of the original sessions (5,728 s with 4 processes).

Do not run the original drivers on the committed `results/`: every job of R2/R3 is already recorded, so they have
nothing left to do, but a call such as `run_r2.py rot S1_w0.03` still appends a session to the committed `env.json`
of its folder (only `01_static`, whose results are compressed, stops with "this folder is finished"). Their
commands, for reference (each call is resumable; see `--help`):

```
python3 scripts/regression/run_r2.py static
python3 scripts/regression/run_r2.py groups                 # lists the groups of R3
python3 scripts/regression/run_r2.py rot S1_w0.03           # and the other groups of rot and rot2
python3 scripts/regression/run_r2.py status
```

`--smoke DIR` runs the same commands with the development seed 0 into another folder; use it to try the drivers.

## Seeds

| Seeds | Used for |
|---|---|
| 0 | development, smoke tests and the first pilot |
| 100-119 | first pilot and the design checks (`results/regression_pilot/`, `results/design_checks/`) |
| 120-149 | pilot R1, which fixed the values of `configs/regression_r2.json` |
| 1000-1179 | confirmatory experiments R2 and R3 (never used before the preregistration) |
| 200-379 | exploration X1b (the registered design re-run on new seeds; not confirmatory) |

## Checked

On 2026-12-02, in a fresh clone of this repository (commit `03e6bf7`), in the environment above:

- the tests passed (58 tests; the one that reads the preregistration document was skipped);
- `make_r2_config.py --check` passed;
- `analyze_r2.py --out` without `--deviation` refused, as described above; with `--deviation`,
  `compare_r2_numbers.py` printed `identical`;
- `extra_r2.py` reproduced `results/explore_extra_2026-12-02/extra_numbers.json` byte for byte;
- `x1_mult.py analyze a` and `analyze b` refused, as described above;
- `make_tables.py` and `make_figures.py` left `paper/` unchanged;
- `latexmk -pdf main.tex` built the 22-page report without warnings;
- `spot_check.py` re-ran the 13 jobs of seed 1000, and all 13 were identical to the committed records.

`spot_check.py --all` was not run in this check. Before this repository was made, the same checks, with the analyses
run without `--deviation`, passed in the research repository, and the reviewers of the report re-ran the jobs of
seeds 1000, 1090, 1093 and 1179 there; every job was identical to the committed records.

After that check, the LaTeX sources were re-wrapped at about 100 characters per line (the text of the report did not
change), and on 2026-12-08 the introduction of the report was reorganized into six subsections. Between `03e6bf7`
and `3c214cf`, only `paper/main.pdf`, `paper/sections/*.tex` and this file changed.

On 2026-12-09, a final check repeated the steps in a fresh clone of this repository at its commit `3c214cf`: the
tests passed (58, one skipped; 42 s); `make_r2_config.py --check` passed; `analyze_r2.py` refused without
`--deviation`, and with it `compare_r2_numbers.py` printed `identical`; `extra_r2.py` reproduced its output byte for
byte; `x1_mult.py analyze a` and `analyze b` refused; `make_tables.py` and `make_figures.py` left `paper/`
unchanged; `latexmk` built the report (25 pages) without warnings; and `spot_check.py` found the 13 jobs of seed
1000, and with `--seeds 1000 1001 1002` the 39 jobs of these seeds, identical to the records. The corrections that
followed this check changed only the documentation, the wording of the report and the metadata of its PDF.
