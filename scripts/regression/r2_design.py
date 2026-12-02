"""The design of the confirmatory regression experiments R2 and R3, read from configs/regression_r2.json.

Shared by run_r2.py (which runs it), analyze_r2.py (which checks that exactly this was run) and the tests.
Multipliers are stored as half-octave indices k (value 2^(k/2)), the learning rate as base_lr * 2^(k/2).

Stages and output folders (results/regression_r2/):
  static  R2, no rotation                                   01_static
  rot     R3 at the primary speed (fixed in R1)             02_rot_<spectrum>_w<speed>
  rot2    R3 at the secondary speed (decision D10)          03_rot2_<spectrum>_w<speed>
A folder that had to be run again (decision D12) is <folder>_rerun<N>; the analysis reads the one with the largest N.
"""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "regression_r2.json"
# what must not change between the pre-registration, the runs and the analysis (rule 8)
FROZEN = ("docs/prereg_regression.md", "configs/regression_r2.json", "scripts/regression", "src", "third_party")
STATIC_ARMS = ("A", "B", "C")   # R2: main multiplier, multiplier 1 and the two neighbours (main / sqrt 2, main * sqrt 2)
BASIS_ARMS = ("B_cal", "B_id")  # R2: main multiplier only
ROT_ARMS = ("A", "B")           # R3: main multiplier at the speed of the stage and its two neighbours
ROT_STAGES = {"rot": ("rotation", "02_rot"), "rot2": ("rotation_secondary", "03_rot2")}  # stage -> (config key, folder prefix)


def load(path=CONFIG):
    return json.loads(Path(path).read_text())


def value(k):
    return 2.0 ** (k / 2)


def seeds(cfg):
    return list(range(cfg["seeds"][0], cfg["seeds"][1] + 1))


def lr(cfg, spec):
    return cfg["base_lr"] * 2.0 ** (cfg["lr_k"][spec] / 2)


def static_ks(cfg, key, arm):
    """Multiplier indices of one arm in R2; key is 'spec|tau'."""
    k = cfg["static_k"][key][arm]
    return sorted({k - 1, k, k + 1, 0}) if arm in STATIC_ARMS else [k]


def rot_design(cfg, stage):
    """'spec|tau' -> {'omega', 'A', 'B'} for the conditions that have this rotation stage."""
    return {key: r for key, r in cfg[ROT_STAGES[stage][0]].items() if r is not None}


def rot_ks(cfg, stage, key, arm):
    k = rot_design(cfg, stage)[key][arm]
    return [k - 1, k, k + 1]


def rot_groups(cfg, stage):
    """name -> (spec, omega, taus): the conditions of one rotation stage that share a spectrum and a speed."""
    groups = {}
    for key, r in rot_design(cfg, stage).items():
        spec, tau = key.split("|")
        groups.setdefault(f"{spec}_w{r['omega']:g}", (spec, r["omega"], []))[2].append(int(tau))
    return {name: (spec, w, sorted(taus)) for name, (spec, w, taus) in sorted(groups.items())}


def folders(cfg):
    """Logical output folder -> (stage, specs, taus, omega)."""
    out = {"01_static": ("static", list(cfg["specs"]), list(cfg["taus"]), 0.0)}
    for stage, (_, prefix) in ROT_STAGES.items():
        for name, (spec, omega, taus) in rot_groups(cfg, stage).items():
            out[f"{prefix}_{name}"] = (stage, [spec], taus, omega)
    return out


RERUN_REASON = "RERUN_REASON.txt"  # written by run_r2.py --rerun N --reason TEXT into the rerun folder (decision D12)


def resolve(base, logical):
    """The folder to read for a logical folder: its last rerun if there is one (decision D12)."""
    base = Path(base)
    reruns = sorted(int(m.group(1)) for p in base.glob(logical + "_rerun*")
                    if (m := re.fullmatch(re.escape(logical) + r"_rerun(\d+)", p.name)))
    return base / (f"{logical}_rerun{reruns[-1]}" if reruns else logical)


# ------------------------------------------------------------------------------------- guards (rule 8)
def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def check_pushed(root=ROOT):
    """Problems if the frozen files have uncommitted or untracked changes, or differ from origin/main."""
    problems = []
    if git(root, "status", "--porcelain", "--", *FROZEN).stdout.strip():
        problems.append("uncommitted or untracked files in " + ", ".join(FROZEN))
    if git(root, "diff", "--quiet", "origin/main", "HEAD", "--", *FROZEN).returncode != 0:
        problems.append("the pre-registration, configuration or code differ from origin/main (not pushed)")
    return problems


def check_clean(root=ROOT):
    """Problems if any tracked file has uncommitted changes: srf.jobs records such runs as dirty, and the analysis
    does not accept dirty runs (check_runs)."""
    lines = [x for x in git(root, "status", "--porcelain", "--untracked-files=no").stdout.splitlines() if x.strip()]
    return ["uncommitted changes to tracked files: " + ", ".join(x[3:] for x in lines)] if lines else []


def check_head_pushed(root=ROOT):
    """Problems if HEAD has commits that are not on origin/main. A rerun (decision D12) starts only after the cause
    is recorded in docs/decisions.md, committed and pushed."""
    if git(root, "merge-base", "--is-ancestor", "HEAD", "origin/main").returncode != 0:
        return ["HEAD has commits that are not on origin/main (a rerun starts after the cause is recorded, committed "
                "and pushed; decision D12)"]
    return []


def check_runs(root, sessions):
    """Problems if a run session was dirty, ran a commit that is not on origin/main, or ran other frozen files than HEAD."""
    problems = []
    for commit in sorted({s["commit"] for s in sessions}):
        if git(root, "merge-base", "--is-ancestor", commit, "origin/main").returncode != 0:
            problems.append(f"runs of commit {commit[:12]}: the commit is not on origin/main")
        if git(root, "diff", "--quiet", commit, "HEAD", "--", *FROZEN).returncode != 0:
            problems.append(f"runs of commit {commit[:12]}: the frozen files differ from HEAD")
    dirty = sorted({s["folder"] for s in sessions if s["dirty"]})
    if dirty:
        problems.append("runs made with uncommitted changes to tracked files: " + ", ".join(dirty))
    return problems
