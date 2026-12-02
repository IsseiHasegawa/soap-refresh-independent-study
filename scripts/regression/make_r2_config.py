#!/usr/bin/env python3
"""Write configs/regression_r2.json: every value that the confirmatory regression experiments R2 and R3 hold fixed.

The values chosen in the pilot R1 are copied from its output files, not typed by hand:
  results/regression_r1/R1_numbers.choices.json  learning rate, post-branch multipliers, margins, primary rotation speeds
  results/regression_r1/planning_seeds.json      multipliers of arms A and B at the primary rotation speed
  results/regression_r1/manipulation_check.json  manipulation check of R1 at every speed (check_manipulation_r1.py):
                                                 the secondary speed and its multipliers (decision D10)
The design constants below are the decisions of docs/prereg_regression.md (section 7). Multipliers and the learning
rate are stored as half-octave indices k (multiplier 2^(k/2), learning rate 0.008 * 2^(k/2)), so no rounded number
is stored.

  make_r2_config.py            write the file
  make_r2_config.py --check    exit 1 if the committed file differs from what this script writes
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_r1 import BASE_LR, half_octave, mult_str  # noqa: E402
from r2_design import BASIS_ARMS, CONFIG, ROT_ARMS, STATIC_ARMS  # noqa: E402

R1 = ROOT / "results" / "regression_r1"
SEEDS = [1000, 1179]      # D2 (2026-11-24): 180 confirmatory seeds
ALPHA = 0.005             # D7 (2026-11-24): one-sided level (two-sided 99% intervals)
PRIMARY = "S1"            # D6: S1 primary, S2 secondary
BLOWUP = 100.0            # D9 (2026-11-24): a run is flagged if a recorded excess loss exceeds 100 x its initial value 1
ENVIRONMENT = {"python": "3.10.12", "torch": "2.14.1+cpu", "numpy": "2.2.6"}  # the environment of R1


def index_of(text):
    """'x0.08839' (as printed by analyze_r1.mult_str) -> half-octave index, checked by printing it back."""
    k = round(2 * math.log2(float(text.lstrip("x"))))
    if mult_str(k) != text:
        raise ValueError(f"{text} is not a multiplier of the half-octave grid")
    return k


def secondary(key, primary_omega, rows):
    """D10: if the manipulation check failed at the primary speed in R1, the fastest speed of R1 at which it passed."""
    mine = {r["omega"]: r for r in rows.values() if f"{r['spec']}|{r['tau']}" == key}
    if mine[primary_omega]["check_passes"]:
        return None
    passed = [w for w, r in mine.items() if w > 0 and r["check_passes"]]
    if not passed:
        raise ValueError(f"{key}: the manipulation check passed at no speed of R1")
    r = mine[max(passed)]
    if r["status"] != "final / final" or r["effect"] is None:
        raise ValueError(f"{key}: the multipliers at the secondary speed are not final in R1")
    return {"omega": r["omega"], "A": r["best_A"], "B": r["best_B"], "r1_check_passes": True}


def build():
    choices = json.loads((R1 / "R1_numbers.choices.json").read_text())
    planning = json.loads((R1 / "planning_seeds.json").read_text())
    manip = json.loads((R1 / "manipulation_check.json").read_text())
    keys = sorted(choices["margin"], key=lambda s: (s.split("|")[0], int(s.split("|")[1])))
    specs = sorted({k.split("|")[0] for k in keys})
    lr_k = {}
    for spec in specs:
        if choices["learning_rate"][spec]["edge"]:
            raise ValueError(f"the learning rate of {spec} was left at an edge of its grid")
        lr_k[spec] = half_octave(choices["learning_rate"][spec]["lr"], BASE_LR)
    static_k = {key: {arm: half_octave(choices["multipliers"][f"{key}|{arm}"]) for arm in STATIC_ARMS + BASIS_ARMS}
                for key in keys}
    rot_rows = {e["cond"]: e for e in planning if "omega" in e}
    rotation, rotation_secondary = {}, {}
    for key in keys:
        row, chosen = rot_rows[key], choices["rotation"][key]
        if row["omega"] != chosen["omega"] or chosen["fastest_tested"] or row["status"] != "final / final":
            raise ValueError(f"rotation choice of {key} is not final or differs between the two R1 files")
        rotation[key] = {"omega": chosen["omega"], **{arm: index_of(row[f"mult_{arm}"]) for arm in ROT_ARMS}}
        m = manip[f"{key}|{chosen['omega']:g}"]
        rotation[key]["r1_check_passes"] = m["check_passes"]  # decision D14
        if (m["best_A"], m["best_B"]) != (rotation[key]["A"], rotation[key]["B"]):
            raise ValueError(f"{key}: manipulation_check.json and planning_seeds.json differ at the primary speed")
        rotation_secondary[key] = secondary(key, chosen["omega"], manip)
    return {
        "source": "scripts/regression/make_r2_config.py from results/regression_r1 (R1_numbers.choices.json, "
                  "planning_seeds.json, manipulation_check.json); decisions of docs/prereg_regression.md (section 7)",
        "seeds": SEEDS, "specs": specs, "primary": PRIMARY, "taus": sorted({int(k.split("|")[1]) for k in keys}),
        "alpha": ALPHA, "blowup": BLOWUP, "base_lr": BASE_LR, "lr_k": lr_k, "static_k": static_k,
        "rotation": rotation, "rotation_secondary": rotation_secondary,
        "margin": {key: choices["margin"][key] for key in keys}, "environment": ENVIRONMENT,
    }


def text():
    return json.dumps(build(), indent=1) + "\n"


def main():
    if "--check" in sys.argv[1:]:
        if not CONFIG.exists() or CONFIG.read_text() != text():
            sys.exit(f"{CONFIG} differs from the values in results/regression_r1")
        print(f"{CONFIG.relative_to(ROOT)} matches results/regression_r1")
        return
    CONFIG.parent.mkdir(exist_ok=True)
    CONFIG.write_text(text())
    print(f"wrote {CONFIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
