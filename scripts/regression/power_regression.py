#!/usr/bin/env python3
"""Planning numbers for the regression pre-registration: how many seeds the confirmatory tests would need.

Nothing here is a result. It is arithmetic on the values of the pilot R1 (seeds 120-149) under stated assumptions:
the tuned contrasts of the branch stage, the margins (analysis_basis.choices.json) and the rotation effect at the
most effective speed (R1_numbers.choices.json, analysis_rot_pass6.md).

Tests (differences paired by seed, t distribution, one-sided level alpha):
  below   claim "mean < bound":  (mean - bound) / (sd / sqrt(n)) < -t(1 - alpha, n - 1)
  above   claim "mean > bound":  (mean - bound) / (sd / sqrt(n)) >  t(1 - alpha, n - 1)
Power is estimated by simulation with normal differences: mean ~ N(mu, sd^2 / n), sd_hat^2 ~ sd^2 * chi2(n-1) / (n-1).

Scenarios
  as R1     mu and sd as measured in R1. For "below a positive bound" tests mu is not taken below 0 (a pilot mean
            below 0 is not assumed to repeat). The test against the bound 0 uses the pilot mean itself.
  cautious  mu at the unfavourable end of R1's 95% interval (with the same floor at 0), and sd multiplied
            by sqrt((n-1) / chi2_0.05(n-1)), the upper one-sided 95% limit of a standard deviation estimated from
            the n = 30 pilot seeds.

Usage: power_regression.py --r1 results/regression_r1 --out results/regression_r1/planning_seeds.md
       power_regression.py --r1 results/regression_r1 --out results/regression_r1/planning_seeds_99.md \
                           --alphas 0.005 0.005/3 --secondary configs/regression_r2.json
  --alphas      one-sided levels ("/3": divided by 3, the strictest step of Holm over three tests)
  --secondary   also plan H3 at the secondary rotation speeds of this configuration (decision D10), with the
                effect measured at that speed in R1 (results/regression_r1/manipulation_check.json)
"""
import argparse
import functools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_r1 as A  # noqa: E402

REPS = 100_000
N_MAX = 1024
ALPHA_LABELS = ("0.025", "0.025/3", "0.05", "0.05/3")  # one-sided; "/3": the strictest step of Holm over three tests
POWERS = (0.9, 0.8)

t_quantile = functools.lru_cache(maxsize=None)(A.t_ppf)


def power(n, mu, sd, bound, alpha, kind, rng):
    xbar = mu + sd / math.sqrt(n) * rng.standard_normal(REPS)
    s = sd * np.sqrt(rng.chisquare(n - 1, REPS) / (n - 1))
    t = (xbar - bound) / (s / math.sqrt(n))
    crit = t_quantile(1 - alpha, n - 1)
    return float(np.mean(t < -crit) if kind == "below" else np.mean(t > crit))


def seeds_needed(mu, sd, bound, alpha, kind, target, rng):
    """Smallest n (searched on a coarse-to-fine grid) whose simulated power reaches the target; None above N_MAX."""
    if (kind == "below" and mu >= bound) or (kind == "above" and mu <= bound):
        return None
    lo, hi = 3, 4
    while power(hi, mu, sd, bound, alpha, kind, rng) < target:
        if hi >= N_MAX:
            return None
        lo, hi = hi, hi * 2
    while hi - lo > 1:  # power grows with n; bisection on n
        mid = (lo + hi) // 2
        if power(mid, mu, sd, bound, alpha, kind, rng) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alphas", nargs="+", default=list(ALPHA_LABELS))
    ap.add_argument("--secondary", default=None, metavar="CONFIG")
    a = ap.parse_args()
    labels = a.alphas
    alphas = [float(x.split("/")[0]) / (float(x.split("/")[1]) if "/" in x else 1.0) for x in labels]
    r1 = Path(a.r1)
    rng = np.random.default_rng(20261119)
    margins = json.loads((r1 / "analysis_basis.choices.json").read_text())["margin"]
    rot = json.loads((r1 / "R1_numbers.choices.json").read_text())["rotation"]
    rot_md = (r1 / "analysis_rot_pass6.md").read_text()
    D = A.Data([str(r1 / d) for d in ("02_mult", "02_mult_b", "02_mult_c")])
    table = A.picks_static(D)
    n_pilot = 30
    chi2_05 = float(np.quantile(np.random.default_rng(1).chisquare(n_pilot - 1, 4_000_000), 0.05))
    sd_factor = math.sqrt((n_pilot - 1) / chi2_05)
    tests = []
    for (spec, tau), (seeds, states, curves, _) in sorted(table.items()):
        assert len(seeds) == n_pilot, (spec, tau, len(seeds))
        key = f"{spec}|{tau}"
        delta = margins[key]
        for name, x, ref in (("Delta_BA", "B", "A"), ("Delta_CB", "C", "B")):
            m, sd, lo, hi = A.stats(A.contrast(curves, states, x, ref))
            if name == "Delta_BA":
                tests.append(dict(test="H4: Delta_BA < margin", cond=key, kind="below", bound=delta, mean=m, sd=sd, lo=lo, hi=hi))
            else:
                tests.append(dict(test="H2: Delta_CB < margin", cond=key, kind="below", bound=delta, mean=m, sd=sd, lo=lo, hi=hi))
                tests.append(dict(test="H2: Delta_CB < 0", cond=key, kind="below", bound=0.0, mean=m, sd=sd, lo=lo, hi=hi))
        w = rot[key]["omega"]
        m, lo, hi = rot[key]["effect"]
        sd = (hi - m) * math.sqrt(n_pilot) / A.t_ppf(0.975, n_pilot - 1)
        block = [b for b in rot_md.split("### ")[1:] if b.startswith(f"{spec}, tau = {tau} ")]
        assert len(block) == 1
        row = re.search(rf"^\| {w:g} \| (x[\d.]+) \| (x[\d.]+) \| ([^|]+) \|", block[0], re.M)
        tests.append(dict(test="H3: rotation effect > margin", cond=key, kind="above", bound=delta, mean=m, sd=sd, lo=lo, hi=hi,
                          omega=w, mult_A=row.group(1), mult_B=row.group(2), status=row.group(3).strip()))
    if a.secondary:
        sec = json.loads(Path(a.secondary).read_text())["rotation_secondary"]
        manip = json.loads((r1 / "manipulation_check.json").read_text())
        for key, r in sec.items():
            if r is None:
                continue
            row = manip[f"{key}|{r['omega']:g}"]
            e = row["effect"]
            tests.append(dict(test="H3 at the secondary speed: effect > margin", cond=key, kind="above", bound=margins[key],
                              mean=e["mean"], sd=e["sd"], lo=e["lo"], hi=e["hi"], omega=r["omega"],
                              mult_A=A.mult_str(r["A"]), mult_B=A.mult_str(r["B"]), status=row["status"]))
    for t in tests:
        is_below = t["kind"] == "below"
        floor = is_below and t["bound"] > 0  # the test against 0 is planned with the pilot's own (negative) mean
        unfavourable = t["hi"] if is_below else t["lo"]
        scen = {"as R1": (max(t["mean"], 0.0) if floor else t["mean"], t["sd"]),
                "cautious": (max(unfavourable, 0.0) if floor else unfavourable, t["sd"] * sd_factor)}
        t["n"] = {s: {f"{al:.5f}|{pw}": seeds_needed(mu, sd, t["bound"], al, t["kind"], pw, rng) for al in alphas for pw in POWERS}
                  for s, (mu, sd) in scen.items()}
        t["assumed"] = {s: dict(mu=mu, sd=sd) for s, (mu, sd) in scen.items()}
    out = ["# Seeds needed for the confirmatory regression tests (planning arithmetic on the pilot R1; not a result)\n",
           f"Simulated power ({REPS} draws per point), target 0.9. alpha is one-sided; \"/3\" is the strictest step of Holm over three tests. "
           f"\"cautious\" multiplies the pilot sd by {sd_factor:.3f} (chi2_0.05({n_pilot - 1}) = {chi2_05:.2f}, simulated) and moves the mean to the "
           "unfavourable end of the pilot's 95% interval. \"—\": the assumed mean is on the wrong side of the bound, or more than "
           f"{N_MAX} seeds.\n",
           "| test | condition | bound | R1 mean [95% CI] | R1 sd | scenario | assumed mean | " + " | ".join(labels) + " |",
           "|---|---|---|---|---|---|---|" + "---|" * len(labels)]
    for t in tests:
        for s in ("as R1", "cautious"):
            ns = [t["n"][s][f"{al:.5f}|0.9"] for al in alphas]
            out.append(f"| {t['test']} | {t['cond']} | {t['bound']:.3f} | {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | {t['sd']:.3f} | {s} | "
                       f"{t['assumed'][s]['mu']:+.3f} | " + " | ".join("—" if n is None else str(n) for n in ns) + " |")
    title = "at the most effective speed (R1)" if not a.secondary else "at the primary and the secondary speeds (R1)"
    out.append(f"\nRotation: speed and multipliers {title}:\n\n| condition | omega | multiplier A | multiplier B | status A / B |\n|---|---|---|---|---|")
    for t in tests:
        if "omega" in t:
            out.append(f"| {t['cond']} | {t['omega']:g} | {t['mult_A']} | {t['mult_B']} | {t['status']} |")
    Path(a.out).write_text("\n".join(out) + "\n")
    Path(a.out).with_suffix(".json").write_text(json.dumps(tests, indent=1))
    print("\n".join(out))


if __name__ == "__main__":
    main()
