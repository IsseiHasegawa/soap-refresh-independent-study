#!/usr/bin/env python3
"""Manipulation check of the rotation stage of the pilot R1, for every speed (docs/prereg_regression.md, 4.3 and 5.5).

The check asks whether the refreshed basis (arm A) tracks the rotating input covariance better than the frozen basis
(arm B): per seed, d = log10 kappa(B) - log10 kappa(A) at the last call, each arm at its best multiplier of the rotation
stage (kappa: condition number after the diagonal preconditioner, as recorded by srf.regression). The check passes
when the lower limit of the two-sided 99% confidence interval of the mean of d is above 0.

The best multipliers are chosen exactly as in `analyze_r1.py rot` (common multiplier set of the condition), and the
script stops if they differ from the committed output results/regression_r1/analysis_rot_pass6.md.

  check_manipulation_r1.py   writes results/regression_r1/manipulation_check.md and manipulation_check.json
"""
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_r1 as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R1 = ROOT / "results" / "regression_r1"
FOLDERS = ("04_rot_a", "04_rot_b", "04_rot_f1", "04_rot_d", "04_rot_e", "04_rot_f2")  # the folders of analysis_rot_pass6.md
LEVEL = 0.99  # two-sided; the level of the confirmatory tests (docs/prereg_regression.md, D7)


def ci(vals, level=LEVEL):
    n, m, sd = len(vals), st.mean(vals), st.stdev(vals)
    half = A.t_ppf(1 - (1 - level) / 2, n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "lo": m - half, "hi": m + half}


def committed_table():
    """(spec, tau, omega) -> (best A, best B) as printed in analysis_rot_pass6.md."""
    table, cond = {}, None
    for line in (R1 / "analysis_rot_pass6.md").read_text().splitlines():
        m = re.match(r"### (S\d), tau = (\d+) ", line)
        if m:
            cond = (m.group(1), int(m.group(2)))
            continue
        m = re.match(r"\| ([\d.e-]+) \| (x[\d.]+) \| (x[\d.]+) \| ", line)
        if m and cond:
            table[cond + (float(m.group(1)),)] = (m.group(2), m.group(3))
    return table


def compute():
    """(rows, report text) from the R1 result files; nothing is written."""
    D = A.Data([str(R1 / f) for f in FOLDERS])
    printed = committed_table()
    out, rows = [], {}
    for spec, tau in D.conditions("rotation"):
        omegas = sorted({k[5] for k in D.M if k[:3] == ("rotation", spec, tau) and k[3] in ("A", "B")})
        seeds = D.seeds("rotation", spec, tau, ("A", "B"), omegas)
        curves = {(a, w): D.curve("rotation", spec, tau, a, w, seeds)[0] for a in ("A", "B") for w in omegas}
        common = set.intersection(*[set(c) for c in curves.values()])
        curves = {k: {i: v for i, v in c.items() if i in common} for k, c in curves.items()}
        states = {k: A.state(c) for k, c in curves.items()}
        base = None
        for w in omegas:
            a, b = states[("A", w)], states[("B", w)]
            if (A.mult_str(a["best"]), A.mult_str(b["best"])) != printed[(spec, tau, w)]:
                sys.exit(f"{spec}|{tau} omega {w:g}: best multipliers differ from analysis_rot_pass6.md")
            delta = [curves[("B", w)][b["best"]][p] - curves[("A", w)][a["best"]][p] for p in range(len(seeds))]
            base = delta if w == 0.0 else base
            kap = {arm: [D.kappa[("rotation", spec, tau, arm, s["best"], w)][sd] for sd in seeds] for arm, s in (("A", a), ("B", b))}
            d = [kb - ka for ka, kb in zip(kap["A"], kap["B"])]
            check = ci(d)
            rows[f"{spec}|{tau}|{w:g}"] = {
                "spec": spec, "tau": tau, "omega": w, "best_A": a["best"], "best_B": b["best"],
                "status": f"{a['status']} / {b['status']}", "n_seeds": len(seeds),
                "kappa_A": st.mean(kap["A"]), "kappa_B": st.mean(kap["B"]), "kappa_B_minus_A": check,
                "check_passes": check["lo"] > 0,
                "effect": ci([x - y for x, y in zip(delta, base)], 0.95) if w > 0 else None}
    out.append("# Manipulation check of the rotation stage of R1 (written by scripts/regression/check_manipulation_r1.py)\n")
    out.append("d = log10 kappa(B) - log10 kappa(A) at the last call, each arm at its best multiplier of the rotation stage "
               "(as in analysis_rot_pass6.md). The check passes when the lower limit of the two-sided 99% interval of the "
               "mean of d is above 0. The rotation effect is shown with its 95% interval, as in the R1 report.\n")
    out.append("| condition | omega | best A / B | log10 kappa A / B | d: mean [99% CI] (sd) | passes | effect [95% CI] |")
    out.append("|---|---|---|---|---|---|---|")
    for key, r in rows.items():
        c, e = r["kappa_B_minus_A"], r["effect"]
        out.append(f"| {r['spec']}|{r['tau']} | {r['omega']:g} | {A.mult_str(r['best_A'])} / {A.mult_str(r['best_B'])} | "
                   f"{r['kappa_A']:.2f} / {r['kappa_B']:.2f} | {c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] ({c['sd']:.3f}) | "
                   f"{'yes' if r['check_passes'] else 'no'} | "
                   + ("—" if e is None else f"{e['mean']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}]") + " |")
    return rows, "\n".join(out) + "\n"


def main():
    rows, text = compute()
    (R1 / "manipulation_check.md").write_text(text)
    (R1 / "manipulation_check.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
