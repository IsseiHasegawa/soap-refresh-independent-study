#!/usr/bin/env python3
"""Numbers of the report that the preregistered analysis does not produce (added after the results, 2026-12-02).

Exploratory: none of these numbers enters a preregistered judgment. They answer questions raised by the independent
review of the report (Appendix A of the report):
  - how well each basis fits H_t (log10 kappa after diagonal preconditioning) at the last call and along the branch;
  - the cost of stopping the refresh under rotation itself (Delta_BA at the rotating covariance, not minus fixed H);
  - which share of the area behind M lies in the first calls after the branch point;
  - the post-branch learning-rate multipliers of the design;
  - the rotation speeds tried in the pilot (R1), with the manipulation check and the rotation effect at each;
  - how far the alternative analyses of exploration X1 coincide (the same multipliers as the best of three).

  python3 scripts/explore/extra_r2.py [--out results/explore_extra_2026-12-02]

Reads results/regression_r2 through the loader of scripts/regression/analyze_r2.py (imported, not changed),
results/regression_r1/manipulation_check.json and results/explore_mult_2026-11-27/X1a_numbers.json, X1b_numbers.json.
Writes extra_numbers.json and extra_numbers.md.
"""
import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "regression"))
import analyze_r2 as A  # noqa: E402  (frozen; only imported)
import r2_design as D  # noqa: E402

SPECS, TAUS = ("S1", "S2"), (200, 600, 1500)
SHARE_ENDS = (100, 250, 500)  # share of the area from tau + 50 up to call tau + n, of the area from tau + 50 to 3000
ARMS = ("A", "B")


def trapezoid(xy):
    return sum(0.5 * (xy[i][1] + xy[i + 1][1]) * (xy[i + 1][0] - xy[i][0]) for i in range(len(xy) - 1))


class Runs(A.Runs):
    """The loader of the preregistered analysis, keeping also log10 kappa along the branch and the shares of the area."""

    def summary(self, rec, tau, trajectory):
        s = super().summary(rec, tau, trajectory)
        pts = [p for p in rec["series"] if p["call"] >= tau + 50]
        xy = [(p["call"], p["excess"]) for p in pts]
        total = trapezoid(xy)
        ok = math.isfinite(total) and total > 0
        if ok:  # the same integral as srf.regression.area_metric
            assert abs(math.log10(total) - s["M"]) < 1e-9, (rec.get("label"), tau)
        s["share"] = {n: trapezoid([q for q in xy if q[0] <= tau + n]) / total if ok else float("nan")
                      for n in SHARE_ENDS}
        s["kappa_path"] = [(p["call"], p.get("log10_kappa")) for p in pts]
        return s


def main_ks(cfg, key):
    ks = {("static", arm): k for arm, k in cfg["static_k"][key].items()}
    for s in D.ROT_STAGES:
        if key in D.rot_design(cfg, s):
            ks.update({(s, arm): D.rot_design(cfg, s)[key][arm] for arm in D.ROT_ARMS})
    return ks


def r2_part(R):
    cfg, alpha = R.cfg, R.cfg["alpha"]
    out = {}
    for spec in SPECS:
        for tau in TAUS:
            key = f"{spec}|{tau}"
            ks = main_ks(cfg, key)
            stages = [s for s in ("static", *D.ROT_STAGES) if (s, "A") in ks]
            cell = {"margin": cfg["margin"][key], "stages": {}}
            for s in stages:
                rows = {arm: [R.t[s][(spec, tau, arm, ks[(s, arm)])][seed] for seed in R.seeds] for arm in ARMS}
                kap = {arm: st.mean(r["kappa"] for r in rows[arm]) for arm in ARMS}
                # d along the branch: mean over seeds of log10 kappa_B - log10 kappa_A at each recorded call
                calls = [c for c, _ in rows["A"][0]["kappa_path"]]
                for arm in ARMS:
                    assert all([c for c, _ in r["kappa_path"]] == calls for r in rows[arm])
                path = [st.mean(rb["kappa_path"][i][1] - ra["kappa_path"][i][1] for ra, rb in zip(rows["A"], rows["B"]))
                        for i in range(len(calls))]
                dba = A.describe(A.diff([r["M"] for r in rows["B"]], [r["M"] for r in rows["A"]]), alpha)
                share = {arm: {str(n): st.mean(r["share"][n] for r in rows[arm]) for n in SHARE_ENDS} for arm in ARMS}
                cell["stages"][s] = {
                    "omega": 0.0 if s == "static" else D.rot_design(cfg, s)[key]["omega"],
                    "multipliers": {arm: A.mult_str(ks[(s, arm)]) for arm in ARMS},
                    "log10_kappa_last": kap,
                    "d_path": {"calls": calls, "mean_d": path, "n_points": len(path),
                               "n_below_zero": sum(x < 0 for x in path), "n_above_zero": sum(x > 0 for x in path),
                               "first": path[0], "min_after_first": min(path[1:]), "max_after_first": max(path[1:])},
                    "d_ba": dba,
                    "area_share_mean": share,
                }
            out[key] = cell
    return out


def factors(cfg):
    """Post-branch multipliers of arms A and B at their main index, per branch point (fixed H and both speeds)."""
    out = {}
    for tau in TAUS:
        vals = []
        for spec in SPECS:
            ks = main_ks(cfg, f"{spec}|{tau}")
            vals += [D.value(k) for (s, arm), k in ks.items() if arm in ARMS]
        out[str(tau)] = {"min": min(vals), "max": max(vals)}
    return out


def pilot_speeds(cfg):
    """The rotation speeds of the pilot R1 (30 seeds): check d (99% interval) and rotation effect (95% interval)."""
    mc = json.loads((ROOT / "results" / "regression_r1" / "manipulation_check.json").read_text())
    out = {}
    for spec in SPECS:
        for tau in TAUS:
            key = f"{spec}|{tau}"
            reg = {s: D.rot_design(cfg, s)[key]["omega"] for s in D.ROT_STAGES if key in D.rot_design(cfg, s)}
            rows = []
            for k, v in mc.items():
                if v["spec"] == spec and v["tau"] == tau and v["omega"] > 0:
                    rows.append({"omega": v["omega"], "log10_kappa_A": v["kappa_A"], "log10_kappa_B": v["kappa_B"],
                                 "d": v["kappa_B_minus_A"], "check_passes": v["check_passes"], "effect": v["effect"],
                                 "registered_as": [s for s, w in reg.items() if w == v["omega"]]})
            out[key] = sorted(rows, key=lambda r: r["omega"])
    return out


def x1_overlap():
    """Per dataset of X1: in how many of the judgments each alternative analysis used the same multipliers as the best
    of three (and therefore the same numbers, except for the half splits, which use other seeds)."""
    folder = ROOT / "results" / "explore_mult_2026-11-27"
    out = {}
    for name in ("X1a", "X1b"):
        d = json.loads((folder / f"{name}_numbers.json").read_text())
        res = {}
        for v in ("best_ext", "cross", "half1_to_2", "half2_to_1", "main"):
            same = total = same_mean = 0
            for c in d["conditions"].values():
                if v not in c:
                    continue
                for h in ("H3", "H4", "H3s"):
                    if h not in c["best_of_three"] or h not in c[v]:
                        continue
                    total += 1
                    same += c[v][h]["multipliers"] == c["best_of_three"][h]["multipliers"]
                    same_mean += c[v][h]["stats"]["mean"] == c["best_of_three"][h]["stats"]["mean"]
            if total:
                res[v] = {"judgments": total, "same_multipliers": same, "same_mean": same_mean}
        out[name] = res
    return out


def f3(x):
    return f"{x:+.3f}"


def report(o):
    L = ["# Numbers added after the results (exploratory; written by scripts/explore/extra_r2.py)", "",
         "None of these numbers enters a preregistered judgment.", "",
         "## log10 kappa at the last call (mean over seeds; the raw condition number of H is 10^3) and d along the branch",
         "", "| pair | stage | omega | multipliers A / B | kappa A | kappa B | points with mean d < 0 / > 0 | d at tau+50 | "
         "d after: min, max |", "|---|---|---|---|---|---|---|---|---|"]
    for key, c in o["r2"].items():
        for s, x in c["stages"].items():
            p = x["d_path"]
            L.append(f"| {key} | {s} | {x['omega']:g} | {x['multipliers']['A']} / {x['multipliers']['B']} | "
                     f"{x['log10_kappa_last']['A']:.2f} | {x['log10_kappa_last']['B']:.2f} | "
                     f"{p['n_below_zero']} / {p['n_above_zero']} of {p['n_points']} | {f3(p['first'])} | "
                     f"{f3(p['min_after_first'])}, {f3(p['max_after_first'])} |")
    L += ["", "## Delta_BA = M_B - M_A at each stage (mean [two-sided 99% interval]) and delta", "",
          "| pair | delta | fixed H | primary speed | secondary speed |", "|---|---|---|---|---|"]
    for key, c in o["r2"].items():
        cells = [f"{f3(c['stages'][s]['d_ba']['mean'])} [{f3(c['stages'][s]['d_ba']['lo'])}, {f3(c['stages'][s]['d_ba']['hi'])}]"
                 if s in c["stages"] else "—" for s in ("static", "rot", "rot2")]
        L.append(f"| {key} | {c['margin']:.3f} | " + " | ".join(cells) + " |")
    L += ["", "## Share of the area behind M in the first calls after the branch point (mean over seeds)", "",
          "| pair | stage | arm | " + " | ".join(f"to tau+{n}" for n in SHARE_ENDS) + " |",
          "|---|---|---|" + "---|" * len(SHARE_ENDS)]
    for key, c in o["r2"].items():
        for s in ("static", "rot"):
            for arm in ARMS:
                sh = c["stages"][s]["area_share_mean"][arm]
                L.append(f"| {key} | {s} | {arm} | " + " | ".join(f"{100 * sh[str(n)]:.0f}%" for n in SHARE_ENDS) + " |")
    L += ["", "## Post-branch multipliers of arms A and B (main index; fixed H and both speeds)", ""]
    L += [f"- tau = {t}: x{v['min']:.4g} to x{v['max']:.4g}" for t, v in o["factors"].items()]
    L += ["", "## Rotation speeds of the pilot R1 (30 seeds): check d (99% interval), rotation effect (95% interval)", "",
          "| pair | omega | registered as | kappa A / B | d | passes | effect |", "|---|---|---|---|---|---|---|"]
    for key, rows in o["pilot_speeds"].items():
        for r in rows:
            e = r["effect"]
            L.append(f"| {key} | {r['omega']:g} | {', '.join(r['registered_as']) or '—'} | "
                     f"{r['log10_kappa_A']:.2f} / {r['log10_kappa_B']:.2f} | {f3(r['d']['mean'])} | "
                     f"{'yes' if r['check_passes'] else 'no'} | {f3(e['mean'])} [{f3(e['lo'])}, {f3(e['hi'])}] |")
    L += ["", "## Exploration X1: alternative analyses with the same multipliers as the best of three", ""]
    for name, res in o["x1_overlap"].items():
        L += [f"- {name}: " + "; ".join(f"{v} {r['same_multipliers']} of {r['judgments']} (same mean {r['same_mean']})"
                                       for v, r in res.items())]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "explore_extra_2026-12-02"))
    a = ap.parse_args()
    cfg = D.load()
    R = Runs(cfg, ROOT / "results" / "regression_r2")
    if R.problems:
        sys.exit("The runs are incomplete or inconsistent:\n  " + "\n  ".join(R.problems[:20]))
    o = {"r2": r2_part(R), "factors": factors(cfg), "pilot_speeds": pilot_speeds(cfg), "x1_overlap": x1_overlap()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "extra_numbers.json").write_text(json.dumps(o, indent=1) + "\n")
    (out / "extra_numbers.md").write_text(report(o))
    print(f"wrote {out / 'extra_numbers.md'} and {out / 'extra_numbers.json'}")


if __name__ == "__main__":
    main()
