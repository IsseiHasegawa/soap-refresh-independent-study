#!/usr/bin/env python3
"""Pre-registered analysis of the confirmatory regression experiments R2 and R3 (docs/prereg_regression.md, 5.1-5.5).

  analyze_r2.py [--dir results/regression_r2] [--out DIR] [--deviation TEXT]

Reads every run of R2 (01_static) and R3 (02_rot_*: primary speed; 03_rot2_*: secondary speed), each from its last
rerun folder if there is one (decision D12). Stops without printing a number (exit status 2) if the data are
incomplete or inconsistent, if a job failed, or if a null pair differs. Stops too if the runs, the code or the
configuration are not the committed and pushed ones (rule 8); --deviation TEXT overrides only this check, and the text
and the failed checks are printed at the top of the output. Writes R2_numbers.md and R2_numbers.json; every number of
the report and of the paper comes from these two files (rule 7).

Per spectrum and branch point, per seed, each arm at its main multiplier of the configuration:
  Delta_BA = M_B - M_A,   Delta_CB = M_C - M_B,
  E  = (M_B - M_A at the primary rotation speed, R3) - (M_B - M_A without rotation, R2),
  E2 = the same at the secondary rotation speed.
One-sided t tests at the level alpha of the configuration:
  H4   support: Delta_BA < margin    refute: Delta_BA > margin
  H3   support: E > margin           refute: E < margin         (H3s: the same with E2)
  H2   support: Delta_CB > 0         refute: Delta_CB < margin   (refutation is judged first)
Primary spectrum at the primary speed: Holm over the branch points, separately for each hypothesis and direction.
Secondary spectrum and secondary speed: no correction. H4 is interpreted only where H3 (primary speed) is supported.
A judgement that uses a flagged run (a recorded excess loss that is not finite or above `blowup`, along the whole
trajectory of the run, or an M that is not finite) is "undetermined"; its tests stay in the Holm family as not passed.
Decision D14: "refresh helps because it tracks the curvature" may be said at a speed only where the manipulation check
passed in R1 (configuration) and passes in R3, and H3 is supported there.
"""
import argparse
import functools
import hashlib
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_design as D  # noqa: E402
from analyze_r1 import half_octave, mult_str, open_results, t_cdf, t_ppf  # noqa: E402

SIGMA, N_CALLS, T_CLAMP = 0.01, 3000, 60.0  # |t| > 60 has a p value below 1e-7 at any df used here
SUP, REF, UND = "supported", "refuted", "undetermined"
FLAGGED = UND + " (diverged or non-finite runs)"
SMALL = " (positive but smaller than the margin)"
# hypothesis -> quantity, supporting test (side, bound), refuting test (side, bound)
TESTS = {"H4": ("d_ba", ("below", "margin"), ("above", "margin")),
         "H3": ("effect", ("above", "margin"), ("below", "margin")),
         "H3s": ("effect2", ("above", "margin"), ("below", "margin")),
         "H2": ("d_cb", ("above", "zero"), ("below", "margin"))}
# hypothesis -> the runs its judgement uses (stage, arm)
USES = {"H4": (("static", "A"), ("static", "B")), "H2": (("static", "B"), ("static", "C")),
        "H3": (("rot", "A"), ("rot", "B"), ("static", "A"), ("static", "B")),
        "H3s": (("rot2", "A"), ("rot2", "B"), ("static", "A"), ("static", "B"))}
NEIGHBOURS = {"static": D.STATIC_ARMS, "rot": D.ROT_ARMS, "rot2": D.ROT_ARMS}  # arms run at main / sqrt 2 and main * sqrt 2
NAMES = {"H4": "H4: Delta_BA < margin (refresh does not help)",
         "H3": "H3: rotation effect E > margin at the primary speed (positive control)",
         "H3s": "H3 at the secondary speed: E2 > margin (secondary)",
         "H2": "H2: Delta_CB > 0 (scale adaptation is needed)"}


# ----------------------------------------------------------------------------------------------- statistics
@functools.lru_cache(maxsize=None)
def t_quantile(p, df):
    return t_ppf(p, df)


def describe(vals, alpha):
    """n, mean, sd and the two-sided (1 - 2 alpha) interval of the mean; None if a value is not finite."""
    if not all(math.isfinite(v) for v in vals):
        return None
    n, m, sd = len(vals), st.mean(vals), st.stdev(vals)
    half = t_quantile(1 - alpha, n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "lo": m - half, "hi": m + half, "level": 1 - 2 * alpha,
            "differs_from_zero": m - half > 0 or m + half < 0}


def lower_975(vals):
    """Lower limit of the one-sided 97.5% interval: the rule of the margin (docs/experiment_plan.md, 2.5)."""
    n, m, sd = len(vals), st.mean(vals), st.stdev(vals)
    return m - t_quantile(0.975, n - 1) * sd / math.sqrt(n)


def p_one_sided(vals, bound, side):
    """p value of the one-sided t test for 'mean < bound' (side 'below') or 'mean > bound' (side 'above')."""
    n, m, sd = len(vals), st.mean(vals), st.stdev(vals)
    if sd == 0.0:
        return 0.0 if (m < bound if side == "below" else m > bound) else 1.0
    t = max(-T_CLAMP, min(T_CLAMP, (m - bound) / (sd / math.sqrt(n))))
    return min(1.0, max(0.0, t_cdf(t if side == "below" else -t, n - 1)))


def holm(pvals, alpha):
    """Holm's step-down procedure; True where the test passes. None (a test that was not done) never passes
    and stays in the family."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: 2.0 if pvals[i] is None else pvals[i])
    passed = [False] * m
    for rank, i in enumerate(order):
        if pvals[i] is None or pvals[i] > alpha / (m - rank):
            break
        passed[i] = True
    return passed


def label(hyp, pass_support, pass_refute, flagged=0):
    if flagged:
        return FLAGGED
    if hyp == "H2":  # refutation first; a refuted H2 with a positive difference is reported separately
        if pass_refute:
            return REF + (SMALL if pass_support else "")
        return SUP if pass_support else UND
    return SUP if pass_support else REF if pass_refute else UND


def base_label(x):
    """supported / refuted / undetermined, without the sub-label (decision D11 compares judgements this way)."""
    return x.split(" (")[0]


def h2_overall(by_tau):
    """H2, regression part as a whole: supported at every branch point, or refuted at one (with its sub-labels)."""
    if all(x == SUP for x in by_tau.values()):
        return SUP
    refuted = [f"tau={tau}: {x}" for tau, x in by_tau.items() if x.startswith(REF)]
    return REF + " (" + "; ".join(refuted) + ")" if refuted else UND


# ----------------------------------------------------------------------------------------------------- data
def diff(x, y):
    return [a - b for a, b in zip(x, y)]


class Runs:
    """All runs of R2 (static) and R3 (rot, rot2): stage -> (spec, tau, arm, multiplier index) -> seed -> summary."""

    def __init__(self, cfg, base):
        self.cfg, self.seeds, self.base, self.blowup = cfg, D.seeds(cfg), Path(base), cfg["blowup"]
        self.t = {stage: defaultdict(dict) for stage in ("static", *D.ROT_STAGES)}
        self.null = defaultdict(dict)     # (spec, tau) -> seed -> True if A' equals the unbranched run
        self.prefix = defaultdict(dict)   # (stage, spec, tau) -> seed -> signature of the unbranched run
        self.problems, self.sessions, self.used, self.reasons, self.partial = [], [], {}, {}, []
        for logical, (stage, specs, taus, omega) in D.folders(cfg).items():
            folder = D.resolve(self.base, logical)
            self.used[logical] = folder.name
            if folder.name != logical:  # a rerun folder (decision D12) must say why it was run
                note = folder / D.RERUN_REASON
                if note.exists() and note.read_text().strip():
                    self.reasons[folder.name] = note.read_text().strip()
                else:
                    self.problems.append(f"{folder.name}: a rerun folder without {D.RERUN_REASON}")
            self._load(folder, stage, specs, taus, omega)
        known = {f.name for f in self.base.glob("*") if f.is_dir()} - set(self.used.values())
        self.unread = sorted(n for n in known if not any(n == x or n.startswith(x + "_rerun") for x in self.used))
        self._check_complete()

    def expected(self, stage, spec, tau):
        """(arm, multiplier index) of every branch of the design; arm A at index 0 of R2 is the unbranched run."""
        key = f"{spec}|{tau}"
        if stage == "static":
            return {(arm, k) for arm in D.STATIC_ARMS + D.BASIS_ARMS for k in D.static_ks(self.cfg, key, arm)
                    if (arm, k) != ("A", 0)}
        return {(arm, k) for arm in D.ROT_ARMS for k in D.rot_ks(self.cfg, stage, key, arm)}

    def summary(self, rec, tau, trajectory):
        m = rec["M"][str(tau)]
        bad = not math.isfinite(m) or any(not math.isfinite(x) or x > self.blowup for x in trajectory)
        return {"M": m, "final": rec["final_excess"], "bad": bad, "kappa": rec["series"][-1].get("log10_kappa")}

    def _put(self, table, key, seed, value, where):
        if seed in table[key]:
            self.problems.append(f"{where}: a second run of {key}")
        table[key][seed] = value

    def _load(self, folder, stage, specs, taus, omega):
        if not (folder / "results.jsonl").exists() and not (folder / "results.jsonl.gz").exists():
            self.problems.append(f"{folder.name}: no results")
            return
        if not (folder / "env.json").exists():
            self.problems.append(f"{folder.name}: no env.json")
            return
        env = json.loads((folder / "env.json").read_text())
        self.sessions += [{"folder": folder.name, "commit": s["git"]["commit"], "dirty": s["git"]["dirty"],
                           "python": s["python"].split()[0], "torch": s.get("torch"), "numpy": s.get("numpy")}
                          for s in env["sessions"]]
        self.partial += [f"{folder.name}/{Path(s['partial_line_moved_to']).name}" for s in env["sessions"]
                         if s.get("partial_line_moved_to")]  # cut-off lines kept aside by srf.jobs (the job ran again)
        table, lines = self.t[stage], 0
        with open_results(folder) as fh:
            for i, line in enumerate(fh, 1):
                lines += 1
                try:
                    self._record(json.loads(line), f"{folder.name} line {i}", table, stage, specs, taus, omega)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError) as exc:
                    self.problems.append(f"{folder.name} line {i}: not a complete record ({type(exc).__name__})")
        if lines != env["n_jobs"]:
            self.problems.append(f"{folder.name}: {lines} of {env['n_jobs']} jobs")

    def _record(self, r, where, table, stage, specs, taus, omega):
        job = r["job"]
        spec, seed = job["spec"], job["seed"]
        if r["status"] != "ok":
            self.problems.append(f"{where}: job status {r['status']}")
            return
        if (job["stage"] != ("branch" if stage == "static" else "rotation") or spec not in specs
                or seed not in self.seeds or job["lr"] != D.lr(self.cfg, spec) or job["sigma"] != SIGMA
                or job["n_calls"] != N_CALLS or not set(job["taus"]) <= set(taus)):
            self.problems.append(f"{where}: settings differ from the configuration")
            return
        prefix = r["result"][0]
        pre = [(p["call"], p["excess"]) for p in prefix["series"]]
        sig = hashlib.sha256(json.dumps([prefix["digest"], pre]).encode()).hexdigest()
        for tau in job["taus"]:
            self._put(self.prefix, (stage, spec, tau), seed, sig, where)
            if stage == "static":
                self._put(table, (spec, tau, "A", 0), seed, self.summary(prefix, tau, [x for _, x in pre]), where)
        digests = {e["digest"] for e in r["result"][1:]} | ({prefix["digest"]} if stage == "static" else set())
        if len(digests) > 1:
            self.problems.append(f"{where}: the data order differs between the branches of one job")
        for e in r["result"][1:]:
            tau = e["tau"]
            trajectory = [x for c, x in pre if c <= tau] + [p["excess"] for p in e["series"]]
            if e["label"] == "A'":
                if stage != "static":
                    self.problems.append(f"{where}: a null pair outside R2")
                    continue
                same = (e["M"][str(tau)] == prefix["M"][str(tau)]
                        and [(c, x) for c, x in pre if c > tau] == [(p["call"], p["excess"]) for p in e["series"]])
                self._put(self.null, (spec, tau), seed, same, where)
                continue
            k = half_octave(e["lr_mult"])
            if e["omega"] != omega or (e["arm"], k) not in self.expected(stage, spec, tau):
                self.problems.append(f"{where}: a run outside the design ({e['arm']} {mult_str(k)}, omega {e['omega']})")
                continue
            self._put(table, (spec, tau, e["arm"], k), seed, self.summary(e, tau, trajectory), where)

    def _check_complete(self):
        cfg, missing = self.cfg, defaultdict(int)
        for stage in self.t:
            for spec in cfg["specs"]:
                for tau in cfg["taus"]:
                    key = f"{spec}|{tau}"
                    if stage != "static" and key not in D.rot_design(cfg, stage):
                        continue
                    need = self.expected(stage, spec, tau) | ({("A", 0)} if stage == "static" else set())
                    for seed in self.seeds:
                        for arm, k in need:
                            if seed not in self.t[stage][(spec, tau, arm, k)]:
                                missing[f"{stage} {key} {arm} {mult_str(k)}"] += 1
                        if stage == "static" and seed not in self.null[(spec, tau)]:
                            missing[f"static {key} A'"] += 1
                        mine, ref = self.prefix[(stage, spec, tau)].get(seed), self.prefix[("static", spec, tau)].get(seed)
                        if stage != "static" and mine is not None and ref is not None and mine != ref:
                            self.problems.append(f"{stage} {key} seed {seed}: the unbranched run differs from the one of R2")
        self.problems += [f"missing runs: {what} ({n} of {len(self.seeds)} seeds)" for what, n in sorted(missing.items())]
        pairs = [v for d in self.null.values() for v in d.values()]
        if not all(pairs):
            self.problems.append(f"null pair: A' differs from the unbranched run in {pairs.count(False)} of {len(pairs)} "
                                 "pairs (decision D8: nothing is interpreted until the cause is found)")

    def column(self, stage, spec, tau, arm, k, field="M"):
        return [self.t[stage][(spec, tau, arm, k)][s][field] for s in self.seeds]

    def n_bad(self, stage, spec, tau, arm, k):
        return sum(r["bad"] for r in self.t[stage][(spec, tau, arm, k)].values())


# ------------------------------------------------------------------------------------------------- analysis
def log10_all(vals):
    return [math.log10(v) if math.isfinite(v) and v > 0 else float("nan") for v in vals]


def condition(R, spec, tau):
    """Quantities and p values of one spectrum and branch point at the main multipliers and at the best of three
    (no labels yet), and the secondary numbers."""
    cfg, key, alpha = R.cfg, f"{spec}|{tau}", R.cfg["alpha"]
    margin = cfg["margin"][key]
    stages = ["static"] + [s for s in D.ROT_STAGES if key in D.rot_design(cfg, s)]
    main = {("static", arm): k for arm, k in cfg["static_k"][key].items()}
    for s in stages[1:]:
        main.update({(s, arm): D.rot_design(cfg, s)[key][arm] for arm in D.ROT_ARMS})
    hyps = ["H4", "H3", "H2"] + (["H3s"] if "rot2" in stages else [])

    def col(stage, arm, k, field="M"):
        return R.column(stage, spec, tau, arm, k, field)

    def quantities(ks):
        base = diff(col("static", "B", ks[("static", "B")]), col("static", "A", ks[("static", "A")]))
        q = {"d_ba": base, "d_cb": diff(col("static", "C", ks[("static", "C")]), col("static", "B", ks[("static", "B")]))}
        for s, name in (("rot", "effect"), ("rot2", "effect2")):
            if s in stages:
                q[name] = diff(diff(col(s, "B", ks[(s, "B")]), col(s, "A", ks[(s, "A")])), base)
        return q

    def tests(ks):
        q, out = quantities(ks), {}
        for hyp in hyps:
            quantity, sup, ref = TESTS[hyp]
            flagged = sum(R.n_bad(s, spec, tau, arm, ks[(s, arm)]) for s, arm in USES[hyp])
            t = {"quantity": quantity, "flagged_runs": flagged, "stats": describe(q[quantity], alpha),
                 "multipliers": {f"{s} {arm}": mult_str(ks[(s, arm)]) for s, arm in USES[hyp]}}
            for name, (side, bound) in (("support", sup), ("refute", ref)):
                t[f"p_{name}"] = None if flagged else p_one_sided(q[quantity], margin if bound == "margin" else 0.0, side)
            out[hyp] = t
        return out

    # decision D11: each arm with neighbours at whichever of its three multipliers has the smallest mean M
    per_arm, best = {}, dict(main)
    for s in stages:
        for arm in NEIGHBOURS[s]:
            k0 = main[(s, arm)]
            means = {k: describe(col(s, arm, k), alpha) for k in (k0 - 1, k0, k0 + 1)}
            ok = {k: d["mean"] for k, d in means.items() if d is not None and R.n_bad(s, spec, tau, arm, k) == 0}
            best[(s, arm)] = min(ok, key=lambda k: (ok[k], k)) if ok else k0
            per_arm[f"{s} {arm}"] = {"main": mult_str(k0), "best_of_three": mult_str(best[(s, arm)]),
                                     "means": {mult_str(k): d for k, d in means.items()}}
    out = {"margin": margin, "stages": stages, "hyps": hyps,
           "omega": {s: D.rot_design(cfg, s)[key]["omega"] for s in stages[1:]},
           "main": tests(main), "best_of_three": tests(best), "per_arm": per_arm}
    # secondary numbers (5.5); none of them enters a judgement
    one = {"d_ba": ("B", "A"), "d_cb": ("C", "B")}
    out["at_multiplier_1"] = {name: {"flagged_runs": R.n_bad("static", spec, tau, x, 0) + R.n_bad("static", spec, tau, y, 0),
                                     "stats": describe(diff(col("static", x, 0), col("static", y, 0)), alpha)}
                              for name, (x, y) in one.items()}

    def final(s, arm):
        return log10_all(col(s, arm, main[(s, arm)], "final"))

    fin_base = diff(final("static", "B"), final("static", "A"))
    out["final_loss_log10"] = {"d_ba": describe(fin_base, alpha),
                               "d_cb": describe(diff(final("static", "C"), final("static", "B")), alpha)}
    for s, name in (("rot", "effect"), ("rot2", "effect2")):
        if s in stages:
            out["final_loss_log10"][name] = describe(diff(diff(final(s, "B"), final(s, "A")), fin_base), alpha)
    bv = diff(col("static", "B_id", main[("static", "B_id")]), col("static", "A", main[("static", "A")]))
    low = lower_975(bv) if all(math.isfinite(v) for v in bv) else None
    out["basis_value"] = {"stats": describe(bv, alpha), "margin_if_recomputed": low / 2 if low is not None and low > 0 else None,
                          "flagged_runs": R.n_bad("static", spec, tau, "B_id", main[("static", "B_id")])
                          + R.n_bad("static", spec, tau, "A", main[("static", "A")])}
    out["reset_effect"] = {"stats": describe(diff(col("static", "B_cal", main[("static", "B_cal")]),
                                                  col("static", "B", main[("static", "B")])), alpha)}
    out["manipulation_check"] = {}
    for s in stages:
        ka, kb = col(s, "A", main[(s, "A")], "kappa"), col(s, "B", main[(s, "B")], "kappa")
        d = describe(diff(kb, ka), alpha) if all(v is not None for v in ka + kb) else None
        out["manipulation_check"][s] = {"stats": d, "passes": None if d is None else d["lo"] > 0,
                                         "r1_passed": None if s == "static" else D.rot_design(cfg, s)[key]["r1_check_passes"]}
    return out


def judge(res, cfg, variant):
    """Labels of one variant ('main' or 'best_of_three') for every condition, in place."""
    taus, alpha, primary = cfg["taus"], cfg["alpha"], cfg["primary"]
    for spec in cfg["specs"]:
        for hyp in TESTS:
            keys = [k for k in (f"{spec}|{tau}" for tau in taus) if hyp in res[k]["hyps"]]
            for name in ("support", "refute"):
                ps = [res[k][variant][hyp][f"p_{name}"] for k in keys]
                corrected = spec == primary and hyp != "H3s"
                passed = holm(ps, alpha) if corrected else [p is not None and p <= alpha for p in ps]
                for k, ok in zip(keys, passed):
                    res[k][variant][hyp][f"pass_{name}"] = ok
        for tau in taus:
            t = res[f"{spec}|{tau}"][variant]
            for hyp in t:
                t[hyp]["label"] = label(hyp, t[hyp]["pass_support"], t[hyp]["pass_refute"], t[hyp]["flagged_runs"])
            t["H4"]["interpreted"] = t["H3"]["label"] == SUP


def analyse(R):
    cfg = R.cfg
    res = {f"{spec}|{tau}": condition(R, spec, tau) for spec in cfg["specs"] for tau in cfg["taus"]}
    for variant in ("main", "best_of_three"):
        judge(res, cfg, variant)
    for c in res.values():
        c["mechanism"] = {}
        for s, hyp in (("rot", "H3"), ("rot2", "H3s")):
            if s in c["stages"]:
                m = c["manipulation_check"][s]
                c["mechanism"][s] = bool(m["r1_passed"] and m["passes"] and c["main"][hyp]["label"] == SUP)
        c["sensitive"] = {hyp: base_label(c["main"][hyp]["label"]) != base_label(c["best_of_three"][hyp]["label"])
                          for hyp in c["hyps"]}
    primary = cfg["primary"]
    overall = {v: h2_overall({tau: res[f"{primary}|{tau}"][v]["H2"]["label"] for tau in cfg["taus"]})
               for v in ("main", "best_of_three")}
    flagged = []
    for stage, table in R.t.items():
        for (spec, tau, arm, k), runs in sorted(table.items()):
            n = sum(r["bad"] for r in runs.values())
            if n:
                flagged.append({"stage": stage, "condition": f"{spec}|{tau}", "arm": arm, "multiplier": mult_str(k), "runs": n})
    return {"config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
            "n_seeds": len(R.seeds), "seeds": cfg["seeds"], "alpha": cfg["alpha"], "primary": primary,
            "folders": R.used, "rerun_reasons": R.reasons, "unread_folders": R.unread, "partial_lines": R.partial,
            "sessions": R.sessions, "null_pairs": sum(len(d) for d in R.null.values()),
            "flagged_runs": flagged, "H2_overall_primary": overall, "conditions": res}


# --------------------------------------------------------------------------------------------------- report
def check_word(passes, yes, no):
    """Wording of a manipulation check: None means that it could not be computed (a kappa was not finite)."""
    return "not computable" if passes is None else (yes if passes else no)


def f_stats(s):
    return "not finite" if s is None else f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] (sd {s['sd']:.3f})"


def f_p(p):
    return "—" if p is None else "<1e-6" if p < 1e-6 else f"{p:.2g}"


def report(a, deviation=None):
    level = f"{100 * (1 - 2 * a['alpha']):g}%"
    specs = sorted({k.split("|")[0] for k in a["conditions"]}, key=lambda s: s != a["primary"])
    taus = sorted({int(k.split("|")[1]) for k in a["conditions"]})
    commits = sorted({(s["commit"], s["dirty"]) for s in a["sessions"]})
    envs = sorted({(s["python"], str(s["torch"]), str(s["numpy"])) for s in a["sessions"]})
    reruns = {k: v for k, v in a["folders"].items() if k != v}
    out = ["# R2 and R3: confirmatory regression experiments (written by scripts/regression/analyze_r2.py)", ""]
    if deviation:
        out += [f"**DEVIATION (rule 8 checks overridden):** {deviation['text']}", "",
                "Failed checks: " + "; ".join(deviation["problems"]), ""]
    out += [f"- seeds {a['seeds'][0]}-{a['seeds'][1]} ({a['n_seeds']} per condition); one-sided level {a['alpha']} "
            f"(two-sided {level} intervals); configuration sha256 {a['config_sha256'][:16]}",
            "- commits of the runs: " + ", ".join(f"{c[:7]}{' (dirty)' if d else ''}" for c, d in commits)
            + "; environments (Python, PyTorch, NumPy): " + "; ".join(" / ".join(e) for e in envs),
            "- folders read: " + ", ".join(a["folders"].values())
            + (" — RERUN FOLDERS USED (decision D12): " + "; ".join(f"{k}: {v}" for k, v in a["rerun_reasons"].items()) if reruns else ""),
            "- folders in the results folder that are not part of the design (not read): " + (", ".join(a["unread_folders"]) or "none"),
            "- cut-off lines moved aside when a session resumed (the job was run again): " + (", ".join(a["partial_lines"]) or "none"),
            f"- null pairs: {a['null_pairs']}, all identical",
            "- flagged runs (decision D9, any multiplier): " + ("none" if not a["flagged_runs"] else "; ".join(
                f"{f['stage']} {f['condition']} {f['arm']} {f['multiplier']}: {f['runs']}" for f in a["flagged_runs"])), ""]
    for spec in specs:
        role = "primary; Holm over the branch points" if spec == a["primary"] else "secondary; no correction"
        out += [f"## {spec} ({role})", ""]
        for hyp in ("H3", "H4", "H2", "H3s"):
            rows = [(tau, a["conditions"][f"{spec}|{tau}"]) for tau in taus if hyp in a["conditions"][f"{spec}|{tau}"]["hyps"]]
            if not rows:
                continue
            note = " (no correction)" if hyp == "H3s" else ""
            out += [f"### {NAMES[hyp]}{note}", "", f"| tau | margin | mean [{level} CI] (sd) | differs from 0 | p support | "
                    "p refute | passes | judgement | best of three |", "|---|---|---|---|---|---|---|---|---|"]
            for tau, c in rows:
                t, b = c["main"][hyp], c["best_of_three"][hyp]
                b_extra = "" if hyp != "H4" or b["interpreted"] else "; not interpreted"
                passes = "/".join(n for n in ("support", "refute") if t[f"pass_{n}"]) or "—"
                extra = "" if hyp != "H4" or t["interpreted"] else "; not interpreted (H3 not supported)"
                speed = f" (omega {c['omega']['rot2' if hyp == 'H3s' else 'rot']:g})" if hyp.startswith("H3") else ""
                diffz = "—" if t["stats"] is None else ("yes" if t["stats"]["differs_from_zero"] else "no")
                out.append(f"| {tau}{speed} | {c['margin']:.3f} | {f_stats(t['stats'])} | {diffz} | {f_p(t['p_support'])} | "
                           f"{f_p(t['p_refute'])} | {passes} | {t['label']}{extra} | {b['label']}{b_extra}"
                           + (" — SENSITIVE to the multipliers" if c["sensitive"][hyp] else "") + " |")
            out.append("")
        if spec == a["primary"]:
            o = a["H2_overall_primary"]
            out += [f"H2, regression part as a whole ({spec}): **{o['main']}** (best of three: {o['best_of_three']})", ""]
    out += ["## Manipulation check (log10 kappa of B minus A at the last call; passes when the lower limit is above 0)", "",
            "| condition | no rotation (R2) | primary speed (R3) | secondary speed (R3) |", "|---|---|---|---|"]
    for key, c in a["conditions"].items():
        cells = []
        for s in ("static", "rot", "rot2"):
            m = c["manipulation_check"].get(s)
            cells.append("—" if m is None else f_stats(m["stats"]) + ("" if s == "static" else
                         f" — {check_word(m['passes'], 'passes', 'fails')} (omega {c['omega'][s]:g})"))
        out.append(f"| {key} | " + " | ".join(cells) + " |")
    out += ["", "## 'Refresh helps because it tracks the curvature' (decision D14: the check passed in R1 and in R3, and H3 is supported)", "",
            "| condition | primary speed | secondary speed |", "|---|---|---|"]
    for key, c in a["conditions"].items():
        cells = []
        for s in ("rot", "rot2"):
            if s not in c["mechanism"]:
                cells.append("—")
                continue
            m = c["manipulation_check"][s]
            cells.append(("may be said" if c["mechanism"][s] else "not said")
                         + f" (R1 check {check_word(m['r1_passed'], 'passed', 'failed')}, R3 check {check_word(m['passes'], 'passed', 'failed')})")
        out.append(f"| {key} | " + " | ".join(cells) + " |")
    out += ["", "## Multipliers: mean M of each arm at main / sqrt 2, main and main * sqrt 2 (decision D11)", "",
            "| condition | arm | main | best of three | mean M at the three multipliers |", "|---|---|---|---|---|"]
    for key, c in a["conditions"].items():
        for arm, p in c["per_arm"].items():
            cells = "; ".join(f"{k}: {'not finite' if d is None else format(d['mean'], '+.3f')}" for k, d in p["means"].items())
            out.append(f"| {key} | {arm} | {p['main']} | {p['best_of_three']} | {cells} |")
    out += ["", "## Secondary numbers (not used in any judgement)", "",
            "| condition | Delta_BA at x1 | Delta_CB at x1 | basis value B_id - A | margin if recomputed | reset effect B_cal - B |",
            "|---|---|---|---|---|---|"]
    for key, c in a["conditions"].items():
        m = c["basis_value"]["margin_if_recomputed"]
        out.append(f"| {key} | {f_stats(c['at_multiplier_1']['d_ba']['stats'])} | {f_stats(c['at_multiplier_1']['d_cb']['stats'])} | "
                   f"{f_stats(c['basis_value']['stats'])} | {'—' if m is None else f'{m:.3f}'} (fixed: {c['margin']:.3f}) | "
                   f"{f_stats(c['reset_effect']['stats'])} |")
    out += ["", "Final excess loss (log10) instead of M, at the main multipliers:", "",
            "| condition | Delta_BA | Delta_CB | effect (primary speed) | effect (secondary speed) |", "|---|---|---|---|---|"]
    for key, c in a["conditions"].items():
        f = c["final_loss_log10"]
        out.append(f"| {key} | {f_stats(f['d_ba'])} | {f_stats(f['d_cb'])} | {f_stats(f.get('effect'))} | "
                   + ("—" if "effect2" not in f else f_stats(f["effect2"])) + " |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(D.ROOT / "results" / "regression_r2"))
    ap.add_argument("--out", default=None, help="folder of R2_numbers.md and R2_numbers.json (default: --dir)")
    ap.add_argument("--deviation", default=None, metavar="TEXT",
                    help="override the rule-8 checks only, with the reason recorded at the top of the output")
    a = ap.parse_args(argv)
    R = Runs(D.load(), a.dir)
    if R.problems:
        print("The data are not analysed:\n  " + "\n  ".join(R.problems[:40])
              + (f"\n  ... and {len(R.problems) - 40} more" if len(R.problems) > 40 else ""))
        sys.exit(2)
    guard = D.check_pushed(D.ROOT) + D.check_runs(D.ROOT, R.sessions)
    if guard and not a.deviation:
        print("The data are not analysed (rule 8):\n  " + "\n  ".join(guard))
        sys.exit(2)
    result = analyse(R)
    deviation = {"text": a.deviation, "problems": guard} if guard else None
    result["deviation"] = deviation
    out = Path(a.out or a.dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "R2_numbers.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "R2_numbers.md").write_text(report(result, deviation))
    print(f"wrote {out / 'R2_numbers.md'} and {out / 'R2_numbers.json'}")


if __name__ == "__main__":
    main()
