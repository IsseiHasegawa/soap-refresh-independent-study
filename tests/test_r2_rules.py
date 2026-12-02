"""Tests of the fixed values and of the pre-registered analysis of R2 and R3 (docs/prereg_regression.md, sections 4-5).

Run with:  PYTHONPATH=src python3 -m unittest discover -s tests
The end-to-end tests write made-up result files (in the format of srf.regression.run_seed) for a 20-seed copy of the
design and check the judgements that the analysis must reach. The guard tests use a temporary git repository.
"""
import copy
import gzip
import importlib.util
import json
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "regression"), str(ROOT / "src")]

import analyze_r2 as A2  # noqa: E402
import check_manipulation_r1  # noqa: E402
import make_r2_config  # noqa: E402
import r2_design as D  # noqa: E402
import run_r2  # noqa: E402
from analyze_r1 import mult_str, t_cdf, t_ppf  # noqa: E402

CFG = D.load()


class FixedValues(unittest.TestCase):
    def test_config_is_the_copy_of_the_r1_outputs(self):
        self.assertEqual(D.CONFIG.read_text(), make_r2_config.text())

    def test_design_constants(self):
        self.assertEqual((D.seeds(CFG)[0], D.seeds(CFG)[-1], len(D.seeds(CFG))), (1000, 1179, 180))
        self.assertEqual((CFG["alpha"], CFG["blowup"], CFG["primary"], CFG["taus"]), (0.005, 100.0, "S1", [200, 600, 1500]))
        self.assertEqual(D.lr(CFG, "S1"), 0.008 * 2.0 ** -0.5)
        self.assertEqual(D.rot_groups(CFG, "rot"), {"S1_w0.03": ("S1", 0.03, [200, 600, 1500]),
                                                    "S2_w0.01": ("S2", 0.01, [1500]), "S2_w0.1": ("S2", 0.1, [200, 600])})
        self.assertEqual(D.rot_groups(CFG, "rot2"), {"S1_w0.01": ("S1", 0.01, [200, 600, 1500]),
                                                     "S2_w0.03": ("S2", 0.03, [200, 600])})
        self.assertEqual(list(D.folders(CFG)), ["01_static", "02_rot_S1_w0.03", "02_rot_S2_w0.01", "02_rot_S2_w0.1",
                                                "03_rot2_S1_w0.01", "03_rot2_S2_w0.03"])
        self.assertEqual(D.static_ks(CFG, "S1|600", "A"), [-2, -1, 0])   # main 2^(-1/2); multiplier 1 is a neighbour
        self.assertEqual(D.static_ks(CFG, "S1|200", "C"), [0, 4, 5, 6])  # main 2^(5/2), its neighbours, multiplier 1
        self.assertEqual(D.static_ks(CFG, "S1|200", "B_id"), [2])
        self.assertEqual(D.rot_ks(CFG, "rot", "S2|600", "B"), [-2, -1, 0])
        self.assertEqual(D.rot_ks(CFG, "rot2", "S1|600", "A"), [-1, 0, 1])
        self.assertIsNone(CFG["rotation_secondary"]["S2|1500"])

    def test_manipulation_check_file_is_reproduced_from_the_r1_results(self):
        rows, text = check_manipulation_r1.compute()
        r1 = ROOT / "results" / "regression_r1"
        self.assertEqual(json.dumps(rows, indent=1) + "\n", (r1 / "manipulation_check.json").read_text())
        self.assertEqual(text, (r1 / "manipulation_check.md").read_text())

    def test_planning_files_are_reproduced_from_the_r1_results(self):
        r1 = ROOT / "results" / "regression_r1"
        runs = (("planning_seeds", []),
                ("planning_seeds_99", ["--alphas", "0.005", "0.005/3", "--secondary", "configs/regression_r2.json"]))
        with tempfile.TemporaryDirectory() as tmp:
            for name, extra in runs:
                out = Path(tmp, name + ".md")
                subprocess.run([sys.executable, "scripts/regression/power_regression.py", "--r1", "results/regression_r1",
                                "--out", str(out), *extra], cwd=ROOT, check=True, capture_output=True)
                for suffix in (".md", ".json"):
                    self.assertEqual(out.with_suffix(suffix).read_bytes(), (r1 / (name + suffix)).read_bytes(), name + suffix)

    def test_secondary_speed_follows_the_rule_of_d10(self):
        rows = json.loads((ROOT / "results" / "regression_r1" / "manipulation_check.json").read_text())
        for key, r in CFG["rotation"].items():
            mine = {x["omega"]: x for x in rows.values() if f"{x['spec']}|{x['tau']}" == key}
            sec = CFG["rotation_secondary"][key]
            self.assertEqual(sec is None, mine[r["omega"]]["check_passes"], key)
            if sec is not None:
                passing = [w for w, x in mine.items() if w > 0 and x["check_passes"]]
                self.assertEqual(sec["omega"], max(passing), key)
                self.assertEqual((sec["A"], sec["B"]), (mine[sec["omega"]]["best_A"], mine[sec["omega"]]["best_B"]))
        row = {"spec": "S9", "tau": 1, "omega": 0.1, "check_passes": False, "status": "final / final", "effect": {},
               "best_A": 0, "best_B": 0}
        with self.assertRaises(ValueError):  # no speed passes
            make_r2_config.secondary("S9|1", 0.1, {"a": row, "b": dict(row, omega=0.01)})
        with self.assertRaises(ValueError):  # the passing speed is not final
            make_r2_config.secondary("S9|1", 0.1, {"a": row, "b": dict(row, omega=0.01, check_passes=True, status="refine / final")})

    @unittest.skipUnless((ROOT / "docs" / "prereg_regression.md").exists(),
                         "the preregistration document is not in this repository")
    def test_tables_of_the_preregistration_match_the_configuration(self):
        text = (ROOT / "docs" / "prereg_regression.md").read_text()
        num = r"([\d.]+)"
        static = re.findall(rf"^\| (S[12]) \| (\d+) \| {num} \| {num} \| {num} \| {num} \| {num} \|$", text, re.M)
        self.assertEqual(len(static), 6)
        for spec, tau, *cells in static:
            want = [mult_str(CFG["static_k"][f"{spec}|{tau}"][arm]) for arm in ("A", "B", "C", "B_cal", "B_id")]
            self.assertEqual(["x" + c for c in cells], want, f"{spec}|{tau}")
        primary, secondary = text.split("**副の速さ（D10）**")
        primary = primary.split("### 4.3")[1]
        secondary = secondary.split("### 4.4")[0]
        for part, stage in ((primary, "rotation"), (secondary, "rotation_secondary")):
            rows = re.findall(r"^\| (S[12]) \| (\d+) \| ([\d.—]+) \| ([\d.—]+) \| ([\d.—]+) \|$", part, re.M)
            self.assertEqual(len(rows), 6, stage)
            for spec, tau, omega, a, b in rows:
                r = CFG[stage][f"{spec}|{tau}"]
                if r is None:
                    self.assertEqual((omega, a, b), ("—", "—", "—"))
                else:
                    self.assertEqual((float(omega), "x" + a, "x" + b), (r["omega"], mult_str(r["A"]), mult_str(r["B"])))
        margins = re.findall(rf"^\| (S[12]) \| {num} \| {num} \| {num} \|$", text, re.M)
        self.assertEqual(len(margins), 2)
        for spec, *cells in margins:
            self.assertEqual(cells, [f"{CFG['margin'][f'{spec}|{tau}']:.3f}" for tau in CFG["taus"]])
        self.assertIn("1000〜1179 の 180 個", text)


class Statistics(unittest.TestCase):
    def test_t_distribution_against_scipy(self):
        # reference values: scipy.stats.t.cdf and t.ppf (scipy 1.18.1), computed on 2026-11-23 and 2026-11-24
        for (x, df), want in {(-2.5, 129): 0.006836823144283405, (1.0, 129): 0.8404086949664806,
                              (-6.0, 129): 9.322149022060229e-09, (-2.4, 129): 0.00891187783560323,
                              (-2.5, 5): 0.02724504967118813, (0.3, 29): 0.6168414533355161,
                              (-2.9, 179): 0.0020996318791005877, (-3.2, 179): 0.0008129590798228686,
                              (-2.7, 179): 0.003799551181637646, (-8.0, 179): 7.511084807113095e-14}.items():
            self.assertAlmostEqual(t_cdf(x, df), want, delta=1e-7)
        self.assertAlmostEqual(t_ppf(0.975, 129), 1.9785244914792577, delta=1e-6)
        self.assertAlmostEqual(t_ppf(0.995, 179), 2.6035739121804755, delta=1e-6)
        self.assertAlmostEqual(t_ppf(0.995, 19), 2.8609346064649794, delta=1e-6)

    @staticmethod
    def sample(mean, sd, n):
        a = ((n - 1) / n) ** 0.5  # half the values at +a, half at -a: sample sd exactly 1
        return [mean + sd * (a if i % 2 else -a) for i in range(n)]

    def test_one_sided_p_values_and_intervals(self):
        sd, n = 0.1, 180
        vals = self.sample(0.05 - 2.9 * sd / n ** 0.5, sd, n)  # t = -2.9 against the bound 0.05
        self.assertAlmostEqual(A2.p_one_sided(vals, 0.05, "below"), 0.0020996318791005877, delta=1e-6)
        self.assertAlmostEqual(A2.p_one_sided(vals, 0.05, "above"), 1 - 0.0020996318791005877, delta=1e-6)
        d = A2.describe(vals, 0.005)
        self.assertAlmostEqual(d["hi"] - d["mean"], 2.6035739121804755 * sd / n ** 0.5, delta=1e-7)
        self.assertAlmostEqual(d["level"], 0.99)
        self.assertAlmostEqual(A2.lower_975(vals), d["mean"] - 1.9733054338414737 * sd / n ** 0.5, delta=1e-7)
        self.assertEqual(A2.p_one_sided([0.2] * 5, 0.3, "below"), 0.0)
        self.assertEqual(A2.p_one_sided([0.2] * 5, 0.3, "above"), 1.0)
        self.assertEqual(A2.p_one_sided([0.3] * 5, 0.3, "below"), 1.0)  # a mean on the bound never passes
        self.assertIsNone(A2.describe([0.1, float("inf"), 0.2], 0.005))
        huge = self.sample(-1e4, 1e-3, 180)  # |t| far beyond the clamp: the p value stays tiny and well defined
        self.assertLess(A2.p_one_sided(huge, 0.0, "below"), 1e-12)
        self.assertGreater(A2.p_one_sided(huge, 0.0, "above"), 1 - 1e-12)
        self.assertTrue(A2.describe(huge, 0.005)["differs_from_zero"])

    def test_holm(self):
        a = 0.005
        self.assertEqual(A2.holm([0.0002, 0.004, 0.1], a), [True, False, False])   # 0.004 > a/2 stops the procedure
        self.assertEqual(A2.holm([0.0002, 0.0024, 0.004], a), [True, True, True])
        self.assertEqual(A2.holm([0.004, 0.0002, 0.0018], a), [True, True, True])  # the order of the input does not matter
        self.assertEqual(A2.holm([0.0017, 0.0017, 0.0017], a), [False, False, False])  # all above a/3
        self.assertEqual(A2.holm([None, 0.0002, 0.004], a), [False, True, False])  # a missing test stays in the family
        self.assertEqual(A2.holm([None, 0.0002, 0.0024], a), [False, True, True])
        self.assertEqual(A2.holm([None, None, 0.0018], a), [False, False, False])  # above a/3: nothing passes
        self.assertEqual(A2.holm([None, None, 0.0016], a), [False, False, True])   # below a/3 = 0.00167

    def test_labels(self):
        self.assertEqual(A2.label("H4", True, False), "supported")
        self.assertEqual(A2.label("H3", False, True), "refuted")
        self.assertEqual(A2.label("H3s", False, False), "undetermined")
        self.assertEqual(A2.label("H2", True, False), "supported")
        self.assertEqual(A2.label("H2", False, True), "refuted")
        self.assertEqual(A2.label("H2", True, True), "refuted (positive but smaller than the margin)")
        self.assertEqual(A2.label("H2", False, False), "undetermined")
        self.assertEqual(A2.label("H2", True, True, flagged=1), "undetermined (diverged or non-finite runs)")
        small = "refuted (positive but smaller than the margin)"
        self.assertEqual(A2.base_label("refuted (positive but smaller than the margin)"), "refuted")
        self.assertEqual(A2.base_label("undetermined (diverged or non-finite runs)"), "undetermined")
        self.assertEqual(A2.h2_overall({200: "supported", 600: "supported", 1500: "supported"}), "supported")
        self.assertEqual(A2.h2_overall({200: small, 600: small, 1500: small}),
                         f"refuted (tau=200: {small}; tau=600: {small}; tau=1500: {small})")
        self.assertEqual(A2.h2_overall({200: "supported", 600: "refuted", 1500: "undetermined"}), "refuted (tau=600: refuted)")
        self.assertEqual(A2.h2_overall({200: "supported", 600: "undetermined", 1500: "supported"}), "undetermined")

    def test_primary_spectrum_is_corrected_and_the_others_are_not(self):
        cfg = {"taus": [200, 600, 1500], "alpha": 0.005, "primary": "S1", "specs": ["S1", "S2"]}
        res = {f"{s}|{tau}": {"hyps": ["H4", "H3", "H2", "H3s"],
                              "main": {h: {"p_support": 0.004, "p_refute": 0.9, "flagged_runs": 0}
                                       for h in ("H4", "H3", "H2", "H3s")}}
               for s in ("S1", "S2") for tau in cfg["taus"]}  # 0.004 is between alpha/3 and alpha
        A2.judge(res, cfg, "main")
        for tau in cfg["taus"]:
            s1, s2 = res[f"S1|{tau}"]["main"], res[f"S2|{tau}"]["main"]
            self.assertEqual([s1[h]["label"] for h in ("H4", "H3", "H2")], ["undetermined"] * 3)
            self.assertEqual(s1["H3s"]["label"], "supported")  # the secondary speed is never corrected
            self.assertEqual([s2[h]["label"] for h in ("H4", "H3", "H2", "H3s")], ["supported"] * 4)
            self.assertFalse(s1["H4"]["interpreted"])
            self.assertTrue(s2["H4"]["interpreted"])  # gated by the uncorrected H3 of the secondary spectrum


def fake_tree(base, cfg, spoil=None, d_cb=None, d_ba=None, rot_effect=0.5, shifts=None, kappa=None):
    """Result files for every run of the design. Without rotation B equals A on average (d_ba overrides it) and C is
    0.3 better than B (d_cb overrides it); with rotation B is `rot_effect` worse than A at both speeds. Neighbouring
    multipliers are 0.3 worse; shifts {(stage, key, arm, k): x} moves one multiplier. The basis of A is worse than
    that of B at the primary speed and better at the secondary speed. spoil(folder, spec, seed, record) may change the
    record of a job before it is written ('drop' leaves it out, 'cut' writes half of its line)."""
    rng = random.Random(12345)
    env_session = {"git": {"commit": "0" * 40, "dirty": False}, "python": "3.10.12 (main)", "torch": "2.14.1+cpu",
                   "numpy": "2.2.6"}
    lines = {name: [] for name in D.folders(cfg)}
    folder_of = {}
    for stage, (_, prefix) in D.ROT_STAGES.items():
        for name, (spec, _, taus) in D.rot_groups(cfg, stage).items():
            for tau in taus:
                folder_of[(stage, spec, tau)] = f"{prefix}_{name}"
    kappa = kappa or {"static": {"A": 1.6, "B": 1.6}, "rot": {"A": 3.2, "B": 3.1}, "rot2": {"A": 2.5, "B": 3.1}}
    shifts = shifts or {}

    def branch(stage, arm, tau, k, m, omega, digest, label=None, series=None):
        kap = kappa[stage].get(arm, 1.6) + rng.gauss(0.0, 0.01)
        return {"label": label or arm, "arm": arm, "tau": tau, "lr_mult": D.value(k), "omega": omega, "diverged": False,
                "series": series or [{"call": 3000, "excess": 1e-6, "log10_kappa": kap}], "final_excess": 1e-6,
                "digest": digest, "M": {str(tau): m}}

    for spec in cfg["specs"]:
        for seed in D.seeds(cfg):
            level = {tau: rng.gauss(0.0, 0.1) for tau in cfg["taus"]}
            series = [{"call": c, "excess": 1.0 / c, "log10_kappa": 2.0} for c in range(50, 3001, 50)]
            prefix = {"label": "A", "arm": "A", "tau": None, "lr_mult": 1.0, "omega": 0.0, "series": series,
                      "final_excess": series[-1]["excess"], "diverged": False, "digest": f"p{seed}", "M_full": 0.0, "M": {}}

            def m(stage, key, tau, arm, k, main, extra=0.0):
                return level[tau] + extra + 0.3 * abs(k - main) + shifts.get((stage, key, arm, k), 0.0) + rng.gauss(0.0, 0.02)

            static, rot = [prefix], {}
            for tau in cfg["taus"]:
                key = f"{spec}|{tau}"
                main = cfg["static_k"][key]
                prefix["M"][str(tau)] = m("static", key, tau, "A", 0, main["A"])
                shift = {"A": 0.0, "B": (d_ba or {}).get(key, 0.0), "B_cal": 0.0, "B_id": 0.4,
                         "C": (d_cb or {}).get(key, -0.3)}
                shift["C"] += shift["B"]
                static.append(branch("static", "A", tau, 0, prefix["M"][str(tau)], 0.0, prefix["digest"], label="A'",
                                     series=[p for p in series if p["call"] > tau]))
                for arm in D.STATIC_ARMS + D.BASIS_ARMS:
                    for k in D.static_ks(cfg, key, arm):
                        if (arm, k) != ("A", 0):
                            static.append(branch("static", arm, tau, k, m("static", key, tau, arm, k, main[arm], shift[arm]),
                                                 0.0, prefix["digest"]))
                for stage in D.ROT_STAGES:
                    r = D.rot_design(cfg, stage).get(key)
                    if r is None:
                        continue
                    recs = [dict(prefix, M={str(tau): prefix["M"][str(tau)]})]
                    for arm in D.ROT_ARMS:
                        for k in D.rot_ks(cfg, stage, key, arm):
                            x = m(stage, key, tau, arm, k, r[arm], shift["B"] + rot_effect if arm == "B" else 0.0)
                            recs.append(branch(stage, arm, tau, k, x, r["omega"], f"r{seed}-{tau}-{stage}"))
                    rot.setdefault(folder_of[(stage, spec, tau)], []).append((tau, recs))
            jobs = [("01_static", "branch", cfg["taus"], static)]
            jobs += [(folder, "rotation", [tau], recs) for folder, items in rot.items() for tau, recs in items]
            for folder, stage, taus, recs in jobs:
                out = {"job": {"stage": stage, "spec": spec, "seed": seed, "sigma": 0.01, "lr": D.lr(cfg, spec),
                               "taus": taus, "branches": [], "n_calls": 3000}, "status": "ok", "result": copy.deepcopy(recs)}
                if spoil:
                    spoil(folder, spec, seed, out)
                if out.get("drop"):
                    continue
                text = json.dumps({k: v for k, v in out.items() if k != "cut"})
                lines[folder].append(text[: len(text) // 2] if out.get("cut") else text)
    for folder, rows in lines.items():
        (Path(base) / folder).mkdir(parents=True)
        (Path(base) / folder / "results.jsonl").write_text("\n".join(rows) + "\n")
        (Path(base) / folder / "env.json").write_text(json.dumps({"n_jobs": len(rows), "sessions": [env_session]}))


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.cfg = copy.deepcopy(CFG)
        self.cfg["seeds"] = [1000, 1019]
        self.tmp = None

    def run_analysis(self, **kw):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        fake_tree(self.tmp.name, self.cfg, **kw)
        return A2.Runs(self.cfg, self.tmp.name)

    @staticmethod
    def labels(a, hyp, variant="main"):
        return {key: c[variant][hyp]["label"] for key, c in a["conditions"].items() if hyp in c["hyps"]}

    def test_clean_data(self):
        R = self.run_analysis()
        self.assertEqual(R.problems, [])
        a = A2.analyse(R)
        self.assertEqual((a["null_pairs"], a["flagged_runs"]), (120, []))
        self.assertEqual(set(self.labels(a, "H3").values()), {"supported"})   # effect 0.5 is above every margin
        self.assertEqual(set(self.labels(a, "H3s").values()), {"supported"})
        self.assertEqual(len(self.labels(a, "H3s")), 5)                         # S2|1500 has no secondary speed
        self.assertEqual(set(self.labels(a, "H4").values()), {"supported"})   # Delta_BA about 0, below every margin
        self.assertEqual(set(self.labels(a, "H2").values()), {"refuted"})     # Delta_CB about -0.3
        self.assertTrue(all(c["main"]["H4"]["interpreted"] for c in a["conditions"].values()))
        self.assertTrue(a["H2_overall_primary"]["main"].startswith("refuted (tau=200: refuted"))
        c = a["conditions"]["S1|200"]
        self.assertAlmostEqual(c["main"]["H3"]["stats"]["mean"], 0.5, delta=0.05)
        self.assertAlmostEqual(c["basis_value"]["stats"]["mean"], 0.4, delta=0.05)
        self.assertEqual(c["manipulation_check"]["rot"]["passes"], False)
        self.assertEqual(c["manipulation_check"]["rot2"]["passes"], True)
        self.assertFalse(any(c["sensitive"].values()))                        # the main multipliers are the best of three
        self.assertEqual(c["per_arm"]["static B"]["best_of_three"], c["per_arm"]["static B"]["main"])
        json.dumps(a)
        text = A2.report(a)
        self.assertIn("## S1 (primary; Holm over the branch points)", text)
        self.assertIn("H2, regression part as a whole (S1): **refuted (tau=200: refuted", text)
        self.assertIn("— fails (omega 0.03)", text)
        self.assertIn("— passes (omega 0.01)", text)

    def test_h2_supported_and_positive_but_small(self):
        a = A2.analyse(self.run_analysis(d_cb={"S1|200": 0.3, "S1|600": 0.03, "S1|1500": 0.3}))
        got = self.labels(a, "H2")
        self.assertEqual(got["S1|600"], "refuted (positive but smaller than the margin)")  # +0.03 > 0 but < 0.232
        self.assertEqual((got["S1|200"], got["S1|1500"]), ("supported", "supported"))
        self.assertEqual(a["H2_overall_primary"]["main"], "refuted (tau=600: refuted (positive but smaller than the margin))")
        a = A2.analyse(self.run_analysis(d_cb={"S1|200": 0.3, "S1|600": 0.3, "S1|1500": 0.3}))
        self.assertEqual(a["H2_overall_primary"]["main"], "supported")

    def test_h4_refuted_and_h3_refuted(self):
        # S1|200: Delta_BA +0.4 is above its margin 0.090; with a rotation effect of 0.05 H3 is refuted at every tau
        # (the effect E = (Delta_BA with rotation) - (Delta_BA without) stays 0.05 because d_ba shifts both)
        a = A2.analyse(self.run_analysis(d_ba={"S1|200": 0.4}, rot_effect=0.05))
        self.assertEqual(self.labels(a, "H4")["S1|200"], "refuted")
        self.assertEqual(self.labels(a, "H3")["S1|200"], "refuted")
        self.assertFalse(a["conditions"]["S1|200"]["main"]["H4"]["interpreted"])
        self.assertIn("not interpreted (H3 not supported)", A2.report(a))

    def test_best_of_three_differs_and_is_marked(self):
        key = "S1|1500"
        k_a = self.cfg["static_k"][key]["A"]
        a = A2.analyse(self.run_analysis(shifts={("static", key, "A", k_a + 1): -0.7}))  # A one step up is 0.4 better
        c = a["conditions"][key]
        self.assertEqual(c["per_arm"]["static A"]["best_of_three"], mult_str(k_a + 1))
        self.assertEqual(c["main"]["H4"]["label"], "supported")
        self.assertEqual(c["best_of_three"]["H4"]["label"], "refuted")  # Delta_BA about +0.4 with A at its best of three
        self.assertTrue(c["sensitive"]["H4"])
        self.assertIn("SENSITIVE to the multipliers", A2.report(a))

    def test_transient_blow_up_is_flagged(self):
        key, k_b = "S1|200", self.cfg["static_k"]["S1|200"]["B"]

        def spoil(folder, spec, seed, out):
            if (folder, spec, seed) == ("01_static", "S1", 1003):
                for r in out["result"]:
                    if (r["label"], r["tau"], r["lr_mult"]) == ("B", 200, D.value(k_b)):
                        r["series"] = [{"call": 250, "excess": 500.0}, {"call": 3000, "excess": 1e-6, "log10_kappa": 1.6}]

        a = A2.analyse(self.run_analysis(spoil=spoil))
        self.assertEqual(a["flagged_runs"], [{"stage": "static", "condition": key, "arm": "B", "multiplier": mult_str(k_b), "runs": 1}])
        for hyp in ("H4", "H2", "H3", "H3s"):  # all of them use B without rotation
            t = a["conditions"][key]["main"][hyp]
            self.assertEqual((t["label"], t["p_support"], t["flagged_runs"]), ("undetermined (diverged or non-finite runs)", None, 1))
        self.assertFalse(a["conditions"][key]["main"]["H4"]["interpreted"])
        self.assertEqual(self.labels(a, "H4")["S1|600"], "supported")  # the other branch points are still judged
        self.assertTrue(a["H2_overall_primary"]["main"].startswith("refuted (tau=600"))

    def test_blow_up_of_the_shared_prefix_flags_the_later_branches(self):
        def spoil(folder, spec, seed, out):
            if spec == "S1" and seed == 1002:
                for p in out["result"][0]["series"]:
                    if p["call"] == 400:
                        p["excess"] = 1e3

        a = A2.analyse(self.run_analysis(spoil=spoil))
        flagged = {(f["stage"], f["condition"], f["arm"], f["multiplier"]) for f in a["flagged_runs"]}
        k_b = {tau: mult_str(self.cfg["static_k"][f"S1|{tau}"]["B"]) for tau in self.cfg["taus"]}
        self.assertNotIn(("static", "S1|200", "B", k_b[200]), flagged)  # branched before call 400
        self.assertIn(("static", "S1|600", "B", k_b[600]), flagged)
        self.assertIn(("static", "S1|200", "A", "x1"), flagged)          # the unbranched run itself
        self.assertTrue(any(f[:3] == ("rot", "S1|1500", "A") for f in flagged))
        self.assertEqual(self.labels(a, "H4")["S1|200"], "supported")
        self.assertTrue(self.labels(a, "H4")["S1|600"].startswith("undetermined"))

    def test_non_finite_m_is_flagged(self):
        def spoil(folder, spec, seed, out):
            if (folder, spec, seed) == ("02_rot_S1_w0.03", "S1", 1001) and out["job"]["taus"] == [600]:
                out["result"][2]["M"]["600"] = float("inf")  # arm A at its main multiplier (records: prefix, A-, A, A+, ...)

        a = A2.analyse(self.run_analysis(spoil=spoil))
        self.assertTrue(self.labels(a, "H3")["S1|600"].startswith("undetermined"))
        self.assertEqual(self.labels(a, "H4")["S1|600"], "supported")
        self.assertFalse(a["conditions"]["S1|600"]["main"]["H4"]["interpreted"])  # H3 is not supported there

    def test_problems_stop_the_analysis(self):
        def null_pair(folder, spec, seed, out):
            if (folder, spec, seed) == ("01_static", "S2", 1010):
                next(r for r in out["result"] if r["label"] == "A'")["M"]["200"] += 1e-12

        def failed(folder, spec, seed, out):
            if (folder, spec, seed) == ("01_static", "S1", 1005):
                out["status"] = "failed"

        def missing(folder, spec, seed, out):
            if (folder, spec, seed) == ("03_rot2_S2_w0.03", "S2", 1019):
                out["drop"] = True

        def other_prefix(folder, spec, seed, out):
            if (folder, spec, seed) == ("02_rot_S2_w0.01", "S2", 1002):
                out["result"][0]["series"][3]["excess"] *= 1.0001

        def other_order(folder, spec, seed, out):
            if (folder, spec, seed) == ("01_static", "S1", 1004):
                out["result"][5]["digest"] = "other"

        def other_speed(folder, spec, seed, out):
            if (folder, spec, seed) == ("02_rot_S1_w0.03", "S1", 1000):
                out["result"][1]["omega"] = 0.1

        def other_lr(folder, spec, seed, out):
            if (folder, spec, seed) == ("01_static", "S2", 1007):
                out["job"]["lr"] *= 2

        def extra_run(folder, spec, seed, out):
            if (folder, spec, seed) == ("01_static", "S1", 1006):
                out["result"].append(dict(out["result"][-1], lr_mult=64.0))

        def duplicate(folder, spec, seed, out):
            if (folder, spec, seed) == ("02_rot_S2_w0.1", "S2", 1001):
                out["job"]["seed"] = 1000

        def cut(folder, spec, seed, out):
            if (folder, spec, seed) == ("03_rot2_S1_w0.01", "S1", 1008):
                out["cut"] = True

        for spoil, word in ((null_pair, "null pair"), (failed, "job status failed"), (missing, "missing runs"),
                            (other_prefix, "differs from the one of R2"), (other_order, "data order differs"),
                            (other_speed, "outside the design"), (other_lr, "settings differ"),
                            (extra_run, "outside the design"), (duplicate, "a second run"), (cut, "not a complete record")):
            problems = self.run_analysis(spoil=spoil).problems
            self.assertTrue(any(word in p for p in problems), (word, problems[:3]))

    def test_rerun_folder_is_read_and_reported(self):
        def failed(folder, spec, seed, out):
            if (folder, spec, seed) == ("02_rot_S2_w0.1", "S2", 1003):
                out["status"] = "failed"

        self.assertTrue(self.run_analysis(spoil=failed).problems)
        bad_tree = self.tmp.name
        good = tempfile.TemporaryDirectory()
        self.addCleanup(good.cleanup)
        fake_tree(good.name, self.cfg)
        Path(good.name, "02_rot_S2_w0.1").rename(Path(bad_tree, "02_rot_S2_w0.1_rerun1"))
        R = A2.Runs(self.cfg, bad_tree)
        self.assertEqual(R.problems, ["02_rot_S2_w0.1_rerun1: a rerun folder without RERUN_REASON.txt"])
        Path(bad_tree, "02_rot_S2_w0.1_rerun1", "RERUN_REASON.txt").write_text("job failed: test\n")
        R = A2.Runs(self.cfg, bad_tree)
        self.assertEqual(R.problems, [])
        self.assertEqual(R.used["02_rot_S2_w0.1"], "02_rot_S2_w0.1_rerun1")
        text = A2.report(A2.analyse(R))
        self.assertIn("RERUN FOLDERS USED (decision D12): 02_rot_S2_w0.1_rerun1: job failed: test", text)
        self.assertIn("not part of the design (not read): none", text)

    def test_mechanism_claim_needs_the_check_in_r1_and_r3(self):
        # the basis of A is better than that of B at both speeds in R3; in R1 the check passed only at S2|1500 (primary)
        # and at every secondary speed
        good = {"static": {"A": 1.6, "B": 1.6}, "rot": {"A": 2.5, "B": 3.1}, "rot2": {"A": 2.5, "B": 3.1}}
        a = A2.analyse(self.run_analysis(kappa=good))
        mech = {k: c["mechanism"] for k, c in a["conditions"].items()}
        self.assertEqual(mech["S2|1500"], {"rot": True})
        self.assertEqual(mech["S1|200"], {"rot": False, "rot2": True})  # the R1 check failed at the primary speed
        self.assertEqual(mech["S2|200"], {"rot": False, "rot2": True})
        self.assertEqual(mech["S2|600"], {"rot": False, "rot2": True})
        a = A2.analyse(self.run_analysis())  # A worse than B at the primary speed in R3
        self.assertEqual(a["conditions"]["S2|1500"]["mechanism"], {"rot": False})
        self.assertIn("'Refresh helps because it tracks the curvature'", A2.report(a))
        a = A2.analyse(self.run_analysis(kappa=good, rot_effect=0.0))  # both checks pass, but H3 is not supported
        self.assertEqual(self.labels(a, "H3s")["S2|600"], "refuted")
        self.assertFalse(any(v for c in a["conditions"].values() for v in c["mechanism"].values()))
        self.assertEqual(A2.check_word(None, "passed", "failed"), "not computable")

    def test_best_of_three_skips_a_multiplier_with_a_flagged_run(self):
        key = "S1|1500"
        k_a = self.cfg["static_k"][key]["A"]

        def spoil(folder, spec, seed, out):
            if (folder, spec, seed) == ("01_static", "S1", 1004):
                for r in out["result"]:
                    if (r["label"], r["tau"], r["lr_mult"]) == ("A", 1500, D.value(k_a + 1)):
                        r["series"] = [{"call": 1600, "excess": 1e3}, {"call": 3000, "excess": 1e-6, "log10_kappa": 1.6}]

        a = A2.analyse(self.run_analysis(shifts={("static", key, "A", k_a + 1): -0.7}, spoil=spoil))
        c = a["conditions"][key]
        self.assertEqual(c["per_arm"]["static A"]["best_of_three"], mult_str(k_a))  # the better but flagged one is skipped
        self.assertFalse(c["sensitive"]["H4"])

    def test_best_of_three_falls_back_to_the_main_multiplier_when_all_three_are_flagged(self):
        key = "S1|1500"
        k_a = self.cfg["static_k"][key]["A"]
        mults = [D.value(k) for k in (k_a - 1, k_a, k_a + 1)]

        def spoil(folder, spec, seed, out):
            if (folder, spec, seed) == ("01_static", "S1", 1004):
                for r in out["result"]:
                    if r["label"] == "A" and r["tau"] == 1500 and r["lr_mult"] in mults:
                        r["series"] = [{"call": 1600, "excess": 1e3}, {"call": 3000, "excess": 1e-6, "log10_kappa": 1.6}]

        a = A2.analyse(self.run_analysis(shifts={("static", key, "A", k_a + 1): -0.7}, spoil=spoil))
        c = a["conditions"][key]
        self.assertEqual(c["per_arm"]["static A"]["best_of_three"], mult_str(k_a))
        self.assertEqual(c["main"]["H4"]["label"], A2.FLAGGED)
        self.assertEqual(c["best_of_three"]["H4"]["label"], A2.FLAGGED)

    def test_cut_off_lines_are_listed_in_the_report(self):
        R = self.run_analysis()
        env_path = Path(self.tmp.name, "01_static", "env.json")
        env = json.loads(env_path.read_text())
        env["sessions"][0]["partial_line_moved_to"] = "/x/01_static/results.jsonl.partial.20261124T000000000000"
        env_path.write_text(json.dumps(env))
        R = A2.Runs(self.cfg, self.tmp.name)
        self.assertEqual(R.problems, [])
        self.assertIn("(the job was run again): 01_static/results.jsonl.partial.20261124T000000000000",
                      A2.report(A2.analyse(R)))
        self.assertIn("(the job was run again): none", A2.report(A2.analyse(self.run_analysis())))

    def test_more_problems_stop_the_analysis(self):
        for field, value in (("sigma", 0.03), ("n_calls", 2000), ("stage", "rotation")):
            def spoil(folder, spec, seed, out, field=field, value=value):
                if (folder, spec, seed) == ("01_static", "S1", 1009):
                    out["job"][field] = value
            self.assertTrue(any("settings differ" in p for p in self.run_analysis(spoil=spoil).problems), field)
        self.run_analysis()
        env = Path(self.tmp.name, "02_rot_S2_w0.01", "env.json")
        env.write_text(json.dumps(dict(json.loads(env.read_text()), n_jobs=99)))
        self.assertTrue(any("of 99 jobs" in p for p in A2.Runs(self.cfg, self.tmp.name).problems))
        env.unlink()
        self.assertTrue(any("no env.json" in p for p in A2.Runs(self.cfg, self.tmp.name).problems))

    def test_folders_outside_the_design_are_listed(self):
        self.run_analysis()
        Path(self.tmp.name, "02_rot_S1_w0.1").mkdir()
        R = A2.Runs(self.cfg, self.tmp.name)
        self.assertEqual((R.problems, R.unread), ([], ["02_rot_S1_w0.1"]))
        self.assertIn("not part of the design (not read): 02_rot_S1_w0.1", A2.report(A2.analyse(R)))

    def test_compressed_results_are_read(self):
        R = self.run_analysis()
        folder = Path(self.tmp.name, "01_static")
        data = (folder / "results.jsonl").read_bytes()
        with gzip.open(folder / "results.jsonl.gz", "wb") as fh:
            fh.write(data)
        (folder / "results.jsonl").unlink()
        R2 = A2.Runs(self.cfg, self.tmp.name)
        self.assertEqual(R2.problems, [])
        self.assertEqual(len(R.t["static"]), len(R2.t["static"]))


def worker(job):  # module level, for the process pool of srf.jobs
    return {"square": job["x"] ** 2}


class Guards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.origin, self.repo = base / "origin.git", base / "repo"
        self.git("init", "-q", "--bare", str(self.origin), cwd=base)
        self.git("clone", "-q", str(self.origin), str(self.repo), cwd=base)
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        self.git("symbolic-ref", "HEAD", "refs/heads/main")
        for path in D.FROZEN:
            p = self.repo / path if path.endswith((".md", ".json")) else self.repo / path / "x.txt"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("v1\n")
        self.commit("c1", push=True)

    def git(self, *args, cwd=None):
        subprocess.run(["git", *args], cwd=cwd or self.repo, check=True, capture_output=True)

    def commit(self, message, push=False):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        if push:
            self.git("push", "-q", "-u", "origin", "main")

    def head(self):
        return D.git(self.repo, "rev-parse", "HEAD").stdout.strip()

    def test_check_pushed(self):
        self.assertEqual(D.check_pushed(self.repo), [])
        (self.repo / "configs" / "regression_r2.json").write_text("v2\n")
        self.assertTrue(any("uncommitted" in p for p in D.check_pushed(self.repo)))
        self.commit("c2")
        self.assertTrue(any("not pushed" in p for p in D.check_pushed(self.repo)))
        self.git("push", "-q")
        self.assertEqual(D.check_pushed(self.repo), [])
        (self.repo / "scripts" / "regression" / "new.py").write_text("x\n")
        self.assertTrue(any("untracked" in p for p in D.check_pushed(self.repo)))

    def test_check_clean(self):
        (self.repo / "notes.md").write_text("n\n")
        self.commit("notes", push=True)
        self.assertEqual(D.check_clean(self.repo), [])
        (self.repo / "notes.md").write_text("changed\n")  # outside the frozen files
        self.assertEqual(D.check_pushed(self.repo), [])
        self.assertTrue(any("notes.md" in p for p in D.check_clean(self.repo)))
        (self.repo / "untracked.txt").write_text("u\n")
        self.assertEqual(len(D.check_clean(self.repo)), 1)  # untracked files are not counted

    def test_check_head_pushed(self):
        self.assertEqual(D.check_head_pushed(self.repo), [])
        (self.repo / "docs").mkdir(exist_ok=True)
        (self.repo / "docs" / "decisions.md").write_text("cause\n")
        self.commit("record the cause")
        self.assertTrue(D.check_head_pushed(self.repo))
        self.git("push", "-q")
        self.assertEqual(D.check_head_pushed(self.repo), [])

    def test_check_runs(self):
        run = [{"commit": self.head(), "dirty": False, "folder": "f"}]
        self.assertEqual(D.check_runs(self.repo, run), [])
        self.assertTrue(D.check_runs(self.repo, [dict(run[0], dirty=True)]))
        (self.repo / "results.txt").write_text("r\n")  # results committed after the runs: allowed
        self.commit("results", push=True)
        self.assertEqual(D.check_runs(self.repo, run), [])
        (self.repo / "src" / "x.txt").write_text("v2\n")  # code changed after the runs
        self.commit("code", push=True)
        self.assertTrue(any("differ from HEAD" in p for p in D.check_runs(self.repo, run)))
        (self.repo / "other.txt").write_text("o\n")
        self.commit("local")  # not pushed
        later = [{"commit": self.head(), "dirty": False, "folder": "f"}]
        self.assertTrue(any("not on origin/main" in p for p in D.check_runs(self.repo, later)))

    def test_rerun_target_and_multiplier_table(self):
        out = Path(self.tmp.name, "out")
        out.mkdir()
        with self.assertRaises(SystemExit):
            run_r2.target(out, "01_static", 1)  # nothing to run again yet
        (out / "01_static").mkdir()
        self.assertEqual(run_r2.target(out, "01_static", 1, "r").name, "01_static_rerun1")
        with self.assertRaises(SystemExit):  # the same rerun folder with another reason
            run_r2.target(out, "01_static", 1, "other")
        with self.assertRaises(SystemExit):  # rerun 3 needs rerun 2
            run_r2.target(out, "01_static", 3, "r")
        run_r2.write_table(out / "m.json", {"a": [1.0]})
        run_r2.write_table(out / "m.json", {"a": [1.0]})
        with self.assertRaises(SystemExit):
            run_r2.write_table(out / "m.json", {"a": [2.0]})

    def test_a_failed_write_keeps_the_old_env_json(self):
        from srf.jobs import write_json
        path = str(Path(self.tmp.name, "env.json"))
        write_json(path, {"a": 1})
        with self.assertRaises(TypeError):
            write_json(path, {"b": object()})
        self.assertEqual(json.loads(Path(path).read_text()), {"a": 1})

    def test_cut_off_line_is_moved_aside(self):
        from srf.jobs import run_jobs
        out = Path(self.tmp.name, "jobs")
        jobs = [{"x": i} for i in range(3)]
        run_jobs(jobs, worker, str(out), str(ROOT), processes=1)
        lines = (out / "results.jsonl").read_bytes().split(b"\n")
        (out / "results.jsonl").write_bytes(lines[0] + b"\n" + lines[1][:10])
        run_jobs(jobs, worker, str(out), str(ROOT), processes=1)
        rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual([r["result"]["square"] for r in rows], [0, 1, 4])
        side = list(out.glob("results.jsonl.partial.*"))
        self.assertEqual([p.read_bytes() for p in side], [lines[1][:10]])
        env = json.loads((out / "env.json").read_text())
        self.assertEqual(env["sessions"][-1]["partial_line_moved_to"], str(side[0]))



class Entrypoints(unittest.TestCase):
    """The command-line entry points stop before running or analysing anything when a check fails."""

    def test_run_r2_does_not_start_when_a_check_fails(self):
        with mock.patch.object(run_r2.subprocess, "call", side_effect=AssertionError("a job was started")):
            with mock.patch.object(D, "check_pushed", return_value=["not pushed"]), mock.patch.object(D, "check_clean", return_value=[]):
                with self.assertRaises(SystemExit):
                    run_r2.main(["static"])
            with mock.patch.object(D, "check_pushed", return_value=[]), mock.patch.object(D, "check_clean", return_value=["dirty"]):
                with self.assertRaises(SystemExit):
                    run_r2.main(["rot2", "S1_w0.01"])
            with self.assertRaises(SystemExit):  # the smoke folder may not be the results folder
                run_r2.main(["static", "--smoke", str(run_r2.OUT / "x")])
            with mock.patch.object(D, "check_pushed", return_value=[]), mock.patch.object(D, "check_clean", return_value=[]), \
                    mock.patch.object(D, "check_head_pushed", return_value=["not pushed"]):
                with self.assertRaises(SystemExit):  # a rerun waits until the record of the cause is pushed
                    run_r2.main(["static", "--rerun", "1", "--reason", "job failed"])
            with self.assertRaises(SystemExit):  # a reason without a rerun is refused, not ignored
                run_r2.main(["static", "--reason", "x"])

    def test_run_r2_builds_the_registered_commands(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        calls = []
        with mock.patch.object(run_r2.subprocess, "call", side_effect=lambda cmd: calls.append(cmd) or 0), \
                mock.patch.object(run_r2, "check_environment", return_value=None):
            with self.assertRaises(SystemExit) as done:
                run_r2.main(["rot2", "S2_w0.03", "--smoke", tmp.name])
            self.assertEqual(done.exception.code, 0)
            cmd = calls[-1]
            self.assertEqual(cmd[cmd.index("--omegas") + 1], "0.03")
            self.assertEqual(Path(cmd[cmd.index("--out") + 1]).name, "03_rot2_S2_w0.03")
            self.assertEqual(cmd[cmd.index("--seeds") + 1: cmd.index("--seeds") + 3], ["0", "0"])
            table = json.loads(Path(tmp.name, "mults_rot2_S2_w0.03.json").read_text())
            self.assertEqual(table["S2|600|B"], [D.value(k) for k in D.rot_ks(CFG, "rot2", "S2|600", "B")])
            with self.assertRaises(SystemExit):  # a rerun needs a reason
                run_r2.main(["static", "--smoke", tmp.name, "--rerun", "1"])
            with self.assertRaises(SystemExit):  # and an earlier folder to run again
                run_r2.main(["static", "--smoke", tmp.name, "--rerun", "1", "--reason", "x"])
            Path(tmp.name, "01_static").mkdir()
            with self.assertRaises(SystemExit):
                run_r2.main(["static", "--smoke", tmp.name, "--rerun", "1", "--reason", "job failed"])
            cmd = calls[-1]
            self.assertEqual(Path(cmd[cmd.index("--out") + 1]).name, "01_static_rerun1")
            self.assertEqual(Path(tmp.name, "01_static_rerun1", "RERUN_REASON.txt").read_text(), "job failed\n")
            self.assertEqual(cmd[cmd.index("--time-budget") + 1], "120")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed here")
    def test_run_r2_stops_in_another_environment(self):
        with self.assertRaises(SystemExit):
            run_r2.check_environment(dict(CFG, environment={"python": "0", "torch": "0", "numpy": "0"}))

    def test_analysis_stops_unless_a_deviation_is_given(self):
        cfg = copy.deepcopy(CFG)
        cfg["seeds"] = [1000, 1019]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        fake_tree(tmp.name, cfg)
        with mock.patch.object(D, "load", return_value=cfg), mock.patch.object(D, "check_runs", return_value=[]), \
                mock.patch.object(D, "check_pushed", return_value=["not pushed"]):
            with self.assertRaises(SystemExit) as stop:
                A2.main(["--dir", tmp.name])
            self.assertEqual(stop.exception.code, 2)
            self.assertFalse(Path(tmp.name, "R2_numbers.md").exists())
            A2.main(["--dir", tmp.name, "--deviation", "test reason"])
        text = Path(tmp.name, "R2_numbers.md").read_text()
        self.assertIn("DEVIATION (rule 8 checks overridden):** test reason", text)
        self.assertIn("not pushed", text)
        self.assertEqual(json.loads(Path(tmp.name, "R2_numbers.json").read_text())["deviation"]["text"], "test reason")
        Path(tmp.name, "01_static", "results.jsonl").write_text("")  # data problems are never overridden
        with mock.patch.object(D, "load", return_value=cfg), mock.patch.object(D, "check_runs", return_value=[]), \
                mock.patch.object(D, "check_pushed", return_value=[]):
            with self.assertRaises(SystemExit):
                A2.main(["--dir", tmp.name, "--deviation", "test reason"])


if __name__ == "__main__":
    unittest.main()
