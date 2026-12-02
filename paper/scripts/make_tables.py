"""Tables of the paper (LaTeX tabular bodies), written from results/regression_r2/R2_numbers.json, the outputs of
exploration X1 (results/explore_mult_2026-11-27) and the numbers added after the results
(results/explore_extra_2026-12-02/extra_numbers.json, written by scripts/explore/extra_r2.py).

Usage (from the repo root): python3 paper/scripts/make_tables.py   -> paper/tables/*.tex
The captions are in paper/sections/*.tex; these files hold only the tabular environments."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "tables"
r2 = json.loads((ROOT / "results" / "regression_r2" / "R2_numbers.json").read_text())["conditions"]
EXTRA = json.loads((ROOT / "results" / "explore_extra_2026-12-02" / "extra_numbers.json").read_text())
SPECS, TAUS = ["S1", "S2"], [200, 600, 1500]
LABEL = {"supported": "Supported", "refuted": "Refuted", "undetermined": "Undetermined",
         "undetermined (diverged or non-finite runs)": "Undetermined$^{\\dagger}$"}


def num(x):
    return f"${x:+.3f}$".replace("-", "-")


def stat(s):
    return f"{num(s['mean'])} [{num(s['lo'])}, {num(s['hi'])}]"


def mult(text):
    return "$\\times" + text.lstrip("x") + "$"


def rows(fn):
    out = []
    for spec in SPECS:
        for i, tau in enumerate(TAUS):
            c = r2[f"{spec}|{tau}"]
            out.append((spec if i == 0 else "") + f" & {tau} & " + " & ".join(fn(c)) + " \\\\")
        if spec != SPECS[-1]:
            out.append("\\midrule")
    return out


def write(name, head, colspec, body):
    text = "\n".join([f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", head + " \\\\", "\\midrule", *body,
                      "\\bottomrule", "\\end{tabular}"]) + "\n"
    (OUT / f"{name}.tex").write_text(text)
    print(name, len(body), "rows")


def design(c):
    m = c["main"]["H4"]["multipliers"]
    om = c["omega"]
    return [f"${c['margin']:.3f}$", mult(m["static A"]), mult(m["static B"]), f"${om['rot']:g}$",
            f"${om['rot2']:g}$" if "rot2" in om else "---"]


def sens(c, h):
    """Mark of decision D11 (added 2026-12-01): the judgment differs when each arm is at the best of its three
    factors, so the preregistration requires it to be reported as sensitive to the choice of the factor."""
    return "$^{s}$" if c.get("sensitive", {}).get(h) else ""


def sens_h4(c):
    """As sens(), and also when H4 keeps its label but is no longer interpreted at the best of three (added
    2026-12-02 after review 4: in S2 at tau = 1500, H3 becomes undetermined there)."""
    lost = c["main"]["H4"].get("interpreted", True) and not c["best_of_three"]["H4"].get("interpreted", True)
    return "$^{s}$" if (c.get("sensitive", {}).get("H4") or lost) else ""


def verdicts(c):
    m, mc, mech = c["main"], c["manipulation_check"], c["mechanism"]
    yes = lambda b: "Pass" if b else "Fail"  # noqa: E731
    h4 = LABEL[m["H4"]["label"]] + sens_h4(c) + ("" if m["H4"]["interpreted"] else " (not interpreted)")
    tracks = ", ".join(n for k, n in (("rot", "primary"), ("rot2", "secondary")) if mech.get(k)) or "none"
    return [LABEL[m["H3"]["label"]] + sens(c, "H3"), h4, LABEL[m["H3s"]["label"]] + sens(c, "H3s") if "H3s" in m else "---",
            yes(mc["rot"]["passes"]), yes(mc["rot2"]["passes"]) if "rot2" in mc else "---", tracks]


def multipliers(c):
    m = c["main"]
    out = [mult(m["H4"]["multipliers"]["static A"]), mult(m["H4"]["multipliers"]["static B"]),
           mult(m["H3"]["multipliers"]["rot A"]), mult(m["H3"]["multipliers"]["rot B"])]
    if "H3s" in m:
        out += [mult(m["H3s"]["multipliers"]["rot2 A"]), mult(m["H3s"]["multipliers"]["rot2 B"])]
    else:
        out += ["---", "---"]
    return out


def extra(c):
    key = next(k for k, v in r2.items() if v is c)
    return EXTRA["r2"][key]


def numbers(c):
    """Delta_BA under rotation itself (column 2) was added after the results (review 4); it enters no judgment."""
    m = c["main"]
    return [stat(m["H4"]["stats"]), stat(extra(c)["stages"]["rot"]["d_ba"]), stat(m["H3"]["stats"]),
            stat(m["H3s"]["stats"]) if "H3s" in m else "---"]


def kappa(c):
    """log10 kappa at the last call, mean over seeds, arms A and B (added after the results; exploratory)."""
    st_ = extra(c)["stages"]
    out = []
    for s_ in ("static", "rot", "rot2"):
        if s_ in st_:
            out += [f"${st_[s_]['log10_kappa_last'][a]:.2f}$" for a in ("A", "B")]
        else:
            out += ["---", "---"]
    return out


def basis(c):
    """Value of the basis and reset effect measured again on the confirmatory seeds, and the tolerance that the
    registered rule gives from them (the preregistration asks for these; added to the report after review 4)."""
    rec = c["basis_value"]["margin_if_recomputed"]
    return [f"${c['margin']:.3f}$", stat(c["basis_value"]["stats"]), stat(c["reset_effect"]["stats"]),
            f"${rec:.3f}$" if rec is not None else "---"]


def speeds():
    """Appendix A: rotation effect, fit of each basis and manipulation check at each speed of the pilot (30 seeds);
    one row per speed (review 4 asked for the speeds that the pilot tried)."""
    body = []
    reg_name = {"rot": "primary", "rot2": "secondary"}
    for spec in SPECS:
        for i, tau in enumerate(TAUS):
            key = f"{spec}|{tau}"
            rows_ = EXTRA["pilot_speeds"][key]
            for j, r in enumerate(rows_):
                e = r["effect"]
                lead = (spec if (i == 0 and j == 0) else "") + " & " + (f"{tau} & ${r2[key]['margin']:.3f}$" if j == 0 else " & ")
                body.append(lead + f" & ${r['omega']:g}$ & {', '.join(reg_name[x] for x in r['registered_as'])} & "
                            f"{stat(e)} & ${r['log10_kappa_A']:.2f}$ & ${r['log10_kappa_B']:.2f}$ & "
                            f"{num(r['d']['mean'])} & {'Pass' if r['check_passes'] else 'Fail'} \\\\")
            if not (spec == SPECS[-1] and tau == TAUS[-1]):
                body.append("\\midrule" if tau == TAUS[-1] else "\\cmidrule(l){2-10}")
    head = ("Task & $\\tau$ & $\\delta$ & $\\omega$ & Registered & $E$ (95\\% interval) & $\\log_{10}\\kappa_A$ & "
            "$\\log_{10}\\kappa_B$ & $d$ & Check")
    write("tabA2_speeds", head, "lllrlcrrrl", body)


def rng(vals, fmt):
    lo, hi = fmt.format(min(vals)), fmt.format(max(vals))
    return lo if lo == hi else f"{lo}--{hi}"


def extra_macros():
    """Macros for the numbers added after the results (review 4); each text claim built on them is asserted here."""
    E = EXTRA["r2"]
    out = []
    n_above = 0
    for spec in SPECS:
        for tau in TAUS:
            key, tag = f"{spec}|{tau}", SPEC_TAG[spec] + TAU_TAG[tau]
            d = E[key]["stages"]["rot"]["d_ba"]
            out.append(f"\\newcommand{{\\DbaRotCI{tag}}}{{\\ensuremath{{{d['mean']:+.3f}\\ [{d['lo']:+.3f}, {d['hi']:+.3f}]}}}}")
            above = d["lo"] > r2[key]["margin"]
            n_above += above
            assert above or key == "S2|1500", key  # section 4.1 names S2 at tau = 1500 as the exception
            if "H3s" in r2[key]["main"]:  # section 5.4: E2 smaller than E in every pair
                assert r2[key]["main"]["H3s"]["stats"]["mean"] < r2[key]["main"]["H3"]["stats"]["mean"], key
    out.append(f"\\newcommand{{\\NDbaRotAbove}}{{{n_above}}}")
    fixed = [E[k]["stages"]["static"]["log10_kappa_last"][a] for k in E for a in ("A", "B")]
    out += [f"\\newcommand{{\\KapFix}}{{{rng(fixed, '{:.1f}')}}}"]  # text mode: the range uses an en dash
    def kap(keys, stage, arm):
        return rng([E[k]["stages"][stage]["log10_kappa_last"][arm] for k in keys], "{:.2f}")
    s1 = [f"S1|{t}" for t in TAUS]
    s2 = ["S2|200", "S2|600"]
    for name, keys, stage in (("KapRotSI", s1, "rot"), ("KapRotSII", s2, "rot"), ("KapRottSI", s1, "rot2")):
        for arm in ("A", "B"):
            out.append(f"\\newcommand{{\\{name}{arm}}}{{{kap(keys, stage, arm)}}}")
    for k in s1:  # section 5.4: at the primary speed in S1, mean d > 0 only at the first recorded call
        p = E[k]["stages"]["rot"]["d_path"]
        assert p["first"] > 0 and p["max_after_first"] < 0, k
    shares = [E[k]["stages"]["static"]["area_share_mean"][a]["250"] for k in E for a in ("A", "B")]
    out.append(f"\\newcommand{{\\ShareMin}}{{{100 * min(shares):.0f}\\%}}")
    out.append(f"\\newcommand{{\\ShareMax}}{{{100 * max(shares):.0f}\\%}}")
    for tau, tag in ((200, "a"), (1500, "c")):
        f_ = EXTRA["factors"][str(tau)]
        out.append(f"\\newcommand{{\\MultMin{tag}}}{{\\ensuremath{{\\times {f_['min']:.2g}}}}}")
        out.append(f"\\newcommand{{\\MultMax{tag}}}{{\\ensuremath{{\\times {f_['max']:.2g}}}}}")
    ov = EXTRA["x1_overlap"]
    ext = {n: (r["best_ext"]["same_multipliers"], r["best_ext"]["judgments"]) for n, r in ov.items()}
    cross = {n: r["cross"]["same_multipliers"] for n, r in ov.items()}
    assert len(set(ext.values())) == 1 and len(set(cross.values())) == 1, (ext, cross)
    (same_ext, n_j), = set(ext.values())
    assert same_ext == n_j
    out += [f"\\newcommand{{\\NXoneJudg}}{{{n_j}}}", f"\\newcommand{{\\NXoneCrossSame}}{{{cross['X1a']}}}"]
    pil = {r["omega"]: r for r in EXTRA["pilot_speeds"]["S2|1500"]}
    w = next(r["omega"] for r in EXTRA["pilot_speeds"]["S2|1500"] if "rot" in r["registered_as"])
    e = pil[w]["effect"]
    for key, rows_ in EXTRA["pilot_speeds"].items():  # section 4.1: only S2 at tau = 1500 has E clearly below the pilot
        p_ = next(r for r in rows_ if "rot" in r["registered_as"])["effect"]
        below = r2[key]["main"]["H3"]["stats"]["mean"] < p_["lo"]
        assert below == (key == "S2|1500"), key
    out.append(f"\\newcommand{{\\PilotECISIIc}}{{\\ensuremath{{{e['mean']:+.3f}\\ [{e['lo']:+.3f}, {e['hi']:+.3f}]}}}}")
    n_speeds = set()
    n_fail_primary = 0
    for key, rows_ in EXTRA["pilot_speeds"].items():  # section 3.1 and 5.4: the pattern across the pilot speeds
        n_speeds.add(len(rows_))
        prim = next(i for i, r in enumerate(rows_) if "rot" in r["registered_as"])
        eff = [r["effect"]["mean"] for r in rows_[:prim + 1]]
        kA = [r["log10_kappa_A"] for r in rows_]
        assert all(a < b for a, b in zip(eff, eff[1:])), key   # the effect grows with the speed up to the primary
        assert all(a < b for a, b in zip(kA, kA[1:])), key     # the refreshed basis fits worse as the speed grows
        assert max(r["effect"]["mean"] for r in rows_) == rows_[prim]["effect"]["mean"], key
        n_fail_primary += not rows_[prim]["check_passes"]
    assert n_speeds == {5, 6, 7} and n_fail_primary == 5, (n_speeds, n_fail_primary)  # "five to seven speeds"
    rec = r2["S2|200"]["basis_value"]["margin_if_recomputed"]
    assert rec > r2["S2|200"]["main"]["H4"]["stats"]["hi"]  # section 4.2: above the upper limit of Delta_BA
    out.append(f"\\newcommand{{\\deltaRecSIIa}}{{\\ensuremath{{{rec:.3f}}}}}")
    rs = [c["reset_effect"]["stats"] for c in r2.values()]
    out.append(f"\\newcommand{{\\NResetNeg}}{{{sum(x['hi'] < 0 for x in rs)}}}")
    out.append(f"\\newcommand{{\\NResetPos}}{{{sum(x['lo'] > 0 for x in rs)}}}")
    print("extra macros:", len(out))
    return out


def h2(c):
    return [stat(c["main"]["H2"]["stats"]), f"${c['margin']:.3f}$", LABEL[c["main"]["H2"]["label"]] + sens(c, "H2")]


def pct(x):
    """A difference x in M (log10 of an area) as the change of the geometric-mean area, in per cent."""
    return (10 ** x - 1) * 100


def ratio(c):
    """Added after the results (2026-12-01): delta and Delta_BA (H fixed) as area ratios. Changes no judgment."""
    st_ = c["main"]["H4"]["stats"]
    return [f"${c['margin']:.3f}$", f"${pct(c['margin']):+.1f}$\\%", f"${pct(st_['mean']):+.1f}$\\%",
            f"${pct(st_['hi']):+.1f}$\\%"]


X1 = ROOT / "results" / "explore_mult_2026-11-27"
VARIANTS = ["main", "best_of_three", "best_ext", "half1_to_2", "half2_to_1", "cross"]


def x1_macros(m):
    """Counts of exploration X1 quoted in section 5.3 (from X1a_numbers.json, X1b_numbers.json and
    X1b_registered_numbers.json)."""
    xa = json.loads((X1 / "X1a_numbers.json").read_text())
    xb = json.loads((X1 / "X1b_numbers.json").read_text())
    xbr = json.loads((X1 / "X1b_registered_numbers.json").read_text())["conditions"]
    n_arms = n_end = 0
    for c in xa["conditions"].values():  # the best of the three registered factors, on the confirmatory seeds
        for s_ in c["arms"].values():
            n_arms += 1
            k0, means = s_["k0"], {int(k): v for k, v in s_["means"].items()}
            three = {k: means[k] for k in (k0 - 1, k0, k0 + 1) if k in means}
            n_end += min(three, key=lambda k: (three[k], k)) != k0
    status = {name: [s_["status"] for c in d["conditions"].values() for s_ in c["arms"].values()]
              for name, d in (("A", xa), ("B", xb))}
    lab = lambda c, h: c[h]["label"] + ("" if c[h].get("interpreted", True) else " (not interpreted)")  # noqa: E731
    alt = [(d, v) for name, d in (("X1a", xa), ("X1b", xb)) for v in VARIANTS if not (name == "X1a" and v == "main")]
    s1_kept = all(lab(d["conditions"][f"S1|{tau}"][v], h) == "supported"
                  for d, v in alt for tau in TAUS for h in ("H3", "H4"))
    same = sum(lab(r2[k]["main"], h) == lab(xbr[k]["main"], h) for k in r2 for h in ("H3", "H4", "H3s") if h in r2[k]["main"])
    total = sum(1 for k in r2 for h in ("H3", "H4", "H3s") if h in r2[k]["main"])
    assert s1_kept, "S1 H3/H4 changed in some X1 analysis: the text of section 5.3 must change"
    # appendix D: the 17 judgments under the 11 alternative analyses
    short = {"supported": "S", "refuted": "R", "undetermined": "U"}
    def code(c, h):
        x = c[h]
        return short[x["label"].split(" ")[0]] + ("$^{*}$" if not x.get("interpreted", True) else "")
    rows_ = []
    hname = {"H3": "H3, primary", "H4": "H4", "H3s": "H3, secondary"}
    for spec in SPECS:
        for tau in TAUS:
            k = f"{spec}|{tau}"
            for h in ("H3", "H4", "H3s"):
                if h not in r2[k]["main"]:
                    continue
                reg = code(r2[k]["main"], h)
                alts = [code(d["conditions"][k][v], h) for d, v in alt]
                counts = ", ".join(f"{c_}\\,$\\times${alts.count(c_)}" for c_ in sorted(set(alts)))
                rows_.append(f"{spec} & {tau} & {hname[h]} & {reg} & {counts} \\\\")
    text = "\n".join(["\\begin{tabular}{lllll}", "\\toprule",
                      "Task & $\\tau$ & Hypothesis & Registered & Judgments in the alternative analyses \\\\",
                      "\\midrule", *rows_, "\\bottomrule", "\\end{tabular}"]) + "\n"
    (OUT / "tabD1_x1.tex").write_text(text)
    jobs = {}
    for name, sub in (("A", ["a_ext"]), ("B", ["b_design", "b_ext"])):
        jobs[name] = sum(json.loads(e.read_text())["n_jobs"] for d in sub for e in (X1 / d).rglob("env.json"))
    print("X1 jobs", jobs)
    out = [f"\\newcommand{{\\NArmsNeigh}}{{{n_arms}}}", f"\\newcommand{{\\NArmsEnd}}{{{n_end}}}",
           f"\\newcommand{{\\NInsideA}}{{{status['A'].count('inside')}}}",
           f"\\newcommand{{\\NCappedA}}{{{status['A'].count('capped')}}}",
           f"\\newcommand{{\\NInsideB}}{{{status['B'].count('inside')}}}",
           f"\\newcommand{{\\NCappedB}}{{{status['B'].count('capped')}}}",
           f"\\newcommand{{\\NAltAnalyses}}{{{len(alt)}}}",
           f"\\newcommand{{\\NSameLabels}}{{{same}}}", f"\\newcommand{{\\NAllLabels}}{{{total}}}",
           f"\\newcommand{{\\NJobsXoneA}}{{{jobs['A']:,}}}", f"\\newcommand{{\\NJobsXoneB}}{{{jobs['B']:,}}}"]
    for spec in SPECS:
        for tau in TAUS:
            tag = SPEC_TAG[spec] + TAU_TAG[tau]
            out.append(f"\\newcommand{{\\MoneNewM{tag}}}{{\\ensuremath{{{m(xbr[f'{spec}|{tau}']['at_multiplier_1']['d_ba']['stats']['mean'])}}}}}")
    print("X1:", n_arms, "arms,", n_end, "at an end; statuses", {k: {x: v.count(x) for x in set(v)} for k, v in status.items()},
          "; alternatives", len(alt), "; same labels on new seeds", same, "of", total)
    return out


def seeds_above_delta():
    """Number of seeds whose Delta_BA (H fixed, registered factors) exceeds delta, per pair (run records of R2)."""
    import gzip
    folder = ROOT / "results" / "regression_r2" / "01_static"
    plain, packed = folder / "results.jsonl", folder / "results.jsonl.gz"
    fh = open(plain) if plain.exists() else gzip.open(packed, "rt")
    want = {(spec, tau): (float(r2[f"{spec}|{tau}"]["main"]["H4"]["multipliers"]["static A"].lstrip("x")),
                          float(r2[f"{spec}|{tau}"]["main"]["H4"]["multipliers"]["static B"].lstrip("x")))
            for spec in SPECS for tau in TAUS}
    above = {k: 0 for k in want}
    seen = {k: 0 for k in want}
    with fh:
        for line in fh:
            r = json.loads(line)
            spec = r["job"]["spec"]
            for tau in TAUS:
                ma, mb = want[(spec, tau)]
                ms = {}
                for b in r["result"][1:]:
                    if b["tau"] != tau:
                        continue
                    for arm, mult in (("A", ma), ("B", mb)):
                        if b["label"] == arm and abs(b["lr_mult"] / mult - 1) < 1e-3:
                            ms[arm] = b["M"][str(tau)]
                assert set(ms) == {"A", "B"}, (spec, tau, r["job"]["seed"])
                seen[(spec, tau)] += 1
                above[(spec, tau)] += (ms["B"] - ms["A"]) > r2[f"{spec}|{tau}"]["margin"]
    assert all(v == r2["S1|200"]["main"]["H4"]["stats"]["n"] for v in seen.values()), seen
    print("seeds with Delta_BA > delta:", above)
    return above


SPEC_TAG = {"S1": "SI", "S2": "SII"}
TAU_TAG = {200: "a", 600: "b", 1500: "c"}


def macros():
    """paper/tables/numbers.tex: one LaTeX macro per number quoted in the text (no number is typed by hand).

    Names: <quantity><M|CI><SI|SII><a|b|c> for tau = 200, 600, 1500, e.g. \\DbaMSIb (mean of Delta_BA in S1 at
    tau = 600) and \\DbaCISIb (mean [lower, upper] of its two-sided 99% interval)."""
    def m(x):
        return f"{x:+.3f}"
    lines = ["% Written by paper/scripts/make_tables.py from results/regression_r2/R2_numbers.json. Do not edit."]
    root = json.loads((ROOT / "results" / "regression_r2" / "R2_numbers.json").read_text())
    lines.append(f"\\newcommand{{\\NSeeds}}{{{root['n_seeds']}}}")
    lines.append(f"\\newcommand{{\\NNullPairs}}{{{root['null_pairs']:,}}}")
    n_jobs = sum(json.loads((ROOT / "results" / "regression_r2" / f / "env.json").read_text())["n_jobs"]
                 for f in root["folders"].values())
    lines.append(f"\\newcommand{{\\NJobs}}{{{n_jobs:,}}}")
    flagged = sum(c["main"][h]["flagged_runs"] for c in r2.values() for h in ("H3", "H4", "H3s") if h in c["main"])
    lines.append(f"\\newcommand{{\\NFlaggedMain}}{{{flagged}}}")
    import gzip as _gz
    secs = 0.0
    n_branches = 0
    for f in root["folders"].values():
        d = ROOT / "results" / "regression_r2" / f
        fh = open(d / "results.jsonl") if (d / "results.jsonl").exists() else _gz.open(d / "results.jsonl.gz", "rt")
        with fh:
            for line in fh:
                row = json.loads(line)
                secs += row["wall_seconds"]
                n_branches += len(row["job"]["branches"])
    lines.append(f"\\newcommand{{\\CoreHoursRtwo}}{{{secs / 3600:.1f}}}")
    lines.append(f"\\newcommand{{\\NBranches}}{{{n_branches:,}}}")
    print("R2 core hours", round(secs / 3600, 2))
    for spec in SPECS:
        for tau in TAUS:
            c = r2[f"{spec}|{tau}"]
            tag = SPEC_TAG[spec] + TAU_TAG[tau]
            lines.append(f"\\newcommand{{\\delta{tag}}}{{\\ensuremath{{{c['margin']:.3f}}}}}")
            items = {"Dba": c["main"]["H4"]["stats"], "E": c["main"]["H3"]["stats"],
                     "Dst": c["manipulation_check"]["static"]["stats"], "Drot": c["manipulation_check"]["rot"]["stats"]}
            if "H3s" in c["main"]:
                items["Ee"] = c["main"]["H3s"]["stats"]
                items["Drott"] = c["manipulation_check"]["rot2"]["stats"]
            for q, st_ in items.items():
                lines.append(f"\\newcommand{{\\{q}M{tag}}}{{\\ensuremath{{{m(st_['mean'])}}}}}")
                lines.append(f"\\newcommand{{\\{q}CI{tag}}}{{\\ensuremath{{{m(st_['mean'])}\\ [{m(st_['lo'])}, {m(st_['hi'])}]}}}}")
    deltas = [pct(c["margin"]) for c in r2.values()]  # section 3.3: delta as an area increase (added 2026-12-01)
    lines.append(f"\\newcommand{{\\DeltaPctMin}}{{\\ensuremath{{{min(deltas):.1f}}}\\%}}")
    lines.append(f"\\newcommand{{\\DeltaPctMax}}{{\\ensuremath{{{max(deltas):.1f}}}\\%}}")
    for spec in SPECS:  # section 5: multiplier 1 and the final excess loss (secondary quantities, not judged)
        for tau in TAUS:
            c = r2[f"{spec}|{tau}"]
            tag = SPEC_TAG[spec] + TAU_TAG[tau]
            fl = c["final_loss_log10"]
            for q, st_ in (("Mone", c["at_multiplier_1"]["d_ba"]["stats"]), ("Fba", fl["d_ba"]), ("Fe", fl["effect"])):
                lines.append(f"\\newcommand{{\\{q}M{tag}}}{{\\ensuremath{{{m(st_['mean'])}}}}}")
                lines.append(f"\\newcommand{{\\{q}CI{tag}}}{{\\ensuremath{{{m(st_['mean'])}\\ [{m(st_['lo'])}, {m(st_['hi'])}]}}}}")
    lines += x1_macros(m)
    lines += extra_macros()
    # section 8: the reset effect (B_cal - B) and the share of seeds whose Delta_BA exceeds delta
    lines.append(f"\\newcommand{{\\NResetNonzero}}{{{sum(c['reset_effect']['stats']['differs_from_zero'] for c in r2.values())}}}")
    for (spec, tau), n_above in seeds_above_delta().items():
        lines.append(f"\\newcommand{{\\NAboveDelta{SPEC_TAG[spec] + TAU_TAG[tau]}}}{{{n_above}}}")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print("numbers", len(lines) - 1, "macros; flagged runs in H3/H4 judgments:", flagged)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    write("tab1_design", "Task & $\\tau$ & $\\delta$ & A & B & $\\omega$ primary & $\\omega$ secondary",
          "llrrrrr", rows(design))
    sl = lambda a, b: f"\\shortstack[l]{{{a}\\\\{b}}}"  # noqa: E731  (two-line header)
    write("tab2_verdicts", " & ".join(["Task", "$\\tau$", sl("H3", "primary speed"), sl("H4", "$H$ fixed"),
                                        sl("H3", "secondary speed"), sl("Check", "primary"), sl("Check", "secondary"),
                                        sl("Tracking", "condition met")]), "llllllll", rows(verdicts))
    write("tabA1_numbers", "Task & $\\tau$ & $\\Delta_{BA}$, $H$ fixed & $\\Delta_{BA}$, primary speed & $E$, primary speed & "
          "$E$, secondary speed", "llcccc", rows(numbers))
    write("tabE1_kappa", "Task & $\\tau$ & A, fixed & B, fixed & A, primary & B, primary & A, secondary & B, secondary",
          "llrrrrrr", rows(kappa))
    write("tabC3_basis", "Task & $\\tau$ & $\\delta$ & $M_{B_\\text{id}} - M_A$ & $M_{B_\\text{cal}} - M_B$ & "
          "$\\delta$ from these seeds", "llrccr", rows(basis))
    speeds()
    write("tabC1_multipliers", "Task & $\\tau$ & A, fixed & B, fixed & A, primary & B, primary & A, secondary & "
          "B, secondary", "llrrrrrr", rows(multipliers))
    macros()
    write("tabB1_h2", "Task & $\\tau$ & $\\Delta_{CB}$ & $\\delta$ & H2", "llcrl", rows(h2))
    write("tabC2_ratio", "Task & $\\tau$ & $\\delta$ & $10^{\\delta} - 1$ & $10^{\\Delta_{BA}} - 1$, mean & "
          "$10^{\\Delta_{BA}} - 1$, upper end", "llrrrr", rows(ratio))
