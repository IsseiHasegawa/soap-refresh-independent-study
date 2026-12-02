#!/usr/bin/env python3
"""Analysis of the second regression pilot (R1). Every number in the R1 report comes from this script.

The rules applied here are written in docs/experiment_plan.md (sections 2.4, 2.5 and 8.3) and were committed
before R1 was run, so that no choice is made after seeing R1's results.

  lr      stage 1: the global learning rate per spectrum.
  mult    stage 2: the best post-branch multiplier per (spectrum, tau, arm), the contrasts, and what to run next.
  basis   stage 3: what the learned basis is worth (B_id minus A) and the equivalence margin derived from it.
  rot     stage 4: rotation. Tuned Delta_BA per speed, the rotation effect, the most effective speed, what to run next.
  report  all four as one markdown file.

Rules
  learning rate   smallest arithmetic mean over seeds of arm A's final excess loss; a learning rate with a
                  non-finite value in any seed cannot be chosen; if the best is at an end of the grid, extend it
                  by two sqrt(2) steps (at most 3 times; if it is still at an end, stop and report).
  multiplier      multipliers are powers of sqrt(2). A multiplier is eligible if M is finite in every seed. The best
                  is the eligible multiplier with the smallest arithmetic mean of M over all seeds (ties: the
                  smaller one). If the best is the lowest or highest multiplier tested, two more factor-2 steps are
                  added on that side. Otherwise its two sqrt(2) neighbours are added once, and the best of all
                  tested multipliers is final. In the rotation stage both arms and all speeds of one (spectrum, tau)
                  share one set of multipliers, so every addition is made for all of them.
  basis value     per (spectrum, tau): M(B_id at its best) - M(A at its best), paired by seed; the margin is half
                  of the lower one-sided 97.5% confidence limit (t distribution; the lower end of the two-sided
                  95% interval). No margin if that limit is <= 0, or if the multipliers of A or B_id are not final
                  (a condition whose multipliers end at an edge gets no margin).
  rotation        effect(omega) = tuned Delta_BA(omega) - tuned Delta_BA(0), paired by seed; the most effective
                  speed has the largest mean effect; if it is the fastest speed tested, faster speeds are added
                  (0.1, then 0.3). If 0.3 is still the most effective, stop there, use it, and report that
                  faster speeds were not tested.
  stages apart    the stage-2 multipliers, the contrasts and the margin use the runs of the branch stage only.
                  The rotation stage uses its own runs only, including its own runs without rotation (omega 0),
                  so results of one stage never change the choices of the other, whatever folders are passed.
"""
import argparse
import gzip
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

BASE_LR = 0.008  # the learning-rate grid is BASE_LR * 2^(k/2)
MARGIN_LEVEL = 0.975  # one-sided confidence level of the lower limit of the basis value (docs/experiment_plan.md, 2.5)
LAST_OMEGA = 0.3  # the fastest rotation speed that may be added (docs/experiment_plan.md, 8.3)


def half_octave(x, base=1.0):
    k = 2 * math.log2(x / base)
    if abs(k - round(k)) > 1e-6:
        raise ValueError(f"{x} is not {base} * 2^(k/2)")
    return round(k)


def value(i, base=1.0):
    return base * 2.0 ** (i / 2)


def t_cdf(x, df):
    """CDF of Student's t by Simpson integration of the density (accurate to about 1e-9 for the uses here)."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    n, h = 4000, abs(x) / 4000
    f = [c * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(n + 1)]
    area = h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))
    return 0.5 + math.copysign(area, x)


def t_ppf(p, df):
    lo, hi = 0.0, 200.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2


def stats(vals):
    """mean, sd, and the two-sided 95% confidence interval of the mean."""
    n, m = len(vals), st.mean(vals)
    sd = st.stdev(vals) if n > 1 else float("nan")
    half = t_ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    return m, sd, m - half, m + half


def fmt(vals):
    if not all(math.isfinite(x) for x in vals):
        return "div"  # at least one run has no finite M
    m, sd, lo, hi = stats(vals)
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] (sd {sd:.3f})"


def open_results(d):
    """results.jsonl, or results.jsonl.gz where a large file is stored compressed (GitHub rejects files over 100 MB)."""
    p = Path(d) / "results.jsonl"
    return open(p) if p.exists() else gzip.open(Path(d) / "results.jsonl.gz", "rt")


class Data:
    def __init__(self, dirs):
        self.fin = defaultdict(dict)    # (spec, lr index) -> seed -> final excess loss of arm A
        self.M = defaultdict(dict)      # (stage, spec, tau, arm, multiplier index, omega) -> seed -> M
        self.kappa = defaultdict(dict)  # same key -> seed -> log10 kappa of the basis at the last call
        self.div = defaultdict(dict)    # same key -> seed -> diverged flag (None in files older than the flag)
        self.null = defaultdict(dict)   # (spec, tau) -> seed -> M(A') - M(A)
        self.lr = defaultdict(set)      # spec -> global learning rates of the branch and rotation jobs
        self.not_ok = 0
        for d in dirs:
            with open_results(d) as f:
                for line in f:
                    self._add(json.loads(line))

    def _put(self, key, seed, rec, m):
        old = self.M[key].get(seed)
        if old is not None and not (old == m or (math.isnan(old) and math.isnan(m))):
            raise ValueError(f"two different values for {key} seed {seed}: {old} and {m}")
        self.M[key][seed] = m
        self.kappa[key][seed] = rec["series"][-1].get("log10_kappa")
        self.div[key][seed] = rec.get("diverged")

    def _add(self, r):
        job = r["job"]
        if r["status"] != "ok":
            self.not_ok += 1
            return
        if job["sigma"] != 0.01:
            raise ValueError("this script expects the standard label noise (sigma = 0.01)")
        res, spec, seed = r["result"], job["spec"], job["seed"]
        prefix = res[0]
        if job["stage"] == "lr_sweep":
            self.fin[(spec, half_octave(job["lr"], BASE_LR))][seed] = prefix["final_excess"]
            return
        self.lr[spec].add(job["lr"])
        stage = job["stage"]  # "branch" or "rotation"
        for tau, m in prefix["M"].items():
            self._put((stage, spec, int(tau), "A", 0, 0.0), seed, prefix, m)
        for e in res[1:]:
            tau, m = e["tau"], e["M"][str(e["tau"])]
            if e["label"] == "A'":
                self.null[(spec, tau)][seed] = m - prefix["M"][str(tau)]
            else:
                self._put((stage, spec, tau, e["arm"], half_octave(e["lr_mult"]), e["omega"]), seed, e, m)

    def conditions(self, stage):
        return sorted({k[1:3] for k in self.M if k[0] == stage})

    def seeds(self, stage, spec, tau, arms, omegas=(0.0,)):
        """Seeds for which every listed arm and speed has at least one run in this stage."""
        sets = []
        for arm in arms:
            for w in omegas:
                s = set()
                for k, v in self.M.items():
                    if k[:4] == (stage, spec, tau, arm) and k[5] == w:
                        s |= set(v)
                sets.append(s)
        return sorted(set.intersection(*sets)) if sets else []

    def curve(self, stage, spec, tau, arm, omega, seeds):
        """multiplier index -> list of M over `seeds`, and the indices that were run for only some of the seeds."""
        full, partial = {}, []
        for k, v in sorted(self.M.items()):
            if k[:4] == (stage, spec, tau, arm) and k[5] == omega:
                if all(s in v for s in seeds):
                    full[k[4]] = [v[s] for s in seeds]
                else:
                    partial.append(k[4])
        return full, partial


def pick(c):
    """The best eligible multiplier index and the means of the eligible ones."""
    means = {i: st.mean(v) for i, v in c.items() if all(math.isfinite(x) for x in v)}
    return (min(means, key=lambda i: (means[i], i)) if means else None), means


def state(c):
    """What the rule says about a multiplier curve: its best index, a status, and the indices to add next."""
    best, means = pick(c)
    tested = sorted(c)
    if best is None:
        return dict(best=None, status="no eligible multiplier", todo=[])
    if best == tested[0]:
        return dict(best=best, status="edge (low)", todo=[tested[0] - 2, tested[0] - 4])
    if best == tested[-1]:
        return dict(best=best, status="edge (high)", todo=[tested[-1] + 2, tested[-1] + 4])
    todo = [i for i in (best - 1, best + 1) if i not in c]
    status = "final" if not todo else "refine"
    if best == max(means):
        status += ", bounded above by divergence"
    return dict(best=best, status=status, todo=todo)


def mult_str(i):
    return "—" if i is None else f"x{value(i):.4g}"


def write_next(path, table):
    if path:
        Path(path).write_text(json.dumps({k: [value(i) for i in sorted(v)] for k, v in sorted(table.items()) if v}, indent=1))


# ------------------------------------------------------------------ stage 1
def cmd_lr(D, out):
    out.append("## Stage 1: global learning rate (arm A, final excess loss)\n")
    choice = {}
    sci = lambda x: f"{x:.3e}" if math.isfinite(x) else "div"
    for spec in sorted({k[0] for k in D.fin}):
        idxs = sorted(i for (s, i) in D.fin if s == spec)
        seeds = sorted(set.intersection(*[set(D.fin[(spec, i)]) for i in idxs]))
        out.append(f"### {spec} ({len(seeds)} seeds)\n\n| learning rate | mean | median | worst seed | non-finite |\n|---|---|---|---|---|")
        score, med = {}, {}
        for i in idxs:
            # a run with a non-finite final loss counts as the worst possible value
            v = [x if math.isfinite(x) else math.inf for x in (D.fin[(spec, i)][s] for s in seeds)]
            bad = sum(not math.isfinite(x) for x in v)
            score[i] = st.mean(v) if bad == 0 else math.inf  # eligible only if finite in every seed
            med[i] = st.median(v)
            out.append(f"| {value(i, BASE_LR):.5g} | {sci(score[i])} | {sci(med[i])} | {sci(max(v))} | {bad} |")
        ok = [i for i in idxs if math.isfinite(score[i])]
        if not ok:
            choice[spec] = dict(lr=None, edge=None)
            out.append("\nNo learning rate is finite in every seed: **no choice**. The rules fixed before R1 do not cover "
                       "this case; stop and report it.\n")
            continue
        best = min(ok, key=lambda i: (score[i], i))
        edge = best in (idxs[0], idxs[-1])
        by_median = min(idxs, key=lambda i: (med[i], i))
        choice[spec] = dict(lr=value(best, BASE_LR), edge=edge)
        out.append(f"\nChosen: **{value(best, BASE_LR):.6g}**" + (" — at the end of the grid: extend it by two sqrt(2) steps on that side and rerun (at most 3 extensions; then stop and report)."
                                                                 if edge else " (interior).")
                   + (f" By the median it would be {value(by_median, BASE_LR):.6g}.\n" if math.isfinite(med[by_median])
                      else " The median is non-finite at every learning rate.\n"))
    return choice


# ------------------------------------------------------------------ stage 2
ARMS2 = ("A", "B", "C", "B_cal", "B_id", "B_rnd")


def picks_static(D):
    """(spec, tau) -> seeds, arm -> state, arm -> curve, arm -> partly run multipliers; branch-stage runs only."""
    table = {}
    for spec, tau in D.conditions("branch"):
        arms = [a for a in ARMS2 if any(k[:4] == ("branch", spec, tau, a) for k in D.M)]
        seeds = D.seeds("branch", spec, tau, arms)
        got = {a: D.curve("branch", spec, tau, a, 0.0, seeds) for a in arms}
        curves = {a: g[0] for a, g in got.items()}
        table[(spec, tau)] = (seeds, {a: state(c) for a, c in curves.items()}, curves, {a: g[1] for a, g in got.items()})
    return table


def contrast(curves, states, x, ref, idx=None, sel=None, ev=None):
    """Per-seed M(x) - M(ref): at each arm's best multiplier, at one fixed index, or selected on seeds `sel`
    (positions) and evaluated on positions `ev`."""
    if idx is not None:
        if idx not in curves[x] or idx not in curves[ref]:
            return None
        ix, ir = idx, idx
    elif sel is not None:
        ix = pick({i: [v[p] for p in sel] for i, v in curves[x].items()})[0]
        ir = pick({i: [v[p] for p in sel] for i, v in curves[ref].items()})[0]
    else:
        ix, ir = states[x]["best"], states[ref]["best"]
    if ix is None or ir is None:
        return None
    pos = range(len(curves[x][ix])) if ev is None else ev
    return [curves[x][ix][p] - curves[ref][ir][p] for p in pos]


def cmd_mult(D, out, next_path=None):
    out.append("## Stage 2: post-branch multipliers and contrasts (no rotation)\n")
    table, todo = picks_static(D), {}
    for (spec, tau), (seeds, states, curves, partial) in table.items():
        n = len(seeds)
        out.append(f"### {spec}, tau = {tau} ({n} seeds, learning rate {sorted(D.lr[spec])})\n")
        if any(partial.values()):
            out.append("Multipliers run for only some of the seeds (not used): "
                       + "; ".join(f"{a}: " + ", ".join(mult_str(i) for i in v) for a, v in partial.items() if v) + "\n")
        idxs = sorted({i for c in curves.values() for i in c})
        out.append("| arm | " + " | ".join(mult_str(i) for i in idxs) + " | best | status | diverged runs |")
        out.append("|---|" + "---|" * (len(idxs) + 3))
        for arm, c in curves.items():
            s, means = states[arm], pick(c)[1]
            cells = [("—" if i not in c else "div" if i not in means else (f"**{means[i]:.3f}**" if i == s["best"] else f"{means[i]:.3f}"))
                     for i in idxs]
            flags = [D.div[("branch", spec, tau, arm, i, 0.0)].get(sd) for i in c for sd in seeds]
            ndiv = "n/a" if any(f is None for f in flags) else f"{sum(flags)}/{len(flags)}"
            out.append(f"| {arm} | " + " | ".join(cells) + f" | {mult_str(s['best'])} | {s['status']} | {ndiv} |")
            if s["todo"]:
                todo[f"{spec}|{tau}|{arm}"] = s["todo"]
        cut = (seeds[0] + seeds[-1] + 1) / 2  # split by seed number: 120-134 and 135-149 for R1
        h1, h2 = [p for p, sd in enumerate(seeds) if sd < cut], [p for p, sd in enumerate(seeds) if sd >= cut]
        out.append(f"\n| contrast | each arm at its best | at x1 | chosen on seeds < {cut:g}, measured on the rest | chosen on seeds >= {cut:g}, measured on the rest |")
        out.append("|---|---|---|---|---|")
        for x, ref, name in (("B", "A", "Delta_BA"), ("C", "B", "Delta_CB")):
            if x in curves and ref in curves:
                cells = [contrast(curves, states, x, ref), contrast(curves, states, x, ref, idx=0),
                         contrast(curves, states, x, ref, sel=h1, ev=h2), contrast(curves, states, x, ref, sel=h2, ev=h1)]
                out.append(f"| {name} | " + " | ".join("—" if v is None else fmt(v) for v in cells) + " |")
        nul = [abs(v) for v in D.null[(spec, tau)].values()]
        out.append(f"\nNull pair (A' minus A): {len(nul)} pairs, largest absolute difference {max(nul) if nul else float('nan'):.3g}.\n")
    out.append("Next multipliers to run: " + (json.dumps({k: [round(value(i), 6) for i in v] for k, v in todo.items()}) if todo else "none (all final).") + "\n")
    write_next(next_path, todo)
    return table


def not_final(states, arms):
    return [f"{a}: {states[a]['status']}" for a in arms if a in states and not states[a]["status"].startswith("final")]


# ------------------------------------------------------------------ stage 3
def cmd_basis(D, out):
    out.append("## Stage 3: what the learned basis is worth, and the margin\n")
    out.append("| spectrum | tau | seeds | B_id − A (mean, 95% CI, sd) | lower limit | margin (half of it) | B_id − B_cal | B_cal − B (reset) | B_rnd − B_id | not final |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    margins = {}
    for (spec, tau), (seeds, states, curves, _) in picks_static(D).items():
        if "B_id" not in curves or "A" not in curves:
            continue
        d = contrast(curves, states, "B_id", "A")
        others = [contrast(curves, states, x, r) if x in curves and r in curves else None
                  for x, r in (("B_id", "B_cal"), ("B_cal", "B"), ("B_rnd", "B_id"))]
        pending = "; ".join(not_final(states, ("A", "B_id"))) or "—"
        if d is None or not all(math.isfinite(x) for x in d):
            margins[f"{spec}|{tau}"] = None
            out.append(f"| {spec} | {tau} | {len(seeds)} | no eligible multiplier | — | none | " + " | ".join("—" if v is None else fmt(v) for v in others) + f" | {pending} |")
            continue
        n = len(d)
        lower = st.mean(d) - t_ppf(MARGIN_LEVEL, n - 1) * st.stdev(d) / math.sqrt(n)
        final = pending == "—"
        margins[f"{spec}|{tau}"] = lower / 2 if lower > 0 and final else None  # no margin unless the multipliers are final
        out.append(f"| {spec} | {tau} | {n} | {fmt(d)} | {lower:+.3f} | " + ((f"{lower / 2:.3f}" if final else f"{lower / 2:.3f} (provisional)") if lower > 0 else "none (limit ≤ 0)") + " | "
                   + " | ".join("—" if v is None else fmt(v) for v in others) + f" | {pending} |")
    out.append(f"\nThe lower limit is the one-sided {MARGIN_LEVEL:.1%} confidence limit of the mean (t distribution). A margin is fixed only when "
               "the multipliers of A and B_id are final; a condition whose multipliers end at an edge gets no margin.\n")
    return margins


# ------------------------------------------------------------------ stage 4
def cmd_rot(D, out, next_path=None, init_path=None, full_path=None):
    out.append("## Stage 4: rotation (arms A and B; rotation-stage runs only)\n")
    if init_path:  # the first set of multipliers, from the final stage-2 choices: m0/2 ... 16*m0 in factor-2 steps
        start = {}
        for (spec, tau), (_, states, _, _) in picks_static(D).items():
            pending = not_final(states, ("A", "B"))
            if pending:
                raise SystemExit(f"{spec} tau={tau}: stage 2 is not final ({'; '.join(pending)}); finish it before the rotation stage")
            i0 = min(states["A"]["best"], states["B"]["best"])
            i0 -= i0 % 2
            for arm in ("A", "B"):
                start[f"{spec}|{tau}|{arm}"] = list(range(i0 - 2, i0 + 9, 2))
        write_next(init_path, start)
        out.append(f"Start multipliers written to {init_path}.\n")
        return {}
    todo, full, result = {}, {}, {}
    for spec, tau in D.conditions("rotation"):
        omegas = sorted({k[5] for k in D.M if k[:3] == ("rotation", spec, tau) and k[3] in ("A", "B")})
        seeds = D.seeds("rotation", spec, tau, ("A", "B"), omegas)
        curves = {(a, w): D.curve("rotation", spec, tau, a, w, seeds)[0] for a in ("A", "B") for w in omegas}
        common = set.intersection(*[set(c) for c in curves.values()])
        uneven = sorted(set.union(*[set(c) for c in curves.values()]) - common)
        curves = {k: {i: v for i, v in c.items() if i in common} for k, c in curves.items()}
        states = {k: state(c) for k, c in curves.items()}
        edges = sorted({i for s in states.values() if s["status"].startswith("edge") for i in s["todo"]})
        add = edges or sorted({i for s in states.values() for i in s["todo"]})  # widen first; refine only when no edge is left
        if add:
            todo[f"{spec}|{tau}|A"] = todo[f"{spec}|{tau}|B"] = add
        full[f"{spec}|{tau}|A"] = full[f"{spec}|{tau}|B"] = sorted(common)
        out.append(f"### {spec}, tau = {tau} ({len(seeds)} seeds, multipliers " + ", ".join(mult_str(i) for i in sorted(common)) + ")\n")
        if uneven:
            out.append("Multipliers not run for every arm, speed and seed (not used): " + ", ".join(mult_str(i) for i in uneven) + "\n")
        out.append("| omega | best A | best B | status A / B | tuned Delta_BA | effect = Delta_BA(omega) − Delta_BA(0) | log10 kappa A / B |")
        out.append("|---|---|---|---|---|---|---|")
        delta, effect = {}, {}
        for w in omegas:
            a, b = states[("A", w)], states[("B", w)]
            if a["best"] is None or b["best"] is None:
                out.append(f"| {w:g} | — | — | {a['status']} / {b['status']} | — | — | — |")
                continue
            delta[w] = [curves[("B", w)][b["best"]][p] - curves[("A", w)][a["best"]][p] for p in range(len(seeds))]
            if 0.0 in delta and w > 0:
                effect[w] = [delta[w][p] - delta[0.0][p] for p in range(len(seeds))]
            kap = [st.mean(D.kappa[("rotation", spec, tau, arm, s["best"], w)][sd] for sd in seeds) for arm, s in (("A", a), ("B", b))]
            out.append(f"| {w:g} | {mult_str(a['best'])} | {mult_str(b['best'])} | {a['status']} / {b['status']} | {fmt(delta[w])} | "
                       + (fmt(effect[w]) if w in effect else "—") + f" | {kap[0]:.2f} / {kap[1]:.2f} |")
        star = max(effect, key=lambda w: st.mean(effect[w])) if effect else None
        fastest = star is not None and star == max(omegas)
        result[f"{spec}|{tau}"] = dict(omega=star, fastest_tested=fastest, effect=(stats(effect[star])[:1] + stats(effect[star])[2:]) if star else None)
        out.append(f"\nMost effective speed: {star if star is None else format(star, 'g')}"
                   + ((" — the fastest speed allowed: stop here, use it, and report that faster speeds were not tested." if star >= LAST_OMEGA * (1 - 1e-9)
                      else " — the fastest speed tested: add the next faster speed (0.1, then 0.3) with all multipliers of this set (--full) and rerun.")
                     if fastest else "") + "\n")
        out.append("Delta_BA with the same multiplier in both arms:\n\n| multiplier | " + " | ".join(f"omega {w:g}" for w in omegas) + " |\n|---|" + "---|" * len(omegas))
        for i in sorted(common):
            cells = []
            for w in omegas:
                v = [curves[("B", w)][i][p] - curves[("A", w)][i][p] for p in range(len(seeds))]
                cells.append(f"{st.mean(v):+.3f}" if all(math.isfinite(x) for x in v) else "div")
            out.append(f"| {mult_str(i)} | " + " | ".join(cells) + " |")
        out.append("")
    out.append("Next multipliers to run (both arms, all speeds): " + (json.dumps({k: [round(value(i), 6) for i in v] for k, v in todo.items()}) if todo else "none (all final).") + "\n")
    write_next(next_path, todo)
    write_next(full_path, full)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["lr", "mult", "basis", "rot", "report"])
    ap.add_argument("--dir", nargs="+", required=True, help="result folders (each with results.jsonl)")
    ap.add_argument("--next", default=None, help="write the multipliers to run next to this JSON file (mult, rot)")
    ap.add_argument("--init", default=None, help="rot: write the first multiplier set, derived from the stage-2 folders")
    ap.add_argument("--full", default=None, help="rot: write the whole current multiplier set (for runs at an added speed)")
    ap.add_argument("--out", default=None, help="markdown file to write (default: print)")
    a = ap.parse_args()
    D, out, choices = Data(a.dir), [], {}
    if D.not_ok:
        out.append(f"**{D.not_ok} jobs did not finish with status ok.**\n")
    if a.command in ("lr", "report") and D.fin:
        choices["learning_rate"] = cmd_lr(D, out)
    if a.command in ("mult", "report") and any(k[0] == "branch" for k in D.M):
        table = cmd_mult(D, out, a.next if a.command == "mult" else None)
        choices["multipliers"] = {f"{s}|{t}|{arm}": (None if stt["best"] is None else value(stt["best"]))
                                  for (s, t), (_, states, _, _) in table.items() for arm, stt in states.items()}
    if a.command in ("basis", "report") and any(k[0] == "branch" and k[3] == "B_id" for k in D.M):
        choices["margin"] = cmd_basis(D, out)
    if a.command in ("rot", "report") and (a.init or any(k[0] == "rotation" for k in D.M)):
        choices["rotation"] = cmd_rot(D, out, a.next if a.command == "rot" else None, a.init, a.full)
    text = "\n".join(out) + "\n"
    if a.out:
        Path(a.out).write_text(text)
        Path(a.out).with_suffix(".choices.json").write_text(json.dumps(choices, indent=1))
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
