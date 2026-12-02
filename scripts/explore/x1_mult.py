#!/usr/bin/env python3
"""Exploration X1 (decided by Hasegawa on 2026-11-27; design in docs/decisions.md, recorded before any run):
is the best learning-rate multiplier of the R2/R3 arms inside the tried range, and do the comparisons change when
each arm is at its best?

Exploratory (rule 9): nothing here changes a registered judgement of R2/R3, and nothing here is claimed until it is
confirmed on new seeds.

Datasets:
  a  seeds 1000-1179: the runs of R2/R3 (results/regression_r2, read only) plus new runs at added multipliers
  b  seeds 200-379:   the whole registered design of R2/R3 run again on new seeds, plus added multipliers
Rule for adding multipliers (both datasets, every arm run with neighbours in R2/R3): the tried range of an arm is the
run of consecutive multipliers (steps of sqrt 2) that contains its main multiplier, among the multipliers the
dataset ran under this rule (its design and its own rounds). The best is the multiplier with the smallest mean M over
the seeds; a multiplier with a flagged run (decision D9) or a non-finite M is never the best; ties go to the smaller
multiplier. When the best is the smallest or largest multiplier of the range, two more multipliers in steps of
sqrt 2 are added on that side; at most three rounds per arm. When the multiplier beyond the best on that side was
tried but has a flagged run, the arm is "capped by divergence" and is not extended.
Cross round (after the own rounds of both datasets): the multipliers that one dataset chose are run on the other, so
that each dataset's choice can be measured on the other's seeds. Cross runs never enter a dataset's own choice.

Commands (from the repo root; run commands are resumable and stop after --time-budget seconds):
  x1_mult.py status a|b         commands and finished jobs
  x1_mult.py run a|b            run the next unfinished command
  x1_mult.py plan a|b           plan the next own round (after all runs so far are finished)
  x1_mult.py cross a|b          plan the cross round of this dataset (after both datasets finished their own rounds)
  x1_mult.py analyze a|b        write results/explore_mult_2026-11-27/X1<a|b>_numbers.md and .json
  --smoke DIR                   dataset b with dev seed 0 only, written to DIR (outside the repo); for trying only
Runs (not smoke) start only when the tracked files have no uncommitted changes and HEAD is in origin/main (pushed
from the Mac). Dataset b also needs docs/explore_X1b_reading.md (how X1b is read, decided before X1b runs) and
results/explore_mult_2026-11-27/X1a_numbers_before_X1b.md (the X1a output it was written from) to be committed.
"""
import argparse
import copy
import gzip
import json
import math
import platform
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "regression"))
import analyze_r2 as A  # noqa: E402  (frozen; imported, not changed)
import r2_design as D  # noqa: E402
from analyze_r1 import half_octave, open_results, value  # noqa: E402

OUT = ROOT / "results" / "explore_mult_2026-11-27"
READING_B = ROOT / "docs" / "explore_X1b_reading.md"  # decision 3 of Hasegawa (2026-11-28): written before X1b runs
BEFORE_B = OUT / "X1a_numbers_before_X1b.md"  # the X1a output that the reading of X1b was written from
CFG = D.load()
LR = {s: D.lr(CFG, s) for s in CFG["specs"]}
R2_COMMIT = "c2f7029"  # the commit R2/R3 ran at; the frozen files of every X1 run must be the same
MAX_ROUNDS, STEPS = 3, 2
# the arms whose best of three was at an end in R2/R3 (report, section 10.1); used for reporting only
ARMS14 = [("static", "S1", 200, "B"), ("rot2", "S1", 200, "A"), ("rot2", "S1", 200, "B"),
          ("static", "S1", 600, "A"), ("static", "S1", 600, "B"), ("static", "S1", 600, "C"), ("rot", "S1", 600, "B"),
          ("rot2", "S1", 600, "A"), ("rot2", "S2", 200, "B"), ("static", "S2", 600, "A"), ("static", "S2", 600, "C"),
          ("rot", "S2", 600, "B"), ("rot2", "S2", 600, "A"), ("rot", "S2", 1500, "B")]
STAGE_JA = {"static": "R2", "rot": "R3 主の速さ", "rot2": "R3 副の速さ"}
HYP_JA = {"H4": "H4", "H3": "H3（主の速さ）", "H3s": "H3（副の速さ）", "H2": "H2"}
STATUS_JA = {"inside": "内側", "end": "端", "capped": "発散で頭打ち", "all flagged": "すべて発散", "incomplete": "未完"}


def dataset(name, smoke=None):
    if smoke:
        base = Path(smoke).resolve()
        return dict(name="smoke", seeds=(0, 0), design=base / "b_design", ext=base / "b_ext", own=True, out=base,
                    other=None)
    if name == "a":
        return dict(name="a", seeds=(1000, 1179), design=ROOT / "results" / "regression_r2", ext=OUT / "a_ext",
                    own=False, out=OUT, other="b")
    return dict(name="b", seeds=(200, 379), design=OUT / "b_design", ext=OUT / "b_ext", own=True, out=OUT, other="a")


def mx(k):
    return "—" if k is None else f"×{value(k):.4g}"


def key_of(spec, tau):
    return f"{spec}|{tau}"


def main_k(stage, key, arm):
    return CFG["static_k"][key][arm] if stage == "static" else D.rot_design(CFG, stage)[key][arm]


def arms_with_neighbours():
    """(stage, spec, tau, arm) of every arm run at main / sqrt 2, main and main * sqrt 2 (40 arms)."""
    out = []
    for spec in CFG["specs"]:
        for tau in CFG["taus"]:
            key = key_of(spec, tau)
            for stage in ["static"] + [s for s in D.ROT_STAGES if key in D.rot_design(CFG, s)]:
                out += [(stage, spec, tau, arm) for arm in A.NEIGHBOURS[stage]]
    return out


def check_environment():
    import numpy
    import torch
    got = {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__}
    if got != CFG["environment"]:
        sys.exit(f"environment {got} differs from the one of R2 {CFG['environment']}: stop and report")


# --------------------------------------------------------------------------------------------------- commands
def rel(path):
    """A path inside the repo is stored relative to it (the VM's absolute paths change between sessions)."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def absolute(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def design_commands(ds):
    if not ds["own"]:
        return []
    cmds = []
    for logical, (stage, specs, taus, omega) in D.folders(CFG).items():
        mult = ROOT / "results" / "regression_r2" / f"mults_{logical.split('_', 1)[1]}.json"  # registered tables
        if stage == "static":
            args = ["--stage", "branch", "--arms", *D.STATIC_ARMS, *D.BASIS_ARMS]
        else:
            args = ["--stage", "rotation", "--arms", *D.ROT_ARMS, "--omegas", str(omega)]
        args += ["--specs", *specs, "--lr", *[f"{s}={LR[s]!r}" for s in specs], "--taus", *map(str, taus),
                 "--mult-file", rel(mult)]
        cmds.append(dict(out=rel(ds["design"] / logical), args=args, kind="own"))
    return cmds


def own_file(ds):
    return ds["ext"] / "plan_rounds.json"


def cross_file(ds):
    return ds["ext"] / "cross_round.json"  # a separate file, so that a committed own plan is never rewritten


def own_rounds(ds):
    p = own_file(ds)
    return json.loads(p.read_text()) if p.exists() else []


def cross_round(ds):
    p = cross_file(ds)
    return json.loads(p.read_text()) if p.exists() else None


def all_commands(ds):
    cmds = design_commands(ds) + [dict(c, kind="own") for r in own_rounds(ds) for c in r["commands"]]
    cr = cross_round(ds)
    if cr:
        cmds += [dict(c, kind="cross") for c in cr["commands"]]
    return [dict(out=str(absolute(c["out"])), kind=c["kind"],
                 args=[str(absolute(a)) if a.endswith(".json") and not a.startswith("-") else a for a in c["args"]])
            for c in cmds]


def progress(out):
    out = Path(out)
    env = out / "env.json"
    if not env.exists():
        return 0, None
    n = json.loads(env.read_text())["n_jobs"]
    plain, packed = out / "results.jsonl", out / "results.jsonl.gz"
    if plain.exists():
        done = plain.read_bytes().count(b"\n")
    elif packed.exists():
        with gzip.open(packed, "rb") as fh:
            done = fh.read().count(b"\n")
    else:
        done = 0
    return done, n


def finished(c):
    done, n = progress(c["out"])
    return n is not None and done == n


# ------------------------------------------------------------------------------------------------------- data
class Data:
    """All runs of a dataset: (stage, spec, tau, arm, k) -> seed -> {M, final, bad}; which keys come from runs under
    the dataset's own rule ('own') and which from the cross round ('cross')."""

    def __init__(self, ds):
        self.ds, self.seeds = ds, list(range(ds["seeds"][0], ds["seeds"][1] + 1))
        self.t, self.kinds, self.prefix = {}, {}, {}
        self.problems, self.sessions, self.read, self.unread = [], [], [], []
        self.null_same = self.null_total = self.recounted = 0
        cmds = all_commands(ds)
        planned = {Path(c["out"]).resolve() for c in cmds}
        for parent in {ds["design"], ds["ext"]} if ds["own"] else {ds["ext"]}:
            if parent.exists():
                self.unread += sorted(p.name for p in parent.iterdir() if p.is_dir() and p.resolve() not in planned)
        folders = [(ds["design"] / f, "own") for f in D.folders(CFG)] if not ds["own"] else []
        folders += [(Path(c["out"]), c["kind"]) for c in cmds]
        for f, kind in folders:
            self._load(f, kind)

    def _put(self, key, seed, val, where, kind):
        runs = self.t.setdefault(key, {})
        self.kinds.setdefault(key, set()).add(kind)
        if seed in runs:
            if (runs[seed]["M"], runs[seed]["final"]) != (val["M"], val["final"]):
                self.problems.append(f"{where}: {key} seed {seed} differs from an earlier run")
            self.recounted += 1
            return
        runs[seed] = val

    def _load(self, folder, kind):
        done, n = progress(folder)
        if n is None or done != n:
            self.problems.append(f"{folder.name}: {done} of {n} jobs")
            return
        env = json.loads((folder / "env.json").read_text())
        for s in env["sessions"]:
            versions = {"python": s["python"].split()[0], "torch": s.get("torch"), "numpy": s.get("numpy")}
            self.sessions.append((folder.name, s["git"]["commit"][:7], s["git"]["dirty"], versions))
            if versions != CFG["environment"]:
                self.problems.append(f"{folder.name}: run with {versions}, not {CFG['environment']}")
            if s["git"]["dirty"] and self.ds["name"] != "smoke":  # smoke runs try uncommitted code by design
                self.problems.append(f"{folder.name}: run with uncommitted changes in tracked files")
            if D.git(ROOT, "diff", "--quiet", R2_COMMIT, s["git"]["commit"], "--", *D.FROZEN).returncode != 0:
                self.problems.append(f"{folder.name}: the frozen files of commit {s['git']['commit'][:7]} differ from {R2_COMMIT}")
            if self.ds["name"] != "smoke" and not pushed(s["git"]["commit"]):
                self.problems.append(f"{folder.name}: run at commit {s['git']['commit'][:7]}, which is not in origin/main")
        self.read.append(folder.name)
        with open_results(folder) as fh:
            for i, line in enumerate(fh, 1):
                try:
                    self._record(json.loads(line), f"{folder.name} line {i}", kind)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError, StopIteration) as exc:
                    self.problems.append(f"{folder.name} line {i}: not a complete record ({type(exc).__name__})")

    def _record(self, r, where, kind):
        job = r["job"]
        spec, seed = job["spec"], job["seed"]
        if r["status"] != "ok":
            self.problems.append(f"{where}: job status {r['status']}")
            return
        if (spec not in CFG["specs"] or seed not in self.seeds or job["lr"] != LR[spec] or job["sigma"] != A.SIGMA
                or job["n_calls"] != A.N_CALLS):
            self.problems.append(f"{where}: settings differ from the configuration")
            return
        prefix = r["result"][0]
        pre = [(p["call"], p["excess"]) for p in prefix["series"]]
        sig = json.dumps([prefix["digest"], pre])
        if self.prefix.setdefault((spec, seed), sig) != sig:
            self.problems.append(f"{where}: the unbranched run of {spec} seed {seed} differs between jobs")
        branches = r["result"][1:]
        digests = {e["digest"] for e in branches} | ({prefix["digest"]} if job["stage"] == "branch" else set())
        if len(digests) > 1:
            self.problems.append(f"{where}: the data order differs between the branches of one job")
        if job["stage"] == "branch":
            stage = "static"
            for tau in job["taus"]:
                self._put(("static", spec, tau, "A", 0), seed, summary(prefix, tau, [x for _, x in pre]), where, kind)
        else:
            (omega,) = {e["omega"] for e in branches}
            (tau,) = job["taus"]
            stage = next(s for s in D.ROT_STAGES if key_of(spec, tau) in D.rot_design(CFG, s)
                         and D.rot_design(CFG, s)[key_of(spec, tau)]["omega"] == omega)
        for e in branches:
            tau = e["tau"]
            trajectory = [x for c, x in pre if c <= tau] + [p["excess"] for p in e["series"]]
            if e["label"] == "A'":
                same = (e["M"][str(tau)] == prefix["M"][str(tau)]
                        and [(c, x) for c, x in pre if c > tau] == [(p["call"], p["excess"]) for p in e["series"]])
                self.null_total += 1
                self.null_same += same
                if not same:
                    self.problems.append(f"{where}: null pair differs at tau {tau} (decision D8)")
                continue
            self._put((stage, spec, tau, e["arm"], half_octave(e["lr_mult"])), seed, summary(e, tau, trajectory), where, kind)

    def complete(self, stage, spec, tau, arm, kind="own", seeds=None):
        seeds = self.seeds if seeds is None else seeds
        return sorted(k for (s, sp, t, a, k), runs in self.t.items()
                      if (s, sp, t, a) == (stage, spec, tau, arm) and kind in self.kinds[(s, sp, t, a, k)]
                      and all(x in runs for x in seeds))

    def has(self, stage, spec, tau, arm, k):
        runs = self.t.get((stage, spec, tau, arm, k), {})
        return all(x in runs for x in self.seeds)

    def col(self, stage, spec, tau, arm, k, field="M", seeds=None):
        return [self.t[(stage, spec, tau, arm, k)][s][field] for s in (self.seeds if seeds is None else seeds)]

    def n_bad(self, stage, spec, tau, arm, k, seeds=None):
        return sum(self.t[(stage, spec, tau, arm, k)][s]["bad"] for s in (self.seeds if seeds is None else seeds))


def summary(rec, tau, trajectory):
    m = rec["M"][str(tau)]
    bad = not math.isfinite(m) or any(not math.isfinite(x) or x > CFG["blowup"] for x in trajectory)
    return {"M": m, "final": rec["final_excess"], "bad": bad}


def block(ks, k0):
    """The run of consecutive multipliers (in steps of sqrt 2) that contains k0."""
    if k0 not in ks:
        return []
    lo = hi = k0
    while lo - 1 in ks:
        lo -= 1
    while hi + 1 in ks:
        hi += 1
    return list(range(lo, hi + 1))


def best_in(data, stage, spec, tau, arm, ks, seeds=None):
    ok = {}
    for k in ks:
        vals = data.col(stage, spec, tau, arm, k, seeds=seeds)
        if data.n_bad(stage, spec, tau, arm, k, seeds=seeds) == 0 and all(math.isfinite(v) for v in vals):
            ok[k] = st.mean(vals)
    return (min(ok, key=lambda k: (ok[k], k)) if ok else None), ok


def arm_state(data, stage, spec, tau, arm, seeds=None):
    """Tried range (own runs), best, and whether the best is inside, at an end, or capped by divergence."""
    k0 = main_k(stage, key_of(spec, tau), arm)
    blk = block(data.complete(stage, spec, tau, arm, "own", seeds), k0)
    out = dict(k0=k0, block=blk, best=None, means={}, n_candidates=0)
    if not {k0 - 1, k0, k0 + 1} <= set(blk):
        return dict(out, status="incomplete")
    best, means = best_in(data, stage, spec, tau, arm, blk, seeds)
    out.update(best=best, means=means, n_candidates=len(means))
    lo, hi = (min(best, k0), max(best, k0)) if best is not None else (k0, k0)
    out["main_flagged"] = k0 not in means  # the main multiplier itself has a flagged run (or a non-finite M)
    out["flagged_between"] = any(k not in means for k in range(lo + 1, hi))  # strictly between the main and the best
    if best is None:
        out["status"] = "all flagged"
    elif best == blk[0]:
        out.update(status="end", side=-1)
    elif best == blk[-1]:
        out.update(status="end", side=+1)
    elif best == max(means):
        out.update(status="capped", side=+1)   # the multipliers above the best were tried but flagged
    elif best == min(means):
        out.update(status="capped", side=-1)
    else:
        out["status"] = "inside"
    return out


def rounds_used(ds):
    used = {}
    for r in own_rounds(ds):
        for a in r["added"]:
            used[a] = used.get(a, 0) + 1
    return used


def arm_name(stage, spec, tau, arm):
    return f"{stage}|{spec}|{tau}|{arm}"


def own_complete(ds, data):
    """All own runs finished and no arm can be extended any more."""
    if any(not finished(c) for c in all_commands(ds) if c["kind"] == "own"):
        return False
    used = rounds_used(ds)
    for a4 in arms_with_neighbours():
        s = arm_state(data, *a4)
        if s["status"] == "end" and used.get(arm_name(*a4), 0) < MAX_ROUNDS:
            return False
    return True


def choices(data):
    """Each arm's best under the dataset's own rule, all seeds."""
    return {a4: arm_state(data, *a4)["best"] for a4 in arms_with_neighbours()}


# -------------------------------------------------------------------------------------------- plan, cross, run
def mults_command(ds, tag, table, kind):
    """One run_pilot command per (stage, spectrum, speed) for a table {(stage, spec, tau, arm): [k, ...]}."""
    stage, spec, omega = tag
    name = (f"r{kind}_" if isinstance(kind, int) else "cross_") + f"{stage}_{spec}" + ("" if stage == "static" else f"_w{omega:g}")
    mfile = ds["ext"] / f"{name}.mults.json"
    mfile.write_text(json.dumps({f"{sp}|{t}|{a}": [value(x) for x in sorted(v)] for (_, sp, t, a), v in sorted(table.items())},
                                indent=1) + "\n")
    taus = sorted({t for (_, _, t, _) in table})
    arms = sorted({a for (_, _, _, a) in table})
    args = ["--stage", "branch"] if stage == "static" else ["--stage", "rotation", "--omegas", str(omega)]
    args += ["--specs", spec, "--lr", f"{spec}={LR[spec]!r}", "--taus", *map(str, taus), "--arms", *arms,
             "--mult-file", rel(mfile)]
    return dict(out=rel(ds["ext"] / name), args=args)


def group(table):
    groups = {}
    for (stage, spec, tau, arm), ks in table.items():
        omega = 0.0 if stage == "static" else D.rot_design(CFG, stage)[key_of(spec, tau)]["omega"]
        groups.setdefault((stage, spec, omega), {})[(stage, spec, tau, arm)] = ks
    return groups


def load_state(ds):
    """(data, None) when every run of the dataset is finished and checked, (None, 'unfinished') when some run is not
    finished. Problems in the data stop here (sys.exit), as in load_checked."""
    if any(not finished(c) for c in all_commands(ds)):
        return None, "unfinished"
    return load_checked(ds), None


def load_checked(ds):
    unfinished = [Path(c["out"]).name for c in all_commands(ds) if not finished(c)]
    if unfinished:
        sys.exit(f"dataset {ds['name']}: unfinished runs, run them first: " + ", ".join(unfinished))
    data = Data(ds)
    if data.problems:
        sys.exit(f"dataset {ds['name']}: problems in the data (stop and report):\n  " + "\n  ".join(data.problems[:40]))
    return data


def plan(ds):
    if cross_round(ds):
        sys.exit("the cross round is planned already; no more own rounds")
    data = load_checked(ds)
    done = own_rounds(ds)
    n = len(done) + 1
    used = rounds_used(ds)
    added, notes = {}, []
    for a4 in arms_with_neighbours():
        name = arm_name(*a4)
        s = arm_state(data, *a4)
        if s["status"] != "inside":
            notes.append(f"{name}: {s['status']}, best {mx(s['best'])}, tried {mx(s['block'][0] if s['block'] else None)}.."
                         f"{mx(s['block'][-1] if s['block'] else None)}, rounds used {used.get(name, 0)}")
        if s["status"] == "incomplete":
            sys.exit(f"{name}: the registered multipliers are incomplete")
        if s["status"] != "end" or used.get(name, 0) >= MAX_ROUNDS:
            continue
        end = s["block"][0] if s["side"] < 0 else s["block"][-1]
        ks = [end + s["side"] * i for i in range(1, STEPS + 1)]
        ks = [k for k in ks if not data.has(*a4, k)]  # a multiplier already run (e.g. the registered x1) is not run again
        if not ks:
            sys.exit(f"{name}: at an end but nothing new to add (stop and report)")
        added[a4] = ks
    print("\n".join(notes) or "every arm is inside its range")
    if not added:
        print(f"round {n}: nothing to add (own rounds complete)")
        return
    ds["ext"].mkdir(parents=True, exist_ok=True)
    cmds = [mults_command(ds, tag, table, n) for tag, table in sorted(group(added).items())]
    done.append(dict(round=n, added={arm_name(*a): ks for a, ks in added.items()}, commands=cmds))
    own_file(ds).write_text(json.dumps(done, indent=1) + "\n")
    print(f"round {n}: {len(added)} arms, {len(cmds)} commands")


def cross(ds):
    if ds["other"] is None:
        sys.exit("no other dataset")
    other = dataset(ds["other"])
    data, odata = load_checked(ds), load_checked(other)
    if not own_complete(ds, data) or not own_complete(other, odata):
        sys.exit("both datasets must finish their own rounds first")
    if cross_round(ds):
        sys.exit("the cross round of this dataset is planned already")
    table = {}
    for a4, k in choices(odata).items():
        if k is not None and not data.has(*a4, k):
            table[a4] = [k]
    ds["ext"].mkdir(parents=True, exist_ok=True)
    cmds = [mults_command(ds, tag, t, "cross") for tag, t in sorted(group(table).items())]
    cross_file(ds).write_text(json.dumps(dict(source=other["name"], added={arm_name(*a): ks for a, ks in table.items()},
                                              commands=cmds), indent=1) + "\n")
    print(f"cross round of {ds['name']}: the choices of {other['name']} need {len(table)} new multipliers, {len(cmds)} commands")


def git_ok(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True).returncode == 0


def pushed(commit):
    """The commit is in origin/main (origin/main moves when Hasegawa pushes from the Mac)."""
    return git_ok("merge-base", "--is-ancestor", commit, "origin/main")


def tracked(path):
    return git_ok("ls-files", "--error-unmatch", str(path))


def tracked_changes():
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip()


def run(ds, budget):
    check_environment()
    if ds["name"] != "smoke":
        if tracked_changes():
            sys.exit("tracked files have uncommitted changes: commit first (the runs record the commit)")
        if not pushed("HEAD"):
            sys.exit("HEAD is not in origin/main: ask Hasegawa to push first (every X1 run is made at a pushed commit)")
        if ds["name"] == "b" and not (tracked(READING_B) and tracked(BEFORE_B)):
            sys.exit(f"dataset b runs only after {rel(READING_B)} and {rel(BEFORE_B)} are committed and pushed "
                     "(decision 3 of Hasegawa, 2026-11-28)")
    for c in all_commands(ds):
        if finished(c):
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / "regression" / "run_pilot.py"), "--seeds", *map(str, ds["seeds"]),
               "--time-budget", str(budget), "--processes", "4", "--out", c["out"], *c["args"]]
        print(Path(c["out"]).name, flush=True)
        rc = subprocess.call(cmd, cwd=ROOT)
        done, n = progress(c["out"])
        print(f"{Path(c['out']).name}: {done}/{n} jobs", flush=True)
        return rc
    print("all commands finished; plan the next round, the cross round, or analyze")
    return 0


def status(ds):
    for c in all_commands(ds):
        done, n = progress(c["out"])
        print(f"{Path(c['out']).name} ({c['kind']}): {done}/{n if n is not None else '?'}")
    print(f"own rounds planned: {len(own_rounds(ds))}; cross round planned: {cross_round(ds) is not None}")


# ---------------------------------------------------------------------------------------------------- analysis
def ja(label):
    label = label.replace(A.FLAGGED, "決まらない（発散した学習を含む）")
    base = A.base_label(label)
    j = {A.SUP: "支持", A.REF: "反証", A.UND: "決まらない"}.get(base, base)
    return j + ("（正だが δ より小さい）" if A.SMALL.strip(" ()") in label else "")


def ja_t(t, hyp):
    """The label of a test, with 'not interpreted' for H4 when H3 at the primary speed is not supported (5.3)."""
    if t.get("no_pick"):
        return NO_PICK
    return ja(t["label"]) + ("（解釈しない）" if hyp == "H4" and not t.get("interpreted", True) else "")


NO_PICK = "—（相手の dataset で最良が無い枝を使う）"


def f3(x):
    return f"{x:+.3f}"


def ci(d):
    return "—" if d is None else f"{f3(d['mean'])} [{f3(d['lo'])}, {f3(d['hi'])}]"


def ci_t(t):
    """Mean [99% interval] of a test, marked when it uses flagged runs."""
    if t.get("no_pick"):
        return NO_PICK
    return ci(t["stats"]) + ("（発散した学習を含む）" if t.get("flagged_runs") else "")


def describe(vals):
    return A.describe(vals, CFG["alpha"]) if len(vals) > 1 else None


def tests(data, spec, tau, ks, stages, hyps, seeds, field="M"):
    """The registered tests (5.1) on the given seeds with the given multipliers. With field 'final' (log10 final
    excess loss) only the statistics are given: the margin was set for M, so no test is made. A multiplier None (the
    other dataset has no best for that arm) gives no value for the tests that use the arm."""
    key = key_of(spec, tau)

    def col(s, arm):
        v = data.col(s, spec, tau, arm, ks[(s, arm)], field, seeds)
        return A.log10_all(v) if field == "final" else v

    def quantity(hyp):
        if hyp == "H2":
            return A.diff(col("static", "C"), col("static", "B"))
        base = A.diff(col("static", "B"), col("static", "A"))
        if hyp == "H4":
            return base
        s = "rot" if hyp == "H3" else "rot2"
        return A.diff(A.diff(col(s, "B"), col(s, "A")), base)

    out = {}
    for hyp in hyps:
        _, sup, ref = A.TESTS[hyp]
        mults = {f"{s} {arm}": mx(ks[(s, arm)]) for s, arm in A.USES[hyp]}
        if any(ks[(s, arm)] is None for s, arm in A.USES[hyp]):
            out[hyp] = {"flagged_runs": 0, "stats": None, "multipliers": mults, "no_pick": True,
                        **({} if field == "final" else {"p_support": None, "p_refute": None})}
            continue
        q = quantity(hyp)
        flagged = sum(data.n_bad(s, spec, tau, arm, ks[(s, arm)], seeds) for s, arm in A.USES[hyp])
        t = {"flagged_runs": flagged, "stats": describe(q), "multipliers": mults}
        if field != "final":
            finite = all(math.isfinite(v) for v in q)
            for name, (side, bound) in (("support", sup), ("refute", ref)):
                t[f"p_{name}"] = (None if flagged or not finite or len(q) < 2
                                  else A.p_one_sided(q, CFG["margin"][key] if bound == "margin" else 0.0, side))
        out[hyp] = t
    return out


def condition(data, spec, tau, picks):
    """Tests at the main multipliers, the best of three, the best of the own range (all seeds), the best chosen on one
    half of the seeds and measured on the other, and (when given) the choices of the other dataset."""
    key = key_of(spec, tau)
    stages = ["static"] + [s for s in D.ROT_STAGES if key in D.rot_design(CFG, s)]
    hyps = ["H4", "H3", "H2"] + (["H3s"] if "rot2" in stages else [])
    main = {("static", arm): CFG["static_k"][key][arm] for arm in (*D.STATIC_ARMS, *D.BASIS_ARMS)}
    for s in stages[1:]:
        main.update({(s, arm): D.rot_design(CFG, s)[key][arm] for arm in D.ROT_ARMS})
    half = len(data.seeds) // 2
    h1, h2 = data.seeds[:half], data.seeds[half:]
    sel = {v: dict(main) for v in ("best_of_three", "best_ext", "half1", "half2", "cross")}
    arms = {}
    for s in stages:
        for arm in A.NEIGHBOURS[s]:
            k0 = main[(s, arm)]
            b3, _ = best_in(data, s, spec, tau, arm, [k0 - 1, k0, k0 + 1])
            state = arm_state(data, s, spec, tau, arm)
            sel["best_of_three"][(s, arm)] = k0 if b3 is None else b3
            sel["best_ext"][(s, arm)] = k0 if state["best"] is None else state["best"]
            for v, part in (("half1", h1), ("half2", h2)):
                hb = arm_state(data, s, spec, tau, arm, part)["best"]
                sel[v][(s, arm)] = k0 if hb is None else hb
            if picks is not None:
                sel["cross"][(s, arm)] = picks[(s, spec, tau, arm)]
            arms[(s, arm)] = state
    out = {"hyps": hyps, "stages": stages, "arms": {f"{s} {arm}": v for (s, arm), v in arms.items()},
           "main": tests(data, spec, tau, main, stages, hyps, data.seeds),
           "best_of_three": tests(data, spec, tau, sel["best_of_three"], stages, hyps, data.seeds),
           "best_ext": tests(data, spec, tau, sel["best_ext"], stages, hyps, data.seeds),
           "best_ext_final": tests(data, spec, tau, sel["best_ext"], stages, hyps, data.seeds, "final"),
           "half1_to_2": tests(data, spec, tau, sel["half1"], stages, hyps, h2),
           "half2_to_1": tests(data, spec, tau, sel["half2"], stages, hyps, h1),
           "selected": {v: {f"{s} {arm}": mx(k) for (s, arm), k in sel[v].items()} for v in sel}}
    if picks is not None:
        out["cross"] = tests(data, spec, tau, sel["cross"], stages, hyps, data.seeds)
    return out


VARIANTS = ["main", "best_of_three", "best_ext", "best_ext_final", "half1_to_2", "half2_to_1", "cross"]
JUDGED = [v for v in VARIANTS if v != "best_ext_final"]  # the final loss gets statistics only


def analyze(ds):
    data = load_checked(ds)
    if not own_complete(ds, data):
        sys.exit("an arm can still be extended: plan and run the next own round first")
    if len(data.seeds) < 2:
        for a4 in arms_with_neighbours():
            s = arm_state(data, *a4)
            print(*a4, s["status"], {mx(k): round(v, 3) for k, v in s["means"].items()})
        print("smoke: one seed, no statistics")
        return
    for a4 in arms_with_neighbours():
        if arm_state(data, *a4)["status"] == "incomplete":
            sys.exit(f"{arm_name(*a4)}: the registered multipliers are incomplete (stop and report)")
    picks, cross_note = None, "まだ（相手の dataset が自分の規則での回を終えていないか、互いに測る回を走らせていない）"
    if ds["other"]:
        other = dataset(ds["other"])
        odata, _ = load_state(other)  # problems in the other dataset stop here; unfinished runs mean "not yet"
        if odata is not None and own_complete(other, odata):
            p = choices(odata)
            none = [arm_name(*a4) for a4, k in p.items() if k is None]
            if all(k is None or data.has(*a4, k) for a4, k in p.items()):
                picks = p
                cross_note = f"X1{other['name']} で選んだ倍率を、この dataset の seed で測った" + (
                    f"。X1{other['name']} で最良が無い（すべて発散の）枝 {', '.join(none)} を使う比較は出さない。"
                    "S1 の Holm 法では、その比較を「通らなかった検定」として族に残す（慎重な側）。"
                    "H3（主の速さ）が出ない組では、H4 は「解釈しない」になる" if none else "")
            else:
                cross_note = f"X1{other['name']} で選んだ倍率の一部を、まだ走らせていない（互いに測る回）"
    res = {key_of(s, t): condition(data, s, t, picks) for s in CFG["specs"] for t in CFG["taus"]}
    for variant in JUDGED:
        if variant != "cross" or picks is not None:
            A.judge(res, CFG, variant)
    for c in res.values():  # a comparison not made is not 'undetermined'
        for hyp in c["hyps"]:
            if c.get("cross", {}).get(hyp, {}).get("no_pick"):
                c["cross"][hyp]["label"] = "not computed (no best for an arm in the other dataset)"
    # the registered analysis on the same seeds must agree with this script's loader
    if ds["name"] == "a":
        ref = json.loads((ROOT / "results" / "regression_r2" / "R2_numbers.json").read_text())["conditions"]
    else:
        cfg_b = copy.deepcopy(CFG)
        cfg_b["seeds"] = list(ds["seeds"])
        R = A.Runs(cfg_b, ds["design"])
        if R.problems:
            sys.exit("registered design of b:\n  " + "\n  ".join(R.problems[:40]))
        reg = A.analyse(R)
        note = (f"> 探索 X1{ds['name']}（seed {ds['seeds'][0]}〜{ds['seeds'][1]}）の出力。登録した解析の関数（`analyze_r2.py`）を"
                "新しい seed に当てはめたもので、確認実験（事前登録の後の確認）ではない。下の英語の見出しは、関数がそのまま書いたもの。\n\n")
        (ds["out"] / "X1b_registered_numbers.md").write_text(note + A.report(reg))
        (ds["out"] / "X1b_registered_numbers.json").write_text(json.dumps(reg, indent=1) + "\n")
        ref = reg["conditions"]
    for key, c in res.items():
        for hyp in c["hyps"]:
            for v in ("main", "best_of_three"):
                assert c[v][hyp]["label"] == ref[key][v][hyp]["label"], (key, hyp, v)
                assert c[v][hyp]["stats"] == ref[key][v][hyp]["stats"], (key, hyp, v)
    write_report(ds, data, res, cross_note, picks)


def neighbour_cis(data, stage, spec, tau, arm, s):
    """99% intervals of (neighbour - best) for the two neighbours of the best that are candidates."""
    out = []
    for k in (s["best"] - 1, s["best"] + 1):
        if k in s["means"]:
            d = describe(A.diff(data.col(stage, spec, tau, arm, k), data.col(stage, spec, tau, arm, s["best"])))
            out.append(f"{mx(k)}: {ci(d)}")
    return "; ".join(out) or "—"


def reading_arms(data, picks):
    """Reading (2) of docs/explore_X1b_reading.md: for each arm whose pick by the other dataset differs from the main
    multiplier (and every arm that was at an end in R2), the 99% interval of (pick - main) of M on this dataset's
    seeds. Upper end < 0: the other dataset's pick is better; lower end > 0: the main multiplier is better."""
    rows, counts = [], {}
    for a4 in arms_with_neighbours():
        k0, k, in14 = main_k(a4[0], key_of(a4[1], a4[2]), a4[3]), picks[a4], a4 in ARMS14
        if k == k0 and not in14:
            continue
        d, flagged = None, 0
        if k is None:
            read = "相手で最良が無い"
        elif k == k0:
            read = "主の倍率と同じ"
        else:
            diff = A.diff(data.col(*a4, k), data.col(*a4, k0))
            flagged = data.n_bad(*a4, k) + data.n_bad(*a4, k0)
            if not all(math.isfinite(v) for v in diff):
                read = "決まらない（M が有限でない）"
            else:
                d = describe(diff)
                read = "相手の倍率が良い" if d["hi"] < 0 else "主の倍率が良い" if d["lo"] > 0 else "区別できない"
        if in14:
            counts[read] = counts.get(read, 0) + 1
        rows.append(dict(arm=arm_name(*a4), in14=in14, main=mx(k0), pick=mx(k), stats=d, flagged_runs=flagged, reading=read))
    return rows, counts


def reading_judgements(res, before):
    """Reading (3): the judgement (base label: supported / refuted / undetermined, as in D11, and for H4 whether it
    is interpreted, 5.3) at the main multipliers and at the other dataset's picks on this dataset's seeds, next to
    the same pair of the other dataset (main and best of its own range), from the output it was written from."""
    def lab(t, hyp):
        if t.get("no_pick"):
            return None
        return A.base_label(t["label"]), hyp == "H4" and not t.get("interpreted", True)

    rows, counts = [], {}
    for key, c in res.items():
        for hyp in c["hyps"]:
            a_main, a_best = (lab(before[key][v][hyp], hyp) for v in ("main", "best_ext"))
            b_main, b_pick = lab(c["main"][hyp], hyp), lab(c["cross"][hyp], hyp)
            if a_main != a_best:
                kind = ("同じに変わった" if (b_main, b_pick) == (a_main, a_best) else "変わらなかった" if b_main == b_pick
                        else "違う形で変わった")
                kind = "X1a で変わった：" + kind
            else:
                kind = "X1a で変わらなかった：" + ("変わらなかった" if b_main == b_pick else "変わった")
            counts[kind] = counts.get(kind, 0) + 1
            rows.append(dict(condition=key, hyp=hyp, a_main=a_main, a_best=a_best, b_main=b_main, b_pick=b_pick, kind=kind))
    return rows, counts


def write_report(ds, data, res, cross_note, picks):
    has_cross = picks is not None
    used = rounds_used(ds)
    versions = sorted({json.dumps(v, sort_keys=True) for *_, v in data.sessions})
    L = [f"# 探索 X1{ds['name']}：倍率の範囲（scripts/explore/x1_mult.py が書いた。事前登録に無い探索で、登録した判定は変えない）", "",
         f"- seed：{ds['seeds'][0]}〜{ds['seeds'][1]}（{len(data.seeds)} 個）。半分に分けるときは、前半 {data.seeds[0]}〜"
         f"{data.seeds[len(data.seeds) // 2 - 1]} と後半 {data.seeds[len(data.seeds) // 2]}〜{data.seeds[-1]}",
         f"- 読んだ folder：{', '.join(data.read)}" + (f"。計画に無いので読まなかった folder：{', '.join(data.unread)}" if data.unread else ""),
         f"- 学習の commit：{', '.join(sorted({c for _, c, _, _ in data.sessions}))}（どれも origin/main にある〔push 済み〕。"
         f"凍結したファイルはどれも {R2_COMMIT} と同じ。追跡しているファイルに変更のあった実行は無い。違えば止まる）。環境：{'; '.join(versions)}",
         f"- null pair：{data.null_total} 組すべてが一致。分岐させない学習は、seed ごとに、すべての job で同じ。"
         f"1 つの job の中で枝のデータの順番が同じ。違えば止まる",
         f"- 同じ学習を、別の job でもう一度走らせた数：{data.recounted}（足した static の job が、分岐させない A を走らせ直した分。値はすべて同じ。違えば止まる）",
         f"- 主の倍率と 3 つの中の最良の判定は、登録した解析（"
         f"{'results/regression_r2/R2_numbers.json' if ds['name'] == 'a' else 'X1b_registered_numbers.json'}）と一致することを確かめた",
         f"- 互いに測る値：{cross_note}", "",
         "## 1. 枝ごとの倍率（前後を走らせた 40 枝のうち、最良が主の倍率でないか内側でない枝と、R2 で端だった 14 枝）", "",
         "試した範囲は、この dataset が自分の規則で走らせた倍率（登録した倍率 1 を含む場合がある）。足した回は、端だったときに √2 刻みで 2 つずつ。"
         "差の区間は seed ごとの差の両側 99% 区間。", "",
         "| 組 | 枝 | R2 で端 | 主の倍率 | 試した範囲（足した回） | 最良 | 最良の位置 | 最良 − 主 [99% 区間] | 隣 − 最良 [99% 区間] | 倍率ごとの M の平均 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in res.items():
        spec, tau = key.split("|")
        tau = int(tau)
        for name, s in c["arms"].items():
            stage, arm = name.split()
            a4 = (stage, spec, tau, arm)
            in14 = a4 in ARMS14
            if s["best"] == s["k0"] and s["status"] == "inside" and not in14:
                continue
            status = STATUS_JA[s["status"]]
            if s["status"] == "end":
                status = "端のまま（3 回足した後）" if used.get(arm_name(*a4), 0) >= MAX_ROUNDS else "端"
            if s.get("main_flagged"):
                status += "（主の倍率に発散の印）"
            if s.get("flagged_between"):
                status += "（主との間に発散の印）"
            if s["best"] is None or not s["block"]:
                L.append(f"| {spec}・τ={tau} | {STAGE_JA[stage]} の {arm} | {'はい' if in14 else ''} | {mx(s['k0'])} | — | — | {status} | — | — | — |")
                continue
            d = (describe(A.diff(data.col(stage, spec, tau, arm, s["best"]), data.col(stage, spec, tau, arm, s["k0"])))
                 if s["best"] != s["k0"] else None)
            means = "; ".join(f"{mx(k)}: {f3(v)}" for k, v in sorted(s["means"].items()))
            flagged = [mx(k) for k in s["block"] if k not in s["means"]]
            L.append(f"| {spec}・τ={tau} | {STAGE_JA[stage]} の {arm} | {'はい' if in14 else ''} | {mx(s['k0'])} "
                     f"| {mx(s['block'][0])}〜{mx(s['block'][-1])}（{used.get(arm_name(*a4), 0)}） | {mx(s['best'])} | {status} "
                     f"| {ci(d) if d else '（主の倍率が最良）'} | {neighbour_cis(data, stage, spec, tau, arm, s)} | {means}"
                     + (f"（発散の印：{'、'.join(flagged)}）" if flagged else "") + " |")
    heads = [("main", "主の倍率"), ("best_of_three", "3 つの中の最良"), ("best_ext", "広げた範囲の最良"),
             ("half1_to_2", "前半で選び後半で測る"), ("half2_to_1", "後半で選び前半で測る")] + ([("cross", "相手の dataset で選んだ倍率")] if has_cross else [])
    L += ["", "## 2. 判定（参考。登録した規則〔R1 で固定した δ、S1 の主の速さは Holm 法、ほかは補正なし〕を当てはめた）", "",
          "- 「広げた範囲の最良」は、各枝を、この dataset の規則で試したすべての倍率の中で M の平均が最も小さい倍率にした場合。"
          "選ぶのと測るのが同じ seed なので、枝ごとの M は小さい側に偏る。差（Δ_BA・Δ_CB・E・E2）の偏りの向きは、どの枝の範囲が広いかで決まり、一定しない。",
          "- 「前半で選び後半で測る」などは、最良を選ぶ seed と測る seed を分けた値（seed は 90 個ずつなので、区間は約 1.4 倍広い）。"
          "ただし、試した範囲（足した倍率）は 180 seed すべてでの規則で決めたので、前半と後半は完全には分かれていない。"
          "「相手の dataset で選んだ倍率」は、もう一方の dataset（180 seed）が自分の規則で選んだ倍率を、この dataset の seed で測った値で、"
          "範囲も選択も相手の dataset で決まっている。平均と区間は 3 節。",
          "- 最後の超過損失（log10）は、平均と区間だけを出し、判定はしない（δ は M のために決めた値）。",
          "- 参考の判定は、登録していない。数が多く（組と仮説ごとに最大 6 通り）、その分の補正はしていない。", "",
          "| 組 | 仮説 | " + " | ".join(h for _, h in heads) + " | 広げた範囲の最良：平均 [99% 区間] | 同：最後の超過損失（log10） |",
          "|---|---|" + "---|" * len(heads) + "---|---|"]
    for key, c in res.items():
        spec, tau = key.split("|")
        for hyp in ("H3", "H4", "H2", "H3s"):
            if hyp not in c["hyps"]:
                continue
            cells = [ja_t(c[v][hyp], hyp) for v, _ in heads]
            L.append(f"| {spec}・τ={tau} | {HYP_JA[hyp]} | " + " | ".join(cells)
                     + f" | {ci_t(c['best_ext'][hyp])} | {ci_t(c['best_ext_final'][hyp])} |")
    sep = [(v, h) for v, h in heads if v in ("half1_to_2", "half2_to_1", "cross")]
    L += ["", "## 3. 選ぶ seed と測る seed を分けた値：平均 [99% 区間]", "",
          "| 組 | 仮説 | " + " | ".join(h for _, h in sep) + " |", "|---|---|" + "---|" * len(sep)]
    for key, c in res.items():
        spec, tau = key.split("|")
        for hyp in ("H3", "H4", "H2", "H3s"):
            if hyp in c["hyps"]:
                cells = [ci_t(c[v][hyp]) for v, _ in sep]
                L.append(f"| {spec}・τ={tau} | {HYP_JA[hyp]} | " + " | ".join(cells) + " |")
    reading = {}
    if has_cross:
        rows, counts = reading_arms(data, picks)
        reading["arms"], reading["arm_counts_14"] = rows, counts
        L += ["", "## 4. 相手の dataset で選んだ倍率 − 主の倍率（枝ごと。M の seed ごとの差の両側 99% 区間）", "",
              "読み（`docs/explore_X1b_reading.md` の 2 節の (2)）：上端 < 0 なら「相手の倍率が良い」、下端 > 0 なら「主の倍率が良い」、"
              "ほかは「区別できない」。相手の倍率が主の倍率と違う枝と、R2 で端だった 14 枝を出す。", "",
              "| 枝 | R2 で端 | 主の倍率 | 相手で選んだ倍率 | 差 [99% 区間] | 読み |", "|---|---|---|---|---|---|"]
        for r in rows:
            cell = ci(r["stats"]) + ("（発散した学習を含む）" if r["flagged_runs"] else "")
            L.append(f"| {r['arm']} | {'はい' if r['in14'] else ''} | {r['main']} | {r['pick']} | {cell} | {r['reading']} |")
        L += ["", "R2 で端だった 14 枝の読みの数：" + "、".join(f"{k} {n}" for k, n in sorted(counts.items()))]
        if ds["name"] == "b":
            before = json.loads(BEFORE_B.with_suffix(".json").read_text())["conditions"]
            rows, counts = reading_judgements(res, before)
            reading["judgements"], reading["judgement_counts"] = rows, counts
            jw = {A.SUP: "支持", A.REF: "反証", A.UND: "決まらない"}

            def jb(x):
                return "—" if x is None else jw[x[0]] + ("（解釈しない）" if x[1] else "")
            L += ["", "## 5. 判定の変化（`docs/explore_X1b_reading.md` の 2 節の (3)）", "",
                  f"X1a は `{rel(BEFORE_B)}` の主の倍率と広げた範囲の最良、X1b は主の倍率と X1a で選んだ倍率。"
                  "比べるのは基の言葉（支持・反証・決まらない。D11 と同じ）と、H4 を解釈するか（事前登録 5.3 節）。"
                  "「発散した学習を含む」などの添え書きは比べない。", "",
                  "| 組 | 仮説 | X1a：主 | X1a：広げた範囲の最良 | X1b：主 | X1b：X1a で選んだ倍率 | 分類 |", "|---|---|---|---|---|---|---|"]
            for r in rows:
                spec, tau = r["condition"].split("|")
                L.append(f"| {spec}・τ={tau} | {HYP_JA[r['hyp']]} | {jb(r['a_main'])} | {jb(r['a_best'])} | {jb(r['b_main'])} "
                         f"| {jb(r['b_pick'])} | {r['kind']} |")
            L += ["", "分類の数：" + "、".join(f"{k} {n}" for k, n in sorted(counts.items()))]
    L += ["", "選んだ倍率は、json の `selected` にある。", ""]
    path = ds["out"] / f"X1{ds['name']}_numbers.md"
    path.write_text("\n".join(L), encoding="utf-8")
    (ds["out"] / f"X1{ds['name']}_numbers.json").write_text(json.dumps(
        {"seeds": ds["seeds"], "read": data.read, "unread": data.unread, "sessions": data.sessions,
         "rounds_used": used, "cross": cross_note, "reading": reading, "conditions": res}, indent=1, default=str) + "\n")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["status", "run", "plan", "cross", "analyze"])
    ap.add_argument("dataset", choices=["a", "b"])
    ap.add_argument("--smoke", default=None)
    ap.add_argument("--time-budget", type=int, default=120)
    a = ap.parse_args()
    if a.smoke and Path(a.smoke).resolve().is_relative_to(ROOT):
        sys.exit("--smoke must write outside the repo")
    ds = dataset(a.dataset, a.smoke)
    {"status": lambda: status(ds), "run": lambda: sys.exit(run(ds, a.time_budget)), "plan": lambda: plan(ds),
     "cross": lambda: cross(ds), "analyze": lambda: analyze(ds)}[a.command]()


if __name__ == "__main__":
    main()
