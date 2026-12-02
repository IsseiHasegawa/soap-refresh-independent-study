#!/usr/bin/env python3
"""Regression pilot runs (Phase 1 of docs/experiment_plan.md; exploratory, pilot seeds 100-199 and dev seed 0).

Stages
  lr_sweep  full runs of arm A over a learning-rate grid (no branches).
  branch    prefix A plus branches A' (null pair) and the requested arms at each tau, each with learning-rate
            multipliers.
  rotation  as branch, but the input covariance rotates after the branch point (H3): arms per omega
            (omega 0 is allowed, so that all speeds share one multiplier grid).

--mult-file gives multipliers per condition (JSON: {"S1|200|A": [0.71, 1.41], ...}). When it is given, only the
listed conditions are run and --mults is ignored. It is written by scripts/regression/analyze_r1.py to extend
or refine the grid around each arm's best multiplier.

Every stage is resumable: run the same command again to continue (see src/srf/jobs.py).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from srf.jobs import run_jobs  # noqa: E402
from srf.regression import run_seed  # noqa: E402


def worker(job):
    return run_seed(job["spec"], job["seed"], job["lr"], taus=job["taus"], branches=job["branches"],
                    sigma=job["sigma"], n_calls=job["n_calls"])


def parse_lr(items):
    """--lr S1=0.004 S2:0.1=0.002  ->  {("S1", None): 0.004, ("S2", 0.1): 0.002} (spectrum[:sigma]=lr)."""
    out = {}
    for item in items:
        key, val = item.split("=")
        spec, _, sig = key.partition(":")
        out[(spec, float(sig) if sig else None)] = float(val)
    return out


def lr_for(lrs, spec, sigma):
    return lrs[(spec, sigma)] if (spec, sigma) in lrs else lrs[(spec, None)]


def mults_for(a, spec, tau, arm):
    if a.mult_file:
        return a.mult_table.get(f"{spec}|{tau}|{arm}", [])
    return a.mults


def build_jobs(a):
    seeds = list(range(a.seeds[0], a.seeds[1] + 1)) + list(a.extra_seeds)
    jobs = []
    if a.stage == "lr_sweep":
        for spec in a.specs:
            for sigma in a.sigmas:
                for lr in a.lr_grid:
                    for seed in seeds:
                        jobs.append(dict(stage=a.stage, spec=spec, seed=seed, sigma=sigma, lr=lr, taus=[],
                                         branches=[], n_calls=a.n_calls))
        return jobs
    lrs = parse_lr(a.lr)
    if a.stage == "rotation":  # one job per branch point keeps each job short
        for spec in a.specs:
            for sigma in a.sigmas:
                for seed in seeds:
                    for tau in a.taus:
                        branches = [dict(tau=tau, arm=arm, lr_mult=mult, omega=omega, label=arm)
                                    for omega in a.omegas for arm in a.arms
                                    for mult in mults_for(a, spec, tau, arm)]
                        jobs.append(dict(stage=a.stage, spec=spec, seed=seed, sigma=sigma,
                                         lr=lr_for(lrs, spec, sigma), taus=[tau], branches=branches,
                                         n_calls=a.n_calls))
        return jobs
    for spec in a.specs:
        for sigma in a.sigmas:
            for seed in seeds:
                branches = []
                for tau in a.taus:
                    if a.stage == "branch":
                        branches.append(dict(tau=tau, arm="A", lr_mult=1.0, label="A'"))
                        for arm in a.arms:
                            for mult in mults_for(a, spec, tau, arm):
                                if arm == "A" and mult == 1.0:
                                    continue  # the prefix itself (and A') covers A at multiplier 1
                                branches.append(dict(tau=tau, arm=arm, lr_mult=mult, label=arm))
                jobs.append(dict(stage=a.stage, spec=spec, seed=seed, sigma=sigma, lr=lr_for(lrs, spec, sigma),
                                 taus=list(a.taus), branches=branches, n_calls=a.n_calls))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["lr_sweep", "branch", "rotation"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--specs", nargs="+", default=["S1", "S2"])
    ap.add_argument("--seeds", type=int, nargs=2, default=[100, 109], metavar=("FIRST", "LAST"))
    ap.add_argument("--extra-seeds", type=int, nargs="*", default=[])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.01])
    ap.add_argument("--lr-grid", type=float, nargs="+", default=[1e-3 * 2.0 ** k for k in range(-3, 7)])
    ap.add_argument("--lr", nargs="*", default=[], help="spectrum[:sigma]=lr for the branch and rotation stages")
    ap.add_argument("--taus", type=int, nargs="+", default=[200, 600, 1500])
    ap.add_argument("--arms", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--mults", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--mult-file", default=None, help="JSON with multipliers per 'spec|tau|arm'")
    ap.add_argument("--omegas", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    ap.add_argument("--n-calls", type=int, default=3000)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--time-budget", type=float, default=None)
    a = ap.parse_args()
    a.mult_table = json.loads(Path(a.mult_file).read_text()) if a.mult_file else {}
    skipped = sorted({k for k in a.mult_table if k.split("|")[2] not in a.arms and k.split("|")[0] in a.specs
                      and int(k.split("|")[1]) in a.taus})
    if skipped:
        sys.exit(f"the multiplier file lists arms that --arms does not include: {skipped}")
    jobs = build_jobs(a)
    done, total = run_jobs(jobs, worker, a.out, str(ROOT), processes=a.processes, time_budget=a.time_budget,
                           meta={"stage": a.stage, "args": vars(a)})
    sys.exit(0 if done == total else 3)


if __name__ == "__main__":
    main()
