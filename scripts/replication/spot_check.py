#!/usr/bin/env python3
"""Spot check: re-run a few committed training jobs of R2/R3 and compare them with the committed records.

The full confirmatory experiment (2,340 jobs) took about 1.6 hours of wall time on 4 CPU processes. This script
re-runs only the jobs of a few seeds (default: seed 1000, the first confirmatory seed; 13 jobs) and checks that the
code reproduces the committed records value for value. --all re-runs and checks every job (as long as the original
experiment).

Each committed line of results/regression_r2/<folder>/results.jsonl(.gz) holds the job it ran ("job") and what the
job returned ("result"). For every selected job this script calls srf.regression.run_seed with the job's own
arguments, exactly as scripts/regression/run_pilot.py (worker) did, and compares the new result with the committed
one: every loss value of every recorded step, the M values, the divergence flags and the parameter digest.

Bitwise identity is expected only in the environment of the runs (Linux aarch64, Python 3.10.12, PyTorch 2.14.1+cpu,
NumPy 2.2.6; see REPLICATION.md). On other hardware or versions, floating-point results can differ slightly; the
script then reports, per recorded quantity, how many values differ, the largest relative difference, and any value
that is finite on one side only.

The script sets OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 (unless they are already set): with 4 worker processes
each using several BLAS threads, the check ran about 3.5 times slower, and with one thread per process the re-run jobs
were still identical to the committed records. Nothing in results/ is written or changed.

Usage (from the repo root):
  python3 scripts/replication/spot_check.py                 # seed 1000, all six R2/R3 folders
  python3 scripts/replication/spot_check.py --seeds 1000 1001 --processes 4
  python3 scripts/replication/spot_check.py --all            # every job of R2/R3
Exit status 0 if every selected job is identical, 1 otherwise.
"""
import argparse
import gzip
import json
import math
import os
import platform
import re
import sys
from multiprocessing import Pool
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # set before numpy or torch is imported

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

FOLDERS = ["01_static", "02_rot_S1_w0.03", "02_rot_S2_w0.01", "02_rot_S2_w0.1", "03_rot2_S1_w0.01", "03_rot2_S2_w0.03"]


SEED = re.compile(r'"seed": (\d+)')


def records(folder, seeds):
    """Committed records of the folder whose job has one of the seeds (all records if seeds is None)."""
    plain, packed = folder / "results.jsonl", folder / "results.jsonl.gz"
    opener = (lambda: open(plain, "rt")) if plain.exists() else (lambda: gzip.open(packed, "rt"))
    with opener() as fh:
        for line in fh:
            if not line.strip():
                continue
            if seeds is not None:  # read the seed from the start of the line before parsing the whole record
                m = SEED.search(line, 0, 2000)
                if m is None or int(m.group(1)) not in seeds:
                    continue
            rec = json.loads(line)
            if rec["status"] == "ok" and (seeds is None or rec["job"]["seed"] in seeds):
                yield rec


def check(item):
    """Re-run one committed job and compare it with the committed result (runs in a worker process)."""
    from srf.regression import run_seed  # the function scripts/regression/run_pilot.py calls (worker)
    name, job, committed = item
    result = run_seed(job["spec"], job["seed"], job["lr"], taus=job["taus"], branches=job["branches"],
                      sigma=job["sigma"], n_calls=job["n_calls"])
    result = json.loads(json.dumps(result))  # the same JSON round trip as the committed record
    n, stats = compare(result, committed)
    return name, job, n, stats


def leaf_name(path):
    """The name of the recorded quantity of a path, e.g. 'excess' for result[0].series[5].excess."""
    return path.rsplit(".", 1)[-1].split("[")[0]


def compare(a, b, path="result", stats=None):
    """Compare two records value for value. Returns the number of differing values and fills stats (per quantity:
    count, largest relative difference among values finite on both sides, and values finite on one side only)."""
    stats = {} if stats is None else stats
    n = 0
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            st = stats.setdefault("(keys)", {"n": 0, "rel": 0.0, "abs": 0.0, "nonfinite": 0, "other": 0, "example": path})
            st["n"] += 1
            return 1, stats
        for k in a:
            n += compare(a[k], b[k], f"{path}.{k}", stats)[0]
        return n, stats
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            st = stats.setdefault("(length)", {"n": 0, "rel": 0.0, "abs": 0.0, "nonfinite": 0, "other": 0, "example": path})
            st["n"] += 1
            return 1, stats
        for i, (x, y) in enumerate(zip(a, b)):
            n += compare(x, y, f"{path}[{i}]", stats)[0]
        return n, stats
    numeric = (isinstance(a, (int, float)) and isinstance(b, (int, float))
               and not isinstance(a, bool) and not isinstance(b, bool))
    if numeric and (a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))):
        return 0, stats
    if not numeric and a == b:
        return 0, stats
    st = stats.setdefault(leaf_name(path), {"n": 0, "rel": 0.0, "abs": 0.0, "nonfinite": 0, "other": 0, "example": None})
    st["n"] += 1
    if numeric and math.isfinite(a) and math.isfinite(b):
        st["rel"] = max(st["rel"], abs(a - b) / max(abs(a), abs(b), 1e-300))
        st["abs"] = max(st["abs"], abs(a - b))
    else:
        st["nonfinite" if numeric else "other"] += 1
        if st["example"] is None:
            st["example"] = f"{path}: this run {a!r}, record {b!r}"
    return 1, stats


def merge(total, stats):
    for k, st in stats.items():
        t = total.setdefault(k, {"n": 0, "rel": 0.0, "abs": 0.0, "nonfinite": 0, "other": 0, "example": None})
        t["n"] += st["n"]
        t["rel"] = max(t["rel"], st["rel"])
        t["abs"] = max(t["abs"], st["abs"])
        t["nonfinite"] += st["nonfinite"]
        t["other"] += st["other"]
        t["example"] = t["example"] or st["example"]


def batches(items, size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1000])
    ap.add_argument("--all", action="store_true", help="every job of the selected folders (ignores --seeds)")
    ap.add_argument("--folders", nargs="+", default=FOLDERS)
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args()
    seeds = None if a.all else set(a.seeds)

    import numpy
    import torch
    base = ROOT / "results" / "regression_r2"
    env = json.loads((base / "01_static" / "env.json").read_text())["sessions"][0]
    here = {"machine": platform.machine(), "python": platform.python_version(), "torch": torch.__version__,
            "numpy": numpy.__version__}
    there = {"machine": env["machine"], "python": env["python"].split()[0], "torch": env["torch"], "numpy": env["numpy"]}
    print(f"environment of the committed runs: {there}")
    print(f"environment of this check:         {here}")
    if here != there:
        print("note: the environments differ, so small floating-point differences are possible")
    print(f"re-running the committed jobs of {'all seeds' if a.all else 'seeds ' + str(sorted(seeds))} "
          f"with {a.processes} processes ...", flush=True)

    items = ((name, rec["job"], rec["result"]) for name in a.folders for rec in records(base / name, seeds))
    n_jobs = bad = 0
    total = {}
    with Pool(a.processes) as pool:
        for batch in batches(items, 4 * a.processes):  # bounded memory: a record holds every step of a run
            for name, job, n, stats in pool.map(check, batch):
                n_jobs += 1
                taus = ",".join(map(str, job["taus"]))
                what = f"{name:18s} {job['spec']} seed {job['seed']} tau {taus:12s}"
                if n == 0:
                    print(f"identical  {what}", flush=True)
                else:
                    bad += 1
                    rel = max(st["rel"] for st in stats.values())
                    nonfinite = sum(st["nonfinite"] for st in stats.values())
                    print(f"DIFFERENT  {what} {n} values differ; largest relative difference {rel:.3g}"
                          + (f"; {nonfinite} finite on one side only" if nonfinite else ""), flush=True)
                    merge(total, stats)
    if n_jobs == 0:
        sys.exit("no committed job matches the selected seeds and folders")
    print(f"{n_jobs - bad} of {n_jobs} jobs identical to the committed records")
    if total:
        print("differences by recorded quantity (M of a branch is listed under its branch point, e.g. 600): values that "
              "differ, largest relative and largest absolute difference among values finite on both sides, numbers "
              "finite on one side only, other values (flags, digests) that differ")
        for k, st in sorted(total.items()):
            print(f"  {k:16s} {st['n']:7d}  {st['rel']:9.3g}  {st['abs']:9.3g}  {st['nonfinite']:6d}  {st['other']:6d}")
        for k, st in sorted(total.items()):
            if st["example"] and (st["nonfinite"] or st["other"]):
                print(f"  example ({k}): {st['example']}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
