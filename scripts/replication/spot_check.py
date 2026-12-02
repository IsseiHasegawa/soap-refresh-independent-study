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
script then reports the largest absolute difference instead of failing silently.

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
    return (name, job) + compare(result, committed)


def compare(a, b, path="result"):
    """Number of differing leaves, largest absolute difference of numeric leaves, first differing path."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return 1, math.inf, path + " (keys)"
        out = [compare(a[k], b[k], f"{path}.{k}") for k in a]
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return 1, math.inf, path + " (length)"
        out = [compare(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b))]
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            return 0, 0.0, None
        return 1, abs(a - b) if math.isfinite(a) and math.isfinite(b) else math.inf, path
    else:
        return (0, 0.0, None) if a == b else (1, math.inf, path)
    n = sum(o[0] for o in out)
    first = next((o[2] for o in out if o[2]), None)
    return n, max([o[1] for o in out] or [0.0]), first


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
    with Pool(a.processes) as pool:
        for batch in batches(items, 4 * a.processes):  # bounded memory: a record holds every step of a run
            for name, job, n, worst, first in pool.map(check, batch):
                n_jobs += 1
                taus = ",".join(map(str, job["taus"]))
                what = f"{name:18s} {job['spec']} seed {job['seed']} tau {taus:12s}"
                if n == 0:
                    print(f"identical  {what}", flush=True)
                else:
                    bad += 1
                    print(f"DIFFERENT  {what} {n} values differ, largest |difference| {worst:.3g}, first at {first}",
                          flush=True)
    if n_jobs == 0:
        sys.exit("no committed job matches the selected seeds and folders")
    print(f"{n_jobs - bad} of {n_jobs} jobs identical to the committed records")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
