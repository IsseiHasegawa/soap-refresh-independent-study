"""Resumable parallel job runner that records commit, settings, seeds and environment for every run (rule 7).

A job is a JSON-serialisable dict passed to a worker function. Results are appended to results.jsonl in job
order, one line per job, including failed jobs. Running the same command again continues after the last
completed job, so a long grid can be split across several shell calls with --time-budget. If a session was stopped
while it was writing a line, the cut-off line is moved to results.jsonl.partial.<time> before the run continues
(nothing is deleted; the session records the file name).
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool


def git_info(repo):
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        except Exception as exc:  # recorded, not fatal
            return "unavailable: " + repr(exc)
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": run("git", "status", "--porcelain", "--untracked-files=no") != ""}


def environment(repo):
    env = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
           "cpu_count": os.cpu_count(), "git": git_info(repo), "argv": sys.argv}
    try:
        import torch
        env.update(torch=torch.__version__, torch_num_threads=torch.get_num_threads(),
                   torch_deterministic=torch.are_deterministic_algorithms_enabled())
    except ImportError:
        pass
    try:
        import numpy
        env["numpy"] = numpy.__version__
    except ImportError:
        pass
    return env


class _Worker:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, job):
        t0 = time.time()
        try:
            out = {"job": job, "status": "ok", "result": self.fn(job)}
        except Exception as exc:  # failed runs stay in the record
            out = {"job": job, "status": "failed", "error": repr(exc)}
        out["wall_seconds"] = round(time.time() - t0, 3)
        return out


def write_json(path, obj):
    """Write a JSON file so that a stopped session leaves either the old or the new file, never half of one."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)


def run_jobs(jobs, fn, out_dir, repo, processes=None, time_budget=None, meta=None):
    """Run fn over jobs with a process pool. fn must be a module-level function. Returns (done, total)."""
    os.makedirs(out_dir, exist_ok=True)
    cfg_hash = hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()
    env_path, res_path = os.path.join(out_dir, "env.json"), os.path.join(out_dir, "results.jsonl")
    if os.path.exists(res_path + ".gz"):  # a finished folder whose results are stored compressed
        raise SystemExit(f"{res_path}.gz exists: this folder is finished; nothing is run")
    env = {"config_hash": cfg_hash, "n_jobs": len(jobs), "meta": meta or {}, "sessions": []}
    n_done = 0
    if os.path.exists(env_path):
        with open(env_path) as fh:
            env = json.load(fh)
        if env["config_hash"] != cfg_hash:
            sys.exit("the job list differs from the one already in this output folder; use a new folder")
    partial = None
    if os.path.exists(res_path):
        with open(res_path, "rb") as fh:
            data = fh.read()
        cut = data.rfind(b"\n") + 1
        if cut < len(data):  # the last line was cut off when a session was stopped: keep it aside, then resume
            partial = f"{res_path}.partial.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"
            with open(partial, "wb") as fh:
                fh.write(data[cut:])
            with open(res_path, "r+b") as fh:
                fh.truncate(cut)
        n_done = data[:cut].count(b"\n")
    session = dict(environment(repo), processes=processes or os.cpu_count(),
                   started_utc=datetime.now(timezone.utc).isoformat(), n_done_before=n_done,
                   partial_line_moved_to=partial,
                   finished_utc=None)  # stays None if the session is killed before it ends
    env["sessions"].append(session)
    write_json(env_path, env)
    t0 = time.time()
    n_new = n_failed = 0
    if n_done < len(jobs):
        with open(res_path, "a") as fh, Pool(processes) as pool:
            for out in pool.imap(_Worker(fn), jobs[n_done:], chunksize=1):
                fh.write(json.dumps(out) + "\n")
                fh.flush()
                n_new += 1
                n_failed += out["status"] != "ok"
                if time_budget is not None and time.time() - t0 > time_budget:
                    pool.terminate()
                    break
    session.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=round(time.time() - t0, 1),
                   n_done_after=n_done + n_new, n_failed_in_session=n_failed)
    write_json(env_path, env)
    print(f"{n_done + n_new}/{len(jobs)} jobs done ({n_new} in this session, {n_failed} failed, "
          f"{time.time() - t0:.0f} s)")
    return n_done + n_new, len(jobs)
