#!/usr/bin/env python3
"""The commands of the confirmatory regression experiments R2 and R3 (docs/prereg_regression.md).

  run_r2.py static         R2: prefix A, null pair A', arms A B C (main multiplier, multiplier 1, main / sqrt 2,
                           main * sqrt 2), arms B_cal and B_id (main multiplier); both spectra, all branch points
  run_r2.py rot GROUP      R3 at the primary speed: arms A and B (main multiplier and its two neighbours)
  run_r2.py rot2 GROUP     R3 at the secondary speed (decision D10), the same arms and multipliers rule
  run_r2.py groups         the groups of rot and rot2 (spectrum, speed, branch points)
  run_r2.py status         finished jobs per output folder; nothing else about the results is printed

  --rerun N --reason TEXT  decision D12: run the same jobs again into <folder>_rerun<N>, after the analysis stopped
                           and the cause was recorded in docs/decisions.md, committed and pushed (the script checks
                           that HEAD is on origin/main); the reason is kept in the folder and printed by the analysis,
                           which reads the folder with the largest N. N - 1 (or the original folder) must exist.
                           --reason without --rerun is refused.
  --smoke DIR              the same commands with development seed 0 only, written to DIR (outside
                           results/regression_r2) and without the push check; for trying the driver only

Every value comes from configs/regression_r2.json (seeds 1000-1179). Every call is resumable: run the same command
again to continue. Before any job starts, the script checks that the pre-registration, the configuration and the code
are committed and pushed and that no tracked file has uncommitted changes (rule 8; the analysis rejects runs made
with uncommitted changes), and that the environment is the one of R1. Results go to results/regression_r2/.
"""
import argparse
import gzip
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_design as D  # noqa: E402

ROOT = D.ROOT
OUT = ROOT / "results" / "regression_r2"


def check_environment(cfg):
    import numpy
    import torch
    got = {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__}
    if got != cfg["environment"]:
        sys.exit(f"environment {got} differs from the one of R1 {cfg['environment']}: stop and report")


def write_table(path, table):
    text = json.dumps(table, indent=1, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != text:
        sys.exit(f"{path} exists with different multipliers")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def n_lines(folder):
    plain, packed = folder / "results.jsonl", folder / "results.jsonl.gz"
    if plain.exists():
        with open(plain, "rb") as fh:
            return fh.read().count(b"\n")
    if packed.exists():
        with gzip.open(packed, "rb") as fh:
            return fh.read().count(b"\n")
    return 0


def target(out, logical, rerun, reason=None):
    if not rerun:
        return out / logical
    before = out / (logical if rerun == 1 else f"{logical}_rerun{rerun - 1}")
    if not before.exists():
        sys.exit(f"--rerun {rerun}: {before.name} does not exist")
    folder = out / f"{logical}_rerun{rerun}"
    if reason is not None:
        note = folder / D.RERUN_REASON
        if note.exists() and note.read_text() != reason.strip() + "\n":
            sys.exit(f"{note} exists with another reason")
        folder.mkdir(parents=True, exist_ok=True)
        note.write_text(reason.strip() + "\n")
    return folder


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["static", "rot", "rot2", "groups", "status"])
    ap.add_argument("group", nargs="?", default=None)
    ap.add_argument("--rerun", type=int, default=0)
    ap.add_argument("--reason", default=None)
    ap.add_argument("--smoke", default=None, metavar="DIR")
    ap.add_argument("--time-budget", default="120")  # a static job takes about 20 s; `timeout 174` stops the call
    ap.add_argument("--processes", default="4")
    a = ap.parse_args(argv)
    if a.rerun and not (a.reason or "").strip():
        sys.exit("--rerun needs --reason (the cause recorded in docs/decisions.md)")
    if a.reason is not None and not a.rerun:
        sys.exit("--reason is used only with --rerun N")
    cfg = D.load()
    if a.stage == "groups":
        for stage in D.ROT_STAGES:
            for name, (spec, omega, taus) in D.rot_groups(cfg, stage).items():
                print(f"{stage} {name}: spectrum {spec}, omega {omega:g}, branch points {taus}")
        return
    if a.stage == "status":
        for folder in sorted(p for p in OUT.glob("0*") if p.is_dir()):
            total = json.loads((folder / "env.json").read_text())["n_jobs"] if (folder / "env.json").exists() else "?"
            print(f"{folder.name}: {n_lines(folder)}/{total} jobs")
        return
    out, seeds = OUT, cfg["seeds"]
    if a.smoke:
        out, seeds = Path(a.smoke).resolve(), [0, 0]
        if OUT in out.parents or out == OUT:
            sys.exit("--smoke must write outside results/regression_r2")
    else:
        problems = D.check_pushed(ROOT) + D.check_clean(ROOT) + (D.check_head_pushed(ROOT) if a.rerun else [])
        if problems:
            sys.exit("; ".join(problems) + ": commit and push first (rule 8)")
    check_environment(cfg)
    cmd = [sys.executable, str(ROOT / "scripts" / "regression" / "run_pilot.py"), "--seeds", *map(str, seeds),
           "--time-budget", a.time_budget, "--processes", a.processes]
    if a.stage == "static":
        table = {f"{key}|{arm}": [D.value(k) for k in D.static_ks(cfg, key, arm)]
                 for key in cfg["static_k"] for arm in D.STATIC_ARMS + D.BASIS_ARMS}
        write_table(out / "mults_static.json", table)
        cmd += ["--stage", "branch", "--out", str(target(out, "01_static", a.rerun, a.reason)), "--specs", *cfg["specs"],
                "--lr", *[f"{s}={D.lr(cfg, s)!r}" for s in cfg["specs"]], "--taus", *map(str, cfg["taus"]),
                "--arms", *D.STATIC_ARMS, *D.BASIS_ARMS, "--mult-file", str(out / "mults_static.json")]
    else:
        groups = D.rot_groups(cfg, a.stage)
        if a.group not in groups:
            sys.exit(f"{a.stage} needs one of the groups: " + ", ".join(groups))
        spec, omega, taus = groups[a.group]
        prefix = D.ROT_STAGES[a.stage][1]
        table = {f"{spec}|{tau}|{arm}": [D.value(k) for k in D.rot_ks(cfg, a.stage, f"{spec}|{tau}", arm)]
                 for tau in taus for arm in D.ROT_ARMS}
        write_table(out / f"mults_{a.stage}_{a.group}.json", table)
        cmd += ["--stage", "rotation", "--out", str(target(out, f"{prefix}_{a.group}", a.rerun, a.reason)), "--specs", spec,
                "--lr", f"{spec}={D.lr(cfg, spec)!r}", "--taus", *map(str, taus), "--arms", *D.ROT_ARMS,
                "--mult-file", str(out / f"mults_{a.stage}_{a.group}.json"), "--omegas", repr(omega)]
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
