#!/usr/bin/env python3
"""The commands of the second regression pilot (R1), with the grids given exactly (docs/experiment_plan.md, 8.3).

  run_r1.py lr   [--extra-k K ...]                 stage 1: learning-rate sweep, 0.008 * 2^(k/2), k = -2..2 (+ extra k)
  run_r1.py mult --lr-k S1=K S2=K                  stage 2: arms A B C B_cal B_id B_rnd, multipliers 2^-6 .. 2^3
  run_r1.py mult --lr-k ... --file F --tag b       stage 2, extension or refinement listed in F (from analyze_r1.py)
  run_r1.py rot  --lr-k ... --file F --tag a       stage 4: arms A B, all speeds, multipliers listed in F
  run_r1.py rot  ... --omegas 0.1 --tag f1         stage 4 at an added speed (F from analyze_r1.py rot --full)

The learning rate is given by its index k (0.008 * 2^(k/2)) so that no rounded value is typed by hand.
Every call is resumable: run the same command again to continue. Results go to results/regression_r1/.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = ("120", "149")
TAUS = ("200", "600", "1500")
ARMS = ("A", "B", "C", "B_cal", "B_id", "B_rnd")
OMEGAS = ("0", "3e-4", "1e-3", "3e-3", "1e-2", "3e-2")


def lr(k):
    return repr(0.008 * 2.0 ** (int(k) / 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["lr", "mult", "rot"])
    ap.add_argument("--extra-k", type=int, nargs="*", default=[], help="lr: only these extra grid indices (extension)")
    ap.add_argument("--lr-k", nargs="*", default=[], help="mult, rot: S1=K S2=K, the chosen learning-rate indices")
    ap.add_argument("--file", default=None, help="multiplier file written by analyze_r1.py")
    ap.add_argument("--tag", default="", help="suffix of the result folder for an extension or refinement pass")
    ap.add_argument("--omegas", nargs="*", default=None, help="rot: speeds (default: the six planned ones)")
    ap.add_argument("--time-budget", default="150")
    ap.add_argument("--processes", default="4")
    a = ap.parse_args()
    out = ROOT / "results" / "regression_r1"
    cmd = [sys.executable, str(ROOT / "scripts" / "regression" / "run_pilot.py"), "--seeds", *SEEDS,
           "--time-budget", a.time_budget, "--processes", a.processes]
    if a.stage == "lr":
        ks = a.extra_k or [-2, -1, 0, 1, 2]
        name = "01_lr" + (f"_{a.tag}" if a.tag else "")
        cmd += ["--stage", "lr_sweep", "--out", str(out / name), "--lr-grid", *[lr(k) for k in ks]]
    else:
        lrs = [f"{item.split('=')[0]}={lr(item.split('=')[1])}" for item in a.lr_k]
        if sorted(i.split("=")[0] for i in lrs) != ["S1", "S2"]:
            sys.exit("--lr-k needs S1=K S2=K")
        cmd += ["--lr", *lrs, "--taus", *TAUS]
        if a.stage == "mult":
            name = "02_mult" + (f"_{a.tag}" if a.tag else "")
            cmd += ["--stage", "branch", "--out", str(out / name), "--arms", *ARMS]
            cmd += ["--mult-file", a.file] if a.file else ["--mults", *[repr(2.0 ** k) for k in range(-6, 4)]]
        else:
            if not a.file:
                sys.exit("rot needs --file (analyze_r1.py rot --init / --next / --full)")
            name = "04_rot" + (f"_{a.tag}" if a.tag else "")
            cmd += ["--stage", "rotation", "--out", str(out / name), "--arms", "A", "B", "--mult-file", a.file,
                    "--omegas", *(a.omegas or OMEGAS)]
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
