#!/usr/bin/env python3
"""Compare a re-run of the preregistered analysis with the committed numbers.

Usage (from the repository root):
  python3 scripts/regression/analyze_r2.py --out /tmp/r2_check [--deviation TEXT]
  python3 scripts/replication/compare_r2_numbers.py /tmp/r2_check/R2_numbers.json

The frozen analysis records in its output whether its push checks were overridden with --deviation (key
"deviation"; the Markdown file then starts with a note). This script compares everything else in the JSON file,
value for value, with results/regression_r2/R2_numbers.json. If they are not identical, it reports how many numbers
differ and by how much at most, and whether every non-numeric value (the judgments, labels and flags) is the same,
which is what to expect on another platform, where the last digits of floating-point results can differ.
Exit status 0 only if the two files are identical.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out["other"].append(f"{path}.{k} (missing on one side)")
            else:
                walk(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["other"].append(f"{path} (length)")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
    elif (isinstance(a, (int, float)) and isinstance(b, (int, float))
          and not isinstance(a, bool) and not isinstance(b, bool)):
        if a != b and not (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            out["numbers"] += 1
            d = abs(a - b) if math.isfinite(a) and math.isfinite(b) else math.inf
            if d >= out["worst"][0]:
                out["worst"] = (d, path)
    elif a != b:
        out["other"].append(path)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    new = json.loads(Path(sys.argv[1]).read_text())
    old = json.loads((ROOT / "results" / "regression_r2" / "R2_numbers.json").read_text())
    dev = new.pop("deviation", None)
    old.pop("deviation", None)
    if dev:
        print("the re-run overrode the push checks:", dev.get("text"))
    if new == old:
        print("identical: every number of the re-run equals the committed R2_numbers.json")
        return
    out = {"numbers": 0, "worst": (0.0, None), "other": []}
    walk(new, old, "R2_numbers", out)
    print(f"DIFFERENT: {out['numbers']} numbers differ; largest absolute difference {out['worst'][0]:.3g} "
          f"(at {out['worst'][1]})")
    if out["other"]:
        print(f"{len(out['other'])} non-numeric values differ (judgments, labels or flags), for example:")
        for p in out["other"][:10]:
            print("  ", p)
    else:
        print("every non-numeric value (judgments, labels, flags) is identical")
    sys.exit(1)


if __name__ == "__main__":
    main()
