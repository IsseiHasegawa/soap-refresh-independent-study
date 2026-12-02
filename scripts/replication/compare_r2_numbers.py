#!/usr/bin/env python3
"""Compare a re-run of the preregistered analysis with the committed numbers.

Usage (from the repository root):
  python3 scripts/regression/analyze_r2.py --out /tmp/r2_check [--deviation TEXT]
  python3 scripts/replication/compare_r2_numbers.py /tmp/r2_check/R2_numbers.json

The frozen analysis records in its output whether its push checks were overridden with --deviation (key
"deviation"; the Markdown file then starts with a note). This script compares everything else in the JSON file,
value for value, with results/regression_r2/R2_numbers.json, and exits with status 0 only if they are identical.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
    keys = sorted(k for k in set(new) | set(old) if new.get(k) != old.get(k))
    sys.exit(f"DIFFERENT: top-level keys that differ: {keys}")


if __name__ == "__main__":
    main()
