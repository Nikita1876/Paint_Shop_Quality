"""Fail the build if the committed expected/ outputs are no longer reproducible.

Regenerating the data and rerunning the reference must reproduce the numbers quoted in
the README. If a rule changes and expected/ is not refreshed, the README is quietly
wrong - this catches that in CI rather than in an interview.
"""
from __future__ import annotations

import argparse
import json
import sys

COMPARED = ["bronze_rows", "silver_clean_rows", "silver_reject_rows",
            "reject_reasons", "gold_fact_rows"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--committed", default="expected/reference_summary.json")
    ap.add_argument("--fresh", required=True)
    a = ap.parse_args()

    with open(a.committed, encoding="utf-8") as fh:
        committed = json.load(fh)
    with open(a.fresh, encoding="utf-8") as fh:
        fresh = json.load(fh)

    bad = [k for k in COMPARED if committed.get(k) != fresh.get(k)]
    if bad:
        print("Committed expected/ is stale:")
        for k in bad:
            print(f"  {k}: committed {committed.get(k)} vs fresh {fresh.get(k)}")
        print("\nRerun: python reference/pandas_pipeline.py --data data --out expected")
        return 1

    print("Committed reference outputs are reproducible.")
    for k in COMPARED:
        print(f"  {k}: {committed[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
