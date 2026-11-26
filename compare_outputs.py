"""Compare a Databricks/Spark run against the committed pandas reference.

Run the reference locally (it needs nothing but pandas), run the Spark pipeline on
Databricks, then point this script at both summaries. It exits non-zero on the first
disagreement, so it can be a job step rather than something someone remembers to read.

    python compare_outputs.py --reference expected/reference_summary.json \
                              --spark     spark_summary.json

Two independently written implementations agreeing on 204,000 rows is evidence that
neither carries a transcription error. One implementation agreeing with itself is not.
"""
from __future__ import annotations

import argparse
import json
import sys

REL_TOL = 1e-6          # counts must match exactly; float KPIs to 1e-6 relative


def _fail(msgs: list[str], msg: str) -> None:
    msgs.append(msg)


def _close(a: float, b: float, tol: float = REL_TOL) -> bool:
    if a == b:
        return True
    scale = max(abs(a), abs(b), 1e-12)
    return abs(a - b) / scale <= tol


def compare(ref: dict, spark: dict) -> list[str]:
    problems: list[str] = []

    for key in ("bronze_rows", "silver_clean_rows", "silver_reject_rows", "gold_fact_rows"):
        if key not in spark:
            _fail(problems, f"{key}: missing from the Spark summary")
            continue
        if ref[key] != spark[key]:
            _fail(problems, f"{key}: reference {ref[key]:,} vs Spark {spark[key]:,}")

    ref_reasons = ref.get("reject_reasons", {})
    spark_reasons = spark.get("reject_reasons", {})
    for reason in sorted(set(ref_reasons) | set(spark_reasons)):
        r, s = ref_reasons.get(reason, 0), spark_reasons.get(reason, 0)
        if r != s:
            _fail(problems, f"reject_reasons[{reason}]: reference {r:,} vs Spark {s:,}")

    ref_chunks = ref.get("llm_chunks", {}).get("eligible")
    spark_chunks = spark.get("llm_chunks")
    if isinstance(spark_chunks, dict):
        spark_chunks = spark_chunks.get("eligible")
    if ref_chunks is not None and spark_chunks is not None and ref_chunks != spark_chunks:
        _fail(problems, f"llm_chunks: reference {ref_chunks:,} vs Spark {spark_chunks:,}")

    # KPI tables, keyed so row order does not matter
    for table, key_cols in (("kpi_by_station", ["station_id"]),
                            ("kpi_by_defect_type", ["defect_type"]),
                            ("kpi_by_shift", ["shift_code"])):
        if table not in spark:
            continue
        ref_rows = {tuple(r[k] for k in key_cols): r for r in ref.get(table, [])}
        spark_rows = {tuple(r[k] for k in key_cols): r for r in spark.get(table, [])}
        if set(ref_rows) != set(spark_rows):
            _fail(problems, f"{table}: key sets differ "
                            f"({sorted(set(ref_rows) ^ set(spark_rows))[:5]})")
            continue
        for k, rrow in ref_rows.items():
            srow = spark_rows[k]
            for col, rval in rrow.items():
                if col in key_cols or col not in srow:
                    continue
                sval = srow[col]
                if isinstance(rval, (int, float)) and isinstance(sval, (int, float)):
                    if not _close(float(rval), float(sval)):
                        _fail(problems, f"{table}[{k}].{col}: reference {rval} vs Spark {sval}")
                elif rval != sval:
                    _fail(problems, f"{table}[{k}].{col}: reference {rval!r} vs Spark {sval!r}")

    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default="expected/reference_summary.json")
    ap.add_argument("--spark", required=True)
    a = ap.parse_args()

    with open(a.reference, encoding="utf-8") as fh:
        ref = json.load(fh)
    with open(a.spark, encoding="utf-8") as fh:
        spark = json.load(fh)

    problems = compare(ref, spark)
    if problems:
        print(f"MISMATCH - {len(problems)} difference(s) between the two engines:\n")
        for p in problems:
            print(f"  - {p}")
        print("\nThe pipelines disagree. Do not publish the gold tables.")
        return 1

    print("MATCH - Spark and the pandas reference agree on every compared value.")
    print(f"  bronze rows        {ref['bronze_rows']:,}")
    print(f"  silver clean rows  {ref['silver_clean_rows']:,}")
    print(f"  silver rejects     {ref['silver_reject_rows']:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
