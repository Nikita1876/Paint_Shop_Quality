"""Run the Spark pipeline locally and emit a summary in the reference's shape.

This exists so the two implementations can be compared automatically. CI installs
PySpark, runs this, and hands the result to compare_outputs.py; if the Spark code and
the pandas reference ever disagree, the build fails with the offending value named.

    python run_spark_local.py --data data --out /tmp/sparkout \
                              --summary /tmp/spark_summary.json --fmt parquet

`--fmt parquet` is the default for local runs because Delta needs extra jars. On
Databricks the pipeline writes Delta.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from paintqa import spark_pipeline as sp  # noqa: E402


def _rows(df, round_to=4):
    """Collect a small aggregate to plain Python, rounding floats so the comparison
    is not defeated by the last bit of a double."""
    out = []
    for r in df.collect():
        d = r.asDict()
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = round(v, round_to)
        out.append(d)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="/tmp/sparkout")
    ap.add_argument("--summary", default="spark_summary.json")
    ap.add_argument("--fmt", default="parquet", choices=["parquet", "delta"])
    a = ap.parse_args()

    spark = (SparkSession.builder
             .appName("paintqa-local")
             .master("local[*]")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.driver.memory", "3g")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    raw = os.path.join(a.data, "raw_inspections.csv")
    stations_path = os.path.join(a.data, "station_master.csv")
    station_df = (spark.read.option("header", True)
                  .schema(sp.STATION_SCHEMA).csv(stations_path))

    b = sp.bronze(spark, raw)
    clean, rejects = sp.silver(b, station_df)
    clean = clean.cache()
    fact = sp.gold_fact(clean).cache()
    kpis = sp.gold_kpis(fact)
    chunks = sp.gold_llm_chunks(clean, station_df)

    summary = {
        "bronze_rows": b.count(),
        "silver_clean_rows": clean.count(),
        "silver_reject_rows": rejects.count(),
        "reject_reasons": {
            r["_reject_reason"]: r["n"]
            for r in rejects.groupBy("_reject_reason")
                            .agg(F.count("*").alias("n")).collect()
        },
        "gold_fact_rows": fact.count(),
        "llm_chunks": {"eligible": chunks.count()},
        "kpi_by_station": _rows(kpis["kpi_by_station"]),
        "kpi_by_defect_type": _rows(kpis["kpi_by_defect_type"]),
        "kpi_by_shift": _rows(kpis["kpi_by_shift"]),
    }

    os.makedirs(os.path.dirname(os.path.abspath(a.summary)) or ".", exist_ok=True)
    with open(a.summary, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(json.dumps({k: v for k, v in summary.items()
                      if not k.startswith("kpi_")}, indent=2, ensure_ascii=False))
    spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
