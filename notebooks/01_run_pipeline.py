# Databricks notebook source
# MAGIC %md
# MAGIC # Paint-shop quality pipeline: bronze -> silver -> gold
# MAGIC
# MAGIC Import this file into Databricks (Repos, or Workspace > Import > File). It runs
# MAGIC every layer and writes a summary that `compare_outputs.py` checks against the
# MAGIC committed pandas reference.
# MAGIC
# MAGIC Databricks Community Edition is enough; no cluster tuning is needed.

# COMMAND ----------

# MAGIC %md ## 1. Configuration

# COMMAND ----------

dbutils.widgets.text("raw_path", "/FileStore/paintqa/raw_inspections.csv")
dbutils.widgets.text("station_path", "/FileStore/paintqa/station_master.csv")
dbutils.widgets.text("out_root", "/FileStore/paintqa/out")
dbutils.widgets.text("fmt", "delta")

RAW = dbutils.widgets.get("raw_path")
STATIONS = dbutils.widgets.get("station_path")
OUT = dbutils.widgets.get("out_root")
FMT = dbutils.widgets.get("fmt")

print(f"raw      {RAW}\nstations {STATIONS}\nout      {OUT}\nformat   {FMT}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Make the package importable
# MAGIC
# MAGIC With Repos, add the repo's `src` directory to the path. Adjust to match where you
# MAGIC cloned it.

# COMMAND ----------

import sys

REPO_SRC = "/Workspace/Repos/<you>/production-quality-pipeline/src"
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from paintqa import spark_pipeline as sp   # noqa: E402
from paintqa import rules                  # noqa: E402

print("rules loaded:", len(rules.DEFECT_LOOKUP), "defect spellings mapped")

# COMMAND ----------

# MAGIC %md ## 3. Run every layer

# COMMAND ----------

summary = sp.run(spark, RAW, STATIONS, OUT, fmt=FMT)
summary

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Write the summary for the cross-engine check
# MAGIC
# MAGIC Download this file and run:
# MAGIC
# MAGIC ```
# MAGIC python compare_outputs.py --spark spark_summary.json
# MAGIC ```

# COMMAND ----------

import json

with open("/dbfs/FileStore/paintqa/spark_summary.json", "w") as fh:
    json.dump(summary, fh, indent=2)

print(json.dumps(summary, indent=2))

# COMMAND ----------

# MAGIC %md ## 5. What the gold layer found

# COMMAND ----------

spark.read.format(FMT).load(f"{OUT}/gold_station_defect_lift") \
     .filter("flagged").orderBy("lift", ascending=False).display()

# COMMAND ----------

spark.read.format(FMT).load(f"{OUT}/gold_weekly_trend") \
     .filter("spike").orderBy("line", "defect_type", "iso_week").display()

# COMMAND ----------

spark.read.format(FMT).load(f"{OUT}/gold_shift_rework") \
     .orderBy("uplift_pp", ascending=False).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Serve Power BI
# MAGIC
# MAGIC Register the gold tables so Power BI can reach them over the SQL warehouse
# MAGIC connector, then build the dashboard against these rather than against raw files.

# COMMAND ----------

for name in ["gold_fact_defect", "gold_kpi_by_station", "gold_kpi_by_defect_type",
             "gold_kpi_by_shift", "gold_station_defect_lift", "gold_weekly_trend",
             "gold_shift_rework", "gold_llm_chunks"]:
    spark.sql(f"CREATE TABLE IF NOT EXISTS paintqa_{name} USING {FMT} LOCATION '{OUT}/{name}'")
    print("registered", f"paintqa_{name}")
