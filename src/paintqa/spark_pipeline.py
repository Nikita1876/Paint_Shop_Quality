"""PySpark implementation of the bronze -> silver -> gold pipeline, for Databricks.

Design note - why UDFs rather than native expressions
-----------------------------------------------------
The normalisation steps call the shared functions in `rules.py` through Python UDFs
instead of being rewritten as Spark column expressions. That is a deliberate trade:

  * Correctness. The pandas reference and this pipeline then execute *literally the
    same* cleaning code, so the two engines cannot disagree about what "Nadel-Stich"
    folds to or which characters count as junk. `compare_outputs.py` checks that.
  * Cost. Python UDFs serialise between the JVM and a Python worker, so they are
    slower than native expressions and opaque to Catalyst.

For the data volumes this pipeline targets that trade is worth making, and the
normalisation is a narrow row-wise map that optimises poorly anyway. If profiling
showed the UDF boundary dominating, the right move is to port the *simple* maps
(station upper-casing, boolean parsing, timestamp parsing via `F.to_timestamp` with
both formats) to native expressions and keep UDFs only for `clean_text`, which does
unicode normalisation that has no clean Spark equivalent. The equivalence test is
what would make that port safe to attempt.

Layout on Databricks
--------------------
    /Volumes/<catalog>/<schema>/raw/raw_inspections.csv     source extract
    <catalog>.<schema>.bronze_inspections                   as-landed + lineage
    <catalog>.<schema>.silver_inspections                   typed, deduped, gated
    <catalog>.<schema>.silver_rejects                       quarantine + reason
    <catalog>.<schema>.gold_fact_defect                     star-schema fact
    <catalog>.<schema>.gold_kpi_*                           aggregates for Power BI
    <catalog>.<schema>.gold_llm_chunks                      retrieval-ready text
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from . import rules

# --------------------------------------------------------------------------------------
# UDF wrappers around the shared contract
# --------------------------------------------------------------------------------------
udf_clean_text = F.udf(rules.clean_text, T.StringType())
udf_clean_token = F.udf(rules.clean_token, T.StringType())
udf_norm_station = F.udf(rules.normalise_station, T.StringType())
udf_norm_shift = F.udf(rules.normalise_shift, T.StringType())
udf_norm_defect = F.udf(rules.normalise_defect, T.StringType())
udf_parse_ts = F.udf(rules.parse_timestamp, T.StringType())
udf_parse_float = F.udf(rules.parse_float, T.DoubleType())
udf_parse_int = F.udf(rules.parse_int, T.IntegerType())
udf_parse_bool = F.udf(rules.parse_bool, T.BooleanType())
udf_iso_week = F.udf(rules.iso_week, T.StringType())

# Detection thresholds, defined before the functions that read them.
LIFT_FLAG = 1.30          # defect type 30 % over its expected share at a station
SPIKE_FLAG = 1.50         # week 50 % over the median week for that line/defect

RAW_SCHEMA = T.StructType([
    T.StructField(name, T.StringType(), True) for name in [
        "record_id", "vin", "inspection_ts", "station_id", "line", "shift",
        "defect_type", "defect_size_mm", "panel", "severity", "operator_note",
        "rework_flag",
    ]
])

STATION_SCHEMA = T.StructType([
    T.StructField("station_id", T.StringType(), True),
    T.StructField("stage", T.StringType(), True),
    T.StructField("line", T.StringType(), True),
])


def get_spark(app_name: str = "paintqa") -> SparkSession:
    return SparkSession.builder.appName(app_name).getOrCreate()


# --------------------------------------------------------------------------------------
# Bronze
# --------------------------------------------------------------------------------------
def bronze(spark: SparkSession, raw_path: str) -> DataFrame:
    """Land the extract as-is. Explicit schema, never inferSchema: a schema inferred
    from a sample silently changes type when next month's file has one more digit."""
    return (
        spark.read
        .option("header", True)
        .option("multiLine", True)
        .option("escape", '"')
        .schema(RAW_SCHEMA)
        .csv(raw_path)
        .withColumn("_source_file", F.input_file_name())
        .withColumn("_ingested_at", F.current_timestamp())
    )


# --------------------------------------------------------------------------------------
# Silver
# --------------------------------------------------------------------------------------
def silver(bronze_df: DataFrame, station_df: DataFrame):
    """Returns (clean, rejects). Rejects are quarantined with a single primary reason,
    never dropped - a record that vanishes cannot be investigated."""
    df = (
        bronze_df
        .withColumn("station_id_clean", udf_norm_station("station_id"))
        .withColumn("shift_clean", udf_norm_shift("shift"))
        .withColumn("defect_type_clean", udf_norm_defect("defect_type"))
        .withColumn("inspection_ts_clean", udf_parse_ts("inspection_ts"))
        .withColumn("defect_size_mm_clean", udf_parse_float("defect_size_mm"))
        .withColumn("severity_clean", udf_parse_int("severity"))
        .withColumn("rework_flag_clean", udf_parse_bool("rework_flag"))
        .withColumn("operator_note_clean", udf_clean_text("operator_note"))
        .withColumn("panel", udf_clean_token("panel"))
        .withColumn("vin", udf_clean_token("vin"))
    )

    known = (station_df
             .select(udf_norm_station("station_id").alias("station_id_clean"))
             .distinct()
             .withColumn("_station_known", F.lit(True)))
    df = (df.join(F.broadcast(known), on="station_id_clean", how="left")
            .withColumn("_station_known", F.coalesce(F.col("_station_known"), F.lit(False))))

    # ---- deduplicate first ----------------------------------------------------------
    # Same business key, fresh surrogate id = a re-export. Keeping the lowest record_id
    # keeps the original. row_number is deterministic here because record_id is unique.
    w = Window.partitionBy(*[F.col(c) for c in rules.DEDUP_KEY]).orderBy(F.col("record_id").asc())
    df = df.withColumn("_rn", F.row_number().over(w))

    # ---- gates, first failure wins --------------------------------------------------
    size = F.col("defect_size_mm_clean")
    sev = F.col("severity_clean")
    day = F.substring(F.col("inspection_ts_clean"), 1, 10)

    reason = (
        F.when(F.col("_rn") > 1, F.lit(rules.R_DUPLICATE))
        .when((F.col("station_id_clean").isNull()) | (F.col("station_id_clean") == ""),
              F.lit(rules.R_MISSING_STATION))
        .when(~F.col("_station_known"), F.lit(rules.R_ORPHAN_STATION))
        .when(F.col("inspection_ts_clean").isNull(), F.lit(rules.R_TIMESTAMP_ANOMALY))
        .when((day < F.lit(rules.PROD_START)) | (day > F.lit(rules.PROD_END)),
              F.lit(rules.R_TIMESTAMP_ANOMALY))
        .when(size.isNull() | (size <= F.lit(rules.SIZE_MIN_MM)) | (size > F.lit(rules.SIZE_MAX_MM)),
              F.lit(rules.R_RANGE_VIOLATION))
        .when(sev.isNull() | ~sev.isin(list(rules.SEVERITY_VALID)),
              F.lit(rules.R_RANGE_VIOLATION))
        .when(F.col("defect_type_clean").isNull() | F.col("shift_clean").isNull(),
              F.lit(rules.R_UNKNOWN_CATEGORY))
        .otherwise(F.lit(None).cast(T.StringType()))
    )
    df = df.withColumn("_reject_reason", reason).drop("_rn")

    clean = df.filter(F.col("_reject_reason").isNull())
    rejects = df.filter(F.col("_reject_reason").isNotNull())
    return clean, rejects


# --------------------------------------------------------------------------------------
# Gold: star schema
# --------------------------------------------------------------------------------------
def gold_fact(clean: DataFrame) -> DataFrame:
    return (
        clean.select(
            F.col("record_id"),
            F.col("vin"),
            F.col("inspection_ts_clean").alias("inspection_ts"),
            F.col("station_id_clean").alias("station_id"),
            F.col("shift_clean").alias("shift_code"),
            F.col("defect_type_clean").alias("defect_type"),
            F.col("panel"),
            F.col("defect_size_mm_clean").alias("defect_size_mm"),
            F.col("severity_clean").alias("severity"),
            F.col("rework_flag_clean").alias("rework"),
        )
        .withColumn("date_key", F.substring(F.col("inspection_ts"), 1, 10))
    )


def gold_kpis(fact: DataFrame) -> dict[str, DataFrame]:
    by_station = (
        fact.groupBy("station_id")
            .agg(F.count("record_id").alias("defects"),
                 F.countDistinct("vin").alias("vehicles"),
                 F.avg("defect_size_mm").alias("mean_size_mm"),
                 F.avg(F.col("rework").cast("double")).alias("rework_rate"))
            .withColumn("defects_per_1000_vehicles",
                        F.lit(1000.0) * F.col("defects") / F.col("vehicles"))
    )
    by_defect = (
        fact.groupBy("defect_type")
            .agg(F.count("record_id").alias("defects"),
                 F.avg("defect_size_mm").alias("mean_size_mm"),
                 F.avg(F.col("severity").cast("double")).alias("mean_severity"),
                 F.avg(F.col("rework").cast("double")).alias("rework_rate"))
            .orderBy(F.col("defects").desc())
    )
    by_shift = (
        fact.groupBy("shift_code")
            .agg(F.count("record_id").alias("defects"),
                 F.avg(F.col("rework").cast("double")).alias("rework_rate"))
    )
    return {"kpi_by_station": by_station,
            "kpi_by_defect_type": by_defect,
            "kpi_by_shift": by_shift}


# --------------------------------------------------------------------------------------
# Gold: analytics. Finds where a defect concentrates and when it spiked.
# --------------------------------------------------------------------------------------
def gold_analytics(fact: DataFrame, station_df: DataFrame) -> dict[str, DataFrame]:
    total = fact.count()

    global_share = (
        fact.groupBy("defect_type")
            .agg(F.count("record_id").alias("_n"))
            .withColumn("global_share", F.col("_n") / F.lit(total))
            .select("defect_type", "global_share")
    )
    per = fact.groupBy("station_id", "defect_type").agg(F.count("record_id").alias("defects"))
    station_tot = Window.partitionBy("station_id")
    per = (per.withColumn("station_share",
                          F.col("defects") / F.sum("defects").over(station_tot))
              .join(F.broadcast(global_share), on="defect_type", how="left")
              .withColumn("lift", F.col("station_share") / F.col("global_share"))
              .withColumn("flagged", F.col("lift") >= F.lit(LIFT_FLAG))
              .orderBy(F.col("lift").desc()))

    # Weekly view is cut by line: a batch problem lives on one line, and averaging it
    # across the plant can push a real excursion under the threshold.
    dim = station_df.select(udf_norm_station("station_id").alias("station_id"), "line")
    wk = (fact.join(F.broadcast(dim), on="station_id", how="left")
              .withColumn("iso_week", udf_iso_week("inspection_ts")))
    weekly = wk.groupBy("line", "iso_week", "defect_type").agg(
        F.count("record_id").alias("defects"))
    medians = (weekly.groupBy("line", "defect_type")
                     .agg(F.expr("percentile(defects, 0.5)").alias("median_week")))
    weekly = (weekly
              .join(F.broadcast(medians), on=["line", "defect_type"], how="left")
              .withColumn("ratio", F.col("defects") / F.col("median_week"))
              .withColumn("spike", F.col("ratio") >= F.lit(SPIKE_FLAG))
              .orderBy("line", "defect_type", "iso_week"))

    overall = fact.select(F.avg(F.col("rework").cast("double"))).collect()[0][0]
    shift = (fact.groupBy("shift_code")
                 .agg(F.count("record_id").alias("defects"),
                      F.avg(F.col("rework").cast("double")).alias("rework_rate"))
                 .withColumn("uplift_pp",
                             F.lit(100.0) * (F.col("rework_rate") - F.lit(overall)))
                 .orderBy(F.col("uplift_pp").desc()))

    return {"station_defect_lift": per, "weekly_trend": weekly, "shift_rework": shift}


# --------------------------------------------------------------------------------------
# Gold: retrieval-ready chunks for an LLM application
# --------------------------------------------------------------------------------------
MIN_NOTE_CHARS = 25


def gold_llm_chunks(clean: DataFrame, station_df: DataFrame) -> DataFrame:
    """Only quality-assured records become chunks, and every chunk keeps the provenance
    needed to cite it back to a vehicle, a station and a timestamp. An answer a
    maintenance engineer cannot trace is an answer they cannot act on."""
    dim = station_df.select(udf_norm_station("station_id").alias("station_id_clean"))
    df = (clean.join(F.broadcast(dim), on="station_id_clean", how="left")
               .filter(F.length(F.col("operator_note_clean")) >= F.lit(MIN_NOTE_CHARS)))

    # Collapse notes that are identical after cleaning: the same templated sentence
    # repeats thousands of times and adds nothing to a retrieval index.
    w = Window.partitionBy("operator_note_clean").orderBy(F.col("record_id").asc())
    df = df.withColumn("_rn", F.row_number().over(w)).filter(F.col("_rn") == 1).drop("_rn")

    return df.select(
        F.concat(F.lit("C"), F.expr("substring(record_id, 2, length(record_id))")).alias("chunk_id"),
        F.col("operator_note_clean").alias("text"),
        F.col("defect_type_clean").alias("defect_type"),
        F.col("station_id_clean").alias("station_id"),
        F.col("line"),
        F.col("panel"),
        F.col("shift_clean").alias("shift_code"),
        F.col("inspection_ts_clean").alias("inspection_ts"),
        F.col("vin"),
        F.col("record_id").alias("source_record_id"),
        F.lit(True).alias("quality_assured"),
    )


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def write(df: DataFrame, path: str, fmt: str = "delta", mode: str = "overwrite") -> None:
    df.write.format(fmt).mode(mode).option("overwriteSchema", "true").save(path)


def run(spark: SparkSession, raw_path: str, station_path: str, out_root: str,
        fmt: str = "delta") -> dict:
    """Run every layer and return the row counts, so a job run has a summary that can
    be asserted on rather than eyeballed."""
    station_df = (spark.read.option("header", True).schema(STATION_SCHEMA).csv(station_path))

    b = bronze(spark, raw_path)
    write(b, f"{out_root}/bronze_inspections", fmt)

    clean, rejects = silver(b, station_df)
    clean = clean.cache()
    write(clean, f"{out_root}/silver_inspections", fmt)
    write(rejects, f"{out_root}/silver_rejects", fmt)

    fact = gold_fact(clean).cache()
    write(fact, f"{out_root}/gold_fact_defect", fmt)

    for name, d in gold_kpis(fact).items():
        write(d, f"{out_root}/gold_{name}", fmt)
    for name, d in gold_analytics(fact, station_df).items():
        write(d, f"{out_root}/gold_{name}", fmt)

    chunks = gold_llm_chunks(clean, station_df)
    write(chunks, f"{out_root}/gold_llm_chunks", fmt)

    summary = {
        "bronze_rows": b.count(),
        "silver_clean_rows": clean.count(),
        "silver_reject_rows": rejects.count(),
        "reject_reasons": {r["_reject_reason"]: r["n"] for r in
                           rejects.groupBy("_reject_reason")
                                  .agg(F.count("*").alias("n")).collect()},
        "gold_fact_rows": fact.count(),
        "llm_chunks": chunks.count(),
    }
    return summary
