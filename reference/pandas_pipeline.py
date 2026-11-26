"""Pandas reference implementation of the bronze -> silver -> gold pipeline.

This is not a prototype of the Spark pipeline. It is a second, independently written
implementation of the same contract (src/paintqa/rules.py), used two ways:

  1. It runs anywhere, with no cluster, so the expected outputs in expected/ can be
     produced and committed.
  2. compare_outputs.py checks the Spark run against it. Two engines agreeing on the
     same 200k rows is evidence that neither carries a transcription error.

Row counts, reject counts and KPI values produced here are the numbers quoted in the
README.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from paintqa import rules  # noqa: E402


# --------------------------------------------------------------------------------------
# Bronze: read exactly what the source system produced, add lineage, change nothing else.
# --------------------------------------------------------------------------------------
def bronze(raw_csv: str, source_name: str = "raw_inspections.csv") -> pd.DataFrame:
    df = pd.read_csv(raw_csv, dtype=str, keep_default_na=False, na_values=[])
    df["_source_file"] = source_name
    df["_ingested_at"] = pd.Timestamp.now('UTC').strftime("%Y-%m-%d %H:%M:%S")
    return df


# --------------------------------------------------------------------------------------
# Silver: type, normalise, deduplicate, then gate. Rejects are kept, not dropped.
# --------------------------------------------------------------------------------------
def silver(bronze_df: pd.DataFrame, station_master: pd.DataFrame):
    df = bronze_df.copy()

    df["station_id_clean"] = df["station_id"].map(rules.normalise_station)
    df["shift_clean"] = df["shift"].map(rules.normalise_shift)
    df["defect_type_clean"] = df["defect_type"].map(rules.normalise_defect)
    df["inspection_ts_clean"] = df["inspection_ts"].map(rules.parse_timestamp)
    df["defect_size_mm_clean"] = df["defect_size_mm"].map(rules.parse_float)
    df["severity_clean"] = df["severity"].map(rules.parse_int)
    df["rework_flag_clean"] = df["rework_flag"].map(rules.parse_bool)
    df["operator_note_clean"] = df["operator_note"].map(rules.clean_text)
    df["panel"] = df["panel"].map(rules.clean_token)
    df["vin"] = df["vin"].map(rules.clean_token)

    known = set(station_master["station_id"].map(rules.normalise_station))
    df["station_known"] = df["station_id_clean"].isin(known)

    # ---- deduplicate before gating -------------------------------------------------
    # A re-export carries a fresh record_id but repeats the business key. Keeping the
    # lowest record_id keeps the original, because the generator appends duplicates.
    key = rules.DEDUP_KEY
    df = df.sort_values("record_id", kind="mergesort")
    is_dup = df.duplicated(subset=key, keep="first")
    df["_reject_reason"] = None
    df.loc[is_dup, "_reject_reason"] = rules.R_DUPLICATE

    # ---- quality gates on what survives --------------------------------------------
    survivors = df["_reject_reason"].isna()
    reasons = [
        rules.gate_reason(
            r.station_id_clean, r.station_known, r.inspection_ts_clean,
            r.defect_size_mm_clean, r.severity_clean,
        )
        for r in df.loc[survivors].itertuples(index=False)
    ]
    df.loc[survivors, "_reject_reason"] = reasons

    clean = df[df["_reject_reason"].isna()].copy()
    rejects = df[df["_reject_reason"].notna()].copy()

    # A record can reach gold only with a resolvable defect type and shift.
    unresolved = clean["defect_type_clean"].isna() | clean["shift_clean"].isna()
    if unresolved.any():
        extra = clean[unresolved].copy()
        extra["_reject_reason"] = rules.R_UNKNOWN_CATEGORY
        rejects = pd.concat([rejects, extra], ignore_index=True)
        clean = clean[~unresolved].copy()

    return clean, rejects


# --------------------------------------------------------------------------------------
# Gold: a small star schema plus the KPIs a line engineer would actually ask for.
# --------------------------------------------------------------------------------------
def gold_kpi(clean: pd.DataFrame, station_master: pd.DataFrame):
    fact = clean.loc[:, [
        "record_id", "vin", "inspection_ts_clean", "station_id_clean", "shift_clean",
        "defect_type_clean", "panel", "defect_size_mm_clean", "severity_clean",
        "rework_flag_clean",
    ]].rename(columns={
        "inspection_ts_clean": "inspection_ts",
        "station_id_clean": "station_id",
        "shift_clean": "shift_code",
        "defect_type_clean": "defect_type",
        "defect_size_mm_clean": "defect_size_mm",
        "severity_clean": "severity",
        "rework_flag_clean": "rework",
    })
    fact["date_key"] = fact["inspection_ts"].str.slice(0, 10)

    dim_station = station_master.copy()
    dim_station["station_id"] = dim_station["station_id"].map(rules.normalise_station)

    dim_defect = pd.DataFrame({"defect_type": sorted(rules.DEFECT_MAP_RAW.keys())})
    dim_shift = pd.DataFrame({"shift_code": ["F", "S", "N"],
                              "shift_name": ["Frueh", "Spaet", "Nacht"]})

    by_station = (fact.groupby("station_id")
                      .agg(defects=("record_id", "count"),
                           vehicles=("vin", "nunique"),
                           mean_size_mm=("defect_size_mm", "mean"),
                           rework_rate=("rework", "mean"))
                      .reset_index())
    by_station["defects_per_1000_vehicles"] = (
        1000.0 * by_station["defects"] / by_station["vehicles"])

    by_defect = (fact.groupby("defect_type")
                     .agg(defects=("record_id", "count"),
                          mean_size_mm=("defect_size_mm", "mean"),
                          mean_severity=("severity", "mean"),
                          rework_rate=("rework", "mean"))
                     .reset_index()
                     .sort_values("defects", ascending=False))

    by_shift = (fact.groupby("shift_code")
                    .agg(defects=("record_id", "count"),
                         rework_rate=("rework", "mean"))
                    .reset_index())

    return {
        "fact_defect": fact,
        "dim_station": dim_station,
        "dim_defect_type": dim_defect,
        "dim_shift": dim_shift,
        "kpi_by_station": by_station,
        "kpi_by_defect_type": by_defect,
        "kpi_by_shift": by_shift,
    }


# --------------------------------------------------------------------------------------
# Gold (analytics): find the process signal, not just count rows.
#
# A dashboard that only shows totals tells a line engineer nothing. These three views
# answer "where is this concentrated?", "when did it change?" and "who is affected?".
# The test suite checks that they recover the effects the generator injected.
# --------------------------------------------------------------------------------------
LIFT_FLAG = 1.30          # a defect type 30 % over its expected share at a station
SPIKE_FLAG = 1.50         # a week 50 % over the median week for that defect type


def gold_analytics(fact: pd.DataFrame, station_master: pd.DataFrame | None = None):
    total = len(fact)

    # The weekly view is cut by line, not globally. A batch or viscosity problem lives
    # on one line; averaging it across the plant halves the effect and can push a real
    # excursion under the detection threshold.
    if station_master is not None:
        dim = station_master.copy()
        dim["station_id"] = dim["station_id"].map(rules.normalise_station)
        fact = fact.merge(dim[["station_id", "line"]], on="station_id", how="left")
    elif "line" not in fact.columns:
        fact = fact.assign(line="ALL")

    # -- where: observed vs expected share of each defect type at each station --------
    global_share = fact["defect_type"].value_counts(normalize=True).rename("global_share")
    per = (fact.groupby(["station_id", "defect_type"]).size().rename("defects").reset_index())
    station_tot = per.groupby("station_id")["defects"].transform("sum")
    per["station_share"] = per["defects"] / station_tot
    per = per.join(global_share, on="defect_type")
    per["lift"] = per["station_share"] / per["global_share"]
    per["flagged"] = per["lift"] >= LIFT_FLAG
    per = per.sort_values("lift", ascending=False).reset_index(drop=True)

    # -- when: weekly counts against each defect type's own median week ---------------
    wk = fact.copy()
    wk["iso_week"] = wk["inspection_ts"].map(rules.iso_week)
    weekly = (wk.groupby(["line", "iso_week", "defect_type"])
                .size().rename("defects").reset_index())
    med = weekly.groupby(["line", "defect_type"])["defects"].transform("median")
    weekly["median_week"] = med
    weekly["ratio"] = weekly["defects"] / med
    weekly["spike"] = weekly["ratio"] >= SPIKE_FLAG
    weekly = weekly.sort_values(["line", "defect_type", "iso_week"]).reset_index(drop=True)

    # -- who: rework rate per shift against the overall rate --------------------------
    overall_rework = fact["rework"].mean()
    shift = (fact.groupby("shift_code")
                 .agg(defects=("record_id", "count"), rework_rate=("rework", "mean"))
                 .reset_index())
    shift["uplift_pp"] = 100.0 * (shift["rework_rate"] - overall_rework)
    shift = shift.sort_values("uplift_pp", ascending=False).reset_index(drop=True)

    return {"station_defect_lift": per, "weekly_trend": weekly, "shift_rework": shift,
            "overall_rework_rate": float(overall_rework), "total_defects": int(total)}


# --------------------------------------------------------------------------------------
# Gold (LLM): retrieval-ready chunks.
#
# This is the layer the job posting is really describing - "quality-assured production
# data" that an LLM application can rely on. Two rules make it trustworthy: only records
# that passed every gate are eligible, and every chunk carries the provenance needed to
# cite it back to a record.
# --------------------------------------------------------------------------------------
MIN_NOTE_CHARS = 25


def gold_llm_chunks(clean: pd.DataFrame):
    df = clean.copy()
    df["note_len"] = df["operator_note_clean"].str.len()
    eligible = df[df["note_len"] >= MIN_NOTE_CHARS].copy()
    too_short = len(df) - len(eligible)

    # Collapse notes that are textually identical after cleaning - the same templated
    # sentence appears many times and adds nothing to a retrieval index.
    eligible = eligible.sort_values("record_id", kind="mergesort")
    before = len(eligible)
    eligible = eligible.drop_duplicates(subset=["operator_note_clean"], keep="first")
    near_dupes = before - len(eligible)

    chunks = pd.DataFrame({
        "chunk_id": "C" + eligible["record_id"].str.slice(1),
        "text": eligible["operator_note_clean"],
        "defect_type": eligible["defect_type_clean"],
        "station_id": eligible["station_id_clean"],
        "line": eligible["line"],
        "panel": eligible["panel"],
        "shift_code": eligible["shift_clean"],
        "inspection_ts": eligible["inspection_ts_clean"],
        "vin": eligible["vin"],
        "source_record_id": eligible["record_id"],
        "quality_assured": True,
    })
    stats = {"eligible": int(len(chunks)),
             "dropped_too_short": int(too_short),
             "dropped_near_duplicate": int(near_dupes)}
    return chunks, stats


# --------------------------------------------------------------------------------------
def run(data_dir: str = "data", out_dir: str = "expected", write: bool = True) -> dict:
    raw = os.path.join(data_dir, "raw_inspections.csv")
    stations = pd.read_csv(os.path.join(data_dir, "station_master.csv"), dtype=str)

    b = bronze(raw)
    clean, rejects = silver(b, stations)
    g = gold_kpi(clean, stations)
    an = gold_analytics(g["fact_defect"], stations)
    chunks, chunk_stats = gold_llm_chunks(clean)

    reject_counts = rejects["_reject_reason"].value_counts().to_dict()
    summary = {
        "bronze_rows": int(len(b)),
        "silver_clean_rows": int(len(clean)),
        "silver_reject_rows": int(len(rejects)),
        "reject_reasons": {k: int(v) for k, v in sorted(reject_counts.items())},
        "gold_fact_rows": int(len(g["fact_defect"])),
        "llm_chunks": chunk_stats,
        "kpi_by_station": g["kpi_by_station"].round(4).to_dict(orient="records"),
        "kpi_by_defect_type": g["kpi_by_defect_type"].round(4).to_dict(orient="records"),
        "kpi_by_shift": g["kpi_by_shift"].round(4).to_dict(orient="records"),
        "overall_rework_rate": round(an["overall_rework_rate"], 4),
        "station_defect_flagged": an["station_defect_lift"]
            .loc[an["station_defect_lift"]["flagged"],
                 ["station_id", "defect_type", "defects", "lift"]]
            .round(4).to_dict(orient="records"),
        "weekly_spikes": an["weekly_trend"]
            .loc[an["weekly_trend"]["spike"],
                 ["line", "iso_week", "defect_type", "defects", "median_week", "ratio"]]
            .round(4).to_dict(orient="records"),
        "shift_rework": an["shift_rework"].round(4).to_dict(orient="records"),
    }

    if write:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "reference_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        rejects.loc[:, ["record_id", "_reject_reason"]].to_csv(
            os.path.join(out_dir, "reference_rejects.csv"), index=False)
        chunks.head(200).to_json(
            os.path.join(out_dir, "sample_llm_chunks.jsonl"),
            orient="records", lines=True, force_ascii=False)

    return {"summary": summary, "clean": clean, "rejects": rejects,
            "gold": g, "analytics": an, "chunks": chunks}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run the pandas reference pipeline.")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="expected")
    a = ap.parse_args()

    res = run(a.data, a.out)
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
